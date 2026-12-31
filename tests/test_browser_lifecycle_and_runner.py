"""Browser job lifecycle, data-quality rejection and 7-day runner behaviour.

The "worker" here follows the real protocol (claim -> write result to inbox) with synthetic
observations. It proves the pipeline, not that a live Antigravity worker has run.
"""

import json
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from revolut_x_trader.browser.bridge import AntigravityNativeBrowserAdapter, JobStateError
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.session_runner import SevenDayPaperSessionRunner
from revolut_x_trader.risk.guardrails import RiskManager
from tests.scan_helpers import validated_scan
from tests.test_macro_event_engine import (
    FakeOllama,
    _confirmed_event,
    _fresh_snap,
    _setup,
    _valid_ai_payload,
)
from revolut_x_trader.engine.macro_ai import MacroEventEngine

PRICES = {"BTC-EUR": 46700.0, "ETH-EUR": 1500.0, "SOL-EUR": 56.0, "XRP-EUR": 0.7}


def _observation(pair, age_seconds=0, bid_ask=True, url_pair=None):
    price = PRICES[pair]
    raw = {
        "pair": pair,
        "pair_matched": True,
        "timestamp": (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat(),
        "url": f"https://exchange.revolut.com/trade/{url_pair or pair}",
        "last_price": price,
        "authenticated": False,
    }
    if bid_ask:
        raw["bid_rows"] = [f"{price * 0.9999:.4f} 5.00K 5.00K"]
        raw["ask_rows"] = [f"{price * 1.0001:.4f} 5.00K 5.00K"]
    return raw


def _result(pairs, **kwargs):
    return {"ok": True, "job_type": "multi_pair_scan", "snapshots": [_observation(p, **kwargs) for p in pairs]}


def _env(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    cfg.market.allow_public_ohlcv_warmup = False
    return cfg, db, fx


def _queue(cfg, db):
    adapter = AntigravityNativeBrowserAdapter(cfg, db)
    job = adapter.queue_multi_pair_scan(cfg.dual_paper.pairs)
    return adapter.queue, job


def test_job_lifecycle_is_recorded_and_result_cannot_be_replayed(tmp_path):
    cfg, db, _ = _env(tmp_path)
    queue, job = _queue(cfg, db)
    claimed = queue.claim_next()
    assert claimed is not None and claimed["job_id"] == job.id
    assert queue.claim_next() is None  # a claimed job is never handed out twice

    summary = queue.ingest_result(job.id, _result(cfg.dual_paper.pairs))
    assert summary["job_status"] == "VALIDATED" and not summary["rejected"]
    states = [h["status"] for h in db.get_browser_job(job.id).history]
    assert states == ["PENDING", "EXPORTED", "EXECUTING", "COMPLETED", "INGESTED", "VALIDATED"]
    with pytest.raises(JobStateError):
        queue.ingest_result(job.id, _result(cfg.dual_paper.pairs))


@pytest.mark.parametrize(
    "kwargs",
    [{"age_seconds": 900}, {"bid_ask": False}, {"url_pair": "DOGE-EUR"}],
    ids=["stale", "no_bid_ask", "wrong_pair"],
)
def test_bad_observations_are_rejected_and_never_saved(tmp_path, kwargs):
    cfg, db, _ = _env(tmp_path)
    queue, job = _queue(cfg, db)
    queue.claim_next()
    summary = queue.ingest_result(job.id, _result(["BTC-EUR"], **kwargs))
    assert "BTC-EUR" in summary["rejected"]
    assert summary["job_status"] == "INGESTED"  # never VALIDATED
    assert db.get_latest_snapshot("BTC-EUR") is None
    assert db.get_state("last_validated_scan_at", "") == ""


def test_expired_and_corrupt_results_are_recorded_as_failures(tmp_path):
    cfg, db, _ = _env(tmp_path)
    queue, job = _queue(cfg, db)
    assert queue.expire_stale_jobs(now=datetime.now(timezone.utc) + timedelta(hours=1)) == [job.id]
    assert db.get_browser_job(job.id).status == "EXPIRED"
    with pytest.raises(JobStateError):
        queue.ingest_result(job.id, _result(cfg.dual_paper.pairs))

    _, job2 = _queue(cfg, db)
    queue.claim_next()
    bad = queue.inbox_path(job2.id)
    bad.write_text("{not json", encoding="utf-8")
    old = time.time() - 60
    import os

    os.utime(bad, (old, old))
    queue.process_inbox()
    assert db.get_browser_job(job2.id).status == "FAILED"


def test_runner_without_worker_waits_and_never_trades(tmp_path):
    cfg, db, fx = _env(tmp_path)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=DualPaperEngine(cfg, db, fx_service=fx))
    tick = runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False)
    assert tick["waiting_for_browser_worker"] is True and tick["cycle"]["scan"]["ok"] is False
    assert tick["cycle"]["shared_signals_count"] == 0
    assert tick["cycle"]["decisions"]["PAPER_LARGE"][0]["decision"] == "WAITING_FOR_BROWSER_WORKER"
    status = runner.status()
    assert status["session"]["status"] == "PAUSED" and status["seven_day_clock_started"] is False
    assert status["runner_state"] == "NOT_RUNNING"
    assert db.list_paper_orders("PAPER_LARGE") == []


def test_runner_waits_for_the_worker_then_starts_the_clock(tmp_path):
    cfg, db, fx = _env(tmp_path)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=DualPaperEngine(cfg, db, fx_service=fx))

    def worker():
        queue = AntigravityNativeBrowserAdapter(cfg, db).queue
        for _ in range(100):
            claimed = queue.claim_next()
            if claimed:
                queue.inbox_path(claimed["job_id"]).write_text(json.dumps(_result(claimed["pairs"])), encoding="utf-8")
                return
            time.sleep(0.1)

    thread = threading.Thread(target=worker)
    thread.start()
    tick = runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False, wait_seconds=30)
    thread.join()

    assert tick["scan"]["status"] == "VALIDATED"
    assert tick["cycle"]["stale_pairs"] == {}
    assert runner.status()["session"]["status"] == "ACTIVE"
    assert db.list_orders(limit=10) == []  # no exchange orders, ever


def test_emergency_stop_blocks_scans_and_entries(tmp_path):
    cfg, db, fx = _env(tmp_path)
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=dual)
    RiskManager(cfg, db).trigger_emergency_stop("test")
    assert runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False)["skipped"]
    assert db.list_browser_jobs(5) == []
    assert runner.status()["runner_state"] == "STOPPED"


def test_finished_session_is_closed_and_never_replaced_silently(tmp_path):
    cfg, db, fx = _env(tmp_path)
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=dual)
    session = dual.activate_session()
    session.ends_at = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    db.save_paper_session(session)

    assert runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False)["session_completed"]
    assert runner.run_single_tick(skip_news_fetch=True, use_ai=False)["session_completed"]
    latest = db.get_latest_paper_session()
    assert latest.id == session.id and latest.status == "COMPLETED"

    restarted = dual.start_new_session()  # explicit, and archives the old one
    assert restarted["created"] and restarted["session"]["id"] != session.id
    assert restarted["session"]["status"] == "PAUSED"


def test_same_event_is_bought_once_per_account_across_ticks(tmp_path):
    cfg, db, fx = _env(tmp_path)
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    event = _confirmed_event()
    db.upsert_news_event(event)
    validated_scan(cfg, db, PRICES)
    _, thesis = macro.analyze_and_decide(event, {"BTC-EUR": _fresh_snap("BTC-EUR", 46700.0)}, {}, round_trip_cost_pct=0.25)
    assert thesis.status == "ACTIVE" and thesis.challenge["verdict"] == "APPROVE"

    dual.run_shared_cycle(skip_news_fetch=True, use_ai=False)
    dual.run_shared_cycle(skip_news_fetch=True, use_ai=False)
    for account in ("PAPER_LARGE", "PAPER_SMALL"):
        assert len([o for o in db.list_paper_orders(account) if o.side == "BUY"]) == 1
        assert abs(dual.get_account_summary(account)["reconciliation_residual_eur"]) < 0.01


def test_rejected_or_missing_red_team_review_blocks_the_buy(tmp_path):
    cfg, db, _ = _env(tmp_path)
    for i, challenge in enumerate((None, {"verdict": "REJECT", "reason": "Unsupported."})):
        fake = FakeOllama(payload=_valid_ai_payload(), challenge=challenge)
        engine = MacroEventEngine(cfg, db, ollama_client=fake)  # type: ignore[arg-type]
        event = _confirmed_event(event_id=f"ev_rt_{i}", cluster_key=f"rt_{i}", headline=f"Federal Reserve facility {i}")
        _, thesis = engine.analyze_and_decide(event, {}, {}, round_trip_cost_pct=0.25)
        assert thesis.committee_decision == "NO_TRADE" and thesis.status == "REJECTED"


def test_only_one_daemon_can_run(tmp_path):
    from revolut_x_trader.engine.session_runner import _process_lock

    cfg, db, fx = _env(tmp_path)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=DualPaperEngine(cfg, db, fx_service=fx))
    with _process_lock(runner.lock_path) as held:
        assert held and runner.process_alive()
        with pytest.raises(RuntimeError):
            runner.run_loop(max_ticks=1, use_ai=False)
    assert not runner.process_alive()
