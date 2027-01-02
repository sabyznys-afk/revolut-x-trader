"""Regressions from the January 2027 audit: why the seven-day experiment stood still."""

import json
import random
import shutil
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from revolut_x_trader.browser.bridge import AntigravityNativeBrowserAdapter, classify_failure
from revolut_x_trader.browser.parsers import parse_snapshot_payload
from revolut_x_trader.browser.scripts import SCAN_LIMIT_MS, compile_multi_pair_scan_script
from revolut_x_trader.browser.worker_prompt import worker_prompt
from revolut_x_trader.cli import main as cli
from revolut_x_trader.config import load_config
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.macro_ai import MacroEventEngine
from revolut_x_trader.engine.preflight import preflight
from revolut_x_trader.engine.session_runner import SevenDayPaperSessionRunner
from revolut_x_trader.market.scan_proof import verify_scan
from revolut_x_trader.models import OrderRecord, utc_now_iso
from revolut_x_trader.news import collector as news
from revolut_x_trader.news.sources import NewsFeedSource
from revolut_x_trader.research.pipeline import pipeline_status
from revolut_x_trader.research.service import source_health
from revolut_x_trader.storage.db import Database
from revolut_x_trader.storage.order_repair import reconcile_paper_books
from tests.test_browser_lifecycle_and_runner import _env, _result
from tests.test_macro_event_engine import FakeOllama, _confirmed_event, _valid_ai_payload

LOGIN_ERROR = "Revolut X session unauthenticated (Log in and Sign up visible on exchange.revolut.com)"
BOOK = "Price (EUR)Value (EUR)Sum (EUR)\n46,754.6133.00K51.85K\n46,748.0414.14K18.85K\n46,747.344.71K4.71K\n46,738.85 (0.04% spread)\n0.01\n46,730.37228.29228.29\n46,726.9932.97K33.20K"


# --- browser jobs -----------------------------------------------------------------------------------
def _queue_scan(tmp_path):
    cfg, db, _ = _env(tmp_path)
    adapter = AntigravityNativeBrowserAdapter(cfg, db)
    return cfg, db, adapter.queue, adapter.queue_multi_pair_scan(cfg.dual_paper.pairs)


def test_a_login_button_does_not_end_a_public_price_job(tmp_path):
    cfg, db, queue, job = _queue_scan(tmp_path)
    claimed = queue.claim_next()
    assert claimed["login_required"] is False and "normal" in claimed["note"]
    assert queue.fail_job(job.id, LOGIN_ERROR) is False
    assert queue.claim_next()["job_id"] == job.id  # offered again, same job
    result = _result(cfg.dual_paper.pairs)
    for snap in result["snapshots"]:
        snap.update({"authenticated": False, "login_visible": True})
    assert queue.ingest_result(job.id, result)["job_status"] == "VALIDATED"


def test_a_second_login_refusal_or_a_real_login_page_fails_the_job(tmp_path):
    _, db, queue, job = _queue_scan(tmp_path)
    queue.fail_job(job.id, LOGIN_ERROR)
    assert queue.fail_job(job.id, LOGIN_ERROR) is True and db.get_browser_job(job.id).status == "FAILED"
    other = AntigravityNativeBrowserAdapter(queue.config, db, queue).queue_multi_pair_scan(["BTC-EUR"])
    assert queue.fail_job(other.id, "The trade page was redirected to login") is True
    assert queue.failure_breakdown() == {"LOGIN_BUTTON_SEEN": 1, "HUMAN_ACTION_NEEDED": 1}


@pytest.mark.parametrize("error,cause", [
    (LOGIN_ERROR, "LOGIN_BUTTON_SEEN"),
    ("native webview_browser unavailable in scheduled run", "WORKER_HAS_NO_BROWSER_TOOL"),
    ("No browser worker claimed the job before it expired.", "NO_WORKER"),
    ("Worker claimed the job but delivered no result within the lease.", "WORKER_SILENT"),
    ("Script timeout after 30000 ms", "SCRIPT_TIMEOUT"),
    ("No valid observation for: BTC-EUR (Browser snapshot is stale (219.5s > 120s max).)", "DELIVERED_TOO_LATE"),
    ("Log in button visible, login required", "LOGIN_BUTTON_SEEN"),
    ("Redirected to login page", "HUMAN_ACTION_NEEDED"),
    ("A CAPTCHA appeared", "HUMAN_ACTION_NEEDED"),
    (None, "OTHER"),
])
def test_every_recorded_failure_gets_a_cause(error, cause):
    assert classify_failure(error) == cause


def test_scan_that_ran_out_of_time_is_finished_in_a_second_pass(tmp_path):
    cfg, db, queue, job = _queue_scan(tmp_path)
    queue.claim_next()
    first = _result(cfg.dual_paper.pairs[:2])
    first["snapshots"] += [{"pair": p, "skipped": "time_limit"} for p in cfg.dual_paper.pairs[2:]]
    assert queue.ingest_result(job.id, first)["remaining_pairs"] == cfg.dual_paper.pairs[2:]
    again = queue.claim_next()
    assert again["job_id"] == job.id and again["pairs"] == cfg.dual_paper.pairs[2:]
    assert "BTC-EUR" not in Path(again["script_path"]).read_text(encoding="utf-8")
    assert queue.ingest_result(job.id, _result(cfg.dual_paper.pairs[2:]))["job_status"] == "VALIDATED"
    assert verify_scan(db, job.id, cfg.dual_paper.pairs, 120).ok


def test_second_pass_cannot_hide_that_the_first_prices_went_stale(tmp_path):
    cfg, db, queue, job = _queue_scan(tmp_path)
    queue.ingest_result(job.id, {**_result(["BTC-EUR"]), "snapshots": [*_result(["BTC-EUR"])["snapshots"], *({"pair": p, "skipped": "time_limit"} for p in cfg.dual_paper.pairs[1:])]})
    with db.connect() as conn:
        conn.execute("UPDATE market_snapshots SET timestamp = ?", ((datetime.now(timezone.utc) - timedelta(seconds=300)).isoformat(),))
    queue.ingest_result(job.id, _result(cfg.dual_paper.pairs[1:]))
    proof = verify_scan(db, job.id, cfg.dual_paper.pairs, 120)
    assert not proof.ok and any("BTC-EUR" in f for f in proof.failures)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("load_ms,read", [(3000, 4), (9000, 2)])
def test_scan_script_runs_and_stays_inside_the_webview_limit(tmp_path, load_ms, read):
    pairs = ["BTC-EUR", "ETH-EUR", "SOL-EUR", "XRP-EUR"]
    pages = {p: {"displayed_pair": p, "ticker_heading_text": f"{p} 46,703.18 Last price", "spread_text": "46,738.85 (0.04% spread)", "order_book_text": BOOK} for p in pairs}
    (tmp_path / "scan.js").write_text(compile_multi_pair_scan_script(pairs), encoding="utf-8")
    (tmp_path / "pages.json").write_text(json.dumps({"pages": pages, "load_ms": load_ms}), encoding="utf-8")
    run = subprocess.run(
        ["node", str(Path(__file__).parent / "js" / "run_scan.js"), str(tmp_path / "scan.js"), str(tmp_path / "pages.json")],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    result = json.loads(run.stdout)
    assert result["elapsed_ms"] <= SCAN_LIMIT_MS
    done = [s for s in result["snapshots"] if not s.get("skipped")]
    assert [s["pair"] for s in done] == pairs[:read] and len(result["snapshots"]) == 4
    snap = parse_snapshot_payload(done[0])
    assert (snap.best_bid, snap.best_ask) == (46730.37, 46747.34) and all(done[0]["landmarks"].values())


def test_worker_prompt_names_the_config_and_forbids_getting_past_a_login(tmp_path):
    text = worker_prompt(tmp_path, "config/other.yaml")
    assert "--config config/other.yaml browser-worker next --wait 60" in text
    assert "do not need to be logged in" in text and "Never try to get past" in text


def test_idle_worker_is_told_when_it_watches_the_wrong_database(tmp_path, capsys):
    path = tmp_path / "c.yaml"
    path.write_text(f"storage:\n  database_path: '{(tmp_path / 'x.db').as_posix()}'\nbrowser:\n  queue_dir: '{(tmp_path / 'q').as_posix()}'\n", encoding="utf-8")
    assert cli(["--config", str(path), "browser-worker", "next"]) == 0
    assert "No paper runner is working on x.db" in json.loads(capsys.readouterr().out)["message"]


# --- session runner ---------------------------------------------------------------------------------
def _worker(cfg, db, answers, delay=0.0):
    """Claims jobs as the Antigravity agent would and plays back one prepared answer per claim."""
    def work():
        time.sleep(delay)
        queue = AntigravityNativeBrowserAdapter(cfg, db).queue
        for answer in answers:
            for _ in range(200):
                claimed = queue.claim_next()
                if claimed:
                    answer(queue, claimed)
                    break
                time.sleep(0.05)
    thread = threading.Thread(target=work)
    thread.start()
    return thread


def _deliver(queue, claimed):
    queue.inbox_path(claimed["job_id"]).write_text(json.dumps(_result(claimed["pairs"])), encoding="utf-8")


def _deliver_stale(queue, claimed):
    queue.inbox_path(claimed["job_id"]).write_text(json.dumps(_result(claimed["pairs"], age_seconds=900)), encoding="utf-8")


def test_a_rejected_scan_is_repeated_within_the_same_tick(tmp_path):
    cfg, db, fx = _env(tmp_path)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=DualPaperEngine(cfg, db, fx_service=fx))
    thread = _worker(cfg, db, [_deliver_stale, _deliver])
    tick = runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False, wait_seconds=30)
    thread.join()
    assert tick["scan"]["status"] == "VALIDATED" and tick["scan"]["retries"] == 1
    assert tick["queued_browser_scan_job"] == tick["scan"]["job_id"]
    assert db.get_latest_paper_session().status != "PAUSED"  # the seven-day clock started


def test_a_scan_delivered_between_ticks_is_used_at_once(tmp_path, monkeypatch):
    cfg, db, fx = _env(tmp_path)
    cfg.browser.worker_wait_seconds = 0
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=DualPaperEngine(cfg, db, fx_service=fx))
    monkeypatch.setattr(runner.dual.news_collector, "collect_all", lambda: ([], {}))
    thread = _worker(cfg, db, [_deliver], delay=1.0)
    started = time.monotonic()
    runner.run_loop(interval_seconds=300, max_ticks=2, use_ai=False)
    thread.join()
    assert time.monotonic() - started < 120  # not the 300 s interval
    session = db.get_latest_paper_session()
    assert session.status != "PAUSED"
    assert [a.scan_validated for a in sorted(db.list_cycle_audits(session.id), key=lambda a: a.cycle_number)] == [False, True]


def test_preflight_says_what_is_missing_and_what_to_do(tmp_path):
    cfg, db, fx = _env(tmp_path)
    result = preflight(DualPaperEngine(cfg, db, fx_service=fx))
    text = " ".join(result["blockers"])
    assert not result["ready"] and "No Antigravity browser worker is active" in text and "runner is not running" in text
    assert any("worker-prompt" in step for step in result["next_steps"])


# --- research to reasoning --------------------------------------------------------------------------
def test_collector_only_database_explains_its_zero_analyses(tmp_path):
    cfg, db, _ = _env(tmp_path)
    cfg.ai.enabled = True
    db.upsert_news_event(_confirmed_event())
    status = pipeline_status(cfg, db)
    assert status["waiting_for_reasoning"] == 1 and status["analyses_by_model"] == 0
    assert "Nothing has asked the reasoning model" in status["blocked_by"][0]


def test_model_outage_is_one_state_not_an_empty_analysis_per_tick(tmp_path):
    cfg, db, fx = _env(tmp_path)
    cfg.ai.enabled = True
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(available=False))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    db.upsert_news_event(_confirmed_event())
    for _ in range(3):
        intel = dual.gather_intelligence(skip_news_fetch=True)
    assert intel["model_down"] and db.list_event_analyses() == []
    assert "Is Ollama running" in pipeline_status(cfg, db)["blocked_by"][0]


def test_waiting_event_reaches_dossier_analysis_and_thesis(tmp_path):
    cfg, db, fx = _env(tmp_path)
    cfg.ai.enabled = True
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    db.upsert_news_event(_confirmed_event())
    dual.gather_intelligence(skip_news_fetch=True, analyze=False)
    assert db.list_event_analyses() == []
    dual.gather_intelligence(skip_news_fetch=True)
    status = pipeline_status(cfg, db)
    assert status["waiting_for_reasoning"] == 0 and status["analyses_by_model"] == 1 and status["stored_dossiers"] == 1
    assert sum(status["theses_by_status"].values()) == 1


def test_impact_sign_follows_the_stated_direction(tmp_path):
    cfg, db, _ = _env(tmp_path)
    cfg.ai.enabled = True
    payload = json.loads(json.dumps(_valid_ai_payload()))
    rows = payload["asset_impacts"]
    first = next(iter(rows.values())) if isinstance(rows, dict) else rows[0]
    first.update({"direction": "BEARISH", "impact_score": 0.7})
    engine = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=payload))  # type: ignore[arg-type]
    analysis, _ = engine.analyze_and_decide(_confirmed_event(), {}, {})
    assert next(i for i in analysis.asset_impacts if i.direction == "BEARISH").impact_score == -0.7


# --- old paper orders -------------------------------------------------------------------------------
def _legacy_db(path: Path) -> None:
    """The orders table as the first version created it, holding the row found in the live database."""
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE orders (id TEXT PRIMARY KEY, proposal_id TEXT, idempotency_key TEXT NOT NULL, mode TEXT NOT NULL, pair TEXT NOT NULL,"
            " side TEXT NOT NULL, order_type TEXT NOT NULL, requested_price REAL NOT NULL, requested_base_qty REAL NOT NULL,"
            " requested_quote_amount REAL NOT NULL, executed_price REAL, executed_base_qty REAL, fees_quote REAL NOT NULL DEFAULT 0,"
            " slippage_pct REAL NOT NULL DEFAULT 0, status TEXT NOT NULL, exchange_order_ref TEXT, error_message TEXT,"
            " created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        at = "2026-12-31T19:31:36+00:00"
        for oid, mode, ref in (("ord_old", "PAPER", "PAPER-sim_1"), ("ord_live", "LIVE", "RX-1"), ("ord_odd", "PAPER", "RX-2")):
            conn.execute(
                "INSERT INTO orders VALUES (?, 'sig', ?, ?, 'XRP-USD', 'SELL', 'limit', 0.7364, 678.97881586, 500, 0.7364, 678.97881586, 0, 0, 'FILLED', ?, NULL, ?, ?)",
                (oid, oid, mode, ref, at, at),
            )


def test_old_paper_order_is_completed_once_and_others_are_left_alone(tmp_path):
    path = tmp_path / "old.db"
    _legacy_db(path)
    db = Database(path)
    old = db.get_order("ord_old")
    assert old.is_simulated and old.filled_quote_amount == pytest.approx(500.0, abs=0.01)
    assert old.remaining_base_qty == 0.0 and old.lifecycle_state == "RECONCILED"
    for untouched in ("ord_live", "ord_odd"):  # not simulated beyond doubt
        row = db.get_order(untouched)
        with db.connect() as conn:
            assert conn.execute("SELECT is_simulated, filled_quote_amount FROM orders WHERE id = ?", (row.id,)).fetchone()[:] == (0, 0.0)
    Database(path)
    with db.connect() as conn:
        repairs = conn.execute("SELECT row_id, before_json FROM data_repairs").fetchall()
    assert [r[0] for r in repairs] == ["ord_old"] and json.loads(repairs[0][1])["is_simulated"] == 0


def test_a_new_paper_order_cannot_be_stored_as_real(tmp_path):
    db = Database(tmp_path / "n.db")
    order = OrderRecord(idempotency_key="k", mode="PAPER", pair="BTC-USD", side="BUY", order_type="market", requested_price=1, requested_base_qty=1, requested_quote_amount=1)
    db.save_order(order)
    assert db.get_order(order.id).is_simulated


def test_book_check_finds_the_sale_of_coins_never_held(tmp_path):
    path = tmp_path / "old.db"
    _legacy_db(path)
    db = Database(path)
    with db.connect() as conn:
        conn.execute("DELETE FROM orders WHERE id != 'ord_old'")
        conn.execute(
            "INSERT INTO trades(id, order_id, mode, pair, side, entry_price, quantity_base, notional_quote, fees_quote, pnl_quote, pnl_pct, status, strategy_version, reason, opened_at)"
            " VALUES ('t', 'ord_old', 'PAPER', 'XRP-USD', 'SELL', 0.7364, 678.97881586, 500, 0, 0, 0, 'OPEN', 'v1', '', ?)", (utc_now_iso(),),
        )
    db.set_state("paper_cash_usd", "10500.0")
    books = reconcile_paper_books(db, 10_000.0)
    assert [i["code"] for i in books["issues"]] == ["SOLD_WITHOUT_HOLDING"] and books["cash_without_source_usd"] == 500.0
    assert db.get_state("paper_cash_usd") == "10500.0"  # reported, never changed
    db.set_state("paper_cash_usd", "9000")
    assert "CASH_MISMATCH" in [i["code"] for i in reconcile_paper_books(db, 10_000.0)["issues"]]


# --- news sources -----------------------------------------------------------------------------------
def _collect(tmp_path, monkeypatch, handler, fallbacks=()):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "news.db")
    db = Database(tmp_path / "news.db")
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return handler(request)

    real = httpx.AsyncClient
    monkeypatch.setattr(news.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(answer), **kw))
    source = NewsFeedSource("CoinDesk", "https://www.coindesk.com/rss", "crypto_institutional", 0.8, fallback_urls=list(fallbacks))
    return cfg, db, news.NewsCollector(cfg, db, sources=[source]), asked


def _cooldown_seconds(db) -> float:
    until = datetime.fromisoformat(db.get_news_source_health("CoinDesk")["cooldown_until"])
    return (until - datetime.now(timezone.utc)).total_seconds()


def test_bot_check_is_left_alone_for_a_day_and_shown_as_blocked(tmp_path, monkeypatch):
    page = httpx.Response(429, headers={"x-vercel-mitigated": "challenge", "content-type": "text/html"}, text="<title>Vercel Security Checkpoint</title>")
    cfg, db, collector, asked = _collect(tmp_path, monkeypatch, lambda r: page, ["https://www.coindesk.com/other"])
    collector.collect_all()
    collector.collect_all()
    assert asked == ["https://www.coindesk.com/rss"]  # no second address on that site, no retry
    assert _cooldown_seconds(db) > 86_000
    assert next(h for h in source_health(cfg, db) if h["name"] == "CoinDesk")["state"] == "BLOCKED"


def test_rate_limit_waits_longer_each_time_and_recovers(tmp_path, monkeypatch):
    feed = "<rss version='2.0'><channel><item><title>Fed</title><link>https://x/1</link></item></channel></rss>"
    answers = [httpx.Response(429, headers={"Retry-After": "5"})] * 3 + [httpx.Response(200, text=feed)]
    _, db, collector, asked = _collect(tmp_path, monkeypatch, lambda r: answers[len(asked) - 1], ["https://www.coindesk.com/other"])
    waits = []
    for _ in range(3):
        collector.collect_all()
        waits.append(_cooldown_seconds(db))
        db.upsert_news_source_health("CoinDesk", len(waits), "http_429", "http_429", cooldown_until=utc_now_iso())
    assert waits[0] > 50 and waits[1] > 110 and waits[2] > 230  # the 5 s from the server never shortens it
    items, _ = collector.collect_all()
    assert len(items) == 1 and db.get_news_source_health("CoinDesk")["consecutive_failures"] == 0 and len(asked) == 4


def test_long_retry_after_is_honoured_and_backoff_is_capped():
    assert news.compute_backoff_seconds(1, retry_after="20000") == 20000.0
    assert news.compute_backoff_seconds(50, rng=random.Random(1)) <= news.MAX_BACKOFF_SECONDS * 1.15


def test_web_page_instead_of_a_feed_is_a_failure(tmp_path, monkeypatch):
    _, db, collector, _ = _collect(tmp_path, monkeypatch, lambda r: httpx.Response(200, text="<!DOCTYPE html><p>moved<br></html>"))
    collector.collect_all()
    assert db.get_news_source_health("CoinDesk")["last_status"] == "not_a_feed"
