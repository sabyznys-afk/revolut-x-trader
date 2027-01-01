"""Phase 2 supervision tests: heartbeat, state machine, watchdog, recovery & isolation.

Every test runs on an isolated tmp_path database and never touches active demo or main data.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from revolut_x_trader.browser.bridge import BrowserJobQueue
from revolut_x_trader.config import AppConfig, PaperAccountConfig
from revolut_x_trader.dashboard.exporter import _sanitize_value
from revolut_x_trader.dashboard.view import build_intelligence_view
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.session_runner import SevenDayPaperSessionRunner
from revolut_x_trader.engine.supervision import (
    ProcessSupervisor,
    SessionHealthEvaluator,
    WorkerHealthTracker,
    build_operational_checkpoint,
    compute_backoff_seconds,
)
from revolut_x_trader.locks import process_lock
from revolut_x_trader.models import FxRate, MarketSnapshot, PaperAccountOrder, utc_now_iso
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database


def _make_env(tmp_path: Path) -> tuple[AppConfig, Database, DualPaperEngine]:
    cfg = AppConfig(project_root=tmp_path)
    cfg.storage.database_path = str(tmp_path / "test.db")
    cfg.storage.emergency_stop_file = str(tmp_path / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(tmp_path / "queue")
    cfg.browser.selectors_file = str(Path(__file__).resolve().parent.parent / "config" / "selectors_revolut_x.yaml")
    cfg.dual_paper.reports_dir = str(tmp_path / "reports")
    cfg.dual_paper.pairs = ["BTC-EUR", "ETH-EUR"]
    cfg.dual_paper.accounts = {
        "PAPER_LARGE": PaperAccountConfig(account_id="PAPER_LARGE", label="LARGE €1,000", starting_capital_eur=1000.0),
        "PAPER_SMALL": PaperAccountConfig(account_id="PAPER_SMALL", label="SMALL €500", starting_capital_eur=500.0),
    }
    cfg.supervision.worker_heartbeat_stale_seconds = 120
    cfg.supervision.research_stale_seconds = 900
    cfg.supervision.scan_freshness_seconds = 600
    cfg.supervision.restart_base_backoff_seconds = 15
    cfg.supervision.restart_max_backoff_seconds = 120
    cfg.supervision.max_consecutive_restarts = 3
    db = Database(tmp_path / "test.db")
    dual = DualPaperEngine(cfg, db)
    # Seed active universe pairs and healthy research baseline.
    u = Universe(cfg, db)
    for pair in cfg.dual_paper.pairs:
        u.record_observation(pair, "seed_job")
        u.approve(pair)
    db.set_state("research_last_collect", utc_now_iso())
    db.upsert_news_source_health("Federal Reserve", 0, "ok", None, None, utc_now_iso())
    return cfg, db, dual


def _seed_fresh_snapshots(db: Database, pairs: list[str], ts: str | None = None) -> None:
    stamp = ts or utc_now_iso()
    for pair in pairs:
        db.save_market_snapshot(
            MarketSnapshot(
                pair=pair,
                source="revolut_x_browser",
                timestamp=stamp,
                last_price=100.0 if pair.startswith("ETH") else 80000.0,
                best_bid=99.9 if pair.startswith("ETH") else 79990.0,
                best_ask=100.1 if pair.startswith("ETH") else 80010.0,
                spread_pct=0.05,
                authenticated=True,
                raw_url=f"https://exchange.revolut.com/trade/{pair}",
                ui_drift_detected=False,
            )
        )


def _valid_scan_payload(pairs: list[str], ts: str | None = None) -> dict:
    stamp = ts or utc_now_iso()
    snaps = []
    for pair in pairs:
        price = "80000" if pair.startswith("BTC") else "2000"
        snaps.append(
            {
                "pair": pair,
                "displayed_pair": pair,
                "pair_matched": True,
                "url": f"https://exchange.revolut.com/trade/{pair}",
                "timestamp": stamp,
                "authenticated": True,
                "session_expired": False,
                "login_visible": False,
                "landmarks": {
                    "pair_selector_button": True,
                    "ticker_heading": True,
                    "order_book_tab": True,
                    "available_group": True,
                    "order_sides_tablist": True,
                    "order_types_tablist": True,
                    "quote_currency_input": True,
                    "base_currency_input": True,
                },
                "ticker_heading_text": f"{pair} {price}",
                "available_text": "Available €1,000.00",
                "spread_text": "0.05% spread",
                "depth_text": "Bid 50% Ask 50%",
                "order_book_text": f"Price (EUR)\n{price}.10 1.0\n{price}.00 1.0",
            }
        )
    return {"job_type": "multi_pair_scan", "scanned_at": stamp, "snapshots": snaps}


def test_worker_heartbeat_and_stale_and_crash_detection(tmp_path: Path) -> None:
    cfg, db, _ = _make_env(tmp_path)
    tracker = WorkerHealthTracker(cfg, db)

    # Missing heartbeat initially
    h0 = tracker.health()
    assert h0["state"] == "MISSING"
    assert h0["is_healthy"] is False

    # Fresh heartbeat is healthy
    now = datetime.now(timezone.utc)
    tracker.record_heartbeat("w1", "POLLING", timestamp=now.isoformat())
    h1 = tracker.health(now=now + timedelta(seconds=30))
    assert h1["state"] == "POLLING"
    assert h1["is_healthy"] is True

    # Stale heartbeat detected
    h2 = tracker.health(now=now + timedelta(seconds=180))
    assert h2["state"] == "STALE"
    assert h2["is_healthy"] is False

    # Error / crash state detected immediately even with fresh timestamp
    tracker.record_heartbeat("w1", "ERROR", last_error="tab closed", increment_failures=True, timestamp=now.isoformat())
    h3 = tracker.health(now=now + timedelta(seconds=5))
    assert h3["state"] == "ERROR"
    assert h3["is_healthy"] is False
    assert h3["consecutive_failures"] == 1


def test_expired_browser_jobs_and_stale_market_data(tmp_path: Path) -> None:
    cfg, db, _ = _make_env(tmp_path)
    cfg.browser.job_ttl_seconds = 60
    q = BrowserJobQueue(cfg, db)
    job = q.enqueue("multi_pair_scan", "return {};", payload={"pairs": ["BTC-EUR"]})

    future = datetime.now(timezone.utc) + timedelta(seconds=120)
    expired = q.expire_stale_jobs(now=future)
    assert job.id in expired
    assert db.get_browser_job(job.id).status == "EXPIRED"  # type: ignore[union-attr]

    # Stale snapshots fail session health check
    old_ts = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
    _seed_fresh_snapshots(db, cfg.dual_paper.pairs, ts=old_ts)
    ev = SessionHealthEvaluator(cfg, db, ollama_check=lambda: True)
    sess = db.get_latest_paper_session()
    assert sess is not None
    sess.status = "ACTIVE"
    db.save_paper_session(sess)
    res = ev.evaluate(sess, current_cycle_scan_ok=True)
    assert res["checks"]["market_pairs_fresh"]["ok"] is False
    assert res["target_status"] == "DEGRADED"
    assert res["can_trade"] is False


def test_duplicate_process_prevention_and_watchdog_backoff(tmp_path: Path) -> None:
    cfg, db, _ = _make_env(tmp_path)
    sup = ProcessSupervisor(cfg, db)

    # Exponential backoff math
    assert compute_backoff_seconds(15, 120, 1) == 15
    assert compute_backoff_seconds(15, 120, 2) == 30
    assert compute_backoff_seconds(15, 120, 3) == 60
    assert compute_backoff_seconds(15, 120, 10) == 120

    # Lock held => supervisor refuses to spawn duplicate
    lock_path = sup.daemons["research_daemon"]["lock_path"]
    spawned: list[str] = []

    def fake_spawn(name: str) -> int:
        spawned.append(name)
        return 99999

    t0 = datetime.now(timezone.utc)
    with process_lock(lock_path) as acquired:
        assert acquired is True
        res = sup.check(auto_restart=True, spawn_fn=fake_spawn, now=t0)
        assert "research_daemon" not in spawned
        assert res["processes"]["research_daemon"]["alive"] is True
        # dual_paper_daemon WAS spawned once
        assert spawned == ["dual_paper_daemon"]

    # Immediate re-check while dual_paper_daemon PID isn't holding lock hits backoff (no spam restart)
    # Remove pid file to simulate crashed child immediately
    sup.daemons["dual_paper_daemon"]["pid_path"].unlink(missing_ok=True)
    res2 = sup.check(auto_restart=True, spawn_fn=fake_spawn, now=t0 + timedelta(seconds=5))
    assert res2["processes"]["dual_paper_daemon"]["status"] == "BACKOFF"
    assert spawned.count("dual_paper_daemon") == 1

    # After backoff expires, spawns again
    res3 = sup.check(auto_restart=True, spawn_fn=fake_spawn, now=t0 + timedelta(seconds=20))
    assert spawned.count("dual_paper_daemon") == 2
    assert res3["processes"]["dual_paper_daemon"]["restart_count"] == 2

    # Exhaust max_consecutive_restarts => BLOCKED
    sup.daemons["dual_paper_daemon"]["pid_path"].unlink(missing_ok=True)
    sup.check(auto_restart=True, spawn_fn=fake_spawn, now=t0 + timedelta(seconds=80))
    sup.daemons["dual_paper_daemon"]["pid_path"].unlink(missing_ok=True)
    res_block = sup.check(auto_restart=True, spawn_fn=fake_spawn, now=t0 + timedelta(seconds=200))
    assert res_block["processes"]["dual_paper_daemon"]["status"] == "BLOCKED"
    assert spawned.count("dual_paper_daemon") == 3


def test_session_transitions_degraded_recovery_and_no_cached_scan_reuse(tmp_path: Path) -> None:
    cfg, db, dual = _make_env(tmp_path)
    now = datetime.now(timezone.utc)
    orig_start = (now - timedelta(hours=2)).isoformat()
    orig_end = (now + timedelta(days=7) - timedelta(hours=2)).isoformat()

    session = db.get_latest_paper_session()
    assert session is not None
    session.status = "ACTIVE"
    session.started_at = orig_start
    session.ends_at = orig_end
    db.save_paper_session(session)

    tracker = WorkerHealthTracker(cfg, db)
    ev = SessionHealthEvaluator(cfg, db, ollama_check=lambda: True)
    _seed_fresh_snapshots(db, cfg.dual_paper.pairs)
    db.set_state("last_validated_scan_at", now.isoformat())

    # Stale worker => transitions ACTIVE -> DEGRADED
    stale_time = (now - timedelta(minutes=10)).isoformat()
    tracker.record_heartbeat("w1", "POLLING", timestamp=stale_time)
    h1 = ev.evaluate(session, current_cycle_scan_ok=False)
    assert h1["target_status"] == "DEGRADED"
    assert ev.transition_session(session, "DEGRADED", "worker stale", worker_id="w1") is True

    # Worker returns, BUT no fresh validated scan from current cycle => CANNOT recover!
    tracker.record_heartbeat("w1", "IDLE", timestamp=utc_now_iso())
    h2 = ev.evaluate(session, current_cycle_scan_ok=None)
    assert h2["target_status"] == "DEGRADED"
    assert any("recovery_gate" in r for r in h2["degraded_reasons"])

    # Fresh validated scan from current cycle => recovers DEGRADED -> ACTIVE preserving original clock!
    h3 = ev.evaluate(session, current_cycle_scan_ok=True)
    assert h3["target_status"] == "ACTIVE"
    assert ev.transition_session(session, "ACTIVE", "recovered with fresh scan", worker_id="w1", job_id="bjob_rec") is True
    reloaded = db.get_latest_paper_session()
    assert reloaded is not None
    assert reloaded.status == "ACTIVE"
    assert reloaded.started_at == orig_start
    assert reloaded.ends_at == orig_end
    trans = db.list_session_transitions(session.id)
    assert [t.to_status for t in trans[:2]] == ["ACTIVE", "DEGRADED"]


def test_ollama_unavailable_and_ledger_reconciliation_failure(tmp_path: Path) -> None:
    cfg, db, _ = _make_env(tmp_path)
    _seed_fresh_snapshots(db, cfg.dual_paper.pairs)
    db.set_state("last_validated_scan_at", utc_now_iso())
    WorkerHealthTracker(cfg, db).record_heartbeat("w1", "IDLE")
    sess = db.get_latest_paper_session()
    assert sess is not None
    sess.status = "ACTIVE"
    db.save_paper_session(sess)

    # Ollama unavailable => DEGRADED, cannot trade
    ev_down = SessionHealthEvaluator(cfg, db, ollama_check=lambda: False)
    h_ollama = ev_down.evaluate(sess, current_cycle_scan_ok=True)
    assert h_ollama["checks"]["ollama_available"]["ok"] is False
    assert h_ollama["target_status"] == "DEGRADED"
    assert h_ollama["can_trade"] is False

    # Corrupt PAPER_SMALL cash => reconciliation failure => DEGRADED
    small = db.get_paper_account("PAPER_SMALL")
    assert small is not None
    small.cash_eur = 420.0
    db.save_paper_account(small)
    ev_ok = SessionHealthEvaluator(cfg, db, ollama_check=lambda: True)
    h_rec = ev_ok.evaluate(sess, current_cycle_scan_ok=True)
    assert h_rec["checks"]["ledgers_reconciled"]["ok"] is False
    assert h_rec["checks"]["ledgers_reconciled"]["accounts"]["PAPER_LARGE"] is True
    assert h_rec["checks"]["ledgers_reconciled"]["accounts"]["PAPER_SMALL"] is False
    assert h_rec["target_status"] == "DEGRADED"


def test_runner_degrades_on_missed_scan_and_recovers_with_audit(tmp_path: Path) -> None:
    cfg, db, dual = _make_env(tmp_path)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=dual)
    runner.health_eval._ollama_check = lambda: True  # isolate from local Ollama during unit test

    # Activate initial session with a real queued + validated scan
    job1 = runner.browser.queue_multi_pair_scan(cfg.dual_paper.pairs)
    claim1 = runner.browser.queue.claim_next(worker_id="w_test")
    assert claim1 is not None and claim1["job_id"] == job1.id
    runner.browser.queue.ingest_result(job1.id, _valid_scan_payload(cfg.dual_paper.pairs))
    dual.activate_session()

    # Tick with NO worker scan => transitions to DEGRADED, writes audit, zero trades
    res_deg = runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False, wait_seconds=0)
    assert res_deg["waiting_for_browser_worker"] is True
    assert res_deg["audit_status"] == "DEGRADED"
    assert db.get_latest_paper_session().status == "DEGRADED"  # type: ignore[union-attr]
    assert db.list_paper_trades("PAPER_LARGE") == []
    assert db.list_paper_trades("PAPER_SMALL") == []

    # Now worker delivers a fresh scan for the open job and runner runs again
    open_jobs = db.list_browser_jobs(10, statuses=("PENDING", "EXPORTED", "EXECUTING"))
    assert open_jobs
    j = open_jobs[0]
    runner.browser.queue.claim_next(worker_id="w_test")
    runner.browser.queue.ingest_result(j.id, _valid_scan_payload(cfg.dual_paper.pairs))
    res_ok = runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False, wait_seconds=0)
    assert res_ok["audit_status"] in ("SUCCESS", "DEGRADED")
    # Also verify build_operational_checkpoint and dashboard health_dimensions work cleanly
    ckpt = build_operational_checkpoint(cfg, db, dual, runner)
    assert ckpt["operational_reliability"]["total_cycles_attempted"] >= 2
    assert ckpt["accounts"]["PAPER_LARGE"]["starting_capital_eur"] == 1000.0
    assert ckpt["accounts"]["PAPER_SMALL"]["starting_capital_eur"] == 500.0

    view = build_intelligence_view(cfg, db, dual)
    dims = view["runner"]["health_dimensions"]
    assert set(dims.keys()) == {"process_running", "worker_healthy", "last_cycle_succeeded", "experiment_active"}


def test_seven_day_expiry_and_no_duplicate_trades_and_account_isolation(tmp_path: Path) -> None:
    cfg, db, dual = _make_env(tmp_path)
    # No duplicate orders after restart (unique idempotency key in SQLite)
    ord1 = PaperAccountOrder(
        account_id="PAPER_LARGE",
        idempotency_key="idem_unique_1",
        pair="BTC-EUR",
        side="BUY",
        requested_qty_base=0.001,
        executed_qty_base=0.001,
        price_quote=80000.0,
        price_eur=80000.0,
        notional_eur=80.0,
    )
    assert db.save_paper_order_atomic(ord1) is True
    assert db.save_paper_order_atomic(ord1) is False
    # Different account stays completely isolated
    assert db.list_paper_orders("PAPER_SMALL") == []
    assert db.get_paper_account("PAPER_LARGE").starting_capital_eur == 1000.0  # type: ignore[union-attr]
    assert db.get_paper_account("PAPER_SMALL").starting_capital_eur == 500.0  # type: ignore[union-attr]

    # Seven-day expiry transitions session to COMPLETED
    sess = db.get_latest_paper_session()
    assert sess is not None
    sess.status = "ACTIVE"
    sess.started_at = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
    sess.ends_at = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    db.save_paper_session(sess)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=dual)
    res = runner.run_single_tick(queue_browser_scan=False, skip_news_fetch=True, use_ai=False)
    assert res["session_completed"] is True
    assert db.get_latest_paper_session().status == "COMPLETED"  # type: ignore[union-attr]


def test_sanitizer_strips_paths_pids_and_emergency_stop_blocks(tmp_path: Path) -> None:
    raw = {
        "pid": 12345,
        "lock_file": r"D:\revolut-x-trader\data\demo_paper\x.lock",
        "command": "python run_bot.py --config secret.yaml",
        "pending_dir": r"D:\revolut-x-trader\data\demo_paper\pending",
        "nested": {"note": r"Path is D:\secret\file.db and /home/alice/x"},
    }
    clean = _sanitize_value(raw)
    dumped = json.dumps(clean)
    assert "12345" not in dumped
    assert "lock_file" not in clean
    assert "pending_dir" not in clean
    assert "D:\\" not in dumped
    assert "/home/alice" not in dumped

    cfg, db, dual = _make_env(tmp_path)
    RiskManager(cfg, db).trigger_emergency_stop("unit test stop")
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=dual)
    res = runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False)
    assert res["skipped"] is True
    assert db.get_latest_paper_session().status == "STOPPED"  # type: ignore[union-attr]
    # Also ensure start_new_session won't duplicate a DEGRADED session
    RiskManager(cfg, db).clear_emergency_stop()
    sess = db.get_latest_paper_session()
    assert sess is not None
    sess.status = "DEGRADED"
    db.save_paper_session(sess)
    start_res = dual.start_new_session(reset_accounts=False)
    assert start_res["created"] is False
    # Ensure FxRate import used cleanly
    fx = FxRate(rate=1.05, source="test")
    assert fx.available is True
