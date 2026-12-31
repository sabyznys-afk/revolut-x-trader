import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest

from revolut_x_trader.browser.bridge import AntigravityNativeBrowserAdapter, BrowserJobQueue
from revolut_x_trader.browser.reconciliation import PortfolioReconciler
from revolut_x_trader.config import load_config
from revolut_x_trader.engine.lifecycle import InvalidLifecycleTransitionError, OrderLifecycleManager
from revolut_x_trader.models import MarketSnapshot, PortfolioState, Position, TradeProposal
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "revolut_x_fixtures.json").read_text(encoding="utf-8"))


def _make_env(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "lc.db")
    cfg.storage.emergency_stop_file = str(tmp_path / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(tmp_path / "queue")
    cfg.live_trading.enabled = True
    cfg.live_trading.user_acknowledged_risks = True
    cfg.live_risk_limits.max_trade_amount_usd = 500.0
    cfg.live_risk_limits.max_daily_loss_usd = 200.0
    cfg.live_risk_limits.max_total_exposure_usd = 2000.0
    cfg.live_risk_limits.max_open_positions = 2
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    adapter = AntigravityNativeBrowserAdapter(cfg, db)
    lifecycle = OrderLifecycleManager(db, browser_adapter=adapter, max_slippage_pct=0.35)
    return cfg, db, adapter, lifecycle


def _proposal(pair="BTC-USD", side="BUY", qty_usd=200.0, price=49180.0, key="idem_lc_1"):
    return TradeProposal(
        pair=pair,
        side=side,
        order_type="limit",
        entry_price=price,
        trade_size_quote=qty_usd,
        trade_size_base=round(qty_usd / price, 8),
        expected_target=price * 1.04,
        stop_loss=price * 0.98,
        expected_fees=0.0,
        expected_risk_reward=2.0,
        technical_confirmation="Trend confirmed",
        reason="Lifecycle test",
        confidence_score=0.8,
        idempotency_key=key,
    )


def test_full_lifecycle_never_treats_submitted_as_filled(tmp_path):
    cfg, db, adapter, lifecycle = _make_env(tmp_path)
    db.set_state("browser_authenticated", "true")
    db.set_state("ui_drift_detected", "false")
    prop = _proposal()
    db.save_signal(prop)

    # Reserve -> RISK_APPROVED
    created, order = lifecycle.reserve_proposal(prop, mode="LIVE")
    assert created and order.lifecycle_state == "RISK_APPROVED"

    # Cannot jump straight from RISK_APPROVED to submission without PREVIEW_VALIDATED
    with pytest.raises(InvalidLifecycleTransitionError):
        lifecycle.queue_submission(order, prop)

    # Queue preview -> PREVIEW_PENDING
    order, pjob = lifecycle.queue_preview(order, prop)
    assert order.lifecycle_state == "PREVIEW_PENDING"
    assert order.preview_job_id == pjob.id

    # Ingest valid preview -> PREVIEW_VALIDATED
    res = lifecycle.process_preview_result(
        order.id,
        {
            "ok": True,
            "pair": "BTC-USD",
            "side": "BUY",
            "order_type": "limit",
            "preview": {
                "quantity_text": f"{prop.trade_size_base} BTC",
                "reference_price_text": "$49,180.00",
                "amount_text": "$200.00",
                "fee_text": "$0.00",
                "available_text": "$1,000.00",
                "authenticated": True,
            },
        },
        browser_job_id=pjob.id,
    )
    assert res["ok"] is True
    order = db.get_order(order.id)
    assert order.lifecycle_state == "PREVIEW_VALIDATED"

    # Queue submission -> SUBMISSION_PENDING
    order, sjob = lifecycle.queue_submission(order, prop)
    assert order.lifecycle_state == "SUBMISSION_PENDING"
    assert order.submit_job_id == sjob.id

    # SUBMITTED_CHECK_REQUIRED with NO matching order row -> TIMEOUT_UNRECONCILED (NOT FILLED!)
    sub_res = lifecycle.process_submission_result(
        order.id,
        {
            "ok": True,
            "status": "SUBMITTED_CHECK_REQUIRED",
            "clicked_button": "Buy BTC",
            "open_order_rows": [],
            "order_history_rows": [],
        },
        browser_job_id=sjob.id,
    )
    assert sub_res["status"] == "TIMEOUT_UNRECONCILED"
    order = db.get_order(order.id)
    assert order.lifecycle_state == "TIMEOUT_UNRECONCILED"
    assert order.reconcile_job_id is not None
    assert len(db.list_trades(mode="LIVE")) == 0

    # Timeout reconciliation finds PARTIALLY_FILLED -> then FILLED -> RECONCILED
    rec1 = lifecycle.process_reconciliation_result(
        order.id,
        {
            "ok": True,
            "open_order_rows": [
                f"RX9001 BTC-USD BUY LIMIT {prop.trade_size_base * 0.5:.8f}/{prop.trade_size_base:.8f} @ $49,180.00 Partially filled fee $0.09"
            ],
        },
    )
    assert rec1["status"] == "PARTIALLY_FILLED"

    rec2 = lifecycle.process_reconciliation_result(
        order.id,
        {
            "ok": True,
            "order_history_rows": [
                f"RX9001 BTC-USD BUY LIMIT {prop.trade_size_base:.8f} BTC @ $49,180.00 Filled fee $0.18"
            ],
        },
    )
    assert rec2["status"] == "FILLED"
    order = db.get_order(order.id)
    assert order.lifecycle_state == "RECONCILED"
    assert order.status == "FILLED"
    assert len(db.list_trades(mode="LIVE")) == 1

    # Verify every state transition persisted
    states = [t.to_state for t in db.list_order_transitions(order.id)]
    assert states == [
        "PROPOSED",
        "RISK_APPROVED",
        "PREVIEW_PENDING",
        "PREVIEW_VALIDATED",
        "SUBMISSION_PENDING",
        "SUBMITTED",
        "TIMEOUT_UNRECONCILED",
        "PARTIALLY_FILLED",
        "FILLED",
        "RECONCILED",
    ]


def test_duplicate_orders_blocked_under_concurrency(tmp_path):
    cfg, db, _, lifecycle = _make_env(tmp_path)
    prop = _proposal(key="concurrent_idem_key")
    db.save_signal(prop)

    def worker(_):
        mgr = OrderLifecycleManager(db)
        created, _ = mgr.reserve_proposal(prop, mode="LIVE")
        return created

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(worker, range(6)))

    assert results.count(True) == 1
    assert results.count(False) == 5
    assert len(db.list_orders(mode="LIVE")) == 1


def test_cycle_lock_blocks_overlapping_runs(tmp_path):
    _, db, _, _ = _make_env(tmp_path)
    assert db.acquire_lock("trading_cycle", "cli_proc", ttl_seconds=60) is True
    assert db.acquire_lock("trading_cycle", "dash_proc", ttl_seconds=60) is False
    db.release_lock("trading_cycle", "cli_proc")
    assert db.acquire_lock("trading_cycle", "dash_proc", ttl_seconds=60) is True


def test_portfolio_reconciliation_preserves_snapshot_on_missing_or_expired(tmp_path):
    cfg, db, _, _ = _make_env(tmp_path)
    reconciler = PortfolioReconciler(db)

    # First reconcile valid snapshot with BTC holding and open order
    db.upsert_position(Position(pair="BTC-USD", mode="LIVE", quantity_base=0.01, avg_entry_price=49000.0, current_price=49180.0))
    ok_rep = reconciler.reconcile(FIXTURES["authenticated_portfolio_ok"])
    # Open order RX1001 is untracked locally -> DISCREPANCY flags LIVE suspended
    assert ok_rep.status == "DISCREPANCY"
    assert ok_rep.live_suspended is True
    assert any(d["type"] == "UNTRACKED_OPEN_ORDER" for d in ok_rep.discrepancies)
    saved_pf = db.get_latest_portfolio("LIVE")
    assert saved_pf is not None and saved_pf.cash_quote_usd == 1250.50

    # Session expired -> MUST preserve previous snapshot and suspend LIVE
    exp_rep = reconciler.reconcile(FIXTURES["session_expired_portfolio"])
    assert exp_rep.status == "SESSION_EXPIRED"
    assert exp_rep.preserved_previous_snapshot is True
    assert exp_rep.live_suspended is True
    assert db.get_latest_portfolio("LIVE").cash_quote_usd == 1250.50

    # Missing balances -> MUST preserve previous snapshot and suspend LIVE
    miss_rep = reconciler.reconcile(FIXTURES["missing_balances_portfolio"])
    assert miss_rep.status == "INCOMPLETE"
    assert miss_rep.preserved_previous_snapshot is True
    assert db.get_latest_portfolio("LIVE").cash_quote_usd == 1250.50


def test_spot_sell_flat_and_insufficient_inventory_blocked(tmp_path):
    cfg, db, _, _ = _make_env(tmp_path)
    rm = RiskManager(cfg, db)
    snap = MarketSnapshot(pair="BTC-USD", last_price=49180.0, spread_pct=0.02, timestamp=datetime.now(timezone.utc).isoformat())

    # Flat SELL blocked
    pf_flat = PortfolioState(mode="PAPER", cash_quote_usd=10000.0, total_equity_usd=10000.0, balances={"USD": 10000.0})
    dec_flat = rm.evaluate_proposal(_proposal(side="SELL", qty_usd=200.0, key="sell_flat"), "PAPER", snap, pf_flat)
    assert not dec_flat.approved
    assert any("flat" in r.lower() for r in dec_flat.reasons)

    # Insufficient base inventory blocked
    pf_small = PortfolioState(
        mode="PAPER",
        cash_quote_usd=9900.0,
        total_equity_usd=10000.0,
        balances={"USD": 9900.0, "BTC": 0.001},
        positions=[Position(pair="BTC-USD", mode="PAPER", quantity_base=0.001, avg_entry_price=49000.0, current_price=49180.0)],
    )
    dec_insuff = rm.evaluate_proposal(_proposal(side="SELL", qty_usd=200.0, key="sell_insuff"), "PAPER", snap, pf_small)
    assert not dec_insuff.approved
    assert any("insufficient unreserved" in r.lower() for r in dec_insuff.reasons)
