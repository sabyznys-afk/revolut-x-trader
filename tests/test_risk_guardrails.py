from datetime import datetime, timedelta, timezone

import pytest

from revolut_x_trader.config import load_config
from revolut_x_trader.models import MarketSnapshot, OrderRecord, PortfolioState, Position, TradeProposal
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database


def _make_cfg(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "test.db")
    cfg.storage.emergency_stop_file = str(tmp_path / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(tmp_path / "queue")
    return cfg


def _sample_proposal(pair="BTC-USD", side="BUY", size=200.0, entry=50000.0, rr=2.0, key="idem1"):
    return TradeProposal(
        pair=pair,
        side=side,
        order_type="limit",
        entry_price=entry,
        trade_size_quote=size,
        trade_size_base=size / entry,
        expected_target=entry * 1.04,
        stop_loss=entry * 0.98,
        expected_fees=0.2,
        expected_risk_reward=rr,
        technical_confirmation="EMA20>EMA50, MACD>0",
        reason="Test signal",
        confidence_score=0.75,
        idempotency_key=key,
    )


def _fresh_snap(pair="BTC-USD", price=50000.0, spread=0.05, drift=False):
    return MarketSnapshot(
        pair=pair,
        last_price=price,
        best_bid=price * (1 - spread / 200),
        best_ask=price * (1 + spread / 200),
        spread_pct=spread,
        timestamp=datetime.now(timezone.utc).isoformat(),
        ui_drift_detected=drift,
    )


def test_live_mode_locked_by_default(tmp_path):
    cfg = _make_cfg(tmp_path)
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    rm = RiskManager(cfg, db)
    assert not cfg.can_enable_live_mode()
    blockers = cfg.live_activation_blockers()
    assert any("max_trade_amount_usd" in b for b in blockers)
    assert any("live_trading.enabled" in b for b in blockers)

    pf = PortfolioState(mode="LIVE", cash_quote_usd=1000.0, total_equity_usd=1000.0)
    dec = rm.evaluate_proposal(_sample_proposal(), "LIVE", _fresh_snap(), pf)
    assert not dec.approved


def test_withdrawals_permanently_blocked(tmp_path):
    cfg = _make_cfg(tmp_path)
    with pytest.raises(Exception):
        cfg.live_risk_limits.__class__(allow_withdrawals=True)
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    rm = RiskManager(cfg, db)
    pf = PortfolioState(mode="PAPER", cash_quote_usd=10000.0, total_equity_usd=10000.0)
    dec = rm.evaluate_proposal(_sample_proposal(), "PAPER", _fresh_snap(), pf, is_withdrawal_or_transfer=True)
    assert not dec.approved
    assert "Withdrawals" in dec.reasons[0]


def test_emergency_stop_blocks_trading(tmp_path):
    cfg = _make_cfg(tmp_path)
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    rm = RiskManager(cfg, db)
    rm.trigger_emergency_stop("Unit test halt")
    pf = PortfolioState(mode="PAPER", cash_quote_usd=10000.0, total_equity_usd=10000.0)
    dec = rm.evaluate_proposal(_sample_proposal(), "PAPER", _fresh_snap(), pf)
    assert not dec.approved
    assert "Emergency STOP" in dec.reasons[0]

    rm.clear_emergency_stop()
    dec2 = rm.evaluate_proposal(_sample_proposal(), "PAPER", _fresh_snap(), pf)
    assert dec2.approved


def test_stale_price_spread_duplicate_and_limits(tmp_path):
    cfg = _make_cfg(tmp_path)
    cfg.paper_risk_limits.max_price_age_seconds = 30
    cfg.paper_risk_limits.max_spread_pct = 0.20
    cfg.paper_risk_limits.max_trade_amount_usd = 500.0
    cfg.paper_risk_limits.max_daily_loss_usd = 100.0
    cfg.paper_risk_limits.max_open_positions = 1
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    rm = RiskManager(cfg, db)
    pf = PortfolioState(mode="PAPER", cash_quote_usd=10000.0, total_equity_usd=10000.0)

    # Stale price
    stale = _fresh_snap()
    stale.timestamp = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
    assert not rm.evaluate_proposal(_sample_proposal(), "PAPER", stale, pf).approved

    # Wide spread
    wide = _fresh_snap(spread=0.8)
    assert not rm.evaluate_proposal(_sample_proposal(), "PAPER", wide, pf).approved

    # Oversized trade
    assert not rm.evaluate_proposal(_sample_proposal(size=900.0), "PAPER", _fresh_snap(), pf).approved

    # Daily loss limit
    pf_loss = PortfolioState(mode="PAPER", cash_quote_usd=10000.0, total_equity_usd=10000.0, realized_pnl_today_usd=-150.0)
    assert not rm.evaluate_proposal(_sample_proposal(), "PAPER", _fresh_snap(), pf_loss).approved

    # Max open positions
    pf_full = PortfolioState(
        mode="PAPER",
        cash_quote_usd=9500.0,
        total_equity_usd=10000.0,
        positions=[Position(pair="ETH-USD", mode="PAPER", quantity_base=0.2, avg_entry_price=2500.0, current_price=2500.0)],
    )
    assert not rm.evaluate_proposal(_sample_proposal(pair="BTC-USD"), "PAPER", _fresh_snap(), pf_full).approved

    # Duplicate order prevention
    db.save_order(
        OrderRecord(
            idempotency_key="dup_key",
            mode="PAPER",
            pair="BTC-USD",
            side="BUY",
            order_type="limit",
            requested_price=50000.0,
            requested_base_qty=0.004,
            requested_quote_amount=200.0,
            status="OPEN",
        )
    )
    dec_dup = rm.evaluate_proposal(_sample_proposal(key="dup_key"), "PAPER", _fresh_snap(), pf)
    assert not dec_dup.approved
    assert any("Duplicate" in r for r in dec_dup.reasons)


def test_ui_drift_and_auth_lock_live_mode(tmp_path):
    cfg = _make_cfg(tmp_path)
    cfg.live_trading.enabled = True
    cfg.live_trading.user_acknowledged_risks = True
    cfg.live_risk_limits.max_trade_amount_usd = 50.0
    cfg.live_risk_limits.max_daily_loss_usd = 50.0
    cfg.live_risk_limits.max_total_exposure_usd = 100.0
    cfg.live_risk_limits.max_open_positions = 1
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    rm = RiskManager(cfg, db)
    pf = PortfolioState(mode="LIVE", cash_quote_usd=500.0, total_equity_usd=500.0)

    db.set_state("ui_drift_detected", "true")
    db.set_state("browser_authenticated", "true")
    assert not rm.evaluate_proposal(_sample_proposal(size=40.0), "LIVE", _fresh_snap(), pf).approved

    db.set_state("ui_drift_detected", "false")
    db.set_state("browser_authenticated", "false")
    assert not rm.evaluate_proposal(_sample_proposal(size=40.0), "LIVE", _fresh_snap(), pf).approved

    db.set_state("browser_authenticated", "true")
    assert rm.evaluate_proposal(_sample_proposal(size=40.0), "LIVE", _fresh_snap(), pf).approved
