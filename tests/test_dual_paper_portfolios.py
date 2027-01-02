from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from revolut_x_trader.config import load_config
from revolut_x_trader.dashboard.app import create_app
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.market.fx import FxRateService, decompose_pnl_eur, quote_to_eur
from revolut_x_trader.models import FxRate, MarketSnapshot, TradeProposal
from revolut_x_trader.storage.db import Database


def _make_engine(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "dual.db")
    cfg.storage.emergency_stop_file = str(tmp_path / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(tmp_path / "queue")
    cfg.dual_paper.reports_dir = str(tmp_path / "reports")
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    fx = FxRateService(cfg, db, allow_network=False)
    engine = DualPaperEngine(cfg, db, fx_service=fx)
    return cfg, db, fx, engine


def _eur_snap(pair="BTC-EUR", price=46700.0, spread=0.03):
    return MarketSnapshot(
        pair=pair,
        last_price=price,
        best_bid=round(price * (1 - spread / 200), 4),
        best_ask=round(price * (1 + spread / 200), 4),
        spread_pct=spread,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def _buy_signal(sig_id="sig_shared_1", pair="BTC-EUR", price=46700.0, stop=45766.0):
    # ~2% stop distance -> risk-sized allocation: LARGE €50 / 0.02 = €2,500 (capped at 20% = €2,000)
    # SMALL €2.50 / 0.02 = €125 (capped at 20% = €100)
    return TradeProposal(
        id=sig_id,
        pair=pair,
        side="BUY",
        order_type="market",
        entry_price=price,
        trade_size_quote=500.0,
        trade_size_base=500.0 / price,
        expected_target=price * 1.05,
        stop_loss=stop,
        expected_fees=0.45,
        expected_risk_reward=2.5,
        technical_confirmation="Trend confirmed",
        reason="Shared PAPER_TREND_V1 BUY",
        confidence_score=0.78,
        strategy_version="PAPER_TREND_V1",
    )


def test_1_to_5_independent_capital_cash_positions_orders_and_sizing(tmp_path):
    cfg, db, _, engine = _make_engine(tmp_path)
    large = db.get_paper_account("PAPER_LARGE")
    small = db.get_paper_account("PAPER_SMALL")
    assert large.starting_capital_eur == 10000.0 and large.cash_eur == 10000.0
    assert small.starting_capital_eur == 500.0 and small.cash_eur == 500.0

    snap = _eur_snap()
    sig = _buy_signal()
    dec_l, ord_l, trd_l = engine.evaluate_account_for_signal("PAPER_LARGE", sig, snap, None)
    dec_s, ord_s, trd_s = engine.evaluate_account_for_signal("PAPER_SMALL", sig, snap, None)

    assert dec_l.decision == "EXECUTED" and dec_s.decision == "EXECUTED"
    assert ord_l is not None and ord_s is not None
    # Same signal MUST produce distinctly proportioned quantities (€2,000 vs €100)
    assert ord_l.notional_eur > 1800.0 and ord_l.notional_eur <= 2005.0
    assert ord_s.notional_eur > 85.0 and ord_s.notional_eur <= 101.0
    assert ord_l.executed_qty_base > ord_s.executed_qty_base * 15

    # Strict isolation: independent cash, positions, orders, trades
    assert db.get_paper_account("PAPER_LARGE").cash_eur != db.get_paper_account("PAPER_SMALL").cash_eur
    assert len(db.list_paper_positions("PAPER_LARGE")) == 1
    assert len(db.list_paper_positions("PAPER_SMALL")) == 1
    assert db.list_paper_orders("PAPER_LARGE")[0].id != db.list_paper_orders("PAPER_SMALL")[0].id
    assert db.list_paper_trades("PAPER_LARGE")[0].account_id == "PAPER_LARGE"
    assert db.list_paper_trades("PAPER_SMALL")[0].account_id == "PAPER_SMALL"


def test_6_small_capital_skips_uneconomical_or_below_min_order(tmp_path):
    cfg, db, _, engine = _make_engine(tmp_path)
    # Very wide stop (35%) -> target risk €2.50 / 0.35 = €7.14 < min_order €10 -> SKIPPED_INSUFFICIENT_CAPITAL
    snap = _eur_snap(pair="BTC-EUR", price=46700.0, spread=0.03)
    wide_stop_sig = _buy_signal(sig_id="sig_wide_stop", pair="BTC-EUR", price=46700.0, stop=46700.0 * 0.65)
    dec_l, ord_l, _ = engine.evaluate_account_for_signal("PAPER_LARGE", wide_stop_sig, snap, None)
    dec_s, ord_s, _ = engine.evaluate_account_for_signal("PAPER_SMALL", wide_stop_sig, snap, None)
    assert dec_l.decision == "EXECUTED" and ord_l is not None
    assert dec_s.decision == "SKIPPED_INSUFFICIENT_CAPITAL" and ord_s is None


def test_7_to_9_fees_fx_conversion_and_pnl_decomposition(tmp_path):
    cfg, db, _, engine = _make_engine(tmp_path)
    # Without verified FX rate, USD conversion MUST return None (never 1:1)
    assert quote_to_eur(100.0, "USD", None)[0] is None
    bad_fx = FxRate(pair="EUR/USD", rate=0.0, source="unavailable", available=False)
    dec_no_fx, _, _ = engine.evaluate_account_for_signal(
        "PAPER_SMALL",
        _buy_signal(sig_id="sig_usd_nofx", pair="BTC-USD", price=49000.0, stop=48000.0),
        _eur_snap(pair="BTC-USD", price=49000.0),
        bad_fx,
    )
    assert dec_no_fx.decision == "SKIPPED_FX_UNAVAILABLE"

    # With verified FX rate, verify crypto vs FX PnL decomposition identity
    decomp = decompose_pnl_eur(
        qty_base=0.1,
        entry_price_quote=50000.0,
        exit_price_quote=52000.0,
        quote_currency="USD",
        entry_eur_usd_rate=1.05,
        exit_eur_usd_rate=1.10,
        fee_eur=4.5,
        fx_cost_eur=3.5,
    )
    assert abs((decomp["crypto_pnl_eur"] + decomp["fx_pnl_eur"]) - decomp["gross_pnl_eur"]) < 0.01
    assert abs((decomp["gross_pnl_eur"] - 8.0) - decomp["net_pnl_eur"]) < 0.01

    # Complete roundtrip on PAPER_LARGE with EUR pair & fee check
    snap_buy = _eur_snap("ETH-EUR", 1500.0, 0.02)
    _, buy_ord, _ = engine.evaluate_account_for_signal("PAPER_LARGE", _buy_signal("sig_eth_rt", "ETH-EUR", 1500.0, 1470.0), snap_buy, None)
    assert buy_ord is not None and buy_ord.fee_eur > 0
    pos = db.list_paper_positions("PAPER_LARGE")[0]
    acct = db.get_paper_account("PAPER_LARGE")
    sell_trd = engine._close_position(acct, pos, 1600.0, None, reason="TAKE_PROFIT_HIT", signal_id="sig_eth_exit")
    assert sell_trd is not None and sell_trd.status == "CLOSED"
    assert sell_trd.total_pnl_eur > 0 and sell_trd.fx_pnl_eur == 0.0
    assert db.get_paper_account("PAPER_LARGE").total_fees_eur > buy_ord.fee_eur


def test_10_to_11_restart_persistence_and_isolated_reset(tmp_path):
    cfg, db, fx, engine = _make_engine(tmp_path)
    engine.evaluate_account_for_signal("PAPER_LARGE", _buy_signal("sig_p1"), _eur_snap(), None)
    engine.evaluate_account_for_signal("PAPER_SMALL", _buy_signal("sig_p2"), _eur_snap(), None)
    cash_before_large = db.get_paper_account("PAPER_LARGE").cash_eur
    cash_before_small = db.get_paper_account("PAPER_SMALL").cash_eur

    # Simulate restart with fresh DB + engine instances
    db2 = Database(cfg.resolve_path(cfg.storage.database_path))
    eng2 = DualPaperEngine(cfg, db2, fx_service=fx)
    assert db2.get_paper_account("PAPER_LARGE").cash_eur == cash_before_large
    assert db2.get_paper_account("PAPER_SMALL").cash_eur == cash_before_small

    # Mismatched confirmation MUST refuse reset
    with pytest.raises(ValueError):
        eng2.reset_account("PAPER_SMALL", "WRONG_ID")

    # Resetting PAPER_SMALL MUST NEVER touch PAPER_LARGE
    eng2.reset_account("PAPER_SMALL", "PAPER_SMALL")
    assert db2.get_paper_account("PAPER_SMALL").cash_eur == 500.0
    assert len(db2.list_paper_positions("PAPER_SMALL")) == 0
    assert db2.get_paper_account("PAPER_LARGE").cash_eur == cash_before_large
    assert len(db2.list_paper_positions("PAPER_LARGE")) == 1


def test_dashboard_dual_paper_endpoints_and_reset_confirmation(tmp_path):
    cfg, _, _, _ = _make_engine(tmp_path)
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1")

    r = client.get("/api/dual-paper")
    assert r.status_code == 200
    body = r.json()
    assert "PAPER_LARGE" in body["accounts"] and "PAPER_SMALL" in body["accounts"]
    assert len(body["comparison"]["table"]) >= 7

    bad = client.post("/api/dual-paper/reset", json={"account_id": "PAPER_SMALL", "confirm_account_id": "PAPER_LARGE"})
    assert bad.status_code == 400

    ok = client.post("/api/dual-paper/reset", json={"account_id": "PAPER_SMALL", "confirm_account_id": "PAPER_SMALL"})
    assert ok.status_code == 200 and ok.json()["cash_eur"] == 500.0
