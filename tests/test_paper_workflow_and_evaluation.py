from datetime import datetime, timezone

import pytest

from revolut_x_trader.browser.bridge import PaperBrowserExecutionAdapter
from revolut_x_trader.config import load_config
from revolut_x_trader.evaluation.evaluator import PerformanceEvaluator, StrategyRegistry, WalkForwardBacktester
from revolut_x_trader.models import Candle, MarketSnapshot, TradeProposal
from revolut_x_trader.storage.db import Database


def test_paper_buy_sell_partial_cancel_and_spot_guards(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "paper.db")
    cfg.paper_risk_limits.paper_slippage_bps = 1.0
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    paper = PaperBrowserExecutionAdapter(cfg, db)
    evaluator = PerformanceEvaluator(db)

    snap_buy = MarketSnapshot(
        pair="BTC-USD",
        last_price=50000.0,
        best_bid=49990.0,
        best_ask=50010.0,
        spread_pct=0.04,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    # SELL while flat MUST be rejected (no short selling in spot mode)
    sell_flat = TradeProposal(
        pair="BTC-USD", side="SELL", order_type="market", entry_price=50000.0,
        trade_size_quote=200.0, trade_size_base=0.004, expected_target=48000.0, stop_loss=51000.0,
        expected_fees=0.2, expected_risk_reward=2.0, technical_confirmation="test", reason="flat sell",
        confidence_score=0.7, idempotency_key="flat_sell_1",
    )
    rej_ord, rej_trd = paper.execute_proposal(sell_flat, snap_buy)
    assert rej_ord.status == "REJECTED" and rej_trd is None

    # Partial BUY fill (50%)
    buy_prop = TradeProposal(
        pair="BTC-USD", side="BUY", order_type="market", entry_price=50000.0,
        trade_size_quote=500.0, trade_size_base=0.01, expected_target=53000.0, stop_loss=48500.0,
        expected_fees=0.45, expected_risk_reward=2.0, technical_confirmation="test", reason="buy partial",
        confidence_score=0.75, idempotency_key="buy_partial_1",
    )
    buy_ord, buy_trd = paper.execute_proposal(buy_prop, snap_buy, fill_fraction=0.5)
    assert buy_ord.status == "PARTIALLY_FILLED"
    assert buy_ord.executed_base_qty == 0.005 and buy_ord.remaining_base_qty == 0.005
    assert buy_trd is not None and len(db.list_positions("PAPER")) == 1

    # Partial SELL fill (half of held 0.005 -> 0.0025) at higher price
    snap_sell = MarketSnapshot(
        pair="BTC-USD", last_price=52000.0, best_bid=51990.0, best_ask=52010.0,
        spread_pct=0.04, timestamp=datetime.now(timezone.utc).isoformat(),
    )
    sell_prop = TradeProposal(
        pair="BTC-USD", side="SELL", order_type="market", entry_price=52000.0,
        trade_size_quote=260.0, trade_size_base=0.005, expected_target=50000.0, stop_loss=53000.0,
        expected_fees=0.25, expected_risk_reward=2.0, technical_confirmation="test", reason="sell partial",
        confidence_score=0.75, idempotency_key="sell_partial_1",
    )
    sell_ord, sell_trd = paper.execute_proposal(sell_prop, snap_sell, fill_fraction=0.5)
    assert sell_ord.status == "PARTIALLY_FILLED"
    assert sell_trd is not None and sell_trd.status == "CLOSED" and sell_trd.pnl_quote > 0
    assert abs(db.list_positions("PAPER")[0].quantity_base - 0.0025) < 1e-8

    report = evaluator.evaluate_trade(sell_trd)
    assert report.outcome == "WIN"

    # Non-marketable limit order rests OPEN and can be cancelled
    limit_prop = TradeProposal(
        pair="ETH-USD", side="BUY", order_type="limit", entry_price=1400.0,
        trade_size_quote=200.0, trade_size_base=200.0 / 1400.0, expected_target=1600.0, stop_loss=1350.0,
        expected_fees=0.0, expected_risk_reward=4.0, technical_confirmation="test", reason="resting limit",
        confidence_score=0.75, idempotency_key="rest_limit_1",
    )
    snap_eth = MarketSnapshot(pair="ETH-USD", last_price=1580.0, best_bid=1579.0, best_ask=1581.0, spread_pct=0.02)
    rest_ord, rest_trd = paper.execute_proposal(limit_prop, snap_eth)
    assert rest_ord.status == "OPEN" and rest_trd is None
    cancelled = paper.cancel_order(rest_ord.id)
    assert cancelled is not None and cancelled.status == "CANCELLED"


def test_walk_forward_backtester_and_strategy_guards(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "strat.db")
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    reg = StrategyRegistry(db)

    with pytest.raises(ValueError):
        reg.register_candidate("v9.9.9", {"max_trade_amount_usd": 999999})

    # Insufficient candle history MUST be rejected
    reg.register_candidate("v1.1.0", {"rsi_oversold": 35.0, "rsi_overbought": 68.0})
    too_short = [Candle(pair="BTC-USD", timestamp=1700000000 + i * 3600, open=50000, high=50100, low=49900, close=50000, volume=10) for i in range(30)]
    res_short = reg.test_and_promote("v1.1.0", candles=too_short, min_candles=80)
    assert res_short["passed"] is False

    # Flat/choppy 150 bars MUST produce a valid full metric report (and reject if insufficient trades)
    chop = []
    for i in range(150):
        px = 50000.0 + (200.0 if i % 2 == 0 else -200.0)
        chop.append(Candle(pair="BTC-USD", timestamp=1700000000 + i * 3600, open=px, high=px + 100, low=px - 100, close=px, volume=50))
    bt = WalkForwardBacktester()
    rep = bt.evaluate_candles(chop, {"rsi_oversold": 35.0, "rsi_overbought": 68.0})
    assert "sharpe_ratio" in rep and "max_drawdown_pct" in rep and "profit_factor" in rep and "regime_performance" in rep
    assert rep["passed"] is False
