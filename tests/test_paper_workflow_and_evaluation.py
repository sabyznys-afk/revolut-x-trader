from datetime import datetime, timezone

import pytest

from revolut_x_trader.browser.bridge import PaperBrowserExecutionAdapter
from revolut_x_trader.config import load_config
from revolut_x_trader.evaluation.evaluator import PerformanceEvaluator, StrategyRegistry
from revolut_x_trader.models import MarketSnapshot, TradeProposal
from revolut_x_trader.storage.db import Database


def test_paper_buy_sell_roundtrip_and_evaluation(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "paper.db")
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
    buy_prop = TradeProposal(
        pair="BTC-USD",
        side="BUY",
        order_type="market",
        entry_price=50000.0,
        trade_size_quote=500.0,
        trade_size_base=0.01,
        expected_target=53000.0,
        stop_loss=48500.0,
        expected_fees=0.45,
        expected_risk_reward=2.0,
        technical_confirmation="test",
        reason="buy test",
        confidence_score=0.75,
        idempotency_key="buy_rt_1",
    )
    buy_order, buy_trade = paper.execute_proposal(buy_prop, snap_buy)
    assert buy_order.status == "FILLED"
    assert len(db.list_positions("PAPER")) == 1

    # Sell at higher price to realize profit
    snap_sell = MarketSnapshot(
        pair="BTC-USD",
        last_price=52000.0,
        best_bid=51990.0,
        best_ask=52010.0,
        spread_pct=0.04,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    sell_prop = TradeProposal(
        pair="BTC-USD",
        side="SELL",
        order_type="market",
        entry_price=52000.0,
        trade_size_quote=520.0,
        trade_size_base=buy_trade.quantity_base,
        expected_target=50000.0,
        stop_loss=53000.0,
        expected_fees=0.45,
        expected_risk_reward=2.0,
        technical_confirmation="test",
        reason="sell test",
        confidence_score=0.75,
        idempotency_key="sell_rt_1",
    )
    _, sell_trade = paper.execute_proposal(sell_prop, snap_sell)
    report = evaluator.evaluate_trade(sell_trade)
    assert sell_trade.status == "CLOSED"
    assert sell_trade.pnl_quote > 0
    assert report.outcome == "WIN"

    stats = evaluator.summary_stats()
    assert stats["closed_trades"] == 1
    assert stats["win_rate_pct"] == 100.0


def test_strategy_registry_forbids_risk_limit_mutation(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "strat.db")
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    reg = StrategyRegistry(db)

    with pytest.raises(ValueError):
        reg.register_candidate("v9.9.9", {"max_trade_amount_usd": 999999})

    cand = reg.register_candidate("v1.1.0", {"min_confidence_to_propose": 0.62, "min_risk_reward_ratio": 1.8})
    assert cand["status"] == "CANDIDATE"
    promoted = reg.test_and_promote("v1.1.0", min_closed_trades=0)
    assert promoted["passed"] is True
