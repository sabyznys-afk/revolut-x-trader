from datetime import datetime, timezone

from revolut_x_trader.config import load_config
from revolut_x_trader.engine.decision import TradingDecisionEngine
from revolut_x_trader.market.indicators import analyze_technicals, compute_correlations
from revolut_x_trader.models import Candle, MarketSnapshot, NewsEvent, TechnicalAnalysis


def _make_uptrend_candles(pair="BTC-USD", count=80, start=40000.0):
    candles = []
    price = start
    for i in range(count):
        price *= 1.003
        candles.append(
            Candle(
                pair=pair,
                timestamp=1700000000 + i * 3600,
                open=price * 0.996,
                high=price * 1.004,
                low=price * 0.994,
                close=price,
                volume=100.0 + (i % 7) * 15.0,
            )
        )
    return candles


def test_indicators_and_correlations():
    btc = _make_uptrend_candles("BTC-USD", 80, 40000.0)
    eth = _make_uptrend_candles("ETH-USD", 80, 2200.0)
    snap = MarketSnapshot(
        pair="BTC-USD",
        last_price=btc[-1].close,
        spread_pct=0.03,
        bid_depth_pct=58.0,
        ask_depth_pct=42.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    ta = analyze_technicals("BTC-USD", btc, snapshot=snap)
    assert ta.trend == "BULLISH"
    assert ta.ema_20 is not None and ta.ema_50 is not None and ta.ema_20 > ta.ema_50
    assert ta.macd_hist is not None and ta.rsi_14 is not None and ta.atr_14 is not None
    assert ta.technical_confirmed

    corr = compute_correlations({"BTC-USD": btc, "ETH-USD": eth})
    assert corr["BTC-USD"]["ETH-USD"] == corr["ETH-USD"]["BTC-USD"]


def test_headline_alone_never_triggers_trade():
    cfg = load_config()
    engine = TradingDecisionEngine(cfg)
    unconfirmed_tech = TechnicalAnalysis(
        pair="BTC-USD",
        current_price=50000.0,
        candle_count=60,
        trend="NEUTRAL",
        technical_score=0.0,
        technical_confirmed=False,
    )
    bullish_news = [
        NewsEvent(
            cluster_key="fed-cut",
            headline="Federal Reserve cuts rates sharply",
            what_happened="Emergency easing",
            occurred_at=datetime.now(timezone.utc).isoformat(),
            confirmed=True,
            corroborating_sources=["Federal Reserve"],
            highest_tier="official",
            affected_assets=["BTC", "ETH"],
            sentiment="BULLISH",
            expected_impact="HIGH",
            impact_score=0.9,
            confidence=0.95,
        )
    ]
    proposal = engine.evaluate_pair("BTC-USD", "PAPER", unconfirmed_tech, None, bullish_news)
    assert proposal is None


def test_proposal_contains_all_required_fields():
    cfg = load_config()
    engine = TradingDecisionEngine(cfg)
    candles = _make_uptrend_candles("BTC-USD", 90, 40000.0)
    snap = MarketSnapshot(
        pair="BTC-USD",
        last_price=candles[-1].close,
        spread_pct=0.04,
        bid_depth_pct=56.0,
        ask_depth_pct=44.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    ta = analyze_technicals("BTC-USD", candles, snapshot=snap)
    news = [
        NewsEvent(
            cluster_key="etf-inflows",
            headline="Spot Bitcoin ETF posts record weekly institutional inflows",
            what_happened="Verified flows",
            occurred_at=datetime.now(timezone.utc).isoformat(),
            confirmed=True,
            corroborating_sources=["Reuters", "Bloomberg Markets"],
            affected_assets=["BTC"],
            sentiment="BULLISH",
            expected_impact="HIGH",
            impact_score=0.7,
            confidence=0.88,
        )
    ]
    prop = engine.evaluate_pair("BTC-USD", "PAPER", ta, snap, news, equity_usd=10000.0)
    assert prop is not None
    assert prop.pair == "BTC-USD"
    assert prop.side == "BUY"
    assert prop.stop_loss < prop.entry_price < prop.expected_target
    assert prop.expected_risk_reward >= cfg.strategy.min_risk_reward_ratio
    assert len(prop.supporting_news) == 1
    assert len(prop.invalidation_conditions) >= 2
    assert prop.technical_confirmation
