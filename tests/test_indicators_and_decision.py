from datetime import datetime, timezone

from revolut_x_trader.config import load_config
from revolut_x_trader.engine.decision import TradingDecisionEngine
from revolut_x_trader.market.indicators import analyze_technicals, compute_correlations
from revolut_x_trader.models import Candle, MarketSnapshot, NewsEvent, TechnicalAnalysis


def _make_trend_candles(pair="BTC-USD", count=90, start=40000.0, factor=1.003, vol=100.0):
    candles = []
    price = start
    for i in range(count):
        price *= factor
        candles.append(
            Candle(
                pair=pair,
                timestamp=1700000000 + i * 3600,
                open=price * 0.996,
                high=price * 1.004,
                low=price * 0.994,
                close=price,
                volume=vol,
            )
        )
    return candles


def test_indicators_and_correlations():
    btc = _make_trend_candles("BTC-USD", 90, 40000.0, 1.003)
    eth = _make_trend_candles("ETH-USD", 90, 2200.0, 1.003)
    snap = MarketSnapshot(
        pair="BTC-USD",
        last_price=btc[-1].close,
        spread_pct=0.03,
        bid_depth_pct=56.0,
        ask_depth_pct=44.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    ta = analyze_technicals("BTC-USD", btc, snapshot=snap)
    assert ta.ema_20 is not None and ta.ema_50 is not None and ta.ema_20 > ta.ema_50
    assert ta.macd_hist is not None and ta.rsi_14 is not None and ta.atr_14 is not None
    # Smooth 0.3%/bar uptrend pushes RSI > 68 -> conflict detection MUST flag RSI_OVERBOUGHT_IN_STRONG_UPTREND
    assert "RSI_OVERBOUGHT_IN_STRONG_UPTREND" in ta.conflicts
    assert ta.strategy_mode == "NO_TRADE_CONFLICT"
    assert not ta.technical_confirmed

    corr = compute_correlations({"BTC-USD": btc, "ETH-USD": eth})
    assert corr["BTC-USD"]["ETH-USD"] == corr["ETH-USD"]["BTC-USD"]


def test_five_conflict_scenarios_block_proposals():
    cfg = load_config()
    engine = TradingDecisionEngine(cfg)

    # 1. Strong bearish trend with RSI ~30 (oversold must NOT add bullish score or trigger blindly)
    bear = _make_trend_candles("XRP-USD", 90, 1.0, 0.996)
    ta_bear = analyze_technicals("XRP-USD", bear)
    assert ta_bear.trend_score <= -0.35
    assert "RSI_OVERSOLD_IN_STRONG_DOWNTREND" in ta_bear.conflicts
    assert ta_bear.strategy_mode == "NO_TRADE_CONFLICT"
    assert engine.evaluate_pair("XRP-USD", "PAPER", ta_bear, None, []) is None

    # 2. Strong bullish trend with RSI > 70
    bull = _make_trend_candles("BTC-USD", 90, 40000.0, 1.004)
    ta_bull = analyze_technicals("BTC-USD", bull)
    assert "RSI_OVERBOUGHT_IN_STRONG_UPTREND" in ta_bull.conflicts
    assert engine.evaluate_pair("BTC-USD", "PAPER", ta_bull, None, []) is None

    # 3. Bearish EMA stack + bullish bounce MACD conflict
    bounce = _make_trend_candles("ETH-USD", 75, 2500.0, 0.995) + _make_trend_candles("ETH-USD", 15, 2500.0 * (0.995 ** 75), 1.012)
    for i, c in enumerate(bounce):
        c.timestamp = 1700000000 + i * 3600
    ta_macd = analyze_technicals("ETH-USD", bounce)
    assert "MACD_EMA_CONFLICT" in ta_macd.conflicts or ta_macd.strategy_mode == "NO_TRADE_CONFLICT"

    # 4. Neutral market with unusual volume spike
    flat = _make_trend_candles("SOL-USD", 90, 60.0, 1.0, vol=100.0)
    flat[-1].volume = 350.0
    ta_vol = analyze_technicals("SOL-USD", flat)
    assert "NEUTRAL_UNUSUAL_VOLUME" in ta_vol.conflicts

    # 5. Contradictory order-book imbalance
    ta_ob = analyze_technicals(
        "BTC-USD",
        _make_trend_candles("BTC-USD", 90, 40000.0, 1.001),
        snapshot=MarketSnapshot(pair="BTC-USD", last_price=43000.0, bid_depth_pct=30.0, ask_depth_pct=70.0),
    )
    assert "ORDER_BOOK_IMBALANCE_CONFLICT" in ta_ob.conflicts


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
    assert engine.evaluate_pair("BTC-USD", "PAPER", unconfirmed_tech, None, bullish_news) is None


def test_clean_non_conflicting_proposal_contains_all_required_fields():
    cfg = load_config()
    engine = TradingDecisionEngine(cfg)
    # Build clean bullish trend with moderate RSI (pullback inside uptrend -> no conflict!)
    ta = TechnicalAnalysis(
        pair="BTC-USD",
        current_price=50000.0,
        candle_count=120,
        ema_20=49800.0,
        ema_50=49000.0,
        ema_200=47000.0,
        rsi_14=56.0,
        macd=120.0,
        macd_signal=90.0,
        macd_hist=30.0,
        atr_14=500.0,
        spread_pct=0.03,
        order_book_imbalance=0.10,
        trend="BULLISH",
        strategy_mode="TREND_FOLLOWING",
        trend_score=0.65,
        momentum_score=0.40,
        mean_reversion_state="NEUTRAL",
        conflicts=[],
        technical_score=0.90,
        technical_confirmed=True,
        confirmation_notes=["EMA20>EMA50", "EMA50>EMA200", "MACD histogram positive"],
    )
    snap = MarketSnapshot(pair="BTC-USD", last_price=50000.0, spread_pct=0.03, timestamp=datetime.now(timezone.utc).isoformat())
    news = [
        NewsEvent(
            cluster_key="etf-inflows",
            headline="Spot Bitcoin ETF posts record weekly institutional inflows",
            what_happened="Verified flows",
            occurred_at=datetime.now(timezone.utc).isoformat(),
            confirmed=True,
            corroborating_sources=["Reuters", "Bloomberg Markets"],
            independent_origins=["reuters", "bloomberg"],
            affected_assets=["BTC"],
            sentiment="BULLISH",
            expected_impact="HIGH",
            impact_score=0.7,
            confidence=0.88,
        )
    ]
    prop = engine.evaluate_pair("BTC-USD", "PAPER", ta, snap, news, equity_usd=10000.0)
    assert prop is not None
    assert prop.pair == "BTC-USD" and prop.side == "BUY"
    assert prop.stop_loss < prop.entry_price < prop.expected_target
    assert prop.expected_risk_reward >= cfg.strategy.min_risk_reward_ratio
    assert len(prop.supporting_news) == 1
    assert len(prop.invalidation_conditions) >= 2
