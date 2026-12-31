from typing import Optional

import numpy as np

from revolut_x_trader.models import Candle, MarketSnapshot, TechnicalAnalysis


def ema(values: list[float], period: int) -> Optional[float]:
    if len(values) < period or period <= 0:
        return None
    arr = np.asarray(values, dtype=float)
    alpha = 2.0 / (period + 1.0)
    out = float(arr[0])
    for v in arr[1:]:
        out = alpha * float(v) + (1.0 - alpha) * out
    return out


def ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [float(values[0])]
    for v in values[1:]:
        out.append(alpha * float(v) + (1.0 - alpha) * out[-1])
    return out


def rsi(values: list[float], period: int = 14) -> Optional[float]:
    if len(values) < period + 1:
        return None
    diffs = np.diff(np.asarray(values, dtype=float))
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)
    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period
    if avg_loss == 0:
        return 50.0 if avg_gain == 0 else 100.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def macd(values: list[float], fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if len(values) < slow + signal:
        return None, None, None
    fast_s = ema_series(values, fast)
    slow_s = ema_series(values, slow)
    macd_line = [f - s for f, s in zip(fast_s, slow_s)]
    signal_line = ema_series(macd_line, signal)
    return float(macd_line[-1]), float(signal_line[-1]), float(macd_line[-1] - signal_line[-1])


def atr(candles: list[Candle], period: int = 14) -> Optional[float]:
    if len(candles) < period + 1:
        return None
    trs: list[float] = []
    for i in range(1, len(candles)):
        h = candles[i].high
        l = candles[i].low
        prev_c = candles[i - 1].close
        trs.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))
    val = float(np.mean(trs[:period]))
    for tr in trs[period:]:
        val = (val * (period - 1) + tr) / period
    return val


def support_resistance_levels(candles: list[Candle], lookback: int = 60, current_price: Optional[float] = None) -> tuple[list[float], list[float]]:
    window = candles[-lookback:] if len(candles) > lookback else candles
    if len(window) < 5:
        return [], []
    ref = current_price if (current_price and current_price > 0) else window[-1].close
    supports: list[float] = []
    resistances: list[float] = []
    for i in range(2, len(window) - 2):
        low = window[i].low
        high = window[i].high
        if low <= window[i - 1].low and low <= window[i - 2].low and low <= window[i + 1].low and low <= window[i + 2].low:
            if low <= ref * 1.002:
                supports.append(round(low, 4))
        if high >= window[i - 1].high and high >= window[i - 2].high and high >= window[i + 1].high and high >= window[i + 2].high:
            if high >= ref * 0.998:
                resistances.append(round(high, 4))
    return sorted(set(supports))[-3:], sorted(set(resistances))[:3]


def compute_correlations(candles_by_pair: dict[str, list[Candle]], window: int = 48) -> dict[str, dict[str, float]]:
    returns_map: dict[str, np.ndarray] = {}
    for pair, cs in candles_by_pair.items():
        if len(cs) >= 10:
            closes = np.asarray([c.close for c in cs[-(window + 1):]], dtype=float)
            rets = np.diff(closes) / np.where(closes[:-1] == 0, 1.0, closes[:-1])
            returns_map[pair] = rets
    pairs = sorted(returns_map.keys())
    matrix: dict[str, dict[str, float]] = {}
    for p1 in pairs:
        matrix[p1] = {}
        for p2 in pairs:
            r1 = returns_map[p1]
            r2 = returns_map[p2]
            n = min(len(r1), len(r2))
            if n < 5 or np.std(r1[-n:]) == 0 or np.std(r2[-n:]) == 0:
                matrix[p1][p2] = 0.0
            else:
                matrix[p1][p2] = round(float(np.corrcoef(r1[-n:], r2[-n:])[0, 1]), 3)
    return matrix


def analyze_technicals(
    pair: str,
    candles: list[Candle],
    snapshot: Optional[MarketSnapshot] = None,
    rsi_oversold: float = 35.0,
    rsi_overbought: float = 68.0,
) -> TechnicalAnalysis:
    """Separates trend-following, momentum confirmation, and mean-reversion with explicit conflict detection.

    Rules:
    - RSI oversold does NOT add bullish score inside a strong downward trend (flags conflict instead).
    - RSI overbought does NOT flip bearish inside a strong upward trend (flags conflict instead).
    - Contradictory MACD vs EMA stack, neutral market with unusual volume spike, and
      opposing order-book imbalance are flagged explicitly in `conflicts`.
    """
    closes = [c.close for c in candles]
    volumes = [c.volume for c in candles]
    current_price = snapshot.last_price if snapshot and snapshot.last_price > 0 else (closes[-1] if closes else 0.0)

    e20 = ema(closes, 20)
    e50 = ema(closes, 50)
    e200 = ema(closes, 200)
    r14 = rsi(closes, 14)
    m_line, m_sig, m_hist = macd(closes)
    a14 = atr(candles, 14)
    atr_pct = (a14 / current_price * 100.0) if (a14 and current_price > 0) else None
    roc_10 = ((closes[-1] - closes[-11]) / closes[-11] * 100.0) if len(closes) >= 11 and closes[-11] > 0 else None

    vol_pct = None
    if len(closes) >= 21:
        arr = np.asarray(closes[-21:], dtype=float)
        rets = np.diff(arr) / arr[:-1]
        vol_pct = float(np.std(rets) * 100.0)

    vol_ratio = None
    if len(volumes) >= 20 and np.mean(volumes[-20:]) > 0:
        vol_ratio = float(volumes[-1] / np.mean(volumes[-20:]))

    supports, resistances = support_resistance_levels(candles, current_price=current_price)

    spread_pct = snapshot.spread_pct if snapshot else None
    ob_imbalance = None
    if snapshot and snapshot.bid_depth_pct is not None and snapshot.ask_depth_pct is not None:
        ob_imbalance = round((snapshot.bid_depth_pct - snapshot.ask_depth_pct) / 100.0, 3)

    notes: list[str] = []
    conflicts: list[str] = []

    # 1. Trend-following score (EMA stack with 0.05% flat-market deadband)
    trend_score = 0.0
    if e20 and e50:
        rel_20_50 = (e20 - e50) / max(1e-9, e50)
        if rel_20_50 > 0.0005:
            trend_score += 0.35
            notes.append("EMA20 above EMA50 (short-term uptrend)")
        elif rel_20_50 < -0.0005:
            trend_score -= 0.35
            notes.append("EMA20 below EMA50 (short-term downtrend)")

    if e50 and e200:
        rel_50_200 = (e50 - e200) / max(1e-9, e200)
        if rel_50_200 > 0.0005:
            trend_score += 0.30
            notes.append("EMA50 above EMA200 (macro uptrend)")
        elif rel_50_200 < -0.0005:
            trend_score -= 0.30
            notes.append("EMA50 below EMA200 (macro downtrend)")

    trend_score = round(max(-1.0, min(1.0, trend_score)), 3)

    # 2. Momentum confirmation (MACD + ROC-10)
    momentum_score = 0.0
    if m_hist is not None:
        if m_hist > 0:
            momentum_score += 0.25
            notes.append("MACD histogram positive")
        elif m_hist < 0:
            momentum_score -= 0.25
            notes.append("MACD histogram negative")

    if roc_10 is not None and abs(roc_10) >= 1.0:
        momentum_score += 0.15 if roc_10 > 0 else -0.15
        notes.append(f"10-bar momentum {roc_10:+.2f}%")

    momentum_score = round(max(-1.0, min(1.0, momentum_score)), 3)

    # 3. Mean-reversion state (tracked separately; NEVER blindly overrides strong trend)
    mean_rev_state = "NEUTRAL"
    if r14 is not None:
        if r14 <= rsi_oversold:
            mean_rev_state = "OVERSOLD"
            notes.append(f"RSI oversold ({r14:.1f})")
        elif r14 >= rsi_overbought:
            mean_rev_state = "OVERBOUGHT"
            notes.append(f"RSI overbought ({r14:.1f})")
        else:
            notes.append(f"RSI neutral ({r14:.1f})")

    # 4. Explicit conflict detection
    if trend_score <= -0.35 and mean_rev_state == "OVERSOLD":
        conflicts.append("RSI_OVERSOLD_IN_STRONG_DOWNTREND")
    if trend_score >= 0.35 and mean_rev_state == "OVERBOUGHT":
        conflicts.append("RSI_OVERBOUGHT_IN_STRONG_UPTREND")
    if (trend_score <= -0.35 and m_hist is not None and m_hist > 0) or (
        trend_score >= 0.35 and m_hist is not None and m_hist < 0
    ):
        conflicts.append("MACD_EMA_CONFLICT")
    if abs(trend_score) < 0.25 and vol_ratio is not None and vol_ratio >= 2.0:
        conflicts.append("NEUTRAL_UNUSUAL_VOLUME")
    if ob_imbalance is not None and abs(ob_imbalance) >= 0.15:
        if (trend_score >= 0.25 and ob_imbalance < 0) or (trend_score <= -0.25 and ob_imbalance > 0):
            conflicts.append("ORDER_BOOK_IMBALANCE_CONFLICT")

    # 5. Combine score & classify strategy mode cleanly
    raw_score = trend_score + momentum_score
    if ob_imbalance is not None and abs(ob_imbalance) >= 0.08 and "ORDER_BOOK_IMBALANCE_CONFLICT" not in conflicts:
        raw_score += 0.10 if ob_imbalance > 0 else -0.10
        notes.append(f"Order-book imbalance {ob_imbalance:+.2f}")

    score = max(-1.0, min(1.0, round(raw_score, 3)))
    if score >= 0.25:
        trend = "BULLISH"
    elif score <= -0.25:
        trend = "BEARISH"
    else:
        trend = "NEUTRAL"

    if conflicts:
        strategy_mode = "NO_TRADE_CONFLICT"
        confirmed = False
    elif abs(trend_score) >= 0.35 and abs(score) >= 0.45 and (m_hist is not None) and (r14 is not None) and len(candles) >= 30:
        strategy_mode = "TREND_FOLLOWING"
        confirmed = True
    elif abs(trend_score) < 0.25 and mean_rev_state in ("OVERSOLD", "OVERBOUGHT") and len(candles) >= 30:
        strategy_mode = "MEAN_REVERSION"
        confirmed = False
    else:
        strategy_mode = "TREND_FOLLOWING"
        confirmed = False

    return TechnicalAnalysis(
        pair=pair.upper(),
        current_price=current_price,
        candle_count=len(candles),
        ema_20=round(e20, 4) if e20 is not None else None,
        ema_50=round(e50, 4) if e50 is not None else None,
        ema_200=round(e200, 4) if e200 is not None else None,
        rsi_14=round(r14, 2) if r14 is not None else None,
        macd=round(m_line, 4) if m_line is not None else None,
        macd_signal=round(m_sig, 4) if m_sig is not None else None,
        macd_hist=round(m_hist, 4) if m_hist is not None else None,
        atr_14=round(a14, 4) if a14 is not None else None,
        atr_pct=round(atr_pct, 3) if atr_pct is not None else None,
        momentum_roc_10_pct=round(roc_10, 3) if roc_10 is not None else None,
        volatility_pct=round(vol_pct, 3) if vol_pct is not None else None,
        volume_ratio=round(vol_ratio, 2) if vol_ratio is not None else None,
        support_levels=supports,
        resistance_levels=resistances,
        spread_pct=spread_pct,
        order_book_imbalance=ob_imbalance,
        trend=trend,  # type: ignore[arg-type]
        strategy_mode=strategy_mode,  # type: ignore[arg-type]
        trend_score=trend_score,
        momentum_score=momentum_score,
        mean_reversion_state=mean_rev_state,  # type: ignore[arg-type]
        conflicts=conflicts,
        technical_score=score,
        technical_confirmed=confirmed,
        confirmation_notes=notes,
    )
