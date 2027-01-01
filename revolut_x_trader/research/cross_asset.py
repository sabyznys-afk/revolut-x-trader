"""How each asset has behaved against Bitcoin, over several windows.

Computed from public Kraken candles: research context only, never an executable price. A past
correlation or beta describes its own window and promises nothing about the next one.
"""

import json
from typing import Any, Optional

import numpy as np

from revolut_x_trader.config import AppConfig
from revolut_x_trader.market.data_feed import MarketDataFeed
from revolut_x_trader.models import Candle, utc_now_iso
from revolut_x_trader.storage.db import Database

STATE_KEY = "latest_cross_asset_json"
SOURCE = "Kraken public OHLC (research only)"
# label: (candle minutes, bars)
WINDOWS: dict[str, tuple[int, int]] = {"24h": (60, 24), "7d": (60, 168), "30d": (1440, 30), "90d": (1440, 90)}
MIN_COVERAGE = 0.8


def _aligned(asset: list[Candle], btc: list[Candle], bars: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Closes on shared timestamps, without the still-forming last bar."""
    a = {c.timestamp: c.close for c in asset}
    b = {c.timestamp: c.close for c in btc}
    stamps = sorted(set(a) & set(b))[:-1][-(bars + 1):]
    return stamps, np.array([a[t] for t in stamps], dtype=float), np.array([b[t] for t in stamps], dtype=float)


def relative_window(asset: list[Candle], btc: list[Candle], bars: int) -> dict[str, Any]:
    stamps, a, b = _aligned(asset, btc, bars)
    n = len(stamps) - 1
    if n < bars * MIN_COVERAGE or n < 10 or np.any(a <= 0) or np.any(b <= 0):
        return {"status": "INSUFFICIENT_DATA", "bars": max(n, 0), "needed": bars}
    ra, rb = np.diff(a) / a[:-1], np.diff(b) / b[:-1]
    asset_ret = (a[-1] / a[0] - 1.0) * 100.0
    btc_ret = (b[-1] / b[0] - 1.0) * 100.0
    ratio_change = ((a[-1] / b[-1]) / (a[0] / b[0]) - 1.0) * 100.0
    var_b = float(np.var(rb))
    flat = var_b == 0 or float(np.var(ra)) == 0
    corr = None if flat else float(np.corrcoef(ra, rb)[0, 1])
    beta = None if var_b == 0 else float(np.cov(ra, rb, bias=True)[0, 1] / var_b)
    down = rb < 0
    downside_beta = None
    if int(down.sum()) >= 5 and float(np.var(rb[down])) > 0:
        downside_beta = float(np.cov(ra[down], rb[down], bias=True)[0, 1] / np.var(rb[down]))
    relative = asset_ret - btc_ret
    if corr is not None and corr < 0.3:
        behaviour = "DECOUPLED"
    elif abs(relative) <= max(1.0, 0.25 * abs(btc_ret)):
        behaviour = "MOVING_WITH_BTC"
    else:
        behaviour = "OUTPERFORMING_BTC" if relative > 0 else "UNDERPERFORMING_BTC"

    def r(x: Optional[float], digits: int = 3) -> Optional[float]:
        return None if x is None else round(float(x), digits)

    return {
        "status": "OK", "bars": n, "from_ts": stamps[0], "to_ts": stamps[-1],
        "return_pct": r(asset_ret, 2), "btc_return_pct": r(btc_ret, 2), "relative_to_btc_pct": r(relative, 2),
        "ratio_to_btc_change_pct": r(ratio_change, 2), "correlation": r(corr), "beta": r(beta),
        "downside_beta": r(downside_beta), "volatility_pct": r(float(np.std(ra)) * np.sqrt(n) * 100.0, 2),
        "behaviour": behaviour,
    }


def btc_regime(daily: list[Candle]) -> dict[str, Any]:
    closes = np.array([c.close for c in sorted(daily, key=lambda c: c.timestamp)[:-1]], dtype=float)
    if len(closes) < 50 or np.any(closes <= 0):
        return {"state": "INSUFFICIENT_DATA", "bars": int(len(closes))}
    rets = np.diff(closes) / closes[:-1]
    ret30 = (closes[-1] / closes[-31] - 1.0) * 100.0
    above_mean = bool(closes[-1] > closes[-50:].mean())
    state = "RISK_ON" if ret30 > 5 and above_mean else ("RISK_OFF" if ret30 < -5 and not above_mean else "NEUTRAL")
    return {
        "state": state, "return_30d_pct": round(float(ret30), 2), "above_50d_mean": above_mean,
        "drawdown_from_90d_high_pct": round(float((closes[-1] / closes[-90:].max() - 1.0) * 100.0), 2),
        "daily_volatility_30d_pct": round(float(np.std(rets[-30:]) * 100.0), 2),
        "daily_volatility_90d_pct": round(float(np.std(rets[-90:]) * 100.0), 2),
        "window": "daily bars", "source": SOURCE,
    }


def analyze_cross_asset(candles: dict[tuple[str, int], list[Candle]], pairs: list[str]) -> dict[str, Any]:
    quote = pairs[0].split("-")[1] if pairs else "EUR"
    btc = f"BTC-{quote}"
    assets: dict[str, Any] = {}
    for pair in pairs:
        if pair == btc:
            continue
        windows = {
            label: relative_window(candles.get((pair, minutes), []), candles.get((btc, minutes), []), bars)
            for label, (minutes, bars) in WINDOWS.items()
        }
        recent, long = windows["30d"].get("correlation"), windows["90d"].get("correlation")
        assets[pair.split("-")[0]] = {
            "pair": pair,
            "windows": windows,
            "correlation_change_30d_vs_90d": None if recent is None or long is None else round(recent - long, 3),
        }
    pairwise: dict[str, float] = {}
    for i, first in enumerate(pairs):
        for second in pairs[i + 1:]:
            window = relative_window(candles.get((first, 1440), []), candles.get((second, 1440), []), 30)
            if window.get("correlation") is not None:
                pairwise[f"{first}|{second}"] = window["correlation"]
    return {
        "correlations_30d": pairwise,
        "computed_at": utc_now_iso(), "source": SOURCE, "benchmark": btc,
        "btc_regime": btc_regime(candles.get((btc, 1440), [])), "assets": assets,
        "missing": [f"{a} {w}" for a, v in assets.items() for w, x in v["windows"].items() if x["status"] != "OK"],
    }


def refresh_cross_asset(config: AppConfig, db: Database, pairs: list[str], feed: Optional[MarketDataFeed] = None) -> dict[str, Any]:
    feed = feed or MarketDataFeed(config, db)
    quote = pairs[0].split("-")[1] if pairs else "EUR"
    wanted = list(dict.fromkeys([f"BTC-{quote}", *pairs]))
    candles = {(p, m): feed.fetch_public_ohlcv_warmup(p, interval_minutes=m) for p in wanted for m in (60, 1440)}
    result = analyze_cross_asset(candles, wanted)
    db.set_state(STATE_KEY, json.dumps(result))
    return result


def load_cross_asset(db: Database) -> dict[str, Any]:
    raw = db.get_state(STATE_KEY, "")
    return json.loads(raw) if raw else {}


def prompt_lines(result: dict[str, Any]) -> str:
    if not result:
        return "- not computed"
    regime = result["btc_regime"]
    lines = [f"- BTC regime: {regime['state']}" + (
        f" (30d {regime['return_30d_pct']:+}%, daily vol {regime['daily_volatility_30d_pct']}%)" if "return_30d_pct" in regime else ""
    )]
    for asset, data in result["assets"].items():
        parts = []
        for label, w in data["windows"].items():
            if w["status"] != "OK":
                parts.append(f"{label}: no data")
                continue
            parts.append(f"{label}: {w['relative_to_btc_pct']:+}% vs BTC ({w['behaviour']}, corr {w['correlation']}, beta {w['beta']}, downside beta {w['downside_beta']})")
        lines.append(f"- {asset}: " + "; ".join(parts))
    return "\n".join(lines)
