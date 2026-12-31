"""BTC against individual assets: market-wide moves, decoupling, windows and missing data."""

import numpy as np

from revolut_x_trader.models import Candle
from revolut_x_trader.research.cross_asset import analyze_cross_asset, btc_regime, prompt_lines, relative_window


def _series(pair, returns, minutes=60, start=100.0):
    price, out = start, []
    for i, r in enumerate([0.0, *returns, 0.0]):  # trailing bar stands for the forming candle
        price *= 1.0 + r
        out.append(Candle(pair=pair, interval_minutes=minutes, timestamp=1_700_000_000 + i * minutes * 60,
                          open=price, high=price, low=price, close=price))
    return out


def _noise(n, seed, scale=0.01):
    return np.random.default_rng(seed).normal(0, scale, n)


def test_market_wide_move_with_higher_beta():
    btc = _noise(168, 1) + 0.001
    w = relative_window(_series("ETH-EUR", btc * 1.05), _series("BTC-EUR", btc), 168)
    assert w["correlation"] > 0.99 and 1.0 < w["beta"] < 1.1 and w["downside_beta"] > 1.0


def test_asset_specific_catalyst_outperforms_while_btc_rises_and_underperforms_on_bad_news():
    btc = _noise(168, 2) + 0.001
    up = relative_window(_series("SOL-EUR", btc + 0.002), _series("BTC-EUR", btc), 168)
    down = relative_window(_series("XRP-EUR", btc - 0.003), _series("BTC-EUR", btc), 168)
    assert up["behaviour"] == "OUTPERFORMING_BTC" and down["behaviour"] == "UNDERPERFORMING_BTC"
    assert down["btc_return_pct"] > 0 > down["relative_to_btc_pct"]


def test_decoupling_and_correlation_change_between_windows():
    btc_daily = _noise(90, 3)
    asset_daily = np.concatenate([btc_daily[:60], _noise(30, 99)])
    result = analyze_cross_asset(
        {("BTC-EUR", 1440): _series("BTC-EUR", btc_daily, 1440), ("SOL-EUR", 1440): _series("SOL-EUR", asset_daily, 1440)},
        ["BTC-EUR", "SOL-EUR"],
    )
    sol = result["assets"]["SOL"]
    assert sol["windows"]["30d"]["behaviour"] == "DECOUPLED" and sol["correlation_change_30d_vs_90d"] < -0.3
    assert "SOL 24h" in result["missing"]  # no hourly data was supplied: reported, not filled in


def test_missing_data_is_reported_and_regime_needs_history():
    assert relative_window([], _series("BTC-EUR", _noise(24, 4)), 24)["status"] == "INSUFFICIENT_DATA"
    assert btc_regime(_series("BTC-EUR", _noise(10, 5), 1440))["state"] == "INSUFFICIENT_DATA"
    assert btc_regime(_series("BTC-EUR", [0.004] * 90, 1440))["state"] == "RISK_ON"
    assert btc_regime(_series("BTC-EUR", [-0.004] * 90, 1440))["state"] == "RISK_OFF"
    assert prompt_lines({}) == "- not computed"
