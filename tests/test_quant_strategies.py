"""Every strategy family: never looks ahead, never leaves the universe, never borrows."""

from typing import Any, Callable

import numpy as np
import pytest

from revolut_x_trader.quant import strategies as st
from revolut_x_trader.quant.backtest import FlatCosts, look_ahead, run
from revolut_x_trader.quant.bars import DAY_MS, Bars

CASES: list[tuple[Callable[..., np.ndarray], dict[str, Any]]] = [
    (st.trend, {}), (st.breakout, {"market": 50}), (st.momentum, {"skip": 2, "offset": 3}), (st.volume_momentum, {"surge": 1.0}),
    (st.dip, {"below": 30}), (st.relative_value, {"z": 1.0}), (st.calm, {"market": 0}), (st.timing, {}),
    (st.weekday, {"days": (0, 4), "trend_days": 20}), (st.learned, {"refit": 30}),
]


def market(rows: int = 700, coins: int = 12) -> tuple[Bars, np.ndarray]:
    rng = np.random.default_rng(3)
    together = rng.normal(0.001, 0.03, (rows, 1))
    c = 50 * np.exp(np.cumsum(together + rng.normal(0, 0.03, (rows, coins)), axis=0))
    o, v = np.vstack([c[:1], c[:-1]]), 1e7 * np.exp(rng.normal(0, 0.6, (rows, coins)))
    for x in (o, c, v):
        x[:200, 7] = x[500:, 8] = np.nan  # listed late; delisted early
    b = Bars(("BTC", "ETH", *(f"C{i}" for i in range(coins - 2))), np.arange(rows) * DAY_MS, DAY_MS, o, np.fmax(o, c) * 1.01, np.fmin(o, c) * 0.99, c, v)
    seen = np.cumsum(np.isfinite(c), axis=0) > 60
    return b, seen & np.isfinite(c) & (np.arange(coins) != 11)


@pytest.mark.parametrize("build,params", CASES, ids=[c[0].__name__ for c in CASES])
def test_family(build: Callable[..., np.ndarray], params: dict[str, Any]) -> None:
    b, ok = market()
    w = build(b, ok, **params)
    assert w.shape == b.close.shape
    assert look_ahead(build, b, ok, params, range(330, 699, 11)) == []
    assert not (np.nan_to_num(w) * ~ok).any()
    assert np.nansum(w, axis=1).max() <= 1 + 1e-9 and np.nanmin(w) >= 0
    assert len(run(b, w, FlatCosts(20)).trips) > 0  # the test market is random: it must trade, not earn
