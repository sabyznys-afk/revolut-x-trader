"""Selection by neighbourhood, and every single requirement able to fail a candidate."""

from copy import deepcopy
from typing import Any

import numpy as np

from revolut_x_trader.quant import judge
from revolut_x_trader.quant.bars import DAY_MS, Bars
from revolut_x_trader.quant.search import variants
from revolut_x_trader.trading.risk import RiskLimits


def record(family: str, params: dict[str, Any], sharpe: float) -> dict[str, Any]:
    return {"family": family, "params": params, "performance": {"sharpe": sharpe}}


def test_a_lonely_peak_loses_against_a_plateau() -> None:
    members = [record(f, p, 1.0 if p["enter"] == 50 else 0.2) for f, p in variants() if f == "breakout"]
    peak = next(r for r in members if r["params"]["enter"] == 100)
    peak["performance"]["sharpe"] = 9.0
    chosen = judge.choose(members)
    assert len(chosen) == 3 and peak not in chosen and all(r["params"]["enter"] == 50 for r in chosen)


def test_every_requirement_can_fail_on_its_own() -> None:
    good = {"performance": {"total_return": 1.0, "sharpe": 1.5, "max_drawdown": 0.2}, "market": {"sharpe": 1.0}, "against_market": {"alpha_per_year": 0.2, "p": 0.01},
            "costs_x2": {"total_return": 0.5}, "one_bar_late": {"total_return": 0.5}, "years": {"2023": {"return": 1}, "2024": {"return": 1}, "2025": {"return": -1}},
            "trading": {"trades": 200, "best_trade_share": 0.1}}
    assert all(judge.verdict(good, 0.5, 0.96, 0.1, 0.8).values())
    worse: list[tuple[str, str, Any]] = [
        ("performance", "sharpe", 0.9), ("against_market", "p", 0.06), ("costs_x2", "total_return", -0.1), ("one_bar_late", "total_return", -0.1),
        ("years", "2024", {"return": -1}), ("performance", "max_drawdown", 0.36), ("trading", "trades", 99), ("trading", "best_trade_share", 0.3)]
    for part, name, value in worse:
        bad = deepcopy(good)
        bad[part][name] = value
        assert list(judge.verdict(bad, 0.5, 0.96, 0.1, 0.8).values()).count(False) == 1, name
    for numbers in ((1.6, 0.96, 0.1, 0.8), (0.5, 0.94, 0.1, 0.8), (0.5, 0.96, 0.21, 0.8), (0.5, 0.96, 0.1, 0.59)):
        assert list(judge.verdict(good, *numbers).values()).count(False) == 1


def test_the_platform_limits_hold_on_every_day() -> None:
    rng = np.random.default_rng(2)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (300, 6)), axis=0))
    bars = Bars(tuple("ABCDEF"), np.arange(300) * DAY_MS, DAY_MS, c, c * 1.01, c * 0.99, c, c * 0 + 1e7)
    wish = np.where(rng.random(c.shape) < 0.5, 0.5, 0.0)
    limits = RiskLimits.model_validate({})
    w, stops = judge.as_traded(bars, wish, limits)
    assert w.max() <= 0.2 and w.sum(axis=1).max() <= 0.7 + 1e-9 and (w > 0).sum(axis=1).max() == 3
    opened = (w[1:] > 0) & (w[:-1] == 0)
    at_risk = (w * (1 - stops / c))[1:][opened]
    assert at_risk.max() <= 0.005 + 1e-9 and not (w > wish + 1e-9).any() and np.isfinite(stops[w > 0]).all()
