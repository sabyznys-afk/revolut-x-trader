"""The register of attempts: nothing unregistered, nothing from the sealed year, nothing that looks ahead."""

import json
from pathlib import Path

import numpy as np
import pytest

from revolut_x_trader.quant import signals as sg
from revolut_x_trader.quant import trials
from revolut_x_trader.quant.backtest import FlatCosts
from revolut_x_trader.quant.bars import DAY_MS, Bars


def market(first: int = 2021, last: int = 2023) -> tuple[Bars, np.ndarray]:
    time = np.arange(trials._ms(first), trials._ms(last), DAY_MS)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.001, 0.03, (len(time), 3)), axis=0))
    opened = np.vstack([close[:1], close[:-1]])
    b = Bars(("BTCUSDT", "ETHUSDT", "SOLUSDT"), time, DAY_MS, opened, np.maximum(opened, close), np.minimum(opened, close), close, np.full(close.shape, 1e8))
    return b, np.ones(close.shape, dtype=bool)


def trend(bars: Bars, tradable: np.ndarray, days: int = 20) -> np.ndarray:
    return np.where(tradable & (bars.close > sg.rolling_mean(bars.close, days)), 1 / 3, 0.0)


def cheat(bars: Bars, tradable: np.ndarray) -> np.ndarray:
    return np.where(bars.close < np.vstack([bars.close[1:], bars.close[-1:]]), 1 / 3, 0.0)


def weekly_cheat(bars: Bars, tradable: np.ndarray) -> np.ndarray:
    ahead = np.vstack([bars.close[7:], np.repeat(bars.close[-1:], 7, axis=0)])
    return sg.every(np.where(ahead > bars.close, 1 / 3, 0.0), bars.time, bars.step_ms, 7)


def outsider(bars: Bars, tradable: np.ndarray) -> np.ndarray:
    return np.full(bars.close.shape, 1 / 3)


def test_each_attempt_is_written_down_once(tmp_path: Path) -> None:
    b, ok = market()
    first = trials.evaluate(tmp_path, "trend", trend, {"days": 20}, b, ok, FlatCosts(20), "development")
    again = trials.evaluate(tmp_path, "trend", trend, {"days": 20}, b, ok, FlatCosts(20), "development")
    trials.evaluate(tmp_path, "trend", trend, {"days": 50}, b, ok, FlatCosts(20), "development")
    assert again == first and len(trials.registered(tmp_path, "development")) == 2
    dearer = trials.evaluate(tmp_path / "other", "trend", trend, {"days": 20}, b, ok, FlatCosts(200), "development")
    assert dearer["key"] != first["key"] and dearer["performance"]["total_return"] < first["performance"]["total_return"]
    assert first["costs_x3"]["total_return"] < first["costs_x2"]["total_return"] < first["performance"]["total_return"]
    days, returns, held = trials.matrix(tmp_path, trials.registered(tmp_path, "development"))
    assert returns.shape == (len(days), 2) and len(held) == len(days) == 730


def test_a_strategy_that_looks_ahead_or_leaves_the_universe_is_refused(tmp_path: Path) -> None:
    b, ok = market()
    with pytest.raises(ValueError, match="looks ahead"):
        trials.evaluate(tmp_path, "x", cheat, {}, b, ok, FlatCosts(20), "development")
    with pytest.raises(ValueError, match="looks ahead"):
        trials.evaluate(tmp_path, "x", weekly_cheat, {}, b, ok, FlatCosts(20), "development")
    ok[:, 2] = False
    with pytest.raises(ValueError, match="universe"):
        trials.evaluate(tmp_path, "x", outsider, {}, b, ok, FlatCosts(20), "development")
    assert trials.registered(tmp_path, "development") == []


def test_later_periods_stay_closed(tmp_path: Path) -> None:
    b, ok = market(2021, 2024)
    with pytest.raises(ValueError, match="after its own period"):
        trials.evaluate(tmp_path, "trend", trend, {}, b, ok, FlatCosts(20), "development")
    checked = trials.evaluate(tmp_path, "trend", trend, {}, b, ok, FlatCosts(20), "validation")
    assert checked["performance"]["days"] == 365  # earlier bars only warm the strategy up
    sealed, ok = market(2024, 2027)
    with pytest.raises(PermissionError):
        trials.evaluate(tmp_path, "trend", trend, {"days": 20}, sealed, ok, FlatCosts(20), "final")
    chosen = tmp_path / "finalists.json"
    chosen.write_text(json.dumps([{"name": "trend/trend", "params": {"days": 20}}]), "utf-8")
    with pytest.raises(PermissionError):
        trials.evaluate(tmp_path, "trend", trend, {"days": 21}, sealed, ok, FlatCosts(20), "final", frozen=chosen)
    assert trials.evaluate(tmp_path, "trend", trend, {"days": 20}, sealed, ok, FlatCosts(20), "final", frozen=chosen)["performance"]["days"] == 365
