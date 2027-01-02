"""Scheduled announcements, funding rates and the testability of collected events."""

from datetime import date, datetime, timezone

import numpy as np
import pytest

from revolut_x_trader.evaluation.testability import assess_events, smallest_edge_pct, trades_needed
from revolut_x_trader.quant import events, funding
from revolut_x_trader.quant.backtest import FlatCosts, look_ahead
from revolut_x_trader.quant.bars import DAY_MS, HOUR_MS, Bars
from revolut_x_trader.storage.db import Database

START = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def _bars(price: np.ndarray, step: int, names: tuple[str, ...]) -> Bars:
    time = START + np.arange(len(price)) * step
    return Bars(names, time, step, price, price, price, price, np.full(price.shape, 1e9))


@pytest.mark.parametrize("day, utc", [
    ("2021-03-10", (13, 30)), ("2021-03-17", (12, 30)), ("2021-03-14", (12, 30)), ("2021-03-13", (13, 30)),
    ("2021-11-05", (12, 30)), ("2021-11-07", (13, 30)), ("2021-11-10", (13, 30)),
])
def test_new_york_summer_time(day: str, utc: tuple[int, int]) -> None:
    got = datetime.fromtimestamp(events.new_york(date.fromisoformat(day), 8, 30) / 1000, timezone.utc)
    assert (got.date().isoformat(), got.hour, got.minute) == (day, *utc)


def test_schedule_is_ordered_and_ends_before_the_sealed_year() -> None:
    when = [t for t, _ in events.schedule()]
    assert when == sorted(when) and len(when) == len(set(when)) == 253
    assert when[-1] < events.STAGES["final"][0]


def _study(move_at: int, size: float) -> tuple[events.Study, int]:
    rng = np.random.default_rng(1)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 24 * 60)))
    price[move_at:] *= 1 + size
    return events.Study(_bars(np.column_stack([price, price]), HOUR_MS, ("BTC", "ETH")), FlatCosts(10)), START


def test_first_reaction_is_measured_before_the_purchase() -> None:
    row = 24 * 40 + 13
    study, start = _study(row + 1, 0.05)
    at = start + row * HOUR_MS + 30 * 60_000  # 13:30, like a US release
    act, size = study.reaction(at)
    assert act == row + 2 and size > 5  # 15:00 is the first open at least an hour later
    assert study.trade("up", 24, at) == (row + 2, row + 26)
    assert study.trade("down", 24, at) is None
    assert study.trade("before", 24, at) == (row - 24, row)
    buy, sell = study.trade("after", 24, at) or (0, 0)
    assert abs(study.gross(buy, sell)) < 0.02  # the jump itself is not earned


def test_trades_do_not_overlap_and_costs_are_charged_twice() -> None:
    study, start = _study(1, 0.0)
    times = [start + (24 * 35 + k * 24) * HOUR_MS for k in range(6)]
    when, net = study.trades("after", 72, times)
    assert len(when) == 2 and when[1] - when[0] >= 72 * HOUR_MS
    dear = study.trades("after", 72, times, factor=2.0)[1]
    assert net - dear == pytest.approx(0.002)


def test_ordinary_days_keep_away_from_announcements() -> None:
    marks = np.array([t for t, _ in events.schedule()])
    days = events.ordinary_days(("fomc",), *events.STAGES["development"])
    assert days and min(np.abs(marks - t).min() for t in days) >= 2 * DAY_MS


def test_holm_and_power() -> None:
    assert events.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert trades_needed(1.0) == pytest.approx(149, abs=1)
    assert smallest_edge_pct(trades_needed(1.0)) == pytest.approx(1.0, abs=0.01) and smallest_edge_pct(0) is None


def test_funding_at_midnight_belongs_to_the_new_day() -> None:
    days = START + np.arange(3) * DAY_MS
    times = np.array([START + 8 * HOUR_MS, START + DAY_MS + 3, START + DAY_MS + 8 * HOUR_MS])
    got = funding.daily_sum(times, np.array([1.0, 2.0, 4.0]), days)
    assert got[:2].tolist() == [1.0, 6.0] and np.isnan(got[2])


@pytest.mark.parametrize("name, params", [("crowding", {"days": 1, "above": 0.8}), ("unloved", {"days": 3, "market": 0}), ("capitulation", {"days": 3, "hold": 3})])
def test_funding_strategies_see_no_later_data(tmp_path, name: str, params: dict) -> None:
    rng = np.random.default_rng(3)
    names = ("BTC", "ETH", *(f"C{i}" for i in range(12)))
    bars = _bars(100 * np.exp(np.cumsum(rng.normal(0, 0.03, (400, 14)), axis=0)), DAY_MS, names)
    source = tmp_path / "funding.npz"
    np.savez_compressed(source, symbols=np.array(names), time=bars.time, funding=rng.normal(0, 1e-3, (400, 14)))
    tradable = np.ones(bars.close.shape, dtype=bool)
    build, given = funding.FAMILIES[name], {"source": str(source), **params}
    weights = build(bars, tradable, **given)
    assert np.nansum(weights) > 0 and np.nansum(weights, axis=1).max() <= 1 + 1e-9
    assert look_ahead(build, bars, tradable, given, [150, 251, 348, 390]) == []


def test_empty_database_has_nothing_to_test(tmp_path) -> None:
    found = assess_events(Database(tmp_path / "x.db"))
    assert found["testable_events"] == 0 and found["testable_now"] is False
