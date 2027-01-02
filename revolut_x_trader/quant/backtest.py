"""Portfolio backtest: target weights in, an equity curve after costs out.

A decision made when bar t closes is carried out at the open of bar t + `delay` (1 by default), so a strategy can never trade
on a price it has not seen. Long only, no borrowing: buys are scaled down to the cash that exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol, Sequence

import numpy as np

from revolut_x_trader.quant.bars import DAY_MS, Bars


class Costs(Protocol):
    def one_way_bps(self, symbols: Sequence[str], order_value_quote: np.ndarray, daily_volume_quote: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class FlatCosts:
    bps: float

    def one_way_bps(self, symbols: Sequence[str], order_value_quote: np.ndarray, daily_volume_quote: np.ndarray) -> np.ndarray:
        return np.full(len(order_value_quote), self.bps)


@dataclass(frozen=True)
class Trip:
    """One holding from flat to flat (or to the end of the data), costs included."""

    symbol: str
    opened_ms: int
    closed_ms: int
    invested: float  # the most money tied up at one time
    result: float
    stopped: bool
    still_open: bool

    @property
    def pct(self) -> float:
        return self.result / self.invested


@dataclass(frozen=True)
class Result:
    time: np.ndarray  # close of each bar
    step_ms: int
    capital: float
    equity: np.ndarray
    invested: np.ndarray  # share of equity in coins at the close
    traded: np.ndarray  # money traded in the bar, buys plus sells
    cost: np.ndarray
    trips: tuple[Trip, ...]
    weights: np.ndarray  # share of equity per coin at the close

    def daily(self) -> tuple[np.ndarray, np.ndarray]:
        """(UTC day number, return) from the last equity value of each day."""
        day = (self.time - 1) // DAY_MS
        last = np.flatnonzero(np.append(np.diff(day) > 0, True))
        value = np.concatenate([[self.capital], self.equity[last]])
        return day[last], value[1:] / value[:-1] - 1


def _fill_forward(x: np.ndarray) -> np.ndarray:
    row = np.where(np.isfinite(x), np.arange(len(x))[:, None], 0)
    return np.take_along_axis(x, np.maximum.accumulate(row, axis=0), axis=0)


def daily_turnover(bars: Bars, days: int = 30) -> np.ndarray:
    """Average turnover per day over the last `days`, known at each close. Missing bars count as no trading."""
    n = max(1, days * DAY_MS // bars.step_ms)
    total = np.cumsum(np.nan_to_num(bars.volume), axis=0)
    total[n:] = total[n:] - total[:-n]
    return total / days


def run(
    bars: Bars,
    weights: np.ndarray,
    costs: Costs,
    *,
    capital: float = 10_000.0,
    band: float = 0.01,
    min_order: float = 5.0,
    delay: int = 1,
    stops: Optional[np.ndarray] = None,
    stop_slippage_bps: float = 20.0,
    stop_pause: int = 5,
    gone_haircut: float = 0.10,
) -> Result:
    """Simulate `weights` [time, coin], the wanted share of equity per coin. NaN means "leave this coin as it is".

    band          ignore a change smaller than this share of equity (leaving a coin completely is never ignored)
    stops         price per coin decided at the close of each bar, in force during the bar `delay` later; NaN = none
    stop_pause    bars without a new entry after a stop
    gone_haircut  loss on a coin that stops trading for good while it is held
    """
    if weights.shape != bars.close.shape or (stops is not None and stops.shape != bars.close.shape):
        raise ValueError("weights and stops need one row per bar and one column per coin")
    if delay < 1:
        raise ValueError("a decision cannot be carried out before the next bar")
    if np.nanmin(weights, initial=0.0) < 0 or np.nansum(weights, axis=1).max(initial=0.0) > 1 + 1e-9 or np.isinf(weights).any():
        raise ValueError("weights must be between 0 and 1 and add up to at most 1: no shorting, no borrowing")
    t_end, n = weights.shape
    mark, size = _fill_forward(bars.close), daily_turnover(bars)
    live = np.isfinite(bars.open) & np.isfinite(bars.close) & (np.nan_to_num(bars.volume) > 0)
    last_seen = np.where(live.any(axis=0), t_end - 1 - np.argmax(live[::-1], axis=0), -1)
    decided = np.isfinite(weights)
    any_decision = decided.any(axis=1)

    cash, units = capital, np.zeros(n)
    equity, share, traded, paid, held = np.zeros(t_end), np.zeros(t_end), np.zeros(t_end), np.zeros(t_end), np.zeros((t_end, n))
    opened, put_in, taken_out, tied_up = np.zeros(n, dtype=np.int64), np.zeros(n), np.zeros(n), np.zeros(n)
    blocked_until = np.zeros(n, dtype=np.int64)
    trips: list[Trip] = []

    def close_trips(which: np.ndarray, when: int, stopped: bool = False) -> None:
        for k in np.flatnonzero(which):
            trips.append(Trip(bars.symbols[k], int(opened[k]), when, float(tied_up[k]), float(taken_out[k] - put_in[k]), stopped, False))
            units[k] = put_in[k] = taken_out[k] = tied_up[k] = 0.0

    for t in range(t_end):
        open_ms, row = int(bars.time[t]), t - delay
        price = np.where(live[t], bars.open[t], mark[t - 1] if t else np.nan)
        if row >= 0 and any_decision[row]:
            have = np.where(units > 0, units * price, 0.0)
            worth = cash + have.sum()
            want = np.where(decided[row], np.nan_to_num(weights[row]) * worth, have)
            want = np.where((t < blocked_until) & (want > have), have, want)
            change = np.where(live[t], want - have, 0.0)
            leaving = (want <= 0) & (have > 0)
            change = np.where((np.abs(change) < max(band * worth, min_order)) & ~leaving, 0.0, change)
            if change.any():
                rate = costs.one_way_bps(bars.symbols, np.abs(change), size[row]) / 1e4
                sell, buy = np.clip(-change, 0.0, have), np.clip(change, 0.0, None)
                cash += (sell * (1 - rate)).sum()
                need = (buy * (1 + rate)).sum()
                if need > cash:
                    buy *= max(cash, 0.0) / need
                cash -= (buy * (1 + rate)).sum()
                fresh = (buy > 0) & (units <= 0)
                opened[fresh] = open_ms
                put_in += buy * (1 + rate)
                taken_out += sell * (1 - rate)
                tied_up = np.maximum(tied_up, put_in - taken_out)
                units = units + np.divide(buy - sell, price, out=np.zeros(n), where=live[t])
                traded[t] += (buy + sell).sum()
                paid[t] += ((buy + sell) * rate).sum()
                gone = leaving & live[t]
                units[gone] = 0.0
                close_trips(gone, open_ms)
        if stops is not None and row >= 0:
            level = stops[row]
            hit = (units > 0) & live[t] & np.isfinite(level) & (bars.low[t] <= np.nan_to_num(level))
            if hit.any():
                value = np.where(hit, units * np.minimum(bars.open[t], np.nan_to_num(level)), 0.0)
                rate = costs.one_way_bps(bars.symbols, value, size[row]) / 1e4 + stop_slippage_bps / 1e4
                cash += (value * (1 - rate)).sum()
                taken_out += value * (1 - rate)
                traded[t] += value.sum()
                paid[t] += (value * rate).sum()
                blocked_until[hit] = t + 1 + stop_pause
                close_trips(hit, open_ms + bars.step_ms, stopped=True)
        lost = (units > 0) & (last_seen < t)
        if lost.any():
            value = np.where(lost, units * mark[t], 0.0) * (1 - gone_haircut)
            cash += value.sum()
            taken_out += value
            close_trips(lost, open_ms)
        value = np.where(units > 0, units * mark[t], 0.0)
        equity[t] = cash + value.sum()
        share[t] = value.sum() / equity[t]
        held[t] = value / equity[t]
    end = int(bars.time[-1]) + bars.step_ms
    for k in np.flatnonzero(units > 0):
        worth_now = float(taken_out[k] + units[k] * mark[-1, k] - put_in[k])
        trips.append(Trip(bars.symbols[k], int(opened[k]), end, float(tied_up[k]), worth_now, False, True))
    return Result(bars.time + bars.step_ms, bars.step_ms, capital, equity, share, traded, paid, tuple(trips), held)


Build = Callable[..., np.ndarray]


def look_ahead(build: Build, bars: Bars, tradable: np.ndarray, params: dict[str, Any], rows: Sequence[int]) -> list[int]:
    """Rows where a strategy decides differently once it can see later bars. Must be empty."""
    full = build(bars, tradable, **params)
    return [r for r in rows if not np.allclose(build(bars.until(r), tradable[: r + 1], **params)[r], full[r], rtol=1e-6, atol=1e-9, equal_nan=True)]
