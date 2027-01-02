"""Funding rates of perpetual futures as a measure of crowding. Round three of the research protocol.

    python -m revolut_x_trader.quant.funding download <daily.npz> <funding.npz>
    python -m revolut_x_trader.quant.funding judge <daily.npz> <funding.npz> <register folder> <report.json>

Only the spot market is traded. The futures are read, never used: they are not available on Revolut X.
"""

from __future__ import annotations

import json
import sys
import time as clock
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

from revolut_x_trader.quant import signals as sg
from revolut_x_trader.quant import stats, trials
from revolut_x_trader.quant.backtest import run
from revolut_x_trader.quant.bars import DAY_MS, Bars, load_bars
from revolut_x_trader.quant.costs import CostModel
from revolut_x_trader.quant.data import liquid_universe
from revolut_x_trader.quant.judge import basket, verdict
from revolut_x_trader.quant.search import UNIVERSE
from revolut_x_trader.quant.strategies import _market_up, _only

URL = "https://fapi.binance.com/fapi/v1/fundingRate"
FIRST = 1_567_296_000_000  # 2019-09-01
COINS = 20
GRID: dict[str, dict[str, list[Any]]] = {
    "crowding": {"days": [1, 3, 7], "above": [0.8, 0.9]},
    "unloved": {"days": [3, 7, 14], "market": [0, 100]},
    "capitulation": {"days": [1, 3, 7], "hold": [3, 7, 14]},
}


def daily_sum(times: np.ndarray, rates: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Funding paid per UTC day. A payment at midnight belongs to the day that begins, so a day is complete when its bar closes."""
    day = times // DAY_MS - days[0] // DAY_MS
    out = np.full(len(days), np.nan)
    for k in np.unique(day[(day >= 0) & (day < len(days))]):
        out[k] = rates[day == k].sum()
    return out


def download(daily: Path, target: Path, pause: float = 0.65) -> None:
    """Coins that were ever among the 20 most traded. Ends with 2025: the final year stays closed."""
    bars = load_bars(daily)
    end = trials.SEALED_FROM
    bars = bars.between(FIRST, end)
    wanted = np.flatnonzero(_only(bars, liquid_universe(bars, UNIVERSE), COINS).any(axis=0))
    names, columns = [], []
    with httpx.Client(timeout=30) as client:
        for k in wanted:
            name, at, times, rates = bars.symbols[k], FIRST, [], []
            while at < end:
                answer = client.get(URL, params={"symbol": f"{name}USDT", "startTime": at, "endTime": end - 1, "limit": 1000})
                clock.sleep(pause)
                if answer.status_code == 400:  # never had a future
                    break
                answer.raise_for_status()
                rows = answer.json()
                times += [int(r["fundingTime"]) for r in rows]
                rates += [float(r["fundingRate"]) for r in rows]
                if len(rows) < 1000:
                    break
                at = times[-1] + 1
            print(name, len(times), flush=True)
            if times:
                names.append(name)
                columns.append(daily_sum(np.array(times), np.array(rates), bars.time))
    np.savez_compressed(target, symbols=np.array(names), time=bars.time, funding=np.column_stack(columns))


@lru_cache(maxsize=2)
def _table(source: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    with np.load(source, allow_pickle=False) as z:
        return [str(s) for s in z["symbols"]], z["time"], z["funding"]


def funding(bars: Bars, source: str) -> np.ndarray:
    """[day, coin] on the grid of `bars`; NaN where there is no future or no data."""
    names, time, values = _table(source)
    out = np.full(bars.close.shape, np.nan)
    rows = np.searchsorted(time, bars.time)
    known = (rows < len(time)) & (time[np.minimum(rows, len(time) - 1)] == bars.time)
    for k, name in enumerate(names):
        if name in bars.symbols:
            out[known, bars.symbols.index(name)] = values[rows[known], k]
    return out


def crowding(bars: Bars, tradable: np.ndarray, source: str, days: int = 3, above: float = 0.9) -> np.ndarray:
    """Hold Bitcoin except while its funding is among the highest of the past year."""
    k = bars.symbols.index("BTC")
    level = sg.rolling_mean(funding(bars, source)[:, [k]], days)[:, 0]
    w = np.zeros(bars.close.shape)
    for t in range(len(w)):
        past = level[max(0, t - 365) : t]
        past = past[np.isfinite(past)]
        crowded = len(past) >= 90 and np.isfinite(level[t]) and level[t] > np.quantile(past, above)
        w[t, k] = float(tradable[t, k] and not crowded)
    return w


def unloved(bars: Bars, tradable: np.ndarray, source: str, days: int = 7, market: int = 100, hold: int = 5, every: int = 7) -> np.ndarray:
    """The `hold` coins with the lowest funding among the most traded, in equal parts, renewed weekly."""
    level = sg.rolling_mean(funding(bars, source), days)
    allowed = _only(bars, tradable, COINS) & np.isfinite(level)
    chosen = (np.nan_to_num(sg.rank(-level, allowed), nan=np.inf) < hold) & _market_up(bars, market) & (allowed.sum(axis=1, keepdims=True) >= 2 * hold)
    return sg.every(chosen / hold, bars.time, bars.step_ms, every)


def capitulation(bars: Bars, tradable: np.ndarray, source: str, days: int = 3, hold: int = 7) -> np.ndarray:
    """Bitcoin and Ether, half each, for `hold` days after average funding was below zero."""
    level = sg.rolling_mean(funding(bars, source), days)
    w = np.zeros(bars.close.shape)
    for name in ("BTC", "ETH"):
        k = bars.symbols.index(name)
        negative = np.nan_to_num(level[:, k], nan=1.0) < 0
        recent = np.convolve(negative, np.ones(hold), "full")[: len(negative)] > 0
        w[:, k] = 0.5 * (recent & tradable[:, k])
    return w


FAMILIES: dict[str, Callable[..., np.ndarray]] = {"crowding": crowding, "unloved": unloved, "capitulation": capitulation}


def _near(a: dict[str, Any], b: dict[str, Any], grid: dict[str, list[Any]]) -> bool:
    return sum(abs(v.index(a[k]) - v.index(b[k])) for k, v in grid.items()) == 1


def judge(daily: Path, source: Path, register: Path) -> dict[str, Any]:
    """Every variant on 2018 to 2022, three per family on 2023 to 2025, by the nine requirements of the protocol."""
    everything = load_bars(daily)
    rows, counted = [], {}
    cut = {s: everything.between(int(everything.time[0]), trials.STAGES[s][1]) for s in ("development", "validation")}
    liquid = {s: liquid_universe(b, UNIVERSE) for s, b in cut.items()}
    tried: dict[str, list[dict[str, Any]]] = {}
    for family, grid in GRID.items():
        tried[family] = [
            trials.evaluate(register, family, FAMILIES[family], {"source": source.as_posix(), **dict(zip(grid, v))}, cut["development"], liquid["development"], CostModel(), "development", market="BTC")
            for v in product(*grid.values())
        ]
        counted[family] = len(tried[family])
    daily_sharpes = np.array([r["performance"]["sharpe"] for r in trials.registered(register, "development")]) / np.sqrt(stats.YEAR)
    bars = cut["validation"]
    even = stats.sharpe(trials._inside(run(bars, basket(bars, liquid["validation"]), CostModel()), "validation")[1])
    for family, members in tried.items():
        def near(r: dict[str, Any]) -> list[float]:
            return [x["performance"]["sharpe"] for x in members if _near(r["params"], x["params"], GRID[family])]
        best = sorted(members, key=lambda r: float(np.median([r["performance"]["sharpe"], *near(r)])), reverse=True)[:3]
        overfit = stats.overfitting(trials.matrix(register, members)[1])
        for before in best:
            r = trials.evaluate(register, family, FAMILIES[family], before["params"], bars, liquid["validation"], CostModel(), "validation", market="BTC")
            own = before["performance"]["sharpe"]
            deflated = stats.deflated_sharpe(trials.matrix(register, [r])[1][:, 0], daily_sharpes)
            rules = verdict(r, even, deflated, overfit, float(np.median(near(before))) / own if own > 0 else 0.0)
            shown = {k: v for k, v in r["params"].items() if k != "source"}
            rows.append({"family": family, "params": shown, "passed": all(rules.values()), "failed": [k[0] for k, ok in rules.items() if not ok],
                         "development": before["performance"], "validation": r["performance"], "trading": r["trading"], "alpha": r["against_market"],
                         "market": r["market"], "deflated_sharpe": deflated, "overfitting": overfit})
    return {"attempts": counted, "attempts_of_all_rounds": len(daily_sharpes), "basket_sharpe": even, "candidates": rows,
            "development": {f: [{"params": {k: v for k, v in r["params"].items() if k != "source"}, "sharpe": r["performance"]["sharpe"], "market": r["market"]["sharpe"], "alpha_t": r["against_market"]["t"]} for r in m] for f, m in tried.items()}}


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        result = judge(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
        Path(sys.argv[5]).write_text(json.dumps(result, indent=1), "utf-8")
        print("passed:", [(c["family"], c["params"]) for c in result["candidates"] if c["passed"]] or "none")
