"""Runs every parameter combination of every strategy family on the development period and registers each one.

    python -m revolut_x_trader.quant.search <daily.npz> <register folder> [processes] [panic]

With `panic` the file holds hourly bars and only that family runs.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any, Iterator

from revolut_x_trader.quant import strategies, trials
from revolut_x_trader.quant.bars import load_bars
from revolut_x_trader.quant.costs import CostModel
from revolut_x_trader.quant.data import liquid_universe

UNIVERSE = 50
GRID: dict[str, dict[str, list[Any]]] = {
    "trend": {"windows": [(10, 20, 40), (20, 50, 100), (50, 100, 200)], "coins": [2, 5, 10, 20], "vol_target": [0.4, 0.8], "every": [1, 7]},
    "breakout": {"enter": [20, 50, 100], "leave": [10, 20, 40], "coins": [2, 10, 20], "market": [0, 100]},
    "momentum": {"days": [7, 14, 30, 60, 90], "coins": [20, 50], "hold": [3, 5, 10], "market": [0, 100]},
    "volume_momentum": {"days": [7, 14, 30], "surge": [1.0, 1.5], "coins": [20, 50], "market": [0, 100]},
    "dip": {"n": [2, 3, 5], "below": [10.0, 20.0, 30.0], "trend_days": [0, 100, 200], "coins": [10, 30]},
    "relative_value": {"n": [10, 20, 40], "z": [1.5, 2.0, 2.5], "coins": [10, 30], "market": [0, 100]},
    "calm": {"days": [30, 90], "coins": [20, 50], "hold": [3, 5, 10], "market": [0, 100]},
    "timing": {"fast": [5, 10, 20, 50], "slow": [50, 100, 200], "vol_target": [0.5, 1.0], "eth": [0.0, 0.5]},
    "weekday": {"days": [(d,) for d in range(7)], "coins": [1, 5], "trend_days": [0, 50]},
    "learned": {"ahead": [3, 7, 14], "ridge": [100.0, 3000.0], "hold": [3, 5, 10], "market": [0, 100]},
}
PANIC: dict[str, dict[str, list[Any]]] = {  # round two, hourly bars
    "panic": {"fall_hours": [6, 24, 72], "sigmas": [3.0, 4.0, 5.0], "hold_hours": [24, 72], "trend_days": [0, 100]},
}


def variants(grids: dict[str, dict[str, list[Any]]] = GRID) -> Iterator[tuple[str, dict[str, Any]]]:
    for family, grid in grids.items():
        for values in product(*grid.values()):
            params = dict(zip(grid, values))
            if params.get("fast", 0) < params.get("slow", 1) and params.get("leave", 0) < params.get("enter", 1):
                yield family, params


def attempt(job: tuple[str, str, str, dict[str, Any]]) -> str:
    data, register, family, params = job
    bars = load_bars(Path(data))
    bars = bars.between(int(bars.time[0]), trials.STAGES["development"][1])
    try:
        r = trials.evaluate(Path(register), family, getattr(strategies, family), params, bars, liquid_universe(bars, 30 if family in PANIC else UNIVERSE), CostModel(), "development", market="BTC")
    except Exception as problem:  # one broken variant must not stop the others, but it must be visible
        return f"FAILED {family} {params}: {problem!r}"
    return f"{family} {params} sharpe {r['performance']['sharpe']:.2f} market {r['market']['sharpe']:.2f}"


if __name__ == "__main__":
    jobs = [(sys.argv[1], sys.argv[2], family, params) for family, params in variants(PANIC if sys.argv[4:] == ["panic"] else GRID)]
    print(len(jobs), "variants", flush=True)
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as pool:
        for line in pool.map(attempt, jobs):
            print(line, flush=True)
    print("done", flush=True)
