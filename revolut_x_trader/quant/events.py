"""Do Bitcoin and Ether move in a usable way around scheduled announcements? Round three of the research protocol.

    python -m revolut_x_trader.quant.events <hourly.npz> <report.json>

Scheduled events have exact times that were public in advance, so a hypothesis can be tested on years of history. That is what the
news-driven experiment lacks: its events have no history, no recorded forecasts and no second look.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Any, Optional

import numpy as np

from revolut_x_trader.quant.backtest import Costs, daily_turnover
from revolut_x_trader.quant.bars import DAY_MS, HOUR_MS, Bars, load_bars
from revolut_x_trader.quant.costs import CostModel
from revolut_x_trader.quant.trials import STAGES

RELEASE = {"fomc": (14, 0), "cpi": (8, 30), "jobs": (8, 30)}  # hour and minute in New York
COINS = ("BTC", "ETH")
IDEAS: dict[str, tuple[int, ...]] = {"before": (24,), "up": (24, 72), "down": (24, 72), "after": (24, 72)}
ORDER_VALUE = 1000.0
LEAST_TRADES = 30


def new_york(day: date, hour: int, minute: int) -> int:
    """Milliseconds UTC of a daytime clock time in New York. Written out because Windows has no time zone database of its own.

    Summer time since 2007: from the second Sunday of March to the first Sunday of November.
    """
    march, november = date(day.year, 3, 8), date(day.year, 11, 1)
    summer = march + timedelta((6 - march.weekday()) % 7) <= day < november + timedelta((6 - november.weekday()) % 7)
    return ((day - date(1970, 1, 1)).days * 24 + hour + (4 if summer else 5)) * HOUR_MS + minute * 60_000


def schedule(kinds: tuple[str, ...] = tuple(RELEASE)) -> list[tuple[int, str]]:
    """(time in ms UTC, kind), in order."""
    dates = json.loads(Path(__file__).with_name("macro_dates.json").read_text("utf-8"))
    return sorted((new_york(date.fromisoformat(d), *RELEASE[kind]), kind) for kind in kinds for d in dates[kind])


class Study:
    """One trade is an equal purchase of both coins at an hourly open and their sale at a later one."""

    def __init__(self, bars: Bars, costs: Optional[Costs] = None) -> None:
        self.bars = bars.pick(COINS)
        self.costs = costs or CostModel()
        self.open, self.start = self.bars.open, int(self.bars.time[0])
        self.turnover = daily_turnover(self.bars)

    def row(self, at_ms: int) -> int:
        """Last bar that opens at or before this time."""
        return (at_ms - self.start) // HOUR_MS

    def gross(self, buy: int, sell: int) -> float:
        return float((self.open[sell] / self.open[buy] - 1).mean())

    def cost(self, buy: int) -> float:
        rate = self.costs.one_way_bps(COINS, np.full(2, ORDER_VALUE / 2), self.turnover[buy - 1]) / 1e4
        return float(2 * rate.mean())

    def reaction(self, at_ms: int) -> tuple[int, float]:
        """(row at whose open one can act, size of the first move in standard deviations). Uses opens up to that row only."""
        base, act = self.row(at_ms), self.row(at_ms + HOUR_MS - 1) + 1
        act = act if (act * HOUR_MS + self.start) - at_ms >= HOUR_MS else act + 1
        span = act - base
        past = self.open[base - 30 * 24 : base + 1]
        moves = (past[span:] / past[:-span] - 1).mean(axis=1)
        return act, self.gross(base, act) / float(np.nanstd(moves))

    def trade(self, idea: str, hold: int, at_ms: int, late: int = 0) -> Optional[tuple[int, int]]:
        """(buy row, sell row), or None when the rule says stay out. The purchase is at the open after the decision."""
        if idea == "before":
            sell = self.row(at_ms)
            buy, sell = self.row(at_ms - hold * HOUR_MS) + late, sell
        else:
            act, size = self.reaction(at_ms)
            if (idea == "up" and not size > 1) or (idea == "down" and not size < -1):
                return None
            buy, sell = act + late, act + late + hold
        if buy < 31 * 24 or sell >= len(self.open) or not np.isfinite(self.open[[buy, sell]]).all():
            return None
        return buy, sell

    def trades(self, idea: str, hold: int, times: list[int], late: int = 0, factor: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(time of event, net return) of every trade that does not overlap the one before."""
        out, free = [], -1
        for at in times:
            legs = self.trade(idea, hold, at, late)
            if legs and legs[0] >= free:
                out.append((at, self.gross(*legs) - factor * self.cost(legs[0])))
                free = legs[1]
        return np.array([x[0] for x in out], dtype=np.int64), np.array([x[1] for x in out])


def ordinary_days(kinds: tuple[str, ...], start: int, end: int) -> list[int]:
    """The same clock times on weekdays at least two days away from every announcement."""
    marks, out = np.array([t for t, _ in schedule()]), []
    for number in range(start // DAY_MS, end // DAY_MS):
        day = date(1970, 1, 1) + timedelta(number)
        if day.weekday() < 5:
            for hour, minute in {RELEASE[k] for k in kinds}:
                at = new_york(day, hour, minute)
                if np.abs(marks - at).min() >= 2 * DAY_MS:
                    out.append(at)
    return sorted(out)


def one_sided(x: np.ndarray) -> tuple[float, float]:
    """(t-value, p) that the average is above zero."""
    if len(x) < 3 or x.std(ddof=1) < 1e-12:
        return 0.0, 1.0
    t = float(x.mean() / x.std(ddof=1) * sqrt(len(x)))
    return t, 1 - NormalDist().cdf(t)


def against_ordinary(x: np.ndarray, ordinary: np.ndarray, draws: int = 20_000, seed: int = 7) -> float:
    """P-value that the same number of trades on ordinary days would do as well."""
    drawn = np.random.default_rng(seed).choice(ordinary, (draws, len(x))).mean(axis=1)
    return float((drawn >= x.mean()).mean())


def smallest_provable(x: np.ndarray, tests: int = 1, power: float = 0.8) -> float:
    """Average net return per trade that this many trades would show as significant with the given chance."""
    n = NormalDist()
    return float((n.inv_cdf(1 - 0.05 / tests) + n.inv_cdf(power)) * x.std(ddof=1) / sqrt(len(x)))


def holm(p: list[float]) -> list[float]:
    order, out, worst = np.argsort(p), [0.0] * len(p), 0.0
    for place, k in enumerate(order):
        worst = max(worst, min(1.0, p[k] * (len(p) - place)))
        out[k] = worst
    return out


def measure(study: Study, idea: str, hold: int, stage: str, kinds: tuple[str, ...] = tuple(RELEASE)) -> dict[str, Any]:
    start, end = STAGES[stage]
    times = [t for t, _ in schedule(kinds) if start <= t < end]
    when, x = study.trades(idea, hold, times)
    if len(x) < 3:
        return {"idea": idea, "hold_hours": hold, "trades": len(x)}
    ordinary = study.trades(idea, hold, ordinary_days(kinds, start, end))[1]
    year = when.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    t, p = one_sided(x)
    return {
        "idea": idea, "hold_hours": hold, "events": len(times), "trades": len(x), "average_pct": float(x.mean()) * 100, "won": float((x > 0).mean()),
        "t": t, "p": p, "ordinary_days_pct": float(ordinary.mean()) * 100, "ordinary_trades": len(ordinary),
        "p_against_ordinary_days": against_ordinary(x, ordinary),
        "double_costs_pct": float(study.trades(idea, hold, times, factor=2.0)[1].mean()) * 100,
        "one_hour_late_pct": float(study.trades(idea, hold, times, late=1)[1].mean()) * 100,
        "years_pct": {str(y): float(x[year == y].mean()) * 100 for y in np.unique(year)},
        "smallest_provable_pct": smallest_provable(x) * 100,
    }


def run(bars: Bars) -> dict[str, Any]:
    """Development on everything, then at most one holding time per idea on validation."""
    early = Study(bars.between(0, STAGES["development"][1]))
    development = [measure(early, idea, hold, "development") for idea, holds in IDEAS.items() for hold in holds]
    chosen = []
    for idea in IDEAS:
        best = max((r for r in development if r["idea"] == idea), key=lambda r: r.get("t", -9.0))
        if best.get("average_pct", 0.0) > 0:
            chosen.append(best)
    study = Study(bars.between(0, STAGES["validation"][1]))
    checked = [measure(study, r["idea"], r["hold_hours"], "validation") for r in chosen]
    for r, p in zip(checked, holm([r.get("p", 1.0) for r in checked])):
        r["p_corrected"] = p
        r["passed"] = bool(
            r["trades"] >= LEAST_TRADES and r["average_pct"] > 0 and p < 0.05 and r["p_against_ordinary_days"] < 0.05
            and r["double_costs_pct"] > 0 and r["one_hour_late_pct"] > 0 and sum(v > 0 for v in r["years_pct"].values()) >= 2
        )
    return {
        "development": development, "validation": checked,
        "by_kind_development": {k: [measure(early, r["idea"], r["hold_hours"], "development", (k,)) for r in chosen] for k in RELEASE},
        "passed": [f"{r['idea']}_{r['hold_hours']}" for r in checked if r["passed"]],
    }


if __name__ == "__main__":
    report = run(load_bars(Path(sys.argv[1])))
    Path(sys.argv[2]).write_text(json.dumps(report, indent=1), "utf-8")
    print("passed:", report["passed"] or "none")
