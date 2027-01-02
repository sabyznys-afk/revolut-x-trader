"""Chooses candidates on the development years and judges them on the validation years, by the rules of the protocol.

    python -m revolut_x_trader.quant.judge <daily.npz> <register folder> <report.json> [processes] [hourly.npz]

With hourly bars it judges round two: first the blends of the daily families on the development years, then `panic` and `blend`.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np

from revolut_x_trader.quant import signals as sg
from revolut_x_trader.quant import stats, strategies, trials
from revolut_x_trader.quant.backtest import run
from revolut_x_trader.quant.bars import Bars, load_bars
from revolut_x_trader.quant.costs import CostModel
from revolut_x_trader.quant.data import liquid_universe
from revolut_x_trader.quant.search import GRID, PANIC, UNIVERSE, attempt
from revolut_x_trader.trading.risk import RiskLimits

PER_FAMILY = 3


def _place(family: str, params: dict[str, Any]) -> tuple[int, ...]:
    """Position in the grid. The register stores tuples as lists."""
    return tuple([json.dumps(v) for v in values].index(json.dumps(params[name])) for name, values in (GRID | PANIC)[family].items())


def neighbours(record: dict[str, Any], family: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Variants one step away in exactly one parameter."""
    if record["family"] == "blend":  # has no grid: its variants are each other's neighbours
        return [r for r in family if r is not record]
    here = np.array(_place(record["family"], record["params"]))
    return [r for r in family if np.abs(np.array(_place(r["family"], r["params"])) - here).sum() == 1]


def choose(family: list[dict[str, Any]], count: int = PER_FAMILY) -> list[dict[str, Any]]:
    """The variants whose surroundings did best: the median Sharpe ratio of a variant and its neighbours, not its own."""
    def score(r: dict[str, Any]) -> float:
        return float(np.median([x["performance"]["sharpe"] for x in (r, *neighbours(r, family))]))
    return sorted(family, key=score, reverse=True)[:count]


def basket(bars: Bars, tradable: np.ndarray) -> np.ndarray:
    """All tradable coins in equal parts, renewed every 30 days."""
    return sg.every(tradable / np.maximum(tradable.sum(axis=1, keepdims=True), 1), bars.time, bars.step_ms, 30)


def _validate(job: tuple[str, str, str, dict[str, Any]]) -> dict[str, Any]:
    data, register, family, params = job
    bars = load_bars(Path(data))
    bars = bars.between(int(bars.time[0]), trials.STAGES["validation"][1])
    return trials.evaluate(Path(register), family, getattr(strategies, family), params, bars, liquid_universe(bars, 30 if family in PANIC else UNIVERSE), CostModel(), "validation", market="BTC")


def as_traded(bars: Bars, weights: np.ndarray, limits: RiskLimits, stop_days: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """(weights, stops) after the limits of the trading platform: what remains of a strategy when it is traded that carefully.

    A purchase may lose `risk_per_trade` of equity if its stop is hit, so a wide stop means a small position. The stop stays where it was
    when the position was opened.
    """
    wide = np.clip(stop_days * np.nan_to_num(sg.rolling_std(sg.log_returns(bars.close), 30), nan=0.1), 0.03, 0.30)
    most = np.minimum(float(limits.risk_per_trade) / wide, float(limits.max_per_coin))
    out, stops = np.zeros(weights.shape), np.full(weights.shape, np.nan)
    wanted, share, level = np.zeros(weights.shape[1]), np.zeros(weights.shape[1]), np.full(weights.shape[1], np.nan)
    for t in range(len(out)):
        wanted = np.where(np.isfinite(weights[t]), weights[t], wanted)
        share = np.where(wanted > 0, np.minimum(share, wanted), 0.0)
        for k in np.argsort(-wanted, kind="stable"):
            if wanted[k] > 0 and share[k] == 0 and (share > 0).sum() < limits.max_positions and np.isfinite(bars.close[t, k]):
                share[k] = max(0.0, min(wanted[k], most[t, k], float(limits.max_invested) - share.sum()))
                level[k] = bars.close[t, k] * (1 - wide[t, k])
        out[t], stops[t] = share, np.where(share > 0, level, np.nan)
    return out, stops


def verdict(r: dict[str, Any], basket_sharpe: float, deflated: float, overfit: float, around: float) -> dict[str, bool]:
    p, t = r["performance"], r["trading"]
    return {
        "1 profitable, better than Bitcoin and the basket": p["total_return"] > 0 and p["sharpe"] > max(r["market"]["sharpe"], basket_sharpe),
        "2 alpha, p below 0.05": r["against_market"]["alpha_per_year"] > 0 and r["against_market"]["p"] < 0.05,
        "3 deflated Sharpe at least 0.95": deflated >= 0.95,
        "4 overfitting at most 0.20": overfit <= 0.20,
        "5 survives double costs and delay": r["costs_x2"]["total_return"] > 0 and r["one_bar_late"]["total_return"] > 0,
        "6 two of three years positive": sum(y["return"] > 0 for y in r["years"].values()) >= 2,
        "7 neighbours reach 60%": around >= 0.60,
        "8 drawdown at most 35%": p["max_drawdown"] <= 0.35,
        "9 100 trades, none above 20% of profit": t["trades"] >= 100 and t["best_trade_share"] is not None and t["best_trade_share"] <= 0.20,
    }


def blends(tried: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Both variants of the protocol, built from development results only."""
    first, strong = [], []
    for family in GRID:
        members = [r for r in tried if r["family"] == family]
        best = choose(members, 1)[0]
        first.append([family, best["params"]])
        if np.median([r["against_market"]["t"] for r in members]) > 1:
            strong.append([family, best["params"]])
    return [{"members": first}, {"members": strong}]


def judge(data: Path, register: Path, processes: int = 4, hourly: Optional[Path] = None) -> dict[str, Any]:
    tried = trials.registered(register, "development")
    if hourly:
        for params in blends(tried):
            print(attempt((str(data), str(register), "blend", params)), flush=True)
        tried = trials.registered(register, "development")
    daily = np.array([r["performance"]["sharpe"] for r in tried]) / np.sqrt(stats.YEAR)
    families = {f: [r for r in tried if r["family"] == f] for f in sorted({r["family"] for r in tried})}
    judged = ("panic", "blend") if hourly else tuple(GRID)
    chosen = [r for family, members in families.items() if family in judged for r in choose(members)]
    with ProcessPoolExecutor(processes) as pool:
        checked = list(pool.map(_validate, [(str(hourly if r["family"] in PANIC else data), str(register), r["family"], r["params"]) for r in chosen]))
    bars = load_bars(data)
    bars = bars.between(int(bars.time[0]), trials.STAGES["validation"][1])
    even = trials._inside(run(bars, basket(bars, liquid_universe(bars, UNIVERSE)), CostModel()), "validation")[1]
    overfit = {f: stats.overfitting(trials.matrix(register, members)[1]) for f, members in families.items() if f in judged}
    rows = []
    for before, r in zip(chosen, checked):
        _, returns, _ = trials.matrix(register, [r])
        own = before["performance"]["sharpe"]
        around = float(np.median([x["performance"]["sharpe"] for x in neighbours(before, families[r["family"]])])) / own if own > 0 else 0.0
        deflated = stats.deflated_sharpe(returns[:, 0], daily)
        rules = verdict(r, stats.sharpe(even), deflated, overfit[r["family"]], around)
        rows.append({
            "family": r["family"], "params": r["params"], "passed": all(rules.values()), "rules": rules, "development": before["performance"], "validation": r["performance"],
            "years": r["years"], "trading": r["trading"], "alpha": r["against_market"], "costs_x2": r["costs_x2"], "one_bar_late": r["one_bar_late"],
            "deflated_sharpe": deflated, "overfitting": overfit[r["family"]], "neighbours": around, "interval": stats.interval(returns[:, 0]),
        })
    _, side_by_side, held = trials.matrix(register, checked)
    return {"attempts": {f: len(m) for f, m in families.items()}, "market": checked[0]["market"], "basket": stats.describe(even),
            "best_of_all_beats_bitcoin_p": stats.superior(side_by_side - held[:, None]), "candidates": rows}


if __name__ == "__main__":
    report = judge(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[4]) if len(sys.argv) > 4 else 4, Path(sys.argv[5]) if len(sys.argv) > 5 else None)
    Path(sys.argv[3]).write_text(json.dumps(report, indent=1), "utf-8")
    print("passed:", [(c["family"], c["params"]) for c in report["candidates"] if c["passed"]] or "none")
