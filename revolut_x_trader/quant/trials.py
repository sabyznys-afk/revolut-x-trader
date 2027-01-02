"""Register of every strategy variant ever tested, and the only way to test one.

Nobody can judge a result without knowing how many attempts came before it, so `evaluate` writes each attempt down before
returning its figures. One file per attempt: several processes can work at the same time, and repeating an attempt adds nothing.
The rules are in docs/STRATEGY_RESEARCH_PROTOCOL.md.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from revolut_x_trader.quant import stats
from revolut_x_trader.quant.backtest import Build, Costs, Result, look_ahead, run
from revolut_x_trader.quant.bars import DAY_MS, Bars


def _ms(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


STAGES = {"development": (_ms(2018), _ms(2023)), "validation": (_ms(2023), _ms(2026)), "final": (_ms(2026), _ms(2027))}
SEALED_FROM = STAGES["final"][0]


class Scaled:
    """The same costs times a factor."""

    def __init__(self, costs: Costs, factor: float) -> None:
        self.costs, self.factor = costs, factor

    def one_way_bps(self, symbols: Any, order_value_quote: np.ndarray, daily_volume_quote: np.ndarray) -> np.ndarray:
        return self.costs.one_way_bps(symbols, order_value_quote, daily_volume_quote) * self.factor


def _code() -> bytes:
    """Everything a result depends on besides the strategy itself, so that a changed engine cannot return an old result."""
    here = Path(__file__).parent
    engine = b"".join((here / name).read_bytes() for name in ("backtest.py", "signals.py", "stats.py", "costs.py", "trials.py"))
    helpers = (here / "strategies.py").read_bytes().split(b"def trend(")[0]  # shared by all families
    return (engine + helpers).replace(b"\r\n", b"\n")


def fingerprint(bars: Bars, tradable: np.ndarray) -> str:
    h = hashlib.sha256("|".join(bars.symbols).encode())
    for x in (bars.time, bars.open, bars.high, bars.low, bars.close, bars.volume, tradable):
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()[:16]


def _inside(result: Result, stage: str) -> tuple[np.ndarray, np.ndarray]:
    days, returns = result.daily()
    start, end = (x // DAY_MS for x in STAGES[stage])
    keep = (days >= start) & (days < end)
    return days[keep], returns[keep]


def _trades(result: Result, stage: str) -> dict[str, Any]:
    start, end = STAGES[stage]
    keep = (result.time > start) & (result.time <= end)
    part = Result(result.time[keep], result.step_ms, result.capital, result.equity[keep], result.invested[keep], result.traded[keep],
                  result.cost[keep], tuple(t for t in result.trips if start <= t.opened_ms < end), result.weights[keep])
    return stats.trading(part)


def evaluate(
    folder: Path,
    family: str,
    build: Build,
    params: dict[str, Any],
    bars: Bars,
    tradable: np.ndarray,
    costs: Costs,
    stage: str,
    *,
    capital: float = 10_000.0,
    band: float = 0.01,
    market: str = "BTCUSDT",
    frozen: Optional[Path] = None,
) -> dict[str, Any]:
    """Backtest one variant on one stage and register it. Raises if the variant looks ahead or the data belongs to a later stage."""
    start, end = STAGES[stage]
    if int(bars.time[-1]) >= end:
        raise ValueError(f"{stage} must not see bars after its own period; cut them with bars.between")
    if stage == "final":
        name = f"{family}/{build.__name__}"
        if frozen is None or [name, params] not in [[x["name"], x["params"]] for x in json.loads(frozen.read_text("utf-8"))]:
            raise PermissionError("the final period opens only for a variant in the frozen list of finalists")
    source = hashlib.sha256(inspect.getsource(build).encode() + _code()).hexdigest()[:16]
    about = {"family": family, "strategy": build.__name__, "params": params, "stage": stage, "source": source,
             "data": fingerprint(bars, tradable), "capital": capital, "band": band, "costs": repr(costs)}
    key = hashlib.sha256(json.dumps(about, sort_keys=True).encode()).hexdigest()[:20]
    path = folder / stage / re.sub(r"\W+", "-", family) / f"{key}.json"
    if path.exists():
        known: dict[str, Any] = json.loads(path.read_text("utf-8"))
        return known
    weights = build(bars, tradable, **params)
    # Only rows with a decision prove anything: between two weekly decisions every row is "no change", with or without hindsight.
    decided = np.flatnonzero(np.isfinite(weights).any(axis=1))
    decided = decided[(decided >= len(bars.time) // 2) & (decided < len(bars.time) - 1)]
    rows = decided[np.linspace(0, len(decided) - 1, 4).astype(int)] if len(decided) else decided
    if wrong := look_ahead(build, bars, tradable, params, [int(r) for r in rows]):
        raise ValueError(f"looks ahead at rows {wrong}")
    if (np.nan_to_num(weights) * ~tradable > 1e-12).any():
        raise ValueError("wants a coin that was not in the tradable universe at that time")
    base = run(bars, weights, costs, capital=capital, band=band)
    days, returns = _inside(base, stage)
    coin = bars.symbols.index(market)
    hold = np.zeros(weights.shape)
    hold[:, coin] = 1.0
    hold[1:] = np.nan
    first = int(np.argmax(np.isfinite(bars.close[:, coin])))
    hold[first, coin] = 1.0
    _, held = _inside(run(bars, hold, costs, capital=capital), stage)
    record: dict[str, Any] = {
        "key": key, **about, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbols": len(bars.symbols),
        "performance": stats.describe(returns), "trading": _trades(base, stage), "years": stats.by_year(days, returns),
        "against_market": stats.alpha(returns, held), "market": stats.describe(held),
        "costs_x2": stats.describe(_inside(run(bars, weights, Scaled(costs, 2), capital=capital, band=band), stage)[1]),
        "costs_x3": stats.describe(_inside(run(bars, weights, Scaled(costs, 3), capital=capital, band=band), stage)[1]),
        "one_bar_late": stats.describe(_inside(run(bars, weights, costs, capital=capital, band=band, delay=2), stage)[1]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(f".{os.getpid()}.tmp")
    np.savez_compressed(path.with_suffix(".npz"), days=days, returns=returns, market=held)
    scratch.write_text(json.dumps(record, indent=1), "utf-8")
    os.replace(scratch, path)  # the record appears only when it is complete
    return record


def registered(folder: Path, stage: str, family: str = "*") -> list[dict[str, Any]]:
    return [json.loads(p.read_text("utf-8")) for p in sorted((folder / stage).glob(f"{family}/*.json"))]


def matrix(folder: Path, records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(days, returns [day, variant], market) over the days all the variants share."""
    parts = []
    for r in records:
        with np.load(folder / r["stage"] / re.sub(r"\W+", "-", r["family"]) / f"{r['key']}.npz") as z:
            parts.append((z["days"], z["returns"], z["market"]))
    common = parts[0][0]
    for days, _, _ in parts[1:]:
        common = np.intersect1d(common, days)
    return common, np.column_stack([r[np.isin(d, common)] for d, r, _ in parts]), parts[0][2][np.isin(parts[0][0], common)]
