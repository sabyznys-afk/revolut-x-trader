"""Writes the tables of docs/STRATEGY_RESEARCH_RESULTS.md and the list of all attempts from the register.

    python -m revolut_x_trader.quant.report <register folder> <attempts.csv> <tables.md> <report.json> [<report of round two.json>]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from revolut_x_trader.quant.trials import registered


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def words(params: dict[str, Any]) -> str:
    if "members" in params:
        return f"{len(params['members'])} families"
    return ", ".join(f"{k} {'/'.join(map(str, v)) if isinstance(v, (list, tuple)) else f'{v:g}'}" for k, v in params.items())


def families(attempts: list[dict[str, Any]]) -> list[str]:
    lines = ["| Family | Variants | Sharpe, median | Sharpe, best | Share better than Bitcoin |", "|---|---|---|---|---|"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in attempts:
        groups.setdefault(r["family"], []).append(r)
    table = []
    for name, members in groups.items():
        sharpe = np.array([r["performance"]["sharpe"] for r in members])
        better = np.mean([r["performance"]["sharpe"] > r["market"]["sharpe"] for r in members])
        table.append((float(np.median(sharpe)), f"| `{name}` | {len(members)} | {np.median(sharpe):.2f} | {sharpe.max():.2f} | {percent(float(better))} |"))
    return lines + [line for _, line in sorted(table, reverse=True)]


def candidates(report: dict[str, Any]) -> list[str]:
    lines = ["| Strategy | Parameters | Sharpe 2018–2022 | Sharpe 2023–2025 | Return | Largest fall | Alpha p | Deflated Sharpe | Trades | Failed requirements |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(report["candidates"], key=lambda c: (sum(not ok for ok in c["rules"].values()), -c["validation"]["sharpe"])):
        v, failed = c["validation"], ", ".join(name.split(" ", 1)[0] for name, ok in c["rules"].items() if not ok)
        lines.append(f"| `{c['family']}` | {words(c['params'])} | {c['development']['sharpe']:.2f} | {v['sharpe']:.2f} | {percent(v['total_return'])} | {percent(v['max_drawdown'])} | "
                     f"{c['alpha']['p']:.2f} | {c['deflated_sharpe']:.2f} | {c['trading']['trades']} | {failed or 'none'} |")
    return lines


def benchmarks(report: dict[str, Any]) -> list[str]:
    rows = [(name, report[key]) for name, key in (("Holding Bitcoin", "market"), ("Equal parts of the 50 most traded coins", "basket"))]
    return ["| Benchmark 2023–2025 | Sharpe | Return | Largest fall |", "|---|---|---|---|"] + [
        f"| {name} | {b['sharpe']:.2f} | {percent(b['total_return'])} | {percent(b['max_drawdown'])} |" for name, b in rows]


def write_attempts(attempts: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["stage", "family", "params", "sharpe", "yearly_return", "max_drawdown", "sharpe_costs_x2", "sharpe_one_bar_late", "alpha_t", "trades", "market_sharpe"])
        for r in attempts:
            p = r["performance"]
            out.writerow([r["stage"], r["family"], json.dumps(r["params"]), *(round(x, 4) for x in (
                p["sharpe"], p["yearly_return"], p["max_drawdown"], r["costs_x2"]["sharpe"], r["one_bar_late"]["sharpe"], r["against_market"]["t"])),
                r["trading"]["trades"], round(r["market"]["sharpe"], 4)])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    development = registered(folder, "development")
    write_attempts(development + registered(folder, "validation"), Path(sys.argv[2]))
    parts = [families(development)]
    for name in sys.argv[4:]:
        result = json.loads(Path(name).read_text("utf-8"))
        parts += [benchmarks(result), candidates(result)]
    Path(sys.argv[3]).write_text("\n\n".join("\n".join(p) for p in parts) + "\n", "utf-8")
