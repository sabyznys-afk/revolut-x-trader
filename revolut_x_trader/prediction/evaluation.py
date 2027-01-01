"""Costs, chronological folds, trade simulation and dependent-data statistics. NumPy only."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

HORIZONS: tuple[int, ...] = (1, 4, 24, 72, 168)
DOWN, NEUTRAL, UP = 0, 1, 2


@dataclass(frozen=True)
class Costs:
    """Same assumptions as the live paper engine: taker fee, half the spread and slippage on each side."""

    fee_bps: float = 9.0
    spread_bps: float = 4.0
    slippage_bps: float = 2.0

    @property
    def side(self) -> float:
        return (self.fee_bps + self.spread_bps / 2 + self.slippage_bps) / 1e4

    @property
    def round_trip(self) -> float:
        return 2 * self.side

    def net(self, gross: np.ndarray) -> np.ndarray:
        fee, px = self.fee_bps / 1e4, (self.spread_bps / 2 + self.slippage_bps) / 1e4
        return (1 + gross) * (1 - px) * (1 - fee) / ((1 + px) * (1 + fee)) - 1


def classes(gross: np.ndarray, band: float) -> np.ndarray:
    """UP must clear the round-trip cost; DOWN is the mirror image; anything smaller is NEUTRAL."""
    return np.where(gross > band, UP, np.where(gross < -band, DOWN, NEUTRAL))


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: int  # last usable TRAIN decision row (exclusive), already purged and embargoed
    test_start: int
    test_end: int


def quarterly_folds(boundaries: Sequence[int], names: Sequence[str], horizon: int, embargo: int = 24) -> list[Fold]:
    """Expanding window. A training label ends ``horizon`` hours after its row, so rows whose label could
    overlap the test period are purged, and ``embargo`` more hours are skipped for serial correlation."""
    return [Fold(nm, a - horizon - embargo, a, b) for nm, a, b in zip(names, boundaries, boundaries[1:])]


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)))


def ece(prob: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    if len(prob) == 0:
        return float("nan")
    order = np.argsort(prob, kind="stable")
    return float(sum(len(c) * abs(prob[c].mean() - hit[c].mean()) for c in np.array_split(order, bins) if len(c)) / len(prob))


@dataclass
class Trades:
    row: np.ndarray
    asset: np.ndarray
    net: np.ndarray
    horizon: int


def simulate(rows: np.ndarray, assets: np.ndarray, signal: np.ndarray, net: np.ndarray, horizon: int, priority: Optional[np.ndarray] = None, max_positions: int = 3) -> tuple[Trades, dict[str, int]]:
    """Long-only, one open position per asset, at most ``max_positions`` at once, like the paper accounts."""
    skipped = {"already_in_position": 0, "max_positions": 0, "no_outcome": 0}
    pr = np.zeros(len(rows)) if priority is None else priority
    busy: dict[Any, int] = {}
    taken: list[int] = []
    for i in np.lexsort((-pr, rows)):
        if not signal[i]:
            continue
        if not np.isfinite(net[i]):
            skipped["no_outcome"] += 1
            continue
        t = rows[i]
        busy = {a: e for a, e in busy.items() if e > t}
        if assets[i] in busy:
            skipped["already_in_position"] += 1
        elif len(busy) >= max_positions:
            skipped["max_positions"] += 1
        else:
            busy[assets[i]] = int(t) + horizon
            taken.append(int(i))
    k = np.array(taken, dtype=int)
    return Trades(rows[k], assets[k], net[k], horizon), skipped


def daily_returns(tr: Trades, start: int, end: int, weight: float = 0.2) -> np.ndarray:
    """Account return per day, booking each trade's result on its exit day at ``weight`` of equity."""
    days = max(1, math.ceil((end - start) / 24))
    out = np.zeros(days)
    for r, x in zip(tr.row, tr.net):
        out[min(days - 1, (int(r) + tr.horizon - start) // 24)] += weight * x
    return out


def max_drawdown(daily: np.ndarray) -> float:
    eq = np.cumprod(1 + daily)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(np.max(1 - eq / peak)) if len(eq) else 0.0


def block_bootstrap_mean(values: np.ndarray, blocks: np.ndarray, n: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """(5th percentile, 95th percentile, one-sided p for mean <= 0), resampling whole calendar blocks so that
    trades sharing a week or a shock move together."""
    if len(values) < 2:
        return float("nan"), float("nan"), 1.0
    _, inv = np.unique(blocks, return_inverse=True)
    sums, cnts = np.bincount(inv, values), np.bincount(inv).astype(float)
    k = len(sums)
    pick = np.random.default_rng(seed).integers(0, k, size=(n, k))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    # Null distribution: the bootstrap distribution recentred on zero.
    p = (1 + np.sum(means - values.mean() >= values.mean())) / (n + 1)
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95)), float(p)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, p * (len(pvals) - i)))
        out[k] = running
    return out


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _phi_inv(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _phi(mid) < p else (lo, mid)
    return (lo + hi) / 2


def deflated_sharpe(daily: np.ndarray, trial_sharpes: np.ndarray) -> float:
    """Bailey and Lopez de Prado (2014): probability that the true daily Sharpe beats the best of N lucky trials."""
    sd = daily.std()
    if len(daily) < 30 or sd == 0:
        return float("nan")
    z = (daily - daily.mean()) / sd
    sr, skew, kurt = daily.mean() / sd, float(np.mean(z**3)), float(np.mean(z**4))
    n = max(2, len(trial_sharpes))
    euler = 0.5772156649
    sr0 = float(np.std(trial_sharpes)) * ((1 - euler) * _phi_inv(1 - 1 / n) + euler * _phi_inv(1 - 1 / (n * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    return _phi((sr - sr0) * math.sqrt(len(daily) - 1) / denom)


def summarize(tr: Trades, start: int, end: int, weight: float = 0.2, seed: int = 7) -> dict[str, Any]:
    d = daily_returns(tr, start, end, weight)
    x = tr.net
    wins, losses = x[x > 0], x[x <= 0]
    lo, hi, p = block_bootstrap_mean(x, (tr.row // 168) if len(x) else x, seed=seed)
    sd, dn = d.std(), math.sqrt(float(np.mean(np.minimum(d, 0) ** 2)))
    return {
        "trades": int(len(x)),
        "mean_net_pct": round(float(x.mean()) * 100, 4) if len(x) else None,
        "ci90_pct": [round(lo * 100, 4), round(hi * 100, 4)] if len(x) > 1 else None,
        "p_mean_le_0": round(p, 4),
        "win_rate": round(len(wins) / len(x), 4) if len(x) else None,
        "avg_win_pct": round(float(wins.mean()) * 100, 4) if len(wins) else None,
        "avg_loss_pct": round(float(losses.mean()) * 100, 4) if len(losses) else None,
        "profit_factor": round(float(wins.sum() / -losses.sum()), 3) if len(wins) and losses.sum() < 0 else None,
        "account_return_pct": round(float(np.prod(1 + d) - 1) * 100, 3),
        "max_drawdown_pct": round(max_drawdown(d) * 100, 3),
        "sharpe": round(float(d.mean() / sd * math.sqrt(365)), 3) if sd > 0 else 0.0,
        "sortino": round(float(d.mean() / dn * math.sqrt(365)), 3) if dn > 0 else 0.0,
        "without_top3_mean_pct": round(float(np.sort(x)[:-3].mean()) * 100, 4) if len(x) > 3 else None,
    }


def trades_needed(edge_pct: float, sd_pct: float, power_z: float = 0.84, alpha_z: float = 1.645) -> int:
    """Independent trades needed to detect ``edge_pct`` (one-sided 5%, 80% power)."""
    return math.ceil(((power_z + alpha_z) * sd_pct / edge_pct) ** 2)
