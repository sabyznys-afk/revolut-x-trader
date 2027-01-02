"""Performance figures, and the tests that tell skill from luck after many attempts.

`returns` are daily and after costs. Crypto trades every day, so a year has 365 of them.
"""

from __future__ import annotations

from itertools import combinations
from math import e, sqrt
from statistics import NormalDist
from typing import Any, Optional

import numpy as np

from revolut_x_trader.quant.backtest import Result

YEAR = 365
NORMAL = NormalDist()
EULER = 0.5772156649015329


def sharpe(returns: np.ndarray) -> float:
    """Yearly, against holding cash at zero interest."""
    s = returns.std(ddof=1) if len(returns) > 1 else 0.0
    return float(returns.mean() / s * sqrt(YEAR)) if s > 1e-12 else 0.0


def drawdown(returns: np.ndarray) -> tuple[float, int]:
    """(deepest fall from a previous peak as a positive share, longest time below a peak in days)"""
    equity = np.concatenate([[1.0], np.cumprod(1 + returns)])
    peak = np.maximum.accumulate(equity)
    at_peak = np.flatnonzero(equity >= peak)
    return float((1 - equity / peak).max()), int(np.diff(np.append(at_peak, len(equity))).max() - 1)


def describe(returns: np.ndarray) -> dict[str, Any]:
    years = len(returns) / YEAR
    total = float(np.prod(1 + returns) - 1)
    below = sqrt(float((np.minimum(returns, 0.0) ** 2).mean())) if len(returns) else 0.0
    deepest, longest = drawdown(returns)
    return {
        "days": len(returns),
        "total_return": total,
        "yearly_return": (1 + total) ** (1 / years) - 1 if years >= 0.5 else None,
        "volatility": float(returns.std(ddof=1) * sqrt(YEAR)) if len(returns) > 1 else 0.0,
        "sharpe": sharpe(returns),
        "sortino": float(returns.mean() / below * sqrt(YEAR)) if below > 1e-12 else 0.0,
        "max_drawdown": deepest,
        "longest_drawdown_days": longest,
        "worst_day": float(returns.min(initial=0.0)),
    }


def trading(result: Result) -> dict[str, Any]:
    """Figures about the trades themselves. Open positions count with their value at the end."""
    years = len(result.time) * result.step_ms / (YEAR * 86_400_000)
    won = [t for t in result.trips if t.result > 0]
    lost = [t for t in result.trips if t.result <= 0]
    gain, loss = sum(t.result for t in won), -sum(t.result for t in lost)
    profit = gain - loss
    return {
        "trades": len(result.trips),
        "win_rate": len(won) / len(result.trips) if result.trips else None,
        "profit_factor": gain / loss if loss > 0 else None,
        "average_trade_pct": float(np.mean([t.pct for t in result.trips])) * 100 if result.trips else None,
        "average_win_pct": float(np.mean([t.pct for t in won])) * 100 if won else None,
        "average_loss_pct": float(np.mean([t.pct for t in lost])) * 100 if lost else None,
        "best_trade_share": max(t.result for t in won) / profit if won and profit > 0 else None,
        "stopped": sum(t.stopped for t in result.trips),
        "exposure": float(result.invested.mean()),
        "turnover_per_year": float((result.traded / result.equity).sum() / years),
        "cost_per_year_pct": float((result.cost / result.equity).sum() / years) * 100,
    }


def by_year(days: np.ndarray, returns: np.ndarray) -> dict[str, dict[str, float]]:
    year = (days.astype("datetime64[D]")).astype("datetime64[Y]").astype(int) + 1970
    return {str(y): {"return": float(np.prod(1 + returns[year == y]) - 1), "sharpe": sharpe(returns[year == y])} for y in np.unique(year)}


# --- is it luck? ----------------------------------------------------------------------------------------------------
def _blocks(n: int, block: int, draws: int, seed: int) -> np.ndarray:
    """Row numbers [draw, day] made of random runs of `block` consecutive days, wrapping around at the end."""
    start = np.random.default_rng(seed).integers(0, n, (draws, -(-n // block)))
    return ((start[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def interval(returns: np.ndarray, level: float = 0.90, block: int = 20, draws: int = 4000, seed: int = 7) -> dict[str, float]:
    """Interval for the yearly mean return and the Sharpe ratio. Blocks keep quiet and wild periods together."""
    mean, ratio = [], []
    for part in range(0, draws, 500):
        x = returns[_blocks(len(returns), block, min(500, draws - part), seed + part)]
        mean.append(x.mean(axis=1) * YEAR)
        ratio.append(x.mean(axis=1) / np.maximum(x.std(axis=1, ddof=1), 1e-12) * sqrt(YEAR))
    m, r = np.concatenate(mean), np.concatenate(ratio)
    edge = [(1 - level) / 2, (1 + level) / 2]
    (m_low, m_high), (r_low, r_high) = np.quantile(m, edge), np.quantile(r, edge)
    return {"mean_low": float(m_low), "mean_high": float(m_high), "sharpe_low": float(r_low), "sharpe_high": float(r_high), "p_not_positive": float((m <= 0).mean())}


def alpha(returns: np.ndarray, market: np.ndarray, lags: int = 10) -> dict[str, float]:
    """What is left after the part explained by simply holding the market. Newey-West errors, one-sided p-value."""
    x = np.column_stack([np.ones(len(market)), market])
    inverse = np.linalg.inv(x.T @ x)
    coefficient = inverse @ x.T @ returns
    score = x * (returns - x @ coefficient)[:, None]
    middle = score.T @ score
    for k in range(1, lags + 1):
        cross = score[k:].T @ score[:-k]
        middle += (1 - k / (lags + 1)) * (cross + cross.T)
    error = sqrt(max(float((inverse @ middle @ inverse)[0, 0]), 1e-30))
    t = float(coefficient[0]) / error
    return {"alpha_per_year": float(coefficient[0]) * YEAR, "beta": float(coefficient[1]), "t": t, "p": 1 - NORMAL.cdf(t)}


def probabilistic_sharpe(returns: np.ndarray, benchmark_daily: float = 0.0) -> float:
    """Chance that the true daily Sharpe ratio is above a benchmark, allowing for fat tails (Bailey and Lopez de Prado 2012)."""
    s = returns.std(ddof=1)
    if len(returns) < 30 or s < 1e-12:
        return 0.0
    z = (returns - returns.mean()) / s
    ratio, skew, kurtosis = float(returns.mean() / s), float((z**3).mean()), float((z**4).mean())
    return NORMAL.cdf((ratio - benchmark_daily) * sqrt(len(returns) - 1) / sqrt(max(1 - skew * ratio + (kurtosis - 1) / 4 * ratio**2, 1e-9)))


def best_by_luck(daily_sharpes: np.ndarray, trials: Optional[int] = None) -> float:
    """Daily Sharpe ratio the best of many worthless strategies would be expected to show (Bailey and Lopez de Prado 2014)."""
    k = max(trials or len(daily_sharpes), 2)
    return float(np.std(daily_sharpes, ddof=1)) * ((1 - EULER) * NORMAL.inv_cdf(1 - 1 / k) + EULER * NORMAL.inv_cdf(1 - 1 / (k * e)))


def deflated_sharpe(returns: np.ndarray, daily_sharpes: np.ndarray, trials: Optional[int] = None) -> float:
    """Chance that the strategy is better than the best of `trials` lucky ones."""
    return probabilistic_sharpe(returns, best_by_luck(daily_sharpes, trials))


def overfitting(matrix: np.ndarray, blocks: int = 12) -> float:
    """Probability of backtest overfitting for returns [day, strategy]: how often the best strategy on one half of the blocks
    falls into the lower half of the field on the other half (combinatorially symmetric cross-validation)."""
    days = len(matrix) // blocks * blocks
    parts = matrix[:days].reshape(blocks, -1, matrix.shape[1])
    total, square, size = parts.sum(axis=1), (parts**2).sum(axis=1), parts.shape[1]

    def ratios(chosen: np.ndarray) -> np.ndarray:
        n = size * blocks / 2
        mean = chosen @ total / n
        return mean / np.sqrt(np.maximum(chosen @ square / n - mean**2, 1e-18))

    first = np.array([[i in c for i in range(blocks)] for c in combinations(range(blocks), blocks // 2)], dtype=float)
    seen, unseen = ratios(first), ratios(1 - first)
    best = seen.argmax(axis=1)
    rank = (unseen <= unseen[np.arange(len(best)), best][:, None]).sum(axis=1) / (matrix.shape[1] + 1)
    return float((rank <= 0.5).mean())


def superior(excess: np.ndarray, block: int = 10, draws: int = 2000, seed: int = 7) -> float:
    """P-value that even the best of several strategies does not beat the benchmark (Hansen's test for superior predictive
    ability). `excess` is [day, strategy]: daily return minus the benchmark's."""
    n = len(excess)
    mean = excess.mean(axis=0)
    rows = _blocks(n, block, draws, seed)
    times = np.stack([np.bincount(r, minlength=n) for r in rows])  # how often each day was drawn: far less memory than copies
    drawn = times @ excess / n
    # The best of many is often the one whose error happens to be underestimated, so the plain error is the minimum. Without it
    # this test called pure noise significant twice as often as it should (200 strategies, 2027-01-02).
    error = np.maximum(np.maximum(drawn.std(axis=0, ddof=1), excess.std(axis=0, ddof=1) / sqrt(n)), 1e-12)
    observed = max(float((mean / error).max()), 0.0)
    centre = np.where(mean / error >= -sqrt(2 * np.log(np.log(n))), mean, 0.0)
    return float((((drawn - centre) / error).max(axis=1) >= observed).mean())
