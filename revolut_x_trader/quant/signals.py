"""Building blocks for strategies. Arrays are [time, coin]; row t uses only rows up to and including t.

A window that contains a NaN gives NaN, so a coin has no signal until it has traded for the whole window.
"""

from __future__ import annotations

import numpy as np


def _need(n: int) -> None:
    if n < 1:
        raise ValueError("a window needs at least one bar")


def lag(x: np.ndarray, n: int = 1) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    if n < len(x):
        out[n:] = x[: len(x) - n]
    return out


def change(x: np.ndarray, n: int = 1) -> np.ndarray:
    """Relative change over n bars."""
    return x / lag(x, n) - 1


def log_returns(close: np.ndarray) -> np.ndarray:
    return np.log(close / lag(close))


def rolling_sum(x: np.ndarray, n: int) -> np.ndarray:
    _need(n)
    ok = np.isfinite(x)
    total = np.cumsum(np.where(ok, x, 0.0), axis=0)
    count = np.cumsum(ok, axis=0)
    total[n:], count[n:] = total[n:] - total[:-n], count[n:] - count[:-n]
    return np.where(count == n, total, np.nan)


def rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    return rolling_sum(x, n) / n


def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    """Sample standard deviation. Centred first, because a running sum of squares of large numbers loses digits."""
    _need(n - 1)
    with np.errstate(invalid="ignore"):
        centre = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0) if len(x) and np.isfinite(x).any() else 0.0
    y = x - np.nan_to_num(centre)
    mean = rolling_mean(y, n)
    return np.sqrt(np.maximum(rolling_sum(y * y, n) / n - mean * mean, 0.0) * n / (n - 1))


def rolling_max(x: np.ndarray, n: int) -> np.ndarray:
    """Running maximum in linear time: best so far inside blocks of n, read forwards and backwards."""
    _need(n)
    t, rest = len(x), x.shape[1:]
    pad = (-t) % n
    y = np.concatenate([x, np.full((pad, *rest), np.nan)]).reshape(-1, n, *rest)
    forward = np.maximum.accumulate(y, axis=1).reshape(-1, *rest)[:t]
    backward = np.maximum.accumulate(y[:, ::-1], axis=1)[:, ::-1].reshape(-1, *rest)
    out = np.full(x.shape, np.nan)
    if t >= n:
        out[n - 1 :] = np.maximum(forward[n - 1 :], backward[: t - n + 1])
    return out


def rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    return -rolling_max(-x, n)


def rolling_quantile(x: np.ndarray, n: int, q: float) -> np.ndarray:
    """Slow for long windows on hourly data: every window is sorted."""
    _need(n)
    out = np.full(x.shape, np.nan)
    if len(x) >= n:
        out[n - 1 :] = np.quantile(np.lib.stride_tricks.sliding_window_view(x, n, axis=0), q, axis=-1)
    return out


def ema(x: np.ndarray, span: float) -> np.ndarray:
    """Exponential average, NaN until `span` values have been seen. A missing bar leaves the average as it was."""
    a = 2.0 / (span + 1.0)
    out, state, seen = np.full(x.shape, np.nan), np.full(x.shape[1:], np.nan), np.zeros(x.shape[1:])
    for t in range(len(x)):
        ok = np.isfinite(x[t])
        fresh = ok & np.isnan(state)
        state = np.where(fresh, x[t], np.where(ok, state + a * (np.nan_to_num(x[t]) - state), state))
        seen += ok
        out[t] = np.where(ok & (seen >= span), state, np.nan)
    return out


def ewma_vol(returns: np.ndarray, half_life: float) -> np.ndarray:
    """Volatility per bar around zero, as in RiskMetrics."""
    return np.sqrt(ema(returns * returns, 2.0 / (1.0 - 0.5 ** (1.0 / half_life)) - 1.0))


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    before = lag(close)
    return ema(np.fmax(high - low, np.fmax(np.abs(high - before), np.abs(low - before))), 2 * n - 1)


def rsi(close: np.ndarray, n: int) -> np.ndarray:
    d = close - lag(close)
    up, down = ema(np.maximum(d, 0.0), 2 * n - 1), ema(np.maximum(-d, 0.0), 2 * n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(up + down > 0, 100.0 * up / (up + down), 50.0 * np.isfinite(up) + np.where(np.isfinite(up), 0.0, np.nan))


def zscore(x: np.ndarray, n: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x - rolling_mean(x, n)) / rolling_std(x, n)


def rank(x: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Rank across coins in each row, 0 = largest. NaN where not allowed or unknown. Ties keep the column order."""
    y = np.where(allowed & np.isfinite(x), x, -np.inf)
    order = np.argsort(-y, axis=1, kind="stable")
    out = np.empty(x.shape)
    np.put_along_axis(out, order, np.broadcast_to(np.arange(x.shape[1], dtype=float), x.shape), axis=1)
    return np.where(np.isfinite(y), out, np.nan)


def hold_between(enter: np.ndarray, leave: np.ndarray) -> np.ndarray:
    """1 from a bar where `enter` is true until a bar where `leave` is true. Leaving wins if both are true."""
    out, on = np.zeros(enter.shape), np.zeros(enter.shape[1:], dtype=bool)
    for t in range(len(enter)):
        on = (on | enter[t]) & ~leave[t]
        out[t] = on
    return out


def every(weights: np.ndarray, time_ms: np.ndarray, step_ms: int, days: int, hour: int = 0, offset: int = 0) -> np.ndarray:
    """Keep decisions only on every `days`-th UTC day, for the bar that closes at `hour`. Other rows become NaN: no change."""
    close = time_ms + step_ms
    due = ((close // 86_400_000 + offset) % days == 0) & (close % 86_400_000 == hour * 3_600_000)
    return np.where(due[:, None], weights, np.nan)


def cap(weights: np.ndarray, per_coin: float = 1.0, total: float = 1.0, positions: int = 0) -> np.ndarray:
    """Limits on size. Keeps the largest `positions` coins (0 = all), cuts each one, then shrinks all together."""
    w = np.clip(weights, 0.0, None)
    known = np.nan_to_num(w)
    if positions:
        known = np.where(np.nan_to_num(rank(known, known > 0), nan=np.inf) < positions, known, 0.0)
    known = np.minimum(known, per_coin)
    used = known.sum(axis=1, keepdims=True)
    known = known * np.minimum(1.0, total / np.maximum(used, 1e-12))
    return np.where(np.isnan(w), np.nan, known)
