"""Strategy families. Each is a function (bars, tradable, **parameters) -> wanted share of equity [time, coin].

Row t uses only bars up to and including t. NaN means "leave as it is". The backtest and the paper runner call the same function.
`tradable` marks the coins that were liquid enough at that time; nothing else may be bought.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from revolut_x_trader.quant import signals as sg
from revolut_x_trader.quant.bars import DAY_MS, Bars


def _vol(bars: Bars, days: int) -> np.ndarray:
    """Yearly volatility of each coin."""
    per_year = 365 * DAY_MS / bars.step_ms
    return sg.rolling_std(sg.log_returns(bars.close), days * DAY_MS // bars.step_ms) * np.sqrt(per_year)


def _sized(signal: np.ndarray, vol: np.ndarray, target: float, per_coin: float, slots: np.ndarray | float) -> np.ndarray:
    """Share per coin so that each slot carries the same risk; the sum is capped at 1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(np.isfinite(vol) & (vol > 0), signal * target / vol, 0.0) / slots
    return sg.cap(np.nan_to_num(raw), per_coin=per_coin)


def _market_up(bars: Bars, days: int) -> np.ndarray:
    """[time, 1]: Bitcoin above its moving average; always true for days = 0."""
    if not days:
        return np.ones((len(bars.time), 1), dtype=bool)
    btc = bars.close[:, [bars.symbols.index("BTC")]]
    return np.nan_to_num(btc > sg.rolling_mean(btc, days)).astype(bool)


def _only(bars: Bars, tradable: np.ndarray, coins: int) -> np.ndarray:
    """The `coins` most traded of the tradable coins."""
    turnover = sg.rolling_mean(np.nan_to_num(bars.volume), 30)
    return np.nan_to_num(sg.rank(turnover, tradable), nan=np.inf) < coins


def trend(bars: Bars, tradable: np.ndarray, windows: tuple[int, ...] = (20, 50, 100), coins: int = 10, vol_target: float = 0.4,
          per_coin: float = 0.3, every: int = 1) -> np.ndarray:
    """Share of moving averages a coin trades above, sized by its volatility."""
    allowed = _only(bars, tradable, coins)
    score = np.mean([np.nan_to_num(bars.close > sg.rolling_mean(bars.close, n)) for n in windows], axis=0)
    w = _sized(score * allowed, _vol(bars, 30), vol_target, per_coin, np.maximum(allowed.sum(axis=1, keepdims=True), 1) ** 0.5)
    return sg.every(w, bars.time, bars.step_ms, every)


def breakout(bars: Bars, tradable: np.ndarray, enter: int = 50, leave: int = 20, coins: int = 10, vol_target: float = 0.4,
             per_coin: float = 0.3, market: int = 0) -> np.ndarray:
    """In at a new high of `enter` days, out at a new low of `leave` days."""
    allowed, c = _only(bars, tradable, coins), bars.close
    up = np.nan_to_num(c >= sg.rolling_max(c, enter)).astype(bool) & allowed & _market_up(bars, market)
    down = np.nan_to_num(c <= sg.rolling_min(c, leave)).astype(bool) | ~tradable
    return _sized(sg.hold_between(up, down), _vol(bars, 30), vol_target, per_coin, max(coins, 1) ** 0.5)


def momentum(bars: Bars, tradable: np.ndarray, days: int = 30, skip: int = 0, coins: int = 30, hold: int = 5, every: int = 7,
             market: int = 100, offset: int = 0, vol_target: float = 0.5) -> np.ndarray:
    """The strongest `hold` coins of the last `days`, only if they rose and Bitcoin is in an uptrend."""
    allowed = _only(bars, tradable, coins)
    past = sg.lag(bars.close, skip) if skip else bars.close
    score = past / sg.lag(past, days) - 1
    chosen = (np.nan_to_num(sg.rank(score, allowed), nan=np.inf) < hold) & (np.nan_to_num(score) > 0) & _market_up(bars, market)
    return sg.every(_sized(chosen.astype(float), _vol(bars, 30), vol_target, 1.0 / hold, hold ** 0.5), bars.time, bars.step_ms, every, offset=offset)


def volume_momentum(bars: Bars, tradable: np.ndarray, days: int = 14, surge: float = 1.5, coins: int = 30, hold: int = 5, every: int = 7,
                    market: int = 100) -> np.ndarray:
    """Momentum confirmed by turnover above its own 60-day average."""
    allowed = _only(bars, tradable, coins)
    v = np.nan_to_num(bars.volume)
    with np.errstate(divide="ignore", invalid="ignore"):
        busy = np.nan_to_num(sg.rolling_mean(v, days) / sg.rolling_mean(v, 60)) > surge
    score = sg.change(bars.close, days)
    chosen = (np.nan_to_num(sg.rank(score, allowed & busy), nan=np.inf) < hold) & (np.nan_to_num(score) > 0) & _market_up(bars, market)
    return sg.every(_sized(chosen.astype(float), _vol(bars, 30), 0.5, 1.0 / hold, hold ** 0.5), bars.time, bars.step_ms, every)


def dip(bars: Bars, tradable: np.ndarray, n: int = 3, below: float = 15.0, out: float = 55.0, trend_days: int = 100, coins: int = 20,
        hold: int = 5, market: int = 0) -> np.ndarray:
    """Buys a short fall inside a longer uptrend, sells the recovery."""
    allowed, r = _only(bars, tradable, coins), sg.rsi(bars.close, n)
    rising = np.nan_to_num(bars.close > sg.rolling_mean(bars.close, trend_days)).astype(bool) if trend_days else np.ones(bars.close.shape, dtype=bool)
    enter = np.nan_to_num(r, nan=99.0) < below
    on = sg.hold_between(enter & rising & allowed & _market_up(bars, market), (np.nan_to_num(r, nan=99.0) > out) | ~tradable)
    return sg.cap(on / hold, per_coin=1.0 / hold)


def relative_value(bars: Bars, tradable: np.ndarray, n: int = 20, z: float = 2.0, coins: int = 20, hold: int = 5, market: int = 0) -> np.ndarray:
    """Buys a coin that fell unusually far behind Bitcoin, sells when the gap has closed."""
    allowed = _only(bars, tradable, coins)
    gap = sg.zscore(np.log(bars.close / bars.close[:, [bars.symbols.index("BTC")]]), n)
    gap[:, bars.symbols.index("BTC")] = 0.0
    on = sg.hold_between((np.nan_to_num(gap) < -z) & allowed & _market_up(bars, market), (np.nan_to_num(gap) > 0) | ~tradable)
    return sg.cap(on / hold, per_coin=1.0 / hold)


def calm(bars: Bars, tradable: np.ndarray, days: int = 30, coins: int = 30, hold: int = 5, every: int = 7, market: int = 100) -> np.ndarray:
    """The least volatile coins: pays if gamblers overpay for the wild ones."""
    allowed, v = _only(bars, tradable, coins), _vol(bars, days)
    chosen = (np.nan_to_num(sg.rank(-v, allowed), nan=np.inf) < hold) & _market_up(bars, market)
    return sg.every(sg.cap(chosen / hold), bars.time, bars.step_ms, every)


def timing(bars: Bars, tradable: np.ndarray, fast: int = 20, slow: int = 100, vol_target: float = 0.5, eth: float = 0.5) -> np.ndarray:
    """Only Bitcoin and Ether: in when the fast average is above the slow one, less when markets are wild."""
    on = np.nan_to_num(sg.ema(bars.close, fast) > sg.ema(bars.close, slow)) * tradable
    share = np.zeros(len(bars.symbols))
    share[bars.symbols.index("BTC")], share[bars.symbols.index("ETH")] = 1 - eth, eth
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.nan_to_num(np.minimum(vol_target / _vol(bars, 30), 1.0))
    return sg.cap(on * share * scale)


def weekday(bars: Bars, tradable: np.ndarray, days: tuple[int, ...] = (0,), coins: int = 1, trend_days: int = 0) -> np.ndarray:
    """Holds the most traded coins only on some weekdays (0 = Monday)."""
    allowed = _only(bars, tradable, coins)
    upcoming = ((bars.time + bars.step_ms) // DAY_MS + 3) % 7
    return sg.cap(allowed * np.isin(upcoming, days)[:, None] * _market_up(bars, trend_days) / coins)


def learned(bars: Bars, tradable: np.ndarray, ahead: int = 7, coins: int = 30, hold: int = 5, ridge: float = 100.0, refit: int = 90,
            history: int = 1095, market: int = 0) -> np.ndarray:
    """Ridge regression on ten ranked signals, trained only on outcomes that were already known, refitted every `refit` days."""
    allowed, c = _only(bars, tradable, coins), bars.close
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = [sg.change(c, n) for n in (1, 3, 7, 14, 30, 90)] + [c / sg.rolling_max(c, 60), _vol(bars, 30), sg.rsi(c, 14),
               np.log(sg.rolling_mean(np.nan_to_num(bars.volume), 7) / sg.rolling_mean(np.nan_to_num(bars.volume), 60))]
    count = np.maximum(allowed.sum(axis=1, keepdims=True), 2)
    x = np.stack([np.nan_to_num(0.5 - sg.rank(f, allowed) / (count - 1)) for f in raw], axis=2)
    future = np.full(c.shape, np.nan)
    future[: len(c) - ahead] = c[ahead:] / c[: len(c) - ahead] - 1
    target = np.nan_to_num(0.5 - sg.rank(future, allowed) / (count - 1)) * np.isfinite(future)
    use = allowed & np.isfinite(future)
    score, beta = np.full(c.shape, np.nan), np.zeros(x.shape[2])
    for t in range(len(c)):
        # Refits on fixed calendar days, so the result does not depend on where the data starts or ends.
        if (bars.time[t] // DAY_MS) % refit == 0 or t == 0:
            known = slice(max(0, t - ahead - history), max(0, t - ahead + 1))
            m = use[known]
            if m.sum() > 2000:
                a, y = x[known][m], target[known][m]
                beta = np.linalg.solve(a.T @ a + ridge * np.eye(x.shape[2]), a.T @ y)
        if beta.any():
            score[t] = x[t] @ beta
    chosen = (np.nan_to_num(sg.rank(score, allowed), nan=np.inf) < hold) & (np.nan_to_num(score) > 0) & _market_up(bars, market)
    return sg.every(_sized(chosen.astype(float), _vol(bars, 30), 0.5, 1.0 / hold, hold ** 0.5), bars.time, bars.step_ms, ahead)


def panic(bars: Bars, tradable: np.ndarray, fall_hours: int = 24, sigmas: float = 4.0, hold_hours: int = 72, trend_days: int = 0, coins: int = 30,
          hold: int = 5) -> np.ndarray:
    """Hourly bars: buys a coin after a fall `sigmas` times larger than usual for it, sells `hold_hours` after the last such fall."""
    per_day = DAY_MS // bars.step_ms
    steps = [max(1, h * per_day // 24) for h in (fall_hours, hold_hours)]
    turnover = sg.rolling_mean(np.nan_to_num(bars.volume), 30 * per_day)
    allowed = np.nan_to_num(sg.rank(turnover, tradable), nan=np.inf) < coins
    r = sg.log_returns(bars.close)
    usual = sg.lag(sg.rolling_std(r, 30 * per_day), steps[0]) * np.sqrt(steps[0])  # measured before the fall began
    with np.errstate(divide="ignore", invalid="ignore"):
        fell = np.nan_to_num(np.log(bars.close / sg.lag(bars.close, steps[0])) / usual) < -sigmas
    if trend_days:  # the coin was in an uptrend before it fell
        fell &= np.nan_to_num(sg.lag(bars.close, steps[0]) > sg.lag(sg.rolling_mean(bars.close, trend_days * per_day), steps[0])).astype(bool)
    since = np.full(bars.close.shape[1], np.inf)
    on = np.zeros(bars.close.shape)
    for t in range(len(on)):
        since = np.where(fell[t] & allowed[t], 0, since + 1)
        on[t] = (since < steps[1]) & tradable[t]
    return sg.cap(on / hold, per_coin=1.0 / hold)


def blend(bars: Bars, tradable: np.ndarray, members: list[list[Any]]) -> np.ndarray:
    """Equal parts of several strategies, each given as [name, parameters]."""
    total = np.zeros(bars.close.shape)
    for name, params in members:
        w = np.asarray(globals()[name](bars, tradable, **params), dtype=float).copy()
        w[0] = np.nan_to_num(w[0])
        kept = np.maximum.accumulate(np.where(np.isfinite(w), np.arange(len(w))[:, None], 0), axis=0)
        total += np.take_along_axis(w, kept, axis=0) / len(members)
    return sg.cap(total * tradable)
