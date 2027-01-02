"""Historical bars for research: download, clean, check.

    python -m revolut_x_trader.quant.data <folder>

writes `daily.npz` (every coin) and `hourly.npz` (coins that were ever among the 30 most traded). Raw answers are cached per coin in
`<folder>/raw`, so an interrupted collection continues where it stopped. Everything from 2026 on is the final test period: it is not
downloaded, and `load` refuses a file that contains it without `unseal=True`.
"""

from __future__ import annotations

import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import httpx
import numpy as np

from revolut_x_trader.quant.bars import DAY_MS, FIELDS, HOUR_MS, Bars, load_bars

START_MS = 1_501_545_600_000  # 2017-08-01
SEAL_MS = 1_767_225_600_000  # 2026-01-01
LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
KLINES = "https://data-api.binance.vision/api/v3/klines"

STEPS = {"1d": DAY_MS, "1h": HOUR_MS}

# Tokens whose price is defined by something else: a currency, gold or another coin. USTC is absent on purpose: it only exists
# since the peg broke.
PEGGED = frozenset(
    "AEUR AUD BETH BFUSD BKRW BNSOL BUSD DAI EUR EURI FDUSD GBP KGST PAX PAXG RLUSD RWUSD SUSD TUSD USD1 USDC USDE USDP USDS "
    "USDSB USDSOLD UST WBETH WBTC XUSD".split()
)
MAX_WICK = 2.0  # a high above twice the body, or a low below half of it, is not a price anyone could plan to trade at
NEW_COIN_GAP_MS = 30 * DAY_MS
NEW_COIN_JUMP = 2.0


class SealedError(PermissionError):
    """Somebody tried to open the final test period."""


def load(path: Path, unseal: bool = False) -> Bars:
    """The check reads the content, so a renamed or copied file stays sealed."""
    bars = load_bars(path)
    if not unseal and len(bars) and bars.time[-1] >= SEAL_MS:
        raise SealedError(f"{path} holds the final test period (from 2026-01-01). Pass unseal=True only for the one final test.")
    return bars


def excluded(coin: str, every: Iterable[str]) -> bool:
    """Pegged and leveraged tokens. UP and DOWN always come as a pair, which spares coins such as JUP and SYRUP."""
    others = set(every)
    pair = (coin.endswith("UP") and coin[:-2] + "DOWN" in others) or (coin.endswith("DOWN") and coin[:-4] + "UP" in others)
    return coin in PEGGED or pair or coin.endswith(("BULL", "BEAR"))


def clean(rows: np.ndarray, step_ms: int) -> tuple[np.ndarray, dict[str, int]]:
    """Drops bars that cannot be right, cuts absurd wicks, and counts both. Nothing is ever filled in."""
    found: dict[str, int] = {}

    def keep(ok: np.ndarray, name: str) -> None:
        nonlocal rows
        found[name] = int((~ok).sum())
        rows = rows[ok]

    keep(rows[:, 0] % step_ms == 0, "off_grid")
    rows = rows[np.lexsort((-rows[:, 5], rows[:, 0]))]  # of two bars for the same time the one with more turnover is the complete one
    keep(np.append(True, np.diff(rows[:, 0]) > 0)[: len(rows)], "duplicate")
    o, h, low, c = rows[:, 1:5].T
    keep(np.isfinite(rows).all(axis=1) & (low > 0) & (h >= np.maximum(o, c)) & (low <= np.minimum(o, c)), "impossible")
    keep(rows[:, 5] > 0, "no_trade")
    rows = rows.copy()
    body_high, body_low = rows[:, [1, 4]].max(axis=1), rows[:, [1, 4]].min(axis=1)
    found["cut_high"] = int((rows[:, 2] > body_high * MAX_WICK).sum())
    found["cut_low"] = int((rows[:, 3] < body_low / MAX_WICK).sum())
    rows[:, 2] = np.minimum(rows[:, 2], body_high * MAX_WICK)
    rows[:, 3] = np.maximum(rows[:, 3], body_low / MAX_WICK)
    return rows, found


def split_lives(coin: str, rows: np.ndarray, step_ms: int) -> dict[str, np.ndarray]:
    """A ticker that returns after a day or more at another price level, or after a month at any price, is a new coin: NAME#2."""
    gap = np.diff(rows[:, 0])
    jump = np.abs(np.log(rows[1:, 1] / rows[:-1, 4]))
    breaks = np.flatnonzero((gap > NEW_COIN_GAP_MS) | ((gap >= DAY_MS + step_ms) & (jump > np.log(NEW_COIN_JUMP)))) + 1
    return {coin if k == 0 else f"{coin}#{k + 1}": part for k, part in enumerate(np.split(rows, breaks)) if len(part)}


def assemble(coins: dict[str, np.ndarray], step_ms: int, start: int, end: int) -> Bars:
    """Puts every coin on the grid [start, end). Whatever has no bar stays NaN, turnover included."""
    grid = np.arange(start, end, step_ms, dtype=np.int64)
    cube = np.full((len(FIELDS), len(grid), len(coins)), np.nan)
    for k, rows in enumerate(coins.values()):
        rows = rows[(rows[:, 0] >= start) & (rows[:, 0] < end)]
        cube[:, ((rows[:, 0] - start) // step_ms).astype(np.int64), k] = rows[:, 1:].T
    return Bars(tuple(coins), grid, step_ms, *cube)


def liquid_universe(bars: Bars, size: int, lookback_days: int = 30, min_history_days: int = 90) -> np.ndarray:
    """[time, coin]: the `size` largest coins by median daily turnover, knowing nothing later than the close of each row.

    A day is the 24 hours up to that close, and a day without trades counts as zero. History counts from the first bar in `bars`.
    """
    per_day = DAY_MS // bars.step_ms
    turnover = np.nan_to_num(bars.volume)
    if per_day > 1:
        padded = np.vstack([np.zeros((per_day - 1, turnover.shape[1])), turnover])
        turnover = np.lib.stride_tricks.sliding_window_view(padded, per_day, axis=0).sum(axis=-1)
    trades = np.isfinite(bars.close)
    first = np.where(trades.any(axis=0), trades.argmax(axis=0), len(bars))
    member = np.zeros(trades.shape, dtype=bool)
    for t in range(min_history_days * per_day - 1, len(bars)):
        days = turnover[np.arange(t, -1, -per_day)[:lookback_days]]
        ok = np.flatnonzero(trades[t] & (t - first >= min_history_days * per_day - 1))
        if len(ok):
            middle = np.median(days[:, ok], axis=0)
            best = np.argsort(-middle, kind="stable")[:size]
            member[t, ok[best[middle[best] > 0]]] = True
    return member


def _get(client: httpx.Client, url: str, params: dict[str, Any], tries: int = 6) -> httpx.Response:
    problem = ""
    for attempt in range(tries):
        try:
            r = client.get(url, params=params)
            if r.status_code not in (418, 429) and r.status_code < 500:
                r.raise_for_status()
                return r
            problem = f"HTTP {r.status_code}"
        except httpx.TransportError as exc:
            problem = repr(exc)
        time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"gave up on {url} {params}: {problem}")


def list_pairs(client: httpx.Client, quote: str = "USDT") -> list[str]:
    """Base coins of every pair that ever existed in Binance's public archive, delisted ones included."""
    bases, marker = set(), ""
    while True:
        text = _get(client, LISTING, {"delimiter": "/", "prefix": "data/spot/monthly/klines/", "marker": marker}).text
        bases |= {m[: -len(quote)] for m in re.findall(r"<Prefix>data/spot/monthly/klines/([^</]+)/</Prefix>", text) if m.endswith(quote)}
        more = re.search(r"<NextMarker>([^<]+)</NextMarker>", text)
        if not more:
            return sorted(bases - {""})
        marker = more.group(1)


def fetch_klines(client: httpx.Client, pair: str, interval: str, start: int, end: int) -> np.ndarray:
    """Rows of open time, open, high, low, close, turnover for bars that open in [start, end)."""
    rows: list[list[float]] = []
    while start < end:
        page = _get(client, KLINES, {"symbol": pair, "interval": interval, "startTime": start, "endTime": end - 1, "limit": 1000}).json()
        rows += [[float(b[k]) for k in (0, 1, 2, 3, 4, 7)] for b in page]
        if len(page) < 1000:
            break
        start = int(page[-1][0]) + 1
    return np.array(rows, dtype=np.float64).reshape(-1, 6)


def write_array(path: Path, a: np.ndarray) -> None:
    """Written beside the target and renamed, so a crash never leaves half a file that looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("wb") as f:
        np.save(f, a)
    os.replace(part, path)


def download(client: httpx.Client, raw: Path, coins: list[str], interval: str, start: int, end: int) -> None:
    """Caches each coin's raw bars; coins already on disk are skipped."""

    def one(coin: str) -> None:
        path = raw / interval / f"{coin}.npy"
        if not path.exists():
            write_array(path, fetch_klines(client, coin + "USDT", interval, start, end))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, coins))


def read_raw(raw: Path, interval: str, coin: str) -> np.ndarray:
    rows: np.ndarray = np.load(raw / interval / f"{coin}.npy", allow_pickle=False)
    return rows


def build(raw: Path, interval: str, tickers: Iterable[str]) -> tuple[Bars, dict[str, dict[str, int]]]:
    """Research bars (before 2026) and, per ticker, what was cleaned."""
    step, lives, found = STEPS[interval], {}, {}
    for ticker in tickers:
        rows, found[ticker] = clean(read_raw(raw, interval, ticker), step)
        lives.update(split_lives(ticker, rows, step))
    start = int(min(rows[0, 0] for rows in lives.values())) // DAY_MS * DAY_MS
    return assemble(lives, step, start, SEAL_MS), found


def collect(client: httpx.Client, folder: Path) -> None:
    raw, pairs = folder / "raw", list_pairs(client)
    coins = [c for c in pairs if not excluded(c, pairs)]
    for interval, name in (("1d", "daily.npz"), ("1h", "hourly.npz")):
        download(client, raw, coins, interval, START_MS, SEAL_MS)
        traded = [c for c in coins if len(read_raw(raw, interval, c))]
        bars, cleaned = build(raw, interval, traded)
        bars.save(folder / name)
        total = {key: sum(found[key] for found in cleaned.values()) for key in next(iter(cleaned.values()))}
        print(name, bars.close.shape, total, flush=True)
        if interval == "1d":
            ever = np.flatnonzero(liquid_universe(bars, 30).any(axis=0))
            coins = sorted({bars.symbols[k].split("#")[0] for k in ever} | {"BTC"})


if __name__ == "__main__":
    with httpx.Client(timeout=30) as web:
        collect(web, Path(sys.argv[1]))
