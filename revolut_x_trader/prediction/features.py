"""Point-in-time market features on an hourly grid.

Time convention, used everywhere in this package: row ``i`` is the decision instant at the START of hour
``i``. A bar that opens at hour ``i`` closes at ``i + 1``, so features at row ``i`` may read bars ``<= i - 1``
only. Every builder computes on bars and then shifts by one; ``tests/test_prediction_leakage.py`` corrupts the
future and requires the features to stay identical.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from revolut_x_trader.prediction.datasets import ASSETS, FRED_SERIES

HOUR = 3600
# Hours after the observation DATE begins (00:00 UTC) until the value is assumed public. FRED posts the daily
# market series the next US business day; the Fed publishes the dollar index weekly.
FRED_LAG_HOURS: dict[str, int] = {s: 48 for s in FRED_SERIES} | {"DTWEXBGS": 24 * 9}

MARKET_FEATURES: tuple[str, ...] = (
    "ret_1h", "ret_4h", "ret_24h", "ret_72h", "ret_168h", "ret_720h",
    "vol_24h", "vol_168h", "vol_ratio", "atr_14h", "rsi_14h", "zscore_168h",
    "from_high_168h", "from_low_168h", "volume_z", "taker_imb_4h", "taker_imb_24h",
    "btc_ret_4h", "btc_ret_24h", "btc_ret_168h", "rel_btc_24h", "corr_btc_168h", "beta_btc_168h",
    "funding_last", "funding_7d",
    "vix", "vix_chg", "us2y_chg", "us10y_chg", "dollar_chg", "nasdaq_ret",
    "hour_sin", "hour_cos", "weekend",
    "is_eth", "is_sol", "is_xrp",
)  # fmt: skip


def hour_of(iso: str) -> int:
    dt = datetime.fromisoformat(iso)
    return int((dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()) // HOUR


@dataclass
class Bars:
    """One symbol on the shared hourly grid; missing bars are NaN, never filled."""

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote: np.ndarray


@dataclass
class Panel:
    start_hour: int
    n: int
    eur: dict[str, Bars]
    usdt: dict[str, Bars]
    funding: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    fred: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def row(self, iso: str) -> int:
        return hour_of(iso) - self.start_hour

    def iso(self, row: int) -> str:
        return datetime.fromtimestamp((self.start_hour + int(row)) * HOUR, timezone.utc).isoformat()


def bars_from_rows(rows: np.ndarray, start_hour: int, n: int) -> Bars:
    """``rows`` columns: open time (s), open, high, low, close, quote volume, taker buy quote volume."""
    idx = (rows[:, 0] // HOUR).astype(int) - start_hour
    keep = (idx >= 0) & (idx < n)
    cols = []
    for c in range(1, 7):
        a = np.full(n, np.nan)
        a[idx[keep]] = rows[keep, c]
        cols.append(a)
    return Bars(*cols)


def _read_klines(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 4, 6, 8), ndmin=2)


def load_panel(root: Path, start: str = "2020-01-01T00:00:00") -> Panel:
    raw = root / "raw"
    data = {f"{a}{q}": _read_klines(raw / f"klines_{a}{q}.csv") for a in ASSETS for q in ("EUR", "USDT")}
    h0 = hour_of(start)
    n = max(int(d[-1, 0]) // HOUR for d in data.values()) - h0 + 2
    panel = Panel(
        h0, n,
        {a: bars_from_rows(data[f"{a}EUR"], h0, n) for a in ASSETS},
        {a: bars_from_rows(data[f"{a}USDT"], h0, n) for a in ASSETS},
    )  # fmt: skip
    for a in ASSETS:
        f = np.loadtxt(raw / f"funding_{a}.csv", delimiter=",", skiprows=1, ndmin=2)
        panel.funding[a] = (f[:, 0], f[:, 1])
    for s in FRED_SERIES:
        with (raw / f"fred_{s}.csv").open(encoding="utf-8") as fh:
            rows = list(csv.reader(fh))[1:]
        days = np.array([hour_of(r[0] + "T00:00:00") + FRED_LAG_HOURS[s] for r in rows], dtype=float)
        panel.fred[s] = (days, np.array([float(r[1]) for r in rows]))
    return panel


def _lag(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


def _roll(a: np.ndarray, w: int, how: str) -> np.ndarray:
    """Trailing window ending at the current element. NaN when more than 10% of the window is missing."""
    ok = np.isfinite(a)
    x = np.where(ok, a, 0.0)

    def csum(v: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(v)])
        out = np.full(len(v), np.nan)
        out[w - 1 :] = c[w:] - c[:-w]
        return out

    cnt = csum(ok.astype(float))
    good = np.where(np.isfinite(cnt), cnt, 0.0) >= 0.9 * w
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = csum(x) / cnt
        res = mean if how == "mean" else np.sqrt(np.maximum(csum(x * x) / cnt - mean * mean, 0.0))
    return np.where(good, res, np.nan)


def _extreme(a: np.ndarray, w: int, high: bool) -> np.ndarray:
    fill = -np.inf if high else np.inf
    view = np.lib.stride_tricks.sliding_window_view(np.where(np.isfinite(a), a, fill), w)
    out = np.full(len(a), np.nan)
    out[w - 1 :] = view.max(axis=1) if high else view.min(axis=1)
    return np.where(np.isfinite(out), out, np.nan)


def _asof(times: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Latest value whose availability time is <= ``at``."""
    pos = np.searchsorted(times, at, side="right") - 1
    return np.where(pos >= 0, values[np.maximum(pos, 0)], np.nan)


def market_matrix(panel: Panel, asset: str) -> np.ndarray:
    """(n hours, len(MARKET_FEATURES)) using only bars closed at or before each row's instant."""
    b, btc = panel.usdt[asset], panel.usdt["BTC"]
    with np.errstate(invalid="ignore", divide="ignore"):
        logc, logb = np.log(b.close), np.log(btc.close)
        r1, rb = logc - _lag(logc, 1), logb - _lag(logb, 1)
        vol24, vol168 = _roll(r1, 24, "std"), _roll(r1, 168, "std")
        prev = _lag(b.close, 1)
        tr = np.maximum(b.high - b.low, np.maximum(abs(b.high - prev), abs(b.low - prev)))
        gain, loss = _roll(np.maximum(r1, 0), 14, "mean"), _roll(np.maximum(-r1, 0), 14, "mean")
        lv = np.log1p(b.quote_volume)
        flow = 2.0 * b.taker_buy_quote - b.quote_volume
        cov = _roll(r1 * rb, 168, "mean") - _roll(r1, 168, "mean") * _roll(rb, 168, "mean")
        sb = _roll(rb, 168, "std")
        on_bars: dict[str, np.ndarray] = {
            **{f"ret_{k}h": logc - _lag(logc, k) for k in (1, 4, 24, 72, 168, 720)},
            "vol_24h": vol24,
            "vol_168h": vol168,
            "vol_ratio": vol24 / vol168,
            "atr_14h": _roll(tr, 14, "mean") / b.close,
            "rsi_14h": gain / (gain + loss) - 0.5,
            "zscore_168h": (logc - _roll(logc, 168, "mean")) / _roll(logc, 168, "std"),
            "from_high_168h": b.close / _extreme(b.high, 168, True) - 1.0,
            "from_low_168h": b.close / _extreme(b.low, 168, False) - 1.0,
            "volume_z": (_roll(lv, 24, "mean") - _roll(lv, 720, "mean")) / _roll(lv, 720, "std"),
            "taker_imb_4h": _roll(flow, 4, "mean") / _roll(b.quote_volume, 4, "mean"),
            "taker_imb_24h": _roll(flow, 24, "mean") / _roll(b.quote_volume, 24, "mean"),
            **{f"btc_ret_{k}h": logb - _lag(logb, k) for k in (4, 24, 168)},
            "rel_btc_24h": (logc - _lag(logc, 24)) - (logb - _lag(logb, 24)),
            "corr_btc_168h": cov / (vol168 * sb),
            "beta_btc_168h": cov / (sb * sb),
        }
    hours = panel.start_hour + np.arange(panel.n)
    secs = hours.astype(float) * HOUR
    at_row: dict[str, np.ndarray] = {}
    nan = np.full(panel.n, np.nan)
    if asset in panel.funding:
        ft, fv = panel.funding[asset]
        # Funding stamps land a few ms after the hour; treat a stamp as known one hour later.
        at_row["funding_last"] = _asof(ft + HOUR, fv, secs)
        at_row["funding_7d"] = _asof(ft + HOUR, _roll(fv, 21, "mean"), secs)
    for name, series, log in (("vix_chg", "VIXCLS", True), ("us2y_chg", "DGS2", False), ("us10y_chg", "DGS10", False), ("dollar_chg", "DTWEXBGS", True), ("nasdaq_ret", "NASDAQCOM", True)):
        if series in panel.fred:
            ft, fv = panel.fred[series]
            v = np.log(fv) if log else fv
            at_row[name] = _asof(ft, v - _lag(v, 5), hours.astype(float))
    if "VIXCLS" in panel.fred:
        at_row["vix"] = _asof(*panel.fred["VIXCLS"], hours.astype(float))
    hod, dow = hours % 24, (hours // 24 + 3) % 7  # 1970-01-01 was a Thursday (Monday = 0)
    at_row |= {
        "hour_sin": np.sin(2 * np.pi * hod / 24),
        "hour_cos": np.cos(2 * np.pi * hod / 24),
        "weekend": (dow >= 5).astype(float),
        **{f"is_{a.lower()}": np.full(panel.n, float(asset == a)) for a in ("ETH", "SOL", "XRP")},
    }
    cols = [_lag(on_bars[f], 1) if f in on_bars else at_row.get(f, nan) for f in MARKET_FEATURES]
    return np.column_stack(cols)


@dataclass
class Outcomes:
    """What happened after each row. Never an input to features."""

    gross: np.ndarray  # exit open / entry open - 1
    adverse: np.ndarray  # worst low / entry - 1
    favorable: np.ndarray  # best high / entry - 1


def outcomes(panel: Panel, asset: str, horizon: int) -> Outcomes:
    """Enter at the open of hour ``i`` and leave at the open of hour ``i + horizon`` on the EUR pair."""
    b = panel.eur[asset]
    exit_ = np.full(panel.n, np.nan)
    exit_[: panel.n - horizon] = b.open[horizon:]
    lo, hi = np.full(panel.n, np.nan), np.full(panel.n, np.nan)
    lo[: panel.n - horizon + 1] = np.lib.stride_tricks.sliding_window_view(b.low, horizon).min(axis=1)
    hi[: panel.n - horizon + 1] = np.lib.stride_tricks.sliding_window_view(b.high, horizon).max(axis=1)
    with np.errstate(invalid="ignore"):
        return Outcomes(exit_ / b.open - 1.0, lo / b.open - 1.0, hi / b.open - 1.0)


def regime(panel: Panel, row: Optional[np.ndarray] = None) -> np.ndarray:
    """BTC against its trailing 30-day mean: 1 bull, -1 bear, 0 within 2%."""
    c = panel.usdt["BTC"].close
    with np.errstate(invalid="ignore"):
        gap = _lag(c / _roll(c, 720, "mean") - 1.0, 1)
    out = np.where(gap > 0.02, 1, np.where(gap < -0.02, -1, 0))
    return out if row is None else out[row]
