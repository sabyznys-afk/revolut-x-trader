"""Price history of many coins on one shared time grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
FIELDS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Bars:
    """Arrays are [time, coin]. A price is NaN where the coin did not trade: not listed yet, delisted or a gap.

    `time` is the OPEN time of each bar. Row t is only known once the bar has closed, at time[t] + step_ms.
    `volume` is turnover in the quote currency.
    """

    symbols: tuple[str, ...]
    time: np.ndarray
    step_ms: int
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __post_init__(self) -> None:
        shape = (len(self.time), len(self.symbols))
        if any(getattr(self, f).shape != shape for f in FIELDS):
            raise ValueError(f"every field must have the shape {shape}")
        if len(self.time) > 1 and not (np.diff(self.time) == self.step_ms).all():
            raise ValueError("bars must be evenly spaced, in order and without duplicates")

    def __len__(self) -> int:
        return len(self.time)

    def between(self, start_ms: int, end_ms: int) -> Bars:
        """Bars that open at or after `start_ms` and before `end_ms`."""
        a, b = np.searchsorted(self.time, [start_ms, end_ms])
        return self._rows(slice(int(a), int(b)))

    def until(self, row: int) -> Bars:
        """Only what was known when bar `row` closed."""
        return self._rows(slice(0, row + 1))

    def _rows(self, rows: slice) -> Bars:
        return Bars(self.symbols, self.time[rows], self.step_ms, *(getattr(self, f)[rows] for f in FIELDS))

    def pick(self, symbols: Sequence[str]) -> Bars:
        k = [self.symbols.index(s) for s in symbols]
        return Bars(tuple(symbols), self.time, self.step_ms, *(getattr(self, f)[:, k] for f in FIELDS))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, symbols=np.array(self.symbols), time=self.time, step_ms=self.step_ms, **{f: getattr(self, f).astype(np.float64) for f in FIELDS})


def load_bars(path: Path) -> Bars:
    with np.load(path, allow_pickle=False) as z:
        return Bars(tuple(str(s) for s in z["symbols"]), z["time"].astype(np.int64), int(z["step_ms"]), *(z[f] for f in FIELDS))
