"""Do LLM headline scores stored at ingestion time predict returns? Two public samples, no fitting at all.

- katelabs (CC BY-NC 4.0): 2026-02 to 2026-04, scored when ingested.
- takashi-doyle (free evaluation sample): 2026-11-26 to 2026-12-25, with a first-seen time.
Needs pandas and pyarrow (research environment only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from revolut_x_trader.prediction.datasets import ASSETS
from revolut_x_trader.prediction.features import Panel, outcomes


def ranks(a: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def ic(signal: np.ndarray, ret: np.ndarray, row: np.ndarray, block_hours: int, n: int = 1000, seed: int = 7) -> dict[str, Any]:
    """Rank correlation with a 90% block-bootstrap interval; ranks are fixed once, blocks are resampled."""
    ok = np.isfinite(signal) & np.isfinite(ret)
    s, r, b = signal[ok], ret[ok], row[ok] // block_hours
    if len(s) < 30 or s.std() == 0:
        return {"n": int(len(s)), "ic": None, "ci90": None}
    x, y = ranks(s), ranks(r)
    x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    _, inv = np.unique(b, return_inverse=True)
    parts = np.array([np.bincount(inv, v) for v in (x * y, x, y, x * x, y * y, np.ones(len(x)))])
    k = parts.shape[1]
    pick = np.random.default_rng(seed).integers(0, k, (n, k))
    xy, sx, sy, xx, yy, m = parts[:, pick].sum(2)
    c = (xy / m - sx * sy / m**2) / np.sqrt((xx / m - (sx / m) ** 2) * (yy / m - (sy / m) ** 2))
    return {"n": int(len(s)), "ic": round(spearman(s, r), 4), "ci90": [round(float(q), 4) for q in np.quantile(c, [0.05, 0.95])]}


def _hourly(hours: np.ndarray, asset: np.ndarray, score: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean score per (decision hour, asset): many headlines about one move are one observation."""
    keys, inv = np.unique(np.column_stack([hours - start, asset]), axis=0, return_inverse=True)
    inv = inv.ravel()
    return keys[:, 0], keys[:, 1], np.bincount(inv, score) / np.bincount(inv)


def run(panel: Panel, root: Path) -> dict[str, Any]:
    import pandas as pd

    fwd = {h: np.array([outcomes(panel, a, h).gross for a in ASSETS]) for h in (1, 4, 24)}
    report: dict[str, Any] = {}

    def evaluate(name: str, hour: np.ndarray, asset: np.ndarray, score: np.ndarray) -> None:
        row, a, s = _hourly(hour, asset, score, panel.start_hour)
        res = {f"next_{h}h": ic(s, fwd[h][a, row], row, 24) for h in fwd}
        res["previous_24h"] = ic(s, fwd[24][a, row - 24], row, 24)
        report[name] = res

    k = pd.read_parquet(root / "vendor/katelabs/headlines.parquet").explode("coins")
    k = k[k["coins"].isin(ASSETS)]
    hour = np.ceil(k["ingested_at"].astype("int64").to_numpy() / 3.6e12).astype(int) if str(k["ingested_at"].dtype).startswith("datetime64[ns") else None
    assert hour is not None, "unexpected timestamp unit"
    asset, score = k["coins"].map(ASSETS.index).to_numpy(int), k["score"].to_numpy(float)
    kind = k["news_type"].to_numpy(str)
    for label, m in (("all", np.ones(len(k), bool)), ("proactive", kind == "proactive"), ("reactive", kind == "reactive")):
        evaluate(f"katelabs/{label}", hour[m], asset[m], score[m])

    t = pd.read_parquet(root / "vendor/takashi/news.parquet")
    t = t[t["ai_score"].notna() & t["repeat_first"].fillna(True).astype(bool)]
    seen = pd.to_datetime(t["first_seen_at"], utc=True, format="ISO8601")
    hour_t = np.ceil((seen - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy() / 3600).astype(int)
    s_t = t["ai_score"].to_numpy(float) - 0.5
    wide = t["ai_market_wide"].fillna(False).to_numpy(bool)
    for label, m in (("all_vs_BTC", np.ones(len(t), bool)), ("market_wide_vs_BTC", wide), ("strong_vs_BTC", np.abs(s_t) >= 0.25)):
        evaluate(f"takashi/{label}", hour_t[m], np.zeros(int(m.sum()), int), s_t[m])
    return report
