"""PAPER_NEWS_MACRO_V1's historical model on a large, corrected dataset.

Uses V1's own feature builder, ridge fit and +0.30% rule. Only the data differs: years of hourly candles and
timestamped stories instead of a few days. V1's live LLM committee cannot be replayed this way, because it
depends on browser quotes and dossiers that were never recorded; it is compared forward, in shadow mode.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from revolut_x_trader.evaluation.event_first import _feature_vector, _fit_ridge, build_point_in_time_features
from revolut_x_trader.models import Candle, NewsEvent
from revolut_x_trader.prediction.datasets import ASSETS
from revolut_x_trader.prediction.evaluation import Fold
from revolut_x_trader.prediction.events import EventSample
from revolut_x_trader.prediction.experiments import BASE
from revolut_x_trader.prediction.features import HOUR, Panel, outcomes

V1_MIN_PREDICTED_NET_PCT = 0.30
_LOOKBACK = 200  # V1 reads at most 169 bars


def _candles(panel: Panel, asset: str) -> list[Candle]:
    b = panel.eur[asset]
    return [
        Candle(pair=f"{asset}-EUR", timestamp=(panel.start_hour + i) * HOUR, open=float(b.open[i]), high=float(b.high[i]), low=float(b.low[i]), close=float(b.close[i]), volume=0.0)
        for i in range(panel.n)
        if np.isfinite(b.open[i])
    ]


def _event(e: EventSample) -> NewsEvent:
    s = e.story
    iso = datetime.fromtimestamp(s.first_ts, timezone.utc).isoformat()
    return NewsEvent(
        id=s.id, cluster_key=s.id, headline=s.title, what_happened=s.title, occurred_at=iso, published_at=iso, detected_at=iso, confirmed=e.outlets_known >= 2,
        corroborating_sources=s.outlets[: e.outlets_known], independent_origins=s.outlets[: e.outlets_known], source_urls=[], highest_tier="crypto_institutional",
        source_reliability=0.8, categories=[*s.categories, "crypto"], affected_assets=s.assets, sentiment="NEUTRAL", expected_impact="MEDIUM", impact_score=s.sentiment, confidence=0.5,
    )  # fmt: skip


def replay(panel: Panel, events: list[EventSample], folds: list[Fold], horizon: int = 24) -> dict[str, np.ndarray]:
    """Predicted net return (%) for each event, fitted only on events whose outcome was already known."""
    bars = {a: _candles(panel, a) for a in ASSETS}
    stamps = {a: np.array([c.timestamp for c in bars[a]]) for a in ASSETS}
    gross = {a: outcomes(panel, a, horizon).gross for a in ASSETS}
    x = []
    for e in events:
        t = (panel.start_hour + e.row) * HOUR
        k = {a: int(np.searchsorted(stamps[a], t)) for a in (e.asset, "BTC")}
        x.append(_feature_vector(build_point_in_time_features(_event(e), t, bars[e.asset][max(0, k[e.asset] - _LOOKBACK) : k[e.asset]], bars["BTC"][max(0, k["BTC"] - _LOOKBACK) : k["BTC"]])))
    xs = np.vstack(x)
    row = np.array([e.row for e in events])
    net = BASE.net(np.array([gross[e.asset][e.row] for e in events])) * 100
    pred = np.full(len(events), np.nan)
    for f in folds:
        tr = (row < f.train_end) & np.isfinite(net)
        te = (row >= f.test_start) & (row < f.test_end)
        if tr.sum() >= 20 and te.any():
            pred[te] = xs[te] @ _fit_ridge(xs[tr], net[tr], alpha=10.0)
    return {"row": row, "asset": np.array([ASSETS.index(e.asset) for e in events]), "predicted_net_pct": pred, "net": net / 100}
