"""Broader-market observations with provenance.

Automated series come from FRED (`market/macro_context.py`). Data with no free, licensed,
documented feed (gold, ETF flows, stablecoin supply, funding, open interest, dominance ...) is
accepted only as operator-supplied records naming their source. Nothing is estimated.

Yahoo Finance is deliberately not used: its terms forbid automated collection without
permission and it offers no official public API.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from revolut_x_trader.models import MarketObservation, utc_now_iso
from revolut_x_trader.storage.db import Database

OPTIONAL_METRICS: dict[str, str] = {
    "gold_usd": "gold spot price",
    "btc_etf_net_flow": "spot Bitcoin ETF net flow",
    "eth_etf_net_flow": "spot Ether ETF net flow",
    "stablecoin_supply": "stablecoin supply",
    "exchange_net_flow": "exchange inflow minus outflow",
    "funding_rate": "perpetual funding rate",
    "open_interest": "derivatives open interest",
    "liquidations": "derivatives liquidations",
    "btc_dominance": "Bitcoin share of crypto market value",
    "market_breadth": "share of assets advancing",
    "rate_expectations": "futures-implied policy rate",
}


def _parse(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def quality_of(obs: MarketObservation) -> str:
    try:
        age = datetime.now(timezone.utc) - _parse(obs.observed_at)
    except (ValueError, TypeError):
        return "INVALID_TIMESTAMP"
    if age < -timedelta(minutes=5):
        return "FUTURE_DATED"
    return "STALE" if age > timedelta(hours=obs.max_age_hours) else "FRESH"


def import_observations(db: Database, path: Path) -> list[MarketObservation]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("The observations file must be a JSON list.")
    out: list[MarketObservation] = []
    for row in rows:
        obs = MarketObservation(**{**row, "retrieved_at": utc_now_iso()})
        if obs.metric not in OPTIONAL_METRICS:
            raise ValueError(f"Unknown metric '{obs.metric}'. Known: {', '.join(OPTIONAL_METRICS)}")
        if not obs.source.strip():
            raise ValueError("Every observation must name its source.")
        db.save_market_observation(obs)
        out.append(obs)
    return out


def current_observations(db: Database) -> dict[str, Any]:
    """Latest record per (metric, asset) with its quality, and what is missing."""
    latest: dict[str, dict[str, Any]] = {}
    for obs in db.list_market_observations():
        key = f"{obs.metric}:{obs.asset or ''}"
        if key not in latest:
            latest[key] = {**obs.model_dump(), "quality_status": quality_of(obs)}
    fresh = [o for o in latest.values() if o["quality_status"] == "FRESH"]
    have = {o["metric"] for o in fresh}
    return {"fresh": fresh, "all": list(latest.values()), "missing": [d for m, d in OPTIONAL_METRICS.items() if m not in have]}
