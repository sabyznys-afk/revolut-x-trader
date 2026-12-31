"""Recorded economic consensus, the only basis for calling a release a surprise.

No free, licensed consensus feed is bundled. Observations are imported from a JSON file the
operator fills from a source they are entitled to use (`expectations-import`). The model never
writes these records, and it cannot mark expectations as available on its own.
"""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from revolut_x_trader.models import MarketExpectationObservation, NewsEvent, utc_now_iso
from revolut_x_trader.storage.db import Database

MAX_CONSENSUS_AGE_DAYS = 14
MATCH_WINDOW_HOURS = 6.0

INDICATOR_ALIASES: dict[str, tuple[str, ...]] = {
    "CPI": ("cpi", "consumer price index", "inflation"),
    "PCE": ("pce", "personal consumption expenditures", "personal income and outlays"),
    "PPI": ("ppi", "producer price index"),
    "NFP": ("nonfarm payroll", "non-farm payroll", "employment situation"),
    "UNEMPLOYMENT": ("unemployment",),
    "GDP": ("gdp", "gross domestic product"),
    "RETAIL_SALES": ("retail sales", "retail trade"),
    "RATE_DECISION": ("fomc statement", "monetary policy statement", "monetary policy decision", "interest rate decision", "bank rate"),
}
COUNTRY_HINTS: dict[str, tuple[str, ...]] = {
    "US": ("federal reserve", "bls", "bea", "us treasury", "fomc"),
    "EA": ("ecb", "eurostat", "euro area"),
    "GB": ("bank of england",),
    "JP": ("bank of japan", "boj"),
}


def _parse(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def assess_quality(obs: MarketExpectationObservation, max_age_days: int = MAX_CONSENSUS_AGE_DAYS) -> str:
    try:
        release = _parse(obs.published_at)
        retrieved = _parse(obs.consensus_retrieved_at) if obs.consensus_retrieved_at else None
    except (ValueError, TypeError):
        return "INVALID_TIMESTAMP"
    if obs.consensus_estimate is None or not obs.consensus_source or retrieved is None:
        return "MISSING_CONSENSUS"
    if retrieved >= release:
        return "CONSENSUS_AFTER_RELEASE"
    if release - retrieved > timedelta(days=max_age_days):
        return "STALE_CONSENSUS"
    if obs.actual_value is None or not obs.actual_source:
        return "MISSING_ACTUAL"
    return "VERIFIED"


def surprise_text(obs: MarketExpectationObservation) -> str:
    """Arithmetic on recorded figures only. Call only for VERIFIED observations."""
    assert obs.actual_value is not None and obs.consensus_estimate is not None
    diff = obs.actual_value - obs.consensus_estimate
    side = "above" if diff > 0 else ("below" if diff < 0 else "in line with")
    gap = f"{abs(diff):g} {obs.unit} {side}" if diff else "in line with"
    return (
        f"{obs.country} {obs.indicator}: actual {obs.actual_value:g} {obs.unit} vs consensus "
        f"{obs.consensus_estimate:g} ({gap} consensus; consensus from {obs.consensus_source}, "
        f"retrieved {obs.consensus_retrieved_at}; actual from {obs.actual_source})."
    )


class ExpectationStore:
    def __init__(self, db: Database):
        self.db = db

    def record(self, obs: MarketExpectationObservation) -> MarketExpectationObservation:
        """A consensus captured earlier is never overwritten; only missing fields are filled."""
        existing = self.db.get_expectation(obs.release_id)
        if existing:
            merged = existing.model_dump()
            for key, value in obs.model_dump().items():
                if merged.get(key) is None and value is not None:
                    merged[key] = value
            obs = MarketExpectationObservation(**merged)
        obs.quality_status = assess_quality(obs)
        self.db.save_expectation(obs)
        return obs

    def import_file(self, path: Path) -> list[MarketExpectationObservation]:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("The expectations file must be a JSON list of observations.")
        parsed = [MarketExpectationObservation(**{**row, "recorded_at": utc_now_iso(), "quality_status": ""}) for row in rows]
        return [self.record(obs) for obs in parsed]

    def match_event(self, event: NewsEvent) -> list[MarketExpectationObservation]:
        published: Optional[str] = event.published_at or event.occurred_at
        if not published:
            return []
        text = " ".join([event.headline, *event.corroborating_sources]).lower()
        matches: list[MarketExpectationObservation] = []
        for obs in self.db.list_expectations():
            try:
                gap = abs((_parse(obs.published_at) - _parse(published)).total_seconds())
            except (ValueError, TypeError):
                continue
            if gap > MATCH_WINDOW_HOURS * 3600:
                continue
            aliases = INDICATOR_ALIASES.get(obs.indicator.upper(), (obs.indicator.lower(),))
            if not any(re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", text) for a in aliases):
                continue
            hints = COUNTRY_HINTS.get(obs.country.upper(), ())
            if hints and not any(h in text for h in hints):
                continue
            matches.append(obs)
        return matches
