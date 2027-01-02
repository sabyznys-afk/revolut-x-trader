"""Can the news-driven strategy be tested with the events it collects, and how long would that take?

Counts, for every stored event, which ingredients of a testable hypothesis are there. Changes nothing.
"""

import json
import sqlite3
from datetime import datetime
from math import ceil, sqrt
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from revolut_x_trader.storage.db import Database

# Spread of the net result of one trade: half Bitcoin, half Ether, held 24 hours, 156 trades in 2018 to 2022 (quant/events.py).
TRADE_SPREAD_PCT = 4.9
TIMELY_MINUTES = 60
_Z = NormalDist().inv_cdf(0.95) + NormalDist().inv_cdf(0.80)


def trades_needed(edge_pct: float, spread_pct: float = TRADE_SPREAD_PCT) -> int:
    """Independent trades until an average gain of `edge_pct` is found significant (one-sided 5%) with a chance of 80%."""
    return ceil((_Z * spread_pct / edge_pct) ** 2)


def smallest_edge_pct(trades: int, spread_pct: float = TRADE_SPREAD_PCT) -> Optional[float]:
    return round(_Z * spread_pct / sqrt(trades), 2) if trades > 0 else None


def _time(text: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.fromisoformat((text or "").replace("Z", "+00:00"))
    except ValueError:
        return None


def assess_events(db: "Database", session_days: int = 7) -> dict[str, Any]:
    with db.connect() as conn:
        conn.row_factory = sqlite3.Row
        events = [dict(r) for r in conn.execute("SELECT * FROM news_events WHERE retracted = 0")]
        analyses = [dict(r) for r in conn.execute("SELECT event_id, payload_json, created_at FROM event_analyses WHERE ai_available = 1")]
        expectations = conn.execute("SELECT COUNT(*) FROM market_expectations").fetchone()[0]
    directed: dict[str, datetime] = {}
    with_expectation = set()
    for a in analyses:
        content = json.loads(a["payload_json"])
        made = _time(a["created_at"])
        if any(i.get("direction") in ("BULLISH", "BEARISH") for i in content.get("asset_impacts") or []) and made:
            directed[a["event_id"]] = min(made, directed.get(a["event_id"], made))
        if content.get("expectations_available"):
            with_expectation.add(a["event_id"])

    steps = ("confirmed", "exact_time", "seen_within_an_hour", "names_a_coin", "expectation_known", "ai_named_a_direction")
    each = dict.fromkeys(steps, 0)
    left = dict.fromkeys(steps, 0)
    days: set[str] = set()
    for e in events:
        published, seen = _time(e["published_at"]), _time(e["detected_at"])
        exact = published is not None and not e["timestamp_estimated"] and (published.hour, published.minute, published.second) != (0, 0, 0)
        timely = False
        if exact and published and seen:
            timely = 0 <= (seen - published).total_seconds() <= TIMELY_MINUTES * 60
        facts = (bool(e["confirmed"]), exact, timely, bool(json.loads(e["affected_assets_json"])), e["id"] in with_expectation, e["id"] in directed)
        complete = True
        for name, fact in zip(steps, facts):
            each[name] += fact
            complete = complete and fact
            left[name] += complete
        if complete and published:
            days.add(published.date().isoformat())
    return {
        "events": len(events),
        "events_with_each_ingredient": each,
        "events_left_after_each_step": left,
        "testable_events": left[steps[-1]],
        "independent_days_with_a_testable_event": len(days),
        "recorded_market_expectations": expectations,
        "ai_analyses": len(analyses),
        "trades_needed_for_an_average_gain_of": {f"{g}%": trades_needed(g) for g in (0.5, 1.0, 2.0)},
        "smallest_gain_per_trade_this_session_could_prove_pct": smallest_edge_pct(session_days),
        "missing": [name for name in steps if left[name] == 0][:1],
        "testable_now": len(days) >= 30,
    }
