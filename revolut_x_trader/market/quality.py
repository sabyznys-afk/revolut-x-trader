"""One shared data-quality gate for Revolut X browser observations.

Entries, exits, stop-loss, take-profit, position marking and equity all call this,
so a stale or incomplete price can never create a simulated profit or loss.
"""

from datetime import datetime, timezone
from typing import Optional

from revolut_x_trader.models import MarketSnapshot

CLOCK_SKEW_SECONDS = 30.0
MAX_MID_TO_LAST_DEVIATION_PCT = 5.0


def parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def check_snapshot(
    snapshot: Optional[MarketSnapshot],
    max_age_seconds: int,
    require_bid_ask: bool = True,
    now: Optional[datetime] = None,
) -> tuple[bool, str, str]:
    """Return (ok, decision_code, reason)."""
    if snapshot is None or snapshot.last_price <= 0:
        return False, "SKIPPED_INCOMPLETE_SNAPSHOT", "Missing market snapshot or invalid last_price."
    if snapshot.source != "revolut_x_browser":
        return False, "SKIPPED_INCOMPLETE_SNAPSHOT", f"Price source '{snapshot.source}' is not the Revolut X browser."
    try:
        age = ((now or datetime.now(timezone.utc)) - parse_iso(snapshot.timestamp)).total_seconds()
    except (ValueError, TypeError):
        return False, "SKIPPED_STALE_SNAPSHOT", "Unparseable snapshot timestamp."
    if age > max_age_seconds:
        return False, "SKIPPED_STALE_SNAPSHOT", f"Browser snapshot is stale ({age:.1f}s > {max_age_seconds}s max)."
    if age < -CLOCK_SKEW_SECONDS:
        return False, "SKIPPED_STALE_SNAPSHOT", f"Snapshot timestamp is {-age:.0f}s in the future."
    if snapshot.ui_drift_detected:
        return False, "SKIPPED_INCOMPLETE_SNAPSHOT", "Revolut X UI drift was detected on this observation."
    if require_bid_ask:
        bid, ask = snapshot.best_bid, snapshot.best_ask
        if not bid or not ask or bid <= 0 or ask <= 0:
            return False, "SKIPPED_INCOMPLETE_SNAPSHOT", "Snapshot missing bid/ask quotes required for realistic paper fill."
        if ask < bid:
            return False, "SKIPPED_INCOMPLETE_SNAPSHOT", "Snapshot has crossed/invalid bid/ask quotes."
        mid = (ask + bid) / 2.0
        if abs(mid - snapshot.last_price) / snapshot.last_price * 100.0 > MAX_MID_TO_LAST_DEVIATION_PCT:
            return False, "SKIPPED_INCOMPLETE_SNAPSHOT", "Order book and last price disagree by more than 5%."
    return True, "", ""
