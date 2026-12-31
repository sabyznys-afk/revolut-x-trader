"""Read-only macro indicators with provenance (FRED public CSV, no API key).

Used only as context for the committee. Revolut X stays the sole source of crypto prices.
Anything that cannot be obtained is listed as unavailable rather than estimated.
"""

import csv
import io
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from revolut_x_trader.models import utc_now_iso
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.market.macro_context")

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
# series: (description, unit, days after which the latest observation counts as stale)
SERIES: dict[str, tuple[str, str, int]] = {
    "DGS2": ("US 2-year Treasury yield", "%", 7),
    "DGS10": ("US 10-year Treasury yield", "%", 7),
    "DFII10": ("US 10-year real (TIPS) yield", "%", 7),
    "DFF": ("Effective federal funds rate (daily)", "%", 7),
    "FEDFUNDS": ("Effective federal funds rate (monthly average)", "%", 75),
    "DTWEXBGS": ("Fed broad trade-weighted USD index (USD-strength proxy, not DXY)", "index", 12),
    "DEXUSEU": ("EUR/USD reference (USD per EUR; not an execution rate)", "USD", 12),
    "DCOILBRENTEU": ("Brent crude", "USD/barrel", 12),
    "DCOILWTICO": ("WTI crude", "USD/barrel", 12),
    "SP500": ("S&P 500 index", "index", 7),
    "NASDAQCOM": ("Nasdaq Composite index", "index", 7),
    "VIXCLS": ("VIX volatility index", "index", 7),
    "CPIAUCSL": ("US CPI index, all urban consumers", "index", 75),
    "PCEPI": ("US PCE price index", "index", 100),
    "PAYEMS": ("US nonfarm payroll employment", "thousands of persons", 75),
    "UNRATE": ("US unemployment rate", "%", 75),
    "A191RL1Q225SBEA": ("US real GDP growth, annualised", "%", 220),
}
UNAVAILABLE = [
    "gold price (no free keyless series; import a sourced observation)",
    "economic-calendar consensus forecasts",
    "central-bank rate expectations (futures-implied)",
    "spot Bitcoin/Ether ETF flows",
    "on-chain flows",
]


class MacroContextService:
    CACHE_KEY = "macro_context_v2"

    def __init__(self, db: Database, ttl_hours: int = 6, timeout_seconds: float = 8.0):
        self.db = db
        self.ttl = timedelta(hours=ttl_hours)
        self.timeout_seconds = timeout_seconds

    def _fetch_series(self, client: httpx.Client, series_id: str) -> Any:
        start = (datetime.now(timezone.utc) - timedelta(days=500)).strftime("%Y-%m-%d")
        r = client.get(FRED_CSV, params={"id": series_id, "cosd": start})
        r.raise_for_status()
        rows = [row for row in csv.reader(io.StringIO(r.text)) if len(row) == 2][1:]
        points = [(d, float(v)) for d, v in rows if v not in ("", ".")]
        if not points:
            return None
        date, value = points[-1]
        description, unit, max_age_days = SERIES[series_id]
        age = datetime.now(timezone.utc).date() - datetime.fromisoformat(date).date()
        return {
            "description": description,
            "value": value,
            "unit": unit,
            "observation_date": date,
            "retrieved_at": utc_now_iso(),
            "quality_status": "STALE" if age.days > max_age_days else "FRESH",
            "previous_value": points[-2][1] if len(points) > 1 else None,
            "source": f"{FRED_CSV}?id={series_id}",
        }

    def get(self) -> dict[str, Any]:
        cached = self.db.get_ai_cache(self.CACHE_KEY)
        if cached:
            fetched = datetime.fromisoformat(cached["response"]["fetched_at"])
            if datetime.now(timezone.utc) - fetched < self.ttl:
                return dict(cached["response"])
        indicators: dict[str, Any] = {}
        missing = list(UNAVAILABLE)
        try:
            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                for series_id in SERIES:
                    try:
                        point = self._fetch_series(client, series_id)
                    except (httpx.HTTPError, ValueError) as exc:
                        logger.debug("FRED %s unavailable: %s", series_id, exc)
                        point = None
                    if point:
                        indicators[series_id] = point
                    else:
                        missing.append(SERIES[series_id][0])
        except httpx.HTTPError as exc:
            logger.debug("Macro context unavailable: %s", exc)
        context = {"fetched_at": utc_now_iso(), "indicators": indicators, "unavailable": missing}
        if indicators:
            self.db.set_ai_cache(self.CACHE_KEY, "macro_context", context)
        return context
