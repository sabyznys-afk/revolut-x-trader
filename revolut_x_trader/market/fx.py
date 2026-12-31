"""Independent EUR/USD FX rate service with strict timestamping & spread accounting.

GUARANTEES:
- NEVER assumes EUR == USD (1:1).
- NEVER invents or fabricates exchange rates.
- Fetches timestamped EUR/USD from independent sources:
    1. Kraken public `ZEURZUSD` ticker (live bid/ask mid)
    2. Frankfurter ECB reference API (`api.frankfurter.app`)
    3. Official ECB daily XML (`eurofxref-daily.xml`)
- Caches verified rates in SQLite `fx_rates`.
- Returns `available=False` if no fresh verified rate can be obtained so EUR
  performance reporting suspends cleanly rather than producing bogus figures.
"""

import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Optional

import httpx

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import FxRate, utc_now_iso
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.market.fx")


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def fetch_kraken_eur_usd(timeout: float = 6.0) -> Optional[FxRate]:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get("https://api.kraken.com/0/public/Ticker", params={"pair": "EURUSD"})
        if r.status_code != 200:
            return None
        data = r.json()
        if data.get("error"):
            return None
        res = data.get("result", {})
        ticker = res.get("ZEURZUSD") or next(iter(res.values()), None)
        if not ticker:
            return None
        ask = float(ticker["a"][0])
        bid = float(ticker["b"][0])
        mid = (ask + bid) / 2.0
        if mid <= 0.5 or mid >= 2.5:
            return None
        return FxRate(
            pair="EUR/USD",
            rate=round(mid, 6),
            bid=round(bid, 6),
            ask=round(ask, 6),
            source="kraken_zeurzusd",
            fetched_at=utc_now_iso(),
            available=True,
        )
    except Exception as exc:
        logger.debug("Kraken EUR/USD fetch failed: %s", exc)
        return None


def fetch_frankfurter_eur_usd(timeout: float = 6.0) -> Optional[FxRate]:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get("https://api.frankfurter.app/latest", params={"from": "EUR", "to": "USD"})
        if r.status_code != 200:
            return None
        data = r.json()
        rate = float(data.get("rates", {}).get("USD", 0.0))
        if rate <= 0.5 or rate >= 2.5:
            return None
        return FxRate(
            pair="EUR/USD",
            rate=round(rate, 6),
            source="frankfurter_ecb",
            fetched_at=utc_now_iso(),
            available=True,
        )
    except Exception as exc:
        logger.debug("Frankfurter EUR/USD fetch failed: %s", exc)
        return None


def fetch_ecb_xml_eur_usd(timeout: float = 6.0) -> Optional[FxRate]:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml")
        if r.status_code != 200:
            return None
        root = ET.fromstring(r.text)
        for elem in root.iter():
            if elem.attrib.get("currency") == "USD" and elem.attrib.get("rate"):
                rate = float(elem.attrib["rate"])
                if 0.5 < rate < 2.5:
                    return FxRate(
                        pair="EUR/USD",
                        rate=round(rate, 6),
                        source="ecb_official_xml",
                        fetched_at=utc_now_iso(),
                        available=True,
                    )
        return None
    except Exception as exc:
        logger.debug("ECB XML EUR/USD fetch failed: %s", exc)
        return None


def quote_to_eur(
    amount_quote: float,
    quote_currency: str,
    eur_usd_rate: Optional[FxRate],
    fx_spread_bps: float = 15.0,
    direction: str = "TO_EUR",
) -> tuple[Optional[float], float, Optional[float]]:
    """Convert quote-currency amount to EUR.

    Returns (amount_eur, fx_cost_eur, effective_eur_per_usd).
    For EUR-quoted amounts returns exact (amount_quote, 0.0, 1.0).
    For USD-quoted amounts requires a verified `eur_usd_rate.available == True`;
    if unavailable, returns (None, 0.0, None) — NEVER assumes 1:1.
    """
    q = quote_currency.upper().strip()
    if q == "EUR":
        return round(amount_quote, 6), 0.0, 1.0
    if q != "USD":
        return None, 0.0, None
    if eur_usd_rate is None or not eur_usd_rate.available or eur_usd_rate.rate <= 0:
        return None, 0.0, None

    # rate = USD per 1 EUR -> 1 USD = 1 / rate EUR
    mid_eur = amount_quote / eur_usd_rate.rate
    half_spread = (fx_spread_bps / 10000.0) / 2.0
    fx_cost_eur = abs(mid_eur) * half_spread
    if direction == "BUY_USD_COST":
        # Converting EUR -> USD to buy USD-quoted crypto costs slightly more EUR
        net_eur = mid_eur + fx_cost_eur
    else:
        # Converting USD proceeds -> EUR yields slightly less EUR
        net_eur = mid_eur - fx_cost_eur
    return round(net_eur, 6), round(fx_cost_eur, 6), round(1.0 / eur_usd_rate.rate, 6)


def decompose_pnl_eur(
    qty_base: float,
    entry_price_quote: float,
    exit_price_quote: float,
    quote_currency: str,
    entry_eur_usd_rate: float,
    exit_eur_usd_rate: float,
    fee_eur: float = 0.0,
    fx_cost_eur: float = 0.0,
) -> dict[str, float]:
    """Decompose total EUR PnL into pure crypto price PnL vs FX movement PnL.

    Identity:
        gross_total_eur = exit_eur - entry_eur
                        = ((exit_q - entry_q) * qty / exit_fx)   [crypto_pnl_eur]
                        + (entry_q * qty * (1/exit_fx - 1/entry_fx)) [fx_pnl_eur]
    Net PnL subtracts trading fees and FX conversion costs.
    """
    q = quote_currency.upper().strip()
    if q == "EUR":
        crypto_pnl = (exit_price_quote - entry_price_quote) * qty_base
        net = crypto_pnl - fee_eur
        return {
            "crypto_pnl_eur": round(crypto_pnl, 4),
            "fx_pnl_eur": 0.0,
            "gross_pnl_eur": round(crypto_pnl, 4),
            "net_pnl_eur": round(net, 4),
        }

    entry_notional_q = entry_price_quote * qty_base
    exit_notional_q = exit_price_quote * qty_base
    entry_eur = entry_notional_q / entry_eur_usd_rate
    exit_eur = exit_notional_q / exit_eur_usd_rate
    gross_total = exit_eur - entry_eur
    crypto_pnl = (exit_notional_q - entry_notional_q) / exit_eur_usd_rate
    fx_pnl = entry_notional_q * ((1.0 / exit_eur_usd_rate) - (1.0 / entry_eur_usd_rate))
    net = gross_total - fee_eur - fx_cost_eur
    return {
        "crypto_pnl_eur": round(crypto_pnl, 4),
        "fx_pnl_eur": round(fx_pnl, 4),
        "gross_pnl_eur": round(gross_total, 4),
        "net_pnl_eur": round(net, 4),
    }


class FxRateService:
    def __init__(self, config: AppConfig, db: Database, allow_network: bool = True):
        self.config = config
        self.db = db
        self.allow_network = allow_network

    def get_eur_usd_rate(self, force_refresh: bool = False) -> FxRate:
        fx_cfg = self.config.dual_paper.fx
        cached = self.db.get_latest_fx_rate("EUR/USD")
        now = datetime.now(timezone.utc)

        if cached and cached.available and not force_refresh:
            try:
                age = (now - _parse_iso(cached.fetched_at)).total_seconds()
                if age <= fx_cfg.cache_ttl_seconds:
                    return cached
            except Exception:
                pass

        if self.allow_network:
            for fetcher in (fetch_kraken_eur_usd, fetch_frankfurter_eur_usd, fetch_ecb_xml_eur_usd):
                rate = fetcher(timeout=fx_cfg.request_timeout_seconds)
                if rate and rate.available:
                    self.db.save_fx_rate(rate)
                    return rate

        # Use recent cached verified rate ONLY if within max_rate_age_seconds
        if cached and cached.available:
            try:
                age = (now - _parse_iso(cached.fetched_at)).total_seconds()
                if age <= fx_cfg.max_rate_age_seconds:
                    return cached
            except Exception:
                pass

        # Never invent a rate and never assume 1:1
        return FxRate(
            pair="EUR/USD",
            rate=0.0,
            source="unavailable",
            fetched_at=utc_now_iso(),
            available=False,
        )
