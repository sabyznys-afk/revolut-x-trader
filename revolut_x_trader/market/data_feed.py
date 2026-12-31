import logging
from datetime import datetime, timezone
from typing import Optional

import httpx

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import Candle, MarketSnapshot
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.market.data_feed")

# Strictly read-only public OHLCV history mapping for technical indicator warm-up (EMA/RSI/MACD/ATR).
# NEVER used for order execution — Revolut X browser UI is the sole trading interface.
_KRAKEN_PAIR_MAP = {
    "BTC-EUR": "XBTEUR",
    "ETH-EUR": "ETHEUR",
    "SOL-EUR": "SOLEUR",
    "XRP-EUR": "XRPEUR",
    "BTC-USD": "XBTUSD",
    "ETH-USD": "ETHUSD",
    "SOL-USD": "SOLUSD",
    "XRP-USD": "XRPUSD",
}


class MarketDataFeed:
    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db

    def get_latest_browser_snapshot(self, pair: str) -> Optional[MarketSnapshot]:
        return self.db.get_latest_snapshot(pair)

    def fetch_public_ohlcv_warmup(self, pair: str) -> list[Candle]:
        """Fetch read-only historical candles to warm up EMA/RSI/MACD/ATR when cache is stale."""
        pair_u = pair.upper()
        cached = self.db.get_candles(
            pair_u,
            interval_minutes=self.config.market.candle_interval_minutes,
            limit=self.config.market.candle_history_limit,
        )
        now_ts = int(datetime.now(timezone.utc).timestamp())
        if cached and (now_ts - cached[-1].timestamp) < self.config.market.candle_cache_ttl_seconds:
            return cached

        if not self.config.market.allow_public_ohlcv_warmup:
            return cached

        kraken_pair = _KRAKEN_PAIR_MAP.get(pair_u)
        if not kraken_pair:
            return cached

        try:
            with httpx.Client(timeout=8.0) as client:
                r = client.get(
                    "https://api.kraken.com/0/public/OHLC",
                    params={
                        "pair": kraken_pair,
                        "interval": self.config.market.candle_interval_minutes,
                    },
                )
            if r.status_code != 200:
                return cached
            body = r.json()
            if body.get("error"):
                return cached
            result = body.get("result", {})
            rows = next((v for k, v in result.items() if k != "last" and isinstance(v, list)), [])
            candles: list[Candle] = []
            for row in rows[-self.config.market.candle_history_limit:]:
                candles.append(
                    Candle(
                        pair=pair_u,
                        interval_minutes=self.config.market.candle_interval_minutes,
                        timestamp=int(row[0]),
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        volume=float(row[6]),
                        source="public_ohlcv_warmup_kraken",
                    )
                )
            if candles:
                self.db.save_candles(candles)
                return candles
        except Exception as exc:
            logger.debug("Public OHLCV warm-up skipped for %s: %s", pair_u, exc)
        return cached
