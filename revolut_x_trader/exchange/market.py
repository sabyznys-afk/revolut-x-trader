"""Public market data of Revolut X. Needs no account."""

from __future__ import annotations

import threading
from decimal import Decimal
from typing import Any, Optional

from revolut_x_trader.exchange.client import RevolutXClient, normalize_symbol, number, section
from revolut_x_trader.trading.types import Book, Candle, ExchangeUnavailable, Level, PairRules, Ticker

REGION = "EEA"  # without it, pairs and tickers of the separate UK market are mixed in
RULES_MAX_AGE_MS = 10 * 60_000
PRICE_MAX_AGE_MS = 10_000
CANDLES_PER_CALL = 1_000
INTERVALS = (1, 5, 15, 30, 60, 240, 1440, 2880, 5760, 10080, 20160, 40320)
DEPTH = 50


class UnusablePrices(ExchangeUnavailable):
    """The exchange answered, but the prices are stale, missing or crossed."""


class RevolutXMarketData:
    def __init__(self, client: RevolutXClient):
        self._client = client
        self._rules: dict[str, PairRules] = {}
        self._rules_ms: Optional[int] = None
        self._lock = threading.Lock()

    def rules(self, symbol: str) -> PairRules:
        name = normalize_symbol(symbol)
        with self._lock:
            now = self._client.now_ms()
            if self._rules_ms is None or not 0 <= now - self._rules_ms < RULES_MAX_AGE_MS:
                answer = self._client.get_public("/1.0/public/configuration/pairs", {"region": REGION})
                if not isinstance(answer, dict) or not answer:
                    raise ExchangeUnavailable("the exchange sent no trading pairs")
                self._rules = {r.symbol: r for r in map(_pair_rules, answer.values())}
                self._rules_ms = now
            if name not in self._rules:
                raise ExchangeUnavailable(f"{name} is not traded on the exchange")
            return self._rules[name]

    def book(self, symbol: str) -> Book:
        name = normalize_symbol(symbol)
        answer = self._client.get_public(f"/2.0/public/order-book/{name}", {"limit": DEPTH, "region": REGION})
        data = section(answer, "data", dict)
        bids, asks = _levels(section(data, "bids", list)), _levels(section(data, "asks", list))
        book = Book(
            symbol=name,
            bids=tuple(sorted(bids, key=lambda x: x.price, reverse=True)),
            asks=tuple(sorted(asks, key=lambda x: x.price)),
            time_ms=self._fresh_time(name, answer),
        )
        if not book.valid:
            raise UnusablePrices(f"{name}: the order book is {'crossed' if bids and asks else 'empty on one side'}")
        return book

    def ticker(self, symbol: str) -> Ticker:
        name = normalize_symbol(symbol)
        answer = self._client.get_public("/1.0/public/tickers", {"symbols": name, "region": REGION})
        rows = [x for x in section(answer, "data", list) if normalize_symbol(section(x, "symbol", str)) == name]
        if len(rows) != 1:
            raise UnusablePrices(f"{name}: {len(rows)} tickers instead of one")
        row = rows[0]
        ticker = Ticker(
            symbol=name, bid=number(row, "bid"), ask=number(row, "ask"), last=number(row, "last_price"),
            index=number(row, "index_price") if row.get("index_price") is not None else None,
            volume_24h_quote=number(row, "quote_volume_24h"), time_ms=self._fresh_time(name, answer),
        )
        if not (0 < ticker.bid < ticker.ask and ticker.last > 0):
            raise UnusablePrices(f"{name}: the ticker has no usable bid and ask")
        return ticker

    def candles(self, symbol: str, minutes: int, since_ms: int, until_ms: int) -> list[Candle]:
        """Finished candles that start at or after `since_ms` and end at or before `until_ms`, oldest first.

        The exchange also sends the candle still being formed. It is left out: its values are not final.
        """
        name = normalize_symbol(symbol)
        if minutes not in INTERVALS:
            raise ValueError(f"the exchange has no candles of {minutes} minutes")
        step = minutes * 60_000
        found: dict[int, Candle] = {}
        start = since_ms
        while start + step <= until_ms:
            last = min(start + (CANDLES_PER_CALL - 1) * step, until_ms)  # `until` is inclusive
            answer = self._client.get_public(
                f"/1.0/public/candles/{name}", {"interval": minutes, "since": start, "until": last, "region": REGION}
            )
            finished = min(until_ms, section(section(answer, "metadata", dict), "timestamp", int))
            for row in section(answer, "data", list):
                candle = _candle(row)
                if since_ms <= candle.start_ms and candle.start_ms + step <= finished:
                    found[candle.start_ms] = candle
            start = last + 1
        return [found[x] for x in sorted(found)]

    def _fresh_time(self, name: str, answer: Any) -> int:
        time_ms: int = section(section(answer, "metadata", dict), "timestamp", int)
        age = self._client.now_ms() - time_ms
        if abs(age) > PRICE_MAX_AGE_MS:
            raise UnusablePrices(f"{name}: prices are {age} ms old by this computer's clock")
        return time_ms


def _pair_rules(row: Any) -> PairRules:
    base, quote = section(row, "base", str), section(row, "quote", str)
    rules = PairRules(
        symbol=normalize_symbol(f"{base}-{quote}"), base=base, quote=quote,
        base_step=number(row, "base_step"), price_step=number(row, "quote_step"),
        min_base=number(row, "min_order_size"), max_base=number(row, "max_order_size"), min_quote=number(row, "min_order_size_quote"),
        # Sent by the exchange, but not in its specification.
        max_quote=number(row, "max_order_size_quote") if "max_order_size_quote" in row else Decimal("Infinity"),
        active=row.get("status") == "active",
    )
    if rules.base_step <= 0 or rules.price_step <= 0:
        raise ExchangeUnavailable(f"{rules.symbol}: the exchange sent a step of zero")
    return rules


def _levels(rows: list[Any]) -> list[Level]:
    levels = [Level(number(x, "price"), number(x, "quantity")) for x in rows if isinstance(x, dict)]
    if len(levels) != len(rows) or any(x.price <= 0 or x.quantity < 0 for x in levels):
        raise UnusablePrices("the order book contains an impossible level")
    return [x for x in levels if x.quantity > 0]


def _candle(row: Any) -> Candle:
    start = section(row, "start", int)
    candle = Candle(start, *(number(row, x) for x in ("open", "high", "low", "close", "volume")))
    if not (0 < candle.low <= min(candle.open, candle.close) and max(candle.open, candle.close) <= candle.high and candle.volume >= 0):
        raise UnusablePrices(f"the candle at {start} contradicts itself")
    return candle
