"""A simulated exchange account on real Revolut X prices. It behaves like the live broker, including its refusals.

Takers pay the fee and get only what the real order book shows at that moment. A resting order is filled only when the market
has traded through to its price, never for merely touching it. Nothing here can reach the exchange's order functions.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Callable, Optional

from revolut_x_trader.trading.store import open_database
from revolut_x_trader.trading.types import (
    BPS, Balance, Book, BrokerError, Fill, MarketData, Mode, OrderIntent, OrderKind, OrderRejected, OrderState, OrderUpdate, OutcomeUnknown, Side,
)

ZERO = Decimal(0)
SCHEMA = (
    "CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE orders (
        venue_order_id TEXT PRIMARY KEY, client_order_id TEXT NOT NULL UNIQUE, symbol TEXT NOT NULL, side TEXT NOT NULL, kind TEXT NOT NULL,
        quantity TEXT NOT NULL, price TEXT, state TEXT NOT NULL, filled TEXT NOT NULL, paid TEXT NOT NULL, triggered INTEGER NOT NULL,
        created_ms INTEGER NOT NULL, checked_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL)""",
    """CREATE TABLE fills (
        fill_id TEXT PRIMARY KEY, venue_order_id TEXT NOT NULL REFERENCES orders, price TEXT NOT NULL, quantity TEXT NOT NULL,
        fee TEXT NOT NULL, time_ms INTEGER NOT NULL, maker INTEGER NOT NULL)""",
)
log = logging.getLogger(__name__)


class PaperBroker:
    def __init__(self, path: Path, account: str, market: MarketData, start_cash: Decimal, currency: str = "EUR", fee_bps: Decimal = Decimal(9),
                 clock: Callable[[], float] = time.time):
        """`start_cash` counts only when the account is created. An existing account keeps its money and its history."""
        self._market, self._currency, self._fee, self._clock, self._lock = market, currency, fee_bps / BPS, clock, threading.RLock()
        self._db = open_database(path, Mode.PAPER, account, "paper exchange", SCHEMA)
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO settings VALUES ('start_cash', ?)", (str(start_cash),))
            self._db.execute("INSERT OR IGNORE INTO settings VALUES ('currency', ?)", (currency,))
            stored = {r["key"]: r["value"] for r in self._db.execute("SELECT * FROM settings")}
        if stored["currency"] != currency:
            raise ValueError(f"this paper account is in {stored['currency']}")
        self.start_cash = Decimal(stored["start_cash"])

    @property
    def mode(self) -> Mode:
        return Mode.PAPER

    def close(self) -> None:
        self._db.close()

    def _now(self) -> int:
        return int(self._clock() * 1000)

    def balances(self) -> dict[str, Balance]:
        with self._lock:
            total = {self._currency: self.start_cash}
            for r in self._db.execute("SELECT f.*, o.symbol, o.side FROM fills f JOIN orders o USING (venue_order_id)"):
                sign, base = (1 if r["side"] == "buy" else -1), r["symbol"].split("-")[0]
                quantity = Decimal(r["quantity"])
                total[base] = total.get(base, ZERO) + sign * quantity
                total[self._currency] -= sign * quantity * Decimal(r["price"]) + Decimal(r["fee"])
            held: dict[str, Decimal] = {}
            for r in self._resting():
                left = Decimal(r["quantity"]) - Decimal(r["filled"])
                currency = self._currency if r["side"] == "buy" else r["symbol"].split("-")[0]
                held[currency] = held.get(currency, ZERO) + (left * Decimal(r["price"]) * (1 + self._fee) if r["side"] == "buy" else left)
            return {c: Balance(c, v - held.get(c, ZERO), held.get(c, ZERO)) for c, v in total.items()}

    def _resting(self) -> list[sqlite3.Row]:
        return self._db.execute("SELECT * FROM orders WHERE state IN ('new', 'partially_filled') ORDER BY rowid").fetchall()

    def place(self, order: OrderIntent) -> OrderUpdate:
        rules, now = self._market.rules(order.symbol), self._now()
        price = order.trigger_price if order.kind is OrderKind.STOP else order.limit_price
        if not rules.active or rules.quote != self._currency:
            raise OrderRejected(f"{order.symbol} cannot be traded in this account")
        if order.quantity != rules.quantity(order.quantity) or not rules.min_base <= order.quantity <= rules.max_base:
            raise OrderRejected("the quantity breaks the rules of the pair")
        if (order.kind is OrderKind.MARKET) != (price is None) or (price is not None and (price <= 0 or price != rules.price(price, order.side))):
            raise OrderRejected("the price breaks the rules of the pair")
        if order.kind is OrderKind.STOP and order.side is not Side.SELL:
            raise OrderRejected("a stop order only protects a position, so it must sell")
        book = self._market.book(order.symbol)
        if order.quantity * (price or book.mid) < rules.min_quote:
            raise OrderRejected("the order is too small")
        with self._lock:
            if self._db.execute("SELECT 1 FROM orders WHERE client_order_id = ?", (order.client_order_id,)).fetchone():
                raise OutcomeUnknown("an order with this id has already been placed")
            free = self.balances().get(rules.base if order.side is Side.SELL else self._currency, Balance("", ZERO, ZERO)).available
            estimate = book.sweep(order.side, order.quantity)[1]
            need = order.quantity if order.side is Side.SELL else order.quantity * (price or estimate) * (1 + self._fee)
            if need > free:
                raise OrderRejected("insufficient balance")
            venue_id = str(uuid.uuid4())
            taker = order.kind is OrderKind.MARKET or (order.kind is OrderKind.LIMIT and book.sweep(order.side, order.quantity, price)[0] > 0)
            state = OrderState.REJECTED if taker and order.post_only else OrderState.NEW
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self._db.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, '0', '0', 0, ?, ?, ?)", (
                    venue_id, order.client_order_id, order.symbol, order.side.value, order.kind.value, str(order.quantity),
                    None if price is None else str(price), state.value, now, now, now))
                if taker and state is OrderState.NEW:
                    self._take(venue_id, book, price, now)
                if state is OrderState.NEW and (order.kind is OrderKind.MARKET or order.immediate_or_cancel):
                    self._end(venue_id, now)
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            return self.order(venue_id)

    def _row(self, venue_id: str) -> sqlite3.Row:
        row = self._db.execute("SELECT * FROM orders WHERE venue_order_id = ?", (venue_id,)).fetchone()
        if row is None:
            raise BrokerError("there is no such order")
        found: sqlite3.Row = row
        return found

    def _take(self, venue_id: str, book: Book, limit: Optional[Decimal], now: int) -> None:
        """Takes what the book shows, as a taker."""
        row = self._row(venue_id)
        side = Side(row["side"])
        quantity, average = book.sweep(side, Decimal(row["quantity"]) - Decimal(row["filled"]), limit)
        if quantity > 0:
            self._fill(row, average, quantity, average * quantity * self._fee, now, maker=False)

    def _fill(self, row: sqlite3.Row, price: Decimal, quantity: Decimal, fee: Decimal, now: int, maker: bool) -> None:
        filled = Decimal(row["filled"]) + quantity
        state = OrderState.FILLED if filled >= Decimal(row["quantity"]) else OrderState.PARTIALLY_FILLED
        self._db.execute("INSERT INTO fills VALUES (?, ?, ?, ?, ?, ?, ?)", (str(uuid.uuid4()), row["venue_order_id"], str(price), str(quantity), str(fee), now, maker))
        self._db.execute("UPDATE orders SET filled = ?, paid = ?, state = ?, updated_ms = ? WHERE venue_order_id = ?",
                         (str(filled), str(Decimal(row["paid"]) + price * quantity), state.value, now, row["venue_order_id"]))

    def _end(self, venue_id: str, now: int) -> None:
        self._db.execute("UPDATE orders SET state = 'cancelled', updated_ms = ? WHERE venue_order_id = ? AND state IN ('new', 'partially_filled')", (now, venue_id))

    def advance(self) -> None:
        """Lets resting orders meet the market. The runner calls it once per cycle."""
        for row in self._resting():
            symbol, side, price, left = row["symbol"], Side(row["side"]), Decimal(row["price"]), Decimal(row["quantity"]) - Decimal(row["filled"])
            try:
                book, now = self._market.book(symbol), self._now()
                fired = bool(row["triggered"])
                checked = row["checked_ms"]
                if row["kind"] == OrderKind.STOP.value and not fired:
                    # Minutes that began after the order was placed, so that a low from before it does not count.
                    first = -(-checked // 60_000) * 60_000
                    candles = self._market.candles(symbol, 1, first, now)
                    checked = candles[-1].start_ms + 60_000 if candles else checked
                    fired = book.bids[0].price <= price or any(c.low <= price for c in candles)
            except BrokerError as error:
                log.warning("paper order in %s waits for prices: %s", symbol, error)
                continue
            with self._lock:
                self._db.execute("BEGIN IMMEDIATE")
                try:
                    if self._row(row["venue_order_id"])["state"] == row["state"]:
                        self._db.execute("UPDATE orders SET triggered = ?, checked_ms = ? WHERE venue_order_id = ?", (fired, checked, row["venue_order_id"]))
                        if row["kind"] == OrderKind.STOP.value:
                            if fired:
                                quantity, average = book.sweep(side, left)
                                worst = min(average, price)  # the market may have recovered since; the stop would not have waited for that
                                if quantity > 0:
                                    self._fill(row, worst, quantity, worst * quantity * self._fee, now, maker=False)
                        else:
                            quantity = book.sweep(side, left, price)[0]
                            if quantity > 0:
                                self._fill(row, price, quantity, ZERO, now, maker=True)
                    self._db.execute("COMMIT")
                except BaseException:
                    self._db.execute("ROLLBACK")
                    raise

    def cancel(self, venue_order_id: str) -> None:
        with self._lock:
            self._row(venue_order_id)
            self._end(venue_order_id, self._now())

    def _update(self, r: sqlite3.Row) -> OrderUpdate:
        filled = Decimal(r["filled"])
        return OrderUpdate(r["client_order_id"], r["venue_order_id"], r["symbol"], Side(r["side"]), OrderState(r["state"]), Decimal(r["quantity"]), filled,
                           Decimal(r["paid"]) / filled if filled else None, r["updated_ms"], "would have taken liquidity" if r["state"] == "rejected" else "")

    def order(self, venue_order_id: str) -> OrderUpdate:
        with self._lock:
            return self._update(self._row(venue_order_id))

    def find(self, client_order_id: str, symbol: str, since_ms: int) -> Optional[OrderUpdate]:
        with self._lock:
            row = self._db.execute("SELECT * FROM orders WHERE client_order_id = ?", (client_order_id,)).fetchone()
            return self._update(row) if row else None

    def open_orders(self) -> list[OrderUpdate]:
        with self._lock:
            return [self._update(r) for r in self._resting()]

    def fills(self, venue_order_id: str) -> list[Fill]:
        with self._lock:
            o = self._row(venue_order_id)
            return [Fill(r["fill_id"], o["client_order_id"], venue_order_id, o["symbol"], Side(o["side"]), Decimal(r["price"]), Decimal(r["quantity"]),
                         Decimal(r["fee"]), self._currency, r["time_ms"], bool(r["maker"]))
                    for r in self._db.execute("SELECT * FROM fills WHERE venue_order_id = ? ORDER BY time_ms, rowid", (venue_order_id,))]
