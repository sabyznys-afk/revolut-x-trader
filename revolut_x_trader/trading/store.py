"""The books of one trading account: orders, fills, decisions, equity, in one SQLite file per mode.

Positions and results are never stored. They are recomputed from the fills, so they cannot drift away from them.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from revolut_x_trader.trading.types import Fill, Mode, OrderIntent, OrderKind, OrderState, Side

ZERO = Decimal(0)
VERSION = "1"


class WrongDatabase(ValueError):
    """The file belongs to another mode, account or purpose."""


def text(value: Optional[Decimal]) -> Optional[str]:
    return None if value is None else format(value, "f")


def number(value: Optional[str]) -> Optional[Decimal]:
    return None if value is None else Decimal(value)


def open_database(path: Path, mode: Mode, account: str, role: str, schema: Sequence[str], readonly: bool = False) -> sqlite3.Connection:
    """Opens a file that is stamped with its owner, or creates and stamps it."""
    if readonly and not path.exists():
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=10, isolation_level=None, check_same_thread=False)
    db.row_factory = sqlite3.Row
    wanted = {"mode": mode.value, "account": account, "role": role, "version": VERSION}
    try:
        db.execute("PRAGMA foreign_keys=ON")
        if not readonly:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                db.execute("CREATE TABLE stamp (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                db.executemany("INSERT INTO stamp VALUES (?, ?)", wanted.items())
                for statement in schema:
                    db.execute(statement)
            db.execute("COMMIT")
        try:
            found = {r["key"]: r["value"] for r in db.execute("SELECT key, value FROM stamp")}
        except sqlite3.DatabaseError as error:
            raise WrongDatabase(f"{path} is not a trading database") from error
        if found != wanted:
            raise WrongDatabase(f"{path} belongs to {found}, not to {wanted}")
        if readonly:
            db.execute("PRAGMA query_only=ON")
        else:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
    except BaseException:
        db.close()
        raise
    return db


SCHEMA = (
    """CREATE TABLE orders (
        client_order_id TEXT PRIMARY KEY, venue_order_id TEXT UNIQUE, symbol TEXT NOT NULL, side TEXT NOT NULL, kind TEXT NOT NULL,
        quantity TEXT NOT NULL, limit_price TEXT, trigger_price TEXT, stop_price TEXT, post_only INTEGER NOT NULL,
        immediate_or_cancel INTEGER NOT NULL, strategy TEXT NOT NULL, reason TEXT NOT NULL, created_ms INTEGER NOT NULL,
        min_quantity TEXT NOT NULL, state TEXT NOT NULL, filled TEXT NOT NULL DEFAULT '0', average_price TEXT,
        reject_reason TEXT NOT NULL DEFAULT '', sent_ms INTEGER, updated_ms INTEGER NOT NULL, settled INTEGER NOT NULL DEFAULT 0)""",
    "CREATE INDEX orders_symbol ON orders (symbol)",
    "CREATE INDEX orders_settled ON orders (settled)",
    """CREATE TABLE order_events (
        id INTEGER PRIMARY KEY, client_order_id TEXT NOT NULL REFERENCES orders, time_ms INTEGER NOT NULL, event TEXT NOT NULL,
        from_state TEXT NOT NULL, to_state TEXT NOT NULL, detail TEXT NOT NULL)""",
    "CREATE INDEX order_events_order ON order_events (client_order_id)",
    "CREATE TRIGGER order_events_fixed BEFORE UPDATE ON order_events BEGIN SELECT RAISE(ABORT, 'events are append only'); END",
    "CREATE TRIGGER order_events_kept BEFORE DELETE ON order_events BEGIN SELECT RAISE(ABORT, 'events are append only'); END",
    # Buyer and seller of one trade share its id, so the order is part of the key.
    """CREATE TABLE fills (
        fill_id TEXT NOT NULL, client_order_id TEXT NOT NULL REFERENCES orders, venue_order_id TEXT NOT NULL, symbol TEXT NOT NULL,
        side TEXT NOT NULL, price TEXT NOT NULL, quantity TEXT NOT NULL, fee TEXT NOT NULL, fee_currency TEXT NOT NULL,
        time_ms INTEGER NOT NULL, maker INTEGER, UNIQUE (client_order_id, fill_id))""",
    "CREATE INDEX fills_symbol ON fills (symbol)",
    "CREATE TRIGGER fills_kept BEFORE DELETE ON fills BEGIN SELECT RAISE(ABORT, 'fills are never deleted'); END",
    """CREATE TABLE decisions (
        id INTEGER PRIMARY KEY, time_ms INTEGER NOT NULL, strategy TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
        kind TEXT NOT NULL, wanted TEXT NOT NULL, approved TEXT NOT NULL, accepted INTEGER NOT NULL, reason TEXT NOT NULL,
        refusals TEXT NOT NULL, checks TEXT NOT NULL, client_order_id TEXT NOT NULL)""",
    """CREATE TABLE equity (
        time_ms INTEGER PRIMARY KEY, currency TEXT NOT NULL, cash TEXT NOT NULL, invested TEXT NOT NULL, equity TEXT NOT NULL)""",
    """CREATE TABLE issues (
        id INTEGER PRIMARY KEY, kind TEXT NOT NULL, subject TEXT NOT NULL, detail TEXT NOT NULL, opened_ms INTEGER NOT NULL,
        resolved_ms INTEGER, resolution TEXT NOT NULL DEFAULT '')""",
    "CREATE UNIQUE INDEX issues_open ON issues (kind, subject) WHERE resolved_ms IS NULL",
    "CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
)


@dataclass(frozen=True)
class StoredOrder:
    intent: OrderIntent
    venue_order_id: Optional[str]
    state: OrderState
    filled: Decimal  # cumulative, as reported by the exchange
    average_price: Optional[Decimal]
    reject_reason: str
    min_quantity: Decimal  # smallest quantity the exchange would have accepted; less than this is dust
    sent_ms: Optional[int]
    updated_ms: int
    settled: bool  # final, and every fill the exchange reported is in the books

    @property
    def id(self) -> str:
        return self.intent.client_order_id

    @property
    def remaining(self) -> Decimal:
        return max(self.intent.quantity - self.filled, ZERO)


@dataclass(frozen=True)
class OrderEvent:
    id: int
    client_order_id: str
    time_ms: int
    event: str
    from_state: str
    to_state: str
    detail: str


@dataclass(frozen=True)
class Decision:
    id: int
    time_ms: int
    strategy: str
    symbol: str
    side: str
    kind: str
    wanted: Decimal
    approved: Decimal
    accepted: bool
    reason: str
    refusals: list[str]
    checks: dict[str, str]
    client_order_id: str


@dataclass(frozen=True)
class EquityPoint:
    time_ms: int
    currency: str
    cash: Decimal
    invested: Decimal
    equity: Decimal


@dataclass(frozen=True)
class Issue:
    """Something that keeps new positions from being opened until it is resolved."""

    id: int
    kind: str
    subject: str
    detail: str
    opened_ms: int
    resolved_ms: Optional[int]
    resolution: str


@dataclass(frozen=True)
class Holding:
    """What the bot itself bought and still has. Cost includes the fees paid to get it."""

    symbol: str
    quantity: Decimal
    cost: Decimal
    cash_flow: Decimal  # quote currency received minus paid, over the whole history, fees included
    realised: Decimal  # result of the parts already sold of the trade that is still open
    opened_ms: int  # 0 while no trade is open; what remains then is dust
    entries: tuple[str, ...]  # buy orders of the open trade

    @property
    def average_price(self) -> Decimal:
        return self.cost / self.quantity if self.quantity else ZERO


@dataclass(frozen=True)
class ClosedTrade:
    symbol: str
    strategy: str
    opened_ms: int
    closed_ms: int
    quantity: Decimal
    entry_price: Decimal  # averages of the traded prices, without fees
    exit_price: Decimal
    fees: Decimal  # quote currency; fees taken in coins are valued at the price of their fill
    result: Decimal  # after all fees
    reason: str  # of the order that closed it

    @property
    def result_pct(self) -> Decimal:
        paid = self.quantity * self.entry_price
        return self.result / paid * 100 if paid else ZERO


@dataclass(frozen=True)
class Position:
    symbol: str
    strategy: str
    quantity: Decimal
    average_price: Decimal  # fees included
    market_price: Optional[Decimal]
    value: Optional[Decimal]
    unrealised: Optional[Decimal]  # before the fee of a future sale
    realised: Decimal
    stop_price: Optional[Decimal]
    protected: Decimal  # quantity covered by a stop that the exchange confirmed
    opened_ms: int


@dataclass
class _Trade:
    strategy: str
    opened_ms: int
    entries: list[str]
    bought: Decimal = ZERO
    spent: Decimal = ZERO
    sold: Decimal = ZERO
    received: Decimal = ZERO
    fees: Decimal = ZERO
    result: Decimal = ZERO


class Store:
    def __init__(self, path: Path | str, mode: Mode, account: str, readonly: bool = False):
        self.path, self.mode, self.account = Path(path), mode, account
        self._lock = threading.RLock()
        self._depth = 0
        self._cache: dict[str, tuple[tuple[int, int], Holding, list[ClosedTrade]]] = {}
        self._db = open_database(self.path, mode, account, "books", SCHEMA, readonly)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """All or nothing. An inner transaction is part of the outer one."""
        with self._lock:
            if self._depth == 0:
                self._db.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth -= 1
                if self._depth == 0:
                    self._db.execute("ROLLBACK")
                raise
            self._depth -= 1
            if self._depth == 0:
                self._db.execute("COMMIT")

    def _rows(self, sql: str, *values: Any) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    # ---- orders -----------------------------------------------------------------------------------------------------

    def add_order(self, intent: OrderIntent, min_quantity: Decimal, now_ms: int) -> None:
        """Fails if the id exists already: one decision is one order."""
        with self.transaction():
            self._db.execute(
                "INSERT INTO orders (client_order_id, symbol, side, kind, quantity, limit_price, trigger_price, stop_price, post_only,"
                " immediate_or_cancel, strategy, reason, created_ms, min_quantity, state, updated_ms)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (intent.client_order_id, intent.symbol, intent.side.value, intent.kind.value, text(intent.quantity),
                 text(intent.limit_price), text(intent.trigger_price), text(intent.stop_price), intent.post_only,
                 intent.immediate_or_cancel, intent.strategy, intent.reason, intent.created_ms, text(min_quantity),
                 OrderState.CREATED.value, now_ms),
            )
            self._event(intent.client_order_id, now_ms, "created", "", OrderState.CREATED.value, intent.reason)

    def update_order(self, client_order_id: str, now_ms: int, event: str, detail: str = "", **changes: Any) -> None:
        """Stores new values and the event that explains them in one step. Which changes are allowed is up to the caller."""
        with self.transaction():
            before = self._rows("SELECT state FROM orders WHERE client_order_id = ?", client_order_id)[0]["state"]
            values = {k: text(v) if isinstance(v, Decimal) else v.value if isinstance(v, OrderState) else v for k, v in changes.items()}
            values["updated_ms"] = now_ms
            columns = ", ".join(f"{k} = ?" for k in values)
            self._db.execute(f"UPDATE orders SET {columns} WHERE client_order_id = ?", (*values.values(), client_order_id))
            self._event(client_order_id, now_ms, event, before, str(values.get("state", before)), detail)

    def _event(self, client_order_id: str, now_ms: int, event: str, before: str, after: str, detail: str) -> None:
        self._db.execute(
            "INSERT INTO order_events (client_order_id, time_ms, event, from_state, to_state, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (client_order_id, now_ms, event, before, after, detail),
        )

    def _orders(self, where: str, *values: Any) -> list[StoredOrder]:
        return [
            StoredOrder(
                OrderIntent(
                    client_order_id=r["client_order_id"], symbol=r["symbol"], side=Side(r["side"]), kind=OrderKind(r["kind"]),
                    quantity=Decimal(r["quantity"]), strategy=r["strategy"], reason=r["reason"], created_ms=r["created_ms"],
                    limit_price=number(r["limit_price"]), trigger_price=number(r["trigger_price"]), post_only=bool(r["post_only"]),
                    immediate_or_cancel=bool(r["immediate_or_cancel"]), stop_price=number(r["stop_price"]),
                ),
                r["venue_order_id"], OrderState(r["state"]), Decimal(r["filled"]), number(r["average_price"]), r["reject_reason"],
                Decimal(r["min_quantity"]), r["sent_ms"], r["updated_ms"], bool(r["settled"]),
            )
            for r in self._rows(f"SELECT * FROM orders WHERE {where}", *values)
        ]

    def order(self, client_order_id: str) -> Optional[StoredOrder]:
        return next(iter(self._orders("client_order_id = ?", client_order_id)), None)

    def unsettled(self, symbol: Optional[str] = None) -> list[StoredOrder]:
        """Every order that may still change or whose fills are not all in the books, oldest first."""
        if symbol is None:
            return self._orders("settled = 0 ORDER BY rowid")
        return self._orders("settled = 0 AND symbol = ? ORDER BY rowid", symbol)

    def open_orders(self) -> list[StoredOrder]:
        return [o for o in self.unsettled() if not o.state.final]

    def orders(self, symbol: Optional[str] = None, since_ms: int = 0, limit: int = 200) -> list[StoredOrder]:
        """Newest first."""
        if symbol is None:
            return self._orders("updated_ms >= ? ORDER BY rowid DESC LIMIT ?", since_ms, limit)
        return self._orders("symbol = ? AND updated_ms >= ? ORDER BY rowid DESC LIMIT ?", symbol, since_ms, limit)

    def symbols(self) -> list[str]:
        return [r["symbol"] for r in self._rows("SELECT DISTINCT symbol FROM orders ORDER BY symbol")]

    def count_sent(self, since_ms: int) -> int:
        return int(self._rows("SELECT COUNT(*) AS n FROM orders WHERE sent_ms >= ?", since_ms)[0]["n"])

    def count_stops(self, symbol: str) -> int:
        return int(self._rows("SELECT COUNT(*) AS n FROM orders WHERE symbol = ? AND kind = 'stop'", symbol)[0]["n"])

    def events(self, client_order_id: Optional[str] = None, limit: int = 200) -> list[OrderEvent]:
        """Newest first."""
        where, values = ("WHERE client_order_id = ?", [client_order_id]) if client_order_id else ("", [])
        return [OrderEvent(*r) for r in self._rows(
            "SELECT id, client_order_id, time_ms, event, from_state, to_state, detail FROM order_events"
            f" {where} ORDER BY id DESC LIMIT ?", *values, limit)]

    # ---- fills ------------------------------------------------------------------------------------------------------

    def add_fill(self, fill: Fill, now_ms: int) -> bool:
        """True if it is new. A known fill only ever gets its fee corrected, because an exchange may report that later."""
        with self.transaction():
            known = self._rows("SELECT price, quantity, fee, fee_currency FROM fills WHERE client_order_id = ? AND fill_id = ?",
                               fill.client_order_id, fill.fill_id)
            if not known:
                self._db.execute(
                    "INSERT INTO fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (fill.fill_id, fill.client_order_id, fill.venue_order_id, fill.symbol, fill.side.value, text(fill.price),
                     text(fill.quantity), text(fill.fee), fill.fee_currency, fill.time_ms, fill.maker),
                )
                self.update_order(fill.client_order_id, now_ms, "fill", f"{text(fill.quantity)} at {text(fill.price)}, fee "
                                  f"{text(fill.fee)} {fill.fee_currency}, id {fill.fill_id}")
                return True
            old = known[0]
            if Decimal(old["price"]) != fill.price or Decimal(old["quantity"]) != fill.quantity:
                raise ValueError(f"fill {fill.fill_id} was reported with a different price or quantity")
            if Decimal(old["fee"]) != fill.fee or old["fee_currency"] != fill.fee_currency:
                self._db.execute("UPDATE fills SET fee = ?, fee_currency = ? WHERE client_order_id = ? AND fill_id = ?",
                                 (text(fill.fee), fill.fee_currency, fill.client_order_id, fill.fill_id))
                self._cache.pop(fill.symbol, None)
                self.update_order(fill.client_order_id, now_ms, "fee corrected",
                                  f"{old['fee']} {old['fee_currency']} -> {text(fill.fee)} {fill.fee_currency}, id {fill.fill_id}")
            return False

    def fills(self, client_order_id: str) -> list[Fill]:
        return [_fill(r) for r in self._rows("SELECT * FROM fills WHERE client_order_id = ? ORDER BY time_ms, rowid", client_order_id)]

    def fill_count(self) -> int:
        return int(self._rows("SELECT COUNT(*) AS n FROM fills")[0]["n"])

    def filled(self, client_order_id: str) -> Decimal:
        return sum((f.quantity for f in self.fills(client_order_id)), ZERO)

    def holding(self, symbol: str) -> Holding:
        return self._books(symbol)[0]

    def closed_trades(self, symbol: Optional[str] = None, limit: int = 200) -> list[ClosedTrade]:
        """Newest first. A trade runs from the first purchase until no sellable quantity is left."""
        trades = [t for s in ([symbol] if symbol else self.symbols()) for t in self._books(s)[1]]
        return sorted(trades, key=lambda t: t.closed_ms, reverse=True)[:limit]

    def _books(self, symbol: str) -> tuple[Holding, list[ClosedTrade]]:
        with self._lock:
            # Another process may be the writer, and a corrected fee changes no row count; both show in data_version.
            row = self._rows("SELECT COUNT(*) AS n FROM fills WHERE symbol = ?", symbol)[0]
            stamp = (int(row["n"]), int(self._rows("PRAGMA data_version")[0][0]))
            cached = self._cache.get(symbol)
            if cached is None or cached[0] != stamp:
                rows = self._rows(
                    "SELECT f.*, o.strategy, o.reason, o.min_quantity FROM fills f JOIN orders o USING (client_order_id)"
                    " WHERE f.symbol = ? ORDER BY f.time_ms, f.side, f.rowid", symbol)
                with localcontext() as context:
                    context.prec = 60
                    cached = (stamp, *_replay(symbol, rows))
                if self._depth == 0:
                    self._cache[symbol] = cached
            return cached[1], cached[2]

    def positions(self, prices: Optional[dict[str, Decimal]] = None) -> list[Position]:
        result = []
        for symbol in self.symbols():
            held = self.holding(symbol)
            if not held.entries:
                continue
            first = self.order(held.entries[0])
            stops = [o for o in self.unsettled(symbol) if o.intent.kind is OrderKind.STOP and not o.state.final and o.venue_order_id]
            price = (prices or {}).get(symbol)
            value = None if price is None else price * held.quantity
            result.append(Position(
                symbol, first.intent.strategy if first else "", held.quantity, held.average_price, price, value,
                None if value is None else value - held.cost, held.realised, stops[0].intent.trigger_price if stops else None,
                sum((o.remaining for o in stops), ZERO), held.opened_ms))
        return result

    # ---- decisions, equity, issues, state ---------------------------------------------------------------------------

    def add_decision(self, intent: OrderIntent, now_ms: int, approved: Decimal, accepted: bool,
                     refusals: Sequence[str] = (), checks: Optional[dict[str, str]] = None) -> None:
        with self.transaction():
            self._db.execute(
                "INSERT INTO decisions (time_ms, strategy, symbol, side, kind, wanted, approved, accepted, reason, refusals, checks,"
                " client_order_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (now_ms, intent.strategy, intent.symbol, intent.side.value, intent.kind.value, text(intent.quantity), text(approved),
                 accepted, intent.reason, json.dumps(list(refusals)), json.dumps(checks or {}), intent.client_order_id),
            )

    def decisions(self, limit: int = 200, symbol: Optional[str] = None) -> list[Decision]:
        """Newest first."""
        where, values = ("WHERE symbol = ?", [symbol]) if symbol else ("", [])
        return [
            Decision(r["id"], r["time_ms"], r["strategy"], r["symbol"], r["side"], r["kind"], Decimal(r["wanted"]),
                     Decimal(r["approved"]), bool(r["accepted"]), r["reason"], json.loads(r["refusals"]), json.loads(r["checks"]),
                     r["client_order_id"])
            for r in self._rows(f"SELECT * FROM decisions {where} ORDER BY id DESC LIMIT ?", *values, limit)
        ]

    def add_equity(self, point: EquityPoint) -> None:
        with self.transaction():
            self._db.execute("INSERT OR REPLACE INTO equity VALUES (?, ?, ?, ?, ?)",
                             (point.time_ms, point.currency, text(point.cash), text(point.invested), text(point.equity)))
            peak = number(self.get("peak_equity"))
            if peak is None or point.equity > peak:
                self.set("peak_equity", format(point.equity, "f"))

    def equity_curve(self, since_ms: int = 0, limit: int = 5000) -> list[EquityPoint]:
        """Oldest first; the newest `limit` points."""
        rows = self._rows("SELECT * FROM equity WHERE time_ms >= ? ORDER BY time_ms DESC LIMIT ?", since_ms, limit)
        return [_point(r) for r in reversed(rows)]

    def equity_before(self, time_ms: int) -> Optional[EquityPoint]:
        rows = self._rows("SELECT * FROM equity WHERE time_ms < ? ORDER BY time_ms DESC LIMIT 1", time_ms)
        return _point(rows[0]) if rows else None

    def open_issue(self, kind: str, subject: str, detail: str, now_ms: int) -> None:
        """One open issue per subject; its detail follows the newest finding."""
        with self.transaction():
            changed = self._db.execute("UPDATE issues SET detail = ? WHERE kind = ? AND subject = ? AND resolved_ms IS NULL",
                                       (detail, kind, subject)).rowcount
            if not changed:
                self._db.execute("INSERT INTO issues (kind, subject, detail, opened_ms) VALUES (?, ?, ?, ?)",
                                 (kind, subject, detail, now_ms))

    def resolve_issue(self, kind: str, subject: str, resolution: str, now_ms: int) -> None:
        with self.transaction():
            self._db.execute("UPDATE issues SET resolved_ms = ?, resolution = ? WHERE kind = ? AND subject = ? AND resolved_ms IS NULL",
                             (now_ms, resolution, kind, subject))

    def issues(self, kind: Optional[str] = None, subject: Optional[str] = None, resolved: bool = False, limit: int = 200) -> list[Issue]:
        """Newest first. Open ones only, unless the resolved ones are asked for."""
        rows = self._rows(
            "SELECT * FROM issues WHERE (resolved_ms IS NOT NULL) = ? AND (? IS NULL OR kind = ?) AND (? IS NULL OR subject = ?)"
            " ORDER BY id DESC LIMIT ?", resolved, kind, kind, subject, subject, limit)
        return [Issue(*r) for r in rows]

    def get(self, key: str) -> Optional[str]:
        rows = self._rows("SELECT value FROM state WHERE key = ?", key)
        return rows[0]["value"] if rows else None

    def set(self, key: str, value: str) -> None:
        with self.transaction():
            self._db.execute("INSERT INTO state VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value", (key, value))


def _point(r: sqlite3.Row) -> EquityPoint:
    return EquityPoint(r["time_ms"], r["currency"], Decimal(r["cash"]), Decimal(r["invested"]), Decimal(r["equity"]))


def _fill(r: sqlite3.Row) -> Fill:
    return Fill(r["fill_id"], r["client_order_id"], r["venue_order_id"], r["symbol"], Side(r["side"]), Decimal(r["price"]),
                Decimal(r["quantity"]), Decimal(r["fee"]), r["fee_currency"], r["time_ms"],
                None if r["maker"] is None else bool(r["maker"]))


def _replay(symbol: str, rows: list[sqlite3.Row]) -> tuple[Holding, list[ClosedTrade]]:
    """Average cost. Whatever is not taken out of the cost stays in it, so result - cost always equals the cash that moved."""
    base, quote = symbol.split("-")
    quantity = cost = flow = ZERO
    trade: Optional[_Trade] = None
    closed: list[ClosedTrade] = []
    for r in rows:
        fill = _fill(r)
        amount = fill.price * fill.quantity
        quote_fee = fill.fee if fill.fee_currency == quote else ZERO
        base_fee = fill.fee if fill.fee_currency == base else ZERO
        fees = quote_fee + base_fee * fill.price
        if trade is None:
            trade = _Trade(r["strategy"], fill.time_ms, [])
        trade.fees += fees
        if fill.side is Side.BUY:
            if fill.client_order_id not in trade.entries:
                trade.entries.append(fill.client_order_id)
            quantity += fill.quantity - base_fee
            cost += amount + quote_fee
            flow -= amount + quote_fee
            trade.bought += fill.quantity
            trade.spent += amount
            continue
        gone = fill.quantity + base_fee
        part = cost if gone >= quantity else (cost * gone / quantity).quantize(Decimal("1e-18"))
        quantity -= gone
        cost -= part
        flow += amount - quote_fee
        trade.sold += fill.quantity
        trade.received += amount
        trade.result += amount - quote_fee - part
        if quantity < Decimal(r["min_quantity"]):
            closed.append(ClosedTrade(
                symbol, trade.strategy, trade.opened_ms, fill.time_ms, trade.sold,
                trade.spent / trade.bought if trade.bought else ZERO, trade.received / trade.sold, trade.fees, trade.result, r["reason"]))
            trade = None
    return Holding(symbol, quantity, cost, flow, trade.result if trade else ZERO, trade.opened_ms if trade else 0,
                   tuple(trade.entries) if trade else ()), closed
