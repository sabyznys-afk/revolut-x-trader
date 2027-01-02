"""Shared vocabulary of the algorithmic trading platform.

Prices, quantities and money are Decimal. Times are UTC epoch milliseconds. Symbols look like "BTC-EUR".
Nothing here talks to a network, a database or a strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from enum import Enum
from typing import Optional, Protocol

BPS = Decimal(10_000)


class Mode(str, Enum):
    RESEARCH = "RESEARCH"
    PAPER = "PAPER"
    LIVE = "LIVE"


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderKind(str, Enum):
    LIMIT = "limit"
    MARKET = "market"
    STOP = "stop"  # protective sell held by the exchange; becomes a market order at the trigger price


class OrderState(str, Enum):
    CREATED = "created"  # stored locally, not sent yet
    SUBMITTING = "submitting"  # sent, or about to be, without a readable answer: look it up, never send a second one
    PENDING_NEW = "pending_new"
    NEW = "new"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    REPLACED = "replaced"

    @property
    def final(self) -> bool:
        return self in (OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED, OrderState.REPLACED)


@dataclass(frozen=True)
class PairRules:
    """What the exchange accepts for one pair."""

    symbol: str
    base: str
    quote: str
    base_step: Decimal
    price_step: Decimal
    min_base: Decimal
    max_base: Decimal
    min_quote: Decimal
    max_quote: Decimal
    active: bool = True

    def quantity(self, value: Decimal) -> Decimal:
        """Rounded down to the allowed step, so an order never grows by rounding."""
        return (value / self.base_step).to_integral_value(ROUND_DOWN) * self.base_step

    def price(self, value: Decimal, side: Side) -> Decimal:
        """Rounded away from the market: a buy never pays more, a sell never accepts less, than asked."""
        rounding = ROUND_DOWN if side is Side.BUY else ROUND_UP
        return (value / self.price_step).to_integral_value(rounding) * self.price_step


@dataclass(frozen=True)
class Level:
    price: Decimal
    quantity: Decimal


@dataclass(frozen=True)
class Book:
    symbol: str
    bids: tuple[Level, ...]  # best first
    asks: tuple[Level, ...]  # best first
    time_ms: int

    @property
    def valid(self) -> bool:
        return bool(self.bids and self.asks) and Decimal(0) < self.bids[0].price < self.asks[0].price

    @property
    def mid(self) -> Decimal:
        return (self.bids[0].price + self.asks[0].price) / 2

    @property
    def spread_bps(self) -> Decimal:
        return (self.asks[0].price - self.bids[0].price) / self.mid * BPS

    def depth_quote(self, side: Side, within_bps: Decimal) -> Decimal:
        """Money available to an order on this side before the price moves more than `within_bps` from the mid."""
        if side is Side.BUY:
            return sum((x.price * x.quantity for x in self.asks if x.price <= self.mid * (1 + within_bps / BPS)), Decimal(0))
        return sum((x.price * x.quantity for x in self.bids if x.price >= self.mid * (1 - within_bps / BPS)), Decimal(0))

    def sweep(self, side: Side, quantity: Decimal, limit: Optional[Decimal] = None) -> tuple[Decimal, Decimal]:
        """(filled quantity, average price) of an order that takes what the book shows, up to its limit price."""
        left, paid = quantity, Decimal(0)
        for x in self.asks if side is Side.BUY else self.bids:
            if left <= 0 or (limit is not None and (x.price > limit if side is Side.BUY else x.price < limit)):
                break
            take = min(left, x.quantity)
            left, paid = left - take, paid + take * x.price
        done = quantity - left
        return done, (paid / done if done else Decimal(0))


@dataclass(frozen=True)
class Candle:
    start_ms: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal  # base currency


@dataclass(frozen=True)
class Ticker:
    symbol: str
    bid: Decimal
    ask: Decimal
    last: Decimal
    index: Optional[Decimal]
    volume_24h_quote: Decimal
    time_ms: int


@dataclass(frozen=True)
class Balance:
    currency: str
    available: Decimal
    reserved: Decimal

    @property
    def total(self) -> Decimal:
        return self.available + self.reserved


@dataclass(frozen=True)
class OrderIntent:
    """What a strategy wants. It becomes an order only after the risk gate approved it."""

    client_order_id: str  # UUID, created once and stored before anything is sent
    symbol: str
    side: Side
    kind: OrderKind
    quantity: Decimal  # base currency
    strategy: str
    reason: str
    created_ms: int
    limit_price: Optional[Decimal] = None  # LIMIT only
    trigger_price: Optional[Decimal] = None  # STOP only
    post_only: bool = False
    immediate_or_cancel: bool = False
    stop_price: Optional[Decimal] = None  # planned exit if the trade goes wrong; the basis of risk per trade


@dataclass(frozen=True)
class Fill:
    fill_id: str
    client_order_id: str
    venue_order_id: str
    symbol: str
    side: Side
    price: Decimal
    quantity: Decimal
    fee: Decimal  # positive = paid
    fee_currency: str
    time_ms: int
    maker: Optional[bool] = None


@dataclass(frozen=True)
class OrderUpdate:
    """The newest known state of one order, as a broker reports it. Filled amounts are cumulative."""

    client_order_id: str
    venue_order_id: Optional[str]
    symbol: str
    side: Side
    state: OrderState
    quantity: Decimal
    filled: Decimal
    average_price: Optional[Decimal]
    time_ms: int
    reject_reason: str = ""


class BrokerError(Exception):
    """Base of everything a broker raises on purpose."""


class OrderRejected(BrokerError):
    """The exchange answered and did not accept the order. It does not exist."""


class OutcomeUnknown(BrokerError):
    """The order may or may not exist. Look it up by client_order_id before doing anything else."""


class ExchangeUnavailable(BrokerError):
    """A read failed, or a request was certainly not processed. Safe to try again later."""


class AuthenticationFailed(BrokerError):
    """Key, signature, clock or permission problem. Trying again will not help."""


class MarketData(Protocol):
    def rules(self, symbol: str) -> PairRules: ...
    def book(self, symbol: str) -> Book: ...
    def ticker(self, symbol: str) -> Ticker: ...
    def candles(self, symbol: str, minutes: int, since_ms: int, until_ms: int) -> list[Candle]: ...


class Broker(Protocol):
    """One account. The paper and the live broker behave the same, including their failures."""

    @property
    def mode(self) -> Mode: ...
    def balances(self) -> dict[str, Balance]: ...
    def place(self, order: OrderIntent) -> OrderUpdate: ...  # OrderRejected | OutcomeUnknown | AuthenticationFailed | ExchangeUnavailable
    def cancel(self, venue_order_id: str) -> None: ...
    def order(self, venue_order_id: str) -> OrderUpdate: ...
    def find(self, client_order_id: str, symbol: str, since_ms: int) -> Optional[OrderUpdate]: ...  # None = certainly not there
    def open_orders(self) -> list[OrderUpdate]: ...
    def fills(self, venue_order_id: str) -> list[Fill]: ...


@dataclass(frozen=True)
class PositionView:
    symbol: str
    quantity: Decimal
    average_price: Decimal
    market_price: Decimal
    stop_price: Optional[Decimal] = None

    @property
    def value(self) -> Decimal:
        return self.quantity * self.market_price


@dataclass(frozen=True)
class AccountView:
    """The account as the risk gate sees it. Amounts are in `currency`."""

    currency: str
    cash: Decimal  # available, not reserved by open orders
    positions: dict[str, PositionView]
    open_orders: tuple[OrderIntent, ...]  # unfilled remainder of everything not final, SUBMITTING included
    day_start_equity: Decimal
    peak_equity: Decimal
    consecutive_losses: int
    orders_today: int
    time_ms: int
    reconciled: bool = True  # False while the local records and the exchange disagree

    @property
    def invested(self) -> Decimal:
        return sum((p.value for p in self.positions.values()), Decimal(0))

    @property
    def equity(self) -> Decimal:
        """Cash held back for open buy orders is still ours, so it counts."""
        held = sum((o.quantity * (o.limit_price or Decimal(0)) for o in self.open_orders if o.side is Side.BUY), Decimal(0))
        return self.cash + held + self.invested


@dataclass(frozen=True)
class RiskVerdict:
    approved: bool
    quantity: Decimal  # may be smaller than asked; zero when refused
    reasons: tuple[str, ...] = ()  # every rule that refused or reduced the order
    checks: dict[str, str] = field(default_factory=dict)  # rule -> measured value and limit, for the audit log
