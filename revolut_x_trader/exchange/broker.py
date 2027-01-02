"""The owner's Revolut X account: balances, orders and fills.

Orders are refused unless `allow_orders=True`. There is deliberately nothing here that moves money out of the account.

How the exchange reports money: an order's `filled_quantity` is gross. The fee stands apart, as one total per order with its
currency, and individual trades carry no fee. After a buy whose fee is in the base currency the account holds
`filled_quantity - fee`.
"""

from __future__ import annotations

import logging
import uuid
from decimal import Decimal
from typing import Any, Optional

from revolut_x_trader.exchange.client import ApiError, RevolutXClient, normalize_symbol, number, section
from revolut_x_trader.trading.types import (
    AuthenticationFailed, Balance, BrokerError, ExchangeUnavailable, Fill, Mode, OrderIntent, OrderKind, OrderRejected,
    OrderState, OrderUpdate, OutcomeUnknown, Side,
)

DAY_MS = 86_400_000
HISTORY_WINDOW_MS = 30 * DAY_MS  # the longest range one request may cover
# Revolut's own client says that an order can take a few minutes to be listed, and waits five.
LISTING_DELAY_MS = 5 * 60_000
CLOCK_MARGIN_MS = 60_000
TRIGGERED_LATER = ("tpsl", "conditional")  # when the trigger price is reached, a separate order is created

log = logging.getLogger(__name__)


class OrdersDisabled(AuthenticationFailed):
    """This broker was created without permission to place orders. Nothing was sent."""


class RevolutXBroker:
    def __init__(self, client: RevolutXClient, allow_orders: bool = False):
        self._client = client
        self._allow_orders = allow_orders is True
        # Orders placed by this process: venue id -> our id, and our id -> time it was sent.
        self._ours: dict[str, str] = {}
        self._sent_ms: dict[str, int] = {}

    @property
    def mode(self) -> Mode:
        return Mode.LIVE

    def balances(self) -> dict[str, Balance]:
        """Staked funds are left out: they can be neither sold nor spent."""
        answer = self._client.get("/1.0/balances")
        if not isinstance(answer, list):
            raise ExchangeUnavailable("the exchange sent no list of balances")
        rows = [Balance(section(x, "currency", str), number(x, "available"), number(x, "reserved")) for x in answer]
        result = {x.currency: x for x in rows}
        if len(result) != len(rows):
            raise ExchangeUnavailable("the exchange listed a currency twice")
        return result

    def fee_rates(self) -> tuple[Decimal, Decimal]:
        """(maker, taker) that apply to this account now, as fractions: 0.0009 is 0.09%."""
        for group in section(self._client.get("/1.0/configuration/fees/tiers"), "data", list):
            if section(group, "type", str) == "spot":
                current = section(group, "current_tier", int)
                for tier in section(group, "tiers", list):
                    if section(tier, "tier", int) == current:
                        return number(tier, "maker_fee"), number(tier, "taker_fee")
        raise ExchangeUnavailable("the exchange sent no fee rates")

    def place(self, order: OrderIntent) -> OrderUpdate:
        if not self._allow_orders:
            raise OrdersDisabled("placing orders is switched off")
        symbol, client_id, body = _request(order)
        self._sent_ms[client_id] = self._client.now_ms()
        answer = self._client.post_order(body)
        try:
            data = section(answer, "data", dict)
            venue_id, state = _uuid(data.get("venue_order_id")), OrderState(data.get("state"))
            if _uuid(data.get("client_order_id")) != client_id:
                raise ValueError
        except (BrokerError, ValueError):
            state = None
        if state is None:
            raise OutcomeUnknown("order sent, the answer does not describe it")
        self._ours[venue_id] = client_id
        if state not in (OrderState.PENDING_NEW, OrderState.NEW):
            # The answer has no amounts, and a final state without them would hide a fill.
            try:
                return self.order(venue_id)
            except BrokerError as error:
                log.warning("Order %s is %s, details not available yet: %s", venue_id, state.value, error)
                if state is not OrderState.REJECTED:
                    state = OrderState.PENDING_NEW
        return OrderUpdate(client_id, venue_id, symbol, order.side, state, order.quantity, Decimal(0), None, self._client.now_ms())

    def cancel(self, venue_order_id: str) -> None:
        """Returns once the exchange confirmed it, or when the order had already ended. Partial fills remain: read the order."""
        venue_id = _uuid(venue_order_id)
        refusal: ApiError
        try:
            self._client.cancel(f"/1.0/orders/{venue_id}")
            return
        except ApiError as error:
            refusal = error
        if not self.order(venue_id).state.final:
            raise refusal

    def order(self, venue_order_id: str) -> OrderUpdate:
        return self._update(self._details(_uuid(venue_order_id)))

    def find(self, client_order_id: str, symbol: str, since_ms: int) -> Optional[OrderUpdate]:
        """None only if the order certainly does not exist.

        Raises OutcomeUnknown while that cannot be said: in the first minutes, when the exchange may not list the order yet,
        and when it lists a stop order without the id that we gave it.
        """
        wanted, name = _uuid(client_order_id), normalize_symbol(symbol)
        began = self._client.now_ms()
        # Active orders first: an order that ends in between is then still found in the history. No filter by symbol, so that
        # a filter understood differently by the exchange cannot hide the order.
        rows = self._pages("/1.0/orders/active", {"limit": 300})
        start = since_ms - CLOCK_MARGIN_MS
        while start <= began:
            end = min(start + HISTORY_WINDOW_MS - 1, self._client.now_ms())
            days = (end - start) // DAY_MS + 1
            rows += self._pages("/1.0/orders/historical", {"start_date": start, "end_date": end, "limit": 1900}, cost=days)
            start = end + 1
        for row in rows:
            venue_id = _uuid(row.get("id"))
            if wanted in (_uuid(row.get("client_order_id")), self._ours.get(venue_id)):
                return self.order(venue_id)
        unclear = [
            row["id"] for row in rows
            if row.get("type") in TRIGGERED_LATER and row["id"] == row["client_order_id"] and _uuid(row["id"]) not in self._ours
            and normalize_symbol(section(row, "symbol", str)) == name and section(row, "created_date", int) >= since_ms - CLOCK_MARGIN_MS
        ]
        if unclear:
            raise OutcomeUnknown(f"not found, but these stop orders are listed without our id: {', '.join(unclear)}")
        if began - max(since_ms, self._sent_ms.get(wanted, since_ms)) < LISTING_DELAY_MS:
            raise OutcomeUnknown("not listed, but new orders can take some minutes to appear; look again later")
        return None

    def open_orders(self) -> list[OrderUpdate]:
        return [self._update(x, listed_active=True) for x in self._pages("/1.0/orders/active", {"limit": 300})]

    def fills(self, venue_order_id: str) -> list[Fill]:
        """The trades of an order. The exchange only reports the total fee, which is divided here over the trades."""
        venue_id = _uuid(venue_order_id)
        details = self._details(venue_id)
        source = self._triggered_order(details) or details
        trades = section(self._client.get(f"/1.0/orders/fills/{_uuid(source.get('id'))}"), "data", list)
        # Read again after the trades, so that the fee belongs to the same trades.
        source = self._details(_uuid(source.get("id")))
        if not all(isinstance(x, dict) for x in trades) or sum((number(x, "q") for x in trades), Decimal(0)) != number(source, "filled_quantity"):
            raise ExchangeUnavailable("the trades do not add up to the filled quantity yet; look again")
        if not trades:
            return []
        symbol = normalize_symbol(section(source, "symbol", str))
        fees, currency = _divide_fee(source, trades, symbol)
        return [
            Fill(
                fill_id=section(x, "tid", str), client_order_id=self._client_id(details), venue_order_id=venue_id, symbol=symbol,
                side=Side(source["side"]), price=number(x, "p"), quantity=number(x, "q"), fee=fee, fee_currency=currency,
                time_ms=section(x, "tdt", int), maker=section(x, "im", bool),
            )
            for x, fee in zip(trades, fees)
        ]

    def _details(self, venue_id: str) -> dict[str, Any]:
        data: dict[str, Any] = section(self._client.get(f"/1.0/orders/{venue_id}"), "data", dict)
        if _uuid(data.get("id")) != venue_id:
            raise ExchangeUnavailable("the exchange sent a different order")
        return data

    def _pages(self, path: str, params: dict[str, object], cost: int = 1) -> list[dict[str, Any]]:
        """Every row of a list. Raises rather than return part of it."""
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        while True:
            answer = self._client.get(path, params, cost)
            page = section(answer, "data", list)
            if not all(isinstance(x, dict) for x in page):
                raise ExchangeUnavailable("the exchange sent an unreadable list of orders")
            rows += page
            cursor = section(answer, "metadata", dict).get("next_cursor")
            if not cursor:
                return rows
            if not isinstance(cursor, str) or cursor in seen:
                raise ExchangeUnavailable("the list of orders does not end")
            seen.add(cursor)
            params = {**params, "cursor": cursor}

    def _client_id(self, row: dict[str, Any]) -> str:
        return self._ours.get(_uuid(row.get("id"))) or _uuid(row.get("client_order_id"))

    def _update(self, row: dict[str, Any], listed_active: bool = False) -> OrderUpdate:
        source = (None if listed_active else self._triggered_order(row)) or row
        state = _state(source)
        if state is OrderState.PARTIALLY_FILLED and not listed_active and source.get("type") != "twap":
            # Also the last state of an order whose remainder was cancelled. Only the list of active orders tells the two apart.
            venue_id = _uuid(source.get("id"))
            if all(_uuid(x.get("id")) != venue_id for x in self._pages("/1.0/orders/active", {"limit": 300})):
                source = self._details(venue_id)
                state = _state(source)
                if state is OrderState.PARTIALLY_FILLED:
                    state = OrderState.CANCELLED
        filled = number(source, "filled_quantity")
        if state is OrderState.FILLED and filled <= 0:
            raise OutcomeUnknown(f"order {row.get('id')} is reported filled without a quantity; compare the balances")
        average: Optional[Decimal] = None
        if filled > 0:
            average = number(source, "average_fill_price") if source.get("average_fill_price") else number(source, "filled_amount") / filled
            if average <= 0:
                raise ExchangeUnavailable("the exchange sent a filled order without a price")
        return OrderUpdate(
            client_order_id=self._client_id(row), venue_order_id=_uuid(row.get("id")), symbol=normalize_symbol(section(row, "symbol", str)),
            side=_side(row), state=state,
            # Absent for some TWAP orders, which the owner may have placed by hand.
            quantity=number(row, "quantity") if row.get("quantity") is not None else filled,
            filled=filled, average_price=average, time_ms=section(source, "updated_date", int),
            reject_reason=str(source.get("reject_reason") or "")[:300],
        )

    def _triggered_order(self, row: dict[str, Any]) -> Optional[dict[str, Any]]:
        """The order created when this stop fired.

        The specification links the two only through the trigger itself, so the match is made on trigger price, pair, side,
        quantity and time. More than one match is an error, never a guess.
        """
        if row.get("type") != "tpsl" or not _state(row).final or number(row, "filled_quantity") > 0:
            return None
        created, changed = section(row, "created_date", int), section(row, "updated_date", int)
        trigger = number(section(row, "stop_loss", dict), "trigger_price") if row.get("stop_loss") else None
        # The child follows the change of the parent within moments; a day bounds the search.
        start = max(created, changed - HISTORY_WINDOW_MS + 2 * DAY_MS)
        end = min(changed + DAY_MS, self._client.now_ms())
        if trigger is None or end <= start:
            return None
        matches = []
        for x in self._pages(
            "/1.0/orders/historical", {"start_date": start, "end_date": end, "limit": 1900}, cost=(end - start) // DAY_MS + 1
        ):
            if x.get("type") not in ("market", "limit") or x.get("symbol") != row.get("symbol") or x.get("side") != row.get("side"):
                continue
            if x.get("quantity") is None or number(x, "quantity") != number(row, "quantity"):
                continue
            details = self._details(_uuid(x.get("id")))
            cause = details.get("triggered_by")
            if isinstance(cause, dict) and cause.get("reason") == "stop_loss":
                if number(section(cause, "stop_loss", dict), "trigger_price") == trigger:
                    matches.append(details)
        if len(matches) > 1:
            raise OutcomeUnknown(f"stop order {row.get('id')} has several possible executions; compare the balances")
        return matches[0] if matches else None


def _request(order: OrderIntent) -> tuple[str, str, dict[str, object]]:
    """(symbol, our id, request body). OrderRejected if the order makes no sense; nothing was sent then."""

    def text(value: Optional[Decimal], what: str) -> str:
        if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
            raise OrderRejected(f"not sent: {what} must be a positive Decimal")
        return format(value, "f")  # never 1E-7

    size = text(order.quantity, "the quantity")
    config: dict[str, object]
    if order.kind is OrderKind.LIMIT:
        if order.post_only and order.immediate_or_cancel:
            raise OrderRejected("not sent: an order cannot be both post-only and immediate-or-cancel")
        config = {"limit": {
            "base_size": size, "price": text(order.limit_price, "the limit price"),
            "time_in_force": "ioc" if order.immediate_or_cancel else "gtc",
            "execution_instructions": ["post_only" if order.post_only else "allow_taker"],
        }}
    elif order.limit_price is not None or order.post_only:
        raise OrderRejected(f"not sent: a {order.kind.value} order has no limit price and is never post-only")
    elif order.kind is OrderKind.MARKET:
        config = {"market": {"base_size": size}}
    else:
        if order.side is not Side.SELL:
            raise OrderRejected("not sent: a stop order only protects a position, so it must sell")
        config = {"tpsl": {"base_size": size, "stop_loss": {"trigger_price": text(order.trigger_price, "the trigger price")}}}
    symbol, client_id = normalize_symbol(order.symbol), _uuid(order.client_order_id)
    return symbol, client_id, {
        "client_order_id": client_id, "symbol": symbol, "side": order.side.value, "order_configuration": config,
    }


def _divide_fee(order: dict[str, Any], trades: list[dict[str, Any]], symbol: str) -> tuple[list[Decimal], str]:
    """Takers pay, makers do not, so the total goes to the taker trades by value, or to all trades if there are none."""
    takers = [not section(x, "im", bool) for x in trades]
    if order.get("total_fee") is None:
        if any(takers):
            raise ExchangeUnavailable("the exchange did not report the fee of this order")
        return [Decimal(0)] * len(trades), symbol.split("-")[1]
    total = number(order, "total_fee")
    currency = order.get("fee_currency") or (symbol.split("-")[1] if total == 0 else "")
    if not isinstance(currency, str) or not currency:
        raise ExchangeUnavailable("the exchange did not report the currency of the fee")
    paying = [i for i, taker in enumerate(takers) if taker or not any(takers)]
    value = {i: number(trades[i], "p") * number(trades[i], "q") for i in paying}
    fees = [Decimal(0)] * len(trades)
    for i in paying[:-1]:
        fees[i] = (total * value[i] / sum(value.values())).quantize(Decimal("1E-12"))
    fees[paying[-1]] = total - sum(fees)  # the remainder, so that the fees add up exactly
    return fees, currency


def _state(row: dict[str, Any]) -> OrderState:
    try:
        return OrderState(row.get("status"))
    except ValueError:
        pass
    raise ExchangeUnavailable("the exchange sent an unknown order state")


def _side(row: dict[str, Any]) -> Side:
    try:
        return Side(row.get("side"))
    except ValueError:
        pass
    raise ExchangeUnavailable("the exchange sent an order without side")


def _uuid(value: object) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except ValueError:
        pass
    raise BrokerError("not an order id")
