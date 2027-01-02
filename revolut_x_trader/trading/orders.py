"""The only way from a wish to an order: risk gate, emergency stop, books, exchange, in this sequence.

An order is stored before it is sent and sent at most once. When the answer is lost, the order is looked up by its id; until its
fate is known, nothing else is ordered in that pair. The same code runs for the paper and the live account.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Callable, Optional

from revolut_x_trader.trading import killswitch, risk
from revolut_x_trader.trading.store import EquityPoint, Store, StoredOrder
from revolut_x_trader.trading.types import (
    AccountView, AuthenticationFailed, Broker, BrokerError, ExchangeUnavailable, MarketData, OrderIntent, OrderKind, OrderRejected, OrderState,
    OrderUpdate, PositionView, Side,
)

ZERO = Decimal(0)
DAY_MS = 86_400_000
IDS = uuid.UUID("6f0b7c1e-3f0e-5a55-9f0a-5b1b2f6f1d11")
log = logging.getLogger(__name__)


class Desk:
    def __init__(self, store: Store, broker: Broker, market: MarketData, limits: risk.RiskLimits, folder: Path, start_capital: Decimal,
                 currency: str, clock: Callable[[], float]):
        if store.mode is not broker.mode:
            raise ValueError(f"{store.mode.value} books cannot be used with a {broker.mode.value} account")
        if limits.fee_bps < 0 or start_capital <= 0:
            raise ValueError("the starting capital must be positive")
        self.store, self.broker, self.market, self.limits, self.folder, self.currency, self._clock = store, broker, market, limits, folder, currency, clock
        known = store.get("start_capital")
        if known is None:
            store.set("start_capital", str(start_capital))
        self.start_capital = Decimal(known) if known else start_capital
        self.gate = risk.RiskGate(store.mode)

    def now(self) -> int:
        return int(self._clock() * 1000)

    def order_id(self, strategy: str, symbol: str, decision_ms: int, leg: str) -> str:
        """The same decision always gives the same id, so that a repeated decision cannot become a second order."""
        return str(uuid.uuid5(IDS, f"{self.store.mode.value}/{self.store.account}/{strategy}/{symbol}/{decision_ms}/{leg}"))

    # ---- the account ------------------------------------------------------------------------------------------------
    def cash(self) -> Decimal:
        """Starting capital plus everything earned and spent, minus what open buy orders hold back. Deposits do not count."""
        flow = sum((self.store.holding(s).cash_flow for s in self.store.symbols()), ZERO)
        waiting = sum((o.remaining * (o.intent.limit_price or ZERO) for o in self.store.open_orders() if o.intent.side is Side.BUY), ZERO)
        return self.start_capital + flow - waiting

    def account(self, prices: dict[str, Decimal]) -> AccountView:
        """Raises KeyError when a held coin has no price: without it nobody knows what the account is worth."""
        now = self.now()
        positions = {p.symbol: PositionView(p.symbol, p.quantity, p.average_price, prices[p.symbol], p.stop_price) for p in self.store.positions()}
        view = AccountView(
            self.currency, self.cash(), positions, tuple(replace(o.intent, quantity=o.remaining) for o in self.store.open_orders() if o.remaining > 0),
            ZERO, ZERO, 0, self.store.count_sent(now - now % DAY_MS), now, not self.store.issues())
        points = [risk.EquityPoint(p.time_ms, p.equity) for p in self.store.equity_curve(limit=1_000_000)] + [risk.EquityPoint(now, view.equity)]
        trades = [risk.ClosedTrade(t.closed_ms, t.result) for t in self.store.closed_trades(limit=1_000)]
        losses = risk.loss_state(points, trades, self.limits, now, killswitch.drawdown_accepted_ms(self.folder))
        return replace(view, day_start_equity=losses.day_start_equity, peak_equity=losses.peak_equity, consecutive_losses=losses.consecutive_losses)

    def _exit_view(self, symbol: str) -> AccountView:
        """All that is needed to judge a sale. It depends on no price, no other coin and no history, so that none of them can block an exit."""
        p = self.store.holding(symbol)
        held = {symbol: PositionView(symbol, p.quantity, p.average_price, p.average_price)} if p.quantity > 0 else {}
        waiting = tuple(replace(o.intent, quantity=o.remaining) for o in self.store.open_orders() if o.remaining > 0)
        return AccountView(self.currency, ZERO, held, waiting, ZERO, ZERO, 0, 0, self.now(), not self.store.issues())

    def measure(self, prices: dict[str, Decimal]) -> AccountView:
        """Stores the value of the account and engages the emergency stop at the maximum drawdown."""
        view = self.account(prices)
        self.store.add_equity(EquityPoint(view.time_ms, self.currency, view.equity - view.invested, view.invested, view.equity))
        risk.stop_on_drawdown(self.folder, view, self.limits)
        return view

    def reconcile(self) -> None:
        """The exchange must hold at least what the books say. More is fine: the owner may have other money there."""
        now, balances = self.now(), self.broker.balances()
        for issue in self.store.issues("unprotected"):
            if self.sellable(issue.subject) == 0:
                self.store.resolve_issue("unprotected", issue.subject, "the holding is gone", now)
        wanted = {s.split("-")[0]: self.store.holding(s).quantity for s in self.store.symbols()}
        flow = sum((self.store.holding(s).cash_flow for s in self.store.symbols()), ZERO)
        wanted[self.currency] = self.start_capital + flow
        busy = {o.intent.symbol.split("-")[0] for o in self.store.unsettled() if not (o.intent.kind is OrderKind.STOP and o.state is OrderState.NEW)}
        for currency, amount in wanted.items():
            if currency in busy or (busy and currency == self.currency):
                continue  # an order is under way; compare when it has ended
            there = balances[currency].total if currency in balances else ZERO
            if there < amount * Decimal("0.999999"):
                self.store.open_issue("balance", currency, f"the books say {amount:f}, the account has {there:f}", now)
            else:
                self.store.resolve_issue("balance", currency, "the account covers the books again", now)

    def sellable(self, symbol: str) -> Decimal:
        """What can be sold of the holding. A rest that is too small for the exchange counts as nothing."""
        held, rules = self.store.holding(symbol), self.market.rules(symbol)
        quantity = rules.quantity(held.quantity)
        return quantity if quantity >= rules.min_base and quantity * held.average_price >= rules.min_quote else ZERO

    def unbooked(self, symbol: Optional[str] = None) -> list[str]:
        """Orders that may have moved money or coins the books do not know about yet."""
        return [o.id for o in self.store.unsettled(symbol) if o.state is OrderState.SUBMITTING or o.state.final]

    # ---- orders -----------------------------------------------------------------------------------------------------
    def submit(self, intent: OrderIntent, prices: dict[str, Decimal], by_owner: bool = False, protective: bool = False) -> Optional[StoredOrder]:
        """Returns the stored order, or None if it was refused. The reason is in the decisions."""
        store = self.store
        if existing := store.order(intent.client_order_id):
            return existing
        open_ends = self.unbooked(None if intent.side is Side.BUY else intent.symbol)
        if open_ends:
            store.add_decision(intent, self.now(), ZERO, False, [f"the outcome of an earlier order is not in the books yet: {', '.join(open_ends)}"])
            return None
        rules = book = ticker = None
        try:
            rules, account = self.market.rules(intent.symbol), self.account(prices) if intent.side is Side.BUY else self._exit_view(intent.symbol)
            if intent.side is Side.BUY:
                ticker = self.market.ticker(intent.symbol)
            if intent.kind is not OrderKind.MARKET:
                book = self.market.book(intent.symbol)  # last, so that it is the freshest
        except (BrokerError, KeyError, ValueError) as error:
            store.add_decision(intent, self.now(), ZERO, False, [f"missing data: {error}"])
            return None
        now = self.now()
        verdict = self.gate.check(intent, replace(account, time_ms=now), book, ticker, rules, self.limits, now)
        reasons = list(verdict.reasons)
        allowed = killswitch.allows(self.folder, reduces_holding=intent.side is Side.SELL, requested_by_owner=by_owner, protective=protective)
        if not allowed:
            reasons.append(f"emergency stop: {killswitch.status(self.folder)[1]}")
        intent = replace(intent, quantity=verdict.quantity) if verdict.approved else intent
        accepted = verdict.approved and allowed
        try:
            with store.transaction():
                store.add_decision(intent, now, verdict.quantity, accepted, reasons, verdict.checks)
                if not accepted:
                    return None
                store.add_order(intent, rules.min_base, now)
                store.update_order(intent.client_order_id, now, "sending", state=OrderState.SUBMITTING, sent_ms=now)
        except sqlite3.IntegrityError:
            return store.order(intent.client_order_id)  # another process was faster
        try:
            update = self.broker.place(intent)
        except (OrderRejected, AuthenticationFailed, ExchangeUnavailable) as error:
            store.update_order(intent.client_order_id, self.now(), "not accepted", str(error), state=OrderState.REJECTED, reject_reason=str(error)[:300], settled=1)
        except Exception as error:  # noqa: BLE001 - whatever happened, the order may exist
            log.warning("outcome of order %s unknown: %s", intent.client_order_id, error)
            store.update_order(intent.client_order_id, self.now(), "outcome unknown", f"{type(error).__name__}: {error}"[:300])
        else:
            try:
                self._apply(intent.client_order_id, update)
            except Exception as error:  # noqa: BLE001 - the order exists; sync finishes what is missing
                log.warning("order %s is not completely in the books yet: %s", intent.client_order_id, error)
        return store.order(intent.client_order_id)

    def _apply(self, client_order_id: str, update: OrderUpdate) -> None:
        """Takes over what the exchange says. An ended order never comes back to life and filled amounts never shrink."""
        store, now = self.store, self.now()
        known = store.order(client_order_id)
        if known is None or known.settled:
            return
        if update.filled < known.filled or (known.state.final and update.state is not known.state):
            store.open_issue("order", client_order_id, f"the exchange went back from {known.state.value}/{known.filled} to {update.state.value}/{update.filled}", now)
            return
        if (update.state, update.filled, update.venue_order_id) != (known.state, known.filled, known.venue_order_id):
            store.update_order(client_order_id, now, "exchange", update.reject_reason, state=update.state, filled=update.filled,
                               average_price=update.average_price, venue_order_id=update.venue_order_id, reject_reason=update.reject_reason)
        if update.venue_order_id and store.filled(client_order_id) < update.filled:
            for fill in self.broker.fills(update.venue_order_id):
                store.add_fill(replace(fill, client_order_id=client_order_id), now)
        if update.state.final and store.filled(client_order_id) == update.filled:
            store.update_order(client_order_id, now, "settled", settled=1)
            store.resolve_issue("order", client_order_id, "settled", now)

    def sync(self) -> None:
        """Brings every order that is not settled up to date. Repeat it as often as you like."""
        for o in self.store.unsettled():
            try:
                if o.state is OrderState.CREATED:  # the program ended before sending
                    self.store.update_order(o.id, self.now(), "never sent", state=OrderState.CANCELLED, settled=1)
                elif o.venue_order_id:
                    self._apply(o.id, self.broker.order(o.venue_order_id))
                else:
                    found = self.broker.find(o.id, o.intent.symbol, o.sent_ms or o.intent.created_ms)
                    if found:
                        self._apply(o.id, found)
                    else:
                        self.store.update_order(o.id, self.now(), "does not exist", state=OrderState.REJECTED, reject_reason="never reached the exchange", settled=1)
            except (BrokerError, ValueError) as error:
                log.warning("order %s not updated: %s", o.id, error)

    def cancel(self, order: StoredOrder) -> bool:
        """True once the order has ended and is in the books."""
        if order.venue_order_id:
            try:
                self.broker.cancel(order.venue_order_id)
                self._apply(order.id, self.broker.order(order.venue_order_id))
            except (BrokerError, ValueError) as error:
                log.warning("order %s not cancelled: %s", order.id, error)
        after = self.store.order(order.id)
        return after is not None and after.settled

    def protect(self, symbol: str, decision_ms: int) -> None:
        """Keeps one stop order at the exchange that covers the whole holding, at the stop price planned with the purchase.

        Working stops are only cancelled once it is certain that their replacement makes sense.
        """
        now, quantity = self.now(), self.sellable(symbol)
        if quantity == 0 or self.unbooked(symbol):
            return
        working = self.store.unsettled(symbol)
        stops = [o for o in working if o.intent.kind is OrderKind.STOP]
        if len(stops) < len(working) or sum((o.remaining for o in stops), ZERO) == quantity:
            return
        planned = [p for p in (e.intent.stop_price for e in map(self.store.order, self.store.holding(symbol).entries) if e) if p]
        order = None
        try:
            trigger = self.market.rules(symbol).price(max(planned), Side.SELL)
            if self.market.book(symbol).bids[0].price <= trigger:  # too late for a stop order: do what it would have done
                order = self.leave(symbol, quantity, decision_ms, "protect", "the price is below the planned stop", protective=True)
            elif all([self.cancel(o) for o in stops]):
                quantity = self.sellable(symbol)  # a stop may have sold something while it was cancelled
                if quantity == 0:
                    return
                order = self.submit(OrderIntent(
                    self.order_id("protect", symbol, decision_ms, f"stop{self.store.count_stops(symbol)}"), symbol, Side.SELL, OrderKind.STOP,
                    quantity, "protect", "protective stop", now, trigger_price=trigger), {}, protective=True)
        except (BrokerError, IndexError, ValueError) as error:
            log.warning("%s not protected: %s", symbol, error)
        if order is None or order.state is OrderState.REJECTED:
            self.store.open_issue("unprotected", symbol, "no stop order could be placed", now)
        else:
            self.store.resolve_issue("unprotected", symbol, "stop placed", now)

    def leave(self, symbol: str, quantity: Decimal, decision_ms: int, strategy: str, reason: str, by_owner: bool = False, protective: bool = False) -> Optional[StoredOrder]:
        """Sells at the market. The stop goes first, because it reserves the coins; so first make sure that the sale will be allowed."""
        if self.unbooked(symbol) or not killswitch.allows(self.folder, reduces_holding=True, requested_by_owner=by_owner, protective=protective):
            return None
        if not all([self.cancel(o) for o in self.store.unsettled(symbol)]):
            return None
        rules, rest = self.market.rules(symbol), self.sellable(symbol)
        quantity = min(rules.quantity(quantity), rest)
        if quantity < rules.min_base:
            return None
        return self.submit(OrderIntent(self.order_id(strategy, symbol, decision_ms, f"sell{self.store.count_stops(symbol)}"), symbol, Side.SELL, OrderKind.MARKET, quantity,
                                       strategy, reason, self.now()), {}, by_owner, protective)
