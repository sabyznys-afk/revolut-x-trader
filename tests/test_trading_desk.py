"""Orders from wish to books, on a made-up market: lost answers, duplicates, partial fills, crashes, stops, emergency stop."""

from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from typing import Any, Optional

import pytest

from revolut_x_trader.trading import killswitch
from revolut_x_trader.trading.orders import Desk
from revolut_x_trader.trading.paper import PaperBroker
from revolut_x_trader.trading.risk import RiskLimits
from revolut_x_trader.trading.store import Store, WrongDatabase
from revolut_x_trader.trading.types import (
    AuthenticationFailed, Book, Candle, ExchangeUnavailable, Level, Mode, OrderIntent, OrderKind, OrderState, OutcomeUnknown, PairRules, Side, Ticker,
)

BTC = "BTC-EUR"


class Market:
    def __init__(self) -> None:
        self.seconds = 1_800_000_000.0
        self.mid, self.depth, self.low, self.down = D(50_000), D(100), D(50_000), False

    def clock(self) -> float:
        return self.seconds

    def rules(self, symbol: str) -> PairRules:
        return PairRules(symbol, symbol.split("-")[0], "EUR", D("0.0001"), D("0.01"), D("0.0001"), D(100), D(1), D(1_000_000))

    def book(self, symbol: str) -> Book:
        if self.down:
            raise ExchangeUnavailable("no connection")
        return Book(symbol, (Level(self.mid - 5, self.depth),), (Level(self.mid + 5, self.depth),), int(self.seconds * 1000))

    def ticker(self, symbol: str) -> Ticker:
        return Ticker(symbol, self.mid - 5, self.mid + 5, self.mid, self.mid, D(8_000_000), int(self.seconds * 1000))

    def candles(self, symbol: str, minutes: int, since_ms: int, until_ms: int) -> list[Candle]:
        step = minutes * 60_000
        return [Candle(t, self.mid, self.mid, min(self.low, self.mid), self.mid, D(1)) for t in range(since_ms, until_ms - step + 1, step)]


class Desks:
    def __init__(self, folder: Path) -> None:
        self.folder, self.market = folder, Market()
        self.limits = RiskLimits(risk_per_trade=D("0.01"))
        self.open()

    def open(self) -> None:
        self.store = Store(self.folder / "books.db", Mode.PAPER, "test")
        self.broker: Any = PaperBroker(self.folder / "exchange.db", "test", self.market, D(10_000), clock=self.market.clock)
        self.desk = Desk(self.store, self.broker, self.market, self.limits, self.folder, D(10_000), "EUR", self.market.clock)

    def restart(self) -> None:
        self.store.close()
        self.broker.close()
        self.open()

    @property
    def prices(self) -> dict[str, D]:
        return {BTC: self.market.mid}

    def buy(self, leg: str = "a", **changes: Any) -> Optional[Any]:
        intent = OrderIntent(self.desk.order_id("s", BTC, 1, leg), BTC, Side.BUY, OrderKind.LIMIT, D("0.02"), "s", "test", self.desk.now(),
                             limit_price=D(50_010), immediate_or_cancel=True, stop_price=D(47_000))
        return self.desk.submit(replace(intent, **changes), self.prices)


@pytest.fixture
def d(tmp_path: Path) -> Desks:
    return Desks(tmp_path)


def test_buy_protect_sell_and_the_books_agree_with_the_account(d: Desks) -> None:
    order = d.buy()
    assert order.state is OrderState.FILLED and order.settled
    d.desk.protect(BTC, 1, d.prices)
    (position,) = d.store.positions(d.prices)
    assert position.protected == position.quantity == D("0.02") and position.stop_price == D(47_000)
    d.desk.protect(BTC, 1, d.prices)
    assert d.store.count_stops(BTC) == 1  # already covered: nothing new is sent
    d.market.mid = D(52_000)
    assert d.desk.leave(BTC, D(1), 2, d.prices, "s", "signal over").state is OrderState.FILLED
    (trade,) = d.store.closed_trades()
    expected = D("0.02") * (51_995 - 50_005) - D("0.0009") * D("0.02") * (51_995 + 50_005)
    assert trade.result == expected
    assert d.broker.balances()["EUR"].total == d.desk.cash() == 10_000 + expected
    d.desk.reconcile()
    assert not d.store.issues() and not d.broker.open_orders()


def test_the_same_decision_is_never_ordered_twice(d: Desks) -> None:
    first = d.buy()
    assert d.buy() == first
    d.restart()
    assert d.buy().id == first.id and len(d.store.orders()) == 1 and d.store.fill_count() == 1


@pytest.mark.parametrize("arrived", [True, False])
def test_a_lost_answer_blocks_the_pair_until_the_order_was_looked_up(d: Desks, arrived: bool) -> None:
    real, sent = d.broker.place, []

    def lossy(order: OrderIntent) -> Any:
        sent.append(order)
        if arrived:
            real(order)
        raise OutcomeUnknown("answer lost")

    d.broker.place = lossy
    order = d.buy()
    assert order.state is OrderState.SUBMITTING and not order.settled
    assert d.buy("b") is None and len(sent) == 1
    assert "unknown outcome" in d.store.decisions()[0].refusals[0]
    d.restart()  # also after a crash at this point
    d.desk.sync()
    after = d.store.order(order.id)
    assert after.settled and after.state is (OrderState.FILLED if arrived else OrderState.REJECTED)
    assert d.store.holding(BTC).quantity == (D("0.02") if arrived else 0)
    d.desk.reconcile()
    assert not d.store.issues()


def test_errors_before_sending_end_the_order(d: Desks) -> None:
    for error in (AuthenticationFailed("bad key"), ExchangeUnavailable("no connection")):
        d.broker.place = lambda order, error=error: (_ for _ in ()).throw(error)
        order = d.buy(type(error).__name__)
        assert order.state is OrderState.REJECTED and order.settled


def test_a_crash_before_sending_leaves_no_order(d: Desks) -> None:
    intent = OrderIntent(d.desk.order_id("s", BTC, 1, "x"), BTC, Side.BUY, OrderKind.LIMIT, D("0.02"), "s", "test", d.desk.now(), limit_price=D(50_010))
    d.store.add_order(intent, D("0.0001"), d.desk.now())
    d.restart()
    d.desk.sync()
    assert d.store.order(intent.client_order_id).state is OrderState.CANCELLED


def test_partial_fills_are_booked_and_the_rest_is_cancelled(d: Desks) -> None:
    d.limits = RiskLimits(risk_per_trade=D("0.01"), max_depth_share=D(1))
    d.restart()
    d.market.depth = D("0.0150")
    order = d.buy(quantity=D("0.0150"))
    assert order.state is OrderState.FILLED
    assert d.buy("rest") is None  # a holding without a stop uses up the whole risk budget
    d.desk.protect(BTC, 1, d.prices)
    resting = d.buy("rest", quantity=D("0.0100"), limit_price=D(49_900), immediate_or_cancel=False)
    assert resting.state is OrderState.NEW and d.desk.cash() < 10_000 - 499
    d.broker.advance()
    assert d.broker.order(resting.venue_order_id).state is OrderState.NEW
    d.market.mid, d.market.depth = D(49_890), D("0.0040")
    d.broker.advance()
    d.desk.sync()
    half = d.store.order(resting.id)
    assert half.state is OrderState.PARTIALLY_FILLED and half.filled == D("0.0040")
    assert d.store.fills(resting.id)[0].fee == 0 and d.store.fills(resting.id)[0].maker  # resting orders are free
    assert d.desk.cancel(half)
    assert d.store.holding(BTC).quantity == order.filled + D("0.0040")
    d.desk.reconcile()
    assert not d.store.issues()


def test_a_stop_fires_on_a_low_between_two_checks_and_never_sells_better_than_its_price(d: Desks) -> None:
    d.buy()
    d.desk.protect(BTC, 1, d.prices)
    d.market.seconds += 600
    d.market.low = D(46_500)  # the market fell through the stop and came back
    d.broker.advance()
    d.desk.sync()
    (trade,) = d.store.closed_trades()
    assert trade.exit_price == D(47_000) and trade.result < 0
    d.desk.reconcile()
    assert not d.store.issues() and not d.store.positions()


def test_a_low_from_before_the_stop_does_not_count(d: Desks) -> None:
    d.buy()
    d.desk.protect(BTC, 1, d.prices)
    d.market.low = D(46_500)
    d.market.seconds += 20
    d.broker.advance()
    assert not d.store.closed_trades() and d.broker.open_orders()


def test_emergency_stop_blocks_everything_but_the_owners_sale(d: Desks) -> None:
    d.buy()
    killswitch.engage(d.folder, "test")
    assert d.buy("b") is None and "emergency stop" in d.store.decisions()[0].refusals[-1]
    assert d.desk.leave(BTC, D(1), 2, d.prices, "s", "signal") is None
    assert d.desk.leave(BTC, D(1), 3, d.prices, "s", "owner", by_owner=True).state is OrderState.FILLED


def test_the_maximum_drawdown_engages_the_emergency_stop(d: Desks) -> None:
    d.limits = RiskLimits(risk_per_trade=D("0.05"), max_per_coin=D(1), max_invested=D(1), max_depth_share=D(1))
    d.restart()
    d.desk.measure(d.prices)
    assert d.buy(quantity=D("0.15"), stop_price=D(49_000)).state is OrderState.FILLED
    d.market.mid = D(42_000)
    d.desk.measure(d.prices)
    assert killswitch.is_engaged(d.folder) and "drawdown" in killswitch.status(d.folder)[1]


def test_missing_money_or_prices_stop_new_purchases(d: Desks) -> None:
    d.buy()
    real = d.broker.balances
    d.broker.balances = lambda: {k: replace(v, available=v.available / 2) for k, v in real().items()}
    d.desk.reconcile()
    assert {i.subject for i in d.store.issues()} == {"BTC", "EUR"}
    assert d.buy("b") is None and any("reconciled" in x for x in d.store.decisions()[0].refusals)
    d.broker.balances = real
    d.desk.reconcile()
    assert not d.store.issues()
    d.market.down = True
    assert d.buy("c") is None and "missing data" in d.store.decisions()[0].refusals[0]


def test_risk_limits_shrink_or_refuse_orders(d: Desks) -> None:
    order = d.buy(quantity=D("0.5"))
    assert order.intent.quantity * (D(50_010) - 47_000 + (D(50_010) + 47_000) * D("0.0009")) <= 100  # 1% of 10,000
    assert d.buy("no stop", stop_price=None) is None and d.buy("market", kind=OrderKind.MARKET, limit_price=None) is None


def test_books_of_one_mode_cannot_be_opened_or_used_by_the_other(d: Desks) -> None:
    with pytest.raises(WrongDatabase):
        Store(d.folder / "books.db", Mode.LIVE, "test")
    with pytest.raises(WrongDatabase):
        Store(d.folder / "exchange.db", Mode.PAPER, "test")
    live = Store(d.folder / "live.db", Mode.LIVE, "test")
    with pytest.raises(ValueError, match="cannot be used"):
        Desk(live, d.broker, d.market, d.limits, d.folder, D(1), "EUR", d.market.clock)
