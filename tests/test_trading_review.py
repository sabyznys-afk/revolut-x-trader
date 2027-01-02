"""The findings of the adversarial review of 2027-01-02. Each of these failed before its fix."""

import io
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from revolut_x_trader.trading import __main__ as command
from revolut_x_trader.trading import killswitch, runner
from revolut_x_trader.trading.types import Book, ExchangeUnavailable, OrderKind, OrderState
from tests.test_trading_desk import BTC, Desks
from tests.test_trading_runner import Rising, config, machine


@pytest.fixture
def d(tmp_path: Path) -> Desks:
    return Desks(tmp_path)


def stops(d: Any) -> D:
    return sum((o.remaining for o in d.store.open_orders() if o.intent.kind is OrderKind.STOP), D(0))


def fail_once(target: Any, name: str, error: Exception) -> None:
    real, calls = getattr(target, name), []

    def wrapper(*a: Any, **k: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise error
        return real(*a, **k)

    setattr(target, name, wrapper)


def test_01_a_filled_order_whose_trades_are_listed_late_is_not_lost(d: Desks) -> None:
    fail_once(d.broker, "fills", ExchangeUnavailable("look again"))
    order = d.buy()
    assert order and order.state is OrderState.FILLED and not order.settled
    d.restart()
    d.desk.sync()
    assert d.store.holding(BTC).quantity == D("0.02")


def test_02_the_emergency_stop_leaves_and_places_protective_stops(d: Desks) -> None:
    d.buy()
    killswitch.engage(d.folder, "test")
    d.desk.protect(BTC, 1)
    assert stops(d) == D("0.02")
    assert d.desk.leave(BTC, D(1), 2, "s", "signal") is None and stops(d) == D("0.02")
    assert d.buy("b") is None


def test_03_a_failed_stop_is_placed_later_and_blocks_nothing_forever(d: Desks) -> None:
    d.buy()
    fail_once(d.broker, "place", ExchangeUnavailable("429"))
    d.desk.protect(BTC, 1)
    assert stops(d) == 0 and d.store.issues("unprotected")
    d.store.open_issue("balance", "ETH", "something else", d.desk.now())
    d.desk.protect(BTC, 2)
    assert stops(d) == D("0.02") and not d.store.issues("unprotected")
    d.store.open_issue("unprotected", BTC, "again", d.desk.now())
    d.desk.leave(BTC, D(1), 3, "s", "out")
    d.desk.reconcile()
    assert not d.store.issues("unprotected")


def test_04_nothing_is_ordered_while_an_ended_order_is_not_booked(d: Desks) -> None:
    real = d.broker.fills

    def late(_: str) -> Any:
        raise ExchangeUnavailable("look again")

    d.broker.fills = late
    assert d.buy().state is OrderState.FILLED and d.buy("b") is None
    d.broker.fills = real
    d.desk.sync()
    d.desk.protect(BTC, 1)
    d.market.mid = d.market.low = D(46_000)
    d.broker.fills = late
    d.market.seconds += 120
    d.broker.advance()
    d.desk.sync()
    assert d.desk.leave(BTC, D(1), 2, "s", "out") is None  # the stop has sold already
    d.broker.fills = real
    d.desk.sync()
    assert d.store.holding(BTC).quantity == 0 and len(d.store.closed_trades()) == 1


def test_05_below_the_planned_stop_the_holding_is_sold(d: Desks) -> None:
    d.buy()
    d.market.mid = D(46_000)
    d.desk.protect(BTC, 1)
    assert d.store.holding(BTC).quantity == 0


def test_06_a_clock_set_back_blocks_no_exit(d: Desks) -> None:
    d.buy()
    d.market.seconds += 3600
    d.desk.measure(d.prices)
    d.market.seconds -= 3600
    d.desk.protect(BTC, 1)
    assert stops(d) == D("0.02") and d.buy("b") is None
    assert d.desk.leave(BTC, D(1), 2, "s", "out")
    assert d.store.holding(BTC).quantity == 0


class OneDead(Rising):
    dead = ""

    def book(self, symbol: str) -> Book:
        if symbol == self.dead:
            raise ExchangeUnavailable("the order book is empty on one side")
        return super().book(symbol)


def test_07_one_coin_without_a_book_does_not_hold_back_the_others(tmp_path: Path) -> None:
    market = OneDead()
    r = machine(config(tmp_path), market)
    r.cycle()
    market.dead, market.trend = "ETH-EUR", -0.004
    market.seconds += 86_400
    assert r.cycle()["problems"]
    assert r.store.holding("BTC-EUR").quantity == 0


def sell_all(c: runner.Config, market: Rising, monkeypatch: pytest.MonkeyPatch) -> int:
    def wait(seconds: float) -> None:
        market.seconds += seconds

    real = runner.open_account
    monkeypatch.setattr(command.runner, "open_account", lambda c, m, **k: real(c, m, market.clock, **k))
    monkeypatch.setattr(command, "RevolutXClient", lambda: None)
    monkeypatch.setattr(command, "RevolutXMarketData", lambda _: market)
    monkeypatch.setattr(command.time, "sleep", wait)
    monkeypatch.setattr(runner.Runner.__init__, "__defaults__", (market.clock,))
    monkeypatch.setattr("sys.stdin", io.StringIO("SELL\n"))
    return command.sell_all(c)


def test_08_sell_all_finishes_in_a_thin_market(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market, c = Rising(), config(tmp_path)
    r = machine(c, market)
    r.cycle()
    market.depth = D("0.02")
    assert sell_all(c, market, monkeypatch) == 0
    assert not r.store.positions() and killswitch.is_engaged(c.folder)


def test_08_sell_all_hands_over_to_the_running_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market, c = Rising(), config(tmp_path)
    r = machine(c, market)
    r.cycle()
    with runner.only_one(c.folder):
        assert sell_all(c, market, monkeypatch) == 1  # nobody runs cycles in this test, so it cannot be finished
        assert r.cycle()["problems"] == []
    assert not r.store.positions() and not (c.folder / runner.SELL_ALL).exists()


def test_09_a_broken_strategy_does_not_end_the_supervision(tmp_path: Path) -> None:
    market = Rising()
    r = machine(config(tmp_path), market)
    r.cycle()
    market.seconds += 86_400
    for bad in (lambda *a, **k: None, lambda *a, **k: [][0], lambda bars, ok: bars.close * float("inf"), lambda bars, ok: bars.close * 0 - 1):
        r.build = bad
        assert len(r.cycle()["problems"]) == 1
    fail_once(r.desk, "sync", RuntimeError("books"))
    assert any("books" in p for p in r.cycle()["problems"])
    assert all(p.protected == p.quantity for p in r.store.positions())


def test_10_the_state_folder_does_not_depend_on_where_the_command_was_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = Path(__file__).parents[1]
    monkeypatch.chdir(tmp_path)
    assert runner.load_config(project / "config" / "platform.yaml").state_folder == project / "data" / "platform"


def test_11_a_fall_during_the_decision_counts_for_the_next_purchase(tmp_path: Path) -> None:
    market = Rising()
    r = machine(config(tmp_path), market)
    r.build = lambda bars, ok: np.array([[0.3, 0.0]])
    r.cycle()
    assert r.store.holding("BTC-EUR").quantity > 0
    market.seconds += 86_400
    r.build = lambda bars, ok: np.array([[0.3, 0.3]])
    decide = r.decide

    def slow(close: int) -> Any:
        made = decide(close)
        market.mid = D(41_000)
        return made

    r.decide = slow  # type: ignore[method-assign]
    r.cycle()
    assert r.store.holding("ETH-EUR").quantity == 0
    assert any("daily loss" in reason for x in r.store.decisions() for reason in x.refusals)


class Gap(Rising):
    gap = False

    def candles(self, symbol: str, minutes: int, since_ms: int, until_ms: int) -> Any:
        rows = super().candles(symbol, minutes, since_ms, until_ms)
        return rows[:-1] if self.gap and minutes == 1440 and symbol == "ETH-EUR" else rows


def test_12_a_missing_candle_sells_nothing(tmp_path: Path) -> None:
    market = Gap()
    r = machine(config(tmp_path), market)
    r.cycle()
    market.gap = True
    market.seconds += 86_400
    assert "missing" in r.cycle()["problems"][0]  # first wait for it
    market.seconds += 2 * 3600
    assert r.cycle()["problems"] == [] and r.store.holding("ETH-EUR").quantity > 0


def test_13_an_exit_is_repeated_until_nothing_is_left(tmp_path: Path) -> None:
    market = Rising()
    r = machine(config(tmp_path), market)
    r.cycle()
    market.depth, market.trend = D("0.01"), -0.004
    market.seconds += 86_400
    for _ in range(6):
        r.cycle()
        market.seconds += 700
    assert not [p for p in r.store.positions() if r.desk.sellable(p.symbol)]


def test_a_coin_is_not_bought_back_after_its_stop(tmp_path: Path) -> None:
    market = Rising()
    r = machine(config(tmp_path), market)
    r.build = lambda bars, ok: np.array([[0.3, 0.0]])
    r.cycle()
    assert r.store.positions()
    market.mid = market.low = D(30_000)
    market.seconds += 600
    r.cycle()
    market.mid = market.low = D(50_000)
    for _ in range(3):
        market.seconds += 86_400
        r.cycle()
    assert not r.store.positions()
    market.seconds += 3 * 86_400
    r.cycle()
    assert not r.store.issues("unprotected")


class Crash(BaseException):
    pass


def test_a_crash_at_any_moment_of_a_purchase_leaves_books_and_account_equal(tmp_path: Path) -> None:
    places = [("store", n) for n in ("add_decision", "add_order", "update_order", "add_fill")] + [("broker", n) for n in ("place", "fills")]
    crashed = 0
    for number in range(40):
        folder = tmp_path / str(number)
        folder.mkdir()
        d, calls = Desks(folder), [0]

        def arm(target: Any, name: str, limit: int = number, calls: list[int] = calls) -> None:
            real = getattr(target, name)

            def wrapper(*a: Any, **k: Any) -> Any:
                calls[0] += 1
                if calls[0] == 2 * limit + 1:
                    raise Crash
                answer = real(*a, **k)
                calls[0] += 1
                if calls[0] == 2 * limit + 2 and limit % 2:
                    raise Crash
                return answer

            setattr(target, name, wrapper)

        for part, name in places:
            arm(getattr(d, part), name)
        try:
            d.buy()
        except Crash:
            crashed += 1
        d.restart()
        d.market.seconds += 600
        d.desk.sync()
        d.buy()  # the loop repeats the same decision
        d.desk.protect(BTC, 1)
        d.desk.reconcile()
        balances = d.broker.balances()
        held = d.store.holding(BTC).quantity
        assert held in (0, D("0.02")) and held == (balances["BTC"].total if "BTC" in balances else 0), number
        assert d.desk.cash() == balances["EUR"].total and not d.store.issues() and stops(d) == held, number
    assert crashed >= 8
