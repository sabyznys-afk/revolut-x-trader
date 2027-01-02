"""Every single limit: one purchase that is fine, and one change at a time that must shrink or refuse it. Then the emergency stop."""

from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from revolut_x_trader.trading import killswitch
from revolut_x_trader.trading.risk import ClosedTrade, EquityPoint, RiskGate, RiskLimits, RiskVerdict, loss_state, position_size
from revolut_x_trader.trading.types import AccountView, Book, Level, Mode, OrderIntent, OrderKind, PairRules, PositionView, Side, Ticker

NOW = 1_800_000_000_000
DAY = 86_400_000
LIMITS = RiskLimits.model_validate({})
RULES = PairRules("BTC-EUR", "BTC", "EUR", D("0.00001"), D(1), D("0.0001"), D(100), D(1), D(1_000_000))
BOOK = Book("BTC-EUR", (Level(D(50_000), D(9)),), (Level(D(50_010), D(9)),), NOW)
TICKER = Ticker("BTC-EUR", D(50_000), D(50_010), D(50_005), None, D(90_000_000), NOW)
ACCOUNT = AccountView("EUR", D(10_000), {}, (), D(10_000), D(10_000), 0, 0, NOW)
BUY = OrderIntent("id-1", "BTC-EUR", Side.BUY, OrderKind.LIMIT, D("0.01"), "s", "r", NOW, limit_price=D(50_010), stop_price=D(48_000))


def holding(symbol: str, value: int) -> PositionView:
    return PositionView(symbol, D(1), D(value), D(value), D(value) * D("0.99"))


def gate(intent: OrderIntent = BUY, account: AccountView = ACCOUNT, book: Any = BOOK, ticker: Any = TICKER, rules: Any = RULES, limits: RiskLimits = LIMITS,
         mode: Mode = Mode.PAPER) -> RiskVerdict:
    return RiskGate(mode).check(intent, account, book, ticker, rules, limits, NOW)


def test_a_reasonable_purchase_passes_whole() -> None:
    verdict = gate()
    assert verdict.approved and verdict.quantity == D("0.01") and not verdict.reasons


REFUSED: dict[str, dict[str, Any]] = {
    "daily loss": {"account": replace(ACCOUNT, day_start_equity=D(10_205))},
    "drawdown": {"account": replace(ACCOUNT, peak_equity=D(11_112))},
    "losing streak": {"account": replace(ACCOUNT, consecutive_losses=4)},
    "orders today": {"account": replace(ACCOUNT, orders_today=50)},
    "positions": {"account": replace(ACCOUNT, positions={s: holding(s, 500) for s in ("A-EUR", "B-EUR", "C-EUR")})},
    "reconciled": {"account": replace(ACCOUNT, reconciled=False)},
    "account age": {"account": replace(ACCOUNT, time_ms=NOW - 11_000)},
    "account numbers": {"account": replace(ACCOUNT, cash=D("NaN"))},
    "order book": {"book": replace(BOOK, time_ms=NOW - 11_000)},
    "ticker": {"ticker": replace(TICKER, volume_24h_quote=D("NaN"))},
    "turnover": {"ticker": replace(TICKER, volume_24h_quote=D(10))},
    "spread": {"book": replace(BOOK, bids=(Level(D(49_850), D(9)),))},
    "price against mid": {"intent": replace(BUY, limit_price=D(50_200))},
    "planned stop": {"intent": replace(BUY, stop_price=None)},
    "stop below price": {"intent": replace(BUY, stop_price=D(50_001))},
    "limit order": {"intent": replace(BUY, kind=OrderKind.MARKET, limit_price=None)},
    "pair active": {"rules": replace(RULES, active=False)},
    "new order": {"account": replace(ACCOUNT, open_orders=(BUY,))},
    "owner limits": {"mode": Mode.LIVE},
    "smallest order": {"intent": replace(BUY, quantity=D("0.00001"))},
}


@pytest.mark.parametrize("rule", REFUSED)
def test_refused(rule: str) -> None:
    verdict = gate(**REFUSED[rule])
    assert not verdict.approved and verdict.quantity == 0
    assert any(reason.startswith(rule) for reason in verdict.reasons), verdict.reasons


SHRUNK: dict[str, dict[str, Any]] = {
    "risk per trade": {"intent": replace(BUY, quantity=D("0.03"))},
    "value per coin": {"intent": replace(BUY, quantity=D("0.05"), stop_price=D(49_990))},
    "total invested": {"account": replace(ACCOUNT, cash=D(3_200), positions={"A-EUR": holding("A-EUR", 6_800)})},
    "cash": {"account": replace(ACCOUNT, cash=D(300), day_start_equity=D(9_800), peak_equity=D(9_800),
                                positions={"A-EUR": holding("A-EUR", 9_500)}), "limits": RiskLimits(max_invested=D(1))},
    "book depth": {"book": replace(BOOK, asks=(Level(D(50_010), D("0.05")),))},
    "order value": {"limits": RiskLimits(max_order_value=D(100))},
}


@pytest.mark.parametrize("rule", SHRUNK)
def test_shrunk(rule: str) -> None:
    verdict = gate(**SHRUNK[rule])
    asked = SHRUNK[rule].get("intent", BUY).quantity
    assert verdict.approved and 0 < verdict.quantity < asked, verdict.reasons
    assert any(reason.startswith(rule) for reason in verdict.reasons), verdict.reasons


def test_no_loss_limit_ever_blocks_an_exit() -> None:
    ruined = replace(ACCOUNT, cash=D(0), positions={"BTC-EUR": PositionView("BTC-EUR", D("0.1"), D(50_000), D(50_000))}, day_start_equity=D(50_000), peak_equity=D(50_000),
                     consecutive_losses=99, orders_today=999)
    sale = OrderIntent("id-2", "BTC-EUR", Side.SELL, OrderKind.MARKET, D("0.1"), "s", "r", NOW)
    assert gate(sale, ruined, book=None, ticker=None).quantity == D("0.1")
    assert gate(replace(sale, quantity=D("0.5")), ruined, book=None, ticker=None).quantity == D("0.1")  # never more than is held


def test_position_size_loses_what_was_planned() -> None:
    quantity = position_size(D(10_000), D(50_000), D(45_000), LIMITS, RULES)
    fees = quantity * D(95_000) * LIMITS.fee_bps / 10_000
    assert D(49) < quantity * D(5_000) + fees <= D(50)
    assert position_size(D(10_000), D(50_000), D(51_000), LIMITS, RULES) == 0


def test_losses_are_measured_from_the_stored_history() -> None:
    midnight = NOW - NOW % DAY
    points = [EquityPoint(midnight - DAY, D(12_000)), EquityPoint(midnight - 1000, D(10_000)), EquityPoint(NOW - 1000, D(9_700)), EquityPoint(NOW, D(10_700), D(1_000))]
    state = loss_state(points, [ClosedTrade(NOW - k, D(-5)) for k in (3, 2, 1)], LIMITS, NOW)
    assert state.consecutive_losses == 3
    assert state.day_start_equity / D(10_700) > D("1.03")  # the deposit does not hide the loss of the day
    assert state.peak_equity / D(10_700) > D("1.23")
    with pytest.raises(ValueError):
        loss_state([], [], LIMITS, NOW)


def test_the_emergency_stop_is_a_file_and_fails_safe(tmp_path: Path) -> None:
    assert not killswitch.is_engaged(tmp_path)
    assert killswitch.main(["engage", "test", "--folder", str(tmp_path)]) == 0
    assert killswitch.status(tmp_path)[0] and "test" in killswitch.status(tmp_path)[1]
    assert killswitch.allows(tmp_path, reduces_holding=True, requested_by_owner=True)
    assert not killswitch.allows(tmp_path, reduces_holding=True, requested_by_owner=False)
    with pytest.raises(ValueError):
        killswitch.release(tmp_path, "yes")
    killswitch.release(tmp_path, killswitch.CONFIRMATION)
    assert not killswitch.is_engaged(tmp_path)
    (tmp_path / "trading_stop.txt").write_text("")  # made by hand, by somebody in a hurry
    assert killswitch.is_engaged(tmp_path)
    assert killswitch.is_engaged(tmp_path / "gone")  # an unreadable folder counts as engaged
