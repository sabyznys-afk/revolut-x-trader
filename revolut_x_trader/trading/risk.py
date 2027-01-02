"""The rules between every strategy and the exchange.

RiskGate.check approves an order, makes it smaller or refuses it. It is a pure function: no database, network, clock or
model. Whatever is missing, malformed or not understood leads to a refusal.

What the gate relies on, because it cannot see it:
- AccountView.cash is already reduced by every open buy order, including orders with an unknown outcome (SUBMITTING).
- AccountView.open_orders holds every order that is not final, protective stops included. Coins reserved by a stop cannot
  be sold a second time, so the stop has to be cancelled before another sell order for the same coins.
- day_start_equity, peak_equity and consecutive_losses come from loss_state().
- killswitch.allows() is asked immediately before sending, and stop_on_drawdown() after every new equity value.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, Context, Decimal, DivisionByZero, InvalidOperation, Overflow, localcontext
from typing import Annotated, Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from revolut_x_trader.trading import killswitch
from revolut_x_trader.trading.types import (
    BPS,
    AccountView,
    Book,
    Mode,
    OrderIntent,
    OrderKind,
    PairRules,
    RiskVerdict,
    Side,
    Ticker,
)

ZERO = Decimal(0)
DAY_MS = 86_400_000
CLOCK_SKEW_MS = 2_000  # data may carry a time this far in the future before it counts as wrong
DUST = Decimal("0.0001")  # a remainder below this share of equity does not occupy one of the position slots
_MATH = Context(prec=60, rounding=ROUND_DOWN, traps=[InvalidOperation, DivisionByZero, Overflow])

Share = Annotated[Decimal, Field(gt=0, le=1)]


class RiskLimits(BaseModel):
    """Shares are fractions of the capital: the equity, or max_capital if that is smaller."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    risk_per_trade: Decimal = Field(Decimal("0.005"), gt=0, le=Decimal("0.05"))  # lost if the stop is hit, fees included
    max_per_coin: Share = Decimal("0.20")
    max_invested: Share = Decimal("0.70")
    max_positions: int = Field(3, ge=1, le=20)
    max_daily_loss: Decimal = Field(Decimal("0.02"), gt=0, le=Decimal("0.20"))  # since 00:00 UTC
    max_drawdown: Decimal = Field(Decimal("0.10"), gt=0, le=Decimal("0.50"))  # below the highest equity
    max_losing_streak: int = Field(4, ge=1, le=20)
    losing_streak_pause_hours: int = Field(24, ge=1, le=720)
    min_turnover_24h: Decimal = Field(Decimal(250_000), ge=0)  # quote currency
    max_depth_share: Share = Decimal("0.10")
    depth_within_bps: Decimal = Field(Decimal(25), gt=0, le=100)
    max_spread_bps: Decimal = Field(Decimal(25), gt=0, le=200)
    max_data_age_seconds: int = Field(10, ge=1, le=60)
    max_through_mid_bps: Decimal = Field(Decimal(20), ge=0, le=100)
    max_orders_per_day: int = Field(50, ge=1, le=1000)
    fee_bps: Decimal = Field(Decimal(9), ge=0, le=100)  # assumed for every fill
    # None = the owner has not set them. Live trading needs both.
    max_order_value: Optional[Decimal] = Field(None, gt=0)
    max_capital: Optional[Decimal] = Field(None, gt=0)

    def missing_for_live(self) -> list[str]:
        return [name for name in ("max_order_value", "max_capital") if getattr(self, name) is None]

    def capital(self, equity: Decimal) -> Decimal:
        return equity if self.max_capital is None else min(equity, self.max_capital)


def _positive(value: Any) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value > 0


def _amount(value: Any) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value >= 0


def _count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _coin(symbol: str) -> str:
    return symbol.split("-")[0]


def _show(value: Decimal) -> str:
    return f"{value:.10g}"


def _loss_per_coin(price: Decimal, stop: Decimal, limits: RiskLimits) -> Decimal:
    """Bought at `price` and sold at `stop`, with a fee on both."""
    return price - stop + (price + stop) * limits.fee_bps / BPS


def _rules_valid(rules: Any) -> bool:
    return (
        isinstance(rules, PairRules)
        and rules.symbol == f"{rules.base}-{rules.quote}"
        and _positive(rules.base_step)
        and _positive(rules.price_step)
        and _amount(rules.min_base)
        and _amount(rules.min_quote)
        and rules.max_base > 0  # may be infinite; NaN raises
        and rules.max_quote > 0
    )


def _time_problem(time_ms: Any, now_ms: int, limits: RiskLimits) -> str:
    if not _count(time_ms):
        return "has no valid time"
    age = now_ms - time_ms
    if age > limits.max_data_age_seconds * 1000 or age < -CLOCK_SKEW_MS:
        return f"is {age} ms old, limit {limits.max_data_age_seconds * 1000}"
    return ""


def _book_problem(book: Any, symbol: str, now_ms: int, limits: RiskLimits) -> str:
    if not isinstance(book, Book) or book.symbol != symbol:
        return "is missing or for another pair"
    if not all(_positive(x.price) and _positive(x.quantity) for x in (*book.bids, *book.asks)):
        return "contains an invalid number"
    if not book.valid:
        return "is empty on one side or crossed"
    bids, asks = [x.price for x in book.bids], [x.price for x in book.asks]
    if bids != sorted(bids, reverse=True) or asks != sorted(asks):
        return "is not sorted"
    return _time_problem(book.time_ms, now_ms, limits)


def _ticker_problem(ticker: Any, symbol: str, now_ms: int, limits: RiskLimits) -> str:
    if not isinstance(ticker, Ticker) or ticker.symbol != symbol:
        return "is missing or for another pair"
    if not (_positive(ticker.bid) and _positive(ticker.ask) and _amount(ticker.volume_24h_quote)):
        return "contains an invalid number"
    return _time_problem(ticker.time_ms, now_ms, limits)


def _account_problem(account: AccountView) -> str:
    """Everything that is added up for a buy has to be a real number in the account currency."""
    numbers = _amount(account.cash) and _positive(account.day_start_equity) and _positive(account.peak_equity)
    if not (numbers and _count(account.consecutive_losses) and _count(account.orders_today)):
        return "contains an invalid number"
    for symbol, p in account.positions.items():
        if p.symbol != symbol or "-" not in symbol or not _amount(p.quantity):
            return f"has an invalid position {symbol}"
        if p.quantity > 0 and not (_positive(p.market_price) and _positive(p.average_price)):
            return f"has no price for {symbol}"
        if p.stop_price is not None and not _positive(p.stop_price):
            return f"has an invalid stop for {symbol}"
    for o in account.open_orders:
        if o.side is Side.BUY and not (_amount(o.quantity) and _positive(o.limit_price)):
            return f"has an open buy order of unknown cost in {o.symbol}"
        if o.side is Side.BUY and not o.symbol.endswith("-" + account.currency):
            return f"has an open buy order in another currency: {o.symbol}"
        if o.side is Side.BUY and o.stop_price is not None and not _positive(o.stop_price):
            return f"has an open buy order with an invalid stop in {o.symbol}"
    return ""


def drawdown_reached(account: AccountView, limits: RiskLimits) -> bool:
    with localcontext(_MATH):
        return account.peak_equity - account.equity >= limits.max_drawdown * limits.capital(account.peak_equity)


def stop_on_drawdown(folder: str | os.PathLike[str], account: AccountView, limits: RiskLimits) -> bool:
    """Call after every new equity value. Engages the emergency stop at the maximum drawdown; True if it did."""
    if not drawdown_reached(account, limits):
        return False
    with localcontext(_MATH):
        most = limits.max_drawdown * limits.capital(account.peak_equity)
        text = f"equity {_show(account.equity)}, highest {_show(account.peak_equity)}, allowed loss {_show(most)}"
    killswitch.engage(folder, "maximum drawdown reached: " + text)
    return True


@dataclass
class _Sheet:
    """Collects one verdict. An order is approved only if the last rule was reached and nothing refused."""

    asked: Decimal = ZERO
    most: Decimal = ZERO
    refused: bool = False
    finished: bool = False
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, str] = field(default_factory=dict)

    def need(self, rule: str, ok: bool, measured: str) -> bool:
        self.checks[rule] = measured
        if ok is not True:
            self.refused = True
            self.reasons.append(f"{rule}: {measured}")
        return ok is True

    def cap(self, rule: str, most: Decimal, measured: str) -> None:
        """The order may be at most this large."""
        most = max(most, ZERO)
        self.checks[rule] = f"{measured}; asked {_show(self.asked)}, allowed {_show(most)}"
        if most < self.asked:
            self.reasons.append(f"{rule}: {self.checks[rule]}")
        self.most = min(self.most, most)


@dataclass(frozen=True)
class RiskGate:
    """`mode` is LIVE unless said otherwise, so that forgetting it gives the strictest gate."""

    mode: Mode = Mode.LIVE

    def check(
        self,
        intent: OrderIntent,
        account: Optional[AccountView],
        book: Optional[Book],
        ticker: Optional[Ticker],
        rules: Optional[PairRules],
        limits: RiskLimits,
        now_ms: int,
    ) -> RiskVerdict:
        sheet = _Sheet()
        quantity = ZERO
        with localcontext(_MATH):
            try:
                quantity = self._judge(sheet, intent, account, book, ticker, rules, limits, now_ms)
            except Exception as exc:  # a rule that cannot be evaluated refuses
                sheet.need("readable data", False, f"{type(exc).__name__}: {exc}")
        approved = sheet.finished and not sheet.refused
        return RiskVerdict(approved, quantity if approved else ZERO, tuple(sheet.reasons), sheet.checks)

    def _judge(
        self,
        sheet: _Sheet,
        intent: OrderIntent,
        account: Optional[AccountView],
        book: Optional[Book],
        ticker: Optional[Ticker],
        rules: Optional[PairRules],
        limits: RiskLimits,
        now_ms: int,
    ) -> Decimal:
        sheet.need("mode", self.mode in (Mode.PAPER, Mode.LIVE), str(getattr(self.mode, "value", self.mode)))
        # Exact types: a plain "buy" would pass for a sell in an `is` comparison.
        known = isinstance(intent.side, Side) and isinstance(intent.kind, OrderKind) and bool(intent.client_order_id)
        sheet.need("order", known and _positive(intent.quantity), f"{intent.side} {intent.kind} {intent.quantity}")
        sheet.need("time", _count(now_ms) and now_ms > 0, f"now {now_ms}")
        if not sheet.need("account", isinstance(account, AccountView), "present" if account else "missing"):
            return ZERO
        pair_known = rules is not None and _rules_valid(rules) and rules.symbol == intent.symbol
        if not sheet.need("pair rules", pair_known, f"for {getattr(rules, 'symbol', None)}, order for {intent.symbol}"):
            return ZERO
        if sheet.refused:
            return ZERO
        assert account is not None and rules is not None
        sheet.asked = sheet.most = intent.quantity
        sheet.need("pair active", rules.active, str(rules.active))
        repeated = any(o.client_order_id == intent.client_order_id for o in account.open_orders)
        sheet.need("new order", not repeated, f"order id already open: {repeated}")

        if intent.side is Side.BUY:
            price = self._judge_buy(sheet, intent, account, book, ticker, rules, limits, now_ms)
            if price is None:
                return ZERO
        else:
            price = self._judge_sell(sheet, intent, account, book, rules, limits, now_ms)

        sheet.cap("largest order", rules.max_base, f"pair maximum {_show(rules.max_base)}")
        if price is not None:
            sheet.cap("largest order value", rules.max_quote / price, f"pair maximum {_show(rules.max_quote)}")
        quantity = rules.quantity(sheet.most)
        if quantity < intent.quantity and not sheet.reasons:
            sheet.reasons.append(f"quantity step: rounded down to a multiple of {_show(rules.base_step)}")
        enough = quantity > 0 and quantity >= rules.min_base and (price is None or quantity * price >= rules.min_quote)
        least = f"{_show(quantity)}, minimum {_show(rules.min_base)} worth {_show(rules.min_quote)}"
        sheet.need("smallest order", enough, least)
        sheet.finished = True
        return quantity

    def _judge_sell(
        self, sheet: _Sheet, intent: OrderIntent, account: AccountView, book: Optional[Book], rules: PairRules,
        limits: RiskLimits, now_ms: int,
    ) -> Optional[Decimal]:
        """Only what is held and not already offered. Loss limits do not apply: they must never block an exit."""
        position = account.positions.get(intent.symbol)
        held = position.quantity if position is not None and position.symbol == intent.symbol else ZERO
        offered = [o.quantity for o in account.open_orders if o.side is not Side.BUY and _coin(o.symbol) == rules.base]
        if not sheet.need("holding", _amount(held) and all(map(_amount, offered)), f"{held} held, {offered} on sale"):
            return None
        on_sale = sum(offered, ZERO)
        sheet.cap("holding", held - on_sale, f"{_show(held)} held, {_show(on_sale)} already on sale")
        if intent.kind is OrderKind.MARKET:
            return None  # the protective exit: possible without a usable book, and it can only reduce the holding

        problem = _time_problem(account.time_ms, now_ms, limits)
        sheet.need("account age", not problem, problem or "fresh")
        if intent.kind is OrderKind.LIMIT:  # a stop only protects, so a difference somewhere else must not prevent it
            sheet.need("reconciled", account.reconciled, str(account.reconciled))
        problem = _book_problem(book, intent.symbol, now_ms, limits)
        if not sheet.need("order book", not problem, problem or "valid and fresh"):
            return None
        assert book is not None
        price = intent.limit_price if intent.kind is OrderKind.LIMIT else intent.trigger_price
        if not sheet.need("price", _positive(price), str(price)):
            return None
        assert price is not None
        sheet.need("price step", price == rules.price(price, Side.SELL), f"{price}, step {rules.price_step}")
        if intent.kind is OrderKind.LIMIT:
            lowest = book.mid * (1 - limits.max_through_mid_bps / BPS)
            sheet.need("price against mid", price >= lowest, f"{price}, lowest {_show(lowest)}")
        else:
            # At or above the market it would sell at once instead of protecting.
            bid = book.bids[0].price
            sheet.need("stop below market", price < bid, f"{price}, best bid {bid}")
        return price

    def _judge_buy(
        self, sheet: _Sheet, intent: OrderIntent, account: AccountView, book: Optional[Book], ticker: Optional[Ticker],
        rules: PairRules, limits: RiskLimits, now_ms: int,
    ) -> Optional[Decimal]:
        # Without a limit price nobody knows what the order will cost.
        price, stop = intent.limit_price, intent.stop_price
        sheet.need("limit order", intent.kind is OrderKind.LIMIT and _positive(price), f"{intent.kind.value} at {price}")
        sheet.need("planned stop", _positive(stop), str(stop))
        problem = _time_problem(account.time_ms, now_ms, limits)
        sheet.need("account age", not problem, problem or "fresh")
        sheet.need("reconciled", account.reconciled, str(account.reconciled))
        currency = f"{account.currency}, pair in {rules.quote}"
        sheet.need("account currency", account.currency == rules.quote, currency)
        problem = _account_problem(account)
        sheet.need("account numbers", not problem, problem or "valid")
        book_problem = _book_problem(book, intent.symbol, now_ms, limits)
        sheet.need("order book", not book_problem, book_problem or "valid and fresh")
        ticker_problem = _ticker_problem(ticker, intent.symbol, now_ms, limits)
        sheet.need("ticker", not ticker_problem, ticker_problem or "valid and fresh")
        if self.mode is Mode.LIVE:
            missing = limits.missing_for_live()
            sheet.need("owner limits", not missing, f"not set: {', '.join(missing)}" if missing else "set")
        if sheet.refused:
            return None
        assert price is not None and stop is not None and book is not None and ticker is not None
        sheet.need("price step", price == rules.price(price, Side.BUY), f"{price}, step {rules.price_step}")
        # A stop at or above the best bid would sell again at once.
        bid = book.bids[0].price
        if not sheet.need("stop below price", stop < min(price, bid), f"stop {stop}, price {price}, best bid {bid}"):
            return None

        # Market
        highest = book.mid * (1 + limits.max_through_mid_bps / BPS)
        sheet.need("price against mid", price <= highest, f"{price}, highest {_show(highest)}")
        spread = f"{_show(book.spread_bps)} bps, limit {limits.max_spread_bps}"
        sheet.need("spread", book.spread_bps <= limits.max_spread_bps, spread)
        turnover = f"{_show(ticker.volume_24h_quote)}, minimum {_show(limits.min_turnover_24h)}"
        sheet.need("turnover", ticker.volume_24h_quote >= limits.min_turnover_24h, turnover)

        # Losses and activity
        equity = account.equity
        if not sheet.need("equity", equity > 0, _show(equity)):
            return None
        lost = account.day_start_equity - equity
        most = limits.max_daily_loss * limits.capital(account.day_start_equity)
        sheet.need("daily loss", lost < most, f"{_show(lost)}, limit {_show(most)}")
        lost = account.peak_equity - equity
        most = limits.max_drawdown * limits.capital(account.peak_equity)
        sheet.need("drawdown", not drawdown_reached(account, limits), f"{_show(lost)}, limit {_show(most)}")
        losses = account.consecutive_losses
        sheet.need("losing streak", losses < limits.max_losing_streak, f"{losses}, limit {limits.max_losing_streak}")
        orders = account.orders_today
        sheet.need("orders today", orders < limits.max_orders_per_day, f"{orders}, limit {limits.max_orders_per_day}")

        # Holdings, with every open buy order counted as filled. Open sell orders free nothing until they are.
        capital = limits.capital(equity)
        held = [p for p in account.positions.values() if p.quantity > 0]
        buying = [o for o in account.open_orders if o.side is Side.BUY]
        cost = [(o, o.quantity * (o.limit_price or ZERO)) for o in buying]
        occupied = {_coin(p.symbol) for p in held if p.value >= DUST * equity} | {_coin(o.symbol) for o in buying}
        slots = len(occupied | {rules.base})
        sheet.need("positions", slots <= limits.max_positions, f"{slots} with this order, limit {limits.max_positions}")

        in_coin = sum((p.value for p in held if _coin(p.symbol) == rules.base), ZERO)
        in_coin += sum((c for o, c in cost if _coin(o.symbol) == rules.base), ZERO)
        most = limits.max_per_coin * capital
        sheet.cap("value per coin", (most - in_coin) / price, f"{_show(in_coin)} committed, limit {_show(most)}")
        invested = account.invested + sum((c for _, c in cost), ZERO)
        most = limits.max_invested * capital
        sheet.cap("total invested", (most - invested) / price, f"{_show(invested)} committed, limit {_show(most)}")

        # One trade = everything held and ordered in one coin, so that splitting an order does not split its risk.
        # Without a stop the whole value counts as at risk.
        at_risk = ZERO
        for p in held:
            if _coin(p.symbol) == rules.base:
                at_risk += p.quantity * max(ZERO, _loss_per_coin(p.average_price, p.stop_price or ZERO, limits))
        for o in buying:
            if _coin(o.symbol) == rules.base:
                at_risk += o.quantity * max(ZERO, _loss_per_coin(o.limit_price or ZERO, o.stop_price or ZERO, limits))
        most = limits.risk_per_trade * capital
        allowed = (most - at_risk) / _loss_per_coin(price, stop, limits)
        sheet.cap("risk per trade", allowed, f"{_show(at_risk)} at risk already, limit {_show(most)}")

        fee = limits.fee_bps / BPS
        free = account.cash - sum((c for _, c in cost), ZERO) * fee
        sheet.cap("cash", free / (price * (1 + fee)), f"{_show(free)} free after fees")
        depth = book.depth_quote(Side.BUY, limits.depth_within_bps)
        waiting = sum((c for o, c in cost if o.symbol == intent.symbol), ZERO)
        most = limits.max_depth_share * depth
        text = f"{_show(depth)} within {limits.depth_within_bps} bps, limit {_show(most)}, {_show(waiting)} ordered"
        sheet.cap("book depth", (most - waiting) / price, text)
        if limits.max_order_value is not None:
            sheet.cap("order value", limits.max_order_value / price, f"limit {_show(limits.max_order_value)}")
        return price


def position_size(equity: Decimal, entry: Decimal, stop: Decimal, limits: RiskLimits, rules: PairRules) -> Decimal:
    """Base quantity that loses `risk_per_trade` if the stop is hit, within the caps of an otherwise empty account.

    Zero if the inputs make no sense or the result is below the exchange minimum. The gate still has the last word.
    """
    if not (_positive(equity) and _positive(entry) and _positive(stop) and stop < entry and _rules_valid(rules)):
        return ZERO
    with localcontext(_MATH):
        capital = limits.capital(equity)
        value = min(
            capital * min(limits.max_per_coin, limits.max_invested),
            equity / (1 + limits.fee_bps / BPS),
            rules.max_quote,
        )
        if limits.max_order_value is not None:
            value = min(value, limits.max_order_value)
        by_risk = limits.risk_per_trade * capital / _loss_per_coin(entry, stop, limits)
        quantity = rules.quantity(min(by_risk, value / entry, rules.max_base))
        return quantity if quantity >= rules.min_base and quantity * entry >= rules.min_quote else ZERO


@dataclass(frozen=True)
class EquityPoint:
    """One stored measurement of the account. Store one before and one after every deposit or withdrawal."""

    time_ms: int
    equity: Decimal
    net_deposits: Decimal = ZERO  # all deposits minus all withdrawals up to this moment


@dataclass(frozen=True)
class ClosedTrade:
    closed_ms: int
    profit: Decimal  # after all fees


@dataclass(frozen=True)
class LossState:
    """The three loss figures of AccountView, in money of the current account size."""

    day_start_equity: Decimal
    peak_equity: Decimal
    consecutive_losses: int


def _growth(before: EquityPoint, after: EquityPoint) -> Decimal:
    """Change of the account without deposits and withdrawals. When the money moved is unknown: the worse answer counts."""
    moved = after.net_deposits - before.net_deposits
    answers = []
    if before.equity > 0:
        answers.append((after.equity - moved) / before.equity)  # moved at the end
    if before.equity + moved > 0:
        answers.append(after.equity / (before.equity + moved))  # moved at the start
    # An account that lost everything keeps a tiny value, so that a later deposit still shows the loss.
    return max(min(answers), Decimal("1e-6")) if answers else Decimal(1)


def losing_streak(trades: Sequence[ClosedTrade], limits: RiskLimits, now_ms: int) -> int:
    """Losing trades in a row. A full streak is forgotten once the pause after its last loss is over."""
    pause = limits.losing_streak_pause_hours * 3_600_000
    streak = last = 0
    for trade in sorted(trades, key=lambda t: t.closed_ms):
        if not trade.profit.is_finite():
            raise ValueError("a closed trade has no valid profit")
        if streak >= limits.max_losing_streak and trade.closed_ms - last >= pause:
            streak = 0
        if trade.profit < 0:
            streak, last = streak + 1, trade.closed_ms
        elif trade.profit > 0 and streak < limits.max_losing_streak:  # a win during the pause does not end it
            streak = 0
    return 0 if streak >= limits.max_losing_streak and now_ms - last >= pause else streak


def loss_state(
    points: Sequence[EquityPoint],
    trades: Sequence[ClosedTrade],
    limits: RiskLimits,
    now_ms: int,
    drawdown_from_ms: int = 0,
) -> LossState:
    """Loss figures from the stored history alone, so a restart changes nothing. The newest point is the current equity.

    Losses are followed in percent and without deposits and withdrawals: after a loss of 3% a deposit still leaves 3%.
    A deposit missing from `net_deposits` looks like a profit and would hide a loss; comparing the balance with the known
    fills and deposits (AccountView.reconciled) has to catch that.
    `drawdown_from_ms` is killswitch.drawdown_accepted_ms(): older highs do not count any more.
    Raises ValueError for a missing or damaged history; then nothing may be bought.
    """
    history = sorted(points, key=lambda p: p.time_ms)
    if not history:
        raise ValueError("no equity history")
    if not all(_amount(p.equity) and isinstance(p.net_deposits, Decimal) and p.net_deposits.is_finite() for p in history):
        raise ValueError("the equity history contains an invalid number")
    if history[-1].time_ms > now_ms + CLOCK_SKEW_MS:
        raise ValueError("the equity history lies in the future: the clock was changed")
    with localcontext(_MATH):
        index = [Decimal(1)]
        for before, after in zip(history, history[1:]):
            index.append(index[-1] * _growth(before, after))
        today = now_ms - now_ms % DAY_MS
        earlier = [v for p, v in zip(history, index) if p.time_ms < today]
        current_day = [v for p, v in zip(history, index) if p.time_ms >= today]
        # The last value before midnight counts, so a loss while the program was not running is part of today.
        day_start = max(earlier[-1:] + current_day[:1])
        peak = max([v for p, v in zip(history, index) if p.time_ms >= drawdown_from_ms] or index[-1:])
        equity = history[-1].equity
        return LossState(
            day_start_equity=equity * day_start / index[-1],
            peak_equity=equity * peak / index[-1],
            consecutive_losses=losing_streak(trades, limits, now_ms),
        )
