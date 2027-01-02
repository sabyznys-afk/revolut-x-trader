"""The trading loop: once a day a decision from finished daily candles, every minute orders, stops and risk.

The strategy is the same function that was backtested. This module only fetches prices for it and turns the wanted shares
into orders; whether an order may be sent is decided by the risk gate in Desk.submit.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from revolut_x_trader.exchange.broker import RevolutXBroker
from revolut_x_trader.exchange.client import RevolutXClient
from revolut_x_trader.exchange.credentials import load_credentials
from revolut_x_trader.exchange.market import RevolutXMarketData
from revolut_x_trader.quant import strategies
from revolut_x_trader.quant.bars import DAY_MS, Bars
from revolut_x_trader.quant.data import liquid_universe
from revolut_x_trader.trading import killswitch, live
from revolut_x_trader.trading.orders import Desk
from revolut_x_trader.trading.paper import PaperBroker
from revolut_x_trader.trading.risk import RiskLimits, position_size
from revolut_x_trader.trading.store import Store
from revolut_x_trader.trading.types import BPS, Broker, BrokerError, MarketData, Mode, OrderIntent, OrderKind, Side

HISTORY_DAYS = 400
TRY_FOR_MS = 6 * 3_600_000  # after that, a decision is too old to open a position
TRY_EVERY_MS = 10 * 60_000
BAND = Decimal("0.01")
THROUGH_BPS = Decimal(10)  # a buy may pay this much above the best offer
log = logging.getLogger(__name__)


class Strategy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    params: dict[str, Any] = {}
    validated: bool = False


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Mode = Mode.PAPER
    currency: str = "EUR"
    state_folder: Path = Path("data/platform")
    start_capital: Decimal = Field(Decimal(10_000), gt=0)
    coins: list[str] = Field(min_length=1)
    strategy: Strategy
    stop_days: float = Field(3.0, gt=0.5, le=10)
    cycle_seconds: int = Field(60, ge=15, le=3600)
    limits: RiskLimits = Field(default_factory=lambda: RiskLimits.model_validate({}))

    @property
    def folder(self) -> Path:
        return self.state_folder / self.mode.value.lower()


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text("utf-8")))


@contextmanager
def only_one(folder: Path) -> Iterator[None]:
    """Two runners on one account would order twice. The operating system frees the lock when a process dies."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "runner.lock").open("a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(f"another runner is already working in {folder}") from None
        yield


def open_account(config: Config, market: MarketData, clock: Callable[[], float] = time.time) -> tuple[Store, Broker]:
    """The mode is fixed here for the life of the process. LIVE fails loudly and never falls back to PAPER or the other way."""
    config.folder.mkdir(parents=True, exist_ok=True)
    if config.mode is Mode.PAPER:
        store = Store(config.folder / "books.db", Mode.PAPER, "main")
        return store, PaperBroker(config.folder / "exchange.db", "main", market, config.start_capital, config.currency, config.limits.fee_bps, clock)
    if config.mode is not Mode.LIVE:
        raise ValueError("RESEARCH has no account; use PAPER or LIVE")
    problems = live.problems(config, clock())
    if problems:
        raise PermissionError("live trading is locked: " + "; ".join(problems))
    client = RevolutXClient(load_credentials())
    return Store(config.folder / "books.db", Mode.LIVE, "main"), RevolutXBroker(client, allow_orders=True)


class Runner:
    def __init__(self, config: Config, market: MarketData, store: Store, broker: Broker, clock: Callable[[], float] = time.time):
        if not (config.mode is store.mode is broker.mode):
            raise ValueError("configuration, books and account must have the same mode")
        self.config, self.market, self.store, self.broker, self.clock = config, market, store, broker, clock
        self.desk = Desk(store, broker, market, config.limits, config.folder, config.start_capital, config.currency, clock)
        self.build = getattr(strategies, config.strategy.name)

    def symbol(self, coin: str) -> str:
        return f"{coin}-{self.config.currency}"

    def bars(self, until: int) -> Bars:
        """Finished daily candles of every configured coin up to `until`, a UTC midnight."""
        coins, start = self.config.coins, until - HISTORY_DAYS * DAY_MS
        values = np.full((5, HISTORY_DAYS, len(coins)), np.nan)
        for k, coin in enumerate(coins):
            for c in self.market.candles(self.symbol(coin), 1440, start, until):
                # Days begin at midnight in London, which is 23:00 UTC in summer. Such a day counts as the one it mostly covers.
                row, rest = divmod(c.start_ms - start + 3_600_000, DAY_MS)
                if rest not in (0, 3_600_000):
                    raise ValueError(f"{coin}: a daily candle starts at an unexpected time")
                values[:, row, k] = [float(x) for x in (c.open, c.high, c.low, c.close, c.volume * c.close)]
        return Bars(tuple(coins), start + np.arange(HISTORY_DAYS) * DAY_MS, DAY_MS, *values)

    def decide(self, close: int) -> dict[str, Any]:
        """Wanted share of equity and stop distance per coin, decided at the daily close `close`. Stored, so it is made once."""
        key = f"decision:{close}"
        if known := self.store.get(key):
            stored: dict[str, Any] = json.loads(known)
            return stored
        bars = self.bars(close)
        if "BTC" not in bars.symbols or not np.isfinite(bars.close[-1, bars.symbols.index("BTC")]):
            raise ValueError("the last daily candle of Bitcoin is missing")
        tradable = liquid_universe(bars, len(bars.symbols)) & np.isfinite(bars.close)
        row = self.build(bars, tradable, **self.config.strategy.params)[-1]
        returns = np.diff(np.log(bars.close[-31:]), axis=0)
        made = {coin: {"share": None if np.isnan(row[k]) else round(float(row[k]), 6), "price": float(bars.close[-1, k]),
                       "stop_distance": float(np.clip(self.config.stop_days * np.nanstd(returns[:, k], ddof=1), 0.03, 0.30))}
                for k, coin in enumerate(bars.symbols) if np.isfinite(bars.close[-1, k])}
        self.store.set(key, json.dumps(made))
        self.store.set("last_decision", str(close))
        return made

    def prices(self) -> dict[str, Decimal]:
        """What the holdings would bring now: the best bid."""
        return {p.symbol: self.market.book(p.symbol).bids[0].price for p in self.store.positions()}

    def _due(self, key: str, now: int) -> bool:
        if now - int(self.store.get(key) or 0) < TRY_EVERY_MS:
            return False
        self.store.set(key, str(now))
        return True

    def trade(self, close: int, wanted: dict[str, Any], prices: dict[str, Decimal]) -> None:
        now, name = self.desk.now(), self.config.strategy.name
        equity = self.desk.account(prices).equity
        changes = []
        for coin in {p.symbol.split("-")[0] for p in self.store.positions()} | set(wanted):
            symbol, plan = self.symbol(coin), wanted.get(coin)
            held = self.store.holding(symbol).quantity
            if plan is not None and plan["share"] is None:
                continue  # the strategy leaves this coin as it is
            share = Decimal(str(plan["share"])) if plan else Decimal(0)
            price = prices.get(symbol) or Decimal(str(plan["price"] if plan else 0))
            gap = share * equity - held * price
            if (share == 0 and held > 0) or abs(gap) >= BAND * equity:
                changes.append((gap, symbol, share, price))
        for gap, symbol, share, price in sorted(changes):  # sales first: they free the money for purchases
            prefix = f"trade:{close}:{symbol}"
            if self.store.get(prefix + ":done") or not self._due(prefix, now):
                continue
            if gap < 0:
                held = self.store.holding(symbol).quantity
                order = self.desk.leave(symbol, held if share == 0 else -gap / price, now, prices, name, f"wanted share {share:.3f}")
            elif now - close > TRY_FOR_MS:
                continue
            else:
                order = self._buy(symbol, gap, equity, float(wanted[symbol.split("-")[0]]["stop_distance"]), now, prices, f"wanted share {share:.3f}")
            if order is not None and order.filled > 0:
                self.store.set(prefix + ":done", "1")
                prices.update(self.prices())  # the next order needs the value of the new holding
                if gap > 0:
                    self.desk.protect(symbol, self.desk.now(), prices)

    def _buy(self, symbol: str, value: Decimal, equity: Decimal, stop_distance: float, now: int, prices: dict[str, Decimal], reason: str) -> Any:
        rules, book = self.market.rules(symbol), self.market.book(symbol)
        price = rules.price(book.asks[0].price * (1 + THROUGH_BPS / BPS), Side.BUY)
        stop = rules.price(price * (1 - Decimal(str(round(stop_distance, 4)))), Side.SELL)
        quantity = rules.quantity(min(value / price, position_size(equity, price, stop, self.config.limits, rules)))
        if quantity < rules.min_base:
            return None
        return self.desk.submit(OrderIntent(self.desk.order_id(self.config.strategy.name, symbol, now, "buy"), symbol, Side.BUY, OrderKind.LIMIT, quantity,
                                            self.config.strategy.name, reason, now, limit_price=price, immediate_or_cancel=True, stop_price=stop), prices)

    def cycle(self) -> dict[str, Any]:
        """One pass. A problem in one step is recorded, and the steps that do not depend on it still run."""
        problems: list[str] = []
        if self.config.mode is Mode.LIVE and (locked := live.problems(self.config, self.clock())):
            killswitch.engage(self.config.folder, "the live activation is no longer valid: " + "; ".join(locked))
        if isinstance(self.broker, PaperBroker):
            self.broker.advance()
        self.desk.sync()
        view = None
        try:
            self.desk.reconcile()
            prices = self.prices()
            view = self.desk.measure(prices)
            for p in self.store.positions():
                self.desk.protect(p.symbol, self.desk.now(), prices)
            close = self.desk.now() // DAY_MS * DAY_MS
            if self.desk.now() - close > 120_000:  # give the exchange two minutes to finish the candle
                self.trade(close, self.decide(close), prices)
            self.desk.sync()
            prices = self.prices()
            for p in self.store.positions():
                self.desk.protect(p.symbol, self.desk.now(), prices)
        except (BrokerError, ValueError, KeyError) as error:
            problems.append(f"{type(error).__name__}: {error}")
            log.warning("cycle incomplete: %s", problems[-1])
        beat = {"time_ms": self.desk.now(), "mode": self.config.mode.value, "strategy": self.config.strategy.name, "validated": self.config.strategy.validated,
                "stopped": killswitch.is_engaged(self.config.folder), "problems": problems, "equity": str(view.equity) if view else None}
        self.store.set("heartbeat", json.dumps(beat))
        return beat

    def run(self, cycles: Optional[int] = None) -> None:
        done = 0
        while cycles is None or done < cycles:
            began = time.monotonic()
            beat = self.cycle()
            done += 1
            log.info("%s equity %s %s", beat["mode"], beat["equity"], "; ".join(beat["problems"]) or "ok")
            if cycles is None or done < cycles:
                time.sleep(max(0.0, self.config.cycle_seconds - (time.monotonic() - began)))


def start(config: Config, cycles: Optional[int] = None) -> None:
    with only_one(config.folder):
        market = RevolutXMarketData(RevolutXClient())
        store, broker = open_account(config, market)
        Runner(config, market, store, broker).run(cycles)
