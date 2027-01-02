"""Commands of the trading platform. See docs/PLATFORM.md.

    python -m revolut_x_trader.trading run            trade in the configured mode until stopped
    python -m revolut_x_trader.trading once           one cycle
    python -m revolut_x_trader.trading status         account, positions, problems
    python -m revolut_x_trader.trading stop "reason"  emergency stop: no new orders
    python -m revolut_x_trader.trading release        allow orders again (asks for a word)
    python -m revolut_x_trader.trading sell-all       sell every holding of the program at the market (asks for a word)
    python -m revolut_x_trader.trading check-api      read-only test of the API key: balances and fees
    python -m revolut_x_trader.trading activate-live  unlock real orders (asks for a sentence)
    python -m revolut_x_trader.trading terminal       web page on this computer
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from revolut_x_trader.exchange.broker import RevolutXBroker
from revolut_x_trader.exchange.client import RevolutXClient
from revolut_x_trader.exchange.credentials import load_credentials
from revolut_x_trader.exchange.market import RevolutXMarketData
from revolut_x_trader.trading import killswitch, live, runner
from revolut_x_trader.trading.store import Store
from revolut_x_trader.trading.types import BrokerError


def ask(text: str) -> str:
    print(text, end=" ", flush=True)
    return sys.stdin.readline().strip()


def status(config: runner.Config) -> None:
    store = Store(config.folder / "books.db", config.mode, "main", readonly=True)
    beat = json.loads(store.get("heartbeat") or "{}")
    print(f"{config.mode.value}  strategy {config.strategy.name} ({'validated' if config.strategy.validated else 'UNPROVEN'})")
    print(f"emergency stop: {killswitch.status(config.folder)[1]}")
    print(f"last cycle: {beat or 'none'}")
    for p in store.positions():
        print(f"{p.symbol}: {p.quantity} at {p.average_price:.6g}, stop {p.stop_price}, protected {p.protected}")
    for i in store.issues():
        print(f"PROBLEM {i.kind} {i.subject}: {i.detail}")


def sell_all(config: runner.Config) -> int:
    if ask("Sell everything this program holds, at the market? Type SELL:") != "SELL":
        print("nothing was sold")
        return 1
    killswitch.engage(config.folder, "the owner sells everything")
    with runner.only_one(config.folder):
        market = RevolutXMarketData(RevolutXClient())
        store, broker = runner.open_account(config, market)
        r = runner.Runner(config, market, store, broker)
        r.desk.sync()
        prices, left = r.prices(), 0
        for p in store.positions():
            order = r.desk.leave(p.symbol, p.quantity, r.desk.now(), prices, "owner", "sell-all", by_owner=True)
            print(f"{p.symbol}: {order.state.value if order else 'not sold, see status'}")
            left += order is None or order.filled < order.intent.quantity
        return 1 if left else 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m revolut_x_trader.trading", description="Trading platform", epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["run", "once", "status", "stop", "release", "sell-all", "check-api", "activate-live", "deactivate-live", "terminal"])
    parser.add_argument("reason", nargs="?", default="")
    parser.add_argument("--config", type=Path, default=Path("config/platform.yaml"))
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--accept-drawdown", action="store_true", help="release only: measure the fall from the highest value from now on")
    o = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        config = runner.load_config(o.config)
        if o.action in ("run", "once"):
            runner.start(config, 1 if o.action == "once" else None)
        elif o.action == "status":
            status(config)
        elif o.action == "stop":
            config.folder.mkdir(parents=True, exist_ok=True)
            killswitch.engage(config.folder, o.reason or "by the owner")
            print("ENGAGED: no new orders. Protective stop orders stay in place.")
        elif o.action == "release":
            killswitch.release(config.folder, ask(f"Type {killswitch.CONFIRMATION}:"), o.accept_drawdown)
            print("released")
        elif o.action == "sell-all":
            return sell_all(config)
        elif o.action == "check-api":
            broker = RevolutXBroker(RevolutXClient(load_credentials()), allow_orders=False)
            print("fees (maker, taker):", *broker.fee_rates())
            print("currencies with a balance:", ", ".join(sorted(c for c, b in broker.balances().items() if b.total > 0)) or "none")
        elif o.action == "activate-live":
            print("This lets the program send REAL orders with REAL money for 30 days.")
            if not config.strategy.validated:
                print("The configured strategy has NOT shown a reliable advantage in testing.")
            live.activate(config, ask(f"Type exactly: {live.sentence(config)}\n>"))
            print("activated")
        elif o.action == "deactivate-live":
            live.deactivate(config)
            print("live trading is locked")
        elif o.action == "terminal":
            from revolut_x_trader.trading.terminal import serve
            serve(config, o.port)
    except KeyboardInterrupt:
        return 130
    except (BrokerError, OSError, PermissionError, RuntimeError, ValueError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
