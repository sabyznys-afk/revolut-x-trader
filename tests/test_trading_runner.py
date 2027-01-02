"""The loop as a whole on a made-up market, the lock on live trading, and the terminal."""

import json
import time
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from revolut_x_trader.exchange.client import RevolutXClient
from revolut_x_trader.trading import killswitch, live, runner, terminal
from revolut_x_trader.trading.risk import RiskLimits
from revolut_x_trader.trading.types import Candle, ExchangeUnavailable, Mode
from tests.test_trading_desk import Market

DAY = 86_400_000


class Rising(Market):
    """Every coin rises a little every day, or falls when `trend` is negative."""

    trend = 0.004

    def __init__(self) -> None:
        super().__init__()
        self.seconds = datetime(2027, 3, 2, 0, 10, tzinfo=timezone.utc).timestamp()

    def candles(self, symbol: str, minutes: int, since_ms: int, until_ms: int) -> list[Candle]:
        if self.down:
            raise ExchangeUnavailable("no connection")
        if minutes == 1:
            return super().candles(symbol, minutes, since_ms, until_ms)
        result = []
        for k, t in enumerate(range(since_ms, until_ms - DAY + 1, DAY)):
            c = D(str(round(50_000 * (1 + self.trend) ** (k - 399) * (1.01 if k % 2 else 1.0), 2)))
            result.append(Candle(t, c, c * D("1.01"), c * D("0.99"), c, D(1000)))
        return result


def config(folder: Path, **changes: Any) -> runner.Config:
    values: dict[str, Any] = {"coins": ["BTC", "ETH"], "strategy": {"name": "timing"}, "state_folder": folder, **changes}
    return runner.Config.model_validate(values)


def machine(c: runner.Config, market: Rising) -> runner.Runner:
    store, broker = runner.open_account(c, market, market.clock)
    return runner.Runner(c, market, store, broker, market.clock)


def test_a_day_of_trading_restart_and_exit(tmp_path: Path) -> None:
    market, c = Rising(), config(tmp_path)
    r = machine(c, market)
    beat = r.cycle()
    assert beat["problems"] == [] and {p.symbol for p in r.store.positions()} == {"BTC-EUR", "ETH-EUR"}
    assert all(p.protected == p.quantity for p in r.store.positions())
    orders = len(r.store.orders())
    for _ in range(3):  # the same day: nothing new, also after a restart
        market.seconds += 900
        r = machine(c, market)
        assert r.cycle()["problems"] == []
    assert len(r.store.orders()) == orders
    market.seconds += 86_400
    market.trend = -0.004
    assert r.cycle()["problems"] == []
    assert not r.store.positions() and len(r.store.closed_trades()) == 2 and not r.broker.open_orders()


def test_an_old_decision_opens_nothing(tmp_path: Path) -> None:
    market = Rising()
    market.seconds += 8 * 3600
    r = machine(config(tmp_path), market)
    assert r.cycle()["problems"] == [] and not r.store.orders()


def test_a_broken_connection_is_reported_and_survived(tmp_path: Path) -> None:
    market = Rising()
    r = machine(config(tmp_path), market)
    market.down = True
    assert "no connection" in r.cycle()["problems"][0]
    market.down = False
    assert r.cycle()["problems"] == [] and r.store.positions()


def test_only_one_runner_per_account(tmp_path: Path) -> None:
    with runner.only_one(tmp_path), pytest.raises(RuntimeError, match="another runner"):
        with runner.only_one(tmp_path):
            pass


def test_live_stays_locked_until_every_condition_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REVX_API_KEY", raising=False)
    c = config(tmp_path, mode="LIVE")
    with pytest.raises(PermissionError, match="locked"):
        runner.open_account(c, Rising())
    with pytest.raises(PermissionError):
        live.activate(c, live.UNPROVEN)  # the right sentence, but no key and no limits
    assert len(live.problems(c, time.time())) == 4
    monkeypatch.setattr(live, "load_credentials", lambda: object())
    ready = config(tmp_path, mode="LIVE", limits=RiskLimits(max_order_value=D(50), max_capital=D(200)).model_dump())
    with pytest.raises(PermissionError, match="sentence"):
        live.activate(ready, live.SENTENCE)  # an unproven strategy needs the longer sentence
    live.activate(ready, live.UNPROVEN)
    assert live.problems(ready, time.time()) == []
    assert live.problems(ready, time.time() + 31 * 86_400) == ["the activation has expired"]
    larger = config(tmp_path, mode="LIVE", limits=RiskLimits(max_order_value=D(5000), max_capital=D(200)).model_dump())
    assert live.problems(larger, time.time()) == ["the configuration changed after the activation"]
    assert live.problems(config(tmp_path), time.time())  # PAPER never counts as unlocked


def test_paper_never_touches_credentials_or_real_orders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_: Any, **__: Any) -> None:
        raise AssertionError("paper trading reached for the real account")

    monkeypatch.setattr(runner, "load_credentials", forbidden)
    monkeypatch.setattr(RevolutXClient, "post_order", forbidden)
    r = machine(config(tmp_path), Rising())
    r.cycle()
    assert r.broker.mode is Mode.PAPER and r.store.positions()


def test_the_shipped_configuration_is_paper_and_conservative() -> None:
    c = runner.load_config(Path(__file__).parents[1] / "config" / "platform.yaml")
    assert c.mode is Mode.PAPER and c.limits.missing_for_live() == ["max_order_value", "max_capital"]
    assert (c.limits.risk_per_trade, c.limits.max_per_coin, c.limits.max_invested, c.limits.max_positions, c.limits.max_daily_loss) == (D("0.005"), D("0.2"), D("0.7"), 3, D("0.02"))


def test_the_terminal_shows_the_books_and_only_its_own_page_can_stop(tmp_path: Path) -> None:
    market, c = Rising(), config(tmp_path)
    page = TestClient(terminal.create(c, market), base_url="http://127.0.0.1:8790")
    assert page.get("/api/state").json()["ready"] is False
    r = machine(c, market)
    r.cycle()
    state = page.get("/api/state").json()
    assert state["simulated"] and len(state["positions"]) == 2 and state["positions"][0]["protected"]
    assert json.dumps(state)
    market.down = True
    page = TestClient(terminal.create(c, market), base_url="http://127.0.0.1:8790")
    blind = page.get("/api/state").json()
    assert blind["api"]["ok"] is False and blind["unrealised"] is None and blind["positions"][0]["price"] is None
    assert page.get("/", headers={"host": "evil.example"}).status_code == 403
    assert page.post("/api/stop", headers={"origin": "https://evil.example", "x-terminal": "1"}).status_code == 403
    assert not killswitch.is_engaged(c.folder)
    assert page.post("/api/stop", headers={"origin": "http://127.0.0.1:8790", "x-terminal": "1"}).json() == {"engaged": True}
    assert killswitch.is_engaged(c.folder) and "simulated" in page.get("/").text
