"""The trading terminal: a page on this computer that shows what the books say. Its only control is the emergency stop."""

from __future__ import annotations

import json
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from revolut_x_trader.exchange.client import RevolutXClient
from revolut_x_trader.exchange.market import RevolutXMarketData
from revolut_x_trader.trading import killswitch, live
from revolut_x_trader.trading.runner import Config
from revolut_x_trader.trading.store import Store
from revolut_x_trader.trading.types import BrokerError, MarketData

PAGE = Path(__file__).with_name("terminal.html")
LOCAL = ("127.0.0.1", "localhost")
DAY_MS = 86_400_000


class Prices:
    """At most one request per coin and ten seconds, however many pages are open."""

    def __init__(self, market: MarketData):
        self._market, self._known, self._lock = market, {}, threading.Lock()  # type: ignore[var-annotated]
        self.status: dict[str, Any] = {"ok": None, "detail": "not asked yet", "time_ms": None}

    def bid(self, symbol: str) -> Optional[Decimal]:
        with self._lock:
            price, at = self._known.get(symbol, (None, 0.0))
            if time.monotonic() - at > 10 or not at:
                try:
                    price = self._market.book(symbol).bids[0].price
                    self.status = {"ok": True, "detail": "connected", "time_ms": int(time.time() * 1000)}
                except BrokerError as error:
                    price = None  # an old price must not look current
                    self.status = {"ok": False, "detail": str(error)[:200], "time_ms": int(time.time() * 1000)}
                self._known[symbol] = (price, time.monotonic())
            return price  # type: ignore[no-any-return]


def snapshot(config: Config, prices: Prices) -> dict[str, Any]:
    now, folder = int(time.time() * 1000), config.folder
    stop, why = killswitch.status(folder)
    answer: dict[str, Any] = {
        "time_ms": now, "mode": config.mode.value, "simulated": config.mode.value != "LIVE", "currency": config.currency,
        "strategy": {"name": config.strategy.name, "params": config.strategy.params, "validated": config.strategy.validated},
        "stop": {"engaged": stop, "reason": why}, "live_locked": live.problems(config, time.time()),
        "limits": {k: None if v is None else float(v) for k, v in config.limits.model_dump().items()}, "ready": False,
    }
    prices.bid(f"BTC-{config.currency}")
    try:
        store = Store(folder / "books.db", config.mode, "main", readonly=True)
    except FileNotFoundError:
        return {**answer, "api": prices.status}
    try:
        held = {p.symbol: prices.bid(p.symbol) for p in store.positions()}
        positions = store.positions({k: v for k, v in held.items() if v is not None})
        curve = store.equity_curve(limit=200_000)
        peak, deepest, drawdown = Decimal(0), Decimal(0), Decimal(0)
        for e in curve:
            peak = max(peak, e.equity)
            drawdown = 1 - e.equity / peak if peak else Decimal(0)
            deepest = max(deepest, drawdown)
        start = Decimal(store.get("start_capital") or config.start_capital)
        before = store.equity_before(now - now % DAY_MS)
        trades, last = store.closed_trades(limit=100_000), curve[-1] if curve else None
        decision = store.get("last_decision")
        answer.update({
            "ready": True, "heartbeat": json.loads(store.get("heartbeat") or "null"),
            "equity": last and float(last.equity), "equity_time_ms": last and last.time_ms, "cash": last and float(last.cash), "invested": last and float(last.invested),
            "start_capital": float(start), "realised": float(sum((t.result for t in trades), Decimal(0)) + sum((p.realised for p in positions), Decimal(0))),
            "unrealised": None if any(p.unrealised is None for p in positions) else float(sum((p.unrealised or Decimal(0) for p in positions), Decimal(0))),
            "today": float(last.equity - (before or curve[0]).equity) if last else None, "drawdown": float(drawdown), "deepest": float(deepest),
            "curve": [[e.time_ms, float(e.equity)] for e in curve[:: max(1, len(curve) // 800)]] + ([[last.time_ms, float(last.equity)]] if last else []),
            "positions": [{"symbol": p.symbol, "quantity": str(p.quantity), "average": float(p.average_price), "price": None if p.market_price is None else float(p.market_price),
                           "value": None if p.value is None else float(p.value), "unrealised": None if p.unrealised is None else float(p.unrealised),
                           "stop": None if p.stop_price is None else float(p.stop_price), "protected": p.protected >= p.quantity * Decimal("0.999")} for p in positions],
            "orders": [{"time_ms": o.updated_ms, "symbol": o.intent.symbol, "side": o.intent.side.value, "kind": o.intent.kind.value, "quantity": str(o.intent.quantity), "filled": str(o.filled),
                        "price": float(o.intent.limit_price or o.intent.trigger_price or 0) or None, "state": o.state.value} for o in store.open_orders()],
            "trades": [{"closed_ms": t.closed_ms, "symbol": t.symbol, "entry": float(t.entry_price), "exit": float(t.exit_price), "fees": float(t.fees), "result": float(t.result),
                        "pct": float(t.result_pct), "reason": t.reason} for t in trades[:50]],
            "won": sum(t.result > 0 for t in trades), "closed": len(trades),
            "decisions": [{"time_ms": d.time_ms, "symbol": d.symbol, "side": d.side, "kind": d.kind, "accepted": d.accepted, "reason": d.reason, "refusals": d.refusals} for d in store.decisions(30)],
            "signals": {"time_ms": int(decision), "coins": json.loads(store.get(f"decision:{decision}") or "{}")} if decision else None,
            "issues": [{"kind": i.kind, "subject": i.subject, "detail": i.detail, "opened_ms": i.opened_ms} for i in store.issues()],
        })
    finally:
        store.close()
    return {**answer, "api": prices.status}


def create(config: Config, market: Optional[MarketData] = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    prices = Prices(market or RevolutXMarketData(RevolutXClient()))

    @app.middleware("http")
    async def only_this_computer(request: Request, call_next: Any) -> Response:
        """Another web page in the same browser must neither read the account nor press the button."""
        if urlsplit(f"//{request.headers.get('host', '')}").hostname not in LOCAL:
            return JSONResponse({"detail": "only from this computer"}, 403)
        response: Response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
        return response

    @app.get("/")
    def page() -> HTMLResponse:
        return HTMLResponse(PAGE.read_text("utf-8"))

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return snapshot(config, prices)

    @app.post("/api/stop")
    def stop(request: Request) -> dict[str, Any]:
        origin = urlsplit(request.headers.get("origin", ""))
        if request.headers.get("x-terminal") != "1" or origin.netloc != request.headers.get("host"):
            raise HTTPException(403, "only from the terminal page")
        config.folder.mkdir(parents=True, exist_ok=True)
        killswitch.engage(config.folder, "pressed in the terminal")
        return {"engaged": killswitch.is_engaged(config.folder)}

    return app


def serve(config: Config, port: int) -> None:
    import uvicorn
    print(f"http://127.0.0.1:{port}")
    uvicorn.run(create(config), host="127.0.0.1", port=port, log_level="warning")
