"""Holes found in the audit of 2027-01-02. Each test failed before its fix."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from revolut_x_trader.config import AppConfig, load_config
from revolut_x_trader.dashboard.app import create_app
from revolut_x_trader.dashboard.exporter import _sanitize_value
from revolut_x_trader.models import MarketSnapshot, PortfolioState, TradeProposal
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

NAN = float("nan")


def config(folder: Path) -> AppConfig:
    cfg = load_config()
    cfg.storage.database_path = str(folder / "t.db")
    cfg.storage.emergency_stop_file = str(folder / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(folder / "queue")
    return cfg


def test_a_foreign_web_page_cannot_lift_the_emergency_stop(tmp_path: Path) -> None:
    app = create_app(config(tmp_path))
    page = TestClient(app, base_url="http://127.0.0.1:8787")
    assert page.post("/api/emergency-stop", json={"reason": "test"}, headers={"origin": "http://127.0.0.1:8787"}).status_code == 200
    assert page.post("/api/emergency-resume", headers={"origin": "https://evil.example"}).status_code == 403
    assert page.post("/api/emergency-resume", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert page.post("/api/emergency-resume", headers={"host": "evil.example:8787", "origin": "http://evil.example:8787"}).status_code == 403
    assert app.state.risk.is_emergency_stopped()[0]
    assert page.post("/api/emergency-resume", headers={"origin": "http://127.0.0.1:8787"}).status_code == 200
    assert not app.state.risk.is_emergency_stopped()[0]


@pytest.mark.parametrize("change", [
    {"last_price": NAN}, {"spread_pct": NAN}, {"timestamp": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()},
    {"trade_size_quote": NAN}, {"expected_fees": NAN}, {"entry_price": NAN}, {"expected_risk_reward": NAN}, {"cash_quote_usd": NAN}, {"total_exposure_usd": NAN}])
def test_unusable_numbers_never_pass_the_risk_check(tmp_path: Path, change: dict[str, Any]) -> None:
    cfg = config(tmp_path)
    risk = RiskManager(cfg, Database(cfg.resolve_path(cfg.storage.database_path)))
    snapshot: dict[str, Any] = {"pair": "BTC-USD", "last_price": 50_000.0, "spread_pct": 0.02}
    proposal: dict[str, Any] = {"pair": "BTC-USD", "side": "BUY", "entry_price": 50_000.0, "trade_size_quote": 50.0, "trade_size_base": 0.001, "expected_target": 53_000.0,
                                "stop_loss": 49_000.0, "expected_fees": 0.1, "expected_risk_reward": 3.0, "technical_confirmation": "x", "reason": "x", "confidence_score": 0.9}
    portfolio: dict[str, Any] = {"cash_quote_usd": 10_000.0, "total_exposure_usd": 0.0}

    def decide() -> bool:
        state = PortfolioState.model_construct(**{**PortfolioState(mode="PAPER", equity_usd=10_000.0, cash_quote_usd=10_000.0).model_dump(), **portfolio, "positions": []})
        return risk.evaluate_proposal(TradeProposal(**proposal), "PAPER", MarketSnapshot(**snapshot), state).approved

    assert decide()
    for part in (snapshot, proposal, portfolio):
        part.update({k: v for k, v in change.items() if k in part or (k == "timestamp" and part is snapshot)})
    assert not decide()


@pytest.mark.parametrize("text", ["D:/private/data/x.db", r"C:\Users\some one\file.txt", "see C:/Users/someone/x, then stop", "/home/someone/x"])
def test_no_local_path_reaches_the_public_page(text: str) -> None:
    clean = _sanitize_value({"note": text})["note"]
    assert "private" not in clean and "someone" not in clean and "some one" not in clean and "one\\file" not in clean


def test_web_addresses_survive_the_path_filter() -> None:
    assert _sanitize_value("https://www.federalreserve.gov/a/b.htm at 10:30") == "https://www.federalreserve.gov/a/b.htm at 10:30"
