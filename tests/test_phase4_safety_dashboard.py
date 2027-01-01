"""Phase 4 safety invariants and the read-only dashboard that reports on them."""

import json
import re
from pathlib import Path

from revolut_x_trader.config import load_config
from revolut_x_trader.dashboard.exporter import export_static_dashboard
from revolut_x_trader.dashboard.view import build_intelligence_view
from tests.test_monitoring import _with_position

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [p for p in (ROOT / "revolut_x_trader").rglob("*.py")]


def test_shipped_configuration_keeps_live_locked_and_withdrawals_blocked():
    cfg = load_config(ROOT / "config" / "trading_config.yaml")
    limits = cfg.live_risk_limits
    assert cfg.mode == "RESEARCH" and cfg.can_enable_live_mode() is False
    assert cfg.live_trading.user_acknowledged_risks is False and limits.allow_withdrawals is False
    assert all(getattr(limits, key) is None for key in limits.missing_required_limits())
    assert limits.missing_required_limits()


def test_source_has_no_exchange_api_or_page_scripting():
    forbidden = re.compile(r"page\.evaluate\(|api\.revolut|revx\.revolut\.com/api|\.evaluate_script\(")
    hits = [f"{p.name}: {m.group(0)}" for p in SOURCES for m in forbidden.finditer(p.read_text(encoding="utf-8"))]
    assert hits == []


def test_dashboard_reports_positions_market_and_research_without_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("X_API_BEARER_TOKEN", "sekrit-token-value")
    cfg, db, dual, _ = _with_position(tmp_path)
    view = build_intelligence_view(cfg, db, dual)
    position = view["portfolios"]["PAPER_LARGE"]["positions"][0]
    assert position["thesis_summary"] and position["stop_loss_quote"] and "monitoring" in position
    assert {"cross_asset", "macro", "observations", "unavailable"} <= set(view["market"])
    assert view["research"]["x"]["state"] == "X_CONNECTOR_DISABLED" and view["research"]["sources"]

    out = export_static_dashboard(cfg, tmp_path / "site")
    text = Path(out["json"]).read_text(encoding="utf-8")
    assert "sekrit-token-value" not in text and "X_API_BEARER_TOKEN" not in text
    assert str(tmp_path) not in text and json.dumps(str(tmp_path))[1:-1] not in text
    assert json.loads(text)["system"]["live_can_activate"] is False
