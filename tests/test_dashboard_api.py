from fastapi.testclient import TestClient

from revolut_x_trader.config import load_config
from revolut_x_trader.dashboard.app import create_app


def test_dashboard_endpoints_and_locks(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "dash.db")
    cfg.storage.emergency_stop_file = str(tmp_path / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(tmp_path / "queue")
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1")

    assert client.get("/").status_code == 200
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/system").status_code == 200
    assert client.get("/api/news").status_code == 200
    assert client.get("/api/outlook").status_code == 200
    assert client.get("/api/signals").status_code == 200
    assert client.get("/api/portfolio").status_code == 200
    assert client.get("/api/trades").status_code == 200

    # LIVE mode must be rejected while locked
    r_live = client.post("/api/mode", json={"mode": "LIVE"})
    assert r_live.status_code == 403

    # PAPER mode allowed
    r_paper = client.post("/api/mode", json={"mode": "PAPER"})
    assert r_paper.status_code == 200
    assert r_paper.json()["active_mode"] == "PAPER"

    # Emergency STOP & resume
    r_stop = client.post("/api/emergency-stop", json={"reason": "test stop"})
    assert r_stop.status_code == 200
    assert client.get("/api/status").json()["emergency_stop"] is True

    r_res = client.post("/api/emergency-resume")
    assert r_res.status_code == 200
    assert client.get("/api/status").json()["emergency_stop"] is False


def test_export_static_dashboard_sanitized(tmp_path):
    import json
    from pathlib import Path

    from revolut_x_trader.dashboard.exporter import export_static_dashboard

    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "exp.db")
    cfg.storage.emergency_stop_file = str(tmp_path / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(tmp_path / "queue")
    out_dir = tmp_path / "pages"
    res = export_static_dashboard(cfg, out_dir=out_dir)

    html = Path(res["html"]).read_text(encoding="utf-8")
    raw_json = Path(res["json"]).read_text(encoding="utf-8")
    data = json.loads(raw_json)
    assert "READ-ONLY SNAPSHOT" in html
    assert "PAPER_LARGE" in data["dual_paper"]["accounts"]
    assert "PAPER_SMALL" in data["dual_paper"]["accounts"]
    assert len(data["dual_paper"]["comparison"]["table"]) >= 7
    assert "D:\\" not in raw_json and "C:\\" not in raw_json
