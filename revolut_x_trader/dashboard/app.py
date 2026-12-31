import json
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from revolut_x_trader.config import AppConfig, load_config
from revolut_x_trader.engine.orchestrator import TradingOrchestrator
from revolut_x_trader.evaluation.evaluator import PerformanceEvaluator
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database


class ModeChangeRequest(BaseModel):
    mode: str


class StopRequest(BaseModel):
    reason: str = "Dashboard Emergency STOP button"


class CycleRequest(BaseModel):
    mode: Optional[str] = None
    skip_news: bool = True
    use_ai: bool = False


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    cfg = config or load_config()
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    risk = RiskManager(cfg, db)
    evaluator = PerformanceEvaluator(db)
    orch = TradingOrchestrator(cfg, db)

    templates_dir = Path(__file__).resolve().parent / "templates"
    templates = Jinja2Templates(directory=str(templates_dir))

    app = FastAPI(title="Revolut X Autonomous Browser Trader", version="1.0.0")
    app.state.config = cfg
    app.state.db = db
    app.state.risk = risk
    app.state.orch = orch

    def _system_status() -> dict[str, Any]:
        stopped, stop_reason = risk.is_emergency_stopped()
        active_mode = db.get_state("active_mode", cfg.mode)
        drift_raw = db.get_state("ui_drift_details", "{}")
        try:
            drift_details = json.loads(drift_raw)
        except Exception:
            drift_details = {}
        return {
            "active_mode": active_mode,
            "configured_default_mode": cfg.mode,
            "emergency_stop": stopped,
            "emergency_stop_reason": stop_reason,
            "live_can_activate": cfg.can_enable_live_mode(),
            "live_activation_blockers": cfg.live_activation_blockers(),
            "allow_withdrawals": False,
            "browser_authenticated": db.get_state("browser_authenticated", "false") == "true",
            "browser_last_seen": db.get_state("browser_last_seen", ""),
            "browser_last_url": db.get_state("browser_last_url", ""),
            "ui_drift_detected": db.get_state("ui_drift_detected", "false") == "true",
            "ui_drift_details": drift_details,
            "last_cycle_at": db.get_state("last_cycle_at", ""),
            "ai_provider": cfg.ai.provider,
            "ai_triage_model": cfg.ai.triage_model,
            "ai_reasoning_model": cfg.ai.reasoning_model,
            "ai_calls_local": int(db.get_state("ai_calls_local", "0") or 0),
            "ai_calls_skipped_cache": int(db.get_state("ai_calls_skipped_cache", "0") or 0),
            "pending_browser_jobs": len([j for j in db.list_browser_jobs(50) if j.status == "PENDING"]),
            "performance": evaluator.summary_stats(),
        }

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"refresh_seconds": cfg.dashboard.auto_refresh_seconds},
        )

    @app.get("/api/status")
    async def api_status():
        return _system_status()

    @app.get("/api/system")
    async def api_system():
        return {
            **_system_status(),
            "recent_events": db.list_events(25),
            "browser_jobs": [j.model_dump() for j in db.list_browser_jobs(20)],
            "strategy_versions": db.list_strategy_versions(),
        }

    @app.get("/api/news")
    async def api_news(limit: int = 40, confirmed_only: bool = False):
        events = db.list_news_events(limit=limit, confirmed_only=confirmed_only)
        return {"events": [e.model_dump() for e in events]}

    @app.get("/api/outlook")
    async def api_outlook():
        raw_outlook = db.get_state("latest_outlook_json", "")
        raw_tech = db.get_state("latest_technicals_json", "{}")
        outlook = json.loads(raw_outlook) if raw_outlook else {"regime": "NEUTRAL", "confidence": 0.5, "summary": "No cycle run yet.", "pair_regimes": {}, "correlations": {}}
        technicals = json.loads(raw_tech) if raw_tech else {}
        return {"outlook": outlook, "technicals": technicals}

    @app.get("/api/signals")
    async def api_signals(limit: int = 30):
        return {"signals": [s.model_dump() for s in db.list_signals(limit=limit)]}

    @app.get("/api/portfolio")
    async def api_portfolio():
        mode = db.get_state("active_mode", cfg.mode)
        live_pf = db.get_latest_portfolio(mode="LIVE")
        paper_pf = db.get_latest_portfolio(mode="PAPER")
        snapshots = {}
        for pair in cfg.allowed_pairs:
            s = db.get_latest_snapshot(pair)
            if s:
                snapshots[pair] = s.model_dump()
        return {
            "active_mode": mode,
            "live_portfolio": live_pf.model_dump() if live_pf else None,
            "paper_portfolio": paper_pf.model_dump() if paper_pf else None,
            "latest_browser_snapshots": snapshots,
        }

    @app.get("/api/trades")
    async def api_trades(limit: int = 100):
        return {
            "trades": [t.model_dump() for t in db.list_trades(limit=limit)],
            "orders": [o.model_dump() for o in db.list_orders(limit=limit)],
            "evaluations": [e.model_dump() for e in db.list_evaluations(limit=50)],
            "summary": evaluator.summary_stats(),
        }

    @app.post("/api/emergency-stop")
    async def api_emergency_stop(req: StopRequest):
        risk.trigger_emergency_stop(req.reason)
        return {"emergency_stop": True, "reason": req.reason}

    @app.post("/api/emergency-resume")
    async def api_emergency_resume():
        risk.clear_emergency_stop()
        return {"emergency_stop": False}

    @app.post("/api/mode")
    async def api_mode(req: ModeChangeRequest):
        target = req.mode.upper().strip()
        if target not in ("RESEARCH", "PAPER", "LIVE"):
            raise HTTPException(status_code=400, detail="Invalid mode. Use RESEARCH, PAPER, or LIVE.")
        if target == "LIVE":
            blockers = cfg.live_activation_blockers()
            if blockers:
                raise HTTPException(
                    status_code=403,
                    detail={"message": "LIVE mode is locked until user enables it and sets all risk limits.", "blockers": blockers},
                )
        db.set_state("active_mode", target)
        db.log_event("system", f"Operating mode changed to {target}", level="WARNING")
        return {"active_mode": target}

    @app.post("/api/cycle")
    async def api_cycle(req: CycleRequest):
        res = orch.run_cycle(mode=req.mode, skip_news_fetch=req.skip_news, use_ai=req.use_ai)
        return res

    return app
