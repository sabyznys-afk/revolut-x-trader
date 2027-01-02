import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from revolut_x_trader.browser.bridge import OPEN_JOB_STATUSES
from revolut_x_trader.config import AppConfig, load_config
from revolut_x_trader.dashboard.view import build_intelligence_view
from revolut_x_trader.engine.dual_paper import DualPaperEngine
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


class DualPaperResetRequest(BaseModel):
    account_id: str
    confirm_account_id: str


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    cfg = config or load_config()
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    risk = RiskManager(cfg, db)
    evaluator = PerformanceEvaluator(db)
    orch = TradingOrchestrator(cfg, db)
    dual_paper = DualPaperEngine(cfg, db)

    templates_dir = Path(__file__).resolve().parent / "templates"
    templates = Jinja2Templates(directory=str(templates_dir))

    app = FastAPI(title="Revolut X Autonomous Browser Trader", version="3.2.0")
    app.state.config = cfg
    app.state.db = db
    app.state.risk = risk
    app.state.orch = orch
    app.state.dual_paper = dual_paper

    @app.middleware("http")
    async def only_from_this_dashboard(request: Request, call_next: Any) -> Response:
        """Other web pages in the same browser can send requests here too; they must not press any button."""
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        foreign = (origin is not None and urlsplit(origin).netloc != host) or request.headers.get("sec-fetch-site") in ("cross-site", "same-site")
        known = urlsplit(f"//{host}").hostname in {"127.0.0.1", "localhost", cfg.dashboard.host}
        if request.method not in ("GET", "HEAD") and (foreign or not known):
            return JSONResponse({"detail": "Only the dashboard itself may change anything."}, status_code=403)
        response: Response = await call_next(request)
        return response

    def _system_status() -> dict[str, Any]:
        stopped, stop_reason = risk.is_emergency_stopped()
        active_mode = db.get_state("active_mode", cfg.mode)
        drift_raw = db.get_state("ui_drift_details", "{}")
        try:
            drift_details = json.loads(drift_raw)
        except Exception:
            drift_details = {}
        orders = db.list_orders(limit=200)
        pending_orders = [o for o in orders if o.status in ("PREPARED", "SUBMITTED", "OPEN", "PARTIALLY_FILLED")]
        filled_orders = [o for o in orders if o.status == "FILLED"]
        failed_orders = [o for o in orders if o.status in ("REJECTED", "BLOCKED")]
        unreconciled_orders = [o for o in orders if o.lifecycle_state == "TIMEOUT_UNRECONCILED"]
        utc_today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rec = db.get_latest_reconciliation_report()

        return {
            "active_mode": active_mode,
            "configured_default_mode": cfg.mode,
            "emergency_stop": stopped,
            "emergency_stop_reason": stop_reason,
            "live_can_activate": cfg.can_enable_live_mode(),
            "live_activation_blockers": cfg.live_activation_blockers(),
            "live_suspended": db.get_state("live_suspended", "false") == "true",
            "live_suspended_reason": db.get_state("live_suspended_reason", ""),
            "allow_withdrawals": False,
            "browser_authenticated": db.get_state("browser_authenticated", "false") == "true",
            "browser_session_expired": db.get_state("browser_session_expired", "false") == "true",
            "browser_last_seen": db.get_state("browser_last_seen", ""),
            "browser_last_url": db.get_state("browser_last_url", ""),
            "ui_drift_detected": db.get_state("ui_drift_detected", "false") == "true",
            "ui_drift_details": drift_details,
            "reconciliation_status": db.get_state("reconciliation_status", "NEVER_SYNCED"),
            "reconciliation_last_at": db.get_state("reconciliation_last_at", ""),
            "latest_reconciliation": rec.model_dump() if rec else None,
            "last_cycle_at": db.get_state("last_cycle_at", ""),
            "ai_provider": cfg.ai.provider,
            "ai_triage_model": cfg.ai.triage_model,
            "ai_reasoning_model": cfg.ai.reasoning_model,
            "ollama_status": db.get_state("ollama_status", "UNKNOWN"),
            "ai_calls_local": int(db.get_state("ai_calls_local", "0") or 0),
            "ai_calls_skipped_cache": int(db.get_state("ai_calls_skipped_cache", "0") or 0),
            "pending_browser_jobs": len(db.list_browser_jobs(200, statuses=OPEN_JOB_STATUSES)),
            "order_counts": {
                "pending": len(pending_orders),
                "filled": len(filled_orders),
                "failed": len(failed_orders),
                "unreconciled": len(unreconciled_orders),
            },
            "reserved_buy_quote_paper": round(db.get_reserved_quote_for_buy("PAPER"), 2),
            "reserved_buy_quote_live": round(db.get_reserved_quote_for_buy("LIVE"), 2),
            "daily_pnl_utc_paper": round(db.get_realized_pnl_today("PAPER", utc_today), 2),
            "daily_pnl_utc_live": round(db.get_realized_pnl_today("LIVE", utc_today), 2),
            "daily_fees_utc_paper": round(db.get_fees_today_utc("PAPER", utc_today), 4),
            "daily_fees_utc_live": round(db.get_fees_today_utc("LIVE", utc_today), 4),
            "performance": evaluator.summary_stats(),
        }

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"refresh_seconds": cfg.dashboard.auto_refresh_seconds},
        )

    @app.get("/intel.js")
    async def intel_js():
        return FileResponse(Path(__file__).resolve().parent / "intel.js", media_type="application/javascript")

    @app.get("/api/intelligence-view")
    async def api_intelligence_view():
        return build_intelligence_view(cfg, db, dual_paper)

    @app.get("/api/status")
    async def api_status():
        return _system_status()

    @app.get("/api/system")
    async def api_system():
        return {
            **_system_status(),
            "recent_events": db.list_events(25),
            "ai_analysis_history": db.list_events(20, category="ai_analysis"),
            "news_source_health": db.list_news_source_health(),
            "browser_jobs": [j.model_dump() for j in db.list_browser_jobs(20)],
            "strategy_versions": db.list_strategy_versions(),
        }

    @app.get("/api/news")
    async def api_news(limit: int = 40, confirmed_only: bool = False):
        events = db.list_news_events(limit=limit, confirmed_only=confirmed_only)
        return {
            "events": [e.model_dump() for e in events],
            "source_health": db.list_news_source_health(),
        }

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
        rec = db.get_latest_reconciliation_report()
        snapshots = {}
        for pair in cfg.allowed_pairs:
            s = db.get_latest_snapshot(pair)
            if s:
                snapshots[pair] = s.model_dump()
        return {
            "active_mode": mode,
            "live_portfolio": live_pf.model_dump() if live_pf else None,
            "paper_portfolio": paper_pf.model_dump() if paper_pf else None,
            "latest_reconciliation": rec.model_dump() if rec else None,
            "latest_browser_snapshots": snapshots,
        }

    @app.get("/api/trades")
    async def api_trades(limit: int = 100):
        orders = db.list_orders(limit=limit)
        enriched_orders = []
        for o in orders:
            d = o.model_dump()
            if o.lifecycle_state == "TIMEOUT_UNRECONCILED":
                d["display_badge"] = "UNRECONCILED"
            elif o.is_simulated or o.mode == "PAPER":
                d["display_badge"] = f"SIMULATED · {o.status}"
            else:
                d["display_badge"] = o.status
            enriched_orders.append(d)
        return {
            "trades": [t.model_dump() for t in db.list_trades(limit=limit)],
            "orders": enriched_orders,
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

    # --- Phase 3.2: Macro & Geopolitical Event Intelligence Endpoints ---
    @app.get("/api/macro-intelligence")
    async def api_macro_intelligence(limit: int = 30):
        events = db.list_news_events(limit=limit)
        analyses = db.list_event_analyses(limit=limit)
        theses = db.list_investment_theses(limit=limit)
        lifecycles = {e.id: db.list_event_lifecycle(e.id) for e in events[:20]}
        large_decs = db.list_paper_decisions("PAPER_LARGE", limit=25)
        small_decs = db.list_paper_decisions("PAPER_SMALL", limit=25)
        decision_history = sorted(
            [d.model_dump() for d in (*large_decs, *small_decs)],
            key=lambda x: str(x.get("created_at", "")),
            reverse=True,
        )[:40]
        return {
            "strategy_name": cfg.dual_paper.strategy_name,
            "disclaimer": "Verified facts come from primary/corroborated news sources. All scenario probabilities, return forecasts, and EV calculations are AI estimates, NOT guaranteed market outcomes.",
            "events": [e.model_dump() for e in events],
            "event_lifecycles": lifecycles,
            "analyses": [a.model_dump() for a in analyses],
            "theses": [t.model_dump() for t in theses],
            "decision_history": decision_history,
        }

    # --- Phase 3: Dual Paper Portfolio Endpoints ---
    @app.get("/api/dual-paper")
    async def api_dual_paper():
        return dual_paper.get_comparison_summary()

    @app.post("/api/dual-paper/cycle")
    async def api_dual_paper_cycle(req: CycleRequest):
        return dual_paper.run_shared_cycle(skip_news_fetch=req.skip_news, use_ai=req.use_ai)

    @app.post("/api/dual-paper/reset")
    async def api_dual_paper_reset(req: DualPaperResetRequest):
        try:
            acct = dual_paper.reset_account(req.account_id, req.confirm_account_id)
            return {"reset": acct.account_id, "cash_eur": acct.cash_eur}
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app
