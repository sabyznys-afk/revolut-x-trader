"""One read-only view model shared by the local dashboard and the public static export.

Everything here is derived from stored records. "Outcome" and "lesson" lines are computed by
fixed rules from closed trades and later observed prices; they are not AI commentary. No file
paths, job scripts, balances of real accounts or credentials are included.
"""

from typing import Any, Optional

from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.session_runner import SevenDayPaperSessionRunner
from revolut_x_trader.market.macro_context import MacroContextService
from revolut_x_trader.research.cross_asset import load_cross_asset
from revolut_x_trader.research.market_data import current_observations
from revolut_x_trader.research.service import research_status, source_health
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.models import InvestmentThesis, NewsEvent
from revolut_x_trader.storage.db import Database

_RUNNER_FIELDS = (
    "runner_state", "runner_process_alive", "seven_day_clock_started", "remaining_hours",
    "last_validated_scan_at", "last_runner_tick", "pending_browser_jobs",
    "reasoning_model", "reasoning_model_available", "live_mode_locked",
    "current_cycle", "completed_successful_cycles", "degraded_duration_seconds",
)


def _event_row(db: Database, event: NewsEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "headline": event.headline,
        "categories": event.categories,
        "published_at": event.published_at,
        "event_time": event.actual_event_at,
        "detected_at": event.detected_at,
        "revised_at": event.revised_at,
        "publication_time_estimated": event.timestamp_estimated,
        "confirmed": event.confirmed,
        "impact": event.expected_impact,
        "retracted": event.retracted,
        "lifecycle_state": event.lifecycle_state,
        "revision": event.revision,
        "primary_source": event.source_urls[0] if event.source_urls else None,
        "corroborating_sources": event.source_urls[1:],
        "independent_origins": event.independent_origins,
        "affected_assets": event.affected_assets,
        "lifecycle": [
            {k: row.get(k) for k in ("from_state", "to_state", "reason", "created_at")}
            for row in db.list_event_lifecycle(event.id)
        ],
    }


def _outcome(db: Database, thesis: InvestmentThesis) -> dict[str, Any]:
    trades = [
        t for account in ("PAPER_LARGE", "PAPER_SMALL")
        for t in db.list_paper_trades(account, limit=500)
        if t.thesis_id == thesis.id
    ]
    closed = [t for t in trades if t.status == "CLOSED"]
    move: Optional[float] = None
    if thesis.pair and thesis.reference_price:
        snap = db.get_latest_snapshot(thesis.pair)
        if snap and snap.timestamp > thesis.created_at:
            move = round((snap.last_price - thesis.reference_price) / thesis.reference_price * 100.0, 3)
    net = round(sum(t.total_pnl_eur for t in closed), 4) if closed else None
    if closed:
        verdict = "Profitable after costs" if (net or 0) > 0 else "Lost after costs"
        lesson = f"Closed {len(closed)} paper trade(s), net €{net:+.2f}. One outcome is not evidence of skill."
    elif thesis.committee_decision in ("STRONG_BUY", "BUY"):
        verdict, lesson = "Not yet evaluable", "No closed trade for this thesis."
    else:
        verdict = "Refused - no position"
        lesson = (
            f"Price is {move:+.2f}% since the refusal (informational; a single move proves nothing)."
            if move is not None else "No later price observation yet."
        )
    return {
        "net_pnl_eur": net,
        "price_move_since_thesis_pct": move,
        "verdict": verdict,
        "lesson": lesson,
        "trades": [
            {
                "account": t.account_id, "pair": t.pair, "status": t.status, "net_pnl_eur": t.total_pnl_eur,
                "opened_at": t.opened_at, "closed_at": t.closed_at,
            }
            for t in trades
        ],
    }


def _position_row(db: Database, account_id: str, position: Any) -> dict[str, Any]:
    thesis = db.get_investment_thesis(position.thesis_id) if position.thesis_id else None
    latest = db.list_position_monitoring(account_id, position.pair, limit=1)
    return {
        **position.model_dump(),
        "thesis_summary": thesis.thesis_summary if thesis else None,
        "thesis_status": thesis.status if thesis else None,
        "invalidation_conditions": thesis.invalidation_conditions if thesis else [],
        "horizon_ends_at": position.thesis_expires_at,
        "monitoring": {k: latest[0].get(k) for k in ("created_at", "outcome", "reason", "risk_to_stop_eur")} if latest else None,
    }


def _market(db: Database) -> dict[str, Any]:
    """Stored research context only: rendering a dashboard never calls a provider."""
    cached = db.get_ai_cache(MacroContextService.CACHE_KEY)
    macro = cached["response"] if cached else {}
    observations = current_observations(db)
    return {
        "cross_asset": load_cross_asset(db),
        "macro": [
            {k: v.get(k) for k in ("description", "value", "unit", "observation_date", "quality_status")}
            for v in macro.get("indicators", {}).values()
        ],
        "observations": observations["fresh"],
        "unavailable": sorted({*macro.get("unavailable", []), *observations["missing"]}),
        "releases": [o.model_dump() for o in db.list_expectations(limit=10)],
    }


def _research(config: AppConfig, db: Database) -> dict[str, Any]:
    status = research_status(config, db)
    analyses = db.list_event_analyses(limit=1)
    return {
        "collector_running": status["daemon_running"],
        "last_collect_at": status["last_collect_at"],
        "stored_items": status["stored_items"],
        "stored_dossiers": status["stored_dossiers"],
        "pipeline": {k: v for k, v in status["pipeline"].items() if k != "database"},
        "sources": [
            {k: row[k] for k in ("name", "tier", "state", "last_success_at", "last_status", "consecutive_failures")}
            for row in source_health(config, db)
        ],
        "x": {k: v for k, v in status["x"].items() if k != "token_env_var"},
        "universe": [
            {k: e.get(k) for k in ("pair", "state", "verified_at", "active", "drivers")} for e in Universe(config, db).report()
        ],
        "last_ai_analysis_at": analyses[0].created_at if analyses else None,
    }


def _portfolio(db: Database, dual: DualPaperEngine, account_id: str) -> dict[str, Any]:
    summary = dual.get_account_summary(account_id)
    session_id = db.get_paper_account(account_id).session_id  # type: ignore[union-attr]
    session = db.get_latest_paper_session()
    started = session.started_at if session and session.status != "PAUSED" else "9999"
    trades = [t for t in db.list_paper_trades(account_id, limit=500) if t.opened_at >= started]
    decisions = [d for d in db.list_paper_decisions(account_id, limit=300) if d.session_id == session_id]
    categories: dict[str, dict[str, float]] = {}
    for trade in trades:
        if trade.status != "CLOSED":
            continue
        event = db.get_news_event(trade.event_id) if trade.event_id else None
        for category in (event.categories if event else ["uncategorised"]):
            row = categories.setdefault(category, {"trades": 0, "net_pnl_eur": 0.0})
            row["trades"] += 1
            row["net_pnl_eur"] = round(row["net_pnl_eur"] + trade.total_pnl_eur, 4)
    keys = (
        "label", "starting_capital_eur", "current_equity_eur", "available_cash_eur", "invested_capital_eur",
        "total_net_pnl_eur", "return_pct", "max_drawdown_pct", "trading_fees_eur", "fx_costs_eur",
        "realized_fx_pnl_eur", "realized_pnl_eur", "unrealized_pnl_eur", "trade_count", "closed_trade_count",
        "open_positions_count", "skipped_decisions_count", "win_rate_pct", "profit_factor", "reconciled", "reconciliation_residual_eur", "stale_marks",
    )
    return {
        **{k: summary.get(k) for k in keys},
        "equity_curve": [
            {"t": p.timestamp, "equity_eur": p.equity_eur, "drawdown_pct": p.drawdown_pct}
            for p in db.list_paper_equity_curve(account_id, limit=2000) if p.session_id == session_id
        ],
        "positions": [_position_row(db, account_id, p) for p in db.list_paper_positions(account_id)],
        "trade_history": [t.model_dump() for t in trades[:100]],
        "skipped": [
            {"at": d.created_at, "pair": d.pair, "code": d.decision, "reason": d.reason}
            for d in decisions if d.decision.startswith("SKIPPED_")
        ][:50],
        "by_event_category": categories,
    }


def build_intelligence_view(config: AppConfig, db: Database, dual: DualPaperEngine, limit: int = 20) -> dict[str, Any]:
    status = SevenDayPaperSessionRunner(config, db, dual_paper=dual).status()
    session = status["session"]
    theses = db.list_investment_theses(limit=limit)
    analyses = {a.id: a for a in db.list_event_analyses(limit=200)}

    recent = db.list_recent_news_events("1970-01-01", limit=40)
    events = {e.id: e for e in recent}
    for thesis in theses:
        if thesis.event_id not in events:
            event = db.get_news_event(thesis.event_id)
            if event:
                events[event.id] = event

    journal: list[dict[str, Any]] = []
    for thesis in theses:
        analysis = analyses.get(thesis.analysis_id)
        event = events.get(thesis.event_id)
        journal.append({
            "thesis_id": thesis.id,
            "at": thesis.created_at,
            "headline": event.headline if event else (analysis.event_headline if analysis else thesis.event_id),
            "decision": thesis.committee_decision,
            "pair": thesis.pair,
            "model": thesis.model_used,
            "confidence": thesis.ai_confidence,
            "traded_or_refused_because": "; ".join(thesis.validation_errors) or thesis.thesis_summary,
            "known_at_the_time": {
                "sources": (analysis.source_references if analysis else []) or (event.source_urls if event else []),
                "what_happened": analysis.what_happened if analysis else "",
                "verified_facts": analysis.verified_facts if analysis else [],
                "interpretations": analysis.interpretations if analysis else [],
                "speculation": analysis.speculation_notes if analysis else [],
                "unknowns": analysis.unknowns if analysis else [],
                "macro_environment": analysis.macro_environment if analysis else "",
                "expectations": analysis.market_expectations if analysis else "",
                "surprise": analysis.surprise_assessment if analysis else "",
                "first_order": analysis.first_order_impact if analysis else "",
                "second_order": analysis.second_order_impact if analysis else "",
                "transmission": analysis.transmission_channels if analysis else [],
            },
            "asset_comparison": [
                {
                    "asset": a.asset, "direction": a.direction, "impact_score": a.impact_score,
                    "confidence": a.confidence, "why": a.transmission_note, "chosen": a.asset == thesis.selected_asset,
                }
                for a in (analysis.asset_impacts if analysis else [])
            ],
            "scenarios": [s.model_dump() for s in (thesis.bull_scenario, thesis.base_scenario, thesis.bear_scenario)],
            "net_expected_value_pct": thesis.net_expected_value_pct,
            "counter_thesis": thesis.counter_thesis,
            "invalidation_conditions": thesis.invalidation_conditions,
            "red_team": thesis.challenge,
            "roles": [r.model_dump() for r in thesis.committee_reviews],
            "outcome": _outcome(db, thesis),
        })

    return {
        "architecture_note": "One local reasoning model answering in six analytical roles, plus a second red-team call to the same model. These are not independent agents.",
        "estimate_note": "Verified facts come from sources. Probabilities, returns, EV and confidence are AI estimates.",
        "runner": {
            **{k: status.get(k) for k in _RUNNER_FIELDS},
            "health_dimensions": {
                "process_running": bool(status.get("runner_process_alive")),
                "worker_healthy": bool((status.get("worker_health") or {}).get("is_healthy")),
                "last_cycle_succeeded": bool(
                    (status.get("session_health") or {}).get("checks", {}).get("current_scan_validated", {}).get("ok")
                    and (status.get("completed_successful_cycles") or 0) > 0
                ),
                "experiment_active": session.get("status") == "ACTIVE" and bool((status.get("session_health") or {}).get("healthy")),
            },
            "degraded_reasons": (status.get("session_health") or {}).get("degraded_reasons", []),
            "worker_state": (status.get("worker_health") or {}).get("state", "MISSING"),
            "session": {k: session.get(k) for k in ("id", "strategy_name", "status", "started_at", "ends_at")},
        },
        "events": [_event_row(db, e) for e in events.values()],
        "market": _market(db),
        "research": _research(config, db),
        "journal": journal,
        "portfolios": {a: _portfolio(db, dual, a) for a in config.dual_paper.accounts},
    }
