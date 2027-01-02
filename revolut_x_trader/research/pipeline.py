"""Where research stops: item -> event -> verified -> material -> analysed -> thesis -> paper decision.

The collector stores and verifies but never calls the reasoning model. That happens in the paper runner's
tick, in `research-analyze`, or in `research-daemon --analyze`. A database with only a collector therefore
fills with items and keeps zero analyses, which used to look like a defect with no explanation.
"""

from datetime import datetime, timedelta, timezone
from typing import Any

from revolut_x_trader.config import AppConfig
from revolut_x_trader.locks import process_lock
from revolut_x_trader.storage.db import Database


def runner_alive(config: AppConfig) -> bool:
    lock = config.resolve_path(config.storage.database_path).parent / "dual_paper_runner.lock"
    if not lock.exists():
        return False
    with process_lock(lock) as acquired:
        return not acquired


def pipeline_status(config: AppConfig, db: Database) -> dict[str, Any]:
    """Counts per stage and, where the flow stops, the reason. Reads only what is stored."""
    since = datetime.now(timezone.utc) - timedelta(hours=config.news.max_event_age_hours)
    events = db.list_recent_news_events(since.isoformat())
    confirmed = [e for e in events if e.confirmed and not e.retracted]
    dated = [e for e in confirmed if not e.timestamp_estimated]
    eligible = [e for e in dated if e.expected_impact in ("MEDIUM", "HIGH") or e.highest_tier == "official"]
    with db.connect() as conn:
        analysed = {r[0] for r in conn.execute("SELECT DISTINCT event_id FROM event_analyses WHERE ai_available = 1")}
        theses = dict(conn.execute("SELECT status, COUNT(*) FROM investment_theses WHERE payload_json NOT LIKE '%\"model_used\":\"unavailable\"%' GROUP BY status").fetchall())
        decisions = dict(conn.execute("SELECT decision, COUNT(*) FROM paper_account_decisions GROUP BY decision").fetchall())
    waiting = [e for e in eligible if e.id not in analysed]
    alive = runner_alive(config)
    attempt = db.get_state("analysis_last_attempt", "") or None
    blocked: list[str] = []
    if waiting:
        if not config.ai.enabled:
            blocked.append("AI reasoning is switched off in the configuration.")
        elif attempt is None and not alive:
            blocked.append(
                "Nothing has asked the reasoning model: only a collector works on this database. Start the paper "
                "runner, or run research-analyze or research-daemon --analyze."
            )
        elif db.get_state("ollama_status", "") == "UNAVAILABLE":
            blocked.append(f"Reasoning model {config.ai.reasoning_model} did not answer at the last attempt. Is Ollama running?")
        elif not alive:
            blocked.append("No process is analysing now; the last attempt was at " + (attempt or "an unknown time") + ".")
    return {
        "database": config.resolve_path(config.storage.database_path).name,
        "window_hours": config.news.max_event_age_hours,
        "stored_items": db.count_research_items(),
        "events_in_window": len(events),
        "verified": len(confirmed),
        "verified_with_known_time": len(dated),
        "eligible_for_reasoning": len(eligible),
        "analysed_in_window": len(eligible) - len(waiting),
        "waiting_for_reasoning": len(waiting),
        "stored_dossiers": db.count_research_dossiers(),
        "analyses_by_model": len(analysed),
        "theses_by_status": theses,
        "paper_decisions": decisions,
        "runner_alive": alive,
        "last_analysis_attempt": attempt,
        "blocked_by": blocked,
    }
