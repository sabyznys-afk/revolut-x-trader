"""What must be true before the forward experiment may start, and what is merely worth knowing."""

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from revolut_x_trader.browser.bridge import BrowserJobQueue
from revolut_x_trader.market.quality import parse_iso
from revolut_x_trader.market.scan_proof import verify_scan
from revolut_x_trader.research.pipeline import runner_alive
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.risk.guardrails import RiskManager

if TYPE_CHECKING:
    from revolut_x_trader.engine.dual_paper import DualPaperEngine

WORKER_RECENT_MINUTES = 30
RESEARCH_RECENT_MINUTES = 60


def _recent(ts: str, minutes: int) -> bool:
    return bool(ts) and datetime.now(timezone.utc) - parse_iso(ts) <= timedelta(minutes=minutes)


def activation_blockers(dual: "DualPaperEngine", require_model: bool) -> list[str]:
    """Reasons the seven-day clock must not start, apart from the scan itself."""
    blockers: list[str] = []
    stopped, reason = RiskManager(dual.config, dual.db).is_emergency_stopped()
    if stopped:
        blockers.append(f"Emergency STOP active: {reason}")
    if dual.config.can_enable_live_mode():
        blockers.append("LIVE mode is not locked.")
    for account_id in ("PAPER_LARGE", "PAPER_SMALL"):
        if not dual.get_account_summary(account_id)["reconciled"]:
            blockers.append(f"{account_id} ledger does not reconcile.")
    if require_model:
        ollama, model = dual.macro_engine.ollama, dual.config.ai.reasoning_model
        if not (ollama.is_available() and ollama.has_model(model)):
            blockers.append(f"Reasoning model {model} is not available in Ollama.")
    return blockers


def preflight(dual: "DualPaperEngine") -> dict[str, Any]:
    config, db = dual.config, dual.db
    pairs = Universe(config, db).active_pairs()
    latest = dual.latest_scan_job_id()
    proof = verify_scan(db, latest, pairs, config.dual_paper.macro_engine.max_snapshot_age_seconds)
    session, _ = dual.ensure_initialized()
    fx = dual.fx.get_eur_usd_rate()
    blockers = activation_blockers(dual, require_model=True)
    if session.strategy_name != config.dual_paper.strategy_name:
        blockers.append(f"Latest session is {session.strategy_name}; run dual-paper-start.")
    if not proof.ok:
        blockers.append("No current validated Revolut X scan: " + "; ".join(proof.failures[:3]))
    queue = BrowserJobQueue(config, db)
    worker = queue.worker_health.health()
    causes = queue.failure_breakdown()
    steps: list[str] = []
    if not worker["is_healthy"]:
        seen = worker["last_heartbeat_at"] or "never"
        blockers.append(f"No Antigravity browser worker is active (state {worker['state']}, last seen {seen}).")
        steps.append("Open Antigravity and paste the text printed by: worker-prompt")
    if not runner_alive(config):
        blockers.append("The paper runner is not running for this database.")
        steps.append("Start it with: dual-paper-daemon --interval 300")
    if any("Reasoning model" in b for b in blockers):
        steps.append("Open the Ollama app (a bare 'ollama serve' ignores the model folder set in the app); it needs about 10 GB of free memory for the 12B model.")
    warnings: list[str] = []
    if not _recent(db.get_state("browser_worker_last_claim", ""), WORKER_RECENT_MINUTES):
        warnings.append(f"The Antigravity worker has claimed no job in {WORKER_RECENT_MINUTES} minutes.")
    if not _recent(db.get_state("research_last_collect", ""), RESEARCH_RECENT_MINUTES):
        warnings.append(f"No research collection in {RESEARCH_RECENT_MINUTES} minutes.")
    if not fx.available and any(p.endswith("-USD") for p in pairs):
        warnings.append("No verified EUR/USD rate: USD pairs will be skipped.")
    return {
        "ready": not blockers,
        "database": config.resolve_path(config.storage.database_path).name,
        "next_steps": steps,
        "recent_scan_failure_causes": causes,
        "blockers": blockers,
        "warnings": warnings,
        "session": {"id": session.id, "status": session.status, "strategy": session.strategy_name},
        "eligible_pairs": pairs,
        "latest_scan": proof.summary(),
        "fx_available": fx.available,
        "reasoning_model": config.ai.reasoning_model,
        "live_mode_locked": not config.can_enable_live_mode(),
        "note": "The clock starts on the first tick whose own scan validates while there are no blockers.",
    }
