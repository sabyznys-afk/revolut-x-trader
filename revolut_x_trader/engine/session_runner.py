"""Persistent 7-day forward Dual Paper session runner (`PAPER_NEWS_MACRO_V1`).

One tick is strictly ordered:

    news + committee (slow)  ->  queue read-only scan  ->  wait for the Antigravity worker
    ->  validate and ingest  ->  manage positions, then entries  ->  health transition & cycle audit

Python cannot drive Antigravity's `webview_browser`. The runner only writes jobs and reads
results (see docs/ANTIGRAVITY_WORKER.md). Without a fresh worker heartbeat and validated scan,
the session explicitly transitions to `DEGRADED`, refuses new entries, and never reuses stale scans.
It never creates, resets or restarts a session, and never submits real orders.
"""

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

from revolut_x_trader.browser.bridge import OPEN_JOB_STATUSES, AntigravityNativeBrowserAdapter, classify_failure
from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.supervision import (
    ProcessSupervisor,
    SessionHealthEvaluator,
    remove_pid_file,
    write_pid_file,
)
from revolut_x_trader.locks import process_lock
from revolut_x_trader.models import CycleAuditRecord, PaperSessionRecord, new_id, utc_now_iso
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.session_runner")

CYCLE_LOCK = "dual_paper_cycle"
MAX_SCAN_RETRIES = 2  # per tick
RESUME_COMMAND = "python run_bot.py dual-paper-daemon --interval 300"


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class SevenDayPaperSessionRunner:
    def __init__(self, config: AppConfig, db: Database, dual_paper: Optional[DualPaperEngine] = None):
        self.config = config
        self.db = db
        self.dual = dual_paper or DualPaperEngine(config, db)
        self.browser = AntigravityNativeBrowserAdapter(config, db)
        self.risk = RiskManager(config, db)
        self.data_dir = config.resolve_path(config.storage.database_path).parent
        self.lock_path = self.data_dir / "dual_paper_runner.lock"
        self.pid_path = self.data_dir / "dual_paper_runner.pid"
        self.health_eval = SessionHealthEvaluator(config, db)

    # --- status -----------------------------------------------------------------
    def process_alive(self) -> bool:
        with process_lock(self.lock_path) as acquired:
            return not acquired

    def _expired(self, session: PaperSessionRecord) -> bool:
        # A PAUSED session has not started its seven days yet.
        return session.status != "PAUSED" and datetime.now(timezone.utc) >= _parse_iso(session.ends_at)

    def _state(self, session: PaperSessionRecord, alive: bool, interval: int, worker_healthy: bool) -> str:
        if self.risk.is_emergency_stopped()[0]:
            return "STOPPED"
        if session.status == "COMPLETED" or self._expired(session):
            return "COMPLETED"
        if session.strategy_name != self.config.dual_paper.strategy_name:
            return "BLOCKED"
        if not alive:
            return "NOT_RUNNING"
        last = self.db.get_state("last_validated_scan_at", "")
        stale_after = interval + self.config.browser.worker_wait_seconds + 120
        if (
            session.status in ("PAUSED", "DEGRADED")
            or not worker_healthy
            or not last
            or (datetime.now(timezone.utc) - _parse_iso(last)).total_seconds() > stale_after
        ):
            return "WAITING_FOR_BROWSER_WORKER"
        return "RUNNING"

    def status(self) -> dict[str, Any]:
        session, _ = self.dual.ensure_initialized()
        now = datetime.now(timezone.utc)
        alive = self.process_alive()
        interval = int(self.db.get_state("dual_paper_runner_interval", "300") or 300)
        worker = self.browser.queue.worker_status()
        worker_health = worker["worker_health"]
        acct_summaries = {aid: self.dual.get_account_summary(aid) for aid in self.config.dual_paper.accounts}
        session_health = self.health_eval.evaluate(
            session,
            current_cycle_scan_ok=None,
            check_ollama=True,
            account_summaries=acct_summaries,
            now=now,
        )
        started = session.status != "PAUSED"
        remaining_h = max(0.0, (_parse_iso(session.ends_at) - now).total_seconds() / 3600.0) if started else 168.0
        audits = self.db.list_cycle_audits(session.id, limit=5000)
        successful_cycles = sum(1 for a in audits if a.status == "SUCCESS")
        sup = ProcessSupervisor(self.config, self.db).status_summary()
        return {
            "runner_state": self._state(session, alive, interval, bool(worker_health["is_healthy"])),
            "runner_process_alive": alive,
            "session": session.model_dump(),
            "session_health": session_health,
            "worker_health": worker_health,
            "seven_day_clock_started": started,
            "remaining_hours": round(remaining_h, 2),
            "session_expired": self._expired(session),
            "current_cycle": self.db.count_cycle_audits(session.id),
            "completed_successful_cycles": successful_cycles,
            "degraded_duration_seconds": self.health_eval.degraded_duration_seconds(session.id, now=now),
            "pending_browser_jobs": len(worker["open_jobs"]),
            "open_jobs": worker["open_jobs"],
            "pending_job_dir": worker["pending_dir"],
            "result_inbox_dir": worker["inbox_dir"],
            "last_worker_claim": worker["last_worker_claim"],
            "last_validated_scan_at": worker["last_validated_scan_at"],
            "last_runner_tick": self.db.get_state("dual_paper_last_tick", ""),
            "last_error": self.db.get_state("dual_paper_runner_last_error", "") or None,
            "reasoning_model": self.config.ai.reasoning_model,
            "reasoning_model_available": bool(session_health["checks"]["ollama_available"]["ok"]),
            "supervisor_summary": sup,
            "resume_command": RESUME_COMMAND,
            "live_mode_locked": not self.config.can_enable_live_mode(),
        }

    # --- one tick ---------------------------------------------------------------
    def _complete(self, session: PaperSessionRecord) -> dict[str, Any]:
        if session.status != "COMPLETED":
            self.health_eval.transition_session(session, "COMPLETED", "Seven-day session window reached its end.")
        return {
            "timestamp": utc_now_iso(),
            "session_completed": True,
            "reports": self.dual.write_daily_reports(),
            "experiment_report": self.dual.write_experiment_report(session),
        }

    def _ensure_scan_job(self) -> str:
        pairs = Universe(self.config, self.db).active_pairs()
        for job in self.db.list_browser_jobs(50, statuses=OPEN_JOB_STATUSES):
            # A universe-verification scan must not stand in for the trading scan.
            if job.job_type == "multi_pair_scan" and set(pairs) <= set(job.payload.get("pairs", [])):
                return job.id
        return self.browser.queue_multi_pair_scan(pairs).id

    def _await_job(self, job_id: str, wait_seconds: int) -> dict[str, Any]:
        """Wait for the scan. A failed or rejected one is asked again while this tick still has time."""
        deadline = time.monotonic() + max(0, wait_seconds)
        retries = 0
        while True:
            self.browser.queue.process_inbox()
            job = self.db.get_browser_job(job_id)
            done = job is None or job.status not in OPEN_JOB_STATUSES
            if time.monotonic() >= deadline or self.risk.is_emergency_stopped()[0]:
                break
            if done:
                cause = classify_failure(job.error) if job else "OTHER"
                hopeless = cause in ("HUMAN_ACTION_NEEDED", "WORKER_HAS_NO_BROWSER_TOOL")
                if (job and job.status == "VALIDATED") or hopeless or retries >= MAX_SCAN_RETRIES:
                    break
                retries += 1
                job_id = self._ensure_scan_job()
                continue
            time.sleep(2)
        return {
            "job_id": job_id, "status": job.status if job else "UNKNOWN",
            "error": job.error if job else None, "retries": retries,
        }

    def _idle(self, seconds: float, job_id: Optional[str]) -> Optional[str]:
        """Sleep until the next tick, but return the scan at once if the worker delivers it late.

        Its prices are refused after 120 s, so leaving it for the next tick would waste it. If the scan
        is gone and the worker shows up again, one new scan is queued instead of waiting for the tick.
        """
        deadline = time.monotonic() + seconds
        requeued = False
        while (remaining := deadline - time.monotonic()) > 0:
            if job_id is None:
                time.sleep(remaining)
                break
            self.browser.queue.process_inbox()
            self.browser.queue.expire_stale_jobs()
            job = self.db.get_browser_job(job_id)
            if job is not None and job.status == "VALIDATED":
                return job.id
            if not requeued and (job is None or job.status not in OPEN_JOB_STATUSES):
                worker = self.browser.queue.worker_health.health()
                if worker["is_healthy"] and worker["state"] == "POLLING" and not self.risk.is_emergency_stopped()[0]:
                    job_id, requeued = self._ensure_scan_job(), True
            time.sleep(min(2.0, remaining))
        return None

    def _snapshot_equities(self) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, Any]]]:
        equities: dict[str, float] = {}
        fees: dict[str, float] = {}
        summaries: dict[str, dict[str, Any]] = {}
        for aid in self.config.dual_paper.accounts:
            s = self.dual.get_account_summary(aid)
            summaries[aid] = s
            equities[aid] = float(s.get("current_equity_eur", 0.0) or 0.0)
            fees[aid] = float(s.get("trading_fees_eur", 0.0) or 0.0)
        return equities, fees, summaries

    def run_single_tick(
        self,
        queue_browser_scan: bool = False,
        skip_news_fetch: bool = False,
        use_ai: bool = True,
        wait_seconds: int = 0,
        delivered_scan_job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """`delivered_scan_job_id`: a scan that validated between ticks. News and reasoning are then
        skipped, because they take minutes and the prices are only good for two."""
        tick_started_at = utc_now_iso()
        tick_t0 = time.monotonic()
        stopped, stop_reason = self.risk.is_emergency_stopped()
        session, _ = self.dual.ensure_initialized()
        cycle_number = self.db.count_cycle_audits(session.id) + 1

        if stopped:
            self.health_eval.transition_session(session, "STOPPED", f"Emergency STOP active: {stop_reason}")
            return {"timestamp": utc_now_iso(), "skipped": True, "reason": f"Emergency STOP active: {stop_reason}"}

        if session.status == "COMPLETED" or self._expired(session):
            return self._complete(session)
        if session.strategy_name != self.config.dual_paper.strategy_name:
            return {
                "timestamp": utc_now_iso(),
                "skipped": True,
                "blocked": True,
                "reason": f"Latest session is {session.strategy_name}. Run: python run_bot.py dual-paper-start",
            }

        owner = new_id("runner")
        if not self.db.acquire_lock(CYCLE_LOCK, owner, ttl_seconds=3600):
            return {"timestamp": utc_now_iso(), "skipped": True, "reason": "Another dual paper cycle is running."}
        self.db.set_state("dual_paper_cycle_owner", owner)
        eq_before, _, _ = self._snapshot_equities()
        job_id: Optional[str] = None
        scan: Optional[dict[str, Any]] = None
        try:
            self.browser.queue.process_inbox()
            self.browser.queue.expire_stale_jobs()
            intel = self.dual.gather_intelligence(
                skip_news_fetch=skip_news_fetch or delivered_scan_job_id is not None,
                use_ai=use_ai,
                analyze=delivered_scan_job_id is None,
            )

            if delivered_scan_job_id is not None:
                job_id = delivered_scan_job_id
                scan = {"job_id": job_id, "status": "VALIDATED", "error": None, "delivered_between_ticks": True}
            elif queue_browser_scan and not self.risk.is_emergency_stopped()[0]:
                job_id = self._ensure_scan_job()
                scan = self._await_job(job_id, wait_seconds)
                job_id = scan["job_id"]

            # Always run: open positions are monitored even when the scan failed; entries are blocked then.
            cycle = self.dual.execute_cycle(intel, scan_job_id=job_id)
            scan_ok = bool(cycle["scan"]["ok"])
            eq_after, fees_after, acct_summaries = self._snapshot_equities()

            # Evaluate full 8-point health after this cycle's scan & reconciliation.
            health = self.health_eval.evaluate(
                session,
                current_cycle_scan_ok=scan_ok,
                check_ollama=use_ai,
                account_summaries=acct_summaries,
            )
            worker_id = health["worker_health"].get("worker_id")
            if health["target_status"] == "ACTIVE" and session.status == "DEGRADED":
                # Recover WITHOUT touching original started_at / ends_at.
                self.health_eval.transition_session(
                    session,
                    "ACTIVE",
                    "Recovered: fresh validated scan, healthy worker heartbeat, and reconciled ledgers.",
                    worker_id=worker_id,
                    job_id=job_id,
                )
            elif health["target_status"] == "ACTIVE" and session.status == "PAUSED":
                session = self.dual.activate_session()
                self.db.record_session_transition(
                    self._make_transition(session.id, "PAUSED", "ACTIVE", "Initial validated scan started 7-day window.", worker_id, job_id)
                )
            elif health["target_status"] in ("DEGRADED", "STOPPED", "COMPLETED") and session.status != health["target_status"]:
                reason = "; ".join(health["degraded_reasons"]) or f"transition to {health['target_status']}"
                self.health_eval.transition_session(
                    session,
                    health["target_status"],
                    reason,
                    worker_id=worker_id,
                    job_id=job_id,
                )

            all_decs = [d for decs in (cycle.get("decisions") or {}).values() for d in decs]
            trades_opened = sum(1 for d in all_decs if d.get("side") == "BUY" and d.get("decision") in ("EXECUTED", "PARTIALLY_EXECUTED"))
            trades_closed = sum(len(ex) for ex in (cycle.get("exits") or {}).values())
            skipped_decs = [d for d in all_decs if str(d.get("decision", "")).startswith(("SKIPPED_", "WAITING_"))]
            committee_decisions = [
                {
                    "thesis_id": t.get("id"),
                    "event_id": t.get("event_id"),
                    "pair": t.get("pair"),
                    "committee_decision": t.get("committee_decision"),
                    "net_expected_value_pct": t.get("net_expected_value_pct"),
                }
                for t in (cycle.get("theses") or [])
                if isinstance(t, dict)
            ]
            audit_status = "SUCCESS" if (scan_ok and health["healthy"]) else "DEGRADED"
            rec_map = health["checks"]["ledgers_reconciled"]["accounts"]
            self.db.save_cycle_audit(
                CycleAuditRecord(
                    session_id=session.id,
                    cycle_number=cycle_number,
                    status=audit_status,  # type: ignore[arg-type]
                    started_at=tick_started_at,
                    ended_at=utc_now_iso(),
                    duration_seconds=round(time.monotonic() - tick_t0, 2),
                    research_ok=bool(health["checks"]["research_healthy"]["ok"]),
                    research_summary={"detail": health["checks"]["research_healthy"]["detail"]},
                    events_analyzed=int(cycle.get("events_analyzed", 0)),
                    ai_model_used=self.config.ai.reasoning_model if use_ai else "disabled",
                    committee_decisions=committee_decisions,
                    browser_job_id=job_id,
                    scan_validated=scan_ok,
                    scan_error="; ".join(cycle["scan"].get("failures", [])) or None,
                    market_timestamps=health["market_timestamps"],
                    reconciliation_ok=bool(health["checks"]["ledgers_reconciled"]["ok"]),
                    reconciliation_details=rec_map,
                    trades_opened=trades_opened,
                    trades_closed=trades_closed,
                    skipped_opportunities=len(skipped_decs),
                    skip_reasons=[
                        {"account_id": d.get("account_id"), "pair": d.get("pair"), "code": d.get("decision"), "reason": d.get("reason")}
                        for d in skipped_decs[:50]
                    ],
                    equity_before=eq_before,
                    equity_after=eq_after,
                    fees_eur=fees_after,
                    worker_health=health["worker_health"],
                    error="; ".join(health["degraded_reasons"]) or None,
                )
            )
            self.db.set_state("dual_paper_last_tick", utc_now_iso())
            return {
                "timestamp": utc_now_iso(),
                "cycle_number": cycle_number,
                "audit_status": audit_status,
                "session_status": session.status,
                "queued_browser_scan_job": job_id,
                "scan": scan,
                "waiting_for_browser_worker": not scan_ok,
                "health": health,
                "cycle": cycle,
            }
        except Exception as exc:
            self.db.save_cycle_audit(
                CycleAuditRecord(
                    session_id=session.id,
                    cycle_number=cycle_number,
                    status="FAILED",
                    started_at=tick_started_at,
                    ended_at=utc_now_iso(),
                    duration_seconds=round(time.monotonic() - tick_t0, 2),
                    browser_job_id=job_id,
                    scan_validated=False,
                    equity_before=eq_before,
                    equity_after=eq_before,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise
        finally:
            self.db.release_lock(CYCLE_LOCK, owner)

    @staticmethod
    def _make_transition(
        session_id: str,
        from_status: str,
        to_status: str,
        reason: str,
        worker_id: Optional[str],
        job_id: Optional[str],
    ) -> Any:
        from revolut_x_trader.models import SessionStateTransition

        return SessionStateTransition(
            session_id=session_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            worker_id=worker_id,
            job_id=job_id,
            process_id=os.getpid(),
        )

    # --- daemon -----------------------------------------------------------------
    def run_loop(self, interval_seconds: int = 300, max_ticks: Optional[int] = None, use_ai: bool = True) -> None:
        interval = max(30, interval_seconds)
        with process_lock(self.lock_path) as acquired:
            if not acquired:
                raise RuntimeError("A dual-paper daemon is already running for this database.")
            my_pid = os.getpid()
            write_pid_file(self.pid_path, my_pid)
            try:
                # A killed daemon can leave its cycle lock behind; we now hold the only process lock.
                self.db.release_lock(CYCLE_LOCK, self.db.get_state("dual_paper_cycle_owner", ""))
                self.db.set_state("dual_paper_runner_interval", str(interval))
                ticks = 0
                delivered: Optional[str] = None
                while True:
                    ticks += 1
                    started = time.monotonic()
                    res: dict[str, Any] = {}
                    try:
                        res = self.run_single_tick(
                            queue_browser_scan=True,
                            use_ai=use_ai,
                            wait_seconds=self.config.browser.worker_wait_seconds,
                            delivered_scan_job_id=delivered,
                        )
                        self.db.set_state("dual_paper_runner_last_error", "")
                    except Exception as exc:  # one bad tick must not end a seven-day run
                        logger.exception("Runner tick #%d failed", ticks)
                        self.db.set_state("dual_paper_runner_last_error", f"{utc_now_iso()} {type(exc).__name__}: {exc}")
                        self.db.log_event("session", f"Runner tick failed: {exc}", level="ERROR")
                    logger.info(
                        "tick #%d: session=%s audit=%s skipped=%s waiting_for_worker=%s completed=%s",
                        ticks,
                        res.get("session_status"),
                        res.get("audit_status"),
                        res.get("skipped"),
                        res.get("waiting_for_browser_worker"),
                        res.get("session_completed"),
                    )
                    if res.get("session_completed") or (max_ticks is not None and ticks >= max_ticks):
                        break
                    target_interval = interval
                    if res.get("waiting_for_browser_worker"):
                        target_interval = max(interval, self.config.supervision.degraded_backoff_seconds)
                    waiting_for = res.get("queued_browser_scan_job") if res.get("waiting_for_browser_worker") else None
                    delivered = self._idle(max(5.0, target_interval - (time.monotonic() - started)), waiting_for)
            finally:
                remove_pid_file(self.pid_path, owner_pid=my_pid)
