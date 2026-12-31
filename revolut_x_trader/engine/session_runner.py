"""Persistent 7-day forward Dual Paper session runner (`PAPER_NEWS_MACRO_V1`).

One tick is strictly ordered:

    news + committee (slow)  ->  queue read-only scan  ->  wait for the Antigravity worker
    ->  validate and ingest  ->  manage positions, then entries

Python cannot drive Antigravity's `webview_browser`. The runner only writes jobs and reads
results (see docs/ANTIGRAVITY_WORKER.md). Without a worker nothing trades and the status says so.
It never creates, resets or restarts a session, and never submits real orders.
"""

import logging
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from revolut_x_trader.browser.bridge import OPEN_JOB_STATUSES, AntigravityNativeBrowserAdapter
from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.market.quality import check_snapshot
from revolut_x_trader.models import PaperSessionRecord, new_id, utc_now_iso
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.session_runner")

CYCLE_LOCK = "dual_paper_cycle"
RESUME_COMMAND = "python run_bot.py dual-paper-daemon --interval 300"


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@contextmanager
def _process_lock(path: Path) -> Iterator[bool]:
    """OS-level single-instance lock; the OS releases it if the process dies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    locked = False
    try:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError:
            locked = False
        yield locked
    finally:
        if locked and sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


class SevenDayPaperSessionRunner:
    def __init__(self, config: AppConfig, db: Database, dual_paper: Optional[DualPaperEngine] = None):
        self.config = config
        self.db = db
        self.dual = dual_paper or DualPaperEngine(config, db)
        self.browser = AntigravityNativeBrowserAdapter(config, db)
        self.risk = RiskManager(config, db)
        self.lock_path = config.resolve_path(config.storage.database_path).parent / "dual_paper_runner.lock"

    # --- status -----------------------------------------------------------------
    def process_alive(self) -> bool:
        with _process_lock(self.lock_path) as acquired:
            return not acquired

    def _expired(self, session: PaperSessionRecord) -> bool:
        # A PAUSED session has not started its seven days yet.
        return session.status == "ACTIVE" and datetime.now(timezone.utc) >= _parse_iso(session.ends_at)

    def _state(self, session: PaperSessionRecord, alive: bool, interval: int) -> str:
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
        if session.status == "PAUSED" or not last or (datetime.now(timezone.utc) - _parse_iso(last)).total_seconds() > stale_after:
            return "WAITING_FOR_BROWSER_WORKER"
        return "RUNNING"

    def status(self) -> dict[str, Any]:
        session, _ = self.dual.ensure_initialized()
        now = datetime.now(timezone.utc)
        alive = self.process_alive()
        interval = int(self.db.get_state("dual_paper_runner_interval", "300") or 300)
        worker = self.browser.queue.worker_status()
        started = session.status != "PAUSED"
        remaining_h = max(0.0, (_parse_iso(session.ends_at) - now).total_seconds() / 3600.0) if started else 168.0
        return {
            "runner_state": self._state(session, alive, interval),
            "runner_process_alive": alive,
            "session": session.model_dump(),
            "seven_day_clock_started": started,
            "remaining_hours": round(remaining_h, 2),
            "session_expired": self._expired(session),
            "pending_browser_jobs": len(worker["open_jobs"]),
            "open_jobs": worker["open_jobs"],
            "pending_job_dir": worker["pending_dir"],
            "result_inbox_dir": worker["inbox_dir"],
            "last_worker_claim": worker["last_worker_claim"],
            "last_validated_scan_at": worker["last_validated_scan_at"],
            "last_runner_tick": self.db.get_state("dual_paper_last_tick", ""),
            "last_error": self.db.get_state("dual_paper_runner_last_error", "") or None,
            "reasoning_model": self.config.ai.reasoning_model,
            "reasoning_model_available": self.dual.macro_engine.ollama.is_available()
            and self.dual.macro_engine.ollama.has_model(self.config.ai.reasoning_model),
            "resume_command": RESUME_COMMAND,
            "live_mode_locked": not self.config.can_enable_live_mode(),
        }

    # --- one tick ---------------------------------------------------------------
    def _complete(self, session: PaperSessionRecord) -> dict[str, Any]:
        if session.status != "COMPLETED":
            session.status = "COMPLETED"
            self.db.save_paper_session(session)
            self.db.log_event("session", f"Session {session.id} reached its end and was closed.")
        return {"timestamp": utc_now_iso(), "session_completed": True, "reports": self.dual.write_daily_reports()}

    def _ensure_scan_job(self) -> str:
        for job in self.db.list_browser_jobs(50, statuses=OPEN_JOB_STATUSES):
            if job.job_type == "multi_pair_scan":
                return job.id
        return self.browser.queue_multi_pair_scan(self.config.dual_paper.pairs).id

    def _await_job(self, job_id: str, wait_seconds: int) -> dict[str, Any]:
        deadline = time.monotonic() + max(0, wait_seconds)
        while True:
            self.browser.queue.process_inbox()
            job = self.db.get_browser_job(job_id)
            done = job is None or job.status not in OPEN_JOB_STATUSES
            if done or time.monotonic() >= deadline or self.risk.is_emergency_stopped()[0]:
                break
            time.sleep(2)
        return {"job_id": job_id, "status": job.status if job else "UNKNOWN", "error": job.error if job else None}

    def _all_pairs_fresh(self) -> bool:
        max_age = self.config.dual_paper.macro_engine.max_snapshot_age_seconds
        return all(
            check_snapshot(self.dual.market_feed.get_latest_browser_snapshot(p), max_age, require_bid_ask=True)[0]
            for p in self.config.dual_paper.pairs
        )

    def run_single_tick(
        self,
        queue_browser_scan: bool = False,
        skip_news_fetch: bool = False,
        use_ai: bool = True,
        wait_seconds: int = 0,
    ) -> dict[str, Any]:
        stopped, stop_reason = self.risk.is_emergency_stopped()
        if stopped:
            return {"timestamp": utc_now_iso(), "skipped": True, "reason": f"Emergency STOP active: {stop_reason}"}

        session, _ = self.dual.ensure_initialized()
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
        try:
            self.browser.queue.process_inbox()
            self.browser.queue.expire_stale_jobs()
            intel = self.dual.gather_intelligence(skip_news_fetch=skip_news_fetch, use_ai=use_ai)

            job_id: Optional[str] = None
            scan: Optional[dict[str, Any]] = None
            if queue_browser_scan and not self.risk.is_emergency_stopped()[0]:
                job_id = self._ensure_scan_job()
                scan = self._await_job(job_id, wait_seconds)

            session, _ = self.dual.ensure_initialized()
            cycle: Optional[dict[str, Any]] = None
            if session.status == "ACTIVE" or self._all_pairs_fresh():
                cycle = self.dual.execute_cycle(intel)
            self.db.set_state("dual_paper_last_tick", utc_now_iso())
            return {
                "timestamp": utc_now_iso(),
                "queued_browser_scan_job": job_id,
                "scan": scan,
                "waiting_for_browser_worker": cycle is None or bool(cycle.get("stale_pairs")),
                "cycle": cycle,
            }
        finally:
            self.db.release_lock(CYCLE_LOCK, owner)

    # --- daemon -----------------------------------------------------------------
    def run_loop(self, interval_seconds: int = 300, max_ticks: Optional[int] = None, use_ai: bool = True) -> None:
        interval = max(30, interval_seconds)
        with _process_lock(self.lock_path) as acquired:
            if not acquired:
                raise RuntimeError("A dual-paper daemon is already running for this database.")
            # A killed daemon can leave its cycle lock behind; we now hold the only process lock.
            self.db.release_lock(CYCLE_LOCK, self.db.get_state("dual_paper_cycle_owner", ""))
            self.db.set_state("dual_paper_runner_interval", str(interval))
            ticks = 0
            while True:
                ticks += 1
                started = time.monotonic()
                res: dict[str, Any] = {}
                try:
                    res = self.run_single_tick(
                        queue_browser_scan=True, use_ai=use_ai,
                        wait_seconds=self.config.browser.worker_wait_seconds,
                    )
                    self.db.set_state("dual_paper_runner_last_error", "")
                except Exception as exc:  # one bad tick must not end a seven-day run
                    logger.exception("Runner tick #%d failed", ticks)
                    self.db.set_state("dual_paper_runner_last_error", f"{utc_now_iso()} {type(exc).__name__}: {exc}")
                    self.db.log_event("session", f"Runner tick failed: {exc}", level="ERROR")
                logger.info(
                    "tick #%d: skipped=%s waiting_for_worker=%s completed=%s",
                    ticks, res.get("skipped"), res.get("waiting_for_browser_worker"), res.get("session_completed"),
                )
                if res.get("session_completed") or (max_ticks is not None and ticks >= max_ticks):
                    break
                time.sleep(max(5.0, interval - (time.monotonic() - started)))
