"""Persistent 7-day forward Dual Paper session runner (`PAPER_NEWS_MACRO_V1`).

Coordinates:
- Session persistence & restart recovery (never resets PAPER_LARGE or PAPER_SMALL on restart).
- Queueing & polling read-only Revolut X `multi_pair_scan` browser jobs.
- News collection, macro event lifecycle tracking, AI committee analysis, and dual paper cycles.
- Continuous open-position monitoring even when zero new entry signals occur.
- Daily JSON reports + optional static GitHub Pages snapshot refresh.
- NEVER submits real orders or enables LIVE mode.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional

from revolut_x_trader.browser.bridge import AntigravityNativeBrowserAdapter
from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.models import utc_now_iso
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.session_runner")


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

    def status(self) -> dict[str, Any]:
        session, _ = self.dual.ensure_initialized()
        now = datetime.now(timezone.utc)
        ends = _parse_iso(session.ends_at)
        remaining_h = max(0.0, (ends - now).total_seconds() / 3600.0)
        pending_jobs = [j for j in self.db.list_browser_jobs(50) if j.status == "PENDING"]
        return {
            "session": session.model_dump(),
            "remaining_hours": round(remaining_h, 2),
            "session_expired": now >= ends,
            "pending_browser_jobs": len(pending_jobs),
            "last_runner_tick": self.db.get_state("dual_paper_last_tick", ""),
            "live_mode_locked": not self.config.can_enable_live_mode(),
        }

    def run_single_tick(
        self,
        queue_browser_scan: bool = False,
        skip_news_fetch: bool = False,
        use_ai: bool = True,
    ) -> dict[str, Any]:
        stopped, stop_reason = self.risk.is_emergency_stopped()
        if stopped:
            return {"timestamp": utc_now_iso(), "skipped": True, "reason": f"Emergency STOP active: {stop_reason}"}

        session, _ = self.dual.ensure_initialized()
        now = datetime.now(timezone.utc)
        if now >= _parse_iso(session.ends_at):
            session.status = "COMPLETED"
            self.db.save_paper_session(session)
            return {"timestamp": utc_now_iso(), "session_completed": True, "reports": self.dual.write_daily_reports()}

        queued_job_id = None
        if queue_browser_scan:
            existing_pending = [j for j in self.db.list_browser_jobs(20) if j.status == "PENDING" and j.job_type == "multi_pair_scan"]
            if not existing_pending:
                job = self.browser.queue_multi_pair_scan(self.config.dual_paper.pairs)
                queued_job_id = job.id

        cycle_res = self.dual.run_shared_cycle(skip_news_fetch=skip_news_fetch, use_ai=use_ai)
        self.db.set_state("dual_paper_last_tick", utc_now_iso())
        return {
            "timestamp": utc_now_iso(),
            "queued_browser_scan_job": queued_job_id,
            "cycle": cycle_res,
        }

    def run_loop(self, interval_seconds: int = 300, max_ticks: Optional[int] = None, use_ai: bool = True) -> None:
        ticks = 0
        while True:
            ticks += 1
            res = self.run_single_tick(queue_browser_scan=True, skip_news_fetch=False, use_ai=use_ai)
            logger.info("7-day runner tick #%d: skipped=%s completed=%s", ticks, res.get("skipped"), res.get("session_completed"))
            if res.get("session_completed"):
                break
            if max_ticks is not None and ticks >= max_ticks:
                break
            time.sleep(max(30, interval_seconds))
