import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from revolut_x_trader.browser.parsers import parse_order_preview, parse_snapshot_payload
from revolut_x_trader.browser.reconciliation import PortfolioReconciler
from revolut_x_trader.browser.scripts import (
    compile_health_and_auth_script,
    compile_market_snapshot_script,
    compile_multi_pair_scan_script,
    compile_portfolio_and_orders_script,
    compile_prepare_order_script,
    compile_reconcile_timeout_script,
    compile_submit_and_verify_order_script,
)
from revolut_x_trader.browser.selectors import SelectorRegistry, check_ui_drift
from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.lifecycle import OrderLifecycleManager
from revolut_x_trader.engine.supervision import DEFAULT_WORKER_ID, WorkerHealthTracker
from revolut_x_trader.market.quality import CLOCK_SKEW_SECONDS, check_snapshot, parse_iso
from revolut_x_trader.models import (
    BrowserJob,
    MarketSnapshot,
    OrderPreview,
    OrderRecord,
    PortfolioState,
    Position,
    TradeProposal,
    TradeRecord,
    new_id,
    utc_now_iso,
)
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.storage.db import Database


class OrderPreviewValidator:
    """Deterministic validation of browser-displayed order preview before confirming any order."""

    @staticmethod
    def validate(
        proposal: TradeProposal,
        preview: OrderPreview,
        max_slippage_pct: float,
        require_auth: bool = True,
    ) -> tuple[bool, list[str]]:
        errors: list[str] = []
        if preview.session_expired:
            errors.append("Revolut X browser session expired.")
        if require_auth and not preview.authenticated:
            errors.append("Browser session is not authenticated on Revolut X.")
        if preview.error_banner:
            errors.append(f"Order form displays error: {preview.error_banner}")
        if preview.pair.upper() != proposal.pair.upper():
            errors.append(f"Pair mismatch: preview={preview.pair} vs proposal={proposal.pair}")
        if preview.side != proposal.side:
            errors.append(f"Side mismatch: preview={preview.side} vs proposal={proposal.side}")
        if preview.order_type != proposal.order_type:
            errors.append(f"Order type mismatch: preview={preview.order_type} vs proposal={proposal.order_type}")
        if preview.displayed_reference_price <= 0:
            errors.append("Displayed reference price is missing or zero.")
        else:
            slip_pct = abs(preview.displayed_reference_price - proposal.entry_price) / proposal.entry_price * 100.0
            if slip_pct > max_slippage_pct:
                errors.append(f"Slippage {slip_pct:.3f}% exceeds limit {max_slippage_pct:.3f}%.")
        if preview.displayed_total_quote <= 0:
            errors.append("Displayed total order cost is missing or zero.")
        elif preview.displayed_total_quote > proposal.trade_size_quote * 1.03:
            errors.append(
                f"Displayed total ${preview.displayed_total_quote:.2f} exceeds approved size ${proposal.trade_size_quote:.2f}."
            )
        if preview.available_balance_quote is not None and proposal.side == "BUY":
            needed = preview.displayed_total_quote + preview.estimated_fee_quote
            if needed > preview.available_balance_quote:
                errors.append(
                    f"Insufficient balance: need ${needed:.2f}, available ${preview.available_balance_quote:.2f}."
                )
        if preview.available_balance_base is not None and proposal.side == "SELL":
            if preview.displayed_quantity_base > preview.available_balance_base + 1e-12:
                errors.append(
                    f"Insufficient base balance: sell {preview.displayed_quantity_base:.8f} > available {preview.available_balance_base:.8f}."
                )
        return (len(errors) == 0, errors)


MARKET_JOB_TYPES = ("market_snapshot", "multi_pair_scan")
OPEN_JOB_STATUSES = ("PENDING", "EXPORTED", "EXECUTING")


LOGIN_BUTTON_IS_NO_FAILURE = (
    "Login is not needed for this job: it reads public prices. A visible 'Log in' or 'Sign up' button is normal. "
    "Run the script unchanged and deliver what it returns. Stop only if the trade page itself is replaced by a "
    "login, MFA or CAPTCHA page."
)
MAX_SCAN_PASSES = 3


def classify_failure(error: Optional[str]) -> str:
    """One label per cause, so the queue history says what to fix instead of only that something failed."""
    low = (error or "").lower()
    if any(w in low for w in ("captcha", "mfa", "verification code", "redirected to login", "login page")):
        return "HUMAN_ACTION_NEEDED"
    if "webview_browser" in low and any(w in low for w in ("unavailable", "not available", "missing")):
        return "WORKER_HAS_NO_BROWSER_TOOL"
    if "authenticated" in low or re.search(r"\b(log|sign)[ -]?(in|up)\b|\blogged in\b", low):  # an agent words this differently each time
        return "LOGIN_BUTTON_SEEN"
    if "no browser worker claimed" in low:
        return "NO_WORKER"
    if "within the lease" in low or "after the job deadline" in low:
        return "WORKER_SILENT"
    if "timeout" in low or "timed out" in low:
        return "SCRIPT_TIMEOUT"
    if "stale" in low:
        return "DELIVERED_TOO_LATE"
    return "OTHER"


class JobStateError(ValueError):
    """A result was offered for a job that may no longer accept one (replay, expired, failed)."""


class BrowserJobQueue:
    """File + SQLite queue connecting local Python scripts to Antigravity's native webview_browser."""

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db
        self.queue_dir = config.resolve_path(config.browser.queue_dir)
        self.pending_dir = self.queue_dir / "pending"
        self.completed_dir = self.queue_dir / "completed"
        self.failed_dir = self.queue_dir / "failed"
        self.inbox_dir = self.queue_dir / "inbox"
        for d in (self.pending_dir, self.completed_dir, self.failed_dir, self.inbox_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.selectors = SelectorRegistry(config.resolve_path(config.browser.selectors_file))
        self.reconciler = PortfolioReconciler(db, required_landmarks=self.selectors.required_health_landmarks)
        self.worker_health = WorkerHealthTracker(config, db)

    def enqueue(
        self,
        job_type: str,
        script: str,
        pair: Optional[str] = None,
        payload: Optional[dict[str, Any]] = None,
        proposal_id: Optional[str] = None,
        order_id: Optional[str] = None,
    ) -> BrowserJob:
        job_id = new_id("bjob")
        script_path = self.pending_dir / f"{job_id}.js"
        meta_path = self.pending_dir / f"{job_id}.json"
        script_path.write_text(script, encoding="utf-8")

        job = BrowserJob(
            id=job_id,
            job_type=job_type,  # type: ignore[arg-type]
            pair=pair,
            proposal_id=proposal_id,
            order_id=order_id,
            payload=payload or {},
            script_path=str(script_path),
            status="PENDING",
            expires_at=(datetime.now(timezone.utc) + timedelta(seconds=self.config.browser.job_ttl_seconds)).isoformat(),
        )
        self._mark(job, "PENDING")
        self._mark(job, "EXPORTED")
        if job_type in MARKET_JOB_TYPES:
            job.payload["login_required"] = False
        meta_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        self.db.save_browser_job(job)
        return job

    # --- Lifecycle: PENDING -> EXPORTED -> EXECUTING -> COMPLETED -> INGESTED -> VALIDATED ---
    @staticmethod
    def _mark(job: BrowserJob, status: str, note: str = "") -> None:
        job.status = status  # type: ignore[assignment]
        entry = {"status": status, "at": utc_now_iso()}
        if note:
            entry["note"] = note[:200]
        job.history.append(entry)

    def inbox_path(self, job_id: str) -> Path:
        return self.inbox_dir / f"{job_id}.json"

    def _retire_files(self, job_id: str) -> None:
        """Move a closed job's script out of pending/ so it can never be executed later."""
        script = self.pending_dir / f"{job_id}.js"
        if script.exists():
            script.replace(self.failed_dir / f"{job_id}.js")
        (self.pending_dir / f"{job_id}.json").unlink(missing_ok=True)

    def _close(self, job: BrowserJob, status: str, error: str) -> None:
        self._mark(job, status, error)
        job.error = error
        job.completed_at = utc_now_iso()
        self.db.save_browser_job(job)
        self._retire_files(job.id)
        self.db.log_event("browser", f"Browser job {job.id} {status}: {error}", level="WARNING")

    def expire_stale_jobs(self, now: Optional[datetime] = None) -> list[str]:
        now = now or datetime.now(timezone.utc)
        expired: list[str] = []
        for job in self.db.list_browser_jobs(200, statuses=OPEN_JOB_STATUSES):
            if job.status == "EXECUTING":
                if self.inbox_path(job.id).exists():
                    continue  # result delivered, waiting for ingest
                deadline = parse_iso(job.claimed_at or job.created_at) + timedelta(seconds=self.config.browser.job_lease_seconds)
                reason = "Worker claimed the job but delivered no result within the lease."
            else:
                deadline = parse_iso(job.expires_at) if job.expires_at else parse_iso(job.created_at) + timedelta(seconds=self.config.browser.job_ttl_seconds)
                reason = "No browser worker claimed the job before it expired."
            if now >= deadline:
                self._close(job, "EXPIRED", reason)
                expired.append(job.id)
        # Orphan scripts (job closed or unknown) must not linger where the worker looks.
        for script in self.pending_dir.glob("*.js"):
            known = self.db.get_browser_job(script.stem)
            if known is None or known.status not in OPEN_JOB_STATUSES:
                self._retire_files(script.stem)
        return expired

    def claim_next(self, worker_id: str = DEFAULT_WORKER_ID) -> Optional[dict[str, Any]]:
        """Called by the Antigravity worker: take the oldest open market-observation job."""
        self.expire_stale_jobs()
        waiting = self.db.list_browser_jobs(200, statuses=("PENDING", "EXPORTED"))
        for job in reversed(waiting):
            if job.job_type not in (*MARKET_JOB_TYPES, "health_check"):
                continue  # order/portfolio jobs are never auto-dispatched by the paper worker
            if not self.db.transition_browser_job(job.id, ("PENDING", "EXPORTED"), "EXECUTING"):
                continue
            job.claimed_at = utc_now_iso()
            self._mark(job, "EXECUTING")
            self.db.save_browser_job(job)
            self.db.set_state("browser_worker_last_claim", job.claimed_at)
            self.worker_health.record_heartbeat(
                worker_id=worker_id,
                state="EXECUTING",
                current_job_id=job.id,
                job_started_at=job.claimed_at,
                last_browser_interaction_at=job.claimed_at,
            )
            return {
                "job_id": job.id,
                "job_type": job.job_type,
                "pairs": job.payload.get("remaining_pairs") or job.payload.get("pairs") or [job.pair],
                "login_required": False,
                "note": LOGIN_BUTTON_IS_NO_FAILURE,
                "script_path": job.script_path,
                "write_result_to": str(self.inbox_path(job.id)),
                "expires_in_seconds": self.config.browser.job_lease_seconds,
            }
        self.worker_health.record_heartbeat(worker_id=worker_id, state="POLLING")
        return None

    def fail_job(self, job_id: str, error: str, worker_id: str = DEFAULT_WORKER_ID) -> bool:
        job = self.db.get_browser_job(job_id)
        if not job or job.status not in OPEN_JOB_STATUSES:
            return False
        if (
            job.job_type in MARKET_JOB_TYPES
            and classify_failure(error) == "LOGIN_BUTTON_SEEN"
            and not job.payload.get("login_button_answered")
        ):
            # On 2027-01-01 the worker gave up 18 times in a row for this reason while the same page
            # had just delivered valid public prices without a login. Offer the job once more.
            job.payload["login_button_answered"] = True
            self._reopen(job, f"Worker stopped at a login button; offered again. {error}")
            self.worker_health.record_heartbeat(worker_id=worker_id, state="POLLING")
            return False
        self._close(job, "FAILED", error or "Worker reported failure.")
        self.worker_health.record_heartbeat(
            worker_id=worker_id,
            state="ERROR",
            last_error=error or "Worker reported failure.",
            increment_failures=True,
        )
        return True

    def _reopen(self, job: BrowserJob, note: str) -> None:
        """Put an open job back in the queue. Its deadline does not move."""
        self._mark(job, "EXPORTED", note)
        job.claimed_at = None
        self.db.save_browser_job(job)
        self.db.log_event("browser", f"Browser job {job.id} offered again: {note}"[:300])

    def failure_breakdown(self, limit: int = 50) -> dict[str, int]:
        """Causes among the most recent jobs that did not validate."""
        causes: dict[str, int] = {}
        for job in self.db.list_browser_jobs(limit):
            if job.status in ("FAILED", "EXPIRED", "INGESTED"):
                cause = classify_failure(job.error)
                causes[cause] = causes.get(cause, 0) + 1
        return dict(sorted(causes.items(), key=lambda kv: -kv[1]))

    def process_inbox(self) -> list[dict[str, Any]]:
        """Ingest every result file the worker has delivered."""
        summaries: list[dict[str, Any]] = []
        for path in sorted(self.inbox_dir.glob("*.json")):
            job_id = path.stem
            try:
                result = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(result, dict):
                    raise ValueError("result is not a JSON object")
            except (ValueError, OSError) as exc:
                if datetime.now(timezone.utc).timestamp() - path.stat().st_mtime < 5:
                    continue  # probably still being written
                self.fail_job(job_id, f"Worker result is not valid JSON: {exc}")
                path.replace(self.failed_dir / f"{job_id}.invalid.json")
                continue
            if self.db.get_browser_job(job_id) is None:
                path.replace(self.failed_dir / f"{job_id}.unknown.json")
                self.db.log_event("browser", f"Discarded result for unknown job {job_id}", level="WARNING")
                continue
            try:
                summaries.append(self.ingest_result(job_id, result))
            except JobStateError as exc:
                summaries.append({"job_id": job_id, "error": str(exc)})
                path.replace(self.failed_dir / f"{job_id}.rejected.json")
                continue
            path.unlink(missing_ok=True)
        return summaries

    def worker_status(self) -> dict[str, Any]:
        self.expire_stale_jobs()
        jobs = self.db.list_browser_jobs(500)
        counts: dict[str, int] = {}
        for j in jobs:
            counts[j.status] = counts.get(j.status, 0) + 1
        open_jobs = [j for j in jobs if j.status in OPEN_JOB_STATUSES]
        return {
            "job_counts": counts,
            "recent_failure_causes": self.failure_breakdown(),
            "open_jobs": [
                {"job_id": j.id, "status": j.status, "created_at": j.created_at, "script_path": j.script_path, "write_result_to": str(self.inbox_path(j.id))}
                for j in open_jobs
            ],
            "pending_dir": str(self.pending_dir),
            "inbox_dir": str(self.inbox_dir),
            "last_worker_claim": self.db.get_state("browser_worker_last_claim", "") or None,
            "last_validated_scan_at": self.db.get_state("last_validated_scan_at", "") or None,
            "worker_health": self.worker_health.health(),
        }

    def _accept_snapshot(
        self, raw_snap: dict[str, Any], job: Optional[BrowserJob], local_drift: bool
    ) -> tuple[Optional[MarketSnapshot], str]:
        """Return (snapshot, "") only for a genuine, current, complete observation of the right pair."""
        pair = str(raw_snap.get("pair") or "").upper().strip()
        if not pair:
            return None, "Snapshot has no pair."
        if job:
            wanted = [str(p).upper() for p in (job.payload.get("pairs") or [job.pair])]
            if pair not in wanted:
                return None, f"Pair {pair} was not requested by job {job.id}."
        if raw_snap.get("skipped"):
            return None, "Not reached within the script's time limit."
        if raw_snap.get("login_page"):
            return None, "A login page replaced the trade page; the person has to look at it."
        if raw_snap.get("error"):
            return None, f"Script error: {str(raw_snap['error'])[:160]}"
        if raw_snap.get("pair_matched") is False:
            return None, "Displayed pair did not match the requested pair."
        for field in ("displayed_pair", "ticker_heading_text"):
            shown = str(raw_snap.get(field) or "").upper()
            if shown and pair not in shown:
                return None, f"{field} does not show {pair}."
        url = str(raw_snap.get("url") or "").upper()
        if url and not url.split("?")[0].rstrip("/").endswith(f"/TRADE/{pair}"):
            return None, f"Observation URL is not the {pair} trade page."
        if not raw_snap.get("timestamp"):
            return None, "Snapshot has no observation timestamp."
        snap = parse_snapshot_payload(raw_snap, ui_drift_detected=local_drift)
        max_age = self.config.dual_paper.macro_engine.max_snapshot_age_seconds
        ok, _, reason = check_snapshot(snap, max_age, require_bid_ask=True)
        if not ok:
            return None, reason
        if job and (parse_iso(job.created_at) - parse_iso(snap.timestamp)).total_seconds() > CLOCK_SKEW_SECONDS:
            return None, "Observation predates the job (replayed or reused result)."
        snap.job_id = job.id if job else None
        return snap, ""

    def ingest_result(self, job_id: Optional[str], result: dict[str, Any]) -> dict[str, Any]:
        """Deterministically parse & persist browser script output and advance lifecycle state machine."""
        job = self.db.get_browser_job(job_id) if job_id else None
        job_type = str(result.get("job_type") or (job.job_type if job else ""))
        linked_order_id = job.order_id if job else result.get("order_id")
        summary: dict[str, Any] = {"job_id": job_id, "job_type": job_type, "ingested": [], "rejected": {}}

        if job:
            if job.status not in OPEN_JOB_STATUSES:
                raise JobStateError(f"Job {job.id} is {job.status}; it cannot accept another result.")
            if job.job_type in MARKET_JOB_TYPES:
                lease_from = job.claimed_at or job.created_at
                age = (datetime.now(timezone.utc) - parse_iso(lease_from)).total_seconds()
                limit = self.config.browser.job_lease_seconds if job.claimed_at else self.config.browser.job_ttl_seconds
                if age > limit:
                    self._close(job, "EXPIRED", "Result arrived after the job deadline.")
                    raise JobStateError(f"Job {job.id} expired before its result arrived.")
                if result.get("job_type") not in (None, job.job_type):
                    self._close(job, "FAILED", f"Result job_type {result.get('job_type')} does not match {job.job_type}.")
                    raise JobStateError(f"Job type mismatch for {job.id}.")

        # Update browser auth & session state
        if result.get("session_expired"):
            self.db.set_state("browser_session_expired", "true")
            self.db.set_state("browser_authenticated", "false")
        elif "authenticated" in result:
            self.db.set_state("browser_authenticated", "true" if result["authenticated"] else "false")
            if result["authenticated"]:
                self.db.set_state("browser_session_expired", "false")
        if result.get("url"):
            self.db.set_state("browser_last_url", str(result["url"]))
        self.db.set_state("browser_last_seen", utc_now_iso())

        drift_detected = False
        if isinstance(result.get("landmarks"), dict):
            drift = check_ui_drift(result["landmarks"], self.selectors.required_health_landmarks)
            drift_detected = drift["ui_drift_detected"]
            self.db.set_state("ui_drift_detected", "true" if drift_detected else "false")
            self.db.set_state("ui_drift_details", json.dumps(drift))
            summary["drift"] = drift
            if drift_detected:
                self.db.log_event("browser", f"UI drift detected: {drift['missing_landmarks']}", level="CRITICAL", payload=drift)

        lifecycle = OrderLifecycleManager(
            self.db,
            browser_adapter=AntigravityNativeBrowserAdapter(self.config, self.db, queue=self),
            max_slippage_pct=self.config.live_risk_limits.max_slippage_pct,
        )

        if job_type in MARKET_JOB_TYPES:
            if job_type == "market_snapshot":
                raws = [result["snapshot"]] if isinstance(result.get("snapshot"), dict) else []
            else:
                raws = list(result.get("snapshots") or [])
            any_drift = False
            any_auth = False
            for raw_snap in raws:
                if not isinstance(raw_snap, dict):
                    continue
                pair = str(raw_snap.get("pair") or "?").upper()
                local_drift = False
                if isinstance(raw_snap.get("landmarks"), dict):
                    d = check_ui_drift(raw_snap["landmarks"], self.selectors.required_health_landmarks)
                    local_drift = d["ui_drift_detected"]
                    any_drift = any_drift or local_drift
                    summary.setdefault("drift_by_pair", {})[pair] = d
                any_auth = any_auth or bool(raw_snap.get("authenticated"))
                snap, why = self._accept_snapshot(raw_snap, job, local_drift)
                if snap is None:
                    if job and (raw_snap.get("pair_matched") is False or raw_snap.get("pair_available") is False):
                        Universe(self.config, self.db).record_unavailable(pair, job.id, why)
                    summary["rejected"][pair] = why
                    continue
                self.db.save_market_snapshot(snap)
                if job:
                    Universe(self.config, self.db).record_observation(snap.pair, job.id)
                summary["ingested"].append(snap.pair)
                self.db.set_state("browser_last_url", snap.raw_url)
            self.db.set_state("ui_drift_detected", "true" if any_drift else "false")
            self.db.set_state("browser_authenticated", "true" if any_auth else "false")
            summary["ui_drift_detected"] = any_drift

        elif job_type == "portfolio_sync":
            rec_report = self.reconciler.reconcile(result, allowed_pairs=self.config.allowed_pairs)
            summary["reconciliation"] = rec_report.model_dump()
            summary["ingested"].append("portfolio_sync")

        elif job_type == "prepare_order":
            if linked_order_id:
                summary["lifecycle"] = lifecycle.process_preview_result(linked_order_id, result, browser_job_id=job_id)
            elif isinstance(result.get("preview"), dict):
                preview = parse_order_preview(
                    result["preview"],
                    pair=str(result.get("pair", "BTC-USD")),
                    side=str(result.get("side", "BUY")),
                    order_type=str(result.get("order_type", "market")),
                )
                summary["preview"] = preview.model_dump()

        elif job_type == "submit_and_verify" and linked_order_id:
            summary["lifecycle"] = lifecycle.process_submission_result(linked_order_id, result, browser_job_id=job_id)

        elif job_type == "reconcile_timeout" and linked_order_id:
            summary["lifecycle"] = lifecycle.process_reconciliation_result(linked_order_id, result, browser_job_id=job_id)

        if job:
            ok = bool(result.get("ok", True))
            job.result = result
            job.completed_at = utc_now_iso()
            job.error = None if ok else str(result.get("error") or "Worker reported failure.")
            self._mark(job, "COMPLETED" if ok else "FAILED")
            if ok and job.job_type in MARKET_JOB_TYPES:
                wanted = [str(p).upper() for p in (job.payload.get("pairs") or [job.pair])]
                missing = [p for p in wanted if p not in summary["ingested"] and self.db.get_job_snapshot(job.id, p) is None]
                skipped = {str(s.get("pair") or "").upper() for s in (result.get("snapshots") or []) if isinstance(s, dict) and s.get("skipped")}
                passes = int(job.payload.get("passes") or 0) + 1
                if job.job_type == "multi_pair_scan" and missing and set(missing) <= skipped and passes < MAX_SCAN_PASSES:
                    # The script ran out of time. Keep the accepted pairs and ask only for the rest.
                    job.payload.update({"passes": passes, "remaining_pairs": missing})
                    job.result, job.completed_at, job.error = None, None, None
                    Path(job.script_path).write_text(compile_multi_pair_scan_script(missing), encoding="utf-8")
                    self._reopen(job, f"Pass {passes} accepted {len(summary['ingested'])} pairs; still to read: {', '.join(missing)}")
                    summary.update({"job_status": job.status, "job_error": None, "remaining_pairs": missing})
                    return summary
                self._mark(job, "INGESTED")
                if missing:
                    job.error = "No valid observation for: " + ", ".join(
                        f"{p} ({summary['rejected'].get(p, 'absent from result')})" for p in missing
                    )
                    self.worker_health.record_heartbeat(
                        worker_id=self.db.get_state("browser_worker_active_id", DEFAULT_WORKER_ID) or DEFAULT_WORKER_ID,
                        state="IDLE",
                        last_browser_interaction_at=job.completed_at,
                        last_error=job.error,
                        increment_failures=True,
                    )
                else:
                    self._mark(job, "VALIDATED")
                    now_val = utc_now_iso()
                    self.db.set_state("last_validated_scan_at", now_val)
                    self.worker_health.record_heartbeat(
                        worker_id=self.db.get_state("browser_worker_active_id", DEFAULT_WORKER_ID) or DEFAULT_WORKER_ID,
                        state="IDLE",
                        last_successful_scan_at=now_val,
                        last_browser_interaction_at=now_val,
                        reset_failures=True,
                    )
            elif not ok:
                self.worker_health.record_heartbeat(
                    worker_id=self.db.get_state("browser_worker_active_id", DEFAULT_WORKER_ID) or DEFAULT_WORKER_ID,
                    state="ERROR",
                    last_error=job.error,
                    increment_failures=True,
                )
            self.db.save_browser_job(job)
            dest_dir = self.completed_dir if ok else self.failed_dir
            (dest_dir / f"{job_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            (self.pending_dir / f"{job_id}.json").unlink(missing_ok=True)
            (self.pending_dir / f"{job_id}.js").unlink(missing_ok=True)
            summary["job_status"] = job.status
            summary["job_error"] = job.error

        self.db.log_event("browser", f"Ingested browser job {job_type}", payload=summary)
        return summary


class AntigravityNativeBrowserAdapter:
    """Queues batched single-shot JS scripts for Antigravity's native webview_browser."""

    def __init__(self, config: AppConfig, db: Database, queue: Optional[BrowserJobQueue] = None):
        self.config = config
        self.db = db
        self.queue = queue or BrowserJobQueue(config, db)

    def queue_health_check(self, pair: str = "BTC-USD") -> BrowserJob:
        return self.queue.enqueue("health_check", compile_health_and_auth_script(pair), pair=pair)

    def queue_market_snapshot(self, pair: str) -> BrowserJob:
        return self.queue.enqueue("market_snapshot", compile_market_snapshot_script(pair), pair=pair)

    def queue_multi_pair_scan(self, pairs: Optional[list[str]] = None) -> BrowserJob:
        target = pairs or self.config.allowed_pairs
        return self.queue.enqueue("multi_pair_scan", compile_multi_pair_scan_script(target), payload={"pairs": target})

    def queue_portfolio_sync(self) -> BrowserJob:
        return self.queue.enqueue("portfolio_sync", compile_portfolio_and_orders_script())

    def queue_prepare_order(self, proposal: TradeProposal, order_id: Optional[str] = None) -> BrowserJob:
        script = compile_prepare_order_script(
            pair=proposal.pair,
            side=proposal.side,
            order_type=proposal.order_type,
            quote_amount=round(proposal.trade_size_quote, 2),
            base_quantity=round(proposal.trade_size_base, 8),
            limit_price=round(proposal.entry_price, 6) if proposal.order_type == "limit" else None,
        )
        return self.queue.enqueue(
            "prepare_order",
            script,
            pair=proposal.pair,
            proposal_id=proposal.id,
            order_id=order_id,
            payload={"proposal_id": proposal.id, "order_id": order_id},
        )

    def queue_submit_and_verify(self, proposal: TradeProposal, order_id: Optional[str] = None) -> BrowserJob:
        if self.db.get_state("ui_drift_detected", "false") == "true":
            raise RuntimeError("UI drift detected — refusing to queue LIVE order submission.")
        if self.db.get_state("live_suspended", "false") == "true":
            raise RuntimeError("LIVE trading is suspended due to reconciliation discrepancy.")
        script = compile_submit_and_verify_order_script(
            pair=proposal.pair,
            side=proposal.side,
            order_type=proposal.order_type,
            expected_quote_amount=round(proposal.trade_size_quote, 2),
            expected_base_qty=round(proposal.trade_size_base, 8),
            expected_reference_price=proposal.entry_price,
            max_slippage_pct=self.config.live_risk_limits.max_slippage_pct,
            limit_price=round(proposal.entry_price, 6) if proposal.order_type == "limit" else None,
        )
        return self.queue.enqueue(
            "submit_and_verify",
            script,
            pair=proposal.pair,
            proposal_id=proposal.id,
            order_id=order_id,
            payload={"proposal_id": proposal.id, "order_id": order_id, "idempotency_key": proposal.idempotency_key},
        )

    def queue_timeout_reconciliation(self, order: OrderRecord) -> BrowserJob:
        """Timeout protection: NEVER blindly repeats an order — inspects order history first."""
        script = compile_reconcile_timeout_script(order.pair, order.side, order.requested_quote_amount)
        return self.queue.enqueue(
            "reconcile_timeout",
            script,
            pair=order.pair,
            proposal_id=order.proposal_id,
            order_id=order.id,
            payload={"order_id": order.id, "submitted_after_iso": order.created_at},
        )


class PaperBrowserExecutionAdapter:
    """Realistic long-only spot simulator using real Revolut X snapshots, spreads, slippage & fees.

    - NO short selling in spot mode (rejects SELL if flat or insufficient unreserved base balance).
    - Rejects BUY if insufficient unreserved USD cash balance.
    - Supports partial fills, resting limit orders, cancellation, and configurable execution delay.
    """

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db

    def get_cash_usd(self) -> float:
        raw = self.db.get_state("paper_cash_usd", "")
        if not raw:
            val = float(self.config.paper_risk_limits.paper_starting_balance_usd)
            self.db.set_state("paper_cash_usd", str(val))
            return val
        return float(raw)

    def get_portfolio_state(self) -> PortfolioState:
        cash = self.get_cash_usd()
        positions = self.db.list_positions(mode="PAPER")
        exposure = 0.0
        updated_positions: list[Position] = []
        for pos in positions:
            snap = self.db.get_latest_snapshot(pos.pair)
            price = snap.last_price if snap else pos.current_price
            pos.current_price = price
            pos.unrealized_pnl_quote = round((price - pos.avg_entry_price) * pos.quantity_base, 4)
            pos.updated_at = utc_now_iso()
            self.db.upsert_position(pos)
            exposure += abs(pos.quantity_base * price)
            updated_positions.append(pos)
        day_prefix = datetime.now(timezone.utc).isoformat()[:10]
        open_orders = [
            o.model_dump() for o in self.db.list_in_flight_orders(mode="PAPER")
            if o.status in ("OPEN", "PARTIALLY_FILLED")
        ]
        pf = PortfolioState(
            mode="PAPER",
            source="paper_simulator_with_revolut_x_snapshots",
            authenticated=self.db.get_state("browser_authenticated", "false") == "true",
            cash_quote_usd=round(cash, 4),
            total_equity_usd=round(cash + exposure, 4),
            total_exposure_usd=round(exposure, 4),
            realized_pnl_today_usd=round(self.db.get_realized_pnl_today("PAPER", day_prefix), 4),
            balances={"USD": round(cash, 4), **{p.pair.split("-")[0]: p.quantity_base for p in updated_positions}},
            positions=updated_positions,
            open_orders=open_orders,
        )
        self.db.save_portfolio_snapshot(pf)
        return pf

    def cancel_order(self, order_id: str) -> Optional[OrderRecord]:
        order = self.db.get_order(order_id)
        if not order or order.mode != "PAPER":
            return None
        if order.status not in ("OPEN", "PARTIALLY_FILLED", "PREPARED"):
            return order
        order.status = "CANCELLED"
        order.lifecycle_state = "RECONCILED"
        order.updated_at = utc_now_iso()
        self.db.save_order(order)
        self.db.record_order_transition(order.id, "CANCELLED", from_state="OPEN", reason="Paper order cancelled")
        self.db.record_order_transition(order.id, "RECONCILED", from_state="CANCELLED", reason="Paper cancellation reconciled")
        return order

    def execute_proposal(
        self,
        proposal: TradeProposal,
        snapshot: MarketSnapshot,
        fill_fraction: Optional[float] = None,
    ) -> tuple[OrderRecord, Optional[TradeRecord]]:
        limits = self.config.paper_risk_limits
        if limits.simulated_delay_ms > 0:
            time.sleep(limits.simulated_delay_ms / 1000.0)

        now = utc_now_iso()
        slip_factor = limits.paper_slippage_bps / 10000.0
        best_ask = snapshot.best_ask if snapshot.best_ask and snapshot.best_ask > 0 else snapshot.last_price
        best_bid = snapshot.best_bid if snapshot.best_bid and snapshot.best_bid > 0 else snapshot.last_price
        raw_fill = best_ask * (1.0 + slip_factor) if proposal.side == "BUY" else best_bid * (1.0 - slip_factor)

        is_limit = proposal.order_type == "limit"
        marketable = (not is_limit) or (
            (proposal.side == "BUY" and proposal.entry_price >= best_ask)
            or (proposal.side == "SELL" and proposal.entry_price <= best_bid)
        )
        fee_bps = limits.maker_fee_bps if (is_limit and not marketable) else limits.taker_fee_bps
        fill_price = proposal.entry_price if (is_limit and marketable) else raw_fill
        requested_qty = proposal.trade_size_base if proposal.trade_size_base > 0 else (proposal.trade_size_quote / max(1e-9, proposal.entry_price))

        idem_key = proposal.idempotency_key or new_id("pidem")
        order = OrderRecord(
            proposal_id=proposal.id,
            idempotency_key=idem_key,
            mode="PAPER",
            pair=proposal.pair.upper(),
            side=proposal.side,
            order_type=proposal.order_type,
            requested_price=proposal.entry_price,
            requested_base_qty=round(requested_qty, 8),
            requested_quote_amount=round(proposal.trade_size_quote, 4),
            remaining_base_qty=round(requested_qty, 8),
            status="PREPARED",
            lifecycle_state="PROPOSED",
            is_simulated=True,
            exchange_order_ref=f"PAPER-{new_id('sim')}",
            created_at=now,
            updated_at=now,
        )

        # Atomic reservation prevents duplicate concurrent paper orders
        created, stored = self.db.reserve_order_atomic(order)
        if not created:
            return stored, None
        order = stored

        def _reject(msg: str) -> tuple[OrderRecord, None]:
            order.status = "REJECTED"
            order.lifecycle_state = "RECONCILED"
            order.error_message = msg
            order.updated_at = utc_now_iso()
            self.db.save_order(order)
            self.db.record_order_transition(order.id, "REJECTED", from_state="PROPOSED", reason=msg)
            self.db.record_order_transition(order.id, "RECONCILED", from_state="REJECTED", reason="Paper rejection recorded")
            return order, None

        cash = self.get_cash_usd()
        existing_map = {p.pair.upper(): p for p in self.db.list_positions(mode="PAPER")}
        existing = existing_map.get(proposal.pair.upper())

        # Hard spot checks before executing or resting
        if proposal.side == "BUY":
            reserved_q = self.db.get_reserved_quote_for_buy("PAPER") - order.requested_quote_amount
            available_cash = max(0.0, cash - max(0.0, reserved_q))
            est_cost = proposal.trade_size_quote * (1.0 + fee_bps / 10000.0)
            if est_cost > available_cash:
                return _reject(f"Insufficient paper USD balance: need ${est_cost:.2f}, available ${available_cash:.2f}.")
        else:
            reserved_b = self.db.get_reserved_base_for_sell(proposal.pair, "PAPER") - order.requested_base_qty
            held_b = existing.quantity_base if existing else 0.0
            avail_b = max(0.0, held_b - max(0.0, reserved_b))
            if avail_b <= 1e-12:
                return _reject(f"Spot SELL rejected: flat on {proposal.pair} (short selling disabled in spot mode).")
            if requested_qty > avail_b + 1e-12:
                return _reject(f"Spot SELL rejected: requested {requested_qty:.8f} > available {avail_b:.8f}.")

        # Resting non-marketable limit order remains OPEN and reserves funds
        if is_limit and not marketable:
            order.status = "OPEN"
            order.lifecycle_state = "OPEN"
            order.updated_at = utc_now_iso()
            self.db.save_order(order)
            self.db.record_order_transition(order.id, "OPEN", from_state="PROPOSED", reason="Non-marketable limit order resting on simulated book")
            self.get_portfolio_state()
            return order, None

        # Compute realistic partial vs full fill fraction
        frac = fill_fraction if fill_fraction is not None else limits.max_fill_fraction
        frac = max(0.0, min(1.0, float(frac)))
        if frac <= 0.0:
            order.status = "OPEN"
            order.lifecycle_state = "OPEN"
            self.db.save_order(order)
            return order, None

        qty_exec = round(requested_qty * frac, 8)
        notional = round(qty_exec * fill_price, 4)
        fees = round(notional * (fee_bps / 10000.0), 4)
        slippage_pct = abs(fill_price - proposal.entry_price) / proposal.entry_price * 100.0 if proposal.entry_price > 0 else 0.0
        remaining_qty = round(max(0.0, requested_qty - qty_exec), 8)
        is_partial = remaining_qty > 1e-8

        order.executed_price = round(fill_price, 6)
        order.executed_base_qty = qty_exec
        order.filled_quote_amount = notional
        order.remaining_base_qty = remaining_qty
        order.fees_quote = fees
        order.slippage_pct = round(slippage_pct, 4)
        order.status = "PARTIALLY_FILLED" if is_partial else "FILLED"
        order.lifecycle_state = "PARTIALLY_FILLED" if is_partial else "RECONCILED"
        order.updated_at = now
        self.db.save_order(order)
        self.db.record_order_transition(order.id, order.status, from_state="PROPOSED", reason="Paper spot execution")
        if not is_partial:
            self.db.record_order_transition(order.id, "RECONCILED", from_state="FILLED", reason="Paper fill reconciled")

        if proposal.side == "BUY":
            cash -= (notional + fees)
            if existing:
                new_qty = existing.quantity_base + qty_exec
                avg_entry = ((existing.avg_entry_price * existing.quantity_base) + notional) / new_qty
                pos = Position(
                    pair=proposal.pair.upper(),
                    mode="PAPER",
                    side="LONG",
                    quantity_base=round(new_qty, 8),
                    avg_entry_price=round(avg_entry, 6),
                    current_price=fill_price,
                    unrealized_pnl_quote=round((fill_price - avg_entry) * new_qty, 4),
                    stop_loss=proposal.stop_loss,
                    take_profit=proposal.expected_target,
                    opened_at=existing.opened_at,
                    updated_at=now,
                )
            else:
                pos = Position(
                    pair=proposal.pair.upper(),
                    mode="PAPER",
                    side="LONG",
                    quantity_base=qty_exec,
                    avg_entry_price=round(fill_price, 6),
                    current_price=fill_price,
                    unrealized_pnl_quote=0.0,
                    stop_loss=proposal.stop_loss,
                    take_profit=proposal.expected_target,
                    opened_at=now,
                    updated_at=now,
                )
            self.db.upsert_position(pos)
            trade = TradeRecord(
                order_id=order.id,
                proposal_id=proposal.id,
                mode="PAPER",
                pair=proposal.pair.upper(),
                side="BUY",
                entry_price=round(fill_price, 6),
                quantity_base=qty_exec,
                notional_quote=notional,
                fees_quote=fees,
                status="OPEN",
                strategy_version=proposal.strategy_version,
                reason=proposal.reason,
                opened_at=now,
            )
        else:
            assert existing is not None
            entry_ref = existing.avg_entry_price
            pnl = (fill_price - entry_ref) * qty_exec - fees
            pnl_pct = (pnl / (entry_ref * qty_exec) * 100.0) if (entry_ref * qty_exec > 0) else 0.0
            cash += (notional - fees)
            existing.quantity_base = round(max(0.0, existing.quantity_base - qty_exec), 8)
            existing.current_price = fill_price
            existing.updated_at = now
            self.db.upsert_position(existing)
            trade = TradeRecord(
                order_id=order.id,
                proposal_id=proposal.id,
                mode="PAPER",
                pair=proposal.pair.upper(),
                side="SELL",
                entry_price=round(entry_ref, 6),
                exit_price=round(fill_price, 6),
                quantity_base=qty_exec,
                notional_quote=notional,
                fees_quote=fees,
                pnl_quote=round(pnl, 4),
                pnl_pct=round(pnl_pct, 4),
                status="CLOSED",
                strategy_version=proposal.strategy_version,
                reason=proposal.reason,
                opened_at=existing.opened_at,
                closed_at=now,
            )

        self.db.set_state("paper_cash_usd", str(round(cash, 6)))
        self.db.save_trade(trade)
        self.get_portfolio_state()
        return order, trade
