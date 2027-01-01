"""Phase 2: Worker heartbeat, explicit session health state machine, process supervision & checkpoints.

Separates four distinct facts that were previously conflated into a single ACTIVE badge:
1. Daemon process running (`research_daemon`, `dual_paper_daemon`).
2. Native Antigravity browser worker healthy (fresh persistent heartbeat).
3. Trading cycle successfully completed (fresh validated scan + reconciled ledgers).
4. Experiment genuinely ACTIVE (all 8 health invariants satisfied).
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from revolut_x_trader.config import AppConfig
from revolut_x_trader.locks import process_lock
from revolut_x_trader.market.quality import check_snapshot
from revolut_x_trader.models import (
    PaperSessionRecord,
    SessionStateTransition,
    SupervisorProcessRecord,
    WorkerHeartbeat,
    utc_now_iso,
)
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

DEFAULT_WORKER_ID = "antigravity-native-worker"
OPEN_JOB_STATUSES = ("PENDING", "EXPORTED", "EXECUTING")


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def is_pid_alive(pid: Optional[int]) -> bool:
    """Safe, read-only OS PID liveness check. Never signals or kills any process."""
    if pid is None or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def write_pid_file(path: Path, pid: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(pid if pid is not None else os.getpid()), encoding="utf-8")


def read_pid_file(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        pid = int(raw)
        return pid if pid > 0 else None
    except (ValueError, OSError):
        return None


def remove_pid_file(path: Path, owner_pid: Optional[int] = None) -> None:
    if not path.exists():
        return
    if owner_pid is not None:
        current = read_pid_file(path)
        if current is not None and current != owner_pid:
            return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def compute_backoff_seconds(base: int, max_backoff: int, consecutive_failures: int) -> int:
    exp = max(0, consecutive_failures - 1)
    return int(min(max(1, max_backoff), max(1, base) * (2**exp)))


class WorkerHealthTracker:
    """Persistent heartbeat and latency tracking for the native Antigravity browser worker."""

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db

    def record_heartbeat(
        self,
        worker_id: str = DEFAULT_WORKER_ID,
        state: str = "IDLE",
        current_job_id: Optional[str] = None,
        job_started_at: Optional[str] = None,
        last_successful_scan_at: Optional[str] = None,
        last_browser_interaction_at: Optional[str] = None,
        last_error: Optional[str] = None,
        increment_failures: bool = False,
        reset_failures: bool = False,
        increment_restarts: bool = False,
        timestamp: Optional[str] = None,
    ) -> WorkerHeartbeat:
        now = timestamp or utc_now_iso()
        existing = self.db.get_worker_heartbeat(worker_id)
        norm_state = state.upper().strip()
        if norm_state not in ("IDLE", "POLLING", "EXECUTING", "ERROR", "STOPPED"):
            norm_state = "IDLE"

        failures = existing.consecutive_failures if existing else 0
        if reset_failures:
            failures = 0
        elif increment_failures:
            failures += 1

        restarts = existing.restart_count if existing else 0
        if increment_restarts:
            restarts += 1

        hb = WorkerHeartbeat(
            worker_id=worker_id,
            state=norm_state,  # type: ignore[arg-type]
            last_heartbeat_at=now,
            last_successful_scan_at=last_successful_scan_at or (existing.last_successful_scan_at if existing else None),
            last_browser_interaction_at=(
                last_browser_interaction_at or (existing.last_browser_interaction_at if existing else None)
            ),
            current_job_id=current_job_id if current_job_id is not None else (existing.current_job_id if norm_state == "EXECUTING" and existing else None),
            job_started_at=job_started_at if job_started_at is not None else (existing.job_started_at if norm_state == "EXECUTING" and existing else None),
            last_error=None if reset_failures else (last_error if last_error is not None else (existing.last_error if existing else None)),
            consecutive_failures=failures,
            restart_count=restarts,
            updated_at=now,
        )
        self.db.save_worker_heartbeat(hb)
        self.db.set_state("browser_worker_last_heartbeat_at", now)
        self.db.set_state("browser_worker_active_id", worker_id)
        return hb

    def _scan_metrics(self) -> tuple[Optional[float], int, int, int, Optional[float]]:
        jobs = self.db.list_browser_jobs(500)
        market_jobs = [j for j in jobs if j.job_type in ("multi_pair_scan", "market_snapshot")]
        latencies: list[float] = []
        validated = 0
        expired = 0
        open_count = 0
        for j in market_jobs:
            if j.status in OPEN_JOB_STATUSES:
                open_count += 1
            elif j.status == "EXPIRED":
                expired += 1
            elif j.status == "VALIDATED":
                validated += 1
                start_dt = _parse_iso(j.claimed_at or j.created_at)
                end_dt = _parse_iso(j.completed_at)
                if start_dt and end_dt and end_dt >= start_dt:
                    latencies.append((end_dt - start_dt).total_seconds())
        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else None
        denom = validated + expired
        uptime_pct = round(100.0 * validated / denom, 2) if denom > 0 else None
        return avg_lat, validated, expired, open_count, uptime_pct

    def health(self, now: Optional[datetime] = None) -> dict[str, Any]:
        now_dt = now or datetime.now(timezone.utc)
        stale_limit = self.config.supervision.worker_heartbeat_stale_seconds
        hbs = self.db.list_worker_heartbeats()
        avg_lat, validated_cnt, expired_cnt, open_cnt, uptime_pct = self._scan_metrics()
        fallback_scan = self.db.get_state("last_validated_scan_at", "") or None
        fallback_claim = self.db.get_state("browser_worker_last_claim", "") or None

        if not hbs:
            return {
                "worker_id": None,
                "state": "MISSING",
                "raw_state": None,
                "is_healthy": False,
                "heartbeat_age_seconds": None,
                "stale_threshold_seconds": stale_limit,
                "last_heartbeat_at": None,
                "last_successful_scan_at": fallback_scan,
                "last_browser_interaction_at": fallback_claim,
                "current_job_id": None,
                "job_started_at": None,
                "last_error": "No native browser worker heartbeat has been recorded.",
                "consecutive_failures": 0,
                "restart_count": 0,
                "avg_scan_latency_seconds": avg_lat,
                "validated_scans": validated_cnt,
                "expired_jobs": expired_cnt,
                "open_jobs": open_cnt,
                "uptime_pct": uptime_pct,
                "execution_boundary": (
                    "Native Antigravity webview_browser requires an active Antigravity agent turn; "
                    "Python daemons cannot invoke webview_browser independently."
                ),
            }

        hb = hbs[0]
        hb_dt = _parse_iso(hb.last_heartbeat_at)
        age = max(0.0, (now_dt - hb_dt).total_seconds()) if hb_dt else None
        is_stale = age is None or age > stale_limit
        is_stopped = hb.state == "STOPPED"
        is_error = hb.state == "ERROR"
        effective_state = "STOPPED" if is_stopped else ("STALE" if is_stale else hb.state)
        is_healthy = (not is_stale) and (not is_stopped) and (not is_error)

        return {
            "worker_id": hb.worker_id,
            "state": effective_state,
            "raw_state": hb.state,
            "is_healthy": is_healthy,
            "heartbeat_age_seconds": round(age, 1) if age is not None else None,
            "stale_threshold_seconds": stale_limit,
            "last_heartbeat_at": hb.last_heartbeat_at,
            "last_successful_scan_at": hb.last_successful_scan_at or fallback_scan,
            "last_browser_interaction_at": hb.last_browser_interaction_at or fallback_claim,
            "current_job_id": hb.current_job_id,
            "job_started_at": hb.job_started_at,
            "last_error": hb.last_error,
            "consecutive_failures": hb.consecutive_failures,
            "restart_count": hb.restart_count,
            "avg_scan_latency_seconds": avg_lat,
            "validated_scans": validated_cnt,
            "expired_jobs": expired_cnt,
            "open_jobs": open_cnt,
            "uptime_pct": uptime_pct,
            "execution_boundary": (
                "Native Antigravity webview_browser requires an active Antigravity agent turn; "
                "Python daemons cannot invoke webview_browser independently."
            ),
        }


class SessionHealthEvaluator:
    """Explicit 8-condition health evaluator and auditable state-machine transitions."""

    def __init__(self, config: AppConfig, db: Database, ollama_check: Optional[Callable[[], bool]] = None):
        self.config = config
        self.db = db
        self.worker_tracker = WorkerHealthTracker(config, db)
        self.risk = RiskManager(config, db)
        self._ollama_check = ollama_check

    def _check_ollama(self) -> tuple[bool, str]:
        if self._ollama_check is not None:
            ok = bool(self._ollama_check())
            return ok, ("available" if ok else f"model {self.config.ai.reasoning_model} unavailable")
        if not self.config.ai.enabled:
            return False, "AI reasoning disabled in config"
        from revolut_x_trader.news.analyzer import OllamaClient

        client = OllamaClient(self.config.ai.base_url, timeout_seconds=min(5, self.config.ai.request_timeout_seconds))
        if not client.is_available():
            return False, "Ollama server unreachable"
        if not client.has_model(self.config.ai.reasoning_model):
            return False, f"Model {self.config.ai.reasoning_model} missing in Ollama"
        return True, f"{self.config.ai.reasoning_model} available"

    def _check_ledgers(self, account_summaries: Optional[dict[str, dict[str, Any]]] = None) -> tuple[bool, dict[str, bool], str]:
        reconciled_map: dict[str, bool] = {}
        reasons: list[str] = []
        for acct_id in self.config.dual_paper.accounts:
            if account_summaries and acct_id in account_summaries:
                ok = bool(account_summaries[acct_id].get("reconciled", False))
                residual = float(account_summaries[acct_id].get("reconciliation_residual_eur", 0.0) or 0.0)
            else:
                acct = self.db.get_paper_account(acct_id)
                if acct is None:
                    ok = False
                    residual = 0.0
                    reasons.append(f"{acct_id}: missing ledger")
                else:
                    positions = self.db.list_paper_positions(acct_id)
                    open_entry_costs = sum(p.entry_fee_eur + p.entry_fx_cost_eur for p in positions)
                    invested = sum(p.quantity_base * p.current_price_eur for p in positions)
                    unrealized = sum(p.unrealized_pnl_eur for p in positions)
                    equity = acct.cash_eur + invested
                    expected_eq = acct.starting_capital_eur + acct.realized_pnl_eur + unrealized - open_entry_costs
                    residual = round(equity - expected_eq, 6)
                    ok = abs(residual) <= 0.05
            reconciled_map[acct_id] = ok
            if not ok:
                reasons.append(f"{acct_id}: unreconciled (residual €{residual:+.4f})")
        return (all(reconciled_map.values()) and bool(reconciled_map)), reconciled_map, "; ".join(reasons) or "all ledgers reconciled"

    def _check_research(self, now_dt: datetime) -> tuple[bool, str]:
        from revolut_x_trader.research.service import research_status

        res = research_status(self.config, self.db)
        last_collect = _parse_iso(res.get("last_collect_at"))
        max_age = self.config.supervision.research_stale_seconds
        ok_sources = int((res.get("sources") or {}).get("OK", 0))
        if last_collect is None:
            return False, "No research collection completed yet"
        age = (now_dt - last_collect).total_seconds()
        if age > max_age:
            return False, f"Last research collect is stale ({age:.0f}s > {max_age}s)"
        if ok_sources <= 0:
            return False, "Zero healthy research sources"
        return True, f"collect age {age:.0f}s, {ok_sources} OK sources"

    def _check_market_pairs(self, now_dt: datetime) -> tuple[bool, dict[str, str], str]:
        pairs = Universe(self.config, self.db).active_pairs()
        max_age = self.config.dual_paper.macro_engine.max_snapshot_age_seconds
        bad: list[str] = []
        timestamps: dict[str, str] = {}
        for pair in pairs:
            snap = self.db.get_latest_snapshot(pair)
            if snap is None:
                bad.append(f"{pair}: missing snapshot")
                continue
            timestamps[pair] = snap.timestamp
            ok, _, why = check_snapshot(snap, max_age, require_bid_ask=True, now=now_dt)
            if not ok:
                bad.append(f"{pair}: {why}")
        if bad:
            return False, timestamps, "; ".join(bad)
        return True, timestamps, f"{len(pairs)}/{len(pairs)} pairs fresh"

    def evaluate(
        self,
        session: PaperSessionRecord,
        current_cycle_scan_ok: Optional[bool] = None,
        check_ollama: bool = True,
        account_summaries: Optional[dict[str, dict[str, Any]]] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        now_dt = now or datetime.now(timezone.utc)
        stopped, stop_reason = self.risk.is_emergency_stopped()
        ends_dt = _parse_iso(session.ends_at)
        expired = session.status != "PAUSED" and ends_dt is not None and now_dt >= ends_dt

        res_ok, res_detail = self._check_research(now_dt)
        if check_ollama:
            ollama_ok, ollama_detail = self._check_ollama()
        else:
            ollama_ok, ollama_detail = True, "skipped"

        worker = self.worker_tracker.health(now=now_dt)
        worker_ok = bool(worker["is_healthy"])
        worker_detail = (
            f"state={worker['state']}, age={worker['heartbeat_age_seconds']}s"
            if worker["last_heartbeat_at"]
            else "missing heartbeat"
        )

        last_scan_dt = _parse_iso(self.db.get_state("last_validated_scan_at", ""))
        scan_age = (now_dt - last_scan_dt).total_seconds() if last_scan_dt else None
        if current_cycle_scan_ok is False:
            scan_ok = False
            scan_detail = "current cycle scan failed or missed deadline"
        elif current_cycle_scan_ok is True:
            scan_ok = True
            scan_detail = "current cycle scan validated"
        elif scan_age is None:
            scan_ok = False
            scan_detail = "no validated scan recorded"
        elif scan_age > self.config.supervision.scan_freshness_seconds:
            scan_ok = False
            scan_detail = f"last validated scan stale ({scan_age:.0f}s > {self.config.supervision.scan_freshness_seconds}s)"
        else:
            scan_ok = True
            scan_detail = f"last validated scan {scan_age:.0f}s ago"

        pairs_ok, pair_ts, pairs_detail = self._check_market_pairs(now_dt)
        ledgers_ok, ledger_map, ledgers_detail = self._check_ledgers(account_summaries=account_summaries)

        checks = {
            "research_healthy": {"ok": res_ok, "detail": res_detail},
            "ollama_available": {"ok": ollama_ok, "detail": ollama_detail},
            "worker_heartbeat_fresh": {"ok": worker_ok, "detail": worker_detail},
            "current_scan_validated": {"ok": scan_ok, "detail": scan_detail},
            "market_pairs_fresh": {"ok": pairs_ok, "detail": pairs_detail},
            "ledgers_reconciled": {"ok": ledgers_ok, "detail": ledgers_detail, "accounts": ledger_map},
            "emergency_stop_inactive": {"ok": not stopped, "detail": stop_reason or "inactive"},
            "session_window_valid": {"ok": not expired, "detail": "expired" if expired else f"ends {session.ends_at}"},
        }

        degraded_reasons = [f"{k}: {v['detail']}" for k, v in checks.items() if not v["ok"]]
        if stopped:
            target_status = "STOPPED"
        elif session.status == "COMPLETED" or expired:
            target_status = "COMPLETED"
        elif session.status == "PAUSED" and not degraded_reasons:
            target_status = "ACTIVE"
        elif session.status == "PAUSED":
            target_status = "PAUSED"
        elif degraded_reasons:
            target_status = "DEGRADED"
        else:
            # Recovery from DEGRADED -> ACTIVE requires an explicit current-cycle validated scan.
            if session.status == "DEGRADED" and current_cycle_scan_ok is not True:
                target_status = "DEGRADED"
                degraded_reasons.append("recovery_gate: waiting for fresh validated scan from current cycle")
            else:
                target_status = "ACTIVE"

        return {
            "current_status": session.status,
            "target_status": target_status,
            "healthy": len(degraded_reasons) == 0 and target_status == "ACTIVE",
            "can_trade": target_status == "ACTIVE" and current_cycle_scan_ok is not False and not degraded_reasons,
            "checks": checks,
            "degraded_reasons": degraded_reasons,
            "worker_health": worker,
            "market_timestamps": pair_ts,
            "last_validated_scan_at": self.db.get_state("last_validated_scan_at", "") or None,
            "scan_age_seconds": round(scan_age, 1) if scan_age is not None else None,
        }

    def transition_session(
        self,
        session: PaperSessionRecord,
        new_status: str,
        reason: str,
        worker_id: Optional[str] = None,
        job_id: Optional[str] = None,
        process_id: Optional[int] = None,
    ) -> bool:
        """Persist a session status change without ever altering started_at/ends_at on DEGRADED/ACTIVE."""
        if session.status == new_status:
            return False
        prev = session.status
        session.status = new_status  # type: ignore[assignment]
        self.db.save_paper_session(session)
        self.db.record_session_transition(
            SessionStateTransition(
                session_id=session.id,
                from_status=prev,
                to_status=new_status,
                reason=reason[:500],
                worker_id=worker_id,
                job_id=job_id,
                process_id=process_id if process_id is not None else os.getpid(),
            )
        )
        level = "WARNING" if new_status in ("DEGRADED", "STOPPED") else "INFO"
        self.db.log_event("session", f"Session {session.id}: {prev} -> {new_status} ({reason})", level=level)
        return True

    def degraded_duration_seconds(self, session_id: str, now: Optional[datetime] = None) -> float:
        now_dt = now or datetime.now(timezone.utc)
        transitions = list(reversed(self.db.list_session_transitions(session_id, limit=500)))
        total = 0.0
        entered: Optional[datetime] = None
        for t in transitions:
            dt = _parse_iso(t.created_at)
            if dt is None:
                continue
            if t.to_status == "DEGRADED" and entered is None:
                entered = dt
            elif t.from_status == "DEGRADED" and t.to_status != "DEGRADED" and entered is not None:
                total += max(0.0, (dt - entered).total_seconds())
                entered = None
        if entered is not None:
            total += max(0.0, (now_dt - entered).total_seconds())
        return round(total, 1)


class ProcessSupervisor:
    """Idempotent supervisor for research_daemon and dual_paper_daemon (never touches unrelated PIDs)."""

    def __init__(self, config: AppConfig, db: Database, config_path: Optional[str] = None):
        self.config = config
        self.db = db
        self.config_path = config_path
        self.data_dir = config.resolve_path(config.storage.database_path).parent
        self.daemons: dict[str, dict[str, Any]] = {
            "research_daemon": {
                "lock_path": self.data_dir / "research_daemon.lock",
                "pid_path": self.data_dir / "research_daemon.pid",
                "args": ["research-daemon", "--interval", str(config.research.interval_seconds)],
            },
            "dual_paper_daemon": {
                "lock_path": self.data_dir / "dual_paper_runner.lock",
                "pid_path": self.data_dir / "dual_paper_runner.pid",
                "args": ["dual-paper-daemon", "--interval", str(config.research.interval_seconds)],
            },
        }

    def _is_daemon_running(self, name: str) -> tuple[bool, Optional[int], str]:
        spec = self.daemons[name]
        pid = read_pid_file(spec["pid_path"])
        with process_lock(spec["lock_path"]) as acquired:
            lock_held = not acquired
        if lock_held:
            return True, pid, "lock_held"
        if pid is not None and is_pid_alive(pid):
            # Lock released but PID still exists briefly during shutdown/startup.
            return True, pid, "pid_alive"
        return False, pid, "stopped"

    def _db_writable(self) -> tuple[bool, str]:
        try:
            self.db.set_state("supervisor_last_probe_at", utc_now_iso())
            return True, "ok"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _default_spawn(self, name: str) -> int:
        spec = self.daemons[name]
        cmd = [sys.executable, "-u", str(self.config.project_root / "run_bot.py")]
        if self.config_path:
            cmd.extend(["--config", self.config_path])
        cmd.extend(spec["args"])
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.config.project_root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
        return int(proc.pid)

    def check(
        self,
        auto_restart: bool = False,
        spawn_fn: Optional[Callable[[str], int]] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        now_dt = now or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        sup_cfg = self.config.supervision
        db_ok, db_detail = self._db_writable()
        worker = WorkerHealthTracker(self.config, self.db).health(now=now_dt)

        processes: dict[str, dict[str, Any]] = {}
        actions: list[dict[str, Any]] = []
        failure_domains: list[str] = []

        for name, spec in self.daemons.items():
            alive, pid, alive_reason = self._is_daemon_running(name)
            rec = self.db.get_supervisor_process(name) or SupervisorProcessRecord(name=name)
            rec.last_checked_at = now_iso

            if alive:
                rec.pid = pid
                rec.status = "RUNNING"
                rec.consecutive_failures = 0
                rec.next_restart_after = None
                rec.last_error = None
                self.db.save_supervisor_process(rec)
                processes[name] = {**rec.model_dump(), "alive": True, "detection": alive_reason}
                continue

            # Daemon is not running.
            failure_domains.append(name)
            if rec.status == "RUNNING":
                rec.last_exit_at = now_iso
                rec.status = "CRASHED"
            elif rec.status not in ("CRASHED", "BACKOFF", "BLOCKED"):
                rec.status = "STOPPED"

            if auto_restart:
                if not db_ok:
                    rec.status = "BLOCKED"
                    rec.last_error = f"Database locked/unwritable: {db_detail}"
                    actions.append({"process": name, "action": "blocked", "reason": rec.last_error})
                elif rec.consecutive_failures >= sup_cfg.max_consecutive_restarts:
                    rec.status = "BLOCKED"
                    rec.last_error = f"Reached max_consecutive_restarts={sup_cfg.max_consecutive_restarts}"
                    actions.append({"process": name, "action": "blocked", "reason": rec.last_error})
                else:
                    next_dt = _parse_iso(rec.next_restart_after)
                    if next_dt and now_dt < next_dt:
                        rec.status = "BACKOFF"
                        actions.append({"process": name, "action": "backoff", "next_restart_after": rec.next_restart_after})
                    else:
                        # Re-check lock right before spawning to guarantee zero duplicates.
                        re_alive, _, _ = self._is_daemon_running(name)
                        if re_alive:
                            rec.status = "RUNNING"
                            actions.append({"process": name, "action": "skipped_already_running"})
                        else:
                            rec.consecutive_failures += 1
                            rec.restart_count += 1
                            backoff = compute_backoff_seconds(
                                sup_cfg.restart_base_backoff_seconds,
                                sup_cfg.restart_max_backoff_seconds,
                                rec.consecutive_failures,
                            )
                            rec.next_restart_after = (now_dt + timedelta(seconds=backoff)).isoformat()
                            try:
                                spawner = spawn_fn or self._default_spawn
                                new_pid = int(spawner(name))
                                rec.pid = new_pid
                                rec.status = "RUNNING"
                                rec.last_started_at = now_iso
                                rec.last_error = None
                                rec.restart_history.append(
                                    {"at": now_iso, "pid": new_pid, "attempt": rec.consecutive_failures, "backoff_s": backoff}
                                )
                                rec.restart_history = rec.restart_history[-50:]
                                write_pid_file(spec["pid_path"], new_pid)
                                actions.append({"process": name, "action": "restarted", "pid": new_pid, "backoff_s": backoff})
                            except Exception as exc:
                                rec.status = "BACKOFF"
                                rec.last_error = f"{type(exc).__name__}: {exc}"
                                rec.restart_history.append({"at": now_iso, "error": rec.last_error, "attempt": rec.consecutive_failures})
                                rec.restart_history = rec.restart_history[-50:]
                                actions.append({"process": name, "action": "restart_failed", "error": rec.last_error})

            self.db.save_supervisor_process(rec)
            processes[name] = {**rec.model_dump(), "alive": False, "detection": alive_reason}

        if not worker["is_healthy"]:
            failure_domains.append("native_browser_worker")
        if not db_ok:
            failure_domains.append("database_reconciliation")

        return {
            "checked_at": now_iso,
            "database_writable": db_ok,
            "database_detail": db_detail,
            "processes": processes,
            "native_browser_worker": worker,
            "failure_domains": failure_domains,
            "actions": actions,
            "total_restarts": sum(int(p.get("restart_count", 0)) for p in processes.values()),
        }

    def status_summary(self) -> dict[str, Any]:
        return self.check(auto_restart=False)


def build_operational_checkpoint(
    config: AppConfig,
    db: Database,
    dual: Any,
    runner: Any,
) -> dict[str, Any]:
    """Generate a factual Phase 2 checkpoint report covering reliability and trading metrics."""
    session, _ = dual.ensure_initialized()
    sup_status = ProcessSupervisor(config, db).status_summary()
    runner_status = runner.status()
    worker_health = runner_status["worker_health"]
    session_health = runner_status["session_health"]

    audits = db.list_cycle_audits(session.id, limit=5000)
    success_cycles = sum(1 for a in audits if a.status == "SUCCESS")
    degraded_cycles = sum(1 for a in audits if a.status == "DEGRADED")
    failed_cycles = sum(1 for a in audits if a.status == "FAILED")
    skipped_cycles = sum(1 for a in audits if a.status == "SKIPPED")
    ollama_failures = sum(1 for a in audits if a.error and "ollama" in a.error.lower())
    # Also include logged warnings/errors in system_events
    sys_events = db.list_events(500)
    ollama_event_failures = sum(
        1 for e in sys_events if "ollama" in str(e.get("message", "")).lower() and e.get("level") in ("WARNING", "ERROR", "CRITICAL")
    )

    accounts_out: dict[str, dict[str, Any]] = {}
    for acct_id in config.dual_paper.accounts:
        summary = dual.get_account_summary(acct_id)
        decisions = db.list_paper_decisions(acct_id, limit=2000)
        sess_decisions = [d for d in decisions if d.session_id == session.id]
        trades = db.list_paper_trades(acct_id, limit=2000)
        decision_counts: dict[str, int] = {}
        for d in sess_decisions:
            decision_counts[d.decision] = decision_counts.get(d.decision, 0) + 1
        accounts_out[acct_id] = {
            **summary,
            "decision_counts": decision_counts,
            "buy_decisions": sum(1 for d in sess_decisions if d.side == "BUY"),
            "sell_decisions": sum(1 for d in sess_decisions if d.side == "SELL"),
            "executed_trades_count": len(trades),
        }

    theses = db.list_investment_theses(limit=500)
    committee_counts: dict[str, int] = {}
    for t in theses:
        committee_counts[t.committee_decision] = committee_counts.get(t.committee_decision, 0) + 1

    return {
        "generated_at": utc_now_iso(),
        "session_id": session.id,
        "strategy_name": session.strategy_name,
        "session_status": session.status,
        "started_at": session.started_at,
        "ends_at": session.ends_at,
        "remaining_hours": runner_status["remaining_hours"],
        "live_mode_locked": runner_status["live_mode_locked"],
        "operational_reliability": {
            "total_cycles_attempted": len(audits),
            "successful_cycles": success_cycles,
            "degraded_cycles": degraded_cycles,
            "failed_cycles": failed_cycles,
            "skipped_cycles": skipped_cycles,
            "degraded_duration_seconds": runner_status.get("degraded_duration_seconds", 0.0),
            "browser_worker_state": worker_health["state"],
            "browser_worker_healthy": worker_health["is_healthy"],
            "browser_worker_uptime_pct": worker_health["uptime_pct"],
            "avg_scan_latency_seconds": worker_health["avg_scan_latency_seconds"],
            "validated_scans": worker_health["validated_scans"],
            "expired_browser_jobs": worker_health["expired_jobs"],
            "ollama_failures_cycles": ollama_failures,
            "ollama_failures_events": ollama_event_failures,
            "restart_count": sup_status["total_restarts"],
            "failure_domains": sup_status["failure_domains"],
            "degraded_reasons": session_health["degraded_reasons"],
            "processes": sup_status["processes"],
        },
        "committee_signal_counts": committee_counts,
        "total_theses": len(theses),
        "accounts": accounts_out,
        "recent_transitions": [t.model_dump() for t in db.list_session_transitions(session.id, limit=25)],
        "recent_cycles": [a.model_dump() for a in audits[:15]],
        "platform_limitation": worker_health["execution_boundary"],
    }


def render_checkpoint_markdown(data: dict[str, Any]) -> str:
    rel = data["operational_reliability"]
    accts = data["accounts"]
    large = accts.get("PAPER_LARGE", {})
    small = accts.get("PAPER_SMALL", {})
    sig = data.get("committee_signal_counts", {})

    lines = [
        "# Phase 2 Operational & Paper-Trading Checkpoint",
        "",
        f"- **Generated (UTC):** `{data['generated_at']}`",
        f"- **Session:** `{data['session_id']}` (`{data['strategy_name']}`, status `{data['session_status']}`)",
        f"- **7-Day Window:** `{data['started_at']}` → `{data['ends_at']}` (`{data['remaining_hours']}h` remaining)",
        f"- **LIVE Execution Lock:** `{'LOCKED' if data['live_mode_locked'] else 'UNLOCKED'}`",
        "",
        "## 1. Operational Reliability",
        "",
        f"- **Cycles Attempted:** `{rel['total_cycles_attempted']}` (SUCCESS `{rel['successful_cycles']}`, DEGRADED `{rel['degraded_cycles']}`, FAILED `{rel['failed_cycles']}`, SKIPPED `{rel['skipped_cycles']}`)",
        f"- **Degraded Duration:** `{rel['degraded_duration_seconds']}s`",
        f"- **Browser Worker:** `{rel['browser_worker_state']}` (healthy=`{rel['browser_worker_healthy']}`, uptime=`{rel['browser_worker_uptime_pct']}%`, avg scan latency=`{rel['avg_scan_latency_seconds']}s`)",
        f"- **Validated / Expired Scans:** `{rel['validated_scans']}` / `{rel['expired_browser_jobs']}`",
        f"- **Ollama Failures (cycles / logged events):** `{rel['ollama_failures_cycles']}` / `{rel['ollama_failures_events']}`",
        f"- **Daemon Restart Count:** `{rel['restart_count']}`",
        f"- **Active Failure Domains:** `{rel['failure_domains']}`",
        "",
        "## 2. Signals vs Executed Trades",
        "",
        f"- **AI Committee Theses (`{data['total_theses']}` total):** `{sig}`",
        "> Committee decisions are research signals, NOT executed paper trades.",
        "",
        "## 3. Dual Paper Portfolios",
        "",
        "| Metric | PAPER_LARGE (€1,000) | PAPER_SMALL (€500) |",
        "|---|---:|---:|",
        f"| Starting Capital | €{large.get('starting_capital_eur', 0):,.2f} | €{small.get('starting_capital_eur', 0):,.2f} |",
        f"| Current Equity | €{large.get('current_equity_eur', 0):,.2f} | €{small.get('current_equity_eur', 0):,.2f} |",
        f"| Realized PnL | €{large.get('realized_pnl_eur', 0):+.2f} | €{small.get('realized_pnl_eur', 0):+.2f} |",
        f"| Unrealized PnL | €{large.get('unrealized_pnl_eur', 0):+.2f} | €{small.get('unrealized_pnl_eur', 0):+.2f} |",
        f"| Return (%) | {large.get('return_pct', 0):+.3f}% | {small.get('return_pct', 0):+.3f}% |",
        f"| Max Drawdown | {large.get('max_drawdown_pct', 0):.3f}% | {small.get('max_drawdown_pct', 0):.3f}% |",
        f"| Reconciled | `{large.get('reconciled')}` | `{small.get('reconciled')}` |",
        f"| Executed Trades | `{large.get('executed_trades_count', 0)}` | `{small.get('executed_trades_count', 0)}` |",
        f"| Trading Fees | €{large.get('trading_fees_eur', 0):.4f} | €{small.get('trading_fees_eur', 0):.4f} |",
        f"| Skipped Opportunities | `{large.get('skipped_decisions_count', 0)}` | `{small.get('skipped_decisions_count', 0)}` |",
        f"| Exposure | €{large.get('invested_capital_eur', 0):.2f} | €{small.get('invested_capital_eur', 0):.2f} |",
        "",
        "## 4. Platform Boundary",
        "",
        f"> {data['platform_limitation']}",
        "",
    ]
    return "\n".join(lines)
