import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import httpx

from revolut_x_trader.browser.bridge import (
    LOGIN_BUTTON_IS_NO_FAILURE,
    OPEN_JOB_STATUSES,
    AntigravityNativeBrowserAdapter,
    JobStateError,
)
from revolut_x_trader.browser.worker_prompt import worker_prompt
from revolut_x_trader.config import AppConfig, load_config
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.orchestrator import TradingOrchestrator
from revolut_x_trader.engine.session_runner import SevenDayPaperSessionRunner
from revolut_x_trader.engine.supervision import (
    DEFAULT_WORKER_ID,
    ProcessSupervisor,
    WorkerHealthTracker,
    build_operational_checkpoint,
    render_checkpoint_markdown,
)
from revolut_x_trader.evaluation.event_backtester import EventDrivenBacktester
from revolut_x_trader.evaluation.event_first import (
    EventFirstEvaluator,
    inventory_historical_database,
    load_readonly_archive,
    write_historical_reports,
)
from revolut_x_trader.logging_setup import setup_logging
from revolut_x_trader.market.data_feed import MarketDataFeed
from revolut_x_trader.engine.preflight import preflight
from revolut_x_trader.evaluation.replay import run_account_backtests
from revolut_x_trader.prediction import claude_shadow, shadow
from revolut_x_trader.prediction.claude import ClaudeProvider, ClaudeUnavailable, Ledger, blockers
from revolut_x_trader.research.expectations import ExpectationStore
from revolut_x_trader.research.market_data import current_observations, import_observations
from revolut_x_trader.research.pipeline import pipeline_status, runner_alive
from revolut_x_trader.research.social_x import XConnector
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.research.service import ResearchService, research_status, source_health
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database
from revolut_x_trader.evaluation.testability import assess_events
from revolut_x_trader.storage.order_repair import reconcile_paper_books


def run_claude_shadow(config: AppConfig, args: argparse.Namespace) -> int:
    """Optional and paid. Outcomes of stored forecasts are added even when Claude itself is unavailable."""
    source = config.resolve_path(args.source_db or config.storage.database_path)
    if not source.exists():
        print(json.dumps({"error": "The experiment database does not exist; nothing to shadow."}))
        return 1
    missing = blockers(config.claude)
    ledger = Ledger(config.resolve_path(args.ledger), config.claude.max_budget_usd, config.claude.max_tokens_per_event)
    engine = claude_shadow.open_shadow(config, config.resolve_path(args.shadow_db), source)
    try:
        if args.action == "status":
            print(json.dumps({"strategy": claude_shadow.STRATEGY, "available": not missing, "because": missing, "ledger": ledger.summary()}, indent=2))
            return 0
        if args.action == "verify":
            intact = engine.verify_chain()
            print(json.dumps({"record_intact": intact}))
            return 0 if intact else 1
        if args.action == "report":
            print(json.dumps(engine.report() | {"ledger": ledger.summary()}, indent=2, ensure_ascii=False))
            return 0
        if config.resolve_path(config.storage.emergency_stop_file).exists() or shadow.emergency_stopped(source):
            print(json.dumps({"skipped": "EMERGENCY STOP is active"}))
            return 0
        panel, _ = engine.panel_source()
        out: dict[str, object] = {"resolved": engine.resolve(panel)}
        try:
            out |= engine.ask(panel, ClaudeProvider(config.claude, ledger))
        except ClaudeUnavailable as exc:
            out["stopped"] = str(exc)
        print(json.dumps(out | {"ledger": ledger.summary()}, ensure_ascii=False))
        return 2 if out["stopped"] else 0
    except (httpx.HTTPError, RuntimeError, ValueError, sqlite3.OperationalError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    finally:
        engine.close()
        ledger.close()


def run_ai_shadow(config: AppConfig, args: argparse.Namespace) -> int:
    source = config.resolve_path(args.source_db or config.storage.database_path)
    if not source.exists():
        print(json.dumps({"error": "The experiment database does not exist; nothing to shadow."}))
        return 1
    model = Path(args.model) if args.model else Path(shadow.__file__).with_name("shadow_model_v1.json")
    stop_file = config.resolve_path(config.storage.emergency_stop_file)
    engine = shadow.ShadowEngine(config, model, config.resolve_path(args.shadow_db), source)
    try:
        if args.action == "verify":
            intact = engine.verify_chain()
            print(json.dumps({"record_intact": intact}))
            return 0 if intact else 1
        if args.action == "report":
            print(json.dumps(engine.report(), indent=2, ensure_ascii=False))
            return 0
        while True:
            failed = False
            if stop_file.exists() or shadow.emergency_stopped(source):
                print(json.dumps({"skipped": "EMERGENCY STOP is active"}))
            else:
                try:
                    panel, missing = engine.panel_source()
                    resolved = engine.resolve(panel)
                    print(json.dumps({"resolved": resolved, **engine.predict(panel, missing, shadow.committee_opinion if args.llm else None)}), flush=True)
                except (httpx.HTTPError, RuntimeError, ValueError, sqlite3.OperationalError) as exc:
                    failed = True
                    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
            if args.interval <= 0:
                return 1 if failed else 0
            time.sleep(max(300, args.interval))
    finally:
        engine.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous Revolut X Native-Browser Trading System")
    parser.add_argument("--config", default=None, help="Path to trading_config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cycle = sub.add_parser("cycle", help="Run one autonomous analysis/trading cycle")
    p_cycle.add_argument("--mode", choices=["RESEARCH", "PAPER", "LIVE", "research", "paper", "live"], default=None)
    p_cycle.add_argument("--skip-news", action="store_true")
    p_cycle.add_argument("--no-ai", action="store_true")

    p_loop = sub.add_parser("loop", help="Run recurring cycles with configured cache intervals")
    p_loop.add_argument("--mode", choices=["RESEARCH", "PAPER", "LIVE"], default=None)
    p_loop.add_argument("--interval", type=int, default=300)

    p_bscript = sub.add_parser("browser-script", help="Compile & queue a batched Revolut X webview_browser JS script")
    p_bscript.add_argument("action", choices=["health", "snapshot", "scan", "portfolio"])
    p_bscript.add_argument("--pair", default="BTC-USD")
    p_bscript.add_argument("--pairs", default=None, help="Comma-separated pairs for scan")

    p_ingest = sub.add_parser("ingest-browser", help="Ingest JSON result produced by Antigravity browser subagent")
    p_ingest.add_argument("--job-id", default=None)
    p_ingest.add_argument("--file", required=True, help="Path to JSON result file")

    sub.add_parser("status", help="Show system status, auth state, UI drift, and performance summary")

    sub.add_parser("browser-worker-status", help="Show open browser jobs, inbox paths and last worker activity")
    p_worker = sub.add_parser("browser-worker", help="Protocol used by the Antigravity worker to claim and return jobs")
    p_worker.add_argument("action", choices=["next", "submit", "fail", "heartbeat"])
    p_worker.add_argument("--job-id", default=None)
    p_worker.add_argument("--file", default=None, help="Result JSON (submit)")
    p_worker.add_argument("--error", default="Worker reported failure", help="Reason (fail/heartbeat)")
    p_worker.add_argument("--worker-id", default=DEFAULT_WORKER_ID, help="Identifier of the native browser worker")
    p_worker.add_argument("--state", default="POLLING", choices=["IDLE", "POLLING", "EXECUTING", "ERROR", "STOPPED"])

    p_worker.add_argument("--wait", type=int, default=0, help="next: wait up to N seconds for a job instead of returning at once")
    sub.add_parser("worker-prompt", help="Print the text to paste into an Antigravity agent, with this installation's paths")
    sub.add_parser("event-testability", help="Count which ingredients of a testable trading hypothesis the collected events have; changes nothing")
    sub.add_parser("paper-reconcile", help="Check paper orders, trades, cash and positions against each other; changes nothing")

    p_dp_start = sub.add_parser("dual-paper-start", help="Create the PAPER_NEWS_MACRO_V1 session (archives any previous one)")
    p_dp_start.add_argument("--reset-accounts", action="store_true", help="Required if accounts hold history; it is archived first")

    p_stop = sub.add_parser("emergency-stop", help="Activate immediate Emergency STOP lock")
    p_stop.add_argument("--reason", default="CLI emergency stop")

    sub.add_parser("emergency-resume", help="Clear Emergency STOP lock")
    sub.add_parser("evaluate", help="Evaluate pending predictions and print performance summary")

    p_dp_cycle = sub.add_parser("dual-paper-cycle", help="Run shared PAPER_NEWS_MACRO_V1 cycle across PAPER_LARGE and PAPER_SMALL")
    p_dp_cycle.add_argument("--skip-news", action="store_true")
    p_dp_cycle.add_argument("--no-ai", action="store_true")
    sub.add_parser("dual-paper-status", help="Print side-by-side PAPER_LARGE vs PAPER_SMALL comparison")
    sub.add_parser("dual-paper-report", help="Write daily JSON reports for both accounts and comparison")
    sub.add_parser("dual-paper-preflight", help="What still blocks the seven-day forward experiment")
    sub.add_parser("dual-paper-runner-status", help="Print 7-day forward paper session runner status")
    sub.add_parser("paper-supervisor-status", help="Full supervision status (session, daemons, worker, scan freshness, Ollama, LIVE lock)")
    sub.add_parser("paper-worker-health", help="Show native browser worker heartbeat, uptime and scan latency")
    sub.add_parser("paper-session-health", help="Evaluate all 8 session health invariants and transition history")
    p_sup_chk = sub.add_parser("paper-supervisor-check", help="Check daemon liveness (optional --auto-restart with backoff)")
    p_sup_chk.add_argument("--auto-restart", action="store_true", help="Restart stopped/crashed Python daemons with backoff")
    p_ckpt = sub.add_parser("paper-checkpoint-report", help="Write operational + trading Phase 2 checkpoint JSON and Markdown")
    p_ckpt.add_argument("--out-dir", default=None, help="Report output directory (defaults to dual_paper.reports_dir)")
    p_dp_daemon = sub.add_parser("dual-paper-daemon", help="Run persistent 7-day dual paper session runner (read-only browser scans, NO real orders)")
    p_dp_daemon.add_argument("--interval", type=int, default=300)
    p_dp_daemon.add_argument("--max-ticks", type=int, default=None)
    p_dp_daemon.add_argument("--no-ai", action="store_true")
    p_eval_ev = sub.add_parser("eval-events", help="Run zero-look-ahead event-driven historical evaluator on stored timestamped news")
    p_eval_ev.add_argument("--quote", choices=["EUR", "USD"], default="EUR")
    p_eval_ev.add_argument("--hold-hours", type=int, default=24)
    p_ef = sub.add_parser("event-first-backtest", help="Run strictly point-in-time event-first historical evaluation (read-only archive)")
    p_ef.add_argument("--source-db", default=None, help="Read-only SQLite archive to inspect (defaults to configured DB)")
    p_ef.add_argument("--out-dir", default=None, help="Report output directory (defaults to dual_paper.reports_dir)")
    p_ef.add_argument("--quote", choices=["EUR", "USD"], default="EUR")
    p_ai = sub.add_parser("ai-shadow", help="PAPER_AI_HYBRID_V1 in shadow mode: predictions only, never an order")
    p_ai.add_argument("action", choices=["run", "report", "verify"])
    p_ai.add_argument("--source-db", default=None, help="Experiment database to read, strictly read-only (defaults to configured DB)")
    p_ai.add_argument("--shadow-db", default="data/ai_research/shadow.db", help="Separate database for shadow predictions")
    p_ai.add_argument("--model", default=None, help="Model file (defaults to the bundled one)")
    p_ai.add_argument("--llm", action="store_true", help="Also record the local Gemma committee's opinion (never used in a decision)")
    p_ai.add_argument("--interval", type=int, default=0, help="Repeat every N seconds (minimum 300); 0 runs once")
    p_cl = sub.add_parser("claude-shadow", help="PAPER_CLAUDE_OPUS_V1: optional paid Claude forecasts, recorded only, never an order")
    p_cl.add_argument("action", choices=["status", "run", "report", "verify"])
    p_cl.add_argument("--source-db", default=None, help="Experiment database to read, strictly read-only (defaults to configured DB)")
    p_cl.add_argument("--shadow-db", default="data/ai_research/claude_shadow.db", help="Separate database for Claude's forecasts")
    p_cl.add_argument("--ledger", default="data/ai_research/claude_ledger.db", help="Record of every paid call; the budget counts against it")
    p_bt = sub.add_parser("dual-paper-backtest", help="Replay recorded theses separately for PAPER_LARGE and PAPER_SMALL")
    p_bt.add_argument("--quote", choices=["EUR", "USD"], default="EUR")
    p_bt.add_argument("--hold-hours", type=int, default=72)
    p_dp_reset = sub.add_parser("dual-paper-reset", help="Reset ONE paper account (requires exact --confirm)")
    p_dp_reset.add_argument("--account", required=True, choices=["PAPER_LARGE", "PAPER_SMALL"])
    p_dp_reset.add_argument("--confirm", required=True)
    p_res = sub.add_parser("research-collect", help="Collect news, articles and macro data once (no reasoning model)")
    p_res.add_argument("--once", action="store_true", help="Default behaviour; kept for clarity")
    p_resd = sub.add_parser("research-daemon", help="Collect continuously, independently of the trading loop")
    p_resd.add_argument("--interval", type=int, default=None, help="Seconds (default research.interval_seconds)")
    p_resd.add_argument("--max-passes", type=int, default=None)
    p_resd.add_argument("--analyze", action="store_true", help="Also let the local reasoning model judge new verified events after each pass")
    p_resa = sub.add_parser("research-analyze", help="Let the reasoning model judge waiting verified events now; never trades")
    p_resa.add_argument("--max", type=int, default=None, help="At most this many events (default dual_paper.macro_engine.max_new_analyses_per_cycle)")
    sub.add_parser("research-pipeline", help="Where research stops between stored item and paper decision, and why")
    sub.add_parser("research-status", help="Collector state, source health counts and stored data")
    sub.add_parser("research-sources", help="Every configured source with its health")
    p_exp_in = sub.add_parser("expectations-import", help="Record consensus/actual figures from a JSON list you sourced")
    p_exp_in.add_argument("file")
    sub.add_parser("expectations-list", help="Show recorded market expectations and their quality status")
    p_obs = sub.add_parser("observations-import", help="Record sourced gold/flow/derivatives figures from a JSON list")
    p_obs.add_argument("file")
    sub.add_parser("observations-list", help="Show sourced market observations, freshness and what is missing")
    sub.add_parser("market-universe", help="Candidate assets, their state, drivers and last Revolut X evidence")
    sub.add_parser("universe-verify", help="Queue a read-only browser scan of assets lacking a recent observation")
    for name, text in (("universe-approve", "Approve a verified pair for paper trading"), ("universe-disable", "Remove a pair from the universe")):
        sub.add_parser(name, help=text).add_argument("pair")
    sub.add_parser("x-status", help="Optional X connector state, usage and estimated cost")
    p_export = sub.add_parser("export-dashboard-pages", help="Export sanitized read-only dashboard snapshot to docs/ for GitHub Pages")
    p_export.add_argument("--out-dir", default=None)

    args = parser.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    if args.command == "ai-shadow":  # before Database(), which would open the experiment's database for writing
        return run_ai_shadow(config, args)
    if args.command == "claude-shadow":
        return run_claude_shadow(config, args)
    db = Database(config.resolve_path(config.storage.database_path))
    orch = TradingOrchestrator(config, db)
    adapter = AntigravityNativeBrowserAdapter(config, db)
    risk = RiskManager(config, db)
    dual_paper = DualPaperEngine(config, db)

    if args.command == "cycle":
        mode = args.mode.upper() if args.mode else None
        res = orch.run_cycle(mode=mode, skip_news_fetch=args.skip_news, use_ai=not args.no_ai)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "loop":
        print(f"Starting loop in mode={args.mode or config.mode}, interval={args.interval}s (Ctrl+C to stop)")
        while True:
            stopped, reason = risk.is_emergency_stopped()
            if stopped:
                print(f"[EMERGENCY STOP ACTIVE] Skipping execution: {reason}")
            else:
                res = orch.run_cycle(mode=args.mode)
                print(f"[{res['timestamp']}] mode={res['mode']} news={res['news_count']} proposals={len(res['proposals'])} executed={len(res['executed_orders'])}")
            time.sleep(max(30, args.interval))

    if args.command == "browser-script":
        if args.action == "health":
            job = adapter.queue_health_check(args.pair)
        elif args.action == "snapshot":
            job = adapter.queue_market_snapshot(args.pair)
        elif args.action == "scan":
            pairs = [p.strip().upper() for p in args.pairs.split(",") if p.strip()] if args.pairs else config.allowed_pairs
            job = adapter.queue_multi_pair_scan(pairs)
        else:
            job = adapter.queue_portfolio_sync()
        print(json.dumps(job.model_dump(), indent=2))
        return 0

    if args.command == "ingest-browser":
        payload = json.loads(Path(args.file).read_text(encoding="utf-8-sig"))
        try:
            summary = adapter.queue.ingest_result(args.job_id, payload)
        except JobStateError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "browser-worker-status":
        print(json.dumps(adapter.queue.worker_status(), indent=2))
        return 0

    if args.command == "browser-worker":
        if args.action == "heartbeat":
            hb = WorkerHealthTracker(config, db).record_heartbeat(
                worker_id=args.worker_id,
                state=args.state,
                current_job_id=args.job_id,
                last_error=args.error if args.state == "ERROR" else None,
            )
            print(json.dumps(hb.model_dump(), indent=2))
            return 0
        if args.action == "next":
            deadline = time.monotonic() + max(0, min(args.wait, 300))
            claimed = adapter.queue.claim_next(worker_id=args.worker_id)
            while claimed is None and time.monotonic() < deadline:
                time.sleep(2)
                claimed = adapter.queue.claim_next(worker_id=args.worker_id)
            if claimed is None:
                message = "No open job."
                if not runner_alive(config):
                    name = config.resolve_path(config.storage.database_path).name
                    message += f" No paper runner is working on {name}, so no job will come. Check the --config option."
                claimed = {"job_id": None, "message": message}
            print(json.dumps(claimed, indent=2))
            return 0
        if not args.job_id or (args.action == "submit" and not args.file):
            parser.error("browser-worker submit needs --job-id and --file; fail needs --job-id")
        try:
            if args.action == "fail":
                closed = adapter.queue.fail_job(args.job_id, args.error, worker_id=args.worker_id)
                job_now = db.get_browser_job(args.job_id)
                answer = {"job_id": args.job_id, "status": job_now.status if job_now else "UNKNOWN"}
                if not closed and job_now and job_now.status in OPEN_JOB_STATUSES:
                    answer["do_this"] = LOGIN_BUTTON_IS_NO_FAILURE + " Claim the job again with: browser-worker next"
                print(json.dumps(answer, indent=2))
            else:
                payload = json.loads(Path(args.file).read_text(encoding="utf-8-sig"))
                print(json.dumps(adapter.queue.ingest_result(args.job_id, payload), indent=2))
        except JobStateError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
        return 0

    if args.command == "worker-prompt":
        print(worker_prompt(config.project_root, args.config))
        return 0

    if args.command == "event-testability":
        print(json.dumps(assess_events(db, config.dual_paper.session_days), indent=2))
        return 0

    if args.command == "paper-reconcile":
        books = reconcile_paper_books(db)
        print(json.dumps(books, indent=2))
        return 0 if books["reconciled"] else 1

    if args.command == "dual-paper-start":
        try:
            print(json.dumps(dual_paper.start_new_session(reset_accounts=args.reset_accounts), indent=2))
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
        return 0

    if args.command == "status":
        stopped, reason = risk.is_emergency_stopped()
        status = {
            "active_mode": db.get_state("active_mode", config.mode),
            "emergency_stop": stopped,
            "emergency_stop_reason": reason,
            "live_activation_blockers": config.live_activation_blockers(),
            "browser_authenticated": db.get_state("browser_authenticated", "false") == "true",
            "ui_drift_detected": db.get_state("ui_drift_detected", "false") == "true",
            "browser_last_seen": db.get_state("browser_last_seen", ""),
            "browser_last_url": db.get_state("browser_last_url", ""),
            "ai_calls_local": int(db.get_state("ai_calls_local", "0") or 0),
            "ai_calls_skipped_cache": int(db.get_state("ai_calls_skipped_cache", "0") or 0),
            "performance": orch.evaluator.summary_stats(),
            "dual_paper_runner": SevenDayPaperSessionRunner(config, db, dual_paper=dual_paper).status(),
        }
        print(json.dumps(status, indent=2))
        return 0

    if args.command == "emergency-stop":
        risk.trigger_emergency_stop(args.reason)
        print("EMERGENCY STOP ACTIVATED")
        return 0

    if args.command == "emergency-resume":
        risk.clear_emergency_stop()
        print("Emergency stop cleared")
        return 0

    if args.command == "evaluate":
        reports = orch.evaluator.evaluate_pending_predictions()
        print(json.dumps({"evaluated": len(reports), "summary": orch.evaluator.summary_stats()}, indent=2))
        return 0

    if args.command == "dual-paper-cycle":
        res = dual_paper.run_shared_cycle(skip_news_fetch=args.skip_news, use_ai=not args.no_ai)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "dual-paper-status":
        print(json.dumps(dual_paper.get_comparison_summary(), indent=2))
        return 0

    if args.command == "dual-paper-report":
        print(json.dumps(dual_paper.write_daily_reports(), indent=2))
        return 0

    if args.command == "dual-paper-preflight":
        result = preflight(dual_paper)
        print(json.dumps(result, indent=2))
        return 0 if result["ready"] else 1

    if args.command == "dual-paper-runner-status":
        runner = SevenDayPaperSessionRunner(config, db, dual_paper=dual_paper)
        print(json.dumps(runner.status(), indent=2))
        return 0

    if args.command == "paper-worker-health":
        print(json.dumps(WorkerHealthTracker(config, db).health(), indent=2))
        return 0

    if args.command == "paper-session-health":
        runner = SevenDayPaperSessionRunner(config, db, dual_paper=dual_paper)
        st = runner.status()
        out = {
            "session_id": st["session"]["id"],
            "session_status": st["session"]["status"],
            "runner_state": st["runner_state"],
            "degraded_duration_seconds": st["degraded_duration_seconds"],
            "health": st["session_health"],
            "recent_transitions": [t.model_dump() for t in db.list_session_transitions(st["session"]["id"], limit=20)],
            "live_mode_locked": st["live_mode_locked"],
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "paper-supervisor-status":
        runner = SevenDayPaperSessionRunner(config, db, dual_paper=dual_paper)
        st = runner.status()
        sup = ProcessSupervisor(config, db, config_path=args.config).status_summary()
        procs = sup["processes"]
        sh = st["session_health"]
        wh = st["worker_health"]
        out = {
            "session_id": st["session"]["id"],
            "session_status": st["session"]["status"],
            "current_cycle": st["current_cycle"],
            "completed_successful_cycles": st["completed_successful_cycles"],
            "paper_daemon": procs.get("dual_paper_daemon"),
            "research_daemon": procs.get("research_daemon"),
            "native_browser_worker": wh,
            "last_validated_scan": st["last_validated_scan_at"],
            "scan_freshness_seconds": sh.get("scan_age_seconds"),
            "scan_fresh": bool(sh["checks"]["current_scan_validated"]["ok"]),
            "ollama_health": sh["checks"]["ollama_available"],
            "last_reconciliation": sh["checks"]["ledgers_reconciled"],
            "last_error": st["last_error"] or (wh.get("last_error") if not wh["is_healthy"] else None),
            "restart_count": sup["total_restarts"],
            "session_deadline": st["session"]["ends_at"],
            "degraded_reasons": sh["degraded_reasons"],
            "failure_domains": sup["failure_domains"],
            "live_mode_locked": st["live_mode_locked"],
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "paper-supervisor-check":
        supervisor = ProcessSupervisor(config, db, config_path=args.config)
        print(json.dumps(supervisor.check(auto_restart=args.auto_restart), indent=2))
        return 0

    if args.command == "paper-checkpoint-report":
        runner = SevenDayPaperSessionRunner(config, db, dual_paper=dual_paper)
        data = build_operational_checkpoint(config, db, dual_paper, runner)
        out_dir = Path(args.out_dir) if args.out_dir else config.resolve_path(config.dual_paper.reports_dir)
        if not out_dir.is_absolute():
            out_dir = config.resolve_path(str(out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        jpath = out_dir / "phase2_checkpoint.json"
        mpath = out_dir / "phase2_checkpoint.md"
        jpath.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        mpath.write_text(render_checkpoint_markdown(data), encoding="utf-8")
        print(json.dumps({"json": str(jpath), "markdown": str(mpath), "session_status": data["session_status"], "cycles": data["operational_reliability"]["total_cycles_attempted"]}, indent=2))
        return 0

    if args.command == "dual-paper-daemon":
        runner = SevenDayPaperSessionRunner(config, db, dual_paper=dual_paper)
        print(f"Starting 7-day PAPER_NEWS_MACRO_V1 runner (interval={args.interval}s, max_ticks={args.max_ticks}, use_ai={not args.no_ai}). LIVE stays LOCKED.")
        try:
            runner.run_loop(interval_seconds=args.interval, max_ticks=args.max_ticks, use_ai=not args.no_ai)
        except RuntimeError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
        except KeyboardInterrupt:
            print("Runner stopped by user. Session and positions are preserved.")
        return 0

    if args.command == "eval-events":
        events = db.list_recent_news_events("1970-01-01", limit=100000)
        theses = db.list_investment_theses(limit=100000)
        feed = MarketDataFeed(config, db)
        quote = args.quote.upper()
        candles_by_pair = {p: feed.fetch_public_ohlcv_warmup(p) for p in config.dual_paper.pairs if p.endswith(f"-{quote}")}
        if not candles_by_pair:
            candles_by_pair = {p: feed.fetch_public_ohlcv_warmup(p) for p in config.allowed_pairs if p.endswith(f"-{quote}")}
        bt = EventDrivenBacktester(
            fee_bps=config.dual_paper.execution_rules.taker_fee_bps,
            slippage_bps=config.dual_paper.execution_rules.slippage_bps,
            fx_spread_bps=config.dual_paper.fx.fx_spread_bps,
            hold_hours=args.hold_hours,
            starting_capital_eur=config.dual_paper.accounts["PAPER_LARGE"].starting_capital_eur,
            stop_atr_multiplier=config.strategy.stop_loss_atr_multiplier,
        )
        report = bt.evaluate(events, candles_by_pair, quote_currency=quote, theses=theses)
        report["price_data_source"] = "Kraken public OHLC (research only; not Revolut X observations), recent cached hourly bars."
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "event-first-backtest":
        src_db = Path(args.source_db) if args.source_db else config.resolve_path(config.storage.database_path)
        if not src_db.is_absolute():
            src_db = config.resolve_path(str(src_db))
        out_dir = Path(args.out_dir) if args.out_dir else config.resolve_path(config.dual_paper.reports_dir)
        if not out_dir.is_absolute():
            out_dir = config.resolve_path(str(out_dir))
        cov = inventory_historical_database(src_db, quote=args.quote)
        events, candles_by_pair, _ = load_readonly_archive(src_db)
        ev_eval = EventFirstEvaluator(config)
        report = ev_eval.evaluate(events, candles_by_pair, quote=args.quote, coverage_report=cov)
        paths = write_historical_reports(report, out_dir)
        summary = {
            "status": report["status"],
            "source_db": src_db.name,
            "look_ahead_bias_free": report["look_ahead_bias_free"],
            "valid_point_in_time_events": cov["valid_point_in_time_events"],
            "events_with_sufficient_subsequent_candles": cov["events_with_sufficient_subsequent_candles"],
            "excluded_by_reason": report["excluded_by_reason"],
            "train_24h": report["train_period"]["metrics_by_horizon"]["24h"],
            "oos_24h": report["out_of_sample_period"]["metrics_by_horizon"]["24h"],
            "verdict": report["verdict"],
            "reports": paths,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "dual-paper-backtest":
        print(json.dumps(run_account_backtests(config, db, args.quote, args.hold_hours), indent=2))
        return 0

    if args.command == "dual-paper-reset":
        acct = dual_paper.reset_account(args.account, args.confirm)
        print(json.dumps({"reset": acct.account_id, "cash_eur": acct.cash_eur}, indent=2))
        return 0

    if args.command == "research-collect":
        print(json.dumps(ResearchService(config, db).collect_once(), indent=2))
        return 0

    if args.command == "research-daemon":
        interval = args.interval or config.research.interval_seconds
        print(f"Research collector running every {interval}s (Ctrl+C to stop). It never trades.")
        try:
            def analyze() -> None:
                if not runner_alive(config):  # the runner does this itself
                    dual_paper.gather_intelligence(skip_news_fetch=True)

            ResearchService(config, db).run_loop(interval, max_passes=args.max_passes, after_pass=analyze if args.analyze else None)
        except RuntimeError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
        except KeyboardInterrupt:
            print("Research collector stopped.")
        return 0

    if args.command == "research-pipeline":
        print(json.dumps(pipeline_status(config, db), indent=2))
        return 0

    if args.command == "research-analyze":
        if runner_alive(config):
            print(json.dumps({"skipped": "The paper runner is alive and analyses events itself."}))
            return 0
        if args.max is not None:
            config.dual_paper.macro_engine.max_new_analyses_per_cycle = max(1, args.max)
        intel = dual_paper.gather_intelligence(skip_news_fetch=True)
        print(json.dumps({
            "analysed": [{"event": a["event_headline"], "ai_available": a["ai_available"]} for a in intel["analyses"]],
            "decisions": [{"decision": t["committee_decision"], "status": t["status"], "why": t["validation_errors"]} for t in intel["theses"]],
            "pipeline": pipeline_status(config, db),
        }, indent=2))
        return 0

    if args.command == "research-status":
        print(json.dumps(research_status(config, db), indent=2))
        return 0

    if args.command == "research-sources":
        print(json.dumps(source_health(config, db), indent=2))
        return 0

    if args.command == "expectations-import":
        rows = ExpectationStore(db).import_file(Path(args.file))
        print(json.dumps([{"release_id": o.release_id, "quality_status": o.quality_status} for o in rows], indent=2))
        return 0

    if args.command == "expectations-list":
        print(json.dumps([o.model_dump() for o in db.list_expectations()], indent=2))
        return 0

    if args.command == "observations-import":
        print(json.dumps([o.model_dump() for o in import_observations(db, Path(args.file))], indent=2))
        return 0

    if args.command == "observations-list":
        print(json.dumps(current_observations(db), indent=2))
        return 0

    if args.command == "market-universe":
        print(json.dumps(Universe(config, db).report(), indent=2))
        return 0

    if args.command == "universe-verify":
        pending = Universe(config, db).pending_verification()
        if not pending:
            print(json.dumps({"queued": None, "reason": "Every pair has a recent observation."}, indent=2))
            return 0
        job = adapter.queue_multi_pair_scan(pending)
        print(json.dumps({"queued": job.id, "pairs": pending, "next": "The Antigravity worker must run this job."}, indent=2))
        return 0

    if args.command in ("universe-approve", "universe-disable"):
        universe = Universe(config, db)
        try:
            row = universe.approve(args.pair) if args.command == "universe-approve" else universe.disable(args.pair)
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}, indent=2))
            return 1
        print(json.dumps(row, indent=2))
        return 0

    if args.command == "x-status":
        print(json.dumps(XConnector(config, db).status(), indent=2))
        return 0

    if args.command == "export-dashboard-pages":
        from revolut_x_trader.dashboard.exporter import export_static_dashboard

        print(json.dumps(export_static_dashboard(config, out_dir=args.out_dir), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
