import json
import logging
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from revolut_x_trader.models import (
    AssetBalance,
    BrowserJob,
    Candle,
    CycleAuditRecord,
    EventAnalysis,
    EvaluationReport,
    FxRate,
    InvestmentThesis,
    MarketExpectationObservation,
    MarketObservation,
    MarketSnapshot,
    NewsEvent,
    NewsItem,
    OrderRecord,
    OrderTransitionRecord,
    PaperAccountOrder,
    PaperAccountPosition,
    PaperAccountRecord,
    PaperAccountTrade,
    PaperDecisionRecord,
    PaperEquityPoint,
    PaperSessionRecord,
    PortfolioState,
    Position,
    ReconciliationReport,
    SessionStateTransition,
    SupervisorProcessRecord,
    TradeProposal,
    TradeRecord,
    WorkerHeartbeat,
    utc_now_iso,
)
from revolut_x_trader.storage.order_repair import SEEDED_PAPER_CASH_USD, repair_paper_orders

logger = logging.getLogger("revolut_x_trader.storage")

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS system_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    level TEXT NOT NULL,
    category TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS news_events (
    id TEXT PRIMARY KEY,
    cluster_key TEXT UNIQUE NOT NULL,
    headline TEXT NOT NULL,
    what_happened TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    published_at TEXT,
    detected_at TEXT NOT NULL,
    confirmed INTEGER NOT NULL,
    corroborating_sources_json TEXT NOT NULL,
    independent_origins_json TEXT NOT NULL DEFAULT '[]',
    source_urls_json TEXT NOT NULL,
    highest_tier TEXT NOT NULL,
    categories_json TEXT NOT NULL,
    affected_assets_json TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    expected_impact TEXT NOT NULL,
    impact_score REAL NOT NULL,
    confidence REAL NOT NULL,
    already_reacted INTEGER NOT NULL,
    reaction_note TEXT NOT NULL,
    reaction_in_atrs REAL,
    opportunity_summary TEXT NOT NULL,
    ai_model_used TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS news_source_health (
    source_name TEXT PRIMARY KEY,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    last_status TEXT,
    last_error TEXT,
    cooldown_until TEXT,
    last_success_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_analysis_cache (
    cache_key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS market_snapshots (
    id TEXT PRIMARY KEY,
    pair TEXT NOT NULL,
    source TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    last_price REAL NOT NULL,
    index_price REAL,
    change_24h_pct REAL,
    high_24h REAL,
    low_24h REAL,
    best_bid REAL,
    best_ask REAL,
    spread_pct REAL,
    bid_depth_pct REAL,
    ask_depth_pct REAL,
    asks_json TEXT NOT NULL,
    bids_json TEXT NOT NULL,
    available_quote_balance REAL,
    available_base_balance REAL,
    authenticated INTEGER NOT NULL,
    raw_url TEXT NOT NULL,
    ui_drift_detected INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mkt_pair_ts ON market_snapshots(pair, timestamp DESC);

CREATE TABLE IF NOT EXISTS research_items (
    fingerprint TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    published_at TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_research_items_pub ON research_items(published_at DESC);

CREATE TABLE IF NOT EXISTS research_dossiers (
    event_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (event_id, revision, content_hash)
);

CREATE TABLE IF NOT EXISTS social_posts (
    post_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS market_observations (
    metric TEXT NOT NULL,
    asset TEXT NOT NULL DEFAULT '',
    observed_at TEXT NOT NULL,
    source TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (metric, asset, observed_at, source)
);

CREATE TABLE IF NOT EXISTS asset_universe (
    pair TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS position_monitoring (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    pair TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_monitoring_account ON position_monitoring(account_id, pair, id DESC);

CREATE TABLE IF NOT EXISTS market_expectations (
    release_id TEXT PRIMARY KEY,
    published_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candles (
    pair TEXT NOT NULL,
    interval_minutes INTEGER NOT NULL,
    timestamp INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (pair, interval_minutes, timestamp)
);

CREATE TABLE IF NOT EXISTS trading_signals (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    pair TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    entry_price REAL NOT NULL,
    trade_size_quote REAL NOT NULL,
    trade_size_base REAL NOT NULL,
    expected_target REAL NOT NULL,
    stop_loss REAL NOT NULL,
    expected_fees REAL NOT NULL,
    expected_risk_reward REAL NOT NULL,
    supporting_news_json TEXT NOT NULL,
    supporting_news_ids_json TEXT NOT NULL,
    technical_confirmation TEXT NOT NULL,
    reason TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    invalidation_conditions_json TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    status TEXT NOT NULL,
    rejection_reasons_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sig_ts ON trading_signals(timestamp DESC);

CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    pair TEXT NOT NULL,
    predicted_direction TEXT NOT NULL,
    reference_price REAL NOT NULL,
    horizon_hours INTEGER NOT NULL,
    confidence REAL NOT NULL,
    basis_summary TEXT NOT NULL,
    actual_price REAL,
    actual_return_pct REAL,
    outcome TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT NOT NULL,
    evaluated_at TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    proposal_id TEXT,
    idempotency_key TEXT NOT NULL,
    mode TEXT NOT NULL,
    pair TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    requested_price REAL NOT NULL,
    requested_base_qty REAL NOT NULL,
    requested_quote_amount REAL NOT NULL,
    executed_price REAL,
    executed_base_qty REAL,
    filled_quote_amount REAL NOT NULL DEFAULT 0.0,
    remaining_base_qty REAL,
    fees_quote REAL NOT NULL,
    slippage_pct REAL NOT NULL,
    status TEXT NOT NULL,
    lifecycle_state TEXT NOT NULL DEFAULT 'PROPOSED',
    preview_job_id TEXT,
    submit_job_id TEXT,
    reconcile_job_id TEXT,
    exchange_order_ref TEXT,
    is_simulated INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_idem ON orders(idempotency_key, created_at DESC);

CREATE TABLE IF NOT EXISTS order_state_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    proposal_id TEXT,
    from_state TEXT,
    to_state TEXT NOT NULL,
    browser_job_id TEXT,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_order_trans_order ON order_state_transitions(order_id, id ASC);

CREATE TABLE IF NOT EXISTS reconciliation_reports (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    authenticated INTEGER NOT NULL,
    session_expired INTEGER NOT NULL,
    discrepancies_json TEXT NOT NULL,
    preserved_previous_snapshot INTEGER NOT NULL,
    live_suspended INTEGER NOT NULL,
    balances_count INTEGER NOT NULL DEFAULT 0,
    open_orders_count INTEGER NOT NULL DEFAULT 0,
    history_count INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS distributed_locks (
    lock_name TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    pair TEXT NOT NULL,
    mode TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity_base REAL NOT NULL,
    avg_entry_price REAL NOT NULL,
    current_price REAL NOT NULL,
    unrealized_pnl_quote REAL NOT NULL,
    stop_loss REAL,
    take_profit REAL,
    opened_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (pair, mode)
);

CREATE TABLE IF NOT EXISTS trades (
    id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    proposal_id TEXT,
    mode TEXT NOT NULL,
    pair TEXT NOT NULL,
    side TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL,
    quantity_base REAL NOT NULL,
    notional_quote REAL NOT NULL,
    fees_quote REAL NOT NULL,
    pnl_quote REAL NOT NULL,
    pnl_pct REAL NOT NULL,
    status TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    reason TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    evaluation_notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_trades_opened ON trades(opened_at DESC);

CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    source TEXT NOT NULL,
    authenticated INTEGER NOT NULL,
    cash_quote_usd REAL NOT NULL,
    total_equity_usd REAL NOT NULL,
    total_exposure_usd REAL NOT NULL,
    realized_pnl_today_usd REAL NOT NULL,
    balances_json TEXT NOT NULL,
    detailed_balances_json TEXT NOT NULL DEFAULT '[]',
    positions_json TEXT NOT NULL,
    open_orders_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS strategy_versions (
    version TEXT PRIMARY KEY,
    params_json TEXT NOT NULL,
    status TEXT NOT NULL,
    test_summary_json TEXT,
    created_at TEXT NOT NULL,
    activated_at TEXT
);

CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    subject_type TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    lesson TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS browser_jobs (
    id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    pair TEXT,
    proposal_id TEXT,
    order_id TEXT,
    payload_json TEXT NOT NULL,
    script_path TEXT NOT NULL,
    status TEXT NOT NULL,
    result_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS http_cache (
    url TEXT PRIMARY KEY,
    etag TEXT,
    last_modified TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fx_rates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pair TEXT NOT NULL,
    rate REAL NOT NULL,
    bid REAL,
    ask REAL,
    source TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    available INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_fx_pair_ts ON fx_rates(pair, fetched_at DESC);

CREATE TABLE IF NOT EXISTS paper_sessions (
    id TEXT PRIMARY KEY,
    strategy_name TEXT NOT NULL,
    accounts_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ends_at TEXT NOT NULL,
    status TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS paper_accounts (
    account_id TEXT PRIMARY KEY,
    label TEXT NOT NULL DEFAULT '',
    session_id TEXT,
    strategy_name TEXT NOT NULL,
    base_currency TEXT NOT NULL DEFAULT 'EUR',
    starting_capital_eur REAL NOT NULL,
    cash_eur REAL NOT NULL,
    peak_equity_eur REAL NOT NULL,
    max_drawdown_pct REAL NOT NULL DEFAULT 0.0,
    total_fees_eur REAL NOT NULL DEFAULT 0.0,
    total_fx_costs_eur REAL NOT NULL DEFAULT 0.0,
    realized_pnl_eur REAL NOT NULL DEFAULT 0.0,
    crypto_pnl_eur REAL NOT NULL DEFAULT 0.0,
    fx_pnl_eur REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_account_positions (
    account_id TEXT NOT NULL,
    pair TEXT NOT NULL,
    quote_currency TEXT NOT NULL DEFAULT 'EUR',
    quantity_base REAL NOT NULL,
    avg_entry_price_quote REAL NOT NULL,
    avg_entry_price_eur REAL NOT NULL,
    entry_eur_usd_rate REAL NOT NULL DEFAULT 1.0,
    current_price_quote REAL NOT NULL,
    current_price_eur REAL NOT NULL,
    unrealized_pnl_eur REAL NOT NULL DEFAULT 0.0,
    unrealized_crypto_pnl_eur REAL NOT NULL DEFAULT 0.0,
    unrealized_fx_pnl_eur REAL NOT NULL DEFAULT 0.0,
    cost_basis_eur REAL NOT NULL DEFAULT 0.0,
    stop_loss_quote REAL,
    take_profit_quote REAL,
    opened_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (account_id, pair)
);

CREATE TABLE IF NOT EXISTS paper_account_orders (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    session_id TEXT,
    signal_id TEXT,
    idempotency_key TEXT UNIQUE NOT NULL,
    strategy_name TEXT NOT NULL,
    pair TEXT NOT NULL,
    quote_currency TEXT NOT NULL DEFAULT 'EUR',
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    requested_qty_base REAL NOT NULL,
    executed_qty_base REAL NOT NULL DEFAULT 0.0,
    price_quote REAL NOT NULL,
    price_eur REAL NOT NULL,
    fx_rate_used REAL NOT NULL DEFAULT 1.0,
    fx_source TEXT NOT NULL DEFAULT 'native_eur',
    notional_eur REAL NOT NULL DEFAULT 0.0,
    fee_eur REAL NOT NULL DEFAULT 0.0,
    fx_cost_eur REAL NOT NULL DEFAULT 0.0,
    slippage_bps REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pord_acct ON paper_account_orders(account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS paper_account_trades (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    signal_id TEXT,
    strategy_name TEXT NOT NULL,
    pair TEXT NOT NULL,
    quote_currency TEXT NOT NULL DEFAULT 'EUR',
    side TEXT NOT NULL,
    quantity_base REAL NOT NULL,
    entry_price_quote REAL NOT NULL,
    exit_price_quote REAL,
    entry_price_eur REAL NOT NULL,
    exit_price_eur REAL,
    entry_fx_rate REAL NOT NULL DEFAULT 1.0,
    exit_fx_rate REAL,
    fx_source TEXT NOT NULL DEFAULT 'native_eur',
    notional_eur REAL NOT NULL DEFAULT 0.0,
    fee_eur REAL NOT NULL DEFAULT 0.0,
    fx_cost_eur REAL NOT NULL DEFAULT 0.0,
    total_pnl_eur REAL NOT NULL DEFAULT 0.0,
    crypto_pnl_eur REAL NOT NULL DEFAULT 0.0,
    fx_pnl_eur REAL NOT NULL DEFAULT 0.0,
    pnl_pct REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    reason TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_ptrd_acct ON paper_account_trades(account_id, opened_at DESC);

CREATE TABLE IF NOT EXISTS paper_account_decisions (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    session_id TEXT,
    signal_id TEXT,
    strategy_name TEXT NOT NULL,
    pair TEXT NOT NULL,
    side TEXT NOT NULL DEFAULT 'NONE',
    decision TEXT NOT NULL,
    intended_allocation_eur REAL NOT NULL DEFAULT 0.0,
    executable_allocation_eur REAL NOT NULL DEFAULT 0.0,
    estimated_fee_eur REAL NOT NULL DEFAULT 0.0,
    estimated_round_trip_cost_eur REAL NOT NULL DEFAULT 0.0,
    remaining_cash_eur REAL NOT NULL DEFAULT 0.0,
    risk_eur REAL NOT NULL DEFAULT 0.0,
    fx_rate_used REAL,
    fx_source TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pdec_acct ON paper_account_decisions(account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS paper_equity_curve (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    session_id TEXT,
    timestamp TEXT NOT NULL,
    equity_eur REAL NOT NULL,
    cash_eur REAL NOT NULL,
    invested_eur REAL NOT NULL,
    realized_pnl_eur REAL NOT NULL,
    unrealized_pnl_eur REAL NOT NULL,
    drawdown_pct REAL NOT NULL,
    fx_available INTEGER NOT NULL DEFAULT 1,
    fx_rate_used REAL
);
CREATE INDEX IF NOT EXISTS idx_peq_acct ON paper_equity_curve(account_id, id ASC);

CREATE TABLE IF NOT EXISTS worker_heartbeats (
    worker_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    last_heartbeat_at TEXT NOT NULL,
    last_successful_scan_at TEXT,
    last_browser_interaction_at TEXT,
    current_job_id TEXT,
    job_started_at TEXT,
    last_error TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    restart_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_state_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    from_status TEXT NOT NULL,
    to_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    worker_id TEXT,
    job_id TEXT,
    process_id INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sess_trans ON session_state_transitions(session_id, id DESC);

CREATE TABLE IF NOT EXISTS paper_cycle_audits (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    cycle_number INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pcyc_sess ON paper_cycle_audits(session_id, cycle_number DESC);

CREATE TABLE IF NOT EXISTS supervisor_processes (
    name TEXT PRIMARY KEY,
    pid INTEGER,
    status TEXT NOT NULL,
    last_checked_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
"""

_IN_FLIGHT_STATES = (
    "PROPOSED",
    "RISK_APPROVED",
    "PREVIEW_PENDING",
    "PREVIEW_VALIDATED",
    "SUBMISSION_PENDING",
    "SUBMITTED",
    "OPEN",
    "PARTIALLY_FILLED",
    "TIMEOUT_UNRECONCILED",
)


def _row_to_order(r: sqlite3.Row) -> OrderRecord:
    d = dict(r)
    d["is_simulated"] = bool(d.get("is_simulated", 0))
    return OrderRecord(**d)


class Database:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_schema()

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        # WAL + NORMAL: commits survive a process crash without an fsync each. Only a power
        # cut can lose the last transactions, never corrupt the file.
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def connect(self) -> sqlite3.Connection:
        """This thread's connection. Reused because closing the last connection checkpoints the
        WAL, which costs seconds per write on slow disks. `with` commits but does not close."""
        conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open()
            self._local.conn = conn
        return conn

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _init_schema(self) -> None:
        # A throwaway connection: the schema script sets pragmas that must not leak into queries.
        with closing(self._open()) as conn, conn:
            conn.executescript(SCHEMA_SQL)
            # Idempotent column migrations for pre-Phase-2 databases
            self._ensure_column(conn, "orders", "filled_quote_amount", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "orders", "remaining_base_qty", "REAL")
            self._ensure_column(conn, "orders", "lifecycle_state", "TEXT NOT NULL DEFAULT 'PROPOSED'")
            self._ensure_column(conn, "orders", "preview_job_id", "TEXT")
            self._ensure_column(conn, "orders", "submit_job_id", "TEXT")
            self._ensure_column(conn, "orders", "reconcile_job_id", "TEXT")
            self._ensure_column(conn, "orders", "is_simulated", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "market_snapshots", "job_id", "TEXT")
            self._ensure_column(conn, "browser_jobs", "proposal_id", "TEXT")
            self._ensure_column(conn, "browser_jobs", "order_id", "TEXT")
            self._ensure_column(conn, "browser_jobs", "expires_at", "TEXT")
            self._ensure_column(conn, "browser_jobs", "claimed_at", "TEXT")
            self._ensure_column(conn, "browser_jobs", "history_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "portfolio_snapshots", "detailed_balances_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "news_events", "published_at", "TEXT")
            self._ensure_column(conn, "news_events", "independent_origins_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "news_events", "reaction_in_atrs", "REAL")
            self._ensure_column(conn, "news_events", "actual_event_at", "TEXT")
            self._ensure_column(conn, "news_events", "lifecycle_state", "TEXT NOT NULL DEFAULT 'DETECTED'")
            self._ensure_column(conn, "news_events", "revision", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "news_events", "retracted", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "news_events", "conflicting_reports_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "news_events", "source_reliability", "REAL NOT NULL DEFAULT 0.8")
            self._ensure_column(conn, "news_events", "revised_at", "TEXT")
            self._ensure_column(conn, "news_events", "timestamp_estimated", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "paper_equity_curve", "prices_fresh", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "paper_account_positions", "entry_fee_eur", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "paper_account_positions", "entry_fx_cost_eur", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "paper_account_positions", "event_id", "TEXT")
            self._ensure_column(conn, "paper_account_positions", "thesis_id", "TEXT")
            self._ensure_column(conn, "paper_account_positions", "thesis_expires_at", "TEXT")
            self._ensure_column(conn, "paper_account_positions", "correlated_event_cluster", "TEXT")
            self._ensure_column(conn, "paper_account_orders", "event_id", "TEXT")
            self._ensure_column(conn, "paper_account_orders", "thesis_id", "TEXT")
            self._ensure_column(conn, "paper_account_trades", "event_id", "TEXT")
            self._ensure_column(conn, "paper_account_trades", "thesis_id", "TEXT")
            self._ensure_column(conn, "paper_account_decisions", "event_id", "TEXT")
            self._ensure_column(conn, "paper_account_decisions", "thesis_id", "TEXT")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS event_analyses (
                    id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    ai_available INTEGER NOT NULL DEFAULT 0,
                    model_used TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evan_event ON event_analyses(event_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS investment_theses (
                    id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    analysis_id TEXT NOT NULL,
                    pair TEXT,
                    committee_decision TEXT NOT NULL,
                    status TEXT NOT NULL,
                    net_expected_value_pct REAL NOT NULL DEFAULT 0.0,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_thesis_event ON investment_theses(event_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS event_lifecycle_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evlife_event ON event_lifecycle_history(event_id, id ASC);
                """
            )

            repaired = repair_paper_orders(conn)
            if repaired:
                logger.warning("Filled in missing columns of %d old paper order(s); originals are in data_repairs", len(repaired))

            # Enforce persistent unique idempotency keys on orders table
            try:
                conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_unique_idem ON orders(idempotency_key)")
            except sqlite3.IntegrityError:
                # Existing legacy duplicate rows: keep index creation safe without crashing startup
                pass

            now = utc_now_iso()
            defaults = {
                "emergency_stop": "false",
                "emergency_stop_reason": "",
                "ui_drift_detected": "false",
                "ui_drift_details": "{}",
                "browser_authenticated": "false",
                "browser_session_expired": "false",
                "browser_last_seen": "",
                "browser_last_url": "",
                "reconciliation_status": "NEVER_SYNCED",
                "reconciliation_last_at": "",
                "live_suspended": "false",
                "live_suspended_reason": "",
                "ai_calls_local": "0",
                "ai_calls_skipped_cache": "0",
                "ollama_status": "UNKNOWN",
                "paper_cash_usd": str(SEEDED_PAPER_CASH_USD),
            }
            for k, v in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO system_state(key, value, updated_at) VALUES (?, ?, ?)",
                    (k, v, now),
                )
            conn.execute(
                """
                INSERT OR IGNORE INTO strategy_versions(version, params_json, status, test_summary_json, created_at, activated_at)
                VALUES (?, ?, 'ACTIVE', ?, ?, ?)
                """,
                (
                    "v1.0.0",
                    json.dumps(
                        {
                            "min_confidence_to_propose": 0.58,
                            "min_risk_reward_ratio": 1.6,
                            "stop_loss_atr_multiplier": 1.5,
                            "take_profit_atr_multiplier": 2.8,
                            "rsi_oversold": 35.0,
                            "rsi_overbought": 68.0,
                        }
                    ),
                    json.dumps({"note": "Initial baseline strategy"}),
                    now,
                    now,
                ),
            )
            conn.commit()

    # --- Distributed cycle lock (prevents simultaneous CLI & dashboard cycles) ---
    def acquire_lock(self, lock_name: str, owner_id: str, ttl_seconds: int = 120) -> bool:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=ttl_seconds)
        conn = self._open()
        try:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT owner_id, expires_at FROM distributed_locks WHERE lock_name = ?",
                (lock_name,),
            ).fetchone()
            if row:
                try:
                    exp_dt = datetime.fromisoformat(row["expires_at"].replace("Z", "+00:00"))
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                except Exception:
                    exp_dt = now - timedelta(seconds=1)
                if exp_dt > now and row["owner_id"] != owner_id:
                    conn.execute("ROLLBACK")
                    return False
            conn.execute(
                """
                INSERT INTO distributed_locks(lock_name, owner_id, acquired_at, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(lock_name) DO UPDATE SET
                    owner_id=excluded.owner_id,
                    acquired_at=excluded.acquired_at,
                    expires_at=excluded.expires_at
                """,
                (lock_name, owner_id, now.isoformat(), expires.isoformat()),
            )
            conn.execute("COMMIT")
            return True
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            return False
        finally:
            conn.close()

    def release_lock(self, lock_name: str, owner_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM distributed_locks WHERE lock_name = ? AND owner_id = ?",
                (lock_name, owner_id),
            )
            conn.commit()

    # --- System state & events ---
    def get_state(self, key: str, default: str = "") -> str:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM system_state WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO system_state(key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, value, utc_now_iso()),
            )
            conn.commit()

    def increment_state_int(self, key: str, delta: int = 1) -> int:
        conn = self._open()
        try:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT value FROM system_state WHERE key = ?", (key,)).fetchone()
            current = int((row["value"] if row else "0") or "0")
            updated = current + delta
            conn.execute(
                """
                INSERT INTO system_state(key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, str(updated), utc_now_iso()),
            )
            conn.execute("COMMIT")
            return updated
        finally:
            conn.close()

    def get_all_state(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM system_state").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def log_event(self, category: str, message: str, level: str = "INFO", payload: Optional[dict[str, Any]] = None) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO system_events(level, category, message, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (level, category, message, json.dumps(payload or {}, ensure_ascii=False), utc_now_iso()),
            )
            conn.commit()

    def list_events(self, limit: int = 50, category: Optional[str] = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM system_events"
        params: list[Any] = []
        if category:
            sql += " WHERE category = ?"
            params.append(category)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [
                {
                    "id": r["id"],
                    "level": r["level"],
                    "category": r["category"],
                    "message": r["message"],
                    "payload": json.loads(r["payload_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    # --- HTTP cache ---
    def get_http_cache(self, url: str) -> tuple[Optional[str], Optional[str]]:
        with self.connect() as conn:
            row = conn.execute("SELECT etag, last_modified FROM http_cache WHERE url = ?", (url,)).fetchone()
            return (row["etag"], row["last_modified"]) if row else (None, None)

    def set_http_cache(self, url: str, etag: Optional[str], last_modified: Optional[str]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO http_cache(url, etag, last_modified, updated_at) VALUES (?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET etag=excluded.etag, last_modified=excluded.last_modified, updated_at=excluded.updated_at
                """,
                (url, etag, last_modified, utc_now_iso()),
            )
            conn.commit()

    # --- News source health & AI cache ---
    def get_news_source_health(self, source_name: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM news_source_health WHERE source_name = ?", (source_name,)).fetchone()
            return dict(r) if r else None

    def upsert_news_source_health(
        self,
        source_name: str,
        consecutive_failures: int,
        last_status: str,
        last_error: Optional[str] = None,
        cooldown_until: Optional[str] = None,
        last_success_at: Optional[str] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO news_source_health(
                    source_name, consecutive_failures, last_status, last_error, cooldown_until, last_success_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_name) DO UPDATE SET
                    consecutive_failures=excluded.consecutive_failures,
                    last_status=excluded.last_status,
                    last_error=excluded.last_error,
                    cooldown_until=excluded.cooldown_until,
                    last_success_at=COALESCE(excluded.last_success_at, news_source_health.last_success_at),
                    updated_at=excluded.updated_at
                """,
                (source_name, consecutive_failures, last_status, last_error, cooldown_until, last_success_at, utc_now_iso()),
            )
            conn.commit()

    def list_news_source_health(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM news_source_health ORDER BY source_name ASC").fetchall()
            return [dict(r) for r in rows]

    def get_ai_cache(self, cache_key: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            r = conn.execute("SELECT model, response_json, created_at FROM ai_analysis_cache WHERE cache_key = ?", (cache_key,)).fetchone()
            if not r:
                return None
            return {
                "model": r["model"],
                "response": json.loads(r["response_json"]),
                "created_at": r["created_at"],
            }

    def set_ai_cache(self, cache_key: str, model: str, response: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ai_analysis_cache(cache_key, model, response_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, model, json.dumps(response, ensure_ascii=False), utc_now_iso()),
            )
            conn.commit()

    # --- News ---
    def upsert_news_event(self, ev: NewsEvent) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO news_events(
                    id, cluster_key, headline, what_happened, occurred_at, actual_event_at,
                    published_at, detected_at, lifecycle_state, revision, retracted,
                    conflicting_reports_json, confirmed, corroborating_sources_json,
                    independent_origins_json, source_urls_json, highest_tier, source_reliability,
                    categories_json, affected_assets_json, sentiment, expected_impact,
                    impact_score, confidence, already_reacted, reaction_note, reaction_in_atrs,
                    opportunity_summary, ai_model_used, revised_at, timestamp_estimated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cluster_key) DO UPDATE SET
                    headline=excluded.headline,
                    what_happened=excluded.what_happened,
                    actual_event_at=COALESCE(excluded.actual_event_at, news_events.actual_event_at),
                    published_at=excluded.published_at,
                    lifecycle_state=excluded.lifecycle_state,
                    revision=excluded.revision,
                    retracted=excluded.retracted,
                    conflicting_reports_json=excluded.conflicting_reports_json,
                    confirmed=excluded.confirmed,
                    corroborating_sources_json=excluded.corroborating_sources_json,
                    independent_origins_json=excluded.independent_origins_json,
                    source_urls_json=excluded.source_urls_json,
                    highest_tier=excluded.highest_tier,
                    source_reliability=excluded.source_reliability,
                    categories_json=excluded.categories_json,
                    affected_assets_json=excluded.affected_assets_json,
                    sentiment=excluded.sentiment,
                    expected_impact=excluded.expected_impact,
                    impact_score=excluded.impact_score,
                    confidence=excluded.confidence,
                    already_reacted=excluded.already_reacted,
                    reaction_note=excluded.reaction_note,
                    reaction_in_atrs=excluded.reaction_in_atrs,
                    opportunity_summary=excluded.opportunity_summary,
                    ai_model_used=excluded.ai_model_used,
                    revised_at=excluded.revised_at,
                    timestamp_estimated=excluded.timestamp_estimated
                """,
                (
                    ev.id,
                    ev.cluster_key,
                    ev.headline,
                    ev.what_happened,
                    ev.occurred_at,
                    ev.actual_event_at,
                    ev.published_at,
                    ev.detected_at,
                    ev.lifecycle_state,
                    ev.revision,
                    int(ev.retracted),
                    json.dumps(ev.conflicting_reports, ensure_ascii=False),
                    int(ev.confirmed),
                    json.dumps(ev.corroborating_sources, ensure_ascii=False),
                    json.dumps(ev.independent_origins, ensure_ascii=False),
                    json.dumps(ev.source_urls, ensure_ascii=False),
                    ev.highest_tier,
                    ev.source_reliability,
                    json.dumps(ev.categories),
                    json.dumps(ev.affected_assets),
                    ev.sentiment,
                    ev.expected_impact,
                    ev.impact_score,
                    ev.confidence,
                    int(ev.already_reacted),
                    ev.reaction_note,
                    ev.reaction_in_atrs,
                    ev.opportunity_summary,
                    ev.ai_model_used,
                    ev.revised_at,
                    int(ev.timestamp_estimated),
                ),
            )
            conn.commit()

    def list_news_events(self, limit: int = 50, confirmed_only: bool = False) -> list[NewsEvent]:
        sql = "SELECT * FROM news_events"
        params: list[Any] = []
        if confirmed_only:
            sql += " WHERE confirmed = 1"
        sql += " ORDER BY abs(impact_score) DESC, occurred_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return self._rows_to_news_events(rows)

    def get_news_event(self, event_id: str) -> Optional[NewsEvent]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM news_events WHERE id = ?", (event_id,)).fetchall()
        found = self._rows_to_news_events(rows)
        return found[0] if found else None

    def list_recent_news_events(self, since_iso: str, limit: int = 400) -> list[NewsEvent]:
        """Newest first, filtered on publication time (not on keyword impact score)."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM news_events WHERE COALESCE(published_at, occurred_at) >= ? "
                "ORDER BY COALESCE(published_at, occurred_at) DESC LIMIT ?",
                (since_iso, limit),
            ).fetchall()
        return self._rows_to_news_events(rows)

    @staticmethod
    def _rows_to_news_events(rows: list[sqlite3.Row]) -> list[NewsEvent]:
        return [
            NewsEvent(
                id=r["id"],
                cluster_key=r["cluster_key"],
                headline=r["headline"],
                what_happened=r["what_happened"],
                occurred_at=r["occurred_at"],
                actual_event_at=r["actual_event_at"] if "actual_event_at" in r.keys() else None,
                published_at=r["published_at"] if "published_at" in r.keys() else None,
                detected_at=r["detected_at"],
                lifecycle_state=r["lifecycle_state"] if "lifecycle_state" in r.keys() else "DETECTED",
                revision=int(r["revision"] or 1) if "revision" in r.keys() else 1,
                retracted=bool(r["retracted"]) if "retracted" in r.keys() else False,
                conflicting_reports=json.loads(r["conflicting_reports_json"] or "[]") if "conflicting_reports_json" in r.keys() else [],
                confirmed=bool(r["confirmed"]),
                corroborating_sources=json.loads(r["corroborating_sources_json"]),
                independent_origins=json.loads(r["independent_origins_json"] or "[]") if "independent_origins_json" in r.keys() else [],
                source_urls=json.loads(r["source_urls_json"]),
                highest_tier=r["highest_tier"],
                source_reliability=float(r["source_reliability"] if "source_reliability" in r.keys() and r["source_reliability"] is not None else 0.8),
                categories=json.loads(r["categories_json"]),
                affected_assets=json.loads(r["affected_assets_json"]),
                sentiment=r["sentiment"],
                expected_impact=r["expected_impact"],
                impact_score=r["impact_score"],
                confidence=r["confidence"],
                already_reacted=bool(r["already_reacted"]),
                reaction_note=r["reaction_note"],
                reaction_in_atrs=r["reaction_in_atrs"] if "reaction_in_atrs" in r.keys() else None,
                opportunity_summary=r["opportunity_summary"],
                ai_model_used=r["ai_model_used"],
                revised_at=r["revised_at"],
                timestamp_estimated=bool(r["timestamp_estimated"]),
            )
            for r in rows
        ]

    # --- Market snapshots & candles ---
    def save_market_snapshot(self, snap: MarketSnapshot) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO market_snapshots(
                    id, pair, source, timestamp, last_price, index_price, change_24h_pct,
                    high_24h, low_24h, best_bid, best_ask, spread_pct, bid_depth_pct, ask_depth_pct,
                    asks_json, bids_json, available_quote_balance, available_base_balance,
                    authenticated, raw_url, ui_drift_detected, job_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.id,
                    snap.pair.upper(),
                    snap.source,
                    snap.timestamp,
                    snap.last_price,
                    snap.index_price,
                    snap.change_24h_pct,
                    snap.high_24h,
                    snap.low_24h,
                    snap.best_bid,
                    snap.best_ask,
                    snap.spread_pct,
                    snap.bid_depth_pct,
                    snap.ask_depth_pct,
                    json.dumps([a.model_dump() for a in snap.asks]),
                    json.dumps([b.model_dump() for b in snap.bids]),
                    snap.available_quote_balance,
                    snap.available_base_balance,
                    int(snap.authenticated),
                    snap.raw_url,
                    int(snap.ui_drift_detected),
                    snap.job_id,
                ),
            )
            conn.commit()

    def get_latest_snapshot(self, pair: str) -> Optional[MarketSnapshot]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT * FROM market_snapshots WHERE pair = ? ORDER BY timestamp DESC LIMIT 1",
                (pair.upper(),),
            ).fetchone()
        if not r:
            return None
        return self._row_to_snapshot(r)

    def get_job_snapshot(self, job_id: str, pair: str) -> Optional[MarketSnapshot]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT * FROM market_snapshots WHERE job_id = ? AND pair = ? ORDER BY timestamp DESC LIMIT 1",
                (job_id, pair.upper()),
            ).fetchone()
        return self._row_to_snapshot(r) if r else None

    @staticmethod
    def _row_to_snapshot(r: sqlite3.Row) -> MarketSnapshot:
        return MarketSnapshot(
            job_id=r["job_id"],
            id=r["id"],
            pair=r["pair"],
            source=r["source"],
            timestamp=r["timestamp"],
            last_price=r["last_price"],
            index_price=r["index_price"],
            change_24h_pct=r["change_24h_pct"],
            high_24h=r["high_24h"],
            low_24h=r["low_24h"],
            best_bid=r["best_bid"],
            best_ask=r["best_ask"],
            spread_pct=r["spread_pct"],
            bid_depth_pct=r["bid_depth_pct"],
            ask_depth_pct=r["ask_depth_pct"],
            asks=json.loads(r["asks_json"]),
            bids=json.loads(r["bids_json"]),
            available_quote_balance=r["available_quote_balance"],
            available_base_balance=r["available_base_balance"],
            authenticated=bool(r["authenticated"]),
            raw_url=r["raw_url"],
            ui_drift_detected=bool(r["ui_drift_detected"]),
        )

    # --- research store --------------------------------------------------------
    def save_research_items(self, rows: list[tuple[NewsItem, str]]) -> int:
        """Insert unseen items in one transaction; the first retrieval is kept. Returns new rows."""
        now = utc_now_iso()
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO research_items(fingerprint, source_name, published_at, retrieved_at, content_hash, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(i.fingerprint, i.source_name, i.published_at, now, digest, i.model_dump_json()) for i, digest in rows],
            )
            return conn.total_changes - before

    def list_research_items(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT retrieved_at, content_hash, payload_json FROM research_items ORDER BY published_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{**json.loads(r["payload_json"]), "retrieved_at": r["retrieved_at"], "content_hash": r["content_hash"]} for r in rows]

    def count_research_items(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM research_items").fetchone()[0])

    def save_dossier(self, event_id: str, revision: int, payload: dict[str, Any], digest: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO research_dossiers(event_id, revision, created_at, content_hash, payload_json) VALUES (?, ?, ?, ?, ?)",
                (event_id, revision, utc_now_iso(), digest, json.dumps(payload, default=str)),
            )

    def get_latest_dossier(self, event_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT payload_json FROM research_dossiers WHERE event_id = ? ORDER BY revision DESC, created_at DESC LIMIT 1",
                (event_id,),
            ).fetchone()
        return json.loads(r["payload_json"]) if r else None

    def count_research_dossiers(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM research_dossiers").fetchone()[0])

    # --- social posts and market observations -------------------------------
    def save_social_posts(self, rows: list[dict[str, Any]]) -> int:
        with self.connect() as conn:
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO social_posts(post_id, created_at, payload_json) VALUES (?, ?, ?)",
                [(r["post_id"], r["created_at"], json.dumps(r)) for r in rows],
            )
            return conn.total_changes - before

    def list_social_posts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT payload_json FROM social_posts ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def count_social_posts(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM social_posts").fetchone()[0])

    def save_market_observation(self, obs: MarketObservation) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO market_observations(metric, asset, observed_at, source, payload_json) VALUES (?, ?, ?, ?, ?)",
                (obs.metric, obs.asset or "", obs.observed_at, obs.source, obs.model_dump_json()),
            )

    def list_market_observations(self, limit: int = 500) -> list[MarketObservation]:
        with self.connect() as conn:
            rows = conn.execute("SELECT payload_json FROM market_observations ORDER BY observed_at DESC LIMIT ?", (limit,)).fetchall()
        return [MarketObservation.model_validate_json(r["payload_json"]) for r in rows]

    # --- position monitoring audit -----------------------------------------
    def save_position_monitoring(self, row: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO position_monitoring(account_id, pair, created_at, payload_json) VALUES (?, ?, ?, ?)",
                (row["account_id"], row["pair"], row["created_at"], json.dumps(row)),
            )

    def list_position_monitoring(self, account_id: str, pair: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        query, args = "SELECT payload_json FROM position_monitoring WHERE account_id = ?", [account_id]
        if pair:
            query, args = query + " AND pair = ?", [*args, pair]
        with self.connect() as conn:
            rows = conn.execute(query + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    # --- asset universe ------------------------------------------------------
    def save_universe_entry(self, row: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO asset_universe(pair, payload_json) VALUES (?, ?)", (row["pair"], json.dumps(row))
            )

    def list_universe(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT payload_json FROM asset_universe ORDER BY pair").fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    # --- recorded market expectations ---------------------------------------
    def save_expectation(self, obs: MarketExpectationObservation) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO market_expectations(release_id, published_at, payload_json) VALUES (?, ?, ?)",
                (obs.release_id, obs.published_at, obs.model_dump_json()),
            )

    def get_expectation(self, release_id: str) -> Optional[MarketExpectationObservation]:
        with self.connect() as conn:
            r = conn.execute("SELECT payload_json FROM market_expectations WHERE release_id = ?", (release_id,)).fetchone()
        return MarketExpectationObservation.model_validate_json(r["payload_json"]) if r else None

    def list_expectations(self, limit: int = 200) -> list[MarketExpectationObservation]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM market_expectations ORDER BY published_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [MarketExpectationObservation.model_validate_json(r["payload_json"]) for r in rows]

    def save_candles(self, candles: list[Candle]) -> None:
        if not candles:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO candles(pair, interval_minutes, timestamp, open, high, low, close, volume, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (c.pair.upper(), c.interval_minutes, c.timestamp, c.open, c.high, c.low, c.close, c.volume, c.source)
                    for c in candles
                ],
            )
            conn.commit()

    def get_candles(self, pair: str, interval_minutes: int = 60, limit: int = 220) -> list[Candle]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM candles WHERE pair = ? AND interval_minutes = ?
                    ORDER BY timestamp DESC LIMIT ?
                ) ORDER BY timestamp ASC
                """,
                (pair.upper(), interval_minutes, limit),
            ).fetchall()
        return [
            Candle(
                pair=r["pair"],
                interval_minutes=r["interval_minutes"],
                timestamp=r["timestamp"],
                open=r["open"],
                high=r["high"],
                low=r["low"],
                close=r["close"],
                volume=r["volume"],
                source=r["source"],
            )
            for r in rows
        ]

    # --- Signals & predictions ---
    def save_signal(self, sig: TradeProposal) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trading_signals(
                    id, timestamp, pair, side, order_type, entry_price, trade_size_quote,
                    trade_size_base, expected_target, stop_loss, expected_fees, expected_risk_reward,
                    supporting_news_json, supporting_news_ids_json, technical_confirmation,
                    reason, confidence_score, invalidation_conditions_json, strategy_version,
                    status, rejection_reasons_json, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sig.id,
                    sig.timestamp,
                    sig.pair.upper(),
                    sig.side,
                    sig.order_type,
                    sig.entry_price,
                    sig.trade_size_quote,
                    sig.trade_size_base,
                    sig.expected_target,
                    sig.stop_loss,
                    sig.expected_fees,
                    sig.expected_risk_reward,
                    json.dumps(sig.supporting_news, ensure_ascii=False),
                    json.dumps(sig.supporting_news_ids),
                    sig.technical_confirmation,
                    sig.reason,
                    sig.confidence_score,
                    json.dumps(sig.invalidation_conditions, ensure_ascii=False),
                    sig.strategy_version,
                    sig.status,
                    json.dumps(sig.rejection_reasons, ensure_ascii=False),
                    sig.idempotency_key,
                ),
            )
            conn.commit()

    def get_signal(self, signal_id: str) -> Optional[TradeProposal]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM trading_signals WHERE id = ?", (signal_id,)).fetchone()
        if not r:
            return None
        return TradeProposal(
            id=r["id"],
            timestamp=r["timestamp"],
            pair=r["pair"],
            side=r["side"],
            order_type=r["order_type"],
            entry_price=r["entry_price"],
            trade_size_quote=r["trade_size_quote"],
            trade_size_base=r["trade_size_base"],
            expected_target=r["expected_target"],
            stop_loss=r["stop_loss"],
            expected_fees=r["expected_fees"],
            expected_risk_reward=r["expected_risk_reward"],
            supporting_news=json.loads(r["supporting_news_json"]),
            supporting_news_ids=json.loads(r["supporting_news_ids_json"]),
            technical_confirmation=r["technical_confirmation"],
            reason=r["reason"],
            confidence_score=r["confidence_score"],
            invalidation_conditions=json.loads(r["invalidation_conditions_json"]),
            strategy_version=r["strategy_version"],
            status=r["status"],
            rejection_reasons=json.loads(r["rejection_reasons_json"]),
            idempotency_key=r["idempotency_key"],
        )

    def list_signals(self, limit: int = 40) -> list[TradeProposal]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM trading_signals ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
        return [
            TradeProposal(
                id=r["id"],
                timestamp=r["timestamp"],
                pair=r["pair"],
                side=r["side"],
                order_type=r["order_type"],
                entry_price=r["entry_price"],
                trade_size_quote=r["trade_size_quote"],
                trade_size_base=r["trade_size_base"],
                expected_target=r["expected_target"],
                stop_loss=r["stop_loss"],
                expected_fees=r["expected_fees"],
                expected_risk_reward=r["expected_risk_reward"],
                supporting_news=json.loads(r["supporting_news_json"]),
                supporting_news_ids=json.loads(r["supporting_news_ids_json"]),
                technical_confirmation=r["technical_confirmation"],
                reason=r["reason"],
                confidence_score=r["confidence_score"],
                invalidation_conditions=json.loads(r["invalidation_conditions_json"]),
                strategy_version=r["strategy_version"],
                status=r["status"],
                rejection_reasons=json.loads(r["rejection_reasons_json"]),
                idempotency_key=r["idempotency_key"],
            )
            for r in rows
        ]

    def save_prediction(
        self,
        pred_id: str,
        pair: str,
        predicted_direction: str,
        reference_price: float,
        horizon_hours: int,
        confidence: float,
        basis_summary: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO predictions(
                    id, pair, predicted_direction, reference_price, horizon_hours, confidence, basis_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pred_id, pair.upper(), predicted_direction, reference_price, horizon_hours, confidence, basis_summary, utc_now_iso()),
            )
            conn.commit()

    def list_pending_predictions(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE outcome = 'PENDING' ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def resolve_prediction(self, pred_id: str, actual_price: float, actual_return_pct: float, outcome: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE predictions SET actual_price = ?, actual_return_pct = ?, outcome = ?, evaluated_at = ?
                WHERE id = ?
                """,
                (actual_price, actual_return_pct, outcome, utc_now_iso(), pred_id),
            )
            conn.commit()

    # --- Orders, transitions & atomic idempotency reservation ---
    def save_order(self, order: OrderRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO orders(
                    id, proposal_id, idempotency_key, mode, pair, side, order_type,
                    requested_price, requested_base_qty, requested_quote_amount,
                    executed_price, executed_base_qty, filled_quote_amount, remaining_base_qty,
                    fees_quote, slippage_pct, status, lifecycle_state,
                    preview_job_id, submit_job_id, reconcile_job_id,
                    exchange_order_ref, is_simulated, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.id,
                    order.proposal_id,
                    order.idempotency_key,
                    order.mode,
                    order.pair.upper(),
                    order.side,
                    order.order_type,
                    order.requested_price,
                    order.requested_base_qty,
                    order.requested_quote_amount,
                    order.executed_price,
                    order.executed_base_qty,
                    order.filled_quote_amount,
                    order.remaining_base_qty,
                    order.fees_quote,
                    order.slippage_pct,
                    order.status,
                    order.lifecycle_state,
                    order.preview_job_id,
                    order.submit_job_id,
                    order.reconcile_job_id,
                    order.exchange_order_ref,
                    int(order.is_simulated or order.mode == "PAPER"),
                    order.error_message,
                    order.created_at,
                    order.updated_at,
                ),
            )
            conn.commit()

    def reserve_order_atomic(self, order: OrderRecord) -> tuple[bool, OrderRecord]:
        """Atomically insert an order guarded by unique idempotency_key inside BEGIN IMMEDIATE."""
        conn = self._open()
        try:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM orders WHERE idempotency_key = ? LIMIT 1",
                (order.idempotency_key,),
            ).fetchone()
            if existing:
                conn.execute("ROLLBACK")
                return False, _row_to_order(existing)
            conn.execute(
                """
                INSERT INTO orders(
                    id, proposal_id, idempotency_key, mode, pair, side, order_type,
                    requested_price, requested_base_qty, requested_quote_amount,
                    executed_price, executed_base_qty, filled_quote_amount, remaining_base_qty,
                    fees_quote, slippage_pct, status, lifecycle_state,
                    preview_job_id, submit_job_id, reconcile_job_id,
                    exchange_order_ref, is_simulated, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.id,
                    order.proposal_id,
                    order.idempotency_key,
                    order.mode,
                    order.pair.upper(),
                    order.side,
                    order.order_type,
                    order.requested_price,
                    order.requested_base_qty,
                    order.requested_quote_amount,
                    order.executed_price,
                    order.executed_base_qty,
                    order.filled_quote_amount,
                    order.remaining_base_qty if order.remaining_base_qty is not None else order.requested_base_qty,
                    order.fees_quote,
                    order.slippage_pct,
                    order.status,
                    order.lifecycle_state,
                    order.preview_job_id,
                    order.submit_job_id,
                    order.reconcile_job_id,
                    order.exchange_order_ref,
                    int(order.is_simulated or order.mode == "PAPER"),
                    order.error_message,
                    order.created_at,
                    order.updated_at,
                ),
            )
            conn.execute("COMMIT")
            return True, order
        except sqlite3.IntegrityError:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            row = conn.execute("SELECT * FROM orders WHERE idempotency_key = ? LIMIT 1", (order.idempotency_key,)).fetchone()
            return False, _row_to_order(row)
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        return _row_to_order(r) if r else None

    def find_order_by_idempotency_key(self, idempotency_key: str) -> Optional[OrderRecord]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT * FROM orders WHERE idempotency_key = ? ORDER BY created_at DESC LIMIT 1",
                (idempotency_key,),
            ).fetchone()
        return _row_to_order(r) if r else None

    def find_recent_order_by_key(self, idempotency_key: str, since_iso: str) -> Optional[OrderRecord]:
        with self.connect() as conn:
            r = conn.execute(
                """
                SELECT * FROM orders
                WHERE idempotency_key = ? AND created_at >= ?
                  AND status NOT IN ('REJECTED', 'CANCELLED', 'BLOCKED')
                ORDER BY created_at DESC LIMIT 1
                """,
                (idempotency_key, since_iso),
            ).fetchone()
        return _row_to_order(r) if r else None

    def list_orders(self, limit: int = 50, mode: Optional[str] = None) -> list[OrderRecord]:
        sql = "SELECT * FROM orders"
        params: list[Any] = []
        if mode:
            sql += " WHERE mode = ?"
            params.append(mode)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_order(r) for r in rows]

    def list_in_flight_orders(self, mode: Optional[str] = None) -> list[OrderRecord]:
        placeholders = ",".join("?" for _ in _IN_FLIGHT_STATES)
        sql = f"SELECT * FROM orders WHERE lifecycle_state IN ({placeholders})"
        params: list[Any] = list(_IN_FLIGHT_STATES)
        if mode:
            sql += " AND mode = ?"
            params.append(mode)
        sql += " ORDER BY created_at ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_order(r) for r in rows]

    def get_reserved_base_for_sell(self, pair: str, mode: str) -> float:
        placeholders = ",".join("?" for _ in _IN_FLIGHT_STATES)
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT COALESCE(SUM(COALESCE(remaining_base_qty, requested_base_qty - COALESCE(executed_base_qty, 0.0))), 0.0) AS reserved
                FROM orders
                WHERE pair = ? AND mode = ? AND side = 'SELL'
                  AND lifecycle_state IN ({placeholders})
                  AND status NOT IN ('REJECTED', 'CANCELLED', 'BLOCKED', 'FILLED')
                """,
                (pair.upper(), mode, *_IN_FLIGHT_STATES),
            ).fetchone()
        return max(0.0, float(row["reserved"] if row else 0.0))

    def get_reserved_quote_for_buy(self, mode: str) -> float:
        placeholders = ",".join("?" for _ in _IN_FLIGHT_STATES)
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT COALESCE(SUM(MAX(0.0, requested_quote_amount - COALESCE(filled_quote_amount, 0.0))), 0.0) AS reserved
                FROM orders
                WHERE mode = ? AND side = 'BUY'
                  AND lifecycle_state IN ({placeholders})
                  AND status NOT IN ('REJECTED', 'CANCELLED', 'BLOCKED', 'FILLED')
                """,
                (mode, *_IN_FLIGHT_STATES),
            ).fetchone()
        return max(0.0, float(row["reserved"] if row else 0.0))

    def list_pending_buy_pairs(self, mode: str) -> set[str]:
        placeholders = ",".join("?" for _ in _IN_FLIGHT_STATES)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT pair FROM orders
                WHERE mode = ? AND side = 'BUY'
                  AND lifecycle_state IN ({placeholders})
                  AND status NOT IN ('REJECTED', 'CANCELLED', 'BLOCKED', 'FILLED')
                """,
                (mode, *_IN_FLIGHT_STATES),
            ).fetchall()
        return {str(r["pair"]).upper() for r in rows}

    def record_order_transition(
        self,
        order_id: str,
        to_state: str,
        from_state: Optional[str] = None,
        proposal_id: Optional[str] = None,
        browser_job_id: Optional[str] = None,
        evidence: Optional[dict[str, Any]] = None,
        reason: str = "",
    ) -> OrderTransitionRecord:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO order_state_transitions(
                    order_id, proposal_id, from_state, to_state, browser_job_id, evidence_json, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (order_id, proposal_id, from_state, to_state, browser_job_id, json.dumps(evidence or {}, ensure_ascii=False), reason, now),
            )
            conn.commit()
            return OrderTransitionRecord(
                id=cur.lastrowid,
                order_id=order_id,
                proposal_id=proposal_id,
                from_state=from_state,
                to_state=to_state,
                browser_job_id=browser_job_id,
                evidence=evidence or {},
                reason=reason,
                created_at=now,
            )

    def list_order_transitions(self, order_id: str) -> list[OrderTransitionRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM order_state_transitions WHERE order_id = ? ORDER BY id ASC",
                (order_id,),
            ).fetchall()
        return [
            OrderTransitionRecord(
                id=r["id"],
                order_id=r["order_id"],
                proposal_id=r["proposal_id"],
                from_state=r["from_state"],
                to_state=r["to_state"],
                browser_job_id=r["browser_job_id"],
                evidence=json.loads(r["evidence_json"] or "{}"),
                reason=r["reason"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # --- Positions, Trades & Portfolio ---
    def upsert_position(self, pos: Position) -> None:
        with self.connect() as conn:
            if abs(pos.quantity_base) <= 1e-12:
                conn.execute("DELETE FROM positions WHERE pair = ? AND mode = ?", (pos.pair.upper(), pos.mode))
            else:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO positions(
                        pair, mode, side, quantity_base, avg_entry_price, current_price,
                        unrealized_pnl_quote, stop_loss, take_profit, opened_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pos.pair.upper(),
                        pos.mode,
                        pos.side,
                        pos.quantity_base,
                        pos.avg_entry_price,
                        pos.current_price,
                        pos.unrealized_pnl_quote,
                        pos.stop_loss,
                        pos.take_profit,
                        pos.opened_at,
                        pos.updated_at,
                    ),
                )
            conn.commit()

    def list_positions(self, mode: Optional[str] = None) -> list[Position]:
        sql = "SELECT * FROM positions"
        params: list[Any] = []
        if mode:
            sql += " WHERE mode = ?"
            params.append(mode)
        sql += " ORDER BY pair ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Position(**dict(r)) for r in rows]

    def save_trade(self, trd: TradeRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trades(
                    id, order_id, proposal_id, mode, pair, side, entry_price, exit_price,
                    quantity_base, notional_quote, fees_quote, pnl_quote, pnl_pct, status,
                    strategy_version, reason, opened_at, closed_at, evaluation_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trd.id,
                    trd.order_id,
                    trd.proposal_id,
                    trd.mode,
                    trd.pair.upper(),
                    trd.side,
                    trd.entry_price,
                    trd.exit_price,
                    trd.quantity_base,
                    trd.notional_quote,
                    trd.fees_quote,
                    trd.pnl_quote,
                    trd.pnl_pct,
                    trd.status,
                    trd.strategy_version,
                    trd.reason,
                    trd.opened_at,
                    trd.closed_at,
                    trd.evaluation_notes,
                ),
            )
            conn.commit()

    def list_trades(self, limit: int = 100, mode: Optional[str] = None) -> list[TradeRecord]:
        sql = "SELECT * FROM trades"
        params: list[Any] = []
        if mode:
            sql += " WHERE mode = ?"
            params.append(mode)
        sql += " ORDER BY opened_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [TradeRecord(**dict(r)) for r in rows]

    def get_realized_pnl_today(self, mode: str, day_prefix: str) -> float:
        """Net realized PnL for UTC day prefix including all closed trade PnL and open-buy fees paid today."""
        with self.connect() as conn:
            closed_row = conn.execute(
                """
                SELECT COALESCE(SUM(pnl_quote), 0.0) AS total
                FROM trades
                WHERE mode = ? AND status = 'CLOSED' AND closed_at LIKE ?
                """,
                (mode, f"{day_prefix}%"),
            ).fetchone()
            buy_fee_row = conn.execute(
                """
                SELECT COALESCE(SUM(fees_quote), 0.0) AS fees
                FROM trades
                WHERE mode = ? AND side = 'BUY' AND opened_at LIKE ?
                """,
                (mode, f"{day_prefix}%"),
            ).fetchone()
        return float((closed_row["total"] if closed_row else 0.0) - (buy_fee_row["fees"] if buy_fee_row else 0.0))

    def get_fees_today_utc(self, mode: str, day_prefix: str) -> float:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(fees_quote), 0.0) AS fees
                FROM orders
                WHERE mode = ? AND created_at LIKE ? AND status IN ('FILLED', 'PARTIALLY_FILLED')
                """,
                (mode, f"{day_prefix}%"),
            ).fetchone()
        return float(row["fees"] if row else 0.0)

    def save_portfolio_snapshot(self, pf: PortfolioState) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_snapshots(
                    mode, source, authenticated, cash_quote_usd, total_equity_usd,
                    total_exposure_usd, realized_pnl_today_usd, balances_json,
                    detailed_balances_json, positions_json, open_orders_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pf.mode,
                    pf.source,
                    int(pf.authenticated),
                    pf.cash_quote_usd,
                    pf.total_equity_usd,
                    pf.total_exposure_usd,
                    pf.realized_pnl_today_usd,
                    json.dumps(pf.balances),
                    json.dumps([b.model_dump() for b in pf.detailed_balances]),
                    json.dumps([p.model_dump() for p in pf.positions]),
                    json.dumps(pf.open_orders),
                    pf.updated_at,
                ),
            )
            conn.commit()

    def get_latest_portfolio(self, mode: Optional[str] = None) -> Optional[PortfolioState]:
        sql = "SELECT * FROM portfolio_snapshots"
        params: list[Any] = []
        if mode:
            sql += " WHERE mode = ?"
            params.append(mode)
        sql += " ORDER BY id DESC LIMIT 1"
        with self.connect() as conn:
            r = conn.execute(sql, params).fetchone()
        if not r:
            return None
        raw_detailed = r["detailed_balances_json"] if "detailed_balances_json" in r.keys() else "[]"
        return PortfolioState(
            mode=r["mode"],
            source=r["source"],
            authenticated=bool(r["authenticated"]),
            cash_quote_usd=r["cash_quote_usd"],
            total_equity_usd=r["total_equity_usd"],
            total_exposure_usd=r["total_exposure_usd"],
            realized_pnl_today_usd=r["realized_pnl_today_usd"],
            balances=json.loads(r["balances_json"]),
            detailed_balances=[AssetBalance(**b) for b in json.loads(raw_detailed or "[]")],
            positions=[Position(**p) for p in json.loads(r["positions_json"])],
            open_orders=json.loads(r["open_orders_json"]),
            updated_at=r["updated_at"],
        )

    # --- Reconciliation reports ---
    def save_reconciliation_report(self, report: ReconciliationReport) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO reconciliation_reports(
                    id, status, authenticated, session_expired, discrepancies_json,
                    preserved_previous_snapshot, live_suspended, balances_count,
                    open_orders_count, history_count, summary, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.id,
                    report.status,
                    int(report.authenticated),
                    int(report.session_expired),
                    json.dumps(report.discrepancies, ensure_ascii=False),
                    int(report.preserved_previous_snapshot),
                    int(report.live_suspended),
                    report.balances_count,
                    report.open_orders_count,
                    report.history_count,
                    report.summary,
                    json.dumps(report.details, ensure_ascii=False),
                    report.created_at,
                ),
            )
            conn.commit()

    def get_latest_reconciliation_report(self) -> Optional[ReconciliationReport]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM reconciliation_reports ORDER BY created_at DESC LIMIT 1").fetchone()
        if not r:
            return None
        return ReconciliationReport(
            id=r["id"],
            status=r["status"],
            authenticated=bool(r["authenticated"]),
            session_expired=bool(r["session_expired"]),
            discrepancies=json.loads(r["discrepancies_json"]),
            preserved_previous_snapshot=bool(r["preserved_previous_snapshot"]),
            live_suspended=bool(r["live_suspended"]),
            balances_count=r["balances_count"],
            open_orders_count=r["open_orders_count"],
            history_count=r["history_count"],
            summary=r["summary"],
            details=json.loads(r["details_json"] or "{}"),
            created_at=r["created_at"],
        )

    # --- Evaluations & strategy versions ---
    def save_evaluation(self, report: EvaluationReport) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluations(id, subject_type, subject_id, outcome, metrics_json, lesson, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.id,
                    report.subject_type,
                    report.subject_id,
                    report.outcome,
                    json.dumps(report.metrics),
                    report.lesson,
                    report.created_at,
                ),
            )
            conn.commit()

    def list_evaluations(self, limit: int = 50) -> list[EvaluationReport]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM evaluations ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [
            EvaluationReport(
                id=r["id"],
                subject_type=r["subject_type"],
                subject_id=r["subject_id"],
                outcome=r["outcome"],
                metrics=json.loads(r["metrics_json"]),
                lesson=r["lesson"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def save_strategy_version(
        self,
        version: str,
        params: dict[str, Any],
        status: str = "CANDIDATE",
        test_summary: Optional[dict[str, Any]] = None,
        activated_at: Optional[str] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO strategy_versions(version, params_json, status, test_summary_json, created_at, activated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    version,
                    json.dumps(params),
                    status,
                    json.dumps(test_summary) if test_summary is not None else None,
                    utc_now_iso(),
                    activated_at,
                ),
            )
            conn.commit()

    def list_strategy_versions(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM strategy_versions ORDER BY created_at DESC").fetchall()
        return [
            {
                "version": r["version"],
                "params": json.loads(r["params_json"]),
                "status": r["status"],
                "test_summary": json.loads(r["test_summary_json"]) if r["test_summary_json"] else None,
                "created_at": r["created_at"],
                "activated_at": r["activated_at"],
            }
            for r in rows
        ]

    # --- Browser jobs ---
    def save_browser_job(self, job: BrowserJob) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO browser_jobs(
                    id, job_type, pair, proposal_id, order_id, payload_json, script_path,
                    status, result_json, error, created_at, completed_at,
                    expires_at, claimed_at, history_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.job_type,
                    job.pair,
                    job.proposal_id,
                    job.order_id,
                    json.dumps(job.payload),
                    job.script_path,
                    job.status,
                    json.dumps(job.result) if job.result is not None else None,
                    job.error,
                    job.created_at,
                    job.completed_at,
                    job.expires_at,
                    job.claimed_at,
                    json.dumps(job.history),
                ),
            )
            conn.commit()

    @staticmethod
    def _row_to_browser_job(r: sqlite3.Row) -> BrowserJob:
        d = dict(r)
        d["payload"] = json.loads(d.pop("payload_json") or "{}")
        raw = d.pop("result_json", None)
        d["result"] = json.loads(raw) if raw else None
        d["history"] = json.loads(d.pop("history_json", None) or "[]")
        return BrowserJob(**d)

    def get_browser_job(self, job_id: str) -> Optional[BrowserJob]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM browser_jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_browser_job(r) if r else None

    def list_browser_jobs(self, limit: int = 30, statuses: Optional[tuple[str, ...]] = None) -> list[BrowserJob]:
        sql = "SELECT * FROM browser_jobs"
        params: list[Any] = []
        if statuses:
            sql += f" WHERE status IN ({','.join('?' * len(statuses))})"
            params.extend(statuses)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_browser_job(r) for r in rows]

    def transition_browser_job(self, job_id: str, from_statuses: tuple[str, ...], to_status: str) -> bool:
        """Atomic compare-and-set so two workers (or two ingests) can never both win."""
        with self.connect() as conn:
            cur = conn.execute(
                f"UPDATE browser_jobs SET status = ? WHERE id = ? AND status IN ({','.join('?' * len(from_statuses))})",
                (to_status, job_id, *from_statuses),
            )
            conn.commit()
            return cur.rowcount == 1

    # --- Phase 3: FX Rates & Independent Dual Paper Portfolio Ledgers ---
    def save_fx_rate(self, fx: FxRate) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO fx_rates(pair, rate, bid, ask, source, fetched_at, available)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (fx.pair.upper(), fx.rate, fx.bid, fx.ask, fx.source, fx.fetched_at, int(fx.available)),
            )
            conn.commit()

    def get_latest_fx_rate(self, pair: str = "EUR/USD") -> Optional[FxRate]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT * FROM fx_rates WHERE pair = ? ORDER BY fetched_at DESC, id DESC LIMIT 1",
                (pair.upper(),),
            ).fetchone()
        if not r:
            return None
        return FxRate(
            pair=r["pair"],
            rate=r["rate"],
            bid=r["bid"],
            ask=r["ask"],
            source=r["source"],
            fetched_at=r["fetched_at"],
            available=bool(r["available"]),
        )

    def save_paper_session(self, session: PaperSessionRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_sessions(id, strategy_name, accounts_json, started_at, ends_at, status, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.id,
                    session.strategy_name,
                    json.dumps(session.accounts),
                    session.started_at,
                    session.ends_at,
                    session.status,
                    session.notes,
                ),
            )
            conn.commit()

    def get_active_paper_session(self) -> Optional[PaperSessionRecord]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT * FROM paper_sessions WHERE status = 'ACTIVE' ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        if not r:
            return None
        return PaperSessionRecord(
            id=r["id"],
            strategy_name=r["strategy_name"],
            accounts=json.loads(r["accounts_json"]),
            started_at=r["started_at"],
            ends_at=r["ends_at"],
            status=r["status"],
            notes=r["notes"],
        )

    def get_latest_paper_session(self) -> Optional[PaperSessionRecord]:
        """The most recent session in ANY status, so a finished experiment is never silently replaced."""
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM paper_sessions ORDER BY rowid DESC LIMIT 1").fetchone()
        if not r:
            return None
        d = dict(r)
        d["accounts"] = json.loads(d.pop("accounts_json"))
        return PaperSessionRecord(**d)

    def has_paper_order(self, account_id: str, side: str, event_id: Optional[str] = None, signal_id: Optional[str] = None) -> bool:
        sql = "SELECT 1 FROM paper_account_orders WHERE account_id = ? AND side = ?"
        params: list[Any] = [account_id, side]
        if event_id is not None:
            sql += " AND event_id = ?"
            params.append(event_id)
        if signal_id is not None:
            sql += " AND signal_id = ?"
            params.append(signal_id)
        with self.connect() as conn:
            return conn.execute(sql + " LIMIT 1", params).fetchone() is not None

    def get_last_paper_decision_code(self, account_id: str, pair: str, thesis_id: Optional[str]) -> Optional[str]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT decision, reason FROM paper_account_decisions WHERE account_id = ? AND pair = ? "
                "AND COALESCE(thesis_id, '') = ? ORDER BY rowid DESC LIMIT 1",
                (account_id, pair.upper(), thesis_id or ""),
            ).fetchone()
        return r["decision"] if r else None

    def save_paper_account(self, acct: PaperAccountRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_accounts(
                    account_id, label, session_id, strategy_name, base_currency,
                    starting_capital_eur, cash_eur, peak_equity_eur, max_drawdown_pct,
                    total_fees_eur, total_fx_costs_eur, realized_pnl_eur, crypto_pnl_eur,
                    fx_pnl_eur, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    acct.account_id,
                    acct.label,
                    acct.session_id,
                    acct.strategy_name,
                    acct.base_currency,
                    acct.starting_capital_eur,
                    acct.cash_eur,
                    acct.peak_equity_eur,
                    acct.max_drawdown_pct,
                    acct.total_fees_eur,
                    acct.total_fx_costs_eur,
                    acct.realized_pnl_eur,
                    acct.crypto_pnl_eur,
                    acct.fx_pnl_eur,
                    acct.created_at,
                    acct.updated_at,
                ),
            )
            conn.commit()

    def get_paper_account(self, account_id: str) -> Optional[PaperAccountRecord]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM paper_accounts WHERE account_id = ?", (account_id,)).fetchone()
        return PaperAccountRecord(**dict(r)) if r else None

    def upsert_paper_position(self, pos: PaperAccountPosition) -> None:
        with self.connect() as conn:
            if abs(pos.quantity_base) <= 1e-12:
                conn.execute(
                    "DELETE FROM paper_account_positions WHERE account_id = ? AND pair = ?",
                    (pos.account_id, pos.pair.upper()),
                )
            else:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_account_positions(
                        account_id, pair, quote_currency, quantity_base,
                        avg_entry_price_quote, avg_entry_price_eur, entry_eur_usd_rate,
                        current_price_quote, current_price_eur, unrealized_pnl_eur,
                        unrealized_crypto_pnl_eur, unrealized_fx_pnl_eur, cost_basis_eur,
                        entry_fee_eur, entry_fx_cost_eur, event_id, thesis_id,
                        thesis_expires_at, correlated_event_cluster,
                        stop_loss_quote, take_profit_quote, opened_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pos.account_id,
                        pos.pair.upper(),
                        pos.quote_currency.upper(),
                        pos.quantity_base,
                        pos.avg_entry_price_quote,
                        pos.avg_entry_price_eur,
                        pos.entry_eur_usd_rate,
                        pos.current_price_quote,
                        pos.current_price_eur,
                        pos.unrealized_pnl_eur,
                        pos.unrealized_crypto_pnl_eur,
                        pos.unrealized_fx_pnl_eur,
                        pos.cost_basis_eur,
                        pos.entry_fee_eur,
                        pos.entry_fx_cost_eur,
                        pos.event_id,
                        pos.thesis_id,
                        pos.thesis_expires_at,
                        pos.correlated_event_cluster,
                        pos.stop_loss_quote,
                        pos.take_profit_quote,
                        pos.opened_at,
                        pos.updated_at,
                    ),
                )
            conn.commit()

    def list_paper_positions(self, account_id: str) -> list[PaperAccountPosition]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_account_positions WHERE account_id = ? ORDER BY pair ASC",
                (account_id,),
            ).fetchall()
        return [PaperAccountPosition(**dict(r)) for r in rows]

    def save_paper_order(self, order: PaperAccountOrder) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_account_orders(
                    id, account_id, session_id, signal_id, event_id, thesis_id, idempotency_key, strategy_name,
                    pair, quote_currency, side, order_type, requested_qty_base, executed_qty_base,
                    price_quote, price_eur, fx_rate_used, fx_source, notional_eur, fee_eur,
                    fx_cost_eur, slippage_bps, status, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.id, order.account_id, order.session_id, order.signal_id, order.event_id, order.thesis_id,
                    order.idempotency_key,
                    order.strategy_name, order.pair.upper(), order.quote_currency.upper(), order.side,
                    order.order_type, order.requested_qty_base, order.executed_qty_base, order.price_quote,
                    order.price_eur, order.fx_rate_used, order.fx_source, order.notional_eur, order.fee_eur,
                    order.fx_cost_eur, order.slippage_bps, order.status, order.reason, order.created_at,
                ),
            )
            conn.commit()

    def save_paper_order_atomic(self, order: PaperAccountOrder) -> bool:
        conn = self._open()
        try:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            exists = conn.execute(
                "SELECT 1 FROM paper_account_orders WHERE idempotency_key = ? LIMIT 1",
                (order.idempotency_key,),
            ).fetchone()
            if exists:
                conn.execute("ROLLBACK")
                return False
            conn.execute(
                """
                INSERT INTO paper_account_orders(
                    id, account_id, session_id, signal_id, event_id, thesis_id, idempotency_key, strategy_name,
                    pair, quote_currency, side, order_type, requested_qty_base, executed_qty_base,
                    price_quote, price_eur, fx_rate_used, fx_source, notional_eur, fee_eur,
                    fx_cost_eur, slippage_bps, status, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.id, order.account_id, order.session_id, order.signal_id, order.event_id, order.thesis_id,
                    order.idempotency_key,
                    order.strategy_name, order.pair.upper(), order.quote_currency.upper(), order.side,
                    order.order_type, order.requested_qty_base, order.executed_qty_base, order.price_quote,
                    order.price_eur, order.fx_rate_used, order.fx_source, order.notional_eur, order.fee_eur,
                    order.fx_cost_eur, order.slippage_bps, order.status, order.reason, order.created_at,
                ),
            )
            conn.execute("COMMIT")
            return True
        except sqlite3.IntegrityError:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            return False
        finally:
            conn.close()

    def list_paper_orders(self, account_id: str, limit: int = 100) -> list[PaperAccountOrder]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_account_orders WHERE account_id = ? ORDER BY created_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [PaperAccountOrder(**dict(r)) for r in rows]

    def get_last_paper_order_time(self, account_id: str, pair: str) -> Optional[str]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT created_at FROM paper_account_orders WHERE account_id = ? AND pair = ? ORDER BY created_at DESC LIMIT 1",
                (account_id, pair.upper()),
            ).fetchone()
        return r["created_at"] if r else None

    def save_paper_trade(self, trade: PaperAccountTrade) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_account_trades(
                    id, account_id, order_id, signal_id, event_id, thesis_id, strategy_name, pair, quote_currency,
                    side, quantity_base, entry_price_quote, exit_price_quote, entry_price_eur,
                    exit_price_eur, entry_fx_rate, exit_fx_rate, fx_source, notional_eur,
                    fee_eur, fx_cost_eur, total_pnl_eur, crypto_pnl_eur, fx_pnl_eur,
                    pnl_pct, status, opened_at, closed_at, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.id, trade.account_id, trade.order_id, trade.signal_id, trade.event_id, trade.thesis_id,
                    trade.strategy_name,
                    trade.pair.upper(), trade.quote_currency.upper(), trade.side, trade.quantity_base,
                    trade.entry_price_quote, trade.exit_price_quote, trade.entry_price_eur, trade.exit_price_eur,
                    trade.entry_fx_rate, trade.exit_fx_rate, trade.fx_source, trade.notional_eur,
                    trade.fee_eur, trade.fx_cost_eur, trade.total_pnl_eur, trade.crypto_pnl_eur,
                    trade.fx_pnl_eur, trade.pnl_pct, trade.status, trade.opened_at, trade.closed_at, trade.reason,
                ),
            )
            conn.commit()

    def list_paper_trades(self, account_id: str, limit: int = 100) -> list[PaperAccountTrade]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_account_trades WHERE account_id = ? ORDER BY opened_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [PaperAccountTrade(**dict(r)) for r in rows]

    def get_paper_daily_realized_pnl_eur(self, account_id: str, day_prefix: str) -> float:
        with self.connect() as conn:
            closed_r = conn.execute(
                "SELECT COALESCE(SUM(total_pnl_eur), 0.0) AS total FROM paper_account_trades WHERE account_id = ? AND status = 'CLOSED' AND closed_at LIKE ?",
                (account_id, f"{day_prefix}%"),
            ).fetchone()
            buy_fee_r = conn.execute(
                "SELECT COALESCE(SUM(fee_eur + fx_cost_eur), 0.0) AS fees FROM paper_account_trades WHERE account_id = ? AND side = 'BUY' AND opened_at LIKE ?",
                (account_id, f"{day_prefix}%"),
            ).fetchone()
        return float((closed_r["total"] if closed_r else 0.0) - (buy_fee_r["fees"] if buy_fee_r else 0.0))

    def save_paper_decision(self, dec: PaperDecisionRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_account_decisions(
                    id, account_id, session_id, signal_id, event_id, thesis_id, strategy_name, pair, side, decision,
                    intended_allocation_eur, executable_allocation_eur, estimated_fee_eur,
                    estimated_round_trip_cost_eur, remaining_cash_eur, risk_eur,
                    fx_rate_used, fx_source, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dec.id, dec.account_id, dec.session_id, dec.signal_id, dec.event_id, dec.thesis_id,
                    dec.strategy_name,
                    dec.pair.upper(), dec.side, dec.decision, dec.intended_allocation_eur,
                    dec.executable_allocation_eur, dec.estimated_fee_eur, dec.estimated_round_trip_cost_eur,
                    dec.remaining_cash_eur, dec.risk_eur, dec.fx_rate_used, dec.fx_source, dec.reason, dec.created_at,
                ),
            )
            conn.commit()

    def list_paper_decisions(self, account_id: str, limit: int = 100) -> list[PaperDecisionRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_account_decisions WHERE account_id = ? ORDER BY created_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [PaperDecisionRecord(**dict(r)) for r in rows]

    def append_paper_equity_point(self, pt: PaperEquityPoint) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_equity_curve(
                    account_id, session_id, timestamp, equity_eur, cash_eur, invested_eur,
                    realized_pnl_eur, unrealized_pnl_eur, drawdown_pct, fx_available, fx_rate_used, prices_fresh
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pt.account_id, pt.session_id, pt.timestamp, pt.equity_eur, pt.cash_eur,
                    pt.invested_eur, pt.realized_pnl_eur, pt.unrealized_pnl_eur, pt.drawdown_pct,
                    int(pt.fx_available), pt.fx_rate_used, int(pt.prices_fresh),
                ),
            )
            conn.commit()

    def list_paper_equity_curve(self, account_id: str, limit: int = 200) -> list[PaperEquityPoint]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM (SELECT * FROM paper_equity_curve WHERE account_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                (account_id, limit),
            ).fetchall()
        out: list[PaperEquityPoint] = []
        for r in rows:
            d = dict(r)
            d["fx_available"] = bool(d["fx_available"])
            d["prices_fresh"] = bool(d.get("prices_fresh", 1))
            out.append(PaperEquityPoint(**d))
        return out

    def reset_paper_account(
        self,
        account_id: str,
        confirm_account_id: str,
        starting_capital_eur: float,
        label: str = "",
        strategy_name: str = "PAPER_TREND_V1",
        session_id: Optional[str] = None,
    ) -> PaperAccountRecord:
        if account_id != confirm_account_id:
            raise ValueError("Confirmation mismatch: refusing to reset paper account.")
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("DELETE FROM paper_account_positions WHERE account_id = ?", (account_id,))
            conn.execute("DELETE FROM paper_account_orders WHERE account_id = ?", (account_id,))
            conn.execute("DELETE FROM paper_account_trades WHERE account_id = ?", (account_id,))
            conn.execute("DELETE FROM paper_account_decisions WHERE account_id = ?", (account_id,))
            conn.execute("DELETE FROM paper_equity_curve WHERE account_id = ?", (account_id,))
            acct = PaperAccountRecord(
                account_id=account_id,
                label=label or account_id,
                session_id=session_id,
                strategy_name=strategy_name,
                base_currency="EUR",
                starting_capital_eur=starting_capital_eur,
                cash_eur=starting_capital_eur,
                peak_equity_eur=starting_capital_eur,
                created_at=now,
                updated_at=now,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_accounts(
                    account_id, label, session_id, strategy_name, base_currency,
                    starting_capital_eur, cash_eur, peak_equity_eur, max_drawdown_pct,
                    total_fees_eur, total_fx_costs_eur, realized_pnl_eur, crypto_pnl_eur,
                    fx_pnl_eur, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    acct.account_id, acct.label, acct.session_id, acct.strategy_name, acct.base_currency,
                    acct.starting_capital_eur, acct.cash_eur, acct.peak_equity_eur, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, acct.created_at, acct.updated_at,
                ),
            )
            conn.execute(
                """
                INSERT INTO paper_equity_curve(
                    account_id, session_id, timestamp, equity_eur, cash_eur, invested_eur,
                    realized_pnl_eur, unrealized_pnl_eur, drawdown_pct, fx_available, fx_rate_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (account_id, session_id, now, starting_capital_eur, starting_capital_eur, 0.0, 0.0, 0.0, 0.0, 1, 1.0),
            )
            conn.commit()
        return acct

    # --- Phase 3.2: Event Analyses, Investment Theses & Lifecycle History ---
    def record_event_lifecycle(self, event_id: str, to_state: str, from_state: Optional[str] = None, reason: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO event_lifecycle_history(event_id, from_state, to_state, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                (event_id, from_state, to_state, reason, utc_now_iso()),
            )
            conn.commit()

    def list_event_lifecycle(self, event_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM event_lifecycle_history WHERE event_id = ? ORDER BY id ASC",
                (event_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_event_analysis(self, analysis: EventAnalysis) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO event_analyses(id, event_id, payload_json, ai_available, model_used, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis.id,
                    analysis.event_id,
                    analysis.model_dump_json(),
                    int(analysis.ai_available),
                    analysis.model_used,
                    analysis.created_at,
                ),
            )
            conn.commit()

    def list_event_analyses(self, limit: int = 50, event_id: Optional[str] = None) -> list[EventAnalysis]:
        sql = "SELECT payload_json FROM event_analyses"
        params: list[Any] = []
        if event_id:
            sql += " WHERE event_id = ?"
            params.append(event_id)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [EventAnalysis.model_validate_json(r["payload_json"]) for r in rows]

    def save_investment_thesis(self, thesis: InvestmentThesis) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO investment_theses(
                    id, event_id, analysis_id, pair, committee_decision, status,
                    net_expected_value_pct, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thesis.id,
                    thesis.event_id,
                    thesis.analysis_id,
                    thesis.pair,
                    thesis.committee_decision,
                    thesis.status,
                    thesis.net_expected_value_pct,
                    thesis.model_dump_json(),
                    thesis.created_at,
                ),
            )
            conn.commit()

    def get_investment_thesis(self, thesis_id: str) -> Optional[InvestmentThesis]:
        with self.connect() as conn:
            r = conn.execute("SELECT payload_json FROM investment_theses WHERE id = ?", (thesis_id,)).fetchone()
        return InvestmentThesis.model_validate_json(r["payload_json"]) if r else None

    def list_investment_theses(self, limit: int = 50, active_only: bool = False, event_id: Optional[str] = None) -> list[InvestmentThesis]:
        sql = "SELECT payload_json FROM investment_theses"
        params: list[Any] = []
        where: list[str] = []
        if active_only:
            where.append("status = 'ACTIVE'")
        if event_id:
            where.append("event_id = ?")
            params.append(event_id)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [InvestmentThesis.model_validate_json(r["payload_json"]) for r in rows]

    # --- Phase 2 Supervision: Worker Heartbeats, Transitions, Cycle Audits & Processes ---
    def save_worker_heartbeat(self, hb: WorkerHeartbeat) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO worker_heartbeats(
                    worker_id, state, last_heartbeat_at, last_successful_scan_at,
                    last_browser_interaction_at, current_job_id, job_started_at,
                    last_error, consecutive_failures, restart_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hb.worker_id, hb.state, hb.last_heartbeat_at, hb.last_successful_scan_at,
                    hb.last_browser_interaction_at, hb.current_job_id, hb.job_started_at,
                    hb.last_error, hb.consecutive_failures, hb.restart_count, hb.updated_at,
                ),
            )
            conn.commit()

    def get_worker_heartbeat(self, worker_id: str) -> Optional[WorkerHeartbeat]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM worker_heartbeats WHERE worker_id = ?", (worker_id,)).fetchone()
        return WorkerHeartbeat(**dict(row)) if row else None

    def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM worker_heartbeats ORDER BY last_heartbeat_at DESC").fetchall()
        return [WorkerHeartbeat(**dict(r)) for r in rows]

    def record_session_transition(self, trans: SessionStateTransition) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO session_state_transitions(
                    session_id, from_status, to_status, reason, worker_id, job_id, process_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trans.session_id, trans.from_status, trans.to_status, trans.reason,
                    trans.worker_id, trans.job_id, trans.process_id, trans.created_at,
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def list_session_transitions(self, session_id: Optional[str] = None, limit: int = 100) -> list[SessionStateTransition]:
        sql = "SELECT * FROM session_state_transitions"
        params: list[Any] = []
        if session_id:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [SessionStateTransition(**dict(r)) for r in rows]

    def save_cycle_audit(self, audit: CycleAuditRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_cycle_audits(
                    id, session_id, cycle_number, status, started_at, ended_at, duration_seconds, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit.id, audit.session_id, audit.cycle_number, audit.status,
                    audit.started_at, audit.ended_at, audit.duration_seconds, audit.model_dump_json(),
                ),
            )
            conn.commit()

    def list_cycle_audits(self, session_id: Optional[str] = None, limit: int = 100) -> list[CycleAuditRecord]:
        sql = "SELECT payload_json FROM paper_cycle_audits"
        params: list[Any] = []
        if session_id:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += " ORDER BY cycle_number DESC, started_at DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [CycleAuditRecord.model_validate_json(r["payload_json"]) for r in rows]

    def count_cycle_audits(self, session_id: str) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM paper_cycle_audits WHERE session_id = ?", (session_id,)).fetchone()
        return int(row[0] if row else 0)

    def save_supervisor_process(self, proc: SupervisorProcessRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO supervisor_processes(name, pid, status, last_checked_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (proc.name, proc.pid, proc.status, proc.last_checked_at, proc.model_dump_json()),
            )
            conn.commit()

    def get_supervisor_process(self, name: str) -> Optional[SupervisorProcessRecord]:
        with self.connect() as conn:
            row = conn.execute("SELECT payload_json FROM supervisor_processes WHERE name = ?", (name,)).fetchone()
        return SupervisorProcessRecord.model_validate_json(row["payload_json"]) if row else None

    def list_supervisor_processes(self) -> list[SupervisorProcessRecord]:
        with self.connect() as conn:
            rows = conn.execute("SELECT payload_json FROM supervisor_processes ORDER BY name ASC").fetchall()
        return [SupervisorProcessRecord.model_validate_json(r["payload_json"]) for r in rows]
