import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from revolut_x_trader.models import (
    BrowserJob,
    Candle,
    EvaluationReport,
    MarketSnapshot,
    NewsEvent,
    OrderRecord,
    PortfolioState,
    Position,
    TradeProposal,
    TradeRecord,
    utc_now_iso,
)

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
    detected_at TEXT NOT NULL,
    confirmed INTEGER NOT NULL,
    corroborating_sources_json TEXT NOT NULL,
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
    opportunity_summary TEXT NOT NULL,
    ai_model_used TEXT NOT NULL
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
    fees_quote REAL NOT NULL,
    slippage_pct REAL NOT NULL,
    status TEXT NOT NULL,
    exchange_order_ref TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_idem ON orders(idempotency_key, created_at DESC);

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
"""


class Database:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            now = utc_now_iso()
            defaults = {
                "emergency_stop": "false",
                "emergency_stop_reason": "",
                "ui_drift_detected": "false",
                "ui_drift_details": "{}",
                "browser_authenticated": "false",
                "browser_last_seen": "",
                "browser_last_url": "",
                "ai_calls_local": "0",
                "ai_calls_skipped_cache": "0",
                "paper_cash_usd": "10000.0",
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
        current = int(self.get_state(key, "0") or "0")
        updated = current + delta
        self.set_state(key, str(updated))
        return updated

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

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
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

    # --- News ---
    def upsert_news_event(self, ev: NewsEvent) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO news_events(
                    id, cluster_key, headline, what_happened, occurred_at, detected_at,
                    confirmed, corroborating_sources_json, source_urls_json, highest_tier,
                    categories_json, affected_assets_json, sentiment, expected_impact,
                    impact_score, confidence, already_reacted, reaction_note,
                    opportunity_summary, ai_model_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cluster_key) DO UPDATE SET
                    headline=excluded.headline,
                    what_happened=excluded.what_happened,
                    confirmed=excluded.confirmed,
                    corroborating_sources_json=excluded.corroborating_sources_json,
                    source_urls_json=excluded.source_urls_json,
                    highest_tier=excluded.highest_tier,
                    categories_json=excluded.categories_json,
                    affected_assets_json=excluded.affected_assets_json,
                    sentiment=excluded.sentiment,
                    expected_impact=excluded.expected_impact,
                    impact_score=excluded.impact_score,
                    confidence=excluded.confidence,
                    already_reacted=excluded.already_reacted,
                    reaction_note=excluded.reaction_note,
                    opportunity_summary=excluded.opportunity_summary,
                    ai_model_used=excluded.ai_model_used
                """,
                (
                    ev.id,
                    ev.cluster_key,
                    ev.headline,
                    ev.what_happened,
                    ev.occurred_at,
                    ev.detected_at,
                    int(ev.confirmed),
                    json.dumps(ev.corroborating_sources, ensure_ascii=False),
                    json.dumps(ev.source_urls, ensure_ascii=False),
                    ev.highest_tier,
                    json.dumps(ev.categories),
                    json.dumps(ev.affected_assets),
                    ev.sentiment,
                    ev.expected_impact,
                    ev.impact_score,
                    ev.confidence,
                    int(ev.already_reacted),
                    ev.reaction_note,
                    ev.opportunity_summary,
                    ev.ai_model_used,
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
        return [
            NewsEvent(
                id=r["id"],
                cluster_key=r["cluster_key"],
                headline=r["headline"],
                what_happened=r["what_happened"],
                occurred_at=r["occurred_at"],
                detected_at=r["detected_at"],
                confirmed=bool(r["confirmed"]),
                corroborating_sources=json.loads(r["corroborating_sources_json"]),
                source_urls=json.loads(r["source_urls_json"]),
                highest_tier=r["highest_tier"],
                categories=json.loads(r["categories_json"]),
                affected_assets=json.loads(r["affected_assets_json"]),
                sentiment=r["sentiment"],
                expected_impact=r["expected_impact"],
                impact_score=r["impact_score"],
                confidence=r["confidence"],
                already_reacted=bool(r["already_reacted"]),
                reaction_note=r["reaction_note"],
                opportunity_summary=r["opportunity_summary"],
                ai_model_used=r["ai_model_used"],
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
                    authenticated, raw_url, ui_drift_detected
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        return MarketSnapshot(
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

    # --- Orders, Positions, Trades & Portfolio ---
    def save_order(self, order: OrderRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO orders(
                    id, proposal_id, idempotency_key, mode, pair, side, order_type,
                    requested_price, requested_base_qty, requested_quote_amount,
                    executed_price, executed_base_qty, fees_quote, slippage_pct, status,
                    exchange_order_ref, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    order.fees_quote,
                    order.slippage_pct,
                    order.status,
                    order.exchange_order_ref,
                    order.error_message,
                    order.created_at,
                    order.updated_at,
                ),
            )
            conn.commit()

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
        if not r:
            return None
        return OrderRecord(**dict(r))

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
        return [OrderRecord(**dict(r)) for r in rows]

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
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(pnl_quote), 0.0) AS total
                FROM trades
                WHERE mode = ? AND status = 'CLOSED' AND closed_at LIKE ?
                """,
                (mode, f"{day_prefix}%"),
            ).fetchone()
        return float(row["total"] if row else 0.0)

    def save_portfolio_snapshot(self, pf: PortfolioState) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_snapshots(
                    mode, source, authenticated, cash_quote_usd, total_equity_usd,
                    total_exposure_usd, realized_pnl_today_usd, balances_json,
                    positions_json, open_orders_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        return PortfolioState(
            mode=r["mode"],
            source=r["source"],
            authenticated=bool(r["authenticated"]),
            cash_quote_usd=r["cash_quote_usd"],
            total_equity_usd=r["total_equity_usd"],
            total_exposure_usd=r["total_exposure_usd"],
            realized_pnl_today_usd=r["realized_pnl_today_usd"],
            balances=json.loads(r["balances_json"]),
            positions=[Position(**p) for p in json.loads(r["positions_json"])],
            open_orders=json.loads(r["open_orders_json"]),
            updated_at=r["updated_at"],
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
                    id, job_type, pair, payload_json, script_path, status, result_json, error, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.job_type,
                    job.pair,
                    json.dumps(job.payload),
                    job.script_path,
                    job.status,
                    json.dumps(job.result) if job.result is not None else None,
                    job.error,
                    job.created_at,
                    job.completed_at,
                ),
            )
            conn.commit()

    def get_browser_job(self, job_id: str) -> Optional[BrowserJob]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM browser_jobs WHERE id = ?", (job_id,)).fetchone()
        if not r:
            return None
        return BrowserJob(
            id=r["id"],
            job_type=r["job_type"],
            pair=r["pair"],
            payload=json.loads(r["payload_json"]),
            script_path=r["script_path"],
            status=r["status"],
            result=json.loads(r["result_json"]) if r["result_json"] else None,
            error=r["error"],
            created_at=r["created_at"],
            completed_at=r["completed_at"],
        )

    def list_browser_jobs(self, limit: int = 30) -> list[BrowserJob]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM browser_jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [
            BrowserJob(
                id=r["id"],
                job_type=r["job_type"],
                pair=r["pair"],
                payload=json.loads(r["payload_json"]),
                script_path=r["script_path"],
                status=r["status"],
                result=json.loads(r["result_json"]) if r["result_json"] else None,
                error=r["error"],
                created_at=r["created_at"],
                completed_at=r["completed_at"],
            )
            for r in rows
        ]
