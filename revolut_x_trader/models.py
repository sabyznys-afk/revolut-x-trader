from datetime import datetime, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


OrderLifecycleState = Literal[
    "PROPOSED",
    "RISK_APPROVED",
    "PREVIEW_PENDING",
    "PREVIEW_VALIDATED",
    "SUBMISSION_PENDING",
    "SUBMITTED",
    "OPEN",
    "PARTIALLY_FILLED",
    "FILLED",
    "REJECTED",
    "CANCELLED",
    "TIMEOUT_UNRECONCILED",
    "RECONCILED",
    "BLOCKED",
]

OrderStatus = Literal[
    "PREPARED",
    "SUBMITTED",
    "OPEN",
    "PARTIALLY_FILLED",
    "FILLED",
    "CANCELLED",
    "REJECTED",
    "TIMEOUT_UNRECONCILED",
    "BLOCKED",
]


class OrderBookLevel(BaseModel):
    price: float
    value_quote: Optional[float] = None
    sum_quote: Optional[float] = None


class MarketSnapshot(BaseModel):
    id: str = Field(default_factory=lambda: new_id("mkt"))
    pair: str
    source: str = "revolut_x_browser"
    timestamp: str = Field(default_factory=utc_now_iso)
    last_price: float
    index_price: Optional[float] = None
    change_24h_pct: Optional[float] = None
    high_24h: Optional[float] = None
    low_24h: Optional[float] = None
    best_bid: Optional[float] = None
    best_ask: Optional[float] = None
    spread_pct: Optional[float] = None
    bid_depth_pct: Optional[float] = None
    ask_depth_pct: Optional[float] = None
    asks: list[OrderBookLevel] = Field(default_factory=list)
    bids: list[OrderBookLevel] = Field(default_factory=list)
    available_quote_balance: Optional[float] = None
    available_base_balance: Optional[float] = None
    authenticated: bool = False
    raw_url: str = ""
    ui_drift_detected: bool = False
    job_id: Optional[str] = None  # browser job that produced this observation


class Candle(BaseModel):
    pair: str
    interval_minutes: int = 60
    timestamp: int  # Unix seconds UTC
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    source: str = "public_ohlcv_warmup"


class NewsItem(BaseModel):
    fingerprint: str
    source_name: str
    source_tier: Literal["official", "wire", "crypto_institutional"]
    reliability_weight: float = 0.8
    title: str
    summary: str = ""
    url: str
    published_at: str = Field(default_factory=utc_now_iso)
    occurred_at: Optional[str] = None
    origin_attribution: Optional[str] = None
    is_correction: bool = False
    is_retraction: bool = False
    timestamp_estimated: bool = False
    categories: list[str] = Field(default_factory=list)


EventLifecycleState = Literal[
    "DETECTED",
    "VERIFYING",
    "CONFIRMED",
    "ANALYZED",
    "ACTIVE_THESIS",
    "REACTION_MONITORING",
    "RESOLVED",
    "INVALIDATED",
    "RETRACTED",
]

CommitteeDecision = Literal[
    "STRONG_BUY",
    "BUY",
    "HOLD",
    "REDUCE",
    "EXIT",
    "NO_TRADE",
]


class NewsEvent(BaseModel):
    id: str = Field(default_factory=lambda: new_id("news"))
    cluster_key: str
    headline: str
    what_happened: str
    occurred_at: str
    actual_event_at: Optional[str] = None
    published_at: Optional[str] = None
    detected_at: str = Field(default_factory=utc_now_iso)
    lifecycle_state: EventLifecycleState = "DETECTED"
    revision: int = 1
    retracted: bool = False
    conflicting_reports: list[str] = Field(default_factory=list)
    confirmed: bool = False
    corroborating_sources: list[str] = Field(default_factory=list)
    independent_origins: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)
    highest_tier: Literal["official", "wire", "crypto_institutional"] = "wire"
    source_reliability: float = 0.8
    categories: list[str] = Field(default_factory=list)
    affected_assets: list[str] = Field(default_factory=list)
    sentiment: Literal["BULLISH", "BEARISH", "NEUTRAL", "MIXED"] = "NEUTRAL"
    expected_impact: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    impact_score: float = 0.0  # -1.0 (strongly bearish) .. +1.0 (strongly bullish)
    confidence: float = 0.5
    already_reacted: bool = False
    reaction_note: str = ""
    reaction_in_atrs: Optional[float] = None
    opportunity_summary: str = ""
    ai_model_used: str = "deterministic"
    revised_at: Optional[str] = None
    timestamp_estimated: bool = False  # True when the source gave no publication time


class TechnicalAnalysis(BaseModel):
    pair: str
    timestamp: str = Field(default_factory=utc_now_iso)
    current_price: float
    candle_count: int = 0
    ema_20: Optional[float] = None
    ema_50: Optional[float] = None
    ema_200: Optional[float] = None
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    atr_14: Optional[float] = None
    atr_pct: Optional[float] = None
    momentum_roc_10_pct: Optional[float] = None
    volatility_pct: Optional[float] = None
    volume_ratio: Optional[float] = None
    support_levels: list[float] = Field(default_factory=list)
    resistance_levels: list[float] = Field(default_factory=list)
    spread_pct: Optional[float] = None
    order_book_imbalance: Optional[float] = None  # -1 (ask heavy) .. +1 (bid heavy)
    trend: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    strategy_mode: Literal["TREND_FOLLOWING", "MEAN_REVERSION", "NO_TRADE_CONFLICT"] = "TREND_FOLLOWING"
    trend_score: float = 0.0
    momentum_score: float = 0.0
    mean_reversion_state: Literal["OVERSOLD", "OVERBOUGHT", "NEUTRAL"] = "NEUTRAL"
    conflicts: list[str] = Field(default_factory=list)
    technical_score: float = 0.0  # -1.0 .. +1.0
    technical_confirmed: bool = False
    confirmation_notes: list[str] = Field(default_factory=list)


class MarketOutlook(BaseModel):
    timestamp: str = Field(default_factory=utc_now_iso)
    regime: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    confidence: float = 0.5
    summary: str = ""
    pair_regimes: dict[str, str] = Field(default_factory=dict)
    correlations: dict[str, dict[str, float]] = Field(default_factory=dict)


class TradeProposal(BaseModel):
    id: str = Field(default_factory=lambda: new_id("sig"))
    timestamp: str = Field(default_factory=utc_now_iso)
    pair: str
    side: Literal["BUY", "SELL"]
    order_type: Literal["market", "limit"] = "limit"
    entry_price: float
    trade_size_quote: float
    trade_size_base: float
    expected_target: float
    stop_loss: float
    expected_fees: float
    expected_risk_reward: float
    supporting_news: list[str] = Field(default_factory=list)
    supporting_news_ids: list[str] = Field(default_factory=list)
    technical_confirmation: str
    reason: str
    confidence_score: float
    invalidation_conditions: list[str] = Field(default_factory=list)
    strategy_version: str = "v1.0.0"
    status: Literal[
        "PROPOSED",
        "RISK_APPROVED",
        "PREVIEW_PENDING",
        "PREVIEW_VALIDATED",
        "SUBMISSION_PENDING",
        "SUBMITTED",
        "APPROVED",
        "REJECTED",
        "EXECUTED",
        "SKIPPED",
        "RECONCILED",
    ] = "PROPOSED"
    rejection_reasons: list[str] = Field(default_factory=list)
    idempotency_key: str = ""


class OrderPreview(BaseModel):
    pair: str
    side: Literal["BUY", "SELL"]
    order_type: Literal["market", "limit"]
    displayed_quantity_base: float
    displayed_reference_price: float
    displayed_total_quote: float
    estimated_fee_quote: float = 0.0
    available_balance_quote: Optional[float] = None
    available_balance_base: Optional[float] = None
    execution_mode: Optional[str] = None
    time_in_force: Optional[str] = None
    authenticated: bool = False
    session_expired: bool = False
    submit_button_label: Optional[str] = None
    error_banner: Optional[str] = None
    captured_at: str = Field(default_factory=utc_now_iso)


class RiskDecision(BaseModel):
    approved: bool
    reasons: list[str] = Field(default_factory=list)
    checked_rules: list[str] = Field(default_factory=list)


class OrderRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ord"))
    proposal_id: Optional[str] = None
    idempotency_key: str
    mode: Literal["PAPER", "LIVE"]
    pair: str
    side: Literal["BUY", "SELL"]
    order_type: Literal["market", "limit"]
    requested_price: float
    requested_base_qty: float
    requested_quote_amount: float
    executed_price: Optional[float] = None
    executed_base_qty: Optional[float] = None
    filled_quote_amount: float = 0.0
    remaining_base_qty: Optional[float] = None
    fees_quote: float = 0.0
    slippage_pct: float = 0.0
    status: OrderStatus = "PREPARED"
    lifecycle_state: OrderLifecycleState = "PROPOSED"
    preview_job_id: Optional[str] = None
    submit_job_id: Optional[str] = None
    reconcile_job_id: Optional[str] = None
    exchange_order_ref: Optional[str] = None
    is_simulated: bool = False
    error_message: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class OrderTransitionRecord(BaseModel):
    id: Optional[int] = None
    order_id: str
    proposal_id: Optional[str] = None
    from_state: Optional[str] = None
    to_state: str
    browser_job_id: Optional[str] = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class AssetBalance(BaseModel):
    asset: str
    available: float = 0.0
    reserved: float = 0.0
    total: float = 0.0
    usd_value: Optional[float] = None


class ExchangeOrderRow(BaseModel):
    order_ref: Optional[str] = None
    pair: Optional[str] = None
    side: Optional[Literal["BUY", "SELL"]] = None
    order_type: Optional[str] = None
    price: Optional[float] = None
    requested_qty: Optional[float] = None
    filled_qty: float = 0.0
    remaining_qty: Optional[float] = None
    avg_fill_price: Optional[float] = None
    fee_quote: float = 0.0
    status: Literal[
        "OPEN",
        "PARTIALLY_FILLED",
        "FILLED",
        "CANCELLED",
        "REJECTED",
        "UNKNOWN",
    ] = "UNKNOWN"
    raw_text: str = ""
    timestamp: Optional[str] = None


class ReconciliationReport(BaseModel):
    id: str = Field(default_factory=lambda: new_id("rec"))
    status: Literal["OK", "DISCREPANCY", "INCOMPLETE", "SESSION_EXPIRED", "UI_DRIFT"]
    authenticated: bool = False
    session_expired: bool = False
    discrepancies: list[dict[str, Any]] = Field(default_factory=list)
    preserved_previous_snapshot: bool = False
    live_suspended: bool = False
    balances_count: int = 0
    open_orders_count: int = 0
    history_count: int = 0
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class Position(BaseModel):
    pair: str
    mode: Literal["PAPER", "LIVE"]
    side: Literal["LONG", "SHORT"] = "LONG"
    quantity_base: float
    avg_entry_price: float
    current_price: float
    unrealized_pnl_quote: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    opened_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class TradeRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("trd"))
    order_id: str
    proposal_id: Optional[str] = None
    mode: Literal["PAPER", "LIVE"]
    pair: str
    side: Literal["BUY", "SELL"]
    entry_price: float
    exit_price: Optional[float] = None
    quantity_base: float
    notional_quote: float
    fees_quote: float = 0.0
    pnl_quote: float = 0.0
    pnl_pct: float = 0.0
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    strategy_version: str = "v1.0.0"
    reason: str = ""
    opened_at: str = Field(default_factory=utc_now_iso)
    closed_at: Optional[str] = None
    evaluation_notes: Optional[str] = None


class PortfolioState(BaseModel):
    mode: Literal["RESEARCH", "PAPER", "LIVE"]
    source: str = "paper_simulator"
    authenticated: bool = False
    cash_quote_usd: float = 0.0
    total_equity_usd: float = 0.0
    total_exposure_usd: float = 0.0
    realized_pnl_today_usd: float = 0.0
    balances: dict[str, float] = Field(default_factory=dict)
    detailed_balances: list[AssetBalance] = Field(default_factory=list)
    positions: list[Position] = Field(default_factory=list)
    open_orders: list[dict[str, Any]] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


class EvaluationReport(BaseModel):
    id: str = Field(default_factory=lambda: new_id("eval"))
    subject_type: Literal["TRADE", "PREDICTION", "STRATEGY"]
    subject_id: str
    outcome: Literal["WIN", "LOSS", "BREAKEVEN", "CORRECT", "INCORRECT", "PENDING"]
    metrics: dict[str, Any] = Field(default_factory=dict)
    lesson: str
    created_at: str = Field(default_factory=utc_now_iso)


class BrowserJob(BaseModel):
    id: str = Field(default_factory=lambda: new_id("bjob"))
    job_type: Literal[
        "health_check",
        "market_snapshot",
        "multi_pair_scan",
        "portfolio_sync",
        "prepare_order",
        "submit_and_verify",
        "reconcile_timeout",
    ]
    pair: Optional[str] = None
    proposal_id: Optional[str] = None
    order_id: Optional[str] = None
    payload: dict[str, Any] = Field(default_factory=dict)
    script_path: str
    status: Literal[
        "PENDING", "EXPORTED", "EXECUTING", "COMPLETED", "INGESTED", "VALIDATED", "FAILED", "EXPIRED"
    ] = "PENDING"
    expires_at: Optional[str] = None
    claimed_at: Optional[str] = None
    history: list[dict[str, str]] = Field(default_factory=list)
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None


# --- Phase 3: Dual Paper Portfolio Models ---
class FxRate(BaseModel):
    pair: str = "EUR/USD"
    rate: float  # USD per 1 EUR (e.g. 1.0535)
    bid: Optional[float] = None
    ask: Optional[float] = None
    source: str
    fetched_at: str = Field(default_factory=utc_now_iso)
    available: bool = True


class PaperSessionRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("psess"))
    strategy_name: str = "PAPER_TREND_V1"
    accounts: list[str] = Field(default_factory=lambda: ["PAPER_LARGE", "PAPER_SMALL"])
    started_at: str = Field(default_factory=utc_now_iso)
    ends_at: str
    status: Literal["ACTIVE", "DEGRADED", "PAUSED", "STOPPED", "COMPLETED"] = "ACTIVE"
    notes: str = ""


class WorkerHeartbeat(BaseModel):
    worker_id: str
    state: Literal["IDLE", "POLLING", "EXECUTING", "ERROR", "STOPPED"] = "IDLE"
    last_heartbeat_at: str = Field(default_factory=utc_now_iso)
    last_successful_scan_at: Optional[str] = None
    last_browser_interaction_at: Optional[str] = None
    current_job_id: Optional[str] = None
    job_started_at: Optional[str] = None
    last_error: Optional[str] = None
    consecutive_failures: int = 0
    restart_count: int = 0
    updated_at: str = Field(default_factory=utc_now_iso)


class SessionStateTransition(BaseModel):
    id: Optional[int] = None
    session_id: str
    from_status: str
    to_status: str
    reason: str
    worker_id: Optional[str] = None
    job_id: Optional[str] = None
    process_id: Optional[int] = None
    created_at: str = Field(default_factory=utc_now_iso)


class CycleAuditRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("pcyc"))
    session_id: str
    cycle_number: int
    status: Literal["SUCCESS", "DEGRADED", "FAILED", "SKIPPED"] = "SUCCESS"
    started_at: str = Field(default_factory=utc_now_iso)
    ended_at: str = Field(default_factory=utc_now_iso)
    duration_seconds: float = 0.0
    research_ok: bool = False
    research_summary: dict[str, Any] = Field(default_factory=dict)
    events_analyzed: int = 0
    ai_model_used: str = ""
    committee_decisions: list[dict[str, Any]] = Field(default_factory=list)
    browser_job_id: Optional[str] = None
    scan_validated: bool = False
    scan_error: Optional[str] = None
    market_timestamps: dict[str, str] = Field(default_factory=dict)
    reconciliation_ok: bool = False
    reconciliation_details: dict[str, Any] = Field(default_factory=dict)
    trades_opened: int = 0
    trades_closed: int = 0
    skipped_opportunities: int = 0
    skip_reasons: list[dict[str, Any]] = Field(default_factory=list)
    equity_before: dict[str, float] = Field(default_factory=dict)
    equity_after: dict[str, float] = Field(default_factory=dict)
    fees_eur: dict[str, float] = Field(default_factory=dict)
    worker_health: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class SupervisorProcessRecord(BaseModel):
    name: str
    pid: Optional[int] = None
    status: Literal["RUNNING", "STOPPED", "CRASHED", "BACKOFF", "BLOCKED", "UNKNOWN"] = "UNKNOWN"
    last_checked_at: str = Field(default_factory=utc_now_iso)
    last_started_at: Optional[str] = None
    last_exit_at: Optional[str] = None
    last_error: Optional[str] = None
    restart_count: int = 0
    consecutive_failures: int = 0
    next_restart_after: Optional[str] = None
    restart_history: list[dict[str, Any]] = Field(default_factory=list)


class PaperAccountRecord(BaseModel):
    account_id: str
    label: str = ""
    session_id: Optional[str] = None
    strategy_name: str = "PAPER_TREND_V1"
    base_currency: str = "EUR"
    starting_capital_eur: float
    cash_eur: float
    peak_equity_eur: float
    max_drawdown_pct: float = 0.0
    total_fees_eur: float = 0.0
    total_fx_costs_eur: float = 0.0
    realized_pnl_eur: float = 0.0
    crypto_pnl_eur: float = 0.0
    fx_pnl_eur: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class PaperAccountPosition(BaseModel):
    account_id: str
    pair: str
    quote_currency: str = "EUR"
    quantity_base: float
    avg_entry_price_quote: float
    avg_entry_price_eur: float
    entry_eur_usd_rate: float = 1.0
    current_price_quote: float
    current_price_eur: float
    unrealized_pnl_eur: float = 0.0
    unrealized_crypto_pnl_eur: float = 0.0
    unrealized_fx_pnl_eur: float = 0.0
    cost_basis_eur: float = 0.0
    entry_fee_eur: float = 0.0
    entry_fx_cost_eur: float = 0.0
    event_id: Optional[str] = None
    thesis_id: Optional[str] = None
    thesis_expires_at: Optional[str] = None
    correlated_event_cluster: Optional[str] = None
    stop_loss_quote: Optional[float] = None
    take_profit_quote: Optional[float] = None
    opened_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class PaperAccountOrder(BaseModel):
    id: str = Field(default_factory=lambda: new_id("pord"))
    account_id: str
    session_id: Optional[str] = None
    signal_id: Optional[str] = None
    event_id: Optional[str] = None
    thesis_id: Optional[str] = None
    idempotency_key: str
    strategy_name: str = "PAPER_NEWS_MACRO_V1"
    pair: str
    quote_currency: str = "EUR"
    side: Literal["BUY", "SELL"]
    order_type: Literal["market", "limit"] = "market"
    requested_qty_base: float
    executed_qty_base: float = 0.0
    price_quote: float
    price_eur: float
    fx_rate_used: float = 1.0
    fx_source: str = "native_eur"
    notional_eur: float = 0.0
    fee_eur: float = 0.0
    fx_cost_eur: float = 0.0
    slippage_bps: float = 0.0
    status: Literal["OPEN", "PARTIALLY_FILLED", "FILLED", "CANCELLED", "REJECTED", "SKIPPED"] = "FILLED"
    reason: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class PaperAccountTrade(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ptrd"))
    account_id: str
    order_id: str
    signal_id: Optional[str] = None
    event_id: Optional[str] = None
    thesis_id: Optional[str] = None
    strategy_name: str = "PAPER_NEWS_MACRO_V1"
    pair: str
    quote_currency: str = "EUR"
    side: Literal["BUY", "SELL"]
    quantity_base: float
    entry_price_quote: float
    exit_price_quote: Optional[float] = None
    entry_price_eur: float
    exit_price_eur: Optional[float] = None
    entry_fx_rate: float = 1.0
    exit_fx_rate: Optional[float] = None
    fx_source: str = "native_eur"
    notional_eur: float = 0.0
    fee_eur: float = 0.0
    fx_cost_eur: float = 0.0
    total_pnl_eur: float = 0.0
    crypto_pnl_eur: float = 0.0
    fx_pnl_eur: float = 0.0
    pnl_pct: float = 0.0
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    opened_at: str = Field(default_factory=utc_now_iso)
    closed_at: Optional[str] = None
    reason: str = ""


class PaperDecisionRecord(BaseModel):
    id: str = Field(default_factory=lambda: new_id("pdec"))
    account_id: str
    session_id: Optional[str] = None
    signal_id: Optional[str] = None
    event_id: Optional[str] = None
    thesis_id: Optional[str] = None
    strategy_name: str = "PAPER_NEWS_MACRO_V1"
    pair: str
    side: str = "NONE"
    decision: Literal[
        "EXECUTED",
        "PARTIALLY_EXECUTED",
        "SKIPPED_INSUFFICIENT_CAPITAL",
        "SKIPPED_MIN_ORDER",
        "SKIPPED_RISK_LIMIT",
        "SKIPPED_COOLDOWN",
        "SKIPPED_UNECONOMICAL_FEES",
        "SKIPPED_SPOT_INVENTORY",
        "SKIPPED_FX_UNAVAILABLE",
        "SKIPPED_CONFLICT",
        "SKIPPED_SPREAD",
        "SKIPPED_STALE_SNAPSHOT",
        "SKIPPED_INCOMPLETE_SNAPSHOT",
        "SKIPPED_CORRELATED_EXPOSURE",
        "SKIPPED_AI_UNAVAILABLE",
        "SKIPPED_DUPLICATE_EVENT",
        "SKIPPED_PRICED_IN",
        "SKIPPED_THESIS_EXPIRED",
        "SKIPPED_EMERGENCY_STOP",
        "WAITING_FOR_BROWSER_WORKER",
        "NO_TRADE",
        "NO_SIGNAL",
    ]
    intended_allocation_eur: float = 0.0
    executable_allocation_eur: float = 0.0
    estimated_fee_eur: float = 0.0
    estimated_round_trip_cost_eur: float = 0.0
    remaining_cash_eur: float = 0.0
    risk_eur: float = 0.0
    fx_rate_used: Optional[float] = None
    fx_source: str = ""
    reason: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class PaperEquityPoint(BaseModel):
    id: Optional[int] = None
    account_id: str
    session_id: Optional[str] = None
    timestamp: str = Field(default_factory=utc_now_iso)
    equity_eur: float
    cash_eur: float
    invested_eur: float
    realized_pnl_eur: float
    unrealized_pnl_eur: float
    drawdown_pct: float
    fx_available: bool = True
    fx_rate_used: Optional[float] = None
    prices_fresh: bool = True


# --- Phase 3.2: Macro & Geopolitical Event Intelligence Models ---
class ScenarioForecast(BaseModel):
    label: Literal["BULL", "BASE", "BEAR"]
    probability_pct: float
    expected_return_pct: float
    description: str
    is_ai_estimate: Literal[True] = True


class AssetImpactAssessment(BaseModel):
    asset: str  # any asset of the approved universe
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL", "MIXED"]
    impact_score: float = 0.0  # -1.0 .. +1.0
    relevance_dimensions: list[str] = Field(default_factory=list)
    transmission_note: str = ""
    confidence: float = 0.5
    is_ai_estimate: Literal[True] = True


class CommitteeRoleReview(BaseModel):
    role: Literal[
        "macro_strategist",
        "geopolitical_analyst",
        "crypto_analyst",
        "market_analyst",
        "risk_analyst",
        "investment_committee",
    ]
    stance: Literal["BULLISH", "BEARISH", "NEUTRAL", "CAUTION", "REJECT"]
    summary: str
    key_point: str = ""
    is_ai_estimate: Literal[True] = True


class MarketExpectationObservation(BaseModel):
    """One economic release with the consensus recorded BEFORE it was published."""

    release_id: str
    country: str
    indicator: str
    unit: str
    published_at: str
    actual_value: Optional[float] = None
    consensus_estimate: Optional[float] = None
    previous_value: Optional[float] = None
    consensus_source: Optional[str] = None
    actual_source: Optional[str] = None
    consensus_retrieved_at: Optional[str] = None
    recorded_at: str = Field(default_factory=utc_now_iso)
    quality_status: str = ""


class MarketObservation(BaseModel):
    """One sourced broader-market figure. Never estimated by code or model."""

    metric: str
    value: float
    unit: str
    source: str
    observed_at: str
    asset: Optional[str] = None
    retrieved_at: str = Field(default_factory=utc_now_iso)
    max_age_hours: float = 36.0


class EventAnalysis(BaseModel):
    id: str = Field(default_factory=lambda: new_id("evan"))
    event_id: str
    event_headline: str
    source_references: list[str] = Field(default_factory=list)
    published_at: Optional[str] = None
    actual_event_at: Optional[str] = None
    detected_at: str = Field(default_factory=utc_now_iso)
    verification_status: Literal["CONFIRMED", "UNVERIFIED", "RETRACTED", "CONFLICTING"] = "UNVERIFIED"
    source_reliability: float = 0.0
    independent_origins: list[str] = Field(default_factory=list)
    event_category: str = "macro"
    affected_assets: list[str] = Field(default_factory=list)
    is_genuinely_new: bool = True
    what_happened: str = ""
    verified_facts: list[str] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    speculation_notes: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    macro_environment: str = ""
    market_expectations: str = "Market consensus expectations unavailable — surprise component cannot be reliably established."
    expectations_available: bool = False
    expectation_observations: list[dict[str, Any]] = Field(default_factory=list)  # exactly as used
    surprise_assessment: str = "Unknown (expectations unavailable)"
    first_order_impact: str = ""
    second_order_impact: str = ""
    transmission_channels: list[str] = Field(default_factory=list)
    market_reaction_observed: str = ""
    reaction_in_atrs: Optional[float] = None
    already_priced_in: bool = False
    asset_impacts: list[AssetImpactAssessment] = Field(default_factory=list)
    counter_arguments: list[str] = Field(default_factory=list)
    ai_available: bool = False
    model_used: str = "unavailable"
    prompt_version: str = "macro_committee_v1"
    created_at: str = Field(default_factory=utc_now_iso)


class InvestmentThesis(BaseModel):
    id: str = Field(default_factory=lambda: new_id("thesis"))
    event_id: str
    analysis_id: str
    correlated_event_cluster: str
    selected_asset: Optional[str] = None
    pair: Optional[str] = None
    committee_decision: CommitteeDecision = "NO_TRADE"
    action_direction: Literal["BUY", "SELL", "NONE"] = "NONE"
    bull_scenario: ScenarioForecast
    base_scenario: ScenarioForecast
    bear_scenario: ScenarioForecast
    all_forecasts_are_ai_estimates: Literal[True] = True
    expected_horizon_hours: int = 24
    main_catalyst: str = ""
    thesis_summary: str = ""
    supporting_evidence: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)
    counter_thesis: str = ""
    invalidation_conditions: list[str] = Field(default_factory=list)
    committee_reviews: list[CommitteeRoleReview] = Field(default_factory=list)
    ai_confidence: float = 0.0
    uncertainty_note: str = ""
    gross_expected_value_pct: float = 0.0
    estimated_round_trip_cost_pct: float = 0.0
    net_expected_value_pct: float = 0.0
    validation_errors: list[str] = Field(default_factory=list)
    status: Literal["ACTIVE", "REJECTED", "INVALIDATED", "RESOLVED", "NO_TRADE"] = "NO_TRADE"
    model_used: str = "unavailable"
    prompt_version: str = "macro_committee_v1"
    expires_at: Optional[str] = None
    event_revision: int = 1
    reference_price: Optional[float] = None  # observed price when the thesis was formed
    challenge: Optional[dict[str, Any]] = None  # independent red-team pass
    created_at: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def validate_probability_sum(self) -> "InvestmentThesis":
        total = self.bull_scenario.probability_pct + self.base_scenario.probability_pct + self.bear_scenario.probability_pct
        if abs(total - 100.0) > 0.2:
            raise ValueError(f"Scenario probabilities must total 100% (got {total:.2f}%).")
        return self
