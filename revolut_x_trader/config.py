from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

OperatingMode = Literal["RESEARCH", "PAPER", "LIVE"]


class BrowserConfig(BaseModel):
    base_url: str = "https://exchange.revolut.com"
    trade_url_template: str = "https://exchange.revolut.com/trade/{pair}"
    queue_dir: str = "data/browser_queue"
    selectors_file: str = "config/selectors_revolut_x.yaml"
    snapshot_cache_ttl_seconds: int = 60
    portfolio_cache_ttl_seconds: int = 120
    require_pair_match: bool = True
    halt_on_ui_drift: bool = True
    job_ttl_seconds: int = 600          # unclaimed jobs expire (never executed late)
    job_lease_seconds: int = 300        # claimed jobs with no result expire
    worker_wait_seconds: int = 180      # how long a runner tick waits for the worker


class LiveTradingConfig(BaseModel):
    enabled: bool = False
    user_acknowledged_risks: bool = False
    prefer_order_type: Literal["limit", "market"] = "limit"
    default_maker_fee_bps: float = 0.0
    default_taker_fee_bps: float = 9.0
    verify_timeout_seconds: int = 45


class LiveRiskLimits(BaseModel):
    max_trade_amount_usd: Optional[float] = None
    max_daily_loss_usd: Optional[float] = None
    max_total_exposure_usd: Optional[float] = None
    max_open_positions: Optional[int] = None
    max_slippage_pct: float = 0.35
    max_spread_pct: float = 0.25
    max_price_age_seconds: int = 30
    duplicate_order_cooldown_seconds: int = 120
    allow_withdrawals: bool = False

    @field_validator("allow_withdrawals")
    @classmethod
    def withdrawals_forbidden(cls, v: bool) -> bool:
        if v:
            raise ValueError("Withdrawals and external transfers are permanently disabled.")
        return False

    def missing_required_limits(self) -> list[str]:
        missing: list[str] = []
        if self.max_trade_amount_usd is None or self.max_trade_amount_usd <= 0:
            missing.append("max_trade_amount_usd")
        if self.max_daily_loss_usd is None or self.max_daily_loss_usd <= 0:
            missing.append("max_daily_loss_usd")
        if self.max_total_exposure_usd is None or self.max_total_exposure_usd <= 0:
            missing.append("max_total_exposure_usd")
        if self.max_open_positions is None or self.max_open_positions <= 0:
            missing.append("max_open_positions")
        return missing


class PaperRiskLimits(BaseModel):
    paper_starting_balance_usd: float = 10000.0
    max_trade_amount_usd: float = 500.0
    max_daily_loss_usd: float = 300.0
    max_total_exposure_usd: float = 2500.0
    max_open_positions: int = 3
    max_slippage_pct: float = 0.50
    max_spread_pct: float = 0.50
    max_price_age_seconds: int = 3600
    duplicate_order_cooldown_seconds: int = 60
    taker_fee_bps: float = 9.0
    maker_fee_bps: float = 0.0
    paper_slippage_bps: float = 2.0
    max_fill_fraction: float = 1.0
    simulated_delay_ms: int = 0


class NewsConfig(BaseModel):
    cache_ttl_seconds: int = 300
    request_timeout_seconds: int = 10
    max_items_per_feed: int = 20
    cluster_window_hours: int = 12
    min_corroborating_sources: int = 2
    max_event_age_hours: int = 48
    already_reacted_atr_multiplier: float = 1.5


class XConfig(BaseModel):
    enabled: bool = False  # reads are billed per post, so this is opt-in even with a token set
    token_env: str = "X_API_BEARER_TOKEN"
    queries: list[str] = Field(default_factory=lambda: [
        "(bitcoin OR $BTC) (ETF OR institutional OR regulation) -is:retweet lang:en",
        "(ethereum OR $ETH OR solana OR $SOL OR XRP) (exploit OR outage OR upgrade OR lawsuit) -is:retweet lang:en",
        "(\"Federal Reserve\" OR FOMC OR ECB) (rate OR inflation) -is:retweet lang:en",
        "(sanctions OR tariffs OR escalation) (markets OR oil) -is:retweet lang:en",
        "(exchange) (hack OR halted OR withdrawals) (crypto OR bitcoin) -is:retweet lang:en",
    ])
    official_accounts: list[str] = Field(default_factory=lambda: ["federalreserve", "ecb", "SECGov", "CFTC", "USTreasury"])
    analyst_accounts: list[str] = Field(default_factory=list)
    influencer_accounts: list[str] = Field(default_factory=list)
    max_results: int = 25
    max_pages_per_query: int = 1
    max_posts_per_day: int = 500
    usd_per_post_read: float = 0.005  # X pay-per-use list price; check before relying on it


class ResearchConfig(BaseModel):
    universe_quote: str = "EUR"
    candidate_assets: list[str] = Field(
        default_factory=lambda: ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LINK", "AVAX", "DOT", "LTC", "BCH"]
    )
    x: XConfig = Field(default_factory=XConfig)
    interval_seconds: int = 300
    disabled_sources: list[str] = Field(default_factory=list)
    max_article_events_per_cycle: int = 5


class MarketConfig(BaseModel):
    candle_cache_ttl_seconds: int = 300
    candle_interval_minutes: int = 60
    candle_history_limit: int = 220
    allow_public_ohlcv_warmup: bool = True
    min_candles_for_full_indicators: int = 50


class AIConfig(BaseModel):
    enabled: bool = True
    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    triage_model: str = "qwen2.5:1.5b"
    reasoning_model: str = "gemma4:12b"
    request_timeout_seconds: int = 25
    min_impact_for_deep_analysis: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"


class StrategyConfig(BaseModel):
    active_version: str = "v1.0.0"
    min_confidence_to_propose: float = 0.58
    min_risk_reward_ratio: float = 1.6
    stop_loss_atr_multiplier: float = 1.5
    take_profit_atr_multiplier: float = 2.8
    require_technical_confirmation: bool = True
    block_headline_only_trades: bool = True
    rsi_oversold: float = 35.0
    rsi_overbought: float = 68.0
    target_risk_per_trade_pct: float = 1.0


class StorageConfig(BaseModel):
    database_path: str = "data/revolut_x_trader.db"
    emergency_stop_file: str = "data/EMERGENCY_STOP"
    log_file: str = "logs/trader.log"
    audit_log_file: str = "logs/audit.jsonl"


class DashboardConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8787
    auto_refresh_seconds: int = 15


class SupervisionConfig(BaseModel):
    worker_heartbeat_interval_seconds: int = 30
    worker_heartbeat_stale_seconds: int = 120
    research_stale_seconds: int = 900
    scan_freshness_seconds: int = 600
    restart_base_backoff_seconds: int = 15
    restart_max_backoff_seconds: int = 300
    max_consecutive_restarts: int = 5
    degraded_backoff_seconds: int = 120


class PaperAccountConfig(BaseModel):
    account_id: str
    label: str = ""
    starting_capital_eur: float
    target_risk_per_trade_pct: float = 0.5
    max_position_pct: float = 20.0
    max_total_exposure_pct: float = 70.0
    max_concurrent_positions: int = 3
    max_daily_loss_pct: float = 2.0


class FxConfig(BaseModel):
    fx_spread_bps: float = 15.0
    cache_ttl_seconds: int = 300
    max_rate_age_seconds: int = 86400
    request_timeout_seconds: float = 6.0


class ExecutionRulesConfig(BaseModel):
    min_order_eur: float = 10.0
    qty_steps: dict[str, float] = Field(
        default_factory=lambda: {"BTC": 0.00001, "ETH": 0.0001, "SOL": 0.001, "XRP": 0.1}
    )
    fee_rounding_decimals: int = 4
    taker_fee_bps: float = 9.0
    maker_fee_bps: float = 0.0
    slippage_bps: float = 2.0
    max_spread_pct: float = 0.35
    max_cost_to_risk_ratio: float = 0.35
    cooldown_seconds: int = 300
    max_fill_fraction: float = 1.0


class MacroEngineConfig(BaseModel):
    min_net_ev_pct: float = 0.30
    require_ai_reasoning: bool = True
    max_snapshot_age_seconds: int = 120
    require_bid_ask_for_paper_fill: bool = True
    max_correlated_event_exposure_pct: float = 25.0
    # Positions whose 30-day correlation is at least the threshold share one exposure budget.
    max_correlated_price_exposure_pct: float = 40.0
    correlation_threshold: float = 0.8
    max_event_horizon_hours: int = 168
    prompt_version: str = "macro_committee_v2"
    min_ai_confidence: float = 0.50
    min_source_reliability: float = 0.70
    entry_window_hours: int = 6              # a thesis may only be entered this soon after forming
    max_new_analyses_per_cycle: int = 3      # bounds local reasoning time per tick
    require_red_team_challenge: bool = True  # second call to the SAME reasoning model
    reasoning_timeout_seconds: int = 420
    reasoning_num_ctx: int = 12288


class DualPaperConfig(BaseModel):
    enabled: bool = True
    strategy_name: str = "PAPER_NEWS_MACRO_V1"
    session_days: int = 7
    base_currency: str = "EUR"
    pairs: list[str] = Field(default_factory=lambda: ["BTC-EUR", "ETH-EUR", "SOL-EUR", "XRP-EUR"])
    reports_dir: str = "data/reports/daily"
    macro_engine: MacroEngineConfig = Field(default_factory=MacroEngineConfig)
    accounts: dict[str, PaperAccountConfig] = Field(
        default_factory=lambda: {
            "PAPER_LARGE": PaperAccountConfig(
                account_id="PAPER_LARGE",
                label="PAPER LARGE (Benchmark)",
                starting_capital_eur=10000.0,
            ),
            "PAPER_SMALL": PaperAccountConfig(
                account_id="PAPER_SMALL",
                label="PAPER SMALL (Limited Capital)",
                starting_capital_eur=500.0,
            ),
        }
    )
    fx: FxConfig = Field(default_factory=FxConfig)
    execution_rules: ExecutionRulesConfig = Field(default_factory=ExecutionRulesConfig)


class ClaudeConfig(BaseModel):
    """Optional paid research provider (PAPER_CLAUDE_OPUS_V1, shadow only). The API key comes from ANTHROPIC_API_KEY."""

    max_budget_usd: float = Field(default=0.0, ge=0)  # lifetime total of the ledger; 0 switches paid calls off
    max_tokens_per_event: int = Field(default=80_000, gt=0)
    max_output_tokens: int = Field(default=8_000, ge=1_000, le=20_000)  # thinking included
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_events_per_pass: int = Field(default=3, ge=1)
    max_event_age_hours: float = Field(default=6.0, gt=0)
    committee: bool = False  # three more calls per event


class AppConfig(BaseModel):
    mode: OperatingMode = "RESEARCH"
    allowed_pairs: list[str] = Field(
        default_factory=lambda: ["BTC-EUR", "ETH-EUR", "SOL-EUR", "XRP-EUR", "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"]
    )
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    live_trading: LiveTradingConfig = Field(default_factory=LiveTradingConfig)
    live_risk_limits: LiveRiskLimits = Field(default_factory=LiveRiskLimits)
    paper_risk_limits: PaperRiskLimits = Field(default_factory=PaperRiskLimits)
    news: NewsConfig = Field(default_factory=NewsConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    market: MarketConfig = Field(default_factory=MarketConfig)
    ai: AIConfig = Field(default_factory=AIConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    supervision: SupervisionConfig = Field(default_factory=SupervisionConfig)
    dual_paper: DualPaperConfig = Field(default_factory=DualPaperConfig)
    claude: ClaudeConfig = Field(default_factory=ClaudeConfig)
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @model_validator(mode="after")
    def validate_pairs(self) -> "AppConfig":
        self.allowed_pairs = [p.upper().strip() for p in self.allowed_pairs if p.strip()]
        if not self.allowed_pairs:
            raise ValueError("allowed_pairs cannot be empty.")
        return self

    def resolve_path(self, relative_or_abs: str) -> Path:
        p = Path(relative_or_abs)
        return p if p.is_absolute() else (self.project_root / p)

    def live_activation_blockers(self) -> list[str]:
        blockers: list[str] = []
        if not self.live_trading.enabled:
            blockers.append("live_trading.enabled is false in config/trading_config.yaml")
        if not self.live_trading.user_acknowledged_risks:
            blockers.append("live_trading.user_acknowledged_risks is false in config/trading_config.yaml")
        for key in self.live_risk_limits.missing_required_limits():
            blockers.append(f"live_risk_limits.{key} must be explicitly set (> 0) by user")
        return blockers

    def can_enable_live_mode(self) -> bool:
        return len(self.live_activation_blockers()) == 0


def load_config(config_path: Optional[Path | str] = None) -> AppConfig:
    root = Path(__file__).resolve().parent.parent
    path = Path(config_path) if config_path else (root / "config" / "trading_config.yaml")
    data: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid YAML root in {path}")
        data = raw
    data["project_root"] = root
    return AppConfig.model_validate(data)
