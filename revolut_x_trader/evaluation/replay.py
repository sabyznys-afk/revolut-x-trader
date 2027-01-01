"""Run the recorded-thesis replay once per paper account, with that account's own limits."""

from typing import Any

from revolut_x_trader.config import AppConfig
from revolut_x_trader.evaluation.event_backtester import EventDrivenBacktester
from revolut_x_trader.market.data_feed import MarketDataFeed
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.storage.db import Database

PRICE_SOURCE = "Kraken public hourly OHLC, recent cached bars only - see candles for the range (research only; not Revolut X observations)."


def run_account_backtests(config: AppConfig, db: Database, quote: str = "EUR", hold_hours: int = 72) -> dict[str, Any]:
    events = db.list_recent_news_events("1970-01-01", limit=100000)
    theses = db.list_investment_theses(limit=100000)
    feed = MarketDataFeed(config, db)
    quote = quote.upper()
    pairs = [p for p in Universe(config, db).active_pairs() if p.endswith(f"-{quote}")] or [
        p for p in config.allowed_pairs if p.endswith(f"-{quote}")
    ]
    candles = {p: feed.fetch_public_ohlcv_warmup(p) for p in pairs}
    rules, mcfg = config.dual_paper.execution_rules, config.dual_paper.macro_engine
    accounts: dict[str, Any] = {}
    for account_id, account in config.dual_paper.accounts.items():
        bt = EventDrivenBacktester(
            fee_bps=rules.taker_fee_bps, slippage_bps=rules.slippage_bps, fx_spread_bps=config.dual_paper.fx.fx_spread_bps,
            hold_hours=hold_hours, starting_capital_eur=account.starting_capital_eur,
            risk_per_trade_pct=account.target_risk_per_trade_pct, max_position_pct=account.max_position_pct,
            max_total_exposure_pct=account.max_total_exposure_pct, max_open_positions=account.max_concurrent_positions,
            max_daily_loss_pct=account.max_daily_loss_pct, stop_atr_multiplier=config.strategy.stop_loss_atr_multiplier,
            min_order_eur=rules.min_order_eur, max_correlated_exposure_pct=mcfg.max_correlated_price_exposure_pct,
            correlation_threshold=mcfg.correlation_threshold,
        )
        accounts[account_id] = bt.evaluate(events, candles, quote_currency=quote, theses=theses)
    coverage = {
        "events_stored": len(events),
        "theses_recorded": len(theses),
        "theses_with_stored_dossier": sum(1 for t in theses if db.get_latest_dossier(t.event_id)),
        "recorded_consensus_releases": len(db.list_expectations(limit=100000)),
        "candles": {p: {"bars": len(c), "from_ts": c[0].timestamp if c else None, "to_ts": c[-1].timestamp if c else None} for p, c in candles.items()},
    }
    return {"price_data_source": PRICE_SOURCE, "data_coverage": coverage, "accounts": accounts}
