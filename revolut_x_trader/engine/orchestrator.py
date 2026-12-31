import json
import logging
from typing import Any, Optional

from revolut_x_trader.browser.bridge import AntigravityNativeBrowserAdapter, PaperBrowserExecutionAdapter
from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.decision import TradingDecisionEngine
from revolut_x_trader.engine.lifecycle import OrderLifecycleManager
from revolut_x_trader.evaluation.evaluator import PerformanceEvaluator
from revolut_x_trader.market.data_feed import MarketDataFeed
from revolut_x_trader.market.indicators import analyze_technicals, compute_correlations
from revolut_x_trader.models import MarketSnapshot, PortfolioState, TechnicalAnalysis, new_id, utc_now_iso
from revolut_x_trader.news.analyzer import NewsAnalyzer
from revolut_x_trader.news.collector import NewsCollector
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.orchestrator")


class TradingOrchestrator:
    """Coordinates news intelligence, market indicators, risk guardrails, and lifecycle execution."""

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db
        self.news_collector = NewsCollector(config, db)
        self.news_analyzer = NewsAnalyzer(config, db)
        self.market_feed = MarketDataFeed(config, db)
        self.decision_engine = TradingDecisionEngine(config)
        self.risk_manager = RiskManager(config, db)
        self.browser_adapter = AntigravityNativeBrowserAdapter(config, db)
        self.paper_adapter = PaperBrowserExecutionAdapter(config, db)
        self.lifecycle = OrderLifecycleManager(
            db,
            browser_adapter=self.browser_adapter,
            max_slippage_pct=config.live_risk_limits.max_slippage_pct,
        )
        self.evaluator = PerformanceEvaluator(db)

    def _current_portfolio(self, mode: str) -> PortfolioState:
        if mode == "LIVE":
            latest = self.db.get_latest_portfolio(mode="LIVE")
            if latest:
                return latest
            return PortfolioState(mode="LIVE", source="revolut_x_browser", authenticated=False)
        return self.paper_adapter.get_portfolio_state()

    def run_cycle(
        self,
        mode: Optional[str] = None,
        skip_news_fetch: bool = False,
        use_ai: bool = True,
        owner_id: Optional[str] = None,
    ) -> dict[str, Any]:
        lock_owner = owner_id or new_id("cycle")
        if not self.db.acquire_lock("trading_cycle", lock_owner, ttl_seconds=120):
            return {
                "timestamp": utc_now_iso(),
                "skipped": True,
                "reason": "Another trading cycle holds the distributed lock.",
            }

        try:
            active_mode = (mode or self.db.get_state("active_mode", "") or self.config.mode).upper()
            if active_mode not in ("RESEARCH", "PAPER", "LIVE"):
                active_mode = "RESEARCH"
            self.db.set_state("active_mode", active_mode)
            self.db.set_state("last_cycle_at", utc_now_iso())

            stopped, stop_reason = self.risk_manager.is_emergency_stopped()
            report: dict[str, Any] = {
                "timestamp": utc_now_iso(),
                "mode": active_mode,
                "emergency_stop": stopped,
                "emergency_stop_reason": stop_reason,
                "news_count": 0,
                "confirmed_news_count": 0,
                "pairs_analyzed": [],
                "proposals": [],
                "executed_orders": [],
                "queued_browser_jobs": [],
                "recovery_actions": [],
            }

            # Recover any uncertain in-flight LIVE orders before proposing new trades
            if active_mode == "LIVE":
                report["recovery_actions"] = self.lifecycle.recover_in_flight_orders(mode="LIVE")

            # 1. Gather & analyze market history + latest Revolut X browser snapshots
            candles_by_pair: dict[str, list] = {}
            snapshots_by_pair: dict[str, Optional[MarketSnapshot]] = {}
            technicals_by_pair: dict[str, TechnicalAnalysis] = {}
            recent_returns_pct: dict[str, float] = {}

            for pair in self.config.allowed_pairs:
                candles = self.market_feed.fetch_public_ohlcv_warmup(pair)
                snap = self.market_feed.get_latest_browser_snapshot(pair)
                candles_by_pair[pair] = candles
                snapshots_by_pair[pair] = snap
                if len(candles) >= 2 and candles[-2].close > 0:
                    recent_returns_pct[pair] = ((candles[-1].close - candles[-2].close) / candles[-2].close) * 100.0
                ta = analyze_technicals(
                    pair,
                    candles,
                    snapshot=snap,
                    rsi_oversold=self.config.strategy.rsi_oversold,
                    rsi_overbought=self.config.strategy.rsi_overbought,
                )
                technicals_by_pair[pair] = ta
                report["pairs_analyzed"].append(ta.model_dump())

            correlations = compute_correlations(candles_by_pair)

            # 2. Global news intelligence (with ETag/Last-Modified cache & HTTP 429 cooldown)
            if not skip_news_fetch:
                raw_items, source_status = self.news_collector.collect_all()
                news_events = self.news_analyzer.analyze_items(
                    raw_items,
                    recent_returns_pct=recent_returns_pct,
                    candles_by_pair=candles_by_pair,
                    use_ai=use_ai,
                )
                report["news_source_status"] = source_status
            else:
                news_events = self.db.list_news_events(limit=50)

            report["news_count"] = len(news_events)
            report["confirmed_news_count"] = len([e for e in news_events if e.confirmed])

            # 3. AI Outlook
            outlook = self.decision_engine.build_market_outlook(technicals_by_pair, news_events, correlations)
            self.db.set_state("latest_outlook_json", outlook.model_dump_json())
            self.db.set_state("latest_technicals_json", json.dumps({p: ta.model_dump() for p, ta in technicals_by_pair.items()}))
            report["outlook"] = outlook.model_dump()

            # 4. Generate predictions & evaluate historical ones
            for pair, ta in technicals_by_pair.items():
                if ta.current_price > 0 and ta.candle_count >= 20:
                    self.db.save_prediction(
                        pred_id=new_id("pred"),
                        pair=pair,
                        predicted_direction=ta.trend,
                        reference_price=ta.current_price,
                        horizon_hours=4,
                        confidence=round(min(0.9, 0.45 + abs(ta.technical_score) * 0.45), 3),
                        basis_summary=f"EMA/RSI/MACD trend={ta.trend} mode={ta.strategy_mode} score={ta.technical_score:+.2f}",
                    )
            report["evaluated_predictions"] = len(self.evaluator.evaluate_pending_predictions())

            # 5. Portfolio state
            portfolio = self._current_portfolio(active_mode)
            equity = portfolio.total_equity_usd if portfolio.total_equity_usd > 0 else self.config.paper_risk_limits.paper_starting_balance_usd

            # 6. Proposals + deterministic risk evaluation + strict lifecycle execution
            for pair in self.config.allowed_pairs:
                ta = technicals_by_pair[pair]
                snap = snapshots_by_pair[pair]
                proposal = self.decision_engine.evaluate_pair(
                    pair=pair,
                    mode=active_mode,
                    ta=ta,
                    snapshot=snap,
                    news_events=news_events,
                    equity_usd=equity,
                )
                if not proposal:
                    continue

                decision = self.risk_manager.evaluate_proposal(
                    proposal=proposal,
                    mode=active_mode,
                    snapshot=snap,
                    portfolio=portfolio,
                )
                if decision.approved:
                    if active_mode == "PAPER" and snap is not None:
                        order, trade = self.paper_adapter.execute_proposal(proposal, snap)
                        if order.status in ("FILLED", "PARTIALLY_FILLED"):
                            proposal.status = "EXECUTED"
                            if trade is not None:
                                self.evaluator.evaluate_trade(trade)
                            portfolio = self._current_portfolio(active_mode)
                            report["executed_orders"].append({
                                "order": order.model_dump(),
                                "trade": trade.model_dump() if trade else None,
                            })
                        elif order.status == "OPEN":
                            proposal.status = "SUBMITTED"
                            report["executed_orders"].append({"order": order.model_dump(), "trade": None})
                        else:
                            proposal.status = "REJECTED"
                            proposal.rejection_reasons = [order.error_message or "Paper order rejected"]
                    elif active_mode == "LIVE":
                        # Two-phase LIVE flow: atomic reserve -> PREVIEW_PENDING (NEVER skip preview!)
                        created, order = self.lifecycle.reserve_proposal(proposal, mode="LIVE")
                        if created:
                            order, preview_job = self.lifecycle.queue_preview(order, proposal)
                            report["queued_browser_jobs"].append(preview_job.model_dump())
                        else:
                            proposal.status = "SKIPPED"
                            proposal.rejection_reasons = [f"Duplicate idempotency key (existing order {order.id})"]
                else:
                    proposal.status = "REJECTED" if active_mode != "RESEARCH" else "PROPOSED"
                    proposal.rejection_reasons = decision.reasons

                self.db.save_signal(proposal)
                report["proposals"].append(proposal.model_dump())

            self.db.log_event(
                "orchestrator",
                f"Cycle complete mode={active_mode} news={report['news_count']} proposals={len(report['proposals'])} executed={len(report['executed_orders'])}",
            )
            return report
        finally:
            self.db.release_lock("trading_cycle", lock_owner)
