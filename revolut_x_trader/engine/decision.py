import hashlib
from typing import Optional

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import (
    MarketOutlook,
    MarketSnapshot,
    NewsEvent,
    TechnicalAnalysis,
    TradeProposal,
    utc_now_iso,
)


def _make_idempotency_key(pair: str, side: str, entry_price: float, strategy_version: str) -> str:
    # Buckets price to 0.5% grid so repeated ticks of the same setup deduplicate cleanly
    bucket = round(entry_price / max(entry_price * 0.005, 1e-6))
    basis = f"{pair.upper()}|{side.upper()}|{bucket}|{strategy_version}|{utc_now_iso()[:13]}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:20]


class TradingDecisionEngine:
    """Combines verified news intelligence with technical indicators.

    NON-NEGOTIABLE INVARIANT: A news headline alone MUST NEVER trigger an order.
    Technical confirmation is strictly required before proposing any trade.
    """

    def __init__(self, config: AppConfig):
        self.config = config

    def build_market_outlook(
        self,
        technicals_by_pair: dict[str, TechnicalAnalysis],
        news_events: list[NewsEvent],
        correlations: dict[str, dict[str, float]],
    ) -> MarketOutlook:
        pair_regimes = {p: ta.trend for p, ta in technicals_by_pair.items()}
        tech_scores = [ta.technical_score for ta in technicals_by_pair.values() if ta.candle_count > 0]
        avg_tech = sum(tech_scores) / len(tech_scores) if tech_scores else 0.0

        confirmed_news = [e for e in news_events if e.confirmed]
        weighted_news = (
            sum(e.impact_score * e.confidence for e in confirmed_news) / max(1, len(confirmed_news))
            if confirmed_news
            else 0.0
        )

        combined = avg_tech * 0.65 + weighted_news * 0.35
        if combined >= 0.18:
            regime = "BULLISH"
        elif combined <= -0.18:
            regime = "BEARISH"
        else:
            regime = "NEUTRAL"

        confidence = round(min(0.95, 0.45 + abs(combined) * 0.55), 3)
        summary = (
            f"Combined outlook is {regime} (tech={avg_tech:+.2f}, confirmed_news={weighted_news:+.2f}, "
            f"{len(confirmed_news)} confirmed events across {len(technicals_by_pair)} pairs)."
        )
        return MarketOutlook(
            regime=regime,  # type: ignore[arg-type]
            confidence=confidence,
            summary=summary,
            pair_regimes=dict(pair_regimes),
            correlations=correlations,
        )

    def _compute_position_size_quote(self, mode: str, entry_price: float, stop_loss: float, equity_usd: float) -> float:
        if mode == "LIVE":
            max_trade = self.config.live_risk_limits.max_trade_amount_usd or 0.0
        else:
            max_trade = self.config.paper_risk_limits.max_trade_amount_usd

        if max_trade <= 0 or entry_price <= 0:
            return 0.0

        stop_distance_pct = abs(entry_price - stop_loss) / entry_price
        if stop_distance_pct <= 0.001:
            return round(min(max_trade, equity_usd * 0.05), 2)

        risk_budget = equity_usd * (self.config.strategy.target_risk_per_trade_pct / 100.0)
        raw_size = risk_budget / stop_distance_pct
        return round(max(10.0, min(max_trade, raw_size)), 2)

    def evaluate_pair(
        self,
        pair: str,
        mode: str,
        ta: TechnicalAnalysis,
        snapshot: Optional[MarketSnapshot],
        news_events: list[NewsEvent],
        equity_usd: float = 10000.0,
    ) -> Optional[TradeProposal]:
        asset = pair.upper().split("-")[0]
        entry_price = snapshot.last_price if snapshot and snapshot.last_price > 0 else ta.current_price
        if entry_price <= 0:
            return None

        # Gather ONLY confirmed news affecting this asset (never trade on unverified rumors)
        relevant_news = [
            e for e in news_events
            if e.confirmed and (asset in e.affected_assets or len(e.affected_assets) >= 3)
        ]
        news_score = (
            sum(e.impact_score * e.confidence for e in relevant_news) / len(relevant_news)
            if relevant_news
            else 0.0
        )

        # RULE: Headline alone MUST NEVER trigger an order
        if self.config.strategy.require_technical_confirmation and not ta.technical_confirmed:
            return None

        # RULE: Refuse to propose when strategy signals conflict without explicit resolution
        if ta.conflicts or ta.strategy_mode == "NO_TRADE_CONFLICT":
            return None

        if ta.trend == "NEUTRAL":
            return None

        # Check liquidity/spread filter when browser order book spread is available
        max_spread = (
            self.config.live_risk_limits.max_spread_pct
            if mode == "LIVE"
            else self.config.paper_risk_limits.max_spread_pct
        )
        if ta.spread_pct is not None and ta.spread_pct > max_spread:
            return None

        # Determine directional alignment between technicals & confirmed macro/crypto news
        if ta.trend == "BULLISH":
            # Block longs if strongly bearish confirmed news contradicts the signal
            if news_score <= -0.35:
                return None
            side = "BUY"
            raw_conf = 0.50 + abs(ta.technical_score) * 0.35 + max(0.0, news_score) * 0.20
            # Penalize chasing an already-reacted headline move
            if any(e.already_reacted and e.sentiment == "BULLISH" for e in relevant_news):
                raw_conf -= 0.12
            if ta.spread_pct is None or ta.spread_pct <= 0.1:
                raw_conf += 0.05
        else:
            if news_score >= 0.35:
                return None
            side = "SELL"
            raw_conf = 0.50 + abs(ta.technical_score) * 0.35 + max(0.0, -news_score) * 0.20
            if any(e.already_reacted and e.sentiment == "BEARISH" for e in relevant_news):
                raw_conf -= 0.12

        confidence = round(max(0.0, min(0.95, raw_conf)), 3)
        if confidence < self.config.strategy.min_confidence_to_propose:
            return None

        # Calculate ATR-based stop loss & take profit targets
        atr_val = ta.atr_14 if ta.atr_14 and ta.atr_14 > 0 else entry_price * 0.015
        sl_dist = atr_val * self.config.strategy.stop_loss_atr_multiplier
        tp_dist = atr_val * self.config.strategy.take_profit_atr_multiplier

        if side == "BUY":
            stop_loss = round(max(entry_price * 0.5, entry_price - sl_dist), 6)
            target = round(entry_price + tp_dist, 6)
            risk_reward = (target - entry_price) / max(1e-9, entry_price - stop_loss)
        else:
            stop_loss = round(entry_price + sl_dist, 6)
            target = round(max(entry_price * 0.1, entry_price - tp_dist), 6)
            risk_reward = (entry_price - target) / max(1e-9, stop_loss - entry_price)

        if risk_reward < self.config.strategy.min_risk_reward_ratio:
            return None

        order_type = self.config.live_trading.prefer_order_type if mode == "LIVE" else "limit"
        fee_bps = (
            self.config.live_trading.default_maker_fee_bps
            if order_type == "limit"
            else self.config.live_trading.default_taker_fee_bps
        )
        size_quote = self._compute_position_size_quote(mode, entry_price, stop_loss, equity_usd)
        if size_quote <= 0:
            # Even in RESEARCH mode display a nominal planning size (0 when LIVE limits unset)
            if mode == "LIVE":
                return None
            size_quote = min(100.0, self.config.paper_risk_limits.max_trade_amount_usd)

        size_base = round(size_quote / entry_price, 8)
        expected_fees = round(size_quote * (fee_bps / 10000.0) * 2.0, 4)  # round-trip estimate

        supporting_titles = [
            f"[{', '.join(e.corroborating_sources)}] {e.headline}" for e in relevant_news[:4]
        ]
        supporting_ids = [e.id for e in relevant_news[:4]]
        tech_summary = "; ".join(ta.confirmation_notes[:4]) or f"{ta.trend} technical score {ta.technical_score:+.2f}"

        invalidation = [
            f"Price crosses stop-loss level {stop_loss:.4f}",
            "Opposite confirmed high-impact macro/regulatory event emerges",
            f"Spread widens above {max_spread:.2f}% or liquidity drops sharply",
            "Revolut X UI drift or price staleness detected before execution",
        ]

        return TradeProposal(
            pair=pair.upper(),
            side=side,  # type: ignore[arg-type]
            order_type=order_type,  # type: ignore[arg-type]
            entry_price=round(entry_price, 6),
            trade_size_quote=size_quote,
            trade_size_base=size_base,
            expected_target=target,
            stop_loss=stop_loss,
            expected_fees=expected_fees,
            expected_risk_reward=round(risk_reward, 2),
            supporting_news=supporting_titles,
            supporting_news_ids=supporting_ids,
            technical_confirmation=tech_summary,
            reason=(
                f"{side} {pair} ({order_type}): technical score {ta.technical_score:+.2f} confirmed with "
                f"{len(relevant_news)} verified news event(s) (news score {news_score:+.2f})."
            ),
            confidence_score=confidence,
            invalidation_conditions=invalidation,
            strategy_version=self.config.strategy.active_version,
            idempotency_key=_make_idempotency_key(pair, side, entry_price, self.config.strategy.active_version),
        )
