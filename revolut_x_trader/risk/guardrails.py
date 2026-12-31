from datetime import datetime, timedelta, timezone
from typing import Optional

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import MarketSnapshot, PortfolioState, RiskDecision, TradeProposal
from revolut_x_trader.storage.db import Database


class RiskManager:
    """Hard deterministic fail-closed risk guardrails.

    Cannot be overridden by AI reasoning or strategy updates.
    """

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db
        self.stop_file = config.resolve_path(config.storage.emergency_stop_file)

    # --- Emergency STOP controls ---
    def is_emergency_stopped(self) -> tuple[bool, str]:
        if self.stop_file.exists():
            reason = self.stop_file.read_text(encoding="utf-8").strip() or "EMERGENCY_STOP sentinel file active"
            return True, reason
        if self.db.get_state("emergency_stop", "false") == "true":
            return True, self.db.get_state("emergency_stop_reason", "Emergency stop enabled")
        return False, ""

    def trigger_emergency_stop(self, reason: str = "Manual emergency stop triggered") -> None:
        self.stop_file.parent.mkdir(parents=True, exist_ok=True)
        self.stop_file.write_text(reason, encoding="utf-8")
        self.db.set_state("emergency_stop", "true")
        self.db.set_state("emergency_stop_reason", reason)
        self.db.log_event("risk", f"EMERGENCY STOP ACTIVATED: {reason}", level="CRITICAL")

    def clear_emergency_stop(self) -> None:
        if self.stop_file.exists():
            self.stop_file.unlink()
        self.db.set_state("emergency_stop", "false")
        self.db.set_state("emergency_stop_reason", "")
        self.db.log_event("risk", "Emergency stop cleared by user", level="WARNING")

    # --- Hard evaluation ---
    def evaluate_proposal(
        self,
        proposal: TradeProposal,
        mode: str,
        snapshot: Optional[MarketSnapshot],
        portfolio: PortfolioState,
        is_withdrawal_or_transfer: bool = False,
    ) -> RiskDecision:
        reasons: list[str] = []
        checked: list[str] = []

        # 1. Withdrawal / external transfer hard block
        checked.append("block_withdrawals")
        if is_withdrawal_or_transfer or self.config.live_risk_limits.allow_withdrawals:
            reasons.append("Withdrawals and external transfers are permanently forbidden.")
            return RiskDecision(approved=False, reasons=reasons, checked_rules=checked)

        # 2. Emergency stop check
        checked.append("emergency_stop")
        stopped, stop_reason = self.is_emergency_stopped()
        if stopped:
            reasons.append(f"Emergency STOP active: {stop_reason}")
            return RiskDecision(approved=False, reasons=reasons, checked_rules=checked)

        # 3. Mode gating
        checked.append("mode_gate")
        if mode == "RESEARCH":
            reasons.append("RESEARCH mode blocks all order execution.")
            return RiskDecision(approved=False, reasons=reasons, checked_rules=checked)

        if mode == "LIVE":
            blockers = self.config.live_activation_blockers()
            if blockers:
                reasons.extend(blockers)
                return RiskDecision(approved=False, reasons=reasons, checked_rules=checked)

            # 4. UI drift lock (LIVE only)
            checked.append("ui_drift_lock")
            if self.db.get_state("ui_drift_detected", "false") == "true" or (snapshot and snapshot.ui_drift_detected):
                reasons.append("UI drift detected on Revolut X — LIVE trading suspended until selectors are verified.")
                return RiskDecision(approved=False, reasons=reasons, checked_rules=checked)

            # 5. Browser authentication check (LIVE only)
            checked.append("browser_auth")
            if self.db.get_state("browser_authenticated", "false") != "true":
                reasons.append("Revolut X browser session is not authenticated.")
                return RiskDecision(approved=False, reasons=reasons, checked_rules=checked)

            max_trade = float(self.config.live_risk_limits.max_trade_amount_usd or 0.0)
            max_daily_loss = float(self.config.live_risk_limits.max_daily_loss_usd or 0.0)
            max_exposure = float(self.config.live_risk_limits.max_total_exposure_usd or 0.0)
            max_open_pos = int(self.config.live_risk_limits.max_open_positions or 0)
            max_slippage = self.config.live_risk_limits.max_slippage_pct
            max_spread = self.config.live_risk_limits.max_spread_pct
            max_price_age = self.config.live_risk_limits.max_price_age_seconds
            cooldown = self.config.live_risk_limits.duplicate_order_cooldown_seconds
        else:
            max_trade = self.config.paper_risk_limits.max_trade_amount_usd
            max_daily_loss = self.config.paper_risk_limits.max_daily_loss_usd
            max_exposure = self.config.paper_risk_limits.max_total_exposure_usd
            max_open_pos = self.config.paper_risk_limits.max_open_positions
            max_slippage = self.config.paper_risk_limits.max_slippage_pct
            max_spread = self.config.paper_risk_limits.max_spread_pct
            max_price_age = self.config.paper_risk_limits.max_price_age_seconds
            cooldown = self.config.paper_risk_limits.duplicate_order_cooldown_seconds

        # 6. Pair whitelist
        checked.append("allowed_pair")
        if proposal.pair.upper() not in self.config.allowed_pairs:
            reasons.append(f"Pair {proposal.pair} is not in allowed_pairs whitelist.")

        # 7. Snapshot existence, exact pair match, and freshness
        checked.append("price_freshness")
        if snapshot is None:
            reasons.append(f"No Revolut X browser price snapshot available for {proposal.pair}.")
        else:
            if snapshot.pair.upper() != proposal.pair.upper():
                reasons.append(f"Snapshot pair mismatch: {snapshot.pair} != {proposal.pair}.")
            try:
                snap_dt = datetime.fromisoformat(snapshot.timestamp.replace("Z", "+00:00"))
                if snap_dt.tzinfo is None:
                    snap_dt = snap_dt.replace(tzinfo=timezone.utc)
                age_sec = (datetime.now(timezone.utc) - snap_dt).total_seconds()
                if age_sec > max_price_age:
                    reasons.append(f"Stale price snapshot ({age_sec:.1f}s > {max_price_age}s limit).")
            except Exception:
                reasons.append("Invalid snapshot timestamp; cannot verify price freshness.")

            # 8. Spread & slippage checks
            checked.append("spread_and_slippage")
            if snapshot.spread_pct is not None and snapshot.spread_pct > max_spread:
                reasons.append(f"Spread {snapshot.spread_pct:.3f}% exceeds max {max_spread:.3f}%.")
            if snapshot.last_price > 0 and proposal.entry_price > 0:
                slip = abs(snapshot.last_price - proposal.entry_price) / proposal.entry_price * 100.0
                if slip > max_slippage:
                    reasons.append(f"Slippage {slip:.3f}% exceeds max {max_slippage:.3f}%.")

        # 9. Duplicate order prevention
        checked.append("duplicate_order_prevention")
        if proposal.idempotency_key:
            since = (datetime.now(timezone.utc) - timedelta(seconds=cooldown)).isoformat()
            dup = self.db.find_recent_order_by_key(proposal.idempotency_key, since)
            if dup:
                reasons.append(f"Duplicate order blocked (existing order {dup.id}, status={dup.status}).")

        # 10. Hard sizing, daily loss, open positions, exposure limits
        checked.append("hard_limits")
        if proposal.trade_size_quote > max_trade:
            reasons.append(f"Trade size ${proposal.trade_size_quote:.2f} exceeds max_trade_amount_usd (${max_trade:.2f}).")

        if portfolio.realized_pnl_today_usd <= -abs(max_daily_loss):
            reasons.append(
                f"Daily loss limit reached (realized today ${portfolio.realized_pnl_today_usd:.2f} <= -${max_daily_loss:.2f})."
            )

        if proposal.side == "BUY":
            open_pos_count = len([p for p in portfolio.positions if p.quantity_base > 0])
            already_holding = any(p.pair.upper() == proposal.pair.upper() and p.quantity_base > 0 for p in portfolio.positions)
            if not already_holding and open_pos_count >= max_open_pos:
                reasons.append(f"Max open positions reached ({open_pos_count}/{max_open_pos}).")
            projected_exposure = portfolio.total_exposure_usd + proposal.trade_size_quote
            if projected_exposure > max_exposure:
                reasons.append(
                    f"Projected exposure ${projected_exposure:.2f} exceeds max_total_exposure_usd (${max_exposure:.2f})."
                )
            if proposal.trade_size_quote + proposal.expected_fees > portfolio.cash_quote_usd:
                reasons.append(
                    f"Insufficient cash balance (${portfolio.cash_quote_usd:.2f} < ${proposal.trade_size_quote + proposal.expected_fees:.2f})."
                )

        # 11. Risk-reward floor
        checked.append("min_risk_reward")
        if proposal.expected_risk_reward < self.config.strategy.min_risk_reward_ratio:
            reasons.append(
                f"Risk/Reward {proposal.expected_risk_reward:.2f} below minimum {self.config.strategy.min_risk_reward_ratio:.2f}."
            )

        return RiskDecision(approved=len(reasons) == 0, reasons=reasons, checked_rules=checked)
