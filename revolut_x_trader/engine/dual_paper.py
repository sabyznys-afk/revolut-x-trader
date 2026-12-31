"""Phase 3: Dual Paper Portfolio Engine (`PAPER_LARGE` €10,000 + `PAPER_SMALL` €500).

Both accounts run the exact same strategy (`PAPER_TREND_V1`) on the exact same
real-time Revolut X market observations, news intelligence, and signal timestamps,
while executing in completely isolated EUR-denominated ledgers with strictly
proportional account-specific risk limits.

HARD GUARANTEES:
- NEVER transfers balances, trade sizes, or positions between accounts.
- NEVER weakens risk limits or fabricates fills for the €500 account.
- NEVER assumes EUR == USD (1:1) or invents FX rates.
- NEVER submits real orders or unlocks LIVE mode.
- Resetting one account requires matching confirmation ID and never touches the other.
"""

import hashlib
import json
import math
from decimal import Decimal, ROUND_DOWN
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from revolut_x_trader.config import AppConfig, PaperAccountConfig
from revolut_x_trader.engine.decision import TradingDecisionEngine
from revolut_x_trader.market.data_feed import MarketDataFeed
from revolut_x_trader.market.fx import FxRateService, decompose_pnl_eur, quote_to_eur
from revolut_x_trader.market.indicators import analyze_technicals, compute_correlations
from revolut_x_trader.models import (
    FxRate,
    MarketSnapshot,
    PaperAccountOrder,
    PaperAccountPosition,
    PaperAccountRecord,
    PaperAccountTrade,
    PaperDecisionRecord,
    PaperEquityPoint,
    PaperSessionRecord,
    TechnicalAnalysis,
    TradeProposal,
    new_id,
    utc_now_iso,
)
from revolut_x_trader.news.analyzer import NewsAnalyzer
from revolut_x_trader.news.collector import NewsCollector
from revolut_x_trader.storage.db import Database


def _floor_to_step(qty: float, step: float) -> float:
    if step <= 0 or qty <= 0:
        return 0.0
    d_qty = Decimal(str(qty))
    d_step = Decimal(str(step))
    floored = (d_qty // d_step) * d_step
    return float(floored.quantize(d_step, rounding=ROUND_DOWN))


def _pair_quote_currency(pair: str) -> str:
    parts = pair.upper().split("-")
    return parts[1] if len(parts) > 1 else "EUR"


def _pair_base_asset(pair: str) -> str:
    return pair.upper().split("-")[0]


def _make_account_idem_key(account_id: str, signal_id: str, pair: str, side: str) -> str:
    raw = f"{account_id}|{signal_id}|{pair.upper()}|{side.upper()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class DualPaperEngine:
    def __init__(self, config: AppConfig, db: Database, fx_service: Optional[FxRateService] = None):
        self.config = config
        self.db = db
        self.fx = fx_service or FxRateService(config, db)
        self.market_feed = MarketDataFeed(config, db)
        self.news_collector = NewsCollector(config, db)
        self.news_analyzer = NewsAnalyzer(config, db)
        self.decision_engine = TradingDecisionEngine(config)
        self.ensure_initialized()

    def ensure_initialized(self) -> tuple[PaperSessionRecord, dict[str, PaperAccountRecord]]:
        session = self.db.get_active_paper_session()
        dp = self.config.dual_paper
        if not session:
            now = datetime.now(timezone.utc)
            session = PaperSessionRecord(
                strategy_name=dp.strategy_name,
                accounts=list(dp.accounts.keys()),
                started_at=now.isoformat(),
                ends_at=(now + timedelta(days=dp.session_days)).isoformat(),
                status="ACTIVE",
                notes="Simultaneous 7-day forward paper test: PAPER_LARGE (€10,000) vs PAPER_SMALL (€500).",
            )
            self.db.save_paper_session(session)

        accounts: dict[str, PaperAccountRecord] = {}
        for acct_id, acfg in dp.accounts.items():
            existing = self.db.get_paper_account(acct_id)
            if existing is None:
                existing = PaperAccountRecord(
                    account_id=acct_id,
                    label=acfg.label or acct_id,
                    session_id=session.id,
                    strategy_name=dp.strategy_name,
                    base_currency=dp.base_currency,
                    starting_capital_eur=acfg.starting_capital_eur,
                    cash_eur=acfg.starting_capital_eur,
                    peak_equity_eur=acfg.starting_capital_eur,
                )
                self.db.save_paper_account(existing)
                self.db.append_paper_equity_point(
                    PaperEquityPoint(
                        account_id=acct_id,
                        session_id=session.id,
                        equity_eur=acfg.starting_capital_eur,
                        cash_eur=acfg.starting_capital_eur,
                        invested_eur=0.0,
                        realized_pnl_eur=0.0,
                        unrealized_pnl_eur=0.0,
                        drawdown_pct=0.0,
                        fx_available=True,
                        fx_rate_used=1.0,
                    )
                )
            accounts[acct_id] = existing
        return session, accounts

    def _acct_cfg(self, account_id: str) -> PaperAccountConfig:
        if account_id not in self.config.dual_paper.accounts:
            raise KeyError(f"Unknown dual paper account_id: {account_id}")
        return self.config.dual_paper.accounts[account_id]

    def reset_account(self, account_id: str, confirm_account_id: str) -> PaperAccountRecord:
        if account_id != confirm_account_id:
            raise ValueError("Explicit confirmation required: confirm_account_id must exactly match account_id.")
        acfg = self._acct_cfg(account_id)
        session = self.db.get_active_paper_session()
        acct = self.db.reset_paper_account(
            account_id=account_id,
            confirm_account_id=confirm_account_id,
            starting_capital_eur=acfg.starting_capital_eur,
            label=acfg.label or account_id,
            strategy_name=self.config.dual_paper.strategy_name,
            session_id=session.id if session else None,
        )
        self.db.log_event("dual_paper", f"Account {account_id} reset to €{acfg.starting_capital_eur:.2f} by user", level="WARNING")
        return acct

    def _mark_positions_to_market(
        self,
        account_id: str,
        snapshots: dict[str, Optional[MarketSnapshot]],
        fx_rate: Optional[FxRate],
    ) -> tuple[float, float, float, bool]:
        """Returns (invested_eur, unrealized_pnl_eur, unrealized_fx_pnl_eur, all_fx_available)."""
        positions = self.db.list_paper_positions(account_id)
        invested_eur = 0.0
        unrealized_total = 0.0
        unrealized_fx_total = 0.0
        all_fx_ok = True
        now = utc_now_iso()

        for pos in positions:
            snap = snapshots.get(pos.pair) or self.db.get_latest_snapshot(pos.pair)
            curr_q = snap.last_price if (snap and snap.last_price > 0) else pos.current_price_quote
            curr_eur, _, _ = quote_to_eur(curr_q, pos.quote_currency, fx_rate, fx_spread_bps=0.0, direction="TO_EUR")
            if curr_eur is None:
                all_fx_ok = False
                curr_eur = pos.current_price_eur
                pos.updated_at = now
                self.db.upsert_paper_position(pos)
                invested_eur += pos.quantity_base * curr_eur
                continue

            exit_fx = fx_rate.rate if (pos.quote_currency == "USD" and fx_rate and fx_rate.available) else 1.0
            decomp = decompose_pnl_eur(
                qty_base=pos.quantity_base,
                entry_price_quote=pos.avg_entry_price_quote,
                exit_price_quote=curr_q,
                quote_currency=pos.quote_currency,
                entry_eur_usd_rate=pos.entry_eur_usd_rate,
                exit_eur_usd_rate=exit_fx,
            )
            pos.current_price_quote = round(curr_q, 6)
            pos.current_price_eur = round(curr_eur, 6)
            pos.unrealized_pnl_eur = decomp["gross_pnl_eur"]
            pos.unrealized_crypto_pnl_eur = decomp["crypto_pnl_eur"]
            pos.unrealized_fx_pnl_eur = decomp["fx_pnl_eur"]
            pos.updated_at = now
            self.db.upsert_paper_position(pos)

            invested_eur += pos.quantity_base * curr_eur
            unrealized_total += decomp["gross_pnl_eur"]
            unrealized_fx_total += decomp["fx_pnl_eur"]

        return round(invested_eur, 4), round(unrealized_total, 4), round(unrealized_fx_total, 4), all_fx_ok

    def _close_position(
        self,
        account: PaperAccountRecord,
        pos: PaperAccountPosition,
        exit_price_quote: float,
        fx_rate: Optional[FxRate],
        reason: str,
        signal_id: Optional[str] = None,
        qty_to_close: Optional[float] = None,
    ) -> Optional[PaperAccountTrade]:
        rules = self.config.dual_paper.execution_rules
        quote_ccy = pos.quote_currency.upper()
        if quote_ccy == "USD" and (fx_rate is None or not fx_rate.available):
            return None

        close_qty = min(pos.quantity_base, qty_to_close if qty_to_close is not None else pos.quantity_base)
        if close_qty <= 1e-12:
            return None

        slip_factor = rules.slippage_bps / 10000.0
        fill_q = exit_price_quote * (1.0 - slip_factor)
        gross_q = close_qty * fill_q
        net_eur, fx_cost_eur, _ = quote_to_eur(
            gross_q, quote_ccy, fx_rate, fx_spread_bps=self.config.dual_paper.fx.fx_spread_bps, direction="TO_EUR"
        )
        if net_eur is None:
            return None
        exit_fx = fx_rate.rate if (quote_ccy == "USD" and fx_rate and fx_rate.available) else 1.0
        fx_src = fx_rate.source if (quote_ccy == "USD" and fx_rate) else "native_eur"
        fee_eur = round(net_eur * (rules.taker_fee_bps / 10000.0), rules.fee_rounding_decimals)
        proceeds_eur = net_eur - fee_eur
        exit_eur_per_unit = round(fill_q / exit_fx, 6) if quote_ccy == "USD" else round(fill_q, 6)

        decomp = decompose_pnl_eur(
            qty_base=close_qty,
            entry_price_quote=pos.avg_entry_price_quote,
            exit_price_quote=fill_q,
            quote_currency=quote_ccy,
            entry_eur_usd_rate=pos.entry_eur_usd_rate,
            exit_eur_usd_rate=exit_fx,
            fee_eur=fee_eur,
            fx_cost_eur=fx_cost_eur,
        )
        entry_basis_eur = pos.avg_entry_price_eur * close_qty
        pnl_pct = (decomp["net_pnl_eur"] / entry_basis_eur * 100.0) if entry_basis_eur > 0 else 0.0
        now = utc_now_iso()

        idem = _make_account_idem_key(account.account_id, signal_id or new_id("exit"), pos.pair, "SELL")
        order = PaperAccountOrder(
            account_id=account.account_id,
            session_id=account.session_id,
            signal_id=signal_id,
            idempotency_key=idem,
            strategy_name=self.config.dual_paper.strategy_name,
            pair=pos.pair,
            quote_currency=quote_ccy,
            side="SELL",
            order_type="market",
            requested_qty_base=round(close_qty, 8),
            executed_qty_base=round(close_qty, 8),
            price_quote=round(fill_q, 6),
            price_eur=exit_eur_per_unit,
            fx_rate_used=exit_fx,
            fx_source=fx_src,
            notional_eur=round(net_eur, 4),
            fee_eur=fee_eur,
            fx_cost_eur=round(fx_cost_eur, 4),
            slippage_bps=rules.slippage_bps,
            status="FILLED",
            reason=reason,
            created_at=now,
        )
        self.db.save_paper_order(order)

        trade = PaperAccountTrade(
            account_id=account.account_id,
            order_id=order.id,
            signal_id=signal_id,
            strategy_name=self.config.dual_paper.strategy_name,
            pair=pos.pair,
            quote_currency=quote_ccy,
            side="SELL",
            quantity_base=round(close_qty, 8),
            entry_price_quote=pos.avg_entry_price_quote,
            exit_price_quote=round(fill_q, 6),
            entry_price_eur=pos.avg_entry_price_eur,
            exit_price_eur=exit_eur_per_unit,
            entry_fx_rate=pos.entry_eur_usd_rate,
            exit_fx_rate=exit_fx,
            fx_source=fx_src,
            notional_eur=round(net_eur, 4),
            fee_eur=fee_eur,
            fx_cost_eur=round(fx_cost_eur, 4),
            total_pnl_eur=decomp["net_pnl_eur"],
            crypto_pnl_eur=decomp["crypto_pnl_eur"],
            fx_pnl_eur=decomp["fx_pnl_eur"],
            pnl_pct=round(pnl_pct, 4),
            status="CLOSED",
            opened_at=pos.opened_at,
            closed_at=now,
            reason=reason,
        )
        self.db.save_paper_trade(trade)

        pos.quantity_base = round(max(0.0, pos.quantity_base - close_qty), 8)
        pos.cost_basis_eur = round(max(0.0, pos.avg_entry_price_eur * pos.quantity_base), 4)
        pos.updated_at = now
        self.db.upsert_paper_position(pos)

        account.cash_eur = round(account.cash_eur + proceeds_eur, 4)
        account.total_fees_eur = round(account.total_fees_eur + fee_eur, 4)
        account.total_fx_costs_eur = round(account.total_fx_costs_eur + fx_cost_eur, 4)
        account.realized_pnl_eur = round(account.realized_pnl_eur + decomp["net_pnl_eur"], 4)
        account.crypto_pnl_eur = round(account.crypto_pnl_eur + decomp["crypto_pnl_eur"], 4)
        account.fx_pnl_eur = round(account.fx_pnl_eur + decomp["fx_pnl_eur"], 4)
        account.updated_at = now
        self.db.save_paper_account(account)

        self.db.save_paper_decision(
            PaperDecisionRecord(
                account_id=account.account_id,
                session_id=account.session_id,
                signal_id=signal_id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pos.pair,
                side="SELL",
                decision="EXECUTED",
                intended_allocation_eur=round(entry_basis_eur, 2),
                executable_allocation_eur=round(net_eur, 2),
                estimated_fee_eur=fee_eur,
                estimated_round_trip_cost_eur=round(fee_eur + fx_cost_eur, 4),
                remaining_cash_eur=account.cash_eur,
                risk_eur=0.0,
                fx_rate_used=exit_fx,
                fx_source=fx_src,
                reason=f"SELL closed ({reason}): net PnL €{decomp['net_pnl_eur']:+.2f} (crypto €{decomp['crypto_pnl_eur']:+.2f}, FX €{decomp['fx_pnl_eur']:+.2f}).",
            )
        )
        return trade

    def evaluate_account_for_signal(
        self,
        account_id: str,
        proposal: TradeProposal,
        snapshot: MarketSnapshot,
        fx_rate: Optional[FxRate],
        fill_fraction: Optional[float] = None,
    ) -> tuple[PaperDecisionRecord, Optional[PaperAccountOrder], Optional[PaperAccountTrade]]:
        """Independently size, validate, and execute (or skip) a shared signal for one account."""
        account = self.db.get_paper_account(account_id)
        if account is None:
            raise KeyError(f"Paper account not found: {account_id}")
        acfg = self._acct_cfg(account_id)
        rules = self.config.dual_paper.execution_rules
        pair = proposal.pair.upper()
        quote_ccy = _pair_quote_currency(pair)
        base_asset = _pair_base_asset(pair)
        step = rules.qty_steps.get(base_asset, 0.0001)

        # Require verified FX rate for USD-quoted pairs
        if quote_ccy == "USD" and (fx_rate is None or not fx_rate.available or fx_rate.rate <= 0):
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side=proposal.side,
                decision="SKIPPED_FX_UNAVAILABLE",
                remaining_cash_eur=account.cash_eur,
                reason="Verified EUR/USD FX rate unavailable; refusing 1:1 assumption.",
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        fx_used = fx_rate.rate if (quote_ccy == "USD" and fx_rate) else 1.0
        fx_src = fx_rate.source if (quote_ccy == "USD" and fx_rate) else "native_eur"

        positions = self.db.list_paper_positions(account_id)
        invested_eur = sum(p.quantity_base * p.current_price_eur for p in positions)
        equity_eur = max(0.0, account.cash_eur + invested_eur)

        # Handle SELL signal on existing long position only (no short selling)
        if proposal.side == "SELL":
            existing = next((p for p in positions if p.pair == pair), None)
            if not existing or existing.quantity_base <= 1e-12:
                dec = PaperDecisionRecord(
                    account_id=account_id,
                    session_id=account.session_id,
                    signal_id=proposal.id,
                    strategy_name=self.config.dual_paper.strategy_name,
                    pair=pair,
                    side="SELL",
                    decision="SKIPPED_SPOT_INVENTORY",
                    remaining_cash_eur=account.cash_eur,
                    reason=f"Long-only spot account holds no {base_asset} to sell.",
                )
                self.db.save_paper_decision(dec)
                return dec, None, None
            bid_q = snapshot.best_bid if (snapshot.best_bid and snapshot.best_bid > 0) else snapshot.last_price
            trd = self._close_position(account, existing, bid_q, fx_rate, reason=proposal.reason, signal_id=proposal.id)
            dec_list = self.db.list_paper_decisions(account_id, limit=1)
            return dec_list[0], None, trd

        # --- BUY signal validation & independent proportional sizing ---
        # Daily realized loss gate (2% of account equity)
        utc_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        daily_pnl = self.db.get_paper_daily_realized_pnl_eur(account_id, utc_day)
        max_daily_loss_eur = equity_eur * (acfg.max_daily_loss_pct / 100.0)
        if daily_pnl <= -abs(max_daily_loss_eur):
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision="SKIPPED_RISK_LIMIT",
                remaining_cash_eur=account.cash_eur,
                risk_eur=round(max_daily_loss_eur, 2),
                fx_rate_used=fx_used,
                fx_source=fx_src,
                reason=f"Daily loss limit reached (€{daily_pnl:.2f} <= -€{max_daily_loss_eur:.2f}).",
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        # Per-account cooldown check
        last_ord_ts = self.db.get_last_paper_order_time(account_id, pair)
        if last_ord_ts:
            try:
                last_dt = datetime.fromisoformat(last_ord_ts.replace("Z", "+00:00"))
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                elapsed = (datetime.now(timezone.utc) - last_dt).total_seconds()
                if elapsed < rules.cooldown_seconds:
                    dec = PaperDecisionRecord(
                        account_id=account_id,
                        session_id=account.session_id,
                        signal_id=proposal.id,
                        strategy_name=self.config.dual_paper.strategy_name,
                        pair=pair,
                        side="BUY",
                        decision="SKIPPED_COOLDOWN",
                        remaining_cash_eur=account.cash_eur,
                        fx_rate_used=fx_used,
                        fx_source=fx_src,
                        reason=f"Account pair cooldown active ({int(elapsed)}s < {rules.cooldown_seconds}s).",
                    )
                    self.db.save_paper_decision(dec)
                    return dec, None, None
            except Exception:
                pass

        # Spread check
        if snapshot.spread_pct is not None and snapshot.spread_pct > rules.max_spread_pct:
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision="SKIPPED_SPREAD",
                remaining_cash_eur=account.cash_eur,
                fx_rate_used=fx_used,
                fx_source=fx_src,
                reason=f"Spread {snapshot.spread_pct:.3f}% exceeds limit {rules.max_spread_pct:.3f}%.",
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        # Max concurrent positions (3)
        existing_pos = next((p for p in positions if p.pair == pair), None)
        if not existing_pos and len(positions) >= acfg.max_concurrent_positions:
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision="SKIPPED_RISK_LIMIT",
                remaining_cash_eur=account.cash_eur,
                fx_rate_used=fx_used,
                fx_source=fx_src,
                reason=f"Max concurrent positions reached ({len(positions)}/{acfg.max_concurrent_positions}).",
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        # Proportional risk sizing in EUR
        target_risk_eur = equity_eur * (acfg.target_risk_per_trade_pct / 100.0)
        max_pos_eur = equity_eur * (acfg.max_position_pct / 100.0)
        already_in_pair_eur = (existing_pos.quantity_base * existing_pos.current_price_eur) if existing_pos else 0.0
        remaining_pair_cap_eur = max(0.0, max_pos_eur - already_in_pair_eur)
        max_total_exp_eur = equity_eur * (acfg.max_total_exposure_pct / 100.0)
        remaining_exp_cap_eur = max(0.0, max_total_exp_eur - invested_eur)

        ask_q = snapshot.best_ask if (snapshot.best_ask and snapshot.best_ask > 0) else snapshot.last_price
        fill_q = ask_q * (1.0 + rules.slippage_bps / 10000.0)
        entry_eur_raw, fx_cost_per_unit_check, _ = quote_to_eur(
            fill_q, quote_ccy, fx_rate, fx_spread_bps=self.config.dual_paper.fx.fx_spread_bps, direction="BUY_USD_COST"
        )
        if entry_eur_raw is None or entry_eur_raw <= 0:
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision="SKIPPED_FX_UNAVAILABLE",
                remaining_cash_eur=account.cash_eur,
                reason="FX conversion failed.",
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        stop_dist_pct = abs(proposal.entry_price - proposal.stop_loss) / max(1e-9, proposal.entry_price)
        if stop_dist_pct < 0.002:
            stop_dist_pct = 0.015

        intended_alloc_eur = target_risk_eur / stop_dist_pct
        max_allowed_eur = min(intended_alloc_eur, remaining_pair_cap_eur, remaining_exp_cap_eur, account.cash_eur * 0.995)

        # Round base quantity down to exchange precision step
        raw_qty = max_allowed_eur / entry_eur_raw
        exec_qty = _floor_to_step(raw_qty, step)
        exec_alloc_eur = exec_qty * entry_eur_raw

        # Round-trip estimated cost (entry fee + exit fee + FX spread + slip + book spread)
        fee_rate = rules.taker_fee_bps / 10000.0
        fx_rate_cost = (self.config.dual_paper.fx.fx_spread_bps / 10000.0) if quote_ccy == "USD" else 0.0
        spread_cost_rate = ((snapshot.spread_pct or 0.04) / 100.0)
        est_entry_fee_eur = round(exec_alloc_eur * fee_rate, rules.fee_rounding_decimals)
        est_round_trip_cost_eur = round(exec_alloc_eur * (2 * fee_rate + fx_rate_cost + spread_cost_rate), rules.fee_rounding_decimals)
        est_risk_eur = round(exec_alloc_eur * stop_dist_pct + est_round_trip_cost_eur, 4)

        # Check minimum order size & small-capital viability
        if exec_alloc_eur < rules.min_order_eur:
            # Determine whether min viable order violates risk budget or cash
            min_qty = _floor_to_step((rules.min_order_eur / entry_eur_raw) + step, step)
            min_alloc_eur = min_qty * entry_eur_raw
            min_risk_eur = min_alloc_eur * stop_dist_pct
            reason_code = "SKIPPED_INSUFFICIENT_CAPITAL" if (
                min_risk_eur > target_risk_eur or min_alloc_eur > account.cash_eur or min_alloc_eur > remaining_pair_cap_eur
            ) else "SKIPPED_MIN_ORDER"
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision=reason_code,  # type: ignore[arg-type]
                intended_allocation_eur=round(intended_alloc_eur, 2),
                executable_allocation_eur=round(exec_alloc_eur, 2),
                estimated_fee_eur=est_entry_fee_eur,
                estimated_round_trip_cost_eur=est_round_trip_cost_eur,
                remaining_cash_eur=round(account.cash_eur, 2),
                risk_eur=round(est_risk_eur, 2),
                fx_rate_used=fx_used,
                fx_source=fx_src,
                reason=(
                    f"Executable €{exec_alloc_eur:.2f} below min order €{rules.min_order_eur:.2f} "
                    f"(target risk €{target_risk_eur:.2f}, max position cap €{remaining_pair_cap_eur:.2f}, "
                    f"cash €{account.cash_eur:.2f})."
                ),
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        # Check cost-to-risk viability (important for €500 account!)
        if target_risk_eur > 0 and (est_round_trip_cost_eur / target_risk_eur) > rules.max_cost_to_risk_ratio:
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision="SKIPPED_UNECONOMICAL_FEES",
                intended_allocation_eur=round(intended_alloc_eur, 2),
                executable_allocation_eur=round(exec_alloc_eur, 2),
                estimated_fee_eur=est_entry_fee_eur,
                estimated_round_trip_cost_eur=est_round_trip_cost_eur,
                remaining_cash_eur=round(account.cash_eur, 2),
                risk_eur=round(est_risk_eur, 2),
                fx_rate_used=fx_used,
                fx_source=fx_src,
                reason=(
                    f"Round-trip costs €{est_round_trip_cost_eur:.4f} exceed "
                    f"{rules.max_cost_to_risk_ratio * 100:.0f}% of target risk €{target_risk_eur:.2f}."
                ),
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        # Apply partial fill if requested / configured
        frac = max(0.05, min(1.0, float(fill_fraction if fill_fraction is not None else rules.max_fill_fraction)))
        filled_qty = _floor_to_step(exec_qty * frac, step)
        if filled_qty <= 0:
            filled_qty = exec_qty
        is_partial = filled_qty < exec_qty - 1e-12

        notional_q = filled_qty * fill_q
        notional_eur, fx_cost_eur, _ = quote_to_eur(
            notional_q, quote_ccy, fx_rate, fx_spread_bps=self.config.dual_paper.fx.fx_spread_bps, direction="BUY_USD_COST"
        )
        assert notional_eur is not None
        fee_eur = round(notional_eur * fee_rate, rules.fee_rounding_decimals)
        total_debit_eur = notional_eur + fee_eur

        if total_debit_eur > account.cash_eur:
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision="SKIPPED_INSUFFICIENT_CAPITAL",
                intended_allocation_eur=round(intended_alloc_eur, 2),
                executable_allocation_eur=round(total_debit_eur, 2),
                estimated_fee_eur=fee_eur,
                estimated_round_trip_cost_eur=est_round_trip_cost_eur,
                remaining_cash_eur=round(account.cash_eur, 2),
                risk_eur=round(est_risk_eur, 2),
                fx_rate_used=fx_used,
                fx_source=fx_src,
                reason=f"Insufficient cash: need €{total_debit_eur:.2f}, available €{account.cash_eur:.2f}.",
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        idem = _make_account_idem_key(account_id, proposal.id, pair, "BUY")
        now = utc_now_iso()
        unit_eur = round(notional_eur / filled_qty, 6)

        order = PaperAccountOrder(
            account_id=account_id,
            session_id=account.session_id,
            signal_id=proposal.id,
            idempotency_key=idem,
            strategy_name=self.config.dual_paper.strategy_name,
            pair=pair,
            quote_currency=quote_ccy,
            side="BUY",
            order_type="market",
            requested_qty_base=exec_qty,
            executed_qty_base=filled_qty,
            price_quote=round(fill_q, 6),
            price_eur=unit_eur,
            fx_rate_used=fx_used,
            fx_source=fx_src,
            notional_eur=round(notional_eur, 4),
            fee_eur=fee_eur,
            fx_cost_eur=round(fx_cost_eur, 4),
            slippage_bps=rules.slippage_bps,
            status="PARTIALLY_FILLED" if is_partial else "FILLED",
            reason=proposal.reason,
            created_at=now,
        )
        if not self.db.save_paper_order_atomic(order):
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side="BUY",
                decision="SKIPPED_COOLDOWN",
                remaining_cash_eur=round(account.cash_eur, 2),
                reason="Duplicate order idempotency key already executed for this account.",
            )
            self.db.save_paper_decision(dec)
            return dec, None, None

        if existing_pos:
            new_qty = existing_pos.quantity_base + filled_qty
            new_avg_q = ((existing_pos.avg_entry_price_quote * existing_pos.quantity_base) + (fill_q * filled_qty)) / new_qty
            new_avg_eur = ((existing_pos.avg_entry_price_eur * existing_pos.quantity_base) + notional_eur) / new_qty
            pos = PaperAccountPosition(
                account_id=account_id,
                pair=pair,
                quote_currency=quote_ccy,
                quantity_base=round(new_qty, 8),
                avg_entry_price_quote=round(new_avg_q, 6),
                avg_entry_price_eur=round(new_avg_eur, 6),
                entry_eur_usd_rate=fx_used,
                current_price_quote=round(fill_q, 6),
                current_price_eur=unit_eur,
                cost_basis_eur=round(new_qty * new_avg_eur, 4),
                stop_loss_quote=proposal.stop_loss,
                take_profit_quote=proposal.expected_target,
                opened_at=existing_pos.opened_at,
                updated_at=now,
            )
        else:
            pos = PaperAccountPosition(
                account_id=account_id,
                pair=pair,
                quote_currency=quote_ccy,
                quantity_base=filled_qty,
                avg_entry_price_quote=round(fill_q, 6),
                avg_entry_price_eur=unit_eur,
                entry_eur_usd_rate=fx_used,
                current_price_quote=round(fill_q, 6),
                current_price_eur=unit_eur,
                cost_basis_eur=round(notional_eur, 4),
                stop_loss_quote=proposal.stop_loss,
                take_profit_quote=proposal.expected_target,
                opened_at=now,
                updated_at=now,
            )
        self.db.upsert_paper_position(pos)

        trade = PaperAccountTrade(
            account_id=account_id,
            order_id=order.id,
            signal_id=proposal.id,
            strategy_name=self.config.dual_paper.strategy_name,
            pair=pair,
            quote_currency=quote_ccy,
            side="BUY",
            quantity_base=filled_qty,
            entry_price_quote=round(fill_q, 6),
            entry_price_eur=unit_eur,
            entry_fx_rate=fx_used,
            fx_source=fx_src,
            notional_eur=round(notional_eur, 4),
            fee_eur=fee_eur,
            fx_cost_eur=round(fx_cost_eur, 4),
            status="OPEN",
            opened_at=now,
            reason=proposal.reason,
        )
        self.db.save_paper_trade(trade)

        account.cash_eur = round(account.cash_eur - total_debit_eur, 4)
        account.total_fees_eur = round(account.total_fees_eur + fee_eur, 4)
        account.total_fx_costs_eur = round(account.total_fx_costs_eur + fx_cost_eur, 4)
        account.updated_at = now
        self.db.save_paper_account(account)

        dec = PaperDecisionRecord(
            account_id=account_id,
            session_id=account.session_id,
            signal_id=proposal.id,
            strategy_name=self.config.dual_paper.strategy_name,
            pair=pair,
            side="BUY",
            decision="PARTIALLY_EXECUTED" if is_partial else "EXECUTED",
            intended_allocation_eur=round(intended_alloc_eur, 2),
            executable_allocation_eur=round(notional_eur, 2),
            estimated_fee_eur=fee_eur,
            estimated_round_trip_cost_eur=est_round_trip_cost_eur,
            remaining_cash_eur=account.cash_eur,
            risk_eur=round(est_risk_eur, 2),
            fx_rate_used=fx_used,
            fx_source=fx_src,
            reason=f"Executed {filled_qty} {base_asset} (~€{notional_eur:.2f}) at €{unit_eur:.4f} (fee €{fee_eur:.4f}).",
        )
        self.db.save_paper_decision(dec)
        return dec, order, trade

    def _record_equity_snapshot(
        self,
        account_id: str,
        snapshots: dict[str, Optional[MarketSnapshot]],
        fx_rate: Optional[FxRate],
    ) -> PaperEquityPoint:
        account = self.db.get_paper_account(account_id)
        assert account is not None
        invested_eur, unrealized_eur, _, all_fx_ok = self._mark_positions_to_market(account_id, snapshots, fx_rate)
        equity_eur = round(account.cash_eur + invested_eur, 4)
        if equity_eur > account.peak_equity_eur:
            account.peak_equity_eur = equity_eur
        dd_pct = ((account.peak_equity_eur - equity_eur) / account.peak_equity_eur * 100.0) if account.peak_equity_eur > 0 else 0.0
        if dd_pct > account.max_drawdown_pct:
            account.max_drawdown_pct = round(dd_pct, 4)
        account.updated_at = utc_now_iso()
        self.db.save_paper_account(account)

        pt = PaperEquityPoint(
            account_id=account_id,
            session_id=account.session_id,
            equity_eur=equity_eur,
            cash_eur=account.cash_eur,
            invested_eur=invested_eur,
            realized_pnl_eur=account.realized_pnl_eur,
            unrealized_pnl_eur=unrealized_eur,
            drawdown_pct=round(dd_pct, 4),
            fx_available=all_fx_ok and (fx_rate is None or fx_rate.available),
            fx_rate_used=fx_rate.rate if (fx_rate and fx_rate.available) else None,
        )
        self.db.append_paper_equity_point(pt)
        return pt

    def run_shared_cycle(
        self,
        skip_news_fetch: bool = False,
        use_ai: bool = False,
        pairs: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Run one shared PAPER_TREND_V1 cycle applied simultaneously to PAPER_LARGE and PAPER_SMALL."""
        session, accounts = self.ensure_initialized()
        target_pairs = [p.upper() for p in (pairs or self.config.dual_paper.pairs)]
        fx_rate = self.fx.get_eur_usd_rate()

        # 1. Shared market observations & indicators (identical for both portfolios)
        candles_by_pair: dict[str, list] = {}
        snapshots: dict[str, Optional[MarketSnapshot]] = {}
        technicals: dict[str, TechnicalAnalysis] = {}
        recent_returns: dict[str, float] = {}

        for pair in target_pairs:
            candles = self.market_feed.fetch_public_ohlcv_warmup(pair)
            snap = self.market_feed.get_latest_browser_snapshot(pair)
            candles_by_pair[pair] = candles
            snapshots[pair] = snap
            if len(candles) >= 2 and candles[-2].close > 0:
                recent_returns[pair] = ((candles[-1].close - candles[-2].close) / candles[-2].close) * 100.0
            technicals[pair] = analyze_technicals(
                pair,
                candles,
                snapshot=snap,
                rsi_oversold=self.config.strategy.rsi_oversold,
                rsi_overbought=self.config.strategy.rsi_overbought,
            )

        correlations = compute_correlations(candles_by_pair)

        # 2. Shared news intelligence
        if not skip_news_fetch:
            raw_items, _ = self.news_collector.collect_all()
            news_events = self.news_analyzer.analyze_items(
                raw_items, recent_returns_pct=recent_returns, candles_by_pair=candles_by_pair, use_ai=use_ai
            )
        else:
            news_events = self.db.list_news_events(limit=50)

        outlook = self.decision_engine.build_market_outlook(technicals, news_events, correlations)
        self.db.set_state("latest_outlook_json", outlook.model_dump_json())
        self.db.set_state("latest_technicals_json", json.dumps({p: ta.model_dump() for p, ta in technicals.items()}))

        # 3. Check stop-loss / take-profit exits independently per account
        exits_by_acct: dict[str, list[dict[str, Any]]] = {aid: [] for aid in accounts}
        for aid in accounts:
            acct = self.db.get_paper_account(aid)
            if not acct:
                continue
            for pos in self.db.list_paper_positions(aid):
                snap = snapshots.get(pos.pair)
                if not snap or snap.last_price <= 0:
                    continue
                exit_reason = None
                if pos.stop_loss_quote and snap.last_price <= pos.stop_loss_quote:
                    exit_reason = "STOP_LOSS_HIT"
                elif pos.take_profit_quote and snap.last_price >= pos.take_profit_quote:
                    exit_reason = "TAKE_PROFIT_HIT"
                if exit_reason:
                    bid_q = snap.best_bid if (snap.best_bid and snap.best_bid > 0) else snap.last_price
                    trd = self._close_position(acct, pos, bid_q, fx_rate, reason=exit_reason)
                    if trd:
                        exits_by_acct[aid].append(trd.model_dump())

        # 4. Generate shared signals ONCE (identical strategy, timestamp, and entry price for both accounts)
        shared_signals: list[TradeProposal] = []
        for pair in target_pairs:
            ta = technicals[pair]
            snap = snapshots[pair]
            if snap is None or snap.last_price <= 0:
                continue
            prop = self.decision_engine.evaluate_pair(
                pair=pair,
                mode="PAPER",
                ta=ta,
                snapshot=snap,
                news_events=news_events,
                equity_usd=10000.0,  # Reference only; each account sizes independently below
            )
            if prop:
                prop.strategy_version = self.config.dual_paper.strategy_name
                self.db.save_signal(prop)
                shared_signals.append(prop)

        # 5. Execute or skip identically-timed shared signals independently per account
        decisions_by_acct: dict[str, list[dict[str, Any]]] = {aid: [] for aid in accounts}
        if shared_signals:
            for prop in shared_signals:
                snap = snapshots[prop.pair]
                assert snap is not None
                for aid in accounts:
                    dec, _, _ = self.evaluate_account_for_signal(aid, prop, snap, fx_rate)
                    decisions_by_acct[aid].append(dec.model_dump())
        else:
            # Always persist decisions even when no trade fires
            for aid in accounts:
                acct = self.db.get_paper_account(aid)
                if acct:
                    conflict_pairs = [f"{p}:{','.join(t.conflicts)}" for p, t in technicals.items() if t.conflicts]
                    dec = PaperDecisionRecord(
                        account_id=aid,
                        session_id=acct.session_id,
                        strategy_name=self.config.dual_paper.strategy_name,
                        pair="ALL",
                        side="NONE",
                        decision="SKIPPED_CONFLICT" if conflict_pairs else "NO_SIGNAL",
                        remaining_cash_eur=acct.cash_eur,
                        fx_rate_used=fx_rate.rate if fx_rate.available else None,
                        fx_source=fx_rate.source,
                        reason=(
                            f"No trade proposed; active signal conflicts: {'; '.join(conflict_pairs)}"
                            if conflict_pairs
                            else "No pair met PAPER_TREND_V1 entry criteria this cycle."
                        ),
                    )
                    self.db.save_paper_decision(dec)
                    decisions_by_acct[aid].append(dec.model_dump())

        # 6. Update independent equity curves & write daily JSON reports
        for aid in accounts:
            self._record_equity_snapshot(aid, snapshots, fx_rate)

        reports = self.write_daily_reports()
        return {
            "timestamp": utc_now_iso(),
            "session": session.model_dump(),
            "strategy_name": self.config.dual_paper.strategy_name,
            "fx_rate": fx_rate.model_dump(),
            "pairs_scanned": target_pairs,
            "shared_signals_count": len(shared_signals),
            "shared_signals": [s.model_dump() for s in shared_signals],
            "exits": exits_by_acct,
            "decisions": decisions_by_acct,
            "reports": reports,
        }

    def get_account_summary(self, account_id: str) -> dict[str, Any]:
        acct = self.db.get_paper_account(account_id)
        if acct is None:
            raise KeyError(f"Unknown paper account: {account_id}")
        acfg = self._acct_cfg(account_id)
        positions = self.db.list_paper_positions(account_id)
        trades = self.db.list_paper_trades(account_id, limit=200)
        orders = self.db.list_paper_orders(account_id, limit=200)
        decisions = self.db.list_paper_decisions(account_id, limit=100)
        curve = self.db.list_paper_equity_curve(account_id, limit=200)

        invested_eur = round(sum(p.quantity_base * p.current_price_eur for p in positions), 2)
        unrealized_eur = round(sum(p.unrealized_pnl_eur for p in positions), 2)
        unrealized_fx_eur = round(sum(p.unrealized_fx_pnl_eur for p in positions), 2)
        equity_eur = round(acct.cash_eur + invested_eur, 2)
        total_net_pnl_eur = round(acct.realized_pnl_eur + unrealized_eur, 2)
        return_pct = round((equity_eur - acct.starting_capital_eur) / acct.starting_capital_eur * 100.0, 3) if acct.starting_capital_eur > 0 else 0.0

        closed_trades = [t for t in trades if t.status == "CLOSED"]
        wins = [t for t in closed_trades if t.total_pnl_eur > 0.001]
        losses = [abs(t.total_pnl_eur) for t in closed_trades if t.total_pnl_eur < -0.001]
        gross_profit = sum(t.total_pnl_eur for t in wins)
        gross_loss = sum(losses)
        profit_factor = round(gross_profit / gross_loss, 3) if gross_loss > 0 else (None if not gross_profit else 999.0)
        win_rate = round(len(wins) / len(closed_trades) * 100.0, 1) if closed_trades else 0.0

        skipped = [d for d in decisions if d.decision.startswith("SKIPPED_")]
        executed = [d for d in decisions if d.decision in ("EXECUTED", "PARTIALLY_EXECUTED")]
        fee_burden_pct = round((acct.total_fees_eur / acct.starting_capital_eur * 100.0), 4) if acct.starting_capital_eur > 0 else 0.0
        capital_utilization_pct = round((invested_eur / equity_eur * 100.0), 2) if equity_eur > 0 else 0.0
        allocated_total = sum(t.notional_eur for t in trades if t.side == "BUY")
        roac_pct = round((total_net_pnl_eur / allocated_total * 100.0), 3) if allocated_total > 0 else 0.0

        fx_suspended = any(not pt.fx_available for pt in curve[-1:]) if curve else False
        utc_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        daily_realized = self.db.get_paper_daily_realized_pnl_eur(account_id, utc_day)
        max_daily_loss_eur = round(equity_eur * (acfg.max_daily_loss_pct / 100.0), 2)

        return {
            "account_id": account_id,
            "label": acct.label,
            "strategy_name": acct.strategy_name,
            "base_currency": acct.base_currency,
            "starting_capital_eur": round(acct.starting_capital_eur, 2),
            "current_equity_eur": equity_eur,
            "available_cash_eur": round(acct.cash_eur, 2),
            "invested_capital_eur": invested_eur,
            "open_positions_count": len(positions),
            "realized_pnl_eur": round(acct.realized_pnl_eur, 2),
            "realized_crypto_pnl_eur": round(acct.crypto_pnl_eur, 2),
            "realized_fx_pnl_eur": round(acct.fx_pnl_eur, 2),
            "unrealized_pnl_eur": unrealized_eur,
            "unrealized_fx_pnl_eur": unrealized_fx_eur,
            "total_net_pnl_eur": total_net_pnl_eur,
            "return_pct": return_pct,
            "trading_fees_eur": round(acct.total_fees_eur, 4),
            "fx_costs_eur": round(acct.total_fx_costs_eur, 4),
            "fee_burden_pct": fee_burden_pct,
            "capital_utilization_pct": capital_utilization_pct,
            "return_on_allocated_capital_pct": roac_pct,
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown_pct": round(acct.max_drawdown_pct, 3),
            "trade_count": len(trades),
            "closed_trade_count": len(closed_trades),
            "executed_decisions_count": len(executed),
            "skipped_decisions_count": len(skipped),
            "fx_reporting_suspended": fx_suspended,
            "risk_status": {
                "target_risk_per_trade_pct": acfg.target_risk_per_trade_pct,
                "target_risk_per_trade_eur": round(equity_eur * (acfg.target_risk_per_trade_pct / 100.0), 2),
                "max_position_eur": round(equity_eur * (acfg.max_position_pct / 100.0), 2),
                "max_total_exposure_eur": round(equity_eur * (acfg.max_total_exposure_pct / 100.0), 2),
                "max_concurrent_positions": acfg.max_concurrent_positions,
                "daily_realized_pnl_eur": round(daily_realized, 2),
                "max_daily_loss_eur": max_daily_loss_eur,
                "daily_limit_breached": daily_realized <= -abs(max_daily_loss_eur),
            },
            "positions": [p.model_dump() for p in positions],
            "orders": [o.model_dump() for o in orders[:50]],
            "trades": [t.model_dump() for t in trades[:50]],
            "decisions": [d.model_dump() for d in decisions[:50]],
            "equity_curve": [e.model_dump() for e in curve[-100:]],
        }

    def get_comparison_summary(self) -> dict[str, Any]:
        session, _ = self.ensure_initialized()
        large = self.get_account_summary("PAPER_LARGE")
        small = self.get_account_summary("PAPER_SMALL")
        fx_rate = self.db.get_latest_fx_rate("EUR/USD")

        return {
            "generated_at": utc_now_iso(),
            "session": session.model_dump(),
            "fx_status": fx_rate.model_dump() if fx_rate else {"pair": "EUR/USD", "available": False, "source": "unavailable"},
            "accounts": {
                "PAPER_LARGE": large,
                "PAPER_SMALL": small,
            },
            "comparison": {
                "table": [
                    {"metric": "Starting capital", "PAPER_LARGE": f"€{large['starting_capital_eur']:,.2f}", "PAPER_SMALL": f"€{small['starting_capital_eur']:,.2f}"},
                    {"metric": "Current equity", "PAPER_LARGE": f"€{large['current_equity_eur']:,.2f}", "PAPER_SMALL": f"€{small['current_equity_eur']:,.2f}"},
                    {"metric": "Net PnL (EUR)", "PAPER_LARGE": f"€{large['total_net_pnl_eur']:+,.2f}", "PAPER_SMALL": f"€{small['total_net_pnl_eur']:+,.2f}"},
                    {"metric": "Return (%)", "PAPER_LARGE": f"{large['return_pct']:+.3f}%", "PAPER_SMALL": f"{small['return_pct']:+.3f}%"},
                    {"metric": "Max drawdown", "PAPER_LARGE": f"{large['max_drawdown_pct']:.3f}%", "PAPER_SMALL": f"{small['max_drawdown_pct']:.3f}%"},
                    {"metric": "Trades", "PAPER_LARGE": large["trade_count"], "PAPER_SMALL": small["trade_count"]},
                    {"metric": "Fees (EUR)", "PAPER_LARGE": f"€{large['trading_fees_eur']:.4f}", "PAPER_SMALL": f"€{small['trading_fees_eur']:.4f}"},
                    {"metric": "Fee burden (% capital)", "PAPER_LARGE": f"{large['fee_burden_pct']:.4f}%", "PAPER_SMALL": f"{small['fee_burden_pct']:.4f}%"},
                    {"metric": "Skipped opportunities", "PAPER_LARGE": large["skipped_decisions_count"], "PAPER_SMALL": small["skipped_decisions_count"]},
                    {"metric": "Return on allocated capital", "PAPER_LARGE": f"{large['return_on_allocated_capital_pct']:+.3f}%", "PAPER_SMALL": f"{small['return_on_allocated_capital_pct']:+.3f}%"},
                    {"metric": "Capital utilization", "PAPER_LARGE": f"{large['capital_utilization_pct']:.2f}%", "PAPER_SMALL": f"{small['capital_utilization_pct']:.2f}%"},
                ],
                "return_pct_diff_large_minus_small": round(large["return_pct"] - small["return_pct"], 3),
                "skipped_gap_small_minus_large": small["skipped_decisions_count"] - large["skipped_decisions_count"],
                "note": "Ledgers are strictly isolated; absolute EUR profits and percentage returns are reported separately.",
            },
        }

    def write_daily_reports(self, day_str: Optional[str] = None) -> dict[str, str]:
        day = day_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        out_dir = self.config.resolve_path(self.config.dual_paper.reports_dir) / day
        out_dir.mkdir(parents=True, exist_ok=True)
        comp = self.get_comparison_summary()
        paths: dict[str, str] = {}
        for aid in ("PAPER_LARGE", "PAPER_SMALL"):
            p = out_dir / f"{aid}.json"
            p.write_text(json.dumps(comp["accounts"][aid], indent=2, ensure_ascii=False), encoding="utf-8")
            paths[aid] = str(p)
        cp = out_dir / "COMPARISON.json"
        cp.write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")
        paths["COMPARISON"] = str(cp)
        return paths
