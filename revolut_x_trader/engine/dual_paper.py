"""Phase 3.2: Dual Paper Portfolio Engine (`PAPER_NEWS_MACRO_V1`).

Primary decisions are driven by the AI Macro & Geopolitical Event Committee (`MacroEventEngine`).
Technical indicators (EMA, RSI, MACD, ATR) are strictly SECONDARY context (volatility,
spread, priced-in check, protective stop-loss) — NEVER required to align for an event thesis.

Both isolated EUR portfolios (`PAPER_LARGE` €10,000 + `PAPER_SMALL` €500) receive the exact
same verified event analyses, investment theses, signals, and timestamps, while executing
independently with strictly proportional risk limits, realistic bid/ask fills, entry+exit
fee & FX accounting, and stale/incomplete snapshot blocking.
"""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Any, Optional

from revolut_x_trader.config import AppConfig, PaperAccountConfig
from revolut_x_trader.engine.decision import TradingDecisionEngine
from revolut_x_trader.engine.macro_ai import MacroEventEngine
from revolut_x_trader.market.data_feed import MarketDataFeed
from revolut_x_trader.market.fx import FxRateService, decompose_pnl_eur, quote_to_eur
from revolut_x_trader.market.indicators import analyze_technicals, compute_correlations
from revolut_x_trader.market.macro_context import MacroContextService
from revolut_x_trader.engine.allocator import correlated_exposure_eur, rank
from revolut_x_trader.engine.preflight import activation_blockers
from revolut_x_trader.market.quality import check_snapshot
from revolut_x_trader.market.scan_proof import verify_scan
from revolut_x_trader.news.evidence import EvidenceFetcher
from revolut_x_trader.models import (
    FxRate,
    InvestmentThesis,
    MarketSnapshot,
    NewsEvent,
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
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.research.cross_asset import load_cross_asset, refresh_cross_asset
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.research.service import content_hash, enabled_sources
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


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class DualPaperEngine:
    def __init__(
        self,
        config: AppConfig,
        db: Database,
        fx_service: Optional[FxRateService] = None,
        macro_engine: Optional[MacroEventEngine] = None,
    ):
        self.config = config
        self.db = db
        self.fx = fx_service or FxRateService(config, db)
        self.market_feed = MarketDataFeed(config, db)
        self.news_collector = NewsCollector(config, db, sources=enabled_sources(config))
        self.news_analyzer = NewsAnalyzer(config, db)
        self.decision_engine = TradingDecisionEngine(config)
        self.macro_engine = macro_engine or MacroEventEngine(
            config, db, evidence_fetcher=EvidenceFetcher(db), macro_context=MacroContextService(db)
        )
        self.risk = RiskManager(config, db)
        self.ensure_initialized()

    def ensure_initialized(self) -> tuple[PaperSessionRecord, dict[str, PaperAccountRecord]]:
        """Load (or, only on a brand-new database, create) the session and both ledgers.

        A new session is PAUSED until the first validated Revolut X observation. A finished
        session is never replaced here: that requires `start_new_session`.
        """
        session = self.db.get_latest_paper_session()
        dp = self.config.dual_paper
        if not session:
            session = self._new_session_record()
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
                self._append_starting_point(existing)
            accounts[acct_id] = existing
        return session, accounts

    def _new_session_record(self) -> PaperSessionRecord:
        dp = self.config.dual_paper
        now = datetime.now(timezone.utc)
        return PaperSessionRecord(
            strategy_name=dp.strategy_name,
            accounts=list(dp.accounts.keys()),
            started_at=now.isoformat(),
            ends_at=(now + timedelta(days=dp.session_days)).isoformat(),
            status="PAUSED",
            notes="Awaiting first validated Revolut X observation; the 7-day clock starts then.",
        )

    def _append_starting_point(self, acct: PaperAccountRecord) -> None:
        self.db.append_paper_equity_point(
            PaperEquityPoint(
                account_id=acct.account_id, session_id=acct.session_id,
                equity_eur=acct.starting_capital_eur, cash_eur=acct.starting_capital_eur,
                invested_eur=0.0, realized_pnl_eur=0.0, unrealized_pnl_eur=0.0,
                drawdown_pct=0.0, fx_available=True, fx_rate_used=1.0,
            )
        )

    def activate_session(self) -> PaperSessionRecord:
        """Start the 7-day clock. Only the runner calls this, after a validated scan."""
        session, _ = self.ensure_initialized()
        if session.status == "PAUSED":
            now = datetime.now(timezone.utc)
            session.status = "ACTIVE"
            session.started_at = now.isoformat()
            session.ends_at = (now + timedelta(days=self.config.dual_paper.session_days)).isoformat()
            session.notes = "Forward paper test started on first validated Revolut X observation. No real orders."
            self.db.save_paper_session(session)
            self.db.log_event("dual_paper", f"Session {session.id} ACTIVE until {session.ends_at}")
        return session

    def _account_is_pristine(self, acct: PaperAccountRecord) -> bool:
        return (
            abs(acct.cash_eur - acct.starting_capital_eur) < 1e-6
            and not self.db.list_paper_positions(acct.account_id)
            and not self.db.list_paper_orders(acct.account_id, limit=1)
            and not self.db.list_paper_trades(acct.account_id, limit=1)
        )

    def start_new_session(self, reset_accounts: bool = False) -> dict[str, Any]:
        """Explicit, auditable start of a new experiment. The previous one is archived first."""
        session, accounts = self.ensure_initialized()
        dp = self.config.dual_paper
        current = session.strategy_name == dp.strategy_name and session.status in ("PAUSED", "ACTIVE", "DEGRADED")
        if current and not reset_accounts:
            return {"created": False, "session": session.model_dump(), "reason": "A current session already exists."}
        dirty = [a for a, acct in accounts.items() if not self._account_is_pristine(acct)]
        if dirty and not reset_accounts:
            raise ValueError(
                f"Accounts {dirty} hold trading history. Re-run with --reset-accounts to archive it and reset."
            )

        archive_dir = self.config.resolve_path(dp.reports_dir).parent / "sessions"
        archive_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archive = archive_dir / f"{session.id}_{stamp}.json"
        archive.write_text(
            json.dumps(
                {
                    "session": session.model_dump(),
                    "accounts": {
                        aid: {
                            "record": acct.model_dump(),
                            "positions": [x.model_dump() for x in self.db.list_paper_positions(aid)],
                            "orders": [x.model_dump() for x in self.db.list_paper_orders(aid, limit=100000)],
                            "trades": [x.model_dump() for x in self.db.list_paper_trades(aid, limit=100000)],
                            "decisions": [x.model_dump() for x in self.db.list_paper_decisions(aid, limit=100000)],
                            "equity_curve": [x.model_dump() for x in self.db.list_paper_equity_curve(aid, limit=100000)],
                        }
                        for aid, acct in accounts.items()
                    },
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        session.status = "COMPLETED"
        session.notes = f"Superseded {stamp}; archived to {archive.name}."
        self.db.save_paper_session(session)
        fresh = self._new_session_record()
        self.db.save_paper_session(fresh)
        for aid, acct in accounts.items():
            if aid in dirty or reset_accounts:
                acfg = self._acct_cfg(aid)
                self.db.reset_paper_account(
                    account_id=aid, confirm_account_id=aid,
                    starting_capital_eur=acfg.starting_capital_eur, label=acfg.label or aid,
                    strategy_name=dp.strategy_name, session_id=fresh.id,
                )
            else:
                acct.session_id = fresh.id
                acct.strategy_name = dp.strategy_name
                acct.peak_equity_eur = acct.starting_capital_eur
                acct.max_drawdown_pct = 0.0
                acct.updated_at = utc_now_iso()
                self.db.save_paper_account(acct)
                self._append_starting_point(acct)
        self.db.log_event("dual_paper", f"New session {fresh.id}; previous {session.id} archived", level="WARNING")
        return {"created": True, "session": fresh.model_dump(), "previous_session_archive": str(archive), "accounts_reset": dirty}

    def _decide(self, dec: PaperDecisionRecord) -> PaperDecisionRecord:
        """Persist a decision, without repeating an identical skip on every tick."""
        if dec.decision not in ("EXECUTED", "PARTIALLY_EXECUTED"):
            if self.db.get_last_paper_decision_code(dec.account_id, dec.pair, dec.thesis_id) == dec.decision:
                return dec
        self.db.save_paper_decision(dec)
        return dec

    def _max_age(self) -> int:
        return self.config.dual_paper.macro_engine.max_snapshot_age_seconds

    def _fresh(self, snap: Optional[MarketSnapshot]) -> bool:
        return check_snapshot(snap, self._max_age(), require_bid_ask=True)[0]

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
    ) -> tuple[float, float, float, bool, bool]:
        positions = self.db.list_paper_positions(account_id)
        invested_eur = 0.0
        unrealized_total = 0.0
        unrealized_fx_total = 0.0
        all_fx_ok = True
        prices_fresh = True
        now = utc_now_iso()

        for pos in positions:
            snap = snapshots.get(pos.pair) or self.db.get_latest_snapshot(pos.pair)
            if snap is None or not self._fresh(snap):
                # Keep the last validated mark; report it as stale instead of inventing movement.
                prices_fresh = False
                invested_eur += pos.quantity_base * pos.current_price_eur
                unrealized_total += pos.unrealized_pnl_eur
                unrealized_fx_total += pos.unrealized_fx_pnl_eur
                continue
            curr_q = snap.last_price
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

        return round(invested_eur, 4), round(unrealized_total, 4), round(unrealized_fx_total, 4), all_fx_ok, prices_fresh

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

        frac_closed = close_qty / max(1e-12, pos.quantity_base)
        alloc_entry_fee = round(pos.entry_fee_eur * frac_closed, 4)
        alloc_entry_fx_cost = round(pos.entry_fx_cost_eur * frac_closed, 4)

        slip_factor = rules.slippage_bps / 10000.0
        fill_q = exit_price_quote * (1.0 - slip_factor)
        gross_q = close_qty * fill_q
        net_eur, exit_fx_cost_eur, _ = quote_to_eur(
            gross_q, quote_ccy, fx_rate, fx_spread_bps=self.config.dual_paper.fx.fx_spread_bps, direction="TO_EUR"
        )
        if net_eur is None:
            return None
        exit_fx = fx_rate.rate if (quote_ccy == "USD" and fx_rate and fx_rate.available) else 1.0
        fx_src = fx_rate.source if (quote_ccy == "USD" and fx_rate) else "native_eur"
        exit_fee_eur = round(net_eur * (rules.taker_fee_bps / 10000.0), rules.fee_rounding_decimals)
        proceeds_eur = net_eur - exit_fee_eur
        exit_eur_per_unit = round(fill_q / exit_fx, 6) if quote_ccy == "USD" else round(fill_q, 6)

        # EXACT round-trip net PnL including BOTH entry AND exit trading fees & FX costs!
        total_rt_fees = round(alloc_entry_fee + exit_fee_eur, 4)
        total_rt_fx_cost = round(alloc_entry_fx_cost + exit_fx_cost_eur, 4)
        decomp = decompose_pnl_eur(
            qty_base=close_qty,
            entry_price_quote=pos.avg_entry_price_quote,
            exit_price_quote=fill_q,
            quote_currency=quote_ccy,
            entry_eur_usd_rate=pos.entry_eur_usd_rate,
            exit_eur_usd_rate=exit_fx,
            fee_eur=total_rt_fees,
            fx_cost_eur=total_rt_fx_cost,
        )
        entry_basis_eur = pos.avg_entry_price_eur * close_qty
        pnl_pct = (decomp["net_pnl_eur"] / entry_basis_eur * 100.0) if entry_basis_eur > 0 else 0.0
        now = utc_now_iso()

        idem = _make_account_idem_key(account.account_id, signal_id or new_id("exit"), pos.pair, "SELL")
        order = PaperAccountOrder(
            account_id=account.account_id,
            session_id=account.session_id,
            signal_id=signal_id,
            event_id=pos.event_id,
            thesis_id=pos.thesis_id,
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
            fee_eur=exit_fee_eur,
            fx_cost_eur=round(exit_fx_cost_eur, 4),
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
            event_id=pos.event_id,
            thesis_id=pos.thesis_id,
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
            fee_eur=total_rt_fees,
            fx_cost_eur=total_rt_fx_cost,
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
        pos.entry_fee_eur = round(max(0.0, pos.entry_fee_eur - alloc_entry_fee), 4)
        pos.entry_fx_cost_eur = round(max(0.0, pos.entry_fx_cost_eur - alloc_entry_fx_cost), 4)
        pos.cost_basis_eur = round(max(0.0, pos.avg_entry_price_eur * pos.quantity_base), 4)
        pos.updated_at = now
        self.db.upsert_paper_position(pos)

        account.cash_eur = round(account.cash_eur + proceeds_eur, 4)
        account.total_fees_eur = round(account.total_fees_eur + exit_fee_eur, 4)
        account.total_fx_costs_eur = round(account.total_fx_costs_eur + exit_fx_cost_eur, 4)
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
                event_id=pos.event_id,
                thesis_id=pos.thesis_id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pos.pair,
                side="SELL",
                decision="EXECUTED",
                intended_allocation_eur=round(entry_basis_eur, 2),
                executable_allocation_eur=round(net_eur, 2),
                estimated_fee_eur=total_rt_fees,
                estimated_round_trip_cost_eur=round(total_rt_fees + total_rt_fx_cost, 4),
                remaining_cash_eur=account.cash_eur,
                risk_eur=0.0,
                fx_rate_used=exit_fx,
                fx_source=fx_src,
                reason=f"SELL closed ({reason}): net PnL €{decomp['net_pnl_eur']:+.2f} incl. entry+exit fees €{total_rt_fees:.4f} (crypto €{decomp['crypto_pnl_eur']:+.2f}, FX €{decomp['fx_pnl_eur']:+.2f}).",
            )
        )
        return trade

    def _contradiction(self, pos: PaperAccountPosition, events: list[NewsEvent]) -> Optional[NewsEvent]:
        """A NEWER confirmed high-impact development against the held asset.

        The committee's own assessment overrides keyword sentiment whenever one exists.
        """
        asset = _pair_base_asset(pos.pair)
        opened = _parse_iso(pos.opened_at)
        for e in events:
            if not e.confirmed or e.retracted or e.id == pos.event_id or e.timestamp_estimated:
                continue
            if _parse_iso(e.published_at or e.occurred_at) < opened - timedelta(minutes=5):
                continue
            analyses = [a for a in self.db.list_event_analyses(limit=1, event_id=e.id) if a.ai_available]
            if analyses:
                impact = next((i for i in analyses[0].asset_impacts if i.asset == asset), None)
                if impact and impact.direction == "BEARISH" and impact.confidence >= 0.5 and impact.impact_score <= -0.4:
                    return e
                continue
            if e.expected_impact == "HIGH" and e.sentiment == "BEARISH" and asset in e.affected_assets:
                return e
        return None

    def _committee_exit(self, pos: PaperAccountPosition) -> Optional[InvestmentThesis]:
        """A full exit the committee ordered after this position was opened."""
        opened = _parse_iso(pos.opened_at)
        return next(
            (t for t in self.pending_theses()
             if t.pair == pos.pair and t.committee_decision == "EXIT" and t.action_direction == "SELL"
             and _parse_iso(t.created_at) > opened),
            None,
        )

    def _invalidate_thesis(self, thesis_id: Optional[str]) -> None:
        if not thesis_id:
            return
        thesis = self.db.get_investment_thesis(thesis_id)
        if thesis and thesis.status == "ACTIVE":
            thesis.status = "INVALIDATED"
            self.db.save_investment_thesis(thesis)

    def manage_open_positions(
        self,
        account_id: str,
        snapshots: dict[str, Optional[MarketSnapshot]],
        news_events: list[NewsEvent],
        fx_rate: Optional[FxRate],
    ) -> list[dict[str, Any]]:
        """Event-driven thesis monitoring (runs EVERY cycle even when zero new entry signals fire)."""
        acct = self.db.get_paper_account(account_id)
        if not acct or self.risk.is_emergency_stopped()[0]:
            return []
        exits: list[dict[str, Any]] = []
        now = datetime.now(timezone.utc)

        for pos in self.db.list_paper_positions(account_id):
            snap = snapshots.get(pos.pair)
            exit_reason: Optional[str] = None
            invalidate = False

            origin = next((e for e in news_events if e.id == pos.event_id), None) or (
                self.db.get_news_event(pos.event_id) if pos.event_id else None
            )
            thesis = self.db.get_investment_thesis(pos.thesis_id) if pos.thesis_id else None
            contradict = None
            if origin is not None and origin.retracted:
                exit_reason, invalidate = "THESIS_EVENT_RETRACTED", True
            elif thesis is not None and thesis.status == "INVALIDATED":
                exit_reason = "THESIS_INVALIDATED"
            else:
                contradict = self._contradiction(pos, news_events)
                if contradict is not None:
                    exit_reason, invalidate = f"CONTRADICTORY_EVENT:{contradict.id}", True
                else:
                    ordered = self._committee_exit(pos)
                    if ordered is not None:
                        exit_reason = f"COMMITTEE_EXIT:{ordered.id}"
            if invalidate:
                self._invalidate_thesis(pos.thesis_id)

            # An exit asked for earlier stays asked for until a valid price can fill it.
            pending = self._pending_exit(account_id, pos)
            expired = bool(pos.thesis_expires_at and now >= _parse_iso(pos.thesis_expires_at))
            if snap is None or not self._fresh(snap):
                # No trustworthy price: never fabricate an exit fill. Keep the request and retry next tick.
                exit_reason = exit_reason or ("THESIS_HORIZON_EXPIRED" if expired else None) or pending
                if exit_reason:
                    self.db.set_state(self._pending_key(account_id, pos), exit_reason)
                self._record_monitoring(
                    account_id, pos, "PENDING_EXIT_DATA" if exit_reason else "NO_ACTION",
                    exit_reason or "No fresh validated price: stop and target could not be checked.",
                )
                if exit_reason:
                    self.db.log_event(
                        "dual_paper",
                        f"{account_id} {pos.pair}: exit '{exit_reason}' pending a fresh Revolut X observation",
                        level="WARNING",
                    )
                continue

            exit_reason = pending or exit_reason  # report why the exit was first requested
            bid = snap.best_bid or 0.0
            if exit_reason is None and pos.stop_loss_quote and bid <= pos.stop_loss_quote:
                exit_reason = "STOP_LOSS_HIT"
            if exit_reason is None and pos.thesis_expires_at and now >= _parse_iso(pos.thesis_expires_at):
                exit_reason = "THESIS_HORIZON_EXPIRED"
            if exit_reason is None and pos.take_profit_quote and bid >= pos.take_profit_quote:
                exit_reason = "TAKE_PROFIT_HIT"

            if exit_reason:
                trd = self._close_position(acct, pos, bid, fx_rate, reason=exit_reason)
                if trd:
                    self.db.set_state(self._pending_key(account_id, pos), "")
                    self._record_monitoring(account_id, pos, "EXIT", exit_reason, bid, fx_rate)
                    exits.append(trd.model_dump())
                    acct = self.db.get_paper_account(account_id) or acct
                else:
                    self.db.set_state(self._pending_key(account_id, pos), exit_reason)
                    self._record_monitoring(account_id, pos, "PENDING_EXIT_DATA", f"{exit_reason}: could not be filled", bid, fx_rate)
            else:
                self._record_monitoring(account_id, pos, "HOLD", "Thesis intact; no exit condition met.", bid, fx_rate)
        return exits

    @staticmethod
    def _pending_key(account_id: str, pos: PaperAccountPosition) -> str:
        return f"pending_exit:{account_id}:{pos.pair}:{pos.opened_at}"  # one position, never its successor

    def _pending_exit(self, account_id: str, pos: PaperAccountPosition) -> Optional[str]:
        return self.db.get_state(self._pending_key(account_id, pos), "") or None

    def _record_monitoring(
        self,
        account_id: str,
        pos: PaperAccountPosition,
        outcome: str,
        reason: str,
        bid: Optional[float] = None,
        fx_rate: Optional[FxRate] = None,
    ) -> None:
        fx = 1.0 if pos.quote_currency == "EUR" else (fx_rate.rate if fx_rate and fx_rate.available else None)
        row: dict[str, Any] = {
            "account_id": account_id, "pair": pos.pair, "created_at": utc_now_iso(), "outcome": outcome,
            "reason": reason, "mark_bid_quote": bid, "stop_loss_quote": pos.stop_loss_quote,
            "take_profit_quote": pos.take_profit_quote, "thesis_expires_at": pos.thesis_expires_at,
            "pnl_eur": None, "risk_to_stop_eur": None,
        }
        if bid and fx:
            row["pnl_eur"] = round(pos.quantity_base * bid / fx - pos.cost_basis_eur, 2)
            if pos.stop_loss_quote:
                row["risk_to_stop_eur"] = round(max(0.0, bid - pos.stop_loss_quote) * pos.quantity_base / fx, 2)
        self.db.save_position_monitoring(row)

    def evaluate_account_for_signal(
        self,
        account_id: str,
        proposal: TradeProposal,
        snapshot: MarketSnapshot,
        fx_rate: Optional[FxRate],
        fill_fraction: Optional[float] = None,
        thesis: Optional[InvestmentThesis] = None,
        enforce_snapshot_validation: bool = True,
    ) -> tuple[PaperDecisionRecord, Optional[PaperAccountOrder], Optional[PaperAccountTrade]]:
        """Independently validate snapshot, FX, correlated exposure, size & execute (or skip) for one account."""
        account = self.db.get_paper_account(account_id)
        if account is None:
            raise KeyError(f"Paper account not found: {account_id}")
        acfg = self._acct_cfg(account_id)
        rules = self.config.dual_paper.execution_rules
        mcfg = self.config.dual_paper.macro_engine
        pair = proposal.pair.upper()
        quote_ccy = _pair_quote_currency(pair)
        base_asset = _pair_base_asset(pair)
        step = rules.qty_steps.get(base_asset, 0.0001)
        event_id = thesis.event_id if thesis else (proposal.supporting_news_ids[0] if proposal.supporting_news_ids else None)
        thesis_id = thesis.id if thesis else None

        stopped, stop_reason = self.risk.is_emergency_stopped()
        if stopped:
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side=proposal.side, decision="SKIPPED_EMERGENCY_STOP",
                remaining_cash_eur=account.cash_eur, reason=f"Emergency STOP active: {stop_reason}",
            )
            return self._decide(dec), None, None

        # Freshness & bid/ask completeness are required for BOTH sides of a simulated fill.
        if enforce_snapshot_validation:
            snap_ok, snap_code, snap_reason = check_snapshot(
                snapshot,
                max_age_seconds=mcfg.max_snapshot_age_seconds,
                require_bid_ask=mcfg.require_bid_ask_for_paper_fill,
            )
            if not snap_ok:
                dec = PaperDecisionRecord(
                    account_id=account_id,
                    session_id=account.session_id,
                    signal_id=proposal.id,
                    event_id=event_id,
                    thesis_id=thesis_id,
                    strategy_name=self.config.dual_paper.strategy_name,
                    pair=pair,
                    side=proposal.side,
                    decision=snap_code or "SKIPPED_INCOMPLETE_SNAPSHOT",  # type: ignore[arg-type]
                    remaining_cash_eur=account.cash_eur,
                    reason=snap_reason,
                )
                self._decide(dec)
                return dec, None, None

        # Require verified FX rate for USD-quoted pairs
        if quote_ccy == "USD" and (fx_rate is None or not fx_rate.available or fx_rate.rate <= 0):
            dec = PaperDecisionRecord(
                account_id=account_id,
                session_id=account.session_id,
                signal_id=proposal.id,
                event_id=event_id,
                thesis_id=thesis_id,
                strategy_name=self.config.dual_paper.strategy_name,
                pair=pair,
                side=proposal.side,
                decision="SKIPPED_FX_UNAVAILABLE",
                remaining_cash_eur=account.cash_eur,
                reason="Verified EUR/USD FX rate unavailable; refusing 1:1 assumption.",
            )
            self._decide(dec)
            return dec, None, None

        fx_used = fx_rate.rate if (quote_ccy == "USD" and fx_rate) else 1.0
        fx_src = fx_rate.source if (quote_ccy == "USD" and fx_rate) else "native_eur"

        positions = self.db.list_paper_positions(account_id)
        invested_eur = sum(p.quantity_base * p.current_price_eur for p in positions)
        equity_eur = max(0.0, account.cash_eur + invested_eur)

        if proposal.side == "SELL":
            existing = next((p for p in positions if p.pair == pair), None)
            if not existing or existing.quantity_base <= 1e-12:
                dec = PaperDecisionRecord(
                    account_id=account_id,
                    session_id=account.session_id,
                    signal_id=proposal.id,
                    event_id=event_id,
                    thesis_id=thesis_id,
                    strategy_name=self.config.dual_paper.strategy_name,
                    pair=pair,
                    side="SELL",
                    decision="SKIPPED_SPOT_INVENTORY",
                    remaining_cash_eur=account.cash_eur,
                    reason=f"Long-only spot account holds no {base_asset} to sell.",
                )
                self._decide(dec)
                return dec, None, None
            bid_q = snapshot.best_bid if (snapshot.best_bid and snapshot.best_bid > 0) else snapshot.last_price
            fraction = 0.5 if (thesis and thesis.committee_decision == "REDUCE") else 1.0
            trd = self._close_position(
                account, existing, bid_q, fx_rate, reason=proposal.reason, signal_id=proposal.id,
                qty_to_close=_floor_to_step(existing.quantity_base * fraction, step) if fraction < 1.0 else None,
            )
            if trd:
                self._record_monitoring(account_id, existing, "REDUCE" if fraction < 1.0 else "EXIT", proposal.reason, bid_q, fx_rate)
            return self.db.list_paper_decisions(account_id, limit=1)[0], None, trd

        # Thesis must still be live, unconsumed by the market, and positive after ACTUAL costs.
        if thesis is not None:
            code, why = self._thesis_entry_block(thesis, snapshot, quote_ccy)
            if code:
                dec = PaperDecisionRecord(
                    account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                    event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                    pair=pair, side="BUY", decision=code,  # type: ignore[arg-type]
                    remaining_cash_eur=account.cash_eur, fx_rate_used=fx_used, fx_source=fx_src, reason=why,
                )
                return self._decide(dec), None, None

        # Daily realized loss gate (2% of account equity)
        utc_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        daily_pnl = self.db.get_paper_daily_realized_pnl_eur(account_id, utc_day)
        max_daily_loss_eur = equity_eur * (acfg.max_daily_loss_pct / 100.0)
        if daily_pnl <= -abs(max_daily_loss_eur):
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_RISK_LIMIT", remaining_cash_eur=account.cash_eur,
                risk_eur=round(max_daily_loss_eur, 2), fx_rate_used=fx_used, fx_source=fx_src,
                reason=f"Daily loss limit reached (€{daily_pnl:.2f} <= -€{max_daily_loss_eur:.2f}).",
            )
            self._decide(dec)
            return dec, None, None

        # Per-account cooldown check
        last_ord_ts = self.db.get_last_paper_order_time(account_id, pair)
        if last_ord_ts:
            try:
                elapsed = (datetime.now(timezone.utc) - _parse_iso(last_ord_ts)).total_seconds()
                if elapsed < rules.cooldown_seconds:
                    dec = PaperDecisionRecord(
                        account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                        event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                        pair=pair, side="BUY", decision="SKIPPED_COOLDOWN", remaining_cash_eur=account.cash_eur,
                        fx_rate_used=fx_used, fx_source=fx_src,
                        reason=f"Account pair cooldown active ({int(elapsed)}s < {rules.cooldown_seconds}s).",
                    )
                    self._decide(dec)
                    return dec, None, None
            except Exception:
                pass

        # Spread check
        if snapshot.spread_pct is not None and snapshot.spread_pct > rules.max_spread_pct:
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_SPREAD", remaining_cash_eur=account.cash_eur,
                fx_rate_used=fx_used, fx_source=fx_src,
                reason=f"Spread {snapshot.spread_pct:.3f}% exceeds limit {rules.max_spread_pct:.3f}%.",
            )
            self._decide(dec)
            return dec, None, None

        # Max concurrent positions
        existing_pos = next((p for p in positions if p.pair == pair), None)
        if not existing_pos and len(positions) >= acfg.max_concurrent_positions:
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_RISK_LIMIT", remaining_cash_eur=account.cash_eur,
                fx_rate_used=fx_used, fx_source=fx_src,
                reason=f"Max concurrent positions reached ({len(positions)}/{acfg.max_concurrent_positions}).",
            )
            self._decide(dec)
            return dec, None, None

        # Correlated macro-event cluster exposure cap
        cluster = thesis.correlated_event_cluster if thesis else event_id
        correlated_eur = sum(
            p.quantity_base * p.current_price_eur for p in positions
            if cluster and p.correlated_event_cluster == cluster
        )
        max_corr_eur = equity_eur * (mcfg.max_correlated_event_exposure_pct / 100.0)
        remaining_corr_cap = max(0.0, max_corr_eur - correlated_eur) if cluster else equity_eur
        if cluster and remaining_corr_cap < rules.min_order_eur:
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_CORRELATED_EXPOSURE", remaining_cash_eur=account.cash_eur,
                reason=f"Correlated event cluster '{cluster}' already at €{correlated_eur:.2f} / €{max_corr_eur:.2f}.",
            )
            self._decide(dec)
            return dec, None, None

        # Assets that move together are one bet: cap their combined value.
        linked_eur = correlated_exposure_eur(load_cross_asset(self.db), pair, positions, mcfg.correlation_threshold)
        max_linked_eur = equity_eur * (mcfg.max_correlated_price_exposure_pct / 100.0)
        remaining_linked_eur = max(0.0, max_linked_eur - linked_eur)
        if remaining_linked_eur < rules.min_order_eur <= max_linked_eur:
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_CORRELATED_EXPOSURE", remaining_cash_eur=account.cash_eur,
                reason=f"Positions correlated with {pair} already total €{linked_eur:.2f} / €{max_linked_eur:.2f}.",
            )
            self._decide(dec)
            return dec, None, None

        target_risk_eur = equity_eur * (acfg.target_risk_per_trade_pct / 100.0)
        max_pos_eur = equity_eur * (acfg.max_position_pct / 100.0)
        already_in_pair_eur = (existing_pos.quantity_base * existing_pos.current_price_eur) if existing_pos else 0.0
        remaining_pair_cap_eur = max(0.0, max_pos_eur - already_in_pair_eur)
        max_total_exp_eur = equity_eur * (acfg.max_total_exposure_pct / 100.0)
        remaining_exp_cap_eur = max(0.0, max_total_exp_eur - invested_eur)

        ask_q = snapshot.best_ask if (snapshot.best_ask and snapshot.best_ask > 0) else snapshot.last_price
        fill_q = ask_q * (1.0 + rules.slippage_bps / 10000.0)
        entry_eur_raw, _, _ = quote_to_eur(
            fill_q, quote_ccy, fx_rate, fx_spread_bps=self.config.dual_paper.fx.fx_spread_bps, direction="BUY_USD_COST"
        )
        if entry_eur_raw is None or entry_eur_raw <= 0:
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_FX_UNAVAILABLE", remaining_cash_eur=account.cash_eur,
                reason="FX conversion failed.",
            )
            self._decide(dec)
            return dec, None, None

        stop_dist_pct = abs(proposal.entry_price - proposal.stop_loss) / max(1e-9, proposal.entry_price)
        if stop_dist_pct < 0.002:
            stop_dist_pct = 0.015

        intended_alloc_eur = target_risk_eur / stop_dist_pct
        max_allowed_eur = min(intended_alloc_eur, remaining_pair_cap_eur, remaining_exp_cap_eur, remaining_corr_cap, remaining_linked_eur, account.cash_eur * 0.995)

        raw_qty = max_allowed_eur / entry_eur_raw
        exec_qty = _floor_to_step(raw_qty, step)
        exec_alloc_eur = exec_qty * entry_eur_raw

        fee_rate = rules.taker_fee_bps / 10000.0
        fx_rate_cost = (self.config.dual_paper.fx.fx_spread_bps / 10000.0) if quote_ccy == "USD" else 0.0
        spread_cost_rate = ((snapshot.spread_pct or 0.04) / 100.0)
        est_entry_fee_eur = round(exec_alloc_eur * fee_rate, rules.fee_rounding_decimals)
        est_round_trip_cost_eur = round(exec_alloc_eur * (2 * fee_rate + fx_rate_cost + spread_cost_rate), rules.fee_rounding_decimals)
        est_risk_eur = round(exec_alloc_eur * stop_dist_pct + est_round_trip_cost_eur, 4)

        if exec_alloc_eur < rules.min_order_eur:
            min_qty = _floor_to_step((rules.min_order_eur / entry_eur_raw) + step, step)
            min_alloc_eur = min_qty * entry_eur_raw
            min_risk_eur = min_alloc_eur * stop_dist_pct
            reason_code = "SKIPPED_INSUFFICIENT_CAPITAL" if (
                min_risk_eur > target_risk_eur or min_alloc_eur > account.cash_eur or min_alloc_eur > remaining_pair_cap_eur
            ) else "SKIPPED_MIN_ORDER"
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision=reason_code,  # type: ignore[arg-type]
                intended_allocation_eur=round(intended_alloc_eur, 2), executable_allocation_eur=round(exec_alloc_eur, 2),
                estimated_fee_eur=est_entry_fee_eur, estimated_round_trip_cost_eur=est_round_trip_cost_eur,
                remaining_cash_eur=round(account.cash_eur, 2), risk_eur=round(est_risk_eur, 2),
                fx_rate_used=fx_used, fx_source=fx_src,
                reason=f"Executable €{exec_alloc_eur:.2f} below min order €{rules.min_order_eur:.2f} (target risk €{target_risk_eur:.2f}, cash €{account.cash_eur:.2f}).",
            )
            self._decide(dec)
            return dec, None, None

        if target_risk_eur > 0 and (est_round_trip_cost_eur / target_risk_eur) > rules.max_cost_to_risk_ratio:
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_UNECONOMICAL_FEES",
                intended_allocation_eur=round(intended_alloc_eur, 2), executable_allocation_eur=round(exec_alloc_eur, 2),
                estimated_fee_eur=est_entry_fee_eur, estimated_round_trip_cost_eur=est_round_trip_cost_eur,
                remaining_cash_eur=round(account.cash_eur, 2), risk_eur=round(est_risk_eur, 2),
                fx_rate_used=fx_used, fx_source=fx_src,
                reason=f"Round-trip costs €{est_round_trip_cost_eur:.4f} exceed {rules.max_cost_to_risk_ratio * 100:.0f}% of target risk €{target_risk_eur:.2f}.",
            )
            self._decide(dec)
            return dec, None, None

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
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_INSUFFICIENT_CAPITAL",
                intended_allocation_eur=round(intended_alloc_eur, 2), executable_allocation_eur=round(total_debit_eur, 2),
                estimated_fee_eur=fee_eur, estimated_round_trip_cost_eur=est_round_trip_cost_eur,
                remaining_cash_eur=round(account.cash_eur, 2), risk_eur=round(est_risk_eur, 2),
                fx_rate_used=fx_used, fx_source=fx_src,
                reason=f"Insufficient cash: need €{total_debit_eur:.2f}, available €{account.cash_eur:.2f}.",
            )
            self._decide(dec)
            return dec, None, None

        idem = _make_account_idem_key(account_id, proposal.id, pair, "BUY")
        now = utc_now_iso()
        unit_eur = round(notional_eur / filled_qty, 6)

        order = PaperAccountOrder(
            account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
            event_id=event_id, thesis_id=thesis_id, idempotency_key=idem,
            strategy_name=self.config.dual_paper.strategy_name, pair=pair, quote_currency=quote_ccy,
            side="BUY", order_type="market", requested_qty_base=exec_qty, executed_qty_base=filled_qty,
            price_quote=round(fill_q, 6), price_eur=unit_eur, fx_rate_used=fx_used, fx_source=fx_src,
            notional_eur=round(notional_eur, 4), fee_eur=fee_eur, fx_cost_eur=round(fx_cost_eur, 4),
            slippage_bps=rules.slippage_bps, status="PARTIALLY_FILLED" if is_partial else "FILLED",
            reason=proposal.reason, created_at=now,
        )
        if not self.db.save_paper_order_atomic(order):
            dec = PaperDecisionRecord(
                account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
                event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
                pair=pair, side="BUY", decision="SKIPPED_COOLDOWN", remaining_cash_eur=round(account.cash_eur, 2),
                reason="Duplicate order idempotency key already executed for this account.",
            )
            self._decide(dec)
            return dec, None, None

        if existing_pos:
            new_qty = existing_pos.quantity_base + filled_qty
            new_avg_q = ((existing_pos.avg_entry_price_quote * existing_pos.quantity_base) + (fill_q * filled_qty)) / new_qty
            new_avg_eur = ((existing_pos.avg_entry_price_eur * existing_pos.quantity_base) + notional_eur) / new_qty
            pos = PaperAccountPosition(
                account_id=account_id, pair=pair, quote_currency=quote_ccy, quantity_base=round(new_qty, 8),
                avg_entry_price_quote=round(new_avg_q, 6), avg_entry_price_eur=round(new_avg_eur, 6),
                entry_eur_usd_rate=self._blended_fx(existing_pos, filled_qty, fill_q, fx_used),
                current_price_quote=round(fill_q, 6), current_price_eur=round(fill_q / fx_used, 6),
                cost_basis_eur=round(new_qty * new_avg_eur, 4),
                entry_fee_eur=round(existing_pos.entry_fee_eur + fee_eur, 4),
                entry_fx_cost_eur=round(existing_pos.entry_fx_cost_eur + fx_cost_eur, 4),
                event_id=event_id or existing_pos.event_id,
                thesis_id=thesis_id or existing_pos.thesis_id,
                thesis_expires_at=(thesis.expires_at if thesis else existing_pos.thesis_expires_at),
                correlated_event_cluster=cluster or existing_pos.correlated_event_cluster,
                stop_loss_quote=proposal.stop_loss, take_profit_quote=proposal.expected_target,
                opened_at=existing_pos.opened_at, updated_at=now,
            )
        else:
            pos = PaperAccountPosition(
                account_id=account_id, pair=pair, quote_currency=quote_ccy, quantity_base=filled_qty,
                avg_entry_price_quote=round(fill_q, 6), avg_entry_price_eur=unit_eur,
                entry_eur_usd_rate=fx_used, current_price_quote=round(fill_q, 6), current_price_eur=round(fill_q / fx_used, 6),
                cost_basis_eur=round(notional_eur, 4),
                entry_fee_eur=fee_eur,
                entry_fx_cost_eur=round(fx_cost_eur, 4),
                event_id=event_id,
                thesis_id=thesis_id,
                thesis_expires_at=thesis.expires_at if thesis else None,
                correlated_event_cluster=cluster,
                stop_loss_quote=proposal.stop_loss, take_profit_quote=proposal.expected_target,
                opened_at=now, updated_at=now,
            )
        self.db.upsert_paper_position(pos)

        trade = PaperAccountTrade(
            account_id=account_id, order_id=order.id, signal_id=proposal.id,
            event_id=event_id, thesis_id=thesis_id,
            strategy_name=self.config.dual_paper.strategy_name, pair=pair, quote_currency=quote_ccy,
            side="BUY", quantity_base=filled_qty, entry_price_quote=round(fill_q, 6),
            entry_price_eur=unit_eur, entry_fx_rate=fx_used, fx_source=fx_src,
            notional_eur=round(notional_eur, 4), fee_eur=fee_eur, fx_cost_eur=round(fx_cost_eur, 4),
            status="OPEN", opened_at=now, reason=proposal.reason,
        )
        self.db.save_paper_trade(trade)

        account.cash_eur = round(account.cash_eur - total_debit_eur, 4)
        account.total_fees_eur = round(account.total_fees_eur + fee_eur, 4)
        account.total_fx_costs_eur = round(account.total_fx_costs_eur + fx_cost_eur, 4)
        account.updated_at = now
        self.db.save_paper_account(account)

        dec = PaperDecisionRecord(
            account_id=account_id, session_id=account.session_id, signal_id=proposal.id,
            event_id=event_id, thesis_id=thesis_id, strategy_name=self.config.dual_paper.strategy_name,
            pair=pair, side="BUY", decision="PARTIALLY_EXECUTED" if is_partial else "EXECUTED",
            intended_allocation_eur=round(intended_alloc_eur, 2), executable_allocation_eur=round(notional_eur, 2),
            estimated_fee_eur=fee_eur, estimated_round_trip_cost_eur=est_round_trip_cost_eur,
            remaining_cash_eur=account.cash_eur, risk_eur=round(est_risk_eur, 2),
            fx_rate_used=fx_used, fx_source=fx_src,
            reason=f"Executed {filled_qty} {base_asset} (~€{notional_eur:.2f}) at €{unit_eur:.4f} (entry fee €{fee_eur:.4f}).",
        )
        self._decide(dec)
        return dec, order, trade

    @staticmethod
    def _blended_fx(pos: PaperAccountPosition, add_qty: float, add_price: float, add_fx: float) -> float:
        """Rate that keeps the combined EUR mid cost basis exact across two entries."""
        total_quote = pos.avg_entry_price_quote * pos.quantity_base + add_price * add_qty
        total_eur = pos.avg_entry_price_quote * pos.quantity_base / pos.entry_eur_usd_rate + add_price * add_qty / add_fx
        return total_quote / total_eur if total_eur > 0 else add_fx

    def _thesis_entry_block(self, thesis: InvestmentThesis, snapshot: MarketSnapshot, quote_ccy: str) -> tuple[Optional[str], str]:
        rules = self.config.dual_paper.execution_rules
        mcfg = self.config.dual_paper.macro_engine
        now = datetime.now(timezone.utc)
        if thesis.expires_at and now >= _parse_iso(thesis.expires_at):
            return "SKIPPED_THESIS_EXPIRED", "Thesis horizon has already elapsed."
        if now - _parse_iso(thesis.created_at) > timedelta(hours=mcfg.entry_window_hours):
            return "SKIPPED_THESIS_EXPIRED", f"Entry window of {mcfg.entry_window_hours}h after the thesis has closed."
        ask = snapshot.best_ask or snapshot.last_price
        # Only comparable on the pair the reference was observed on.
        if thesis.reference_price and thesis.reference_price > 0 and snapshot.pair == thesis.pair:
            move = (ask - thesis.reference_price) / thesis.reference_price * 100.0
            if move >= max(thesis.net_expected_value_pct, 0.0) and move > 0:
                return "SKIPPED_PRICED_IN", f"Price already moved {move:+.2f}% since the thesis (net EV was {thesis.net_expected_value_pct:+.2f}%)."
            if move <= thesis.bear_scenario.expected_return_pct < 0:
                return "SKIPPED_PRICED_IN", f"Price moved {move:+.2f}%, beyond the bear case: thesis invalidated by the market."
        cost = (2 * rules.taker_fee_bps + 2 * rules.slippage_bps) / 100.0 + (snapshot.spread_pct or 0.04)
        if quote_ccy == "USD":
            cost += self.config.dual_paper.fx.fx_spread_bps / 100.0
        net = thesis.gross_expected_value_pct - cost
        if thesis.gross_expected_value_pct and net < mcfg.min_net_ev_pct:
            return "SKIPPED_UNECONOMICAL_FEES", f"Net EV {net:+.3f}% at the observed spread is below {mcfg.min_net_ev_pct:.3f}%."
        return None, ""

    def _record_equity_snapshot(
        self,
        account_id: str,
        snapshots: dict[str, Optional[MarketSnapshot]],
        fx_rate: Optional[FxRate],
    ) -> PaperEquityPoint:
        account = self.db.get_paper_account(account_id)
        assert account is not None
        invested_eur, unrealized_eur, _, all_fx_ok, prices_fresh = self._mark_positions_to_market(account_id, snapshots, fx_rate)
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
            prices_fresh=prices_fresh,
        )
        self.db.append_paper_equity_point(pt)
        return pt

    def candidate_events(self) -> list[NewsEvent]:
        since = datetime.now(timezone.utc) - timedelta(hours=self.config.news.max_event_age_hours)
        return self.db.list_recent_news_events(since.isoformat())

    def _existing_thesis(self, event: NewsEvent) -> Optional[InvestmentThesis]:
        for t in self.db.list_investment_theses(limit=5, event_id=event.id):
            if t.event_revision == event.revision and t.model_used != "unavailable":
                return t
        return None

    def gather_intelligence(
        self,
        skip_news_fetch: bool = False,
        use_ai: bool = True,
        pairs: Optional[list[str]] = None,
        analyze: bool = True,
    ) -> dict[str, Any]:
        """News -> verification -> committee. Slow (local LLM), so it runs BEFORE the price scan.

        `analyze=False` keeps everything except new model calls, for a scan that is already in hand.
        """
        target_pairs = [p.upper() for p in (pairs or Universe(self.config, self.db).active_pairs())]
        candles_by_pair: dict[str, list] = {}
        technicals: dict[str, TechnicalAnalysis] = {}
        snapshots: dict[str, Optional[MarketSnapshot]] = {}
        recent_returns: dict[str, float] = {}
        for pair in target_pairs:
            candles = self.market_feed.fetch_public_ohlcv_warmup(pair)
            snap = self.market_feed.get_latest_browser_snapshot(pair)
            candles_by_pair[pair] = candles
            snapshots[pair] = snap if self._fresh(snap) else None
            if len(candles) >= 2 and candles[-2].close > 0:
                recent_returns[pair] = ((candles[-1].close - candles[-2].close) / candles[-2].close) * 100.0
            technicals[pair] = analyze_technicals(
                pair, candles, snapshot=snapshots[pair],
                rsi_oversold=self.config.strategy.rsi_oversold,
                rsi_overbought=self.config.strategy.rsi_overbought,
            )

        source_status: dict[str, str] = {}
        if not skip_news_fetch:
            raw_items, source_status = self.news_collector.collect_all()
            self.db.save_research_items([(i, content_hash(i)) for i in raw_items])
            self.news_analyzer.analyze_items(
                raw_items, recent_returns_pct=recent_returns, candles_by_pair=candles_by_pair, use_ai=False
            )
        news_events = self.candidate_events()

        refresh_cross_asset(self.config, self.db, target_pairs, feed=self.market_feed)

        outlook = self.decision_engine.build_market_outlook(technicals, news_events[:50], compute_correlations(candles_by_pair))
        self.db.set_state("latest_outlook_json", outlook.model_dump_json())
        self.db.set_state("latest_technicals_json", json.dumps({p: ta.model_dump() for p, ta in technicals.items()}))

        analyses_out: list[dict[str, Any]] = []
        theses_out: list[dict[str, Any]] = []
        model_down = use_ai and not self.macro_engine.reasoning_available()
        if use_ai and analyze:
            self.db.set_state("analysis_last_attempt", utc_now_iso())
        if model_down:
            # One recorded state, not a fresh empty analysis of the same event on every tick.
            self.db.set_state("ollama_status", "UNAVAILABLE")
        if use_ai and analyze and not model_down and not self.risk.is_emergency_stopped()[0]:
            rank = {"HIGH": 2, "MEDIUM": 1, "LOW": 0}
            queue = sorted(
                (e for e in news_events if e.confirmed and not e.retracted and not e.timestamp_estimated),
                key=lambda e: (rank[e.expected_impact], e.highest_tier == "official", e.published_at or e.occurred_at),
                reverse=True,
            )
            budget = self.config.dual_paper.macro_engine.max_new_analyses_per_cycle
            rules = self.config.dual_paper.execution_rules
            rt_cost_pct = (2 * rules.taker_fee_bps + 2 * rules.slippage_bps) / 100.0 + 0.04
            for ev in queue:
                if budget <= 0:
                    break
                if self._existing_thesis(ev) is not None:
                    continue  # unchanged event: never re-spend reasoning on it
                material, _ = self.macro_engine.triage_materiality(ev)
                if not material:
                    continue
                budget -= 1
                analysis, thesis = self.macro_engine.analyze_and_decide(
                    ev, snapshots, technicals, round_trip_cost_pct=rt_cost_pct, preferred_quote="EUR"
                )
                analyses_out.append(analysis.model_dump())
                theses_out.append(thesis.model_dump())
                if not analysis.ai_available:
                    break  # model is down; stop asking this cycle

        return {
            "pairs": target_pairs,
            "news_events": news_events,
            "technicals": technicals,
            "source_status": source_status,
            "analyses": analyses_out,
            "theses": theses_out,
            "use_ai": use_ai,
            "model_down": model_down,
        }

    def pending_theses(self) -> list[InvestmentThesis]:
        """ACTIVE, unexpired theses still inside their entry window (shared by both accounts)."""
        now = datetime.now(timezone.utc)
        window = timedelta(hours=self.config.dual_paper.macro_engine.entry_window_hours)
        return [
            t for t in reversed(self.db.list_investment_theses(limit=50, active_only=True))
            if t.pair and now - _parse_iso(t.created_at) <= window and not (t.expires_at and now >= _parse_iso(t.expires_at))
        ]

    def latest_scan_job_id(self) -> Optional[str]:
        needed = set(Universe(self.config, self.db).active_pairs())
        jobs = [
            j for j in self.db.list_browser_jobs(50, statuses=("VALIDATED",))
            if j.job_type == "multi_pair_scan" and needed <= set(j.payload.get("pairs", []))
        ]
        return max(jobs, key=lambda j: j.created_at).id if jobs else None

    def execute_cycle(self, intel: dict[str, Any], scan_job_id: Optional[str] = None) -> dict[str, Any]:
        """Manage positions on validated observations; open new ones only against this cycle's scan."""
        session, accounts = self.ensure_initialized()
        stopped, stop_reason = self.risk.is_emergency_stopped()
        target_pairs: list[str] = intel["pairs"]
        news_events: list[NewsEvent] = self.candidate_events()
        fx_rate = self.fx.get_eur_usd_rate()

        snapshots: dict[str, Optional[MarketSnapshot]] = {}
        stale: dict[str, str] = {}
        for pair in target_pairs:
            snap = self.market_feed.get_latest_browser_snapshot(pair)
            ok, _, reason = check_snapshot(snap, self._max_age(), require_bid_ask=True)
            snapshots[pair] = snap
            if not ok:
                stale[pair] = reason

        # A cached snapshot from an earlier cycle can mark a position, but never authorise an entry.
        proof = verify_scan(self.db, scan_job_id, target_pairs, self._max_age())

        # The seven-day clock starts at the first fully validated Revolut X scan.
        if session.status == "PAUSED" and proof.ok and not stopped and session.strategy_name == self.config.dual_paper.strategy_name:
            blockers = activation_blockers(self, require_model=intel["use_ai"])
            if blockers:
                self.db.log_event("dual_paper", "Session not started: " + "; ".join(blockers), level="WARNING")
            else:
                session = self.activate_session()

        exits_by_acct = {aid: self.manage_open_positions(aid, snapshots, news_events, fx_rate) for aid in accounts}

        shared: list[tuple[InvestmentThesis, TradeProposal]] = []
        # A session from another strategy or one that has finished never opens new risk.
        entries_allowed = (
            not stopped
            and proof.ok
            and session.status == "ACTIVE"
            and datetime.now(timezone.utc) < _parse_iso(session.ends_at)
            and session.strategy_name == self.config.dual_paper.strategy_name
        )
        if entries_allowed:
            for thesis in self.pending_theses():
                snap = proof.snapshots.get(thesis.pair or "")
                if snap is None:
                    continue
                prop = self.macro_engine.thesis_to_proposal(thesis, snap, intel["technicals"].get(thesis.pair))
                if prop is not None:
                    self.db.save_signal(prop)
                    shared.append((thesis, prop))

        ranked, outranked = rank(shared)
        shared = [(c.thesis, c.proposal) for c in ranked]
        allocation = [
            {"rank": i + 1, "pair": c.proposal.pair, "side": c.proposal.side, "score": c.score, "event_id": c.thesis.event_id, "status": "CONSIDERED"}
            for i, c in enumerate(ranked)
        ] + [
            {"rank": None, "pair": c.proposal.pair, "side": c.proposal.side, "score": c.score, "event_id": c.thesis.event_id, "status": why}
            for c, why in outranked
        ]

        decisions_by_acct: dict[str, list[dict[str, Any]]] = {aid: [] for aid in accounts}
        for thesis, prop in shared:
            for aid in accounts:
                if prop.side == "BUY" and self.db.has_paper_order(aid, "BUY", event_id=thesis.event_id):
                    continue  # one entry per event per account, ever
                if prop.side == "SELL" and (
                    self.db.has_paper_order(aid, "SELL", signal_id=prop.id)
                    or not any(p.pair == prop.pair for p in self.db.list_paper_positions(aid))
                ):
                    continue
                dec, _, _ = self.evaluate_account_for_signal(aid, prop, proof.snapshots.get(prop.pair) or snapshots[prop.pair], fx_rate, thesis=thesis)  # type: ignore[arg-type]
                decisions_by_acct[aid].append(dec.model_dump())

        if not shared:
            ai_down = intel.get("model_down", False) or any(not a.get("ai_available") for a in intel["analyses"])
            if stopped:
                code, reason = "SKIPPED_EMERGENCY_STOP", f"Emergency STOP active: {stop_reason}"
            elif not proof.ok:
                code, reason = "WAITING_FOR_BROWSER_WORKER", "No validated Revolut X scan this cycle: " + "; ".join(proof.failures[:3])
            elif not intel["use_ai"]:
                code, reason = "NO_TRADE", "AI committee skipped (--no-ai); monitoring existing positions only."
            elif ai_down:
                code, reason = "SKIPPED_AI_UNAVAILABLE", "Reasoning model unavailable (fail-closed NO_TRADE)."
            elif not entries_allowed:
                code, reason = "NO_TRADE", f"Session {session.status}/{session.strategy_name} does not accept entries."
            else:
                code, reason = "NO_TRADE", "No verified event currently passes the committee, challenge and EV gates."
            for aid in accounts:
                acct = self.db.get_paper_account(aid)
                if acct:
                    dec = PaperDecisionRecord(
                        account_id=aid, session_id=acct.session_id,
                        strategy_name=self.config.dual_paper.strategy_name,
                        pair="ALL", side="NONE", decision=code,  # type: ignore[arg-type]
                        remaining_cash_eur=acct.cash_eur,
                        fx_rate_used=fx_rate.rate if fx_rate.available else None,
                        fx_source=fx_rate.source, reason=reason,
                    )
                    decisions_by_acct[aid].append(self._decide(dec).model_dump())

        for aid in accounts:
            self._record_equity_snapshot(aid, snapshots, fx_rate)

        return {
            "timestamp": utc_now_iso(),
            "session": session.model_dump(),
            "strategy_name": self.config.dual_paper.strategy_name,
            "fx_rate": fx_rate.model_dump(),
            "pairs_scanned": target_pairs,
            "stale_pairs": stale,
            "scan": proof.summary(),
            "events_analyzed": len(intel["analyses"]),
            "analyses": intel["analyses"],
            "theses": intel["theses"],
            "allocation": allocation,
            "shared_signals_count": len(shared),
            "shared_signals": [p.model_dump() for _, p in shared],
            "exits": exits_by_acct,
            "decisions": decisions_by_acct,
            "reports": self.write_daily_reports(),
        }

    def run_shared_cycle(
        self,
        skip_news_fetch: bool = False,
        use_ai: bool = True,
        pairs: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """One shared PAPER_NEWS_MACRO_V1 cycle across BOTH accounts on already-ingested prices."""
        owner = new_id("cycle")
        if not self.db.acquire_lock("dual_paper_cycle", owner, ttl_seconds=1800):
            return {"timestamp": utc_now_iso(), "skipped": True, "reason": "Another dual paper cycle is running."}
        try:
            intel = self.gather_intelligence(skip_news_fetch, use_ai, pairs)
            return self.execute_cycle(intel, scan_job_id=self.latest_scan_job_id())
        finally:
            self.db.release_lock("dual_paper_cycle", owner)

    def get_account_summary(self, account_id: str) -> dict[str, Any]:
        acct = self.db.get_paper_account(account_id)
        if acct is None:
            raise KeyError(f"Unknown paper account: {account_id}")
        acfg = self._acct_cfg(account_id)
        positions = self.db.list_paper_positions(account_id)
        sid = acct.session_id
        trades = [t for t in self.db.list_paper_trades(account_id, limit=5000)]
        orders = [o for o in self.db.list_paper_orders(account_id, limit=5000) if o.session_id == sid]
        decisions = [d for d in self.db.list_paper_decisions(account_id, limit=5000) if d.session_id == sid]
        curve = [e for e in self.db.list_paper_equity_curve(account_id, limit=5000) if e.session_id == sid]
        order_ids = {o.id for o in orders}
        trades = [t for t in trades if t.order_id in order_ids]

        invested_eur = round(sum(p.quantity_base * p.current_price_eur for p in positions), 2)
        unrealized_eur = round(sum(p.unrealized_pnl_eur for p in positions), 2)
        unrealized_fx_eur = round(sum(p.unrealized_fx_pnl_eur for p in positions), 2)
        equity_eur = round(acct.cash_eur + invested_eur, 2)
        total_net_pnl_eur = round(equity_eur - acct.starting_capital_eur, 2)
        return_pct = round((equity_eur - acct.starting_capital_eur) / acct.starting_capital_eur * 100.0, 3) if acct.starting_capital_eur > 0 else 0.0

        closed_trades = [t for t in trades if t.status == "CLOSED"]
        wins = [t for t in closed_trades if t.total_pnl_eur > 0.001]
        losses = [abs(t.total_pnl_eur) for t in closed_trades if t.total_pnl_eur < -0.001]
        gross_profit = sum(t.total_pnl_eur for t in wins)
        gross_loss = sum(losses)
        profit_factor = round(gross_profit / gross_loss, 3) if gross_loss > 0 else None  # undefined without losses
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

        open_entry_costs = round(sum(p.entry_fee_eur + p.entry_fx_cost_eur for p in positions), 4)
        # Compare unrounded sums: rounding each term first invents cent-level "discrepancies".
        exact_equity = acct.cash_eur + sum(p.quantity_base * p.current_price_eur for p in positions)
        exact_ledger = (
            acct.starting_capital_eur + acct.realized_pnl_eur
            + sum(p.unrealized_pnl_eur for p in positions) - open_entry_costs
        )
        recon_residual = round(exact_equity - exact_ledger, 2)

        return {
            "account_id": account_id,
            "label": acct.label,
            "open_entry_costs_eur": open_entry_costs,
            "reconciliation_residual_eur": recon_residual,
            "reconciled": abs(recon_residual) <= 0.05,
            "stale_marks": bool(curve and not curve[-1].prices_fresh),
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
            "equity_curve": [e.model_dump() for e in curve[-500:]],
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

    def write_experiment_report(self, session: PaperSessionRecord) -> str:
        """End-of-experiment comparison of the two accounts. Open positions are shown, not closed."""
        comparison = self.get_comparison_summary()
        accounts = comparison["accounts"]
        keys = (
            "starting_capital_eur", "current_equity_eur", "return_pct", "realized_pnl_eur", "unrealized_pnl_eur",
            "trading_fees_eur", "fx_costs_eur", "max_drawdown_pct", "trade_count", "closed_trade_count",
            "win_rate_pct", "profit_factor", "open_positions_count", "skipped_decisions_count", "reconciled", "stale_marks",
        )
        closed = min(accounts[a]["closed_trade_count"] for a in ("PAPER_LARGE", "PAPER_SMALL"))
        report = {
            "session": session.model_dump(),
            "accounts": {a: {k: accounts[a][k] for k in keys} for a in ("PAPER_LARGE", "PAPER_SMALL")},
            "open_positions": {a: accounts[a]["positions"] for a in ("PAPER_LARGE", "PAPER_SMALL")},
            "sample_warning": None if closed >= 30 else f"Only {closed} closed trades: no conclusion about profitability is supported.",
            "generated_at": utc_now_iso(),
        }
        out = self.config.resolve_path(self.config.dual_paper.reports_dir) / "experiments" / f"{session.id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(out)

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
