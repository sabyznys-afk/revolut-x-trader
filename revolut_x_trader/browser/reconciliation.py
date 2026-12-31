"""Authoritative Revolut X portfolio reconciliation & discrepancy detection.

The real Revolut X account (read through Antigravity's native webview_browser) is
the sole source of truth for LIVE balances, holdings, and open orders.

On missing, expired, drifted, or ambiguous UI data:
- PRESERVE the previous PortfolioState snapshot (never fabricate zeros).
- FLAG the discrepancy in `reconciliation_reports`.
- SUSPEND LIVE execution (`live_suspended = "true"`).
"""

from typing import Any, Optional

from revolut_x_trader.browser.parsers import (
    parse_available_balance,
    parse_balances_rows,
    parse_exchange_order_rows,
)
from revolut_x_trader.browser.selectors import check_ui_drift
from revolut_x_trader.models import (
    AssetBalance,
    PortfolioState,
    ReconciliationReport,
    utc_now_iso,
)
from revolut_x_trader.storage.db import Database


class PortfolioReconciler:
    def __init__(self, db: Database, required_landmarks: Optional[list[str]] = None, qty_tolerance_pct: float = 1.0):
        self.db = db
        self.required_landmarks = required_landmarks or [
            "pair_selector_button",
            "ticker_heading",
            "order_book_tab",
            "available_group",
            "order_sides_tablist",
            "order_types_tablist",
            "quote_currency_input",
            "base_currency_input",
        ]
        self.qty_tolerance_pct = qty_tolerance_pct

    def reconcile(self, result: dict[str, Any], allowed_pairs: Optional[list[str]] = None) -> ReconciliationReport:
        allowed = set(p.upper() for p in (allowed_pairs or ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"]))
        now = utc_now_iso()

        authenticated = bool(result.get("authenticated", False))
        session_expired = bool(result.get("session_expired", False))
        landmarks = result.get("landmarks") if isinstance(result.get("landmarks"), dict) else None

        # 1. Check auth / session expiry FIRST (a login page naturally lacks trading landmarks)
        if session_expired or not authenticated:
            self.db.set_state("browser_authenticated", "false")
            self.db.set_state("browser_session_expired", "true" if session_expired else "false")
            self.db.set_state("reconciliation_status", "SESSION_EXPIRED" if session_expired else "INCOMPLETE")
            self.db.set_state("reconciliation_last_at", now)
            self.db.set_state("live_suspended", "true")
            self.db.set_state(
                "live_suspended_reason",
                "Revolut X session expired — user must log in manually." if session_expired else "Session unauthenticated.",
            )
            report = ReconciliationReport(
                status="SESSION_EXPIRED" if session_expired else "INCOMPLETE",
                authenticated=False,
                session_expired=session_expired,
                discrepancies=[{"type": "SESSION_EXPIRED" if session_expired else "UNAUTHENTICATED"}],
                preserved_previous_snapshot=True,
                live_suspended=True,
                summary="Unauthenticated or expired Revolut X session; previous portfolio snapshot preserved and LIVE suspended.",
            )
            self.db.save_reconciliation_report(report)
            return report

        # 2. Check UI drift on authenticated trading page
        if landmarks is not None:
            drift = check_ui_drift(landmarks, self.required_landmarks)
            if drift["ui_drift_detected"]:
                self.db.set_state("ui_drift_detected", "true")
                self.db.set_state("reconciliation_status", "UI_DRIFT")
                self.db.set_state("reconciliation_last_at", now)
                self.db.set_state("live_suspended", "true")
                self.db.set_state("live_suspended_reason", f"UI drift during reconciliation: {drift['missing_landmarks']}")
                report = ReconciliationReport(
                    status="UI_DRIFT",
                    authenticated=authenticated,
                    session_expired=session_expired,
                    discrepancies=[{"type": "UI_DRIFT", "missing_landmarks": drift["missing_landmarks"]}],
                    preserved_previous_snapshot=True,
                    live_suspended=True,
                    summary=f"UI drift detected ({drift['missing_landmarks']}); previous snapshot preserved and LIVE suspended.",
                    details=drift,
                )
                self.db.save_reconciliation_report(report)
                return report

        self.db.set_state("browser_authenticated", "true")
        self.db.set_state("browser_session_expired", "false")

        # 3. Parse balances — refuse to invent missing balances
        raw_avail = result.get("available_text")
        avail_usd = parse_available_balance(str(raw_avail)) if raw_avail is not None else None
        raw_balance_rows = result.get("balances_rows") or []
        detailed_balances = parse_balances_rows(raw_balance_rows) if raw_balance_rows else []

        if avail_usd is None and not detailed_balances:
            self.db.set_state("reconciliation_status", "INCOMPLETE")
            self.db.set_state("reconciliation_last_at", now)
            self.db.set_state("live_suspended", "true")
            self.db.set_state("live_suspended_reason", "Revolut X UI did not return parseable balance information.")
            report = ReconciliationReport(
                status="INCOMPLETE",
                authenticated=True,
                session_expired=False,
                discrepancies=[{"type": "MISSING_BALANCES", "available_text": raw_avail}],
                preserved_previous_snapshot=True,
                live_suspended=True,
                summary="Missing or ambiguous balance UI output; previous snapshot preserved and LIVE suspended.",
            )
            self.db.save_reconciliation_report(report)
            return report

        # Build authoritative balances dict
        balances_map: dict[str, float] = {}
        for b in detailed_balances:
            balances_map[b.asset.upper()] = b.total if b.total > 0 else b.available
        if avail_usd is not None:
            balances_map.setdefault("USD", avail_usd)
            if not any(b.asset.upper() == "USD" for b in detailed_balances):
                detailed_balances.insert(0, AssetBalance(asset="USD", available=avail_usd, reserved=0.0, total=avail_usd, usd_value=avail_usd))
        else:
            avail_usd = next((b.available for b in detailed_balances if b.asset.upper() == "USD"), 0.0)

        # 4. Parse open orders and order history
        raw_open_rows = result.get("open_order_rows") or []
        raw_hist_rows = result.get("order_history_rows") or []
        open_orders = parse_exchange_order_rows(raw_open_rows, default_source="open") if raw_open_rows else []
        history_orders = parse_exchange_order_rows(raw_hist_rows, default_source="history") if raw_hist_rows else []

        # If text fallback supplied without structured rows
        if not open_orders and result.get("open_orders_text"):
            open_orders = parse_exchange_order_rows([result["open_orders_text"]], default_source="open")
        if not history_orders and result.get("order_history_text"):
            history_orders = parse_exchange_order_rows([result["order_history_text"]], default_source="history")

        # 5. Reconcile exchange holdings vs local LIVE positions (exchange is source of truth)
        discrepancies: list[dict[str, Any]] = []
        local_positions = {p.pair.upper(): p for p in self.db.list_positions(mode="LIVE")}
        total_exposure_usd = 0.0

        for asset, bal_qty in balances_map.items():
            if asset in ("USD", "EUR", "USDC", "USDT"):
                continue
            pair = f"{asset}-USD"
            if pair not in allowed and bal_qty > 1e-8:
                discrepancies.append({
                    "type": "UNTRACKED_EXCHANGE_HOLDING",
                    "asset": asset,
                    "exchange_qty": bal_qty,
                })
                continue
            snap = self.db.get_latest_snapshot(pair)
            price = snap.last_price if snap else (local_positions[pair].current_price if pair in local_positions else 0.0)
            total_exposure_usd += bal_qty * price

            local_pos = local_positions.get(pair)
            if local_pos and bal_qty > 1e-8:
                diff_pct = abs(local_pos.quantity_base - bal_qty) / max(1e-8, bal_qty) * 100.0
                if diff_pct > self.qty_tolerance_pct:
                    discrepancies.append({
                        "type": "QUANTITY_MISMATCH",
                        "pair": pair,
                        "local_qty": local_pos.quantity_base,
                        "exchange_qty": bal_qty,
                        "diff_pct": round(diff_pct, 3),
                    })
            elif not local_pos and bal_qty > 1e-8:
                discrepancies.append({
                    "type": "UNTRACKED_EXCHANGE_HOLDING",
                    "pair": pair,
                    "exchange_qty": bal_qty,
                })

        for pair, local_pos in local_positions.items():
            asset = pair.split("-")[0]
            ex_qty = balances_map.get(asset, 0.0)
            if local_pos.quantity_base > 1e-8 and ex_qty <= 1e-8 and detailed_balances:
                discrepancies.append({
                    "type": "LOCAL_POSITION_MISSING_ON_EXCHANGE",
                    "pair": pair,
                    "local_qty": local_pos.quantity_base,
                    "exchange_qty": 0.0,
                })

        # 6. Check open orders against locally tracked orders
        local_live_refs = {o.exchange_order_ref for o in self.db.list_orders(limit=200, mode="LIVE") if o.exchange_order_ref}
        for ex_ord in open_orders:
            if ex_ord.order_ref and ex_ord.order_ref not in local_live_refs:
                discrepancies.append({
                    "type": "UNTRACKED_OPEN_ORDER",
                    "order_ref": ex_ord.order_ref,
                    "pair": ex_ord.pair,
                    "side": ex_ord.side,
                    "status": ex_ord.status,
                })

        # 7. Persist authoritative LIVE snapshot (even if discrepancies exist, record what exchange reports)
        pf = PortfolioState(
            mode="LIVE",
            source="revolut_x_browser_reconciled",
            authenticated=True,
            cash_quote_usd=round(avail_usd, 4),
            total_equity_usd=round(avail_usd + total_exposure_usd, 4),
            total_exposure_usd=round(total_exposure_usd, 4),
            realized_pnl_today_usd=round(self.db.get_realized_pnl_today("LIVE", now[:10]), 4),
            balances=balances_map,
            detailed_balances=detailed_balances,
            positions=list(local_positions.values()),
            open_orders=[o.model_dump() for o in open_orders],
            updated_at=now,
        )
        self.db.save_portfolio_snapshot(pf)

        has_discrepancy = len(discrepancies) > 0
        status = "DISCREPANCY" if has_discrepancy else "OK"
        self.db.set_state("reconciliation_status", status)
        self.db.set_state("reconciliation_last_at", now)
        if has_discrepancy:
            self.db.set_state("live_suspended", "true")
            self.db.set_state("live_suspended_reason", f"{len(discrepancies)} portfolio reconciliation discrepancy(ies) detected")
        else:
            self.db.set_state("live_suspended", "false")
            self.db.set_state("live_suspended_reason", "")

        report = ReconciliationReport(
            status=status,  # type: ignore[arg-type]
            authenticated=True,
            session_expired=False,
            discrepancies=discrepancies,
            preserved_previous_snapshot=False,
            live_suspended=has_discrepancy,
            balances_count=len(detailed_balances),
            open_orders_count=len(open_orders),
            history_count=len(history_orders),
            summary=(
                f"Reconciled OK: {len(detailed_balances)} balance(s), {len(open_orders)} open order(s), {len(history_orders)} history row(s)."
                if not has_discrepancy
                else f"Reconciliation flagged {len(discrepancies)} discrepancy(ies); LIVE suspended pending review."
            ),
            details={"open_orders": [o.model_dump() for o in open_orders[:20]], "history_sample": [h.model_dump() for h in history_orders[:20]]},
        )
        self.db.save_reconciliation_report(report)
        self.db.log_event("reconciliation", report.summary, level="WARNING" if has_discrepancy else "INFO", payload={"discrepancies": discrepancies})
        return report
