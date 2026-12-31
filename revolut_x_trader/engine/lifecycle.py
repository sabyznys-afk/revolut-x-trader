"""Complete persistent order execution lifecycle state machine.

State machine:
    PROPOSED
      -> RISK_APPROVED
      -> PREVIEW_PENDING
      -> PREVIEW_VALIDATED
      -> SUBMISSION_PENDING
      -> SUBMITTED
      -> OPEN / PARTIALLY_FILLED / FILLED / REJECTED / TIMEOUT_UNRECONCILED
      -> RECONCILED

STRICT GUARANTEES:
- Every transition is persisted in `order_state_transitions`.
- `SUBMITTED_CHECK_REQUIRED` or `ok: true` is NEVER interpreted as `FILLED`.
- Actual exchange execution evidence (matched order row with filled_qty > 0) is required before recording a fill.
- Uncertain timeouts move to `TIMEOUT_UNRECONCILED` and queue `reconcile_timeout`; orders are NEVER blindly repeated.
"""

from typing import Any, Optional

from revolut_x_trader.browser.parsers import parse_exchange_order_rows, parse_order_preview
from revolut_x_trader.models import (
    ExchangeOrderRow,
    OrderLifecycleState,
    OrderRecord,
    Position,
    TradeProposal,
    TradeRecord,
    utc_now_iso,
)
from revolut_x_trader.storage.db import Database

VALID_TRANSITIONS: dict[str, set[str]] = {
    "PROPOSED": {"RISK_APPROVED", "REJECTED", "BLOCKED"},
    "RISK_APPROVED": {"PREVIEW_PENDING", "REJECTED", "BLOCKED", "CANCELLED"},
    "PREVIEW_PENDING": {"PREVIEW_VALIDATED", "REJECTED", "BLOCKED", "CANCELLED"},
    "PREVIEW_VALIDATED": {"SUBMISSION_PENDING", "CANCELLED", "BLOCKED", "REJECTED"},
    "SUBMISSION_PENDING": {"SUBMITTED", "REJECTED", "TIMEOUT_UNRECONCILED", "BLOCKED"},
    "SUBMITTED": {"OPEN", "PARTIALLY_FILLED", "FILLED", "REJECTED", "CANCELLED", "TIMEOUT_UNRECONCILED"},
    "TIMEOUT_UNRECONCILED": {"OPEN", "PARTIALLY_FILLED", "FILLED", "REJECTED", "CANCELLED"},
    "OPEN": {"PARTIALLY_FILLED", "FILLED", "CANCELLED", "REJECTED"},
    "PARTIALLY_FILLED": {"PARTIALLY_FILLED", "FILLED", "CANCELLED"},
    "FILLED": {"RECONCILED"},
    "REJECTED": {"RECONCILED"},
    "CANCELLED": {"RECONCILED"},
    "BLOCKED": {"RECONCILED"},
    "RECONCILED": set(),
}


class InvalidLifecycleTransitionError(ValueError):
    pass


def _match_exchange_order(order: OrderRecord, rows: list[ExchangeOrderRow]) -> Optional[ExchangeOrderRow]:
    if not rows:
        return None
    # Priority 1: exact exchange_order_ref match
    if order.exchange_order_ref:
        for row in rows:
            if row.order_ref and row.order_ref == order.exchange_order_ref:
                return row
    # Priority 2: pair + side + approximate quantity/price match
    for row in rows:
        if row.pair and row.pair.upper() != order.pair.upper():
            continue
        if row.side and row.side.upper() != order.side.upper():
            continue
        qty_ref = row.requested_qty if row.requested_qty is not None else row.filled_qty
        if qty_ref and order.requested_base_qty > 0:
            qty_diff_pct = abs(qty_ref - order.requested_base_qty) / order.requested_base_qty * 100.0
            if qty_diff_pct <= 5.0:
                return row
    return None


class OrderLifecycleManager:
    def __init__(self, db: Database, browser_adapter: Any = None, max_slippage_pct: float = 0.35):
        self.db = db
        self.browser_adapter = browser_adapter
        self.max_slippage_pct = max_slippage_pct

    def transition(
        self,
        order: OrderRecord,
        to_state: OrderLifecycleState,
        browser_job_id: Optional[str] = None,
        evidence: Optional[dict[str, Any]] = None,
        reason: str = "",
        status_override: Optional[str] = None,
    ) -> OrderRecord:
        current = order.lifecycle_state
        allowed = VALID_TRANSITIONS.get(current, set())
        if to_state not in allowed:
            raise InvalidLifecycleTransitionError(
                f"Invalid transition for order {order.id}: {current} -> {to_state} (allowed: {sorted(allowed)})"
            )
        now = utc_now_iso()
        order.lifecycle_state = to_state
        if status_override:
            order.status = status_override  # type: ignore[assignment]
        elif to_state in ("SUBMITTED", "OPEN", "PARTIALLY_FILLED", "FILLED", "REJECTED", "CANCELLED", "TIMEOUT_UNRECONCILED", "BLOCKED"):
            order.status = to_state  # type: ignore[assignment]
        order.updated_at = now
        self.db.save_order(order)
        self.db.record_order_transition(
            order_id=order.id,
            proposal_id=order.proposal_id,
            from_state=current,
            to_state=to_state,
            browser_job_id=browser_job_id,
            evidence=evidence,
            reason=reason,
        )
        return order

    def reserve_proposal(self, proposal: TradeProposal, mode: str) -> tuple[bool, OrderRecord]:
        """Atomically reserve an order idempotency slot (PROPOSED -> RISK_APPROVED)."""
        order = OrderRecord(
            proposal_id=proposal.id,
            idempotency_key=proposal.idempotency_key,
            mode=mode,  # type: ignore[arg-type]
            pair=proposal.pair.upper(),
            side=proposal.side,
            order_type=proposal.order_type,
            requested_price=proposal.entry_price,
            requested_base_qty=proposal.trade_size_base,
            requested_quote_amount=proposal.trade_size_quote,
            remaining_base_qty=proposal.trade_size_base,
            status="PREPARED",
            lifecycle_state="PROPOSED",
            is_simulated=(mode == "PAPER"),
        )
        created, stored = self.db.reserve_order_atomic(order)
        if not created:
            return False, stored
        self.db.record_order_transition(
            order_id=stored.id,
            proposal_id=proposal.id,
            from_state=None,
            to_state="PROPOSED",
            reason="Order atomically reserved with unique idempotency key",
        )
        stored = self.transition(
            stored,
            "RISK_APPROVED",
            reason="Passed deterministic RiskManager evaluation",
        )
        proposal.status = "RISK_APPROVED"
        self.db.save_signal(proposal)
        return True, stored

    def queue_preview(self, order: OrderRecord, proposal: TradeProposal) -> tuple[OrderRecord, Any]:
        if self.browser_adapter is None:
            raise RuntimeError("browser_adapter is required to queue preview jobs")
        job = self.browser_adapter.queue_prepare_order(proposal, order_id=order.id)
        order.preview_job_id = job.id
        order = self.transition(
            order,
            "PREVIEW_PENDING",
            browser_job_id=job.id,
            reason="Queued non-submitting Revolut X order preview job",
        )
        proposal.status = "PREVIEW_PENDING"
        self.db.save_signal(proposal)
        return order, job

    def process_preview_result(
        self,
        order_id: str,
        result: dict[str, Any],
        browser_job_id: Optional[str] = None,
        max_slippage_pct: Optional[float] = None,
    ) -> dict[str, Any]:
        from revolut_x_trader.browser.bridge import OrderPreviewValidator

        order = self.db.get_order(order_id)
        if not order:
            return {"ok": False, "error": f"Unknown order_id {order_id}"}
        proposal = self.db.get_signal(order.proposal_id) if order.proposal_id else None
        if not proposal:
            order.error_message = "Missing linked proposal for preview validation"
            self.transition(order, "REJECTED", browser_job_id=browser_job_id, reason=order.error_message)
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Rejected cleanly", status_override="REJECTED")
            return {"ok": False, "error": order.error_message}

        if not result.get("ok", False) or result.get("session_expired"):
            reason = result.get("error") or "Browser preview failed or session expired"
            order.error_message = reason
            self.transition(order, "REJECTED", browser_job_id=browser_job_id, evidence=result, reason=reason)
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Preview rejected", status_override="REJECTED")
            proposal.status = "REJECTED"
            proposal.rejection_reasons = [reason]
            self.db.save_signal(proposal)
            return {"ok": False, "status": "REJECTED", "reasons": [reason]}

        raw_preview = result.get("preview") or {}
        preview = parse_order_preview(
            raw_preview,
            pair=str(result.get("pair", proposal.pair)),
            side=str(result.get("side", proposal.side)),
            order_type=str(result.get("order_type", proposal.order_type)),
        )
        ok, errs = OrderPreviewValidator.validate(
            proposal,
            preview,
            max_slippage_pct=max_slippage_pct if max_slippage_pct is not None else self.max_slippage_pct,
            require_auth=(order.mode == "LIVE"),
        )
        if not ok:
            order.error_message = "; ".join(errs)
            self.transition(order, "REJECTED", browser_job_id=browser_job_id, evidence=preview.model_dump(), reason=order.error_message)
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Preview validation failed", status_override="REJECTED")
            proposal.status = "REJECTED"
            proposal.rejection_reasons = errs
            self.db.save_signal(proposal)
            return {"ok": False, "status": "REJECTED", "reasons": errs}

        order = self.transition(
            order,
            "PREVIEW_VALIDATED",
            browser_job_id=browser_job_id,
            evidence=preview.model_dump(),
            reason="Order preview validated against proposal & slippage limits",
        )
        proposal.status = "PREVIEW_VALIDATED"
        self.db.save_signal(proposal)
        return {"ok": True, "status": "PREVIEW_VALIDATED", "order_id": order.id, "preview": preview.model_dump()}

    def queue_submission(self, order: OrderRecord, proposal: TradeProposal) -> tuple[OrderRecord, Any]:
        if order.lifecycle_state != "PREVIEW_VALIDATED":
            raise InvalidLifecycleTransitionError(
                f"Cannot submit order {order.id} from state {order.lifecycle_state}; PREVIEW_VALIDATED is required."
            )
        if self.browser_adapter is None:
            raise RuntimeError("browser_adapter is required to queue submission jobs")
        job = self.browser_adapter.queue_submit_and_verify(proposal, order_id=order.id)
        order.submit_job_id = job.id
        order = self.transition(
            order,
            "SUBMISSION_PENDING",
            browser_job_id=job.id,
            reason="Queued LIVE submit_and_verify job after preview validation",
        )
        proposal.status = "SUBMISSION_PENDING"
        self.db.save_signal(proposal)
        return order, job

    def _apply_exchange_evidence(
        self,
        order: OrderRecord,
        matched: Optional[ExchangeOrderRow],
        browser_job_id: Optional[str],
        source_label: str,
    ) -> dict[str, Any]:
        if matched is None:
            order.error_message = f"No matching execution evidence found in {source_label}; manual/timeout reconciliation required."
            if order.lifecycle_state != "TIMEOUT_UNRECONCILED":
                self.transition(
                    order,
                    "TIMEOUT_UNRECONCILED",
                    browser_job_id=browser_job_id,
                    evidence={"source": source_label},
                    reason=order.error_message,
                )
            if self.browser_adapter is not None and not order.reconcile_job_id:
                rjob = self.browser_adapter.queue_timeout_reconciliation(order)
                order.reconcile_job_id = rjob.id
                self.db.save_order(order)
            return {"ok": False, "status": "TIMEOUT_UNRECONCILED", "order_id": order.id, "reason": order.error_message}

        if matched.order_ref:
            order.exchange_order_ref = matched.order_ref

        if matched.status == "REJECTED":
            order.error_message = matched.raw_text or "Exchange rejected order"
            self.transition(order, "REJECTED", browser_job_id=browser_job_id, evidence=matched.model_dump(), reason="Exchange reported REJECTED")
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Rejection reconciled", status_override="REJECTED")
            return {"ok": False, "status": "REJECTED", "order_id": order.id}

        if matched.status == "CANCELLED":
            if matched.filled_qty > 0:
                order.executed_base_qty = matched.filled_qty
                order.remaining_base_qty = max(0.0, order.requested_base_qty - matched.filled_qty)
                if matched.avg_fill_price:
                    order.executed_price = matched.avg_fill_price
                    order.filled_quote_amount = round(matched.filled_qty * matched.avg_fill_price, 4)
                order.fees_quote = max(order.fees_quote, matched.fee_quote)
            self.transition(order, "CANCELLED", browser_job_id=browser_job_id, evidence=matched.model_dump(), reason="Exchange reported CANCELLED")
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Cancellation reconciled", status_override="CANCELLED")
            return {"ok": True, "status": "CANCELLED", "order_id": order.id}

        if matched.status == "FILLED" and matched.filled_qty > 0:
            fill_price = matched.avg_fill_price or matched.price or order.requested_price
            order.executed_base_qty = matched.filled_qty
            order.remaining_base_qty = 0.0
            order.executed_price = fill_price
            order.filled_quote_amount = round(matched.filled_qty * fill_price, 4)
            order.fees_quote = max(order.fees_quote, matched.fee_quote)
            if order.requested_price > 0:
                order.slippage_pct = round(abs(fill_price - order.requested_price) / order.requested_price * 100.0, 4)
            self.transition(order, "FILLED", browser_job_id=browser_job_id, evidence=matched.model_dump(), reason="Verified FILLED execution evidence")
            self._record_verified_trade(order)
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Fill reconciled to DB", status_override="FILLED")
            return {"ok": True, "status": "FILLED", "order_id": order.id, "executed_base_qty": order.executed_base_qty, "executed_price": fill_price}

        if matched.status == "PARTIALLY_FILLED" or (0 < matched.filled_qty < order.requested_base_qty * 0.999):
            fill_price = matched.avg_fill_price or matched.price or order.requested_price
            order.executed_base_qty = matched.filled_qty
            order.remaining_base_qty = max(0.0, order.requested_base_qty - matched.filled_qty)
            order.executed_price = fill_price
            order.filled_quote_amount = round(matched.filled_qty * fill_price, 4)
            order.fees_quote = max(order.fees_quote, matched.fee_quote)
            self.transition(order, "PARTIALLY_FILLED", browser_job_id=browser_job_id, evidence=matched.model_dump(), reason="Verified PARTIALLY_FILLED execution evidence")
            return {"ok": True, "status": "PARTIALLY_FILLED", "order_id": order.id, "filled_qty": matched.filled_qty, "remaining_qty": order.remaining_base_qty}

        # Open order resting on exchange order book
        self.transition(order, "OPEN", browser_job_id=browser_job_id, evidence=matched.model_dump(), reason="Verified OPEN order resting on exchange")
        return {"ok": True, "status": "OPEN", "order_id": order.id}

    def _record_verified_trade(self, order: OrderRecord) -> None:
        if not order.executed_base_qty or not order.executed_price:
            return
        now = utc_now_iso()
        existing_pos = {p.pair: p for p in self.db.list_positions(mode=order.mode)}.get(order.pair)
        notional = round(order.executed_base_qty * order.executed_price, 4)
        if order.side == "BUY":
            if existing_pos:
                new_qty = existing_pos.quantity_base + order.executed_base_qty
                avg_entry = ((existing_pos.avg_entry_price * existing_pos.quantity_base) + notional) / new_qty
                pos = Position(
                    pair=order.pair,
                    mode=order.mode,
                    side="LONG",
                    quantity_base=round(new_qty, 8),
                    avg_entry_price=round(avg_entry, 6),
                    current_price=order.executed_price,
                    unrealized_pnl_quote=round((order.executed_price - avg_entry) * new_qty, 4),
                    opened_at=existing_pos.opened_at,
                    updated_at=now,
                )
            else:
                pos = Position(
                    pair=order.pair,
                    mode=order.mode,
                    side="LONG",
                    quantity_base=round(order.executed_base_qty, 8),
                    avg_entry_price=round(order.executed_price, 6),
                    current_price=order.executed_price,
                    unrealized_pnl_quote=0.0,
                    opened_at=now,
                    updated_at=now,
                )
            self.db.upsert_position(pos)
            trd = TradeRecord(
                order_id=order.id,
                proposal_id=order.proposal_id,
                mode=order.mode,
                pair=order.pair,
                side="BUY",
                entry_price=order.executed_price,
                quantity_base=order.executed_base_qty,
                notional_quote=notional,
                fees_quote=order.fees_quote,
                status="OPEN",
                reason="Verified exchange BUY fill",
                opened_at=now,
            )
            self.db.save_trade(trd)
        else:
            entry_ref = existing_pos.avg_entry_price if existing_pos else order.executed_price
            pnl = (order.executed_price - entry_ref) * order.executed_base_qty - order.fees_quote
            pnl_pct = (pnl / (entry_ref * order.executed_base_qty) * 100.0) if (existing_pos and entry_ref > 0) else 0.0
            if existing_pos:
                existing_pos.quantity_base = round(max(0.0, existing_pos.quantity_base - order.executed_base_qty), 8)
                existing_pos.current_price = order.executed_price
                existing_pos.updated_at = now
                self.db.upsert_position(existing_pos)
            trd = TradeRecord(
                order_id=order.id,
                proposal_id=order.proposal_id,
                mode=order.mode,
                pair=order.pair,
                side="SELL",
                entry_price=entry_ref,
                exit_price=order.executed_price,
                quantity_base=order.executed_base_qty,
                notional_quote=notional,
                fees_quote=order.fees_quote,
                pnl_quote=round(pnl, 4),
                pnl_pct=round(pnl_pct, 4),
                status="CLOSED",
                reason="Verified exchange SELL fill",
                opened_at=existing_pos.opened_at if existing_pos else now,
                closed_at=now,
            )
            self.db.save_trade(trd)

        if order.proposal_id:
            prop = self.db.get_signal(order.proposal_id)
            if prop:
                prop.status = "EXECUTED"
                self.db.save_signal(prop)

    def process_submission_result(
        self,
        order_id: str,
        result: dict[str, Any],
        browser_job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Process submit_and_verify output. NEVER treats SUBMITTED_CHECK_REQUIRED as FILLED."""
        order = self.db.get_order(order_id)
        if not order:
            return {"ok": False, "error": f"Unknown order_id {order_id}"}

        raw_status = str(result.get("status", "")).upper()
        if raw_status == "BLOCKED":
            order.error_message = str(result.get("error", "Submission blocked"))
            self.transition(order, "BLOCKED", browser_job_id=browser_job_id, evidence=result, reason=order.error_message)
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Blocked before click", status_override="BLOCKED")
            return {"ok": False, "status": "BLOCKED", "order_id": order.id, "error": order.error_message}

        if raw_status == "REJECTED":
            order.error_message = str(result.get("error", "Submission rejected"))
            self.transition(order, "REJECTED", browser_job_id=browser_job_id, evidence=result, reason=order.error_message)
            self.transition(order, "RECONCILED", browser_job_id=browser_job_id, reason="Rejected on form", status_override="REJECTED")
            return {"ok": False, "status": "REJECTED", "order_id": order.id, "error": order.error_message}

        if raw_status == "TIMEOUT" or result.get("timed_out"):
            order.error_message = str(result.get("error", "Browser submission timed out — reconciliation required"))
            self.transition(order, "TIMEOUT_UNRECONCILED", browser_job_id=browser_job_id, evidence=result, reason=order.error_message)
            if self.browser_adapter is not None:
                rjob = self.browser_adapter.queue_timeout_reconciliation(order)
                order.reconcile_job_id = rjob.id
                self.db.save_order(order)
            return {"ok": False, "status": "TIMEOUT_UNRECONCILED", "order_id": order.id}

        # Click happened or submission reported SUBMITTED_CHECK_REQUIRED -> first record SUBMITTED
        if order.lifecycle_state == "SUBMISSION_PENDING":
            order = self.transition(
                order,
                "SUBMITTED",
                browser_job_id=browser_job_id,
                evidence={"clicked_button": result.get("clicked_button"), "raw_status": raw_status},
                reason="Browser submitted order; checking exchange evidence before recording fill",
            )

        # Require structured exchange evidence from Open orders / Order history
        rows: list[ExchangeOrderRow] = []
        if isinstance(result.get("order_history_rows"), list):
            rows.extend(parse_exchange_order_rows(result["order_history_rows"], default_source="history"))
        elif result.get("order_history_text"):
            rows.extend(parse_exchange_order_rows([result["order_history_text"]], default_source="history"))
        if isinstance(result.get("open_order_rows"), list):
            rows.extend(parse_exchange_order_rows(result["open_order_rows"], default_source="open"))
        elif result.get("open_orders_text"):
            rows.extend(parse_exchange_order_rows([result["open_orders_text"]], default_source="open"))

        matched = _match_exchange_order(order, rows)
        return self._apply_exchange_evidence(order, matched, browser_job_id, source_label="submit_and_verify")

    def process_reconciliation_result(
        self,
        order_id: str,
        result: dict[str, Any],
        browser_job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Resolve TIMEOUT_UNRECONCILED / OPEN / PARTIALLY_FILLED orders via exchange history."""
        order = self.db.get_order(order_id)
        if not order:
            return {"ok": False, "error": f"Unknown order_id {order_id}"}

        if not result.get("ok", False):
            return {"ok": False, "status": order.lifecycle_state, "error": result.get("error", "Reconciliation read failed")}

        rows: list[ExchangeOrderRow] = []
        if isinstance(result.get("order_history_rows"), list):
            rows.extend(parse_exchange_order_rows(result["order_history_rows"], default_source="history"))
        elif result.get("order_history_text"):
            rows.extend(parse_exchange_order_rows([result["order_history_text"]], default_source="history"))
        if isinstance(result.get("open_order_rows"), list):
            rows.extend(parse_exchange_order_rows(result["open_order_rows"], default_source="open"))
        elif result.get("open_orders_text"):
            rows.extend(parse_exchange_order_rows([result["open_orders_text"]], default_source="open"))

        matched = _match_exchange_order(order, rows)
        if matched is None:
            return {
                "ok": False,
                "status": order.lifecycle_state,
                "order_id": order.id,
                "reason": "Order not found in exchange Open orders or Order history — staying unreconciled (no blind retry).",
            }
        return self._apply_exchange_evidence(order, matched, browser_job_id, source_label="reconcile_timeout")

    def recover_in_flight_orders(self, mode: str = "LIVE") -> list[dict[str, Any]]:
        """On restart/crash recovery, queue reconciliation checks for uncertain in-flight orders (never resubmit)."""
        actions: list[dict[str, Any]] = []
        for order in self.db.list_in_flight_orders(mode=mode):
            if order.lifecycle_state in ("SUBMISSION_PENDING", "SUBMITTED", "TIMEOUT_UNRECONCILED"):
                if order.lifecycle_state != "TIMEOUT_UNRECONCILED":
                    self.transition(
                        order,
                        "TIMEOUT_UNRECONCILED",
                        reason="Crash/restart recovery detected uncertain in-flight order",
                    )
                if self.browser_adapter is not None:
                    rjob = self.browser_adapter.queue_timeout_reconciliation(order)
                    order.reconcile_job_id = rjob.id
                    self.db.save_order(order)
                    actions.append({"order_id": order.id, "reconcile_job_id": rjob.id, "action": "queued_reconcile"})
        return actions
