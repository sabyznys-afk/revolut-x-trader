import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from revolut_x_trader.browser.parsers import (
    parse_available_balance,
    parse_order_preview,
    parse_snapshot_payload,
)
from revolut_x_trader.browser.scripts import (
    compile_health_and_auth_script,
    compile_market_snapshot_script,
    compile_multi_pair_scan_script,
    compile_portfolio_and_orders_script,
    compile_prepare_order_script,
    compile_reconcile_timeout_script,
    compile_submit_and_verify_order_script,
)
from revolut_x_trader.browser.selectors import SelectorRegistry, check_ui_drift
from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import (
    BrowserJob,
    MarketSnapshot,
    OrderPreview,
    OrderRecord,
    PortfolioState,
    Position,
    TradeProposal,
    TradeRecord,
    new_id,
    utc_now_iso,
)
from revolut_x_trader.storage.db import Database


class OrderPreviewValidator:
    """Deterministic validation of browser-displayed order preview before confirming any order."""

    @staticmethod
    def validate(
        proposal: TradeProposal,
        preview: OrderPreview,
        max_slippage_pct: float,
        require_auth: bool = True,
    ) -> tuple[bool, list[str]]:
        errors: list[str] = []
        if require_auth and not preview.authenticated:
            errors.append("Browser session is not authenticated on Revolut X.")
        if preview.error_banner:
            errors.append(f"Order form displays error: {preview.error_banner}")
        if preview.pair.upper() != proposal.pair.upper():
            errors.append(f"Pair mismatch: preview={preview.pair} vs proposal={proposal.pair}")
        if preview.side != proposal.side:
            errors.append(f"Side mismatch: preview={preview.side} vs proposal={proposal.side}")
        if preview.displayed_reference_price <= 0:
            errors.append("Displayed reference price is missing or zero.")
        else:
            slip_pct = abs(preview.displayed_reference_price - proposal.entry_price) / proposal.entry_price * 100.0
            if slip_pct > max_slippage_pct:
                errors.append(f"Slippage {slip_pct:.3f}% exceeds limit {max_slippage_pct:.3f}%.")
        if preview.displayed_total_quote <= 0:
            errors.append("Displayed total order cost is missing or zero.")
        elif preview.displayed_total_quote > proposal.trade_size_quote * 1.03:
            errors.append(
                f"Displayed total ${preview.displayed_total_quote:.2f} exceeds approved size ${proposal.trade_size_quote:.2f}."
            )
        if preview.available_balance_quote is not None and proposal.side == "BUY":
            needed = preview.displayed_total_quote + preview.estimated_fee_quote
            if needed > preview.available_balance_quote:
                errors.append(
                    f"Insufficient balance: need ${needed:.2f}, available ${preview.available_balance_quote:.2f}."
                )
        return (len(errors) == 0, errors)


class BrowserJobQueue:
    """File + SQLite queue connecting local Python scripts to Antigravity's native webview_browser."""

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db
        self.queue_dir = config.resolve_path(config.browser.queue_dir)
        self.pending_dir = self.queue_dir / "pending"
        self.completed_dir = self.queue_dir / "completed"
        self.failed_dir = self.queue_dir / "failed"
        for d in (self.pending_dir, self.completed_dir, self.failed_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.selectors = SelectorRegistry(config.resolve_path(config.browser.selectors_file))

    def enqueue(
        self,
        job_type: BrowserJob.__fields__["job_type"].annotation if hasattr(BrowserJob, "__fields__") else str,
        script: str,
        pair: Optional[str] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> BrowserJob:
        job_id = new_id("bjob")
        script_path = self.pending_dir / f"{job_id}.js"
        meta_path = self.pending_dir / f"{job_id}.json"
        script_path.write_text(script, encoding="utf-8")

        job = BrowserJob(
            id=job_id,
            job_type=job_type,  # type: ignore[arg-type]
            pair=pair,
            payload=payload or {},
            script_path=str(script_path),
            status="PENDING",
        )
        meta_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        self.db.save_browser_job(job)
        return job

    def ingest_result(self, job_id: Optional[str], result: dict[str, Any]) -> dict[str, Any]:
        """Deterministically parse & persist browser script output (drift check, snapshots, previews, auth)."""
        job_type = str(result.get("job_type") or "")
        summary: dict[str, Any] = {"job_id": job_id, "job_type": job_type, "ingested": []}

        # Update browser auth & last seen
        if "authenticated" in result:
            self.db.set_state("browser_authenticated", "true" if result["authenticated"] else "false")
        if result.get("url"):
            self.db.set_state("browser_last_url", str(result["url"]))
        self.db.set_state("browser_last_seen", utc_now_iso())

        # Check UI drift whenever landmarks are returned
        drift_detected = False
        if isinstance(result.get("landmarks"), dict):
            drift = check_ui_drift(result["landmarks"], self.selectors.required_health_landmarks)
            drift_detected = drift["ui_drift_detected"]
            self.db.set_state("ui_drift_detected", "true" if drift_detected else "false")
            self.db.set_state("ui_drift_details", json.dumps(drift))
            summary["drift"] = drift
            if drift_detected:
                self.db.log_event("browser", f"UI drift detected: {drift['missing_landmarks']}", level="CRITICAL", payload=drift)

        if job_type == "market_snapshot" and isinstance(result.get("snapshot"), dict):
            raw_snap = result["snapshot"]
            if isinstance(raw_snap.get("landmarks"), dict):
                drift = check_ui_drift(raw_snap["landmarks"], self.selectors.required_health_landmarks)
                drift_detected = drift["ui_drift_detected"]
                self.db.set_state("ui_drift_detected", "true" if drift_detected else "false")
                self.db.set_state("ui_drift_details", json.dumps(drift))
                summary["drift"] = drift
            snap = parse_snapshot_payload(raw_snap, ui_drift_detected=drift_detected)
            self.db.save_market_snapshot(snap)
            self.db.set_state("browser_authenticated", "true" if snap.authenticated else "false")
            self.db.set_state("browser_last_url", snap.raw_url)
            summary["ingested"].append(snap.pair)

        elif job_type == "multi_pair_scan" and isinstance(result.get("snapshots"), list):
            any_drift = False
            any_auth = False
            for raw_snap in result["snapshots"]:
                local_drift = False
                if isinstance(raw_snap.get("landmarks"), dict):
                    d = check_ui_drift(raw_snap["landmarks"], self.selectors.required_health_landmarks)
                    local_drift = d["ui_drift_detected"]
                    any_drift = any_drift or local_drift
                    summary.setdefault("drift_by_pair", {})[raw_snap.get("pair", "")] = d
                snap = parse_snapshot_payload(raw_snap, ui_drift_detected=local_drift)
                if snap.last_price > 0:
                    self.db.save_market_snapshot(snap)
                    summary["ingested"].append(snap.pair)
                any_auth = any_auth or snap.authenticated
                if snap.raw_url:
                    self.db.set_state("browser_last_url", snap.raw_url)
            self.db.set_state("ui_drift_detected", "true" if any_drift else "false")
            self.db.set_state("browser_authenticated", "true" if any_auth else "false")
            summary["ui_drift_detected"] = any_drift

        elif job_type == "portfolio_sync":
            avail = parse_available_balance(str(result.get("available_text", ""))) or 0.0
            pf = PortfolioState(
                mode="LIVE",
                source="revolut_x_browser",
                authenticated=bool(result.get("authenticated", False)),
                cash_quote_usd=avail,
                total_equity_usd=avail,
                total_exposure_usd=0.0,
                realized_pnl_today_usd=self.db.get_realized_pnl_today("LIVE", utc_now_iso()[:10]),
                balances={"USD": avail},
                positions=self.db.list_positions(mode="LIVE"),
                open_orders=[],
            )
            self.db.save_portfolio_snapshot(pf)
            summary["ingested"].append("portfolio_sync")

        elif job_type == "prepare_order" and isinstance(result.get("preview"), dict):
            preview = parse_order_preview(
                result["preview"],
                pair=str(result.get("pair", "BTC-USD")),
                side=str(result.get("side", "BUY")),
                order_type=str(result.get("order_type", "market")),
            )
            summary["preview"] = preview.model_dump()

        # Archive job record if job_id provided
        if job_id:
            job = self.db.get_browser_job(job_id)
            if job:
                job.status = "COMPLETED" if result.get("ok", True) else "FAILED"
                job.result = result
                job.completed_at = utc_now_iso()
                self.db.save_browser_job(job)
                dest_dir = self.completed_dir if job.status == "COMPLETED" else self.failed_dir
                (dest_dir / f"{job_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                pending_meta = self.pending_dir / f"{job_id}.json"
                if pending_meta.exists():
                    pending_meta.unlink()

        self.db.log_event("browser", f"Ingested browser job {job_type}", payload=summary)
        return summary


class AntigravityNativeBrowserAdapter:
    """Queues batched single-shot JS scripts for Antigravity's native webview_browser."""

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db
        self.queue = BrowserJobQueue(config, db)

    def queue_health_check(self, pair: str = "BTC-USD") -> BrowserJob:
        return self.queue.enqueue("health_check", compile_health_and_auth_script(pair), pair=pair)

    def queue_market_snapshot(self, pair: str) -> BrowserJob:
        return self.queue.enqueue("market_snapshot", compile_market_snapshot_script(pair), pair=pair)

    def queue_multi_pair_scan(self, pairs: Optional[list[str]] = None) -> BrowserJob:
        target = pairs or self.config.allowed_pairs
        return self.queue.enqueue("multi_pair_scan", compile_multi_pair_scan_script(target), payload={"pairs": target})

    def queue_portfolio_sync(self) -> BrowserJob:
        return self.queue.enqueue("portfolio_sync", compile_portfolio_and_orders_script())

    def queue_prepare_order(self, proposal: TradeProposal) -> BrowserJob:
        script = compile_prepare_order_script(
            pair=proposal.pair,
            side=proposal.side,
            order_type=proposal.order_type,
            quote_amount=round(proposal.trade_size_quote, 2),
            base_quantity=round(proposal.trade_size_base, 8),
            limit_price=round(proposal.entry_price, 6) if proposal.order_type == "limit" else None,
        )
        return self.queue.enqueue("prepare_order", script, pair=proposal.pair, payload={"proposal_id": proposal.id})

    def queue_submit_and_verify(self, proposal: TradeProposal) -> BrowserJob:
        if self.db.get_state("ui_drift_detected", "false") == "true":
            raise RuntimeError("UI drift detected — refusing to queue LIVE order submission.")
        script = compile_submit_and_verify_order_script(
            pair=proposal.pair,
            side=proposal.side,
            order_type=proposal.order_type,
            expected_quote_amount=round(proposal.trade_size_quote, 2),
            expected_base_qty=round(proposal.trade_size_base, 8),
            expected_reference_price=proposal.entry_price,
            max_slippage_pct=self.config.live_risk_limits.max_slippage_pct,
            limit_price=round(proposal.entry_price, 6) if proposal.order_type == "limit" else None,
        )
        return self.queue.enqueue(
            "submit_and_verify",
            script,
            pair=proposal.pair,
            payload={"proposal_id": proposal.id, "idempotency_key": proposal.idempotency_key},
        )

    def queue_timeout_reconciliation(self, order: OrderRecord) -> BrowserJob:
        """Timeout protection: NEVER blindly repeats an order — inspects order history first."""
        script = compile_reconcile_timeout_script(order.pair, order.side, order.requested_quote_amount)
        return self.queue.enqueue(
            "reconcile_timeout",
            script,
            pair=order.pair,
            payload={"order_id": order.id, "submitted_after_iso": order.created_at},
        )


class PaperBrowserExecutionAdapter:
    """Simulates Revolut X execution using real browser market snapshots, spreads & fees."""

    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db

    def get_cash_usd(self) -> float:
        raw = self.db.get_state("paper_cash_usd", "")
        if not raw:
            val = float(self.config.paper_risk_limits.paper_starting_balance_usd)
            self.db.set_state("paper_cash_usd", str(val))
            return val
        return float(raw)

    def get_portfolio_state(self) -> PortfolioState:
        cash = self.get_cash_usd()
        positions = self.db.list_positions(mode="PAPER")
        exposure = 0.0
        updated_positions: list[Position] = []
        for pos in positions:
            snap = self.db.get_latest_snapshot(pos.pair)
            price = snap.last_price if snap else pos.current_price
            pos.current_price = price
            pos.unrealized_pnl_quote = (price - pos.avg_entry_price) * pos.quantity_base
            pos.updated_at = utc_now_iso()
            self.db.upsert_position(pos)
            exposure += abs(pos.quantity_base * price)
            updated_positions.append(pos)
        day_prefix = datetime.now(timezone.utc).isoformat()[:10]
        pf = PortfolioState(
            mode="PAPER",
            source="paper_simulator_with_revolut_x_snapshots",
            authenticated=self.db.get_state("browser_authenticated", "false") == "true",
            cash_quote_usd=round(cash, 2),
            total_equity_usd=round(cash + exposure, 2),
            total_exposure_usd=round(exposure, 2),
            realized_pnl_today_usd=round(self.db.get_realized_pnl_today("PAPER", day_prefix), 2),
            balances={"USD": round(cash, 2), **{p.pair.split("-")[0]: p.quantity_base for p in updated_positions}},
            positions=updated_positions,
            open_orders=[],
        )
        self.db.save_portfolio_snapshot(pf)
        return pf

    def execute_proposal(self, proposal: TradeProposal, snapshot: MarketSnapshot) -> tuple[OrderRecord, TradeRecord]:
        limits = self.config.paper_risk_limits
        fee_bps = limits.maker_fee_bps if proposal.order_type == "limit" else limits.taker_fee_bps
        if proposal.side == "BUY":
            fill_price = snapshot.best_ask if snapshot.best_ask and snapshot.best_ask > 0 else snapshot.last_price
        else:
            fill_price = snapshot.best_bid if snapshot.best_bid and snapshot.best_bid > 0 else snapshot.last_price

        slippage_pct = abs(fill_price - proposal.entry_price) / proposal.entry_price * 100.0 if proposal.entry_price > 0 else 0.0
        qty_base = proposal.trade_size_quote / fill_price if fill_price > 0 else 0.0
        notional = qty_base * fill_price
        fees = notional * (fee_bps / 10000.0)
        now = utc_now_iso()

        order = OrderRecord(
            proposal_id=proposal.id,
            idempotency_key=proposal.idempotency_key,
            mode="PAPER",
            pair=proposal.pair,
            side=proposal.side,
            order_type=proposal.order_type,
            requested_price=proposal.entry_price,
            requested_base_qty=proposal.trade_size_base,
            requested_quote_amount=proposal.trade_size_quote,
            executed_price=round(fill_price, 6),
            executed_base_qty=round(qty_base, 8),
            fees_quote=round(fees, 4),
            slippage_pct=round(slippage_pct, 4),
            status="FILLED",
            exchange_order_ref=f"PAPER-{new_id('sim')}",
            created_at=now,
            updated_at=now,
        )
        self.db.save_order(order)

        cash = self.get_cash_usd()
        existing_map = {p.pair: p for p in self.db.list_positions(mode="PAPER")}
        existing = existing_map.get(proposal.pair)

        if proposal.side == "BUY":
            cash -= (notional + fees)
            if existing:
                new_qty = existing.quantity_base + qty_base
                avg_entry = ((existing.avg_entry_price * existing.quantity_base) + (fill_price * qty_base)) / new_qty
                pos = Position(
                    pair=proposal.pair,
                    mode="PAPER",
                    side="LONG",
                    quantity_base=round(new_qty, 8),
                    avg_entry_price=round(avg_entry, 6),
                    current_price=fill_price,
                    unrealized_pnl_quote=round((fill_price - avg_entry) * new_qty, 4),
                    stop_loss=proposal.stop_loss,
                    take_profit=proposal.expected_target,
                    opened_at=existing.opened_at,
                    updated_at=now,
                )
            else:
                pos = Position(
                    pair=proposal.pair,
                    mode="PAPER",
                    side="LONG",
                    quantity_base=round(qty_base, 8),
                    avg_entry_price=round(fill_price, 6),
                    current_price=fill_price,
                    unrealized_pnl_quote=0.0,
                    stop_loss=proposal.stop_loss,
                    take_profit=proposal.expected_target,
                    opened_at=now,
                    updated_at=now,
                )
            self.db.upsert_position(pos)
            trade = TradeRecord(
                order_id=order.id,
                proposal_id=proposal.id,
                mode="PAPER",
                pair=proposal.pair,
                side="BUY",
                entry_price=round(fill_price, 6),
                quantity_base=round(qty_base, 8),
                notional_quote=round(notional, 4),
                fees_quote=round(fees, 4),
                status="OPEN",
                strategy_version=proposal.strategy_version,
                reason=proposal.reason,
                opened_at=now,
            )
        else:
            # SELL closes existing long if present, otherwise simulates short-flat sell record
            close_qty = min(existing.quantity_base, qty_base) if existing else qty_base
            entry_ref = existing.avg_entry_price if existing else fill_price
            pnl = (fill_price - entry_ref) * close_qty - fees
            pnl_pct = (pnl / (entry_ref * close_qty) * 100.0) if (existing and entry_ref * close_qty > 0) else 0.0
            cash += (close_qty * fill_price - fees)
            if existing:
                remaining = existing.quantity_base - close_qty
                existing.quantity_base = round(max(0.0, remaining), 8)
                existing.current_price = fill_price
                existing.updated_at = now
                self.db.upsert_position(existing)
            trade = TradeRecord(
                order_id=order.id,
                proposal_id=proposal.id,
                mode="PAPER",
                pair=proposal.pair,
                side="SELL",
                entry_price=round(entry_ref, 6),
                exit_price=round(fill_price, 6),
                quantity_base=round(close_qty, 8),
                notional_quote=round(close_qty * fill_price, 4),
                fees_quote=round(fees, 4),
                pnl_quote=round(pnl, 4),
                pnl_pct=round(pnl_pct, 4),
                status="CLOSED" if existing else "OPEN",
                strategy_version=proposal.strategy_version,
                reason=proposal.reason,
                opened_at=existing.opened_at if existing else now,
                closed_at=now if existing else None,
            )

        self.db.set_state("paper_cash_usd", str(round(cash, 6)))
        self.db.save_trade(trade)
        self.get_portfolio_state()
        return order, trade
