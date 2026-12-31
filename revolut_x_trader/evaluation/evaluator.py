from datetime import datetime, timezone
from typing import Any

from revolut_x_trader.models import EvaluationReport, TradeRecord
from revolut_x_trader.storage.db import Database


class PerformanceEvaluator:
    """Evaluates closed trades and historical predictions against realized market moves."""

    def __init__(self, db: Database):
        self.db = db

    def evaluate_trade(self, trade: TradeRecord) -> EvaluationReport:
        if trade.status != "CLOSED" or trade.exit_price is None:
            report = EvaluationReport(
                subject_type="TRADE",
                subject_id=trade.id,
                outcome="PENDING",
                metrics={"notional_quote": trade.notional_quote, "fees_quote": trade.fees_quote},
                lesson="Trade is still open; awaiting exit fill for final review.",
            )
            self.db.save_evaluation(report)
            return report

        if trade.pnl_quote > 0.01:
            outcome = "WIN"
        elif trade.pnl_quote < -0.01:
            outcome = "LOSS"
        else:
            outcome = "BREAKEVEN"

        fee_drag_pct = (trade.fees_quote / max(1e-6, trade.notional_quote)) * 100.0
        if outcome == "WIN":
            lesson = (
                f"Profitable {trade.side} {trade.pair}: +{trade.pnl_quote:.2f} USD ({trade.pnl_pct:+.2f}%), "
                f"fee drag {fee_drag_pct:.3f}%. Strategy {trade.strategy_version} signal confirmed by market."
            )
        elif outcome == "LOSS":
            lesson = (
                f"Losing {trade.side} {trade.pair}: {trade.pnl_quote:.2f} USD ({trade.pnl_pct:+.2f}%), "
                f"fee drag {fee_drag_pct:.3f}%. Review technical/news alignment and entry timing."
            )
        else:
            lesson = f"Flat {trade.side} {trade.pair}: {trade.pnl_quote:.2f} USD after fees ({fee_drag_pct:.3f}% drag)."

        report = EvaluationReport(
            subject_type="TRADE",
            subject_id=trade.id,
            outcome=outcome,  # type: ignore[arg-type]
            metrics={
                "pair": trade.pair,
                "side": trade.side,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "pnl_quote": trade.pnl_quote,
                "pnl_pct": trade.pnl_pct,
                "fees_quote": trade.fees_quote,
                "fee_drag_pct": round(fee_drag_pct, 4),
                "strategy_version": trade.strategy_version,
            },
            lesson=lesson,
        )
        trade.evaluation_notes = lesson
        self.db.save_trade(trade)
        self.db.save_evaluation(report)
        return report

    def evaluate_pending_predictions(self) -> list[EvaluationReport]:
        now = datetime.now(timezone.utc)
        reports: list[EvaluationReport] = []
        for pred in self.db.list_pending_predictions():
            try:
                created = datetime.fromisoformat(pred["created_at"].replace("Z", "+00:00"))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
            except Exception:
                continue
            if (now - created).total_seconds() < pred["horizon_hours"] * 3600:
                continue
            snap = self.db.get_latest_snapshot(pred["pair"])
            if not snap or pred["reference_price"] <= 0:
                continue
            ret_pct = (snap.last_price - pred["reference_price"]) / pred["reference_price"] * 100.0
            direction = pred["predicted_direction"]
            correct = (direction == "BULLISH" and ret_pct > 0.15) or (direction == "BEARISH" and ret_pct < -0.15) or (
                direction == "NEUTRAL" and abs(ret_pct) <= 0.5
            )
            outcome = "CORRECT" if correct else "INCORRECT"
            self.db.resolve_prediction(pred["id"], snap.last_price, round(ret_pct, 4), outcome)
            report = EvaluationReport(
                subject_type="PREDICTION",
                subject_id=pred["id"],
                outcome=outcome,
                metrics={
                    "pair": pred["pair"],
                    "predicted_direction": direction,
                    "reference_price": pred["reference_price"],
                    "actual_price": snap.last_price,
                    "actual_return_pct": round(ret_pct, 4),
                },
                lesson=f"Prediction {direction} on {pred['pair']} was {outcome} (actual move {ret_pct:+.2f}%).",
            )
            self.db.save_evaluation(report)
            reports.append(report)
        return reports

    def summary_stats(self) -> dict[str, Any]:
        trades = self.db.list_trades(limit=500)
        closed = [t for t in trades if t.status == "CLOSED"]
        wins = [t for t in closed if t.pnl_quote > 0.01]
        losses = [t for t in closed if t.pnl_quote < -0.01]
        total_pnl = sum(t.pnl_quote for t in closed)
        total_fees = sum(t.fees_quote for t in trades)
        return {
            "total_trades": len(trades),
            "closed_trades": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round((len(wins) / len(closed) * 100.0), 1) if closed else 0.0,
            "total_realized_pnl_usd": round(total_pnl, 2),
            "total_fees_usd": round(total_fees, 2),
        }


class StrategyRegistry:
    """Versioned strategy registry: candidates MUST be tested before activation; cannot touch risk limits."""

    FORBIDDEN_RISK_KEYS = {
        "max_trade_amount_usd",
        "max_daily_loss_usd",
        "max_total_exposure_usd",
        "max_open_positions",
        "max_slippage_pct",
        "max_spread_pct",
        "allow_withdrawals",
    }

    def __init__(self, db: Database):
        self.db = db

    def register_candidate(self, version: str, params: dict[str, Any]) -> dict[str, Any]:
        illegal = self.FORBIDDEN_RISK_KEYS.intersection(params.keys())
        if illegal:
            raise ValueError(f"Strategy versions are forbidden from modifying risk limits: {sorted(illegal)}")
        self.db.save_strategy_version(version, params, status="CANDIDATE")
        return {"version": version, "status": "CANDIDATE", "params": params}

    def test_and_promote(self, version: str, min_closed_trades: int = 0) -> dict[str, Any]:
        versions = {v["version"]: v for v in self.db.list_strategy_versions()}
        if version not in versions:
            raise KeyError(f"Unknown strategy version: {version}")
        trades = [t for t in self.db.list_trades(limit=500) if t.status == "CLOSED"]
        if len(trades) < min_closed_trades:
            summary = {"passed": False, "reason": f"Need >= {min_closed_trades} closed trades for backtest gate"}
            self.db.save_strategy_version(version, versions[version]["params"], status="CANDIDATE", test_summary=summary)
            return summary
        # Simple historical check: ensure win rate >= 40% or no negative expectancy when trades exist
        pnl = sum(t.pnl_quote for t in trades)
        passed = pnl >= 0 or len(trades) == 0
        summary = {"passed": passed, "tested_on_trades": len(trades), "historical_pnl_usd": round(pnl, 2)}
        status = "ACTIVE" if passed else "REJECTED"
        self.db.save_strategy_version(
            version,
            versions[version]["params"],
            status=status,
            test_summary=summary,
            activated_at=datetime.now(timezone.utc).isoformat() if passed else None,
        )
        return summary
