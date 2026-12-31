import math
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

from revolut_x_trader.market.indicators import analyze_technicals
from revolut_x_trader.models import Candle, EvaluationReport, TradeRecord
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
                outcome="CORRECT" if correct else "INCORRECT",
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


class WalkForwardBacktester:
    """Chronological long-only spot walk-forward evaluator with realistic fees, spread & slippage."""

    def __init__(
        self,
        fee_bps: float = 9.0,
        spread_bps: float = 4.0,
        slippage_bps: float = 3.0,
        starting_capital: float = 10000.0,
    ):
        self.fee_bps = fee_bps
        self.spread_bps = spread_bps
        self.slippage_bps = slippage_bps
        self.starting_capital = starting_capital

    def evaluate_candles(
        self,
        candles: list[Candle],
        params: dict[str, Any],
        train_ratio: float = 0.6,
        min_candles: int = 80,
    ) -> dict[str, Any]:
        if len(candles) < min_candles:
            return {
                "passed": False,
                "reason": f"Insufficient historical candles ({len(candles)} < {min_candles})",
                "candle_count": len(candles),
                "trade_count": 0,
            }

        split_idx = max(45, int(len(candles) * train_ratio))
        if len(candles) - split_idx < 25:
            return {
                "passed": False,
                "reason": "Insufficient out-of-sample test candles",
                "candle_count": len(candles),
                "trade_count": 0,
            }

        rsi_os = float(params.get("rsi_oversold", 35.0))
        rsi_ob = float(params.get("rsi_overbought", 68.0))
        sl_mult = float(params.get("stop_loss_atr_multiplier", 1.5))
        tp_mult = float(params.get("take_profit_atr_multiplier", 2.8))

        cost_rate = (self.fee_bps + self.spread_bps / 2.0 + self.slippage_bps) / 10000.0
        cash = self.starting_capital
        qty = 0.0
        entry_price = 0.0
        stop_loss = 0.0
        take_profit = 0.0
        entry_regime = "SIDEWAYS"
        total_fees = 0.0

        trades: list[dict[str, Any]] = []
        equity_curve: list[float] = [cash]
        regime_pnl: dict[str, float] = {"BULLISH": 0.0, "BEARISH": 0.0, "SIDEWAYS": 0.0}

        # Pending entry/exit signal decided at bar i executes at bar i+1 OPEN (eliminates look-ahead bias!)
        pending_entry: Optional[tuple[float, float, str]] = None
        pending_exit: bool = False
        entry_fee_paid: float = 0.0

        for i in range(split_idx, len(candles)):
            # 260-bar sliding window ensures EMA200 can actually be calculated
            window = candles[max(0, i - 259): i + 1]
            bar = candles[i]

            # Execute any pending order from PREVIOUS bar at THIS bar's open price
            if pending_exit and qty > 0:
                exit_px = bar.open * (1.0 - cost_rate)
                exit_fee = qty * bar.open * (self.fee_bps / 10000.0)
                gross = qty * exit_px
                pnl = (exit_px - entry_price) * qty - entry_fee_paid - exit_fee
                cash += gross - exit_fee
                total_fees += exit_fee
                trades.append({"pnl": pnl, "regime": entry_regime, "entry": entry_price, "exit": exit_px})
                regime_pnl[entry_regime] = regime_pnl.get(entry_regime, 0.0) + pnl
                qty = 0.0
                entry_fee_paid = 0.0
                pending_exit = False
            elif pending_entry is not None and qty == 0:
                sl_dist, tp_dist, reg = pending_entry
                buy_px = bar.open * (1.0 + cost_rate)
                spend = cash * 0.95
                if spend > 10.0:
                    entry_fee_paid = spend * (self.fee_bps / 10000.0)
                    qty = (spend - entry_fee_paid) / buy_px
                    cash -= spend
                    entry_price = buy_px
                    stop_loss = buy_px - sl_dist
                    take_profit = buy_px + tp_dist
                    entry_regime = reg
                    total_fees += entry_fee_paid
                pending_entry = None

            ta = analyze_technicals(bar.pair, window, rsi_oversold=rsi_os, rsi_overbought=rsi_ob)
            regime = "BULLISH" if ta.trend_score >= 0.35 else ("BEARISH" if ta.trend_score <= -0.35 else "SIDEWAYS")

            # Check intrabar stop-loss / take-profit or schedule exit for next bar open
            if qty > 0:
                exit_raw = None
                if bar.low <= stop_loss:
                    exit_raw = stop_loss
                elif bar.high >= take_profit:
                    exit_raw = take_profit
                if exit_raw is not None:
                    exit_px = exit_raw * (1.0 - cost_rate)
                    exit_fee = qty * exit_raw * (self.fee_bps / 10000.0)
                    gross = qty * exit_px
                    pnl = (exit_px - entry_price) * qty - entry_fee_paid - exit_fee
                    cash += gross - exit_fee
                    total_fees += exit_fee
                    trades.append({"pnl": pnl, "regime": entry_regime, "entry": entry_price, "exit": exit_px})
                    regime_pnl[entry_regime] = regime_pnl.get(entry_regime, 0.0) + pnl
                    qty = 0.0
                    entry_fee_paid = 0.0
                elif ta.trend == "BEARISH" and not ta.conflicts:
                    pending_exit = True
            elif ta.technical_confirmed and ta.trend == "BULLISH" and not ta.conflicts:
                atr_val = ta.atr_14 if ta.atr_14 and ta.atr_14 > 0 else bar.close * 0.015
                pending_entry = (atr_val * sl_mult, atr_val * tp_mult, regime)

            equity_curve.append(cash + qty * bar.close)

        # Mark-to-market close any residual position at final bar for consistent evaluation
        if qty > 0:
            last_px = candles[-1].close * (1.0 - cost_rate)
            exit_fee = qty * candles[-1].close * (self.fee_bps / 10000.0)
            pnl = (last_px - entry_price) * qty - entry_fee_paid - exit_fee
            cash += qty * last_px - exit_fee
            total_fees += exit_fee
            trades.append({"pnl": pnl, "regime": entry_regime, "entry": entry_price, "exit": last_px})
            regime_pnl[entry_regime] = regime_pnl.get(entry_regime, 0.0) + pnl
            equity_curve[-1] = cash

        eq = np.asarray(equity_curve, dtype=float)
        rets = np.diff(eq) / np.where(eq[:-1] == 0, 1.0, eq[:-1])
        running_max = np.maximum.accumulate(eq)
        drawdowns = (running_max - eq) / np.where(running_max == 0, 1.0, running_max) * 100.0
        max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0

        sharpe = 0.0
        sortino = 0.0
        if len(rets) >= 5 and np.std(rets) > 1e-12:
            sharpe = float(np.mean(rets) / np.std(rets) * math.sqrt(len(rets)))
        downside = rets[rets < 0]
        if len(downside) >= 2 and np.std(downside) > 1e-12:
            sortino = float(np.mean(rets) / np.std(downside) * math.sqrt(len(rets)))

        wins = [t["pnl"] for t in trades if t["pnl"] > 0]
        losses = [abs(t["pnl"]) for t in trades if t["pnl"] < 0]
        gross_profit = sum(wins)
        gross_loss = sum(losses)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (2.0 if gross_profit > 0 else 0.0)
        oos_return_pct = (eq[-1] - self.starting_capital) / self.starting_capital * 100.0
        win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0

        passed = (
            len(trades) >= 3
            and sharpe > 0.0
            and profit_factor >= 1.15
            and max_dd <= 15.0
            and oos_return_pct > 0.0
        )
        return {
            "passed": passed,
            "train_bars": split_idx,
            "oos_bars": len(candles) - split_idx,
            "trade_count": len(trades),
            "win_rate_pct": round(win_rate, 2),
            "oos_return_pct": round(float(oos_return_pct), 3),
            "max_drawdown_pct": round(max_dd, 3),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "profit_factor": round(profit_factor, 3),
            "total_fees_usd": round(total_fees, 4),
            "regime_performance": {k: round(v, 2) for k, v in regime_pnl.items()},
            "reason": "Passed out-of-sample walk-forward gates." if passed else "Failed walk-forward promotion gates (insufficient trades, weak Sharpe/PF, or excessive drawdown).",
        }


class StrategyRegistry:
    """Versioned strategy registry: candidates MUST pass walk-forward evaluation; cannot touch risk limits."""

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
        self.backtester = WalkForwardBacktester()

    def register_candidate(self, version: str, params: dict[str, Any]) -> dict[str, Any]:
        illegal = self.FORBIDDEN_RISK_KEYS.intersection(params.keys())
        if illegal:
            raise ValueError(f"Strategy versions are forbidden from modifying risk limits: {sorted(illegal)}")
        self.db.save_strategy_version(version, params, status="CANDIDATE")
        return {"version": version, "status": "CANDIDATE", "params": params}

    def test_and_promote(
        self,
        version: str,
        candles: Optional[list[Candle]] = None,
        min_candles: int = 80,
        pair: str = "BTC-USD",
    ) -> dict[str, Any]:
        versions = {v["version"]: v for v in self.db.list_strategy_versions()}
        if version not in versions:
            raise KeyError(f"Unknown strategy version: {version}")
        params = versions[version]["params"]
        hist = candles if candles is not None else self.db.get_candles(pair, interval_minutes=60, limit=500)
        summary = self.backtester.evaluate_candles(hist, params, min_candles=min_candles)
        status = "ACTIVE" if summary["passed"] else "REJECTED"
        self.db.save_strategy_version(
            version,
            params,
            status=status,
            test_summary=summary,
            activated_at=datetime.now(timezone.utc).isoformat() if summary["passed"] else None,
        )
        return summary
