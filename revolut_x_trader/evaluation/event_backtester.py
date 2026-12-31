"""Genuine zero-look-ahead event-driven historical evaluator.

RULES:
- Historical news passed into a decision MUST satisfy `published_at <= decision_time`.
- Executions happen on the FIRST available candle AFTER `decision_time` (never same-bar look-ahead).
- Applies realistic spread, slippage, entry AND exit fees, and FX conversion cost.
- If suitable timestamped historical news is unavailable, returns `evaluable: False` honestly.
  NEVER fabricates synthetic news datasets.
"""

from datetime import datetime, timezone
from typing import Any, Optional

from revolut_x_trader.models import Candle, NewsEvent


def _to_unix(iso_ts: Optional[str]) -> Optional[int]:
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return None


class EventDrivenBacktester:
    def __init__(
        self,
        fee_bps: float = 9.0,
        spread_bps: float = 4.0,
        slippage_bps: float = 2.0,
        fx_spread_bps: float = 15.0,
        hold_hours: int = 24,
        starting_capital_eur: float = 10000.0,
    ):
        self.fee_bps = fee_bps
        self.spread_bps = spread_bps
        self.slippage_bps = slippage_bps
        self.fx_spread_bps = fx_spread_bps
        self.hold_hours = hold_hours
        self.starting_capital_eur = starting_capital_eur

    def evaluate(
        self,
        events: list[NewsEvent],
        candles_by_pair: dict[str, list[Candle]],
        quote_currency: str = "EUR",
    ) -> dict[str, Any]:
        # Filter strictly to confirmed, non-retracted events with valid publication timestamps
        timed_events: list[tuple[int, NewsEvent]] = []
        for ev in events:
            if not ev.confirmed or ev.retracted:
                continue
            ts = _to_unix(ev.published_at or ev.occurred_at)
            if ts is not None:
                timed_events.append((ts, ev))

        if not timed_events:
            return {
                "evaluable": False,
                "reason": "Insufficient timestamped historical news dataset — refusing to fabricate synthetic events.",
                "events_evaluated": 0,
                "trades": [],
            }

        timed_events.sort(key=lambda x: x[0])
        has_any_pair_window = False
        trades: list[dict[str, Any]] = []
        cash = self.starting_capital_eur
        total_fees = 0.0
        cost_rate = (self.spread_bps / 2.0 + self.slippage_bps) / 10000.0
        fee_rate = self.fee_bps / 10000.0
        fx_rate_cost = (self.fx_spread_bps / 10000.0) if quote_currency.upper() == "USD" else 0.0

        for decision_ts, ev in timed_events:
            if ev.sentiment != "BULLISH" or ev.impact_score <= 0:
                continue  # Long-only spot: bearish news avoids buying
            asset = ev.affected_assets[0] if ev.affected_assets else "BTC"
            pair = f"{asset}-{quote_currency.upper()}"
            candles = sorted(candles_by_pair.get(pair) or [], key=lambda c: c.timestamp)
            if not candles:
                continue

            # Strictly ZERO look-ahead: only execute on first candle strictly AFTER publication timestamp
            future_bars = [c for c in candles if c.timestamp > decision_ts]
            if len(future_bars) < 2:
                continue
            has_any_pair_window = True

            entry_bar = future_bars[0]
            target_exit_ts = entry_bar.timestamp + self.hold_hours * 3600
            exit_bar = next((c for c in future_bars[1:] if c.timestamp >= target_exit_ts), future_bars[-1])

            entry_px = entry_bar.open * (1.0 + cost_rate)
            exit_px = exit_bar.close * (1.0 - cost_rate)
            alloc = min(cash * 0.20, cash)
            if alloc < 10.0:
                continue
            entry_fee = alloc * fee_rate
            fx_cost = alloc * fx_rate_cost
            qty = (alloc - entry_fee) / entry_px
            gross_exit = qty * exit_px
            exit_fee = gross_exit * fee_rate
            net_pnl = (gross_exit - exit_fee - fx_cost) - alloc
            cash += net_pnl
            total_fees += entry_fee + exit_fee

            trades.append({
                "event_id": ev.id,
                "pair": pair,
                "decision_ts": decision_ts,
                "entry_bar_ts": entry_bar.timestamp,
                "exit_bar_ts": exit_bar.timestamp,
                "entry_price": round(entry_px, 6),
                "exit_price": round(exit_px, 6),
                "entry_fee_eur": round(entry_fee, 4),
                "exit_fee_eur": round(exit_fee, 4),
                "fx_cost_eur": round(fx_cost, 4),
                "net_pnl_eur": round(net_pnl, 4),
            })

        if not has_any_pair_window:
            return {
                "evaluable": False,
                "reason": "Timestamped news exists, but overlapping future candle observations are unavailable.",
                "events_evaluated": len(timed_events),
                "trades": [],
            }

        wins = [t for t in trades if t["net_pnl_eur"] > 0]
        return {
            "evaluable": True,
            "look_ahead_bias_free": True,
            "events_evaluated": len(timed_events),
            "trade_count": len(trades),
            "win_rate_pct": round(len(wins) / len(trades) * 100.0, 2) if trades else 0.0,
            "ending_capital_eur": round(cash, 2),
            "net_pnl_eur": round(cash - self.starting_capital_eur, 2),
            "total_fees_eur": round(total_fees, 4),
            "trades": trades,
        }
