"""Honest event-driven historical evaluation.

Three things are kept strictly apart and never merged into one performance figure:

1. `price_only_event_reaction_study` - descriptive price moves after publication. No AI, no trades.
2. Recorded-thesis replay (this module's trades) - only investment theses the committee actually
   wrote close to publication time. Past events are NOT re-analysed with today's model, because
   the model may already know what happened next.
3. The 7-day forward paper test - reported by `dual-paper-status`, not here.

No look-ahead: a decision exists only once both the news and the thesis existed, and fills use the
open of the first candle strictly after that instant. Stop-loss wins over target within one bar.
"""

from datetime import datetime, timezone
from statistics import mean, median, pstdev
from typing import Any, Optional

from revolut_x_trader.models import Candle, InvestmentThesis, NewsEvent

BUY_DECISIONS = ("STRONG_BUY", "BUY")
STUDY_HORIZONS_H = (1, 4, 24)
MIN_TRADES_FOR_SHARPE = 30
OUT_OF_SAMPLE_FRACTION = 0.3


def _correlation_before(a: list[Candle], b: list[Candle], ts: int, bars: int = 720) -> Optional[float]:
    """Correlation of returns using only bars that had closed before `ts`."""
    left = {c.timestamp: c.close for c in a if c.timestamp < ts}
    right = {c.timestamp: c.close for c in b if c.timestamp < ts}
    stamps = sorted(set(left) & set(right))[-(bars + 1):-1]  # the bar containing ts is not closed
    if len(stamps) < 48:
        return None
    x = [left[t2] / left[t1] - 1.0 for t1, t2 in zip(stamps, stamps[1:])]
    y = [right[t2] / right[t1] - 1.0 for t1, t2 in zip(stamps, stamps[1:])]
    sx, sy = pstdev(x), pstdev(y)
    if sx == 0 or sy == 0:
        return None
    mx, my = mean(x), mean(y)
    return mean((i - mx) * (j - my) for i, j in zip(x, y)) / (sx * sy)


def _to_unix(iso_ts: Optional[str]) -> Optional[int]:
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return int((dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp())


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _atr_before(candles: list[Candle], ts: int, period: int = 14) -> Optional[float]:
    past = [c for c in candles if c.timestamp < ts][-(period + 1):]
    if len(past) < period + 1:
        return None
    return mean(
        max(c.high - c.low, abs(c.high - p.close), abs(c.low - p.close)) for p, c in zip(past, past[1:])
    )


class EventDrivenBacktester:
    def __init__(
        self,
        fee_bps: float = 9.0,
        spread_bps: float = 4.0,
        slippage_bps: float = 2.0,
        fx_spread_bps: float = 15.0,
        hold_hours: int = 24,
        starting_capital_eur: float = 10000.0,
        risk_per_trade_pct: float = 0.5,
        max_position_pct: float = 20.0,
        max_total_exposure_pct: float = 70.0,
        max_open_positions: int = 3,
        max_daily_loss_pct: float = 2.0,
        max_thesis_lag_hours: int = 6,
        max_entry_gap_hours: int = 6,
        stop_atr_multiplier: float = 1.5,
        min_order_eur: float = 10.0,
        max_correlated_exposure_pct: float = 40.0,
        correlation_threshold: float = 0.8,
    ):
        self.fee_rate = fee_bps / 10000.0
        self.cost_rate = (spread_bps / 2.0 + slippage_bps) / 10000.0
        self.fx_rate_cost = fx_spread_bps / 10000.0
        self.hold_hours = hold_hours
        self.starting_capital_eur = starting_capital_eur
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_position_pct = max_position_pct
        self.max_total_exposure_pct = max_total_exposure_pct
        self.max_open_positions = max_open_positions
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_thesis_lag_hours = max_thesis_lag_hours
        self.max_entry_gap_hours = max_entry_gap_hours
        self.stop_atr_multiplier = stop_atr_multiplier
        self.min_order_eur = min_order_eur
        self.max_correlated_exposure_pct = max_correlated_exposure_pct
        self.correlation_threshold = correlation_threshold

    # --- 1. descriptive study -----------------------------------------------------
    def price_reaction_study(
        self, events: list[NewsEvent], series: dict[str, list[Candle]], quote: str
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for ev in events:
            published = _to_unix(ev.published_at or ev.occurred_at)
            if published is None or ev.timestamp_estimated or not ev.confirmed or ev.retracted:
                continue
            for asset in ev.affected_assets:
                bars = series.get(f"{asset}-{quote}") or []
                after = [c for c in bars if c.timestamp > published]
                if not after or after[0].timestamp - published > self.max_entry_gap_hours * 3600:
                    continue
                ref = after[0]
                returns: dict[str, float] = {}
                for hours in STUDY_HORIZONS_H:
                    target = ref.timestamp + hours * 3600
                    bar = next((c for c in after if c.timestamp >= target), None)
                    if bar and bar.timestamp - target <= 3600:
                        returns[f"{hours}h"] = round((bar.open - ref.open) / ref.open * 100.0, 4)
                rows.append({"event_id": ev.id, "asset": asset, "first_bar_ts": ref.timestamp, "returns_pct": returns})
        summary = {}
        for hours in STUDY_HORIZONS_H:
            vals = [r["returns_pct"][f"{hours}h"] for r in rows if f"{hours}h" in r["returns_pct"]]
            if vals:
                summary[f"{hours}h"] = {"n": len(vals), "mean_pct": round(mean(vals), 4), "median_pct": round(median(vals), 4)}
        return {
            "evaluable": bool(rows),
            "note": "Descriptive only: no AI decision, no costs, not a strategy result.",
            "observations": len(rows),
            "summary": summary,
            "rows": rows[:200],
        }

    # --- 2. recorded-thesis replay --------------------------------------------------
    def evaluate(
        self,
        events: list[NewsEvent],
        candles_by_pair: dict[str, list[Candle]],
        quote_currency: str = "EUR",
        theses: Optional[list[InvestmentThesis]] = None,
        eur_usd_by_day: Optional[dict[str, float]] = None,
        regimes: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        quote = quote_currency.upper()
        series = {p: sorted(cs, key=lambda c: c.timestamp) for p, cs in candles_by_pair.items()}
        by_id = {e.id: e for e in events}
        regimes = regimes or {}
        base: dict[str, Any] = {
            "evaluation_kind": "RECORDED_AI_THESIS_REPLAY",
            "look_ahead_bias_free": True,
            "quote_currency": quote,
            "price_only_event_reaction_study": self.price_reaction_study(events, series, quote),
            "forward_paper_test": "Not included here; see `python run_bot.py dual-paper-status`.",
        }
        skipped: list[dict[str, str]] = []
        candidates: list[tuple[int, InvestmentThesis, NewsEvent]] = []
        seen_events: set[str] = set()

        def skip(thesis: InvestmentThesis, reason: str) -> None:
            skipped.append({"event_id": thesis.event_id, "pair": thesis.pair or "-", "reason": reason})

        rejected_by_committee = 0
        for thesis in sorted(theses or [], key=lambda t: t.created_at):
            if thesis.committee_decision not in BUY_DECISIONS or thesis.action_direction != "BUY" or not thesis.selected_asset:
                rejected_by_committee += 1
                continue
            ev = by_id.get(thesis.event_id)
            created = _to_unix(thesis.created_at)
            published = _to_unix(ev.published_at or ev.occurred_at) if ev else None
            if ev is None or published is None or created is None or ev.timestamp_estimated:
                skip(thesis, "Source event or its publication time is missing.")
            elif created - published > self.max_thesis_lag_hours * 3600:
                skip(thesis, f"Thesis written more than {self.max_thesis_lag_hours}h after publication (hindsight risk).")
            elif thesis.event_id in seen_events:
                skip(thesis, "Duplicate thesis for an event already traded.")
            else:
                seen_events.add(thesis.event_id)
                candidates.append((max(created, published), thesis, ev))

        base["theses_rejected_by_committee"] = rejected_by_committee
        missing: list[str] = []
        if not candidates:
            missing.append("BUY theses recorded by the committee near publication time (run the forward test to collect them)")
        if quote == "USD" and not eur_usd_by_day:
            missing.append("historical daily EUR/USD rates for EUR accounting")

        entries: list[tuple[int, InvestmentThesis, NewsEvent, str, int]] = []
        for decision_ts, thesis, ev in candidates:
            pair = f"{thesis.selected_asset}-{quote}"
            bar = next((c for c in series.get(pair, []) if c.timestamp > decision_ts), None)
            if bar is None or bar.timestamp - decision_ts > self.max_entry_gap_hours * 3600:
                skip(thesis, f"No {pair} candle within {self.max_entry_gap_hours}h after the decision.")
                continue
            entries.append((bar.timestamp, thesis, ev, pair, decision_ts))
        if candidates and not entries:
            missing.append(f"{quote} candles covering the recorded decision times")
        if missing:
            return {
                **base,
                "evaluable": False,
                "reason": "Missing data: " + "; ".join(missing) + ".",
                "missing_data": missing,
                "events_evaluated": len(candidates),
                "skipped": skipped,
                "trades": [],
            }

        result = self._simulate(events, entries, series, quote, eur_usd_by_day or {}, regimes, skipped)
        first = min(e[0] for e in entries)
        result["benchmark_btc_buy_and_hold"] = self._benchmark(series.get(f"BTC-{quote}", []), first)
        result["sample_split"] = self._split(result["trades"])
        return {**base, **result}

    def _benchmark(self, btc: list[Candle], from_ts: int) -> dict[str, Any]:
        """Same starting point and costs: buy BTC at the first entry bar, sell at the last close."""
        window = [c for c in btc if c.timestamp >= from_ts]
        if len(window) < 2:
            return {"available": False, "reason": "No BTC candles over the traded period."}
        paid = window[0].open * (1.0 + self.cost_rate) * (1.0 + self.fee_rate)
        received = window[-1].close * (1.0 - self.cost_rate) * (1.0 - self.fee_rate)
        peak, drawdown = window[0].open, 0.0
        for c in window:
            peak = max(peak, c.close)
            drawdown = max(drawdown, (peak - c.close) / peak * 100.0)
        return {
            "available": True, "from_ts": window[0].timestamp, "to_ts": window[-1].timestamp,
            "return_pct": round((received / paid - 1.0) * 100.0, 4), "max_drawdown_pct": round(drawdown, 4),
        }

    @staticmethod
    def _split(trades: list[dict[str, Any]]) -> dict[str, Any]:
        """Chronological hold-out. Nothing is fitted to either part, so this measures stability only."""
        ordered = sorted(trades, key=lambda t: t["entry_bar_ts"])
        cut = len(ordered) - max(1, round(len(ordered) * OUT_OF_SAMPLE_FRACTION)) if len(ordered) >= 2 else len(ordered)

        def part(rows: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "trades": len(rows),
                "net_pnl_eur": round(sum(t["net_pnl_eur"] for t in rows), 4),
                "expectancy_eur": round(mean(t["net_pnl_eur"] for t in rows), 4) if rows else None,
                "win_rate_pct": round(sum(t["net_pnl_eur"] > 0 for t in rows) / len(rows) * 100.0, 2) if rows else None,
            }

        return {
            "method": "chronological 70/30 hold-out; no parameters are fitted",
            "in_sample": part(ordered[:cut]), "out_of_sample": part(ordered[cut:]),
            "sufficient": len(ordered) >= MIN_TRADES_FOR_SHARPE,
        }

    def _simulate(
        self,
        events: list[NewsEvent],
        entries: list[tuple[int, InvestmentThesis, NewsEvent, str, int]],
        series: dict[str, list[Candle]],
        quote: str,
        fx: dict[str, float],
        regimes: dict[str, str],
        skipped: list[dict[str, str]],
    ) -> dict[str, Any]:
        cash = self.starting_capital_eur
        peak = cash
        max_dd = 0.0
        open_pos: dict[str, dict[str, Any]] = {}
        trades: list[dict[str, Any]] = []
        daily_loss: dict[str, float] = {}
        utilisation: list[float] = []
        fx_cost_rate = self.fx_rate_cost if quote == "USD" else 0.0

        def rate(ts: int) -> Optional[float]:
            return 1.0 if quote == "EUR" else fx.get(_day(ts))

        timeline = sorted(
            {c.timestamp for p in {e[3] for e in entries} for c in series[p] if c.timestamp >= min(e[0] for e in entries)}
        )
        bar_at = {p: {c.timestamp: c for c in series[p]} for p in {e[3] for e in entries}}
        last_px: dict[str, float] = {}

        def close(pair: str, price: float, ts: int, reason: str) -> None:
            nonlocal cash
            pos = open_pos.pop(pair)
            exit_px = price * (1.0 - self.cost_rate)
            gross = pos["qty"] * exit_px / (rate(ts) or pos["fx"])
            exit_fee = gross * self.fee_rate
            exit_fx = gross * fx_cost_rate
            cash += gross - exit_fee - exit_fx
            net = (gross - exit_fee - exit_fx) - (pos["notional"] + pos["entry_fee"] + pos["entry_fx"])
            if net < 0:
                daily_loss[_day(ts)] = daily_loss.get(_day(ts), 0.0) - net
            trades.append({
                **pos["meta"],
                "exit_bar_ts": ts,
                "exit_price": round(exit_px, 6),
                "exit_reason": reason,
                "exit_fee_eur": round(exit_fee, 4),
                "fx_cost_eur": round(pos["entry_fx"] + exit_fx, 4),
                "net_pnl_eur": round(net, 4),
                "return_pct": round(net / pos["notional"] * 100.0, 4),
                "holding_hours": round((ts - pos["meta"]["entry_bar_ts"]) / 3600.0, 2),
            })

        def equity() -> float:
            return cash + sum(p["qty"] * last_px[k] / p["fx"] for k, p in open_pos.items())

        for ts in timeline:
            # exits decided at the open: expired horizon or contradicting news already published
            for pair in list(open_pos):
                bar = bar_at[pair].get(ts)
                if bar is None:
                    continue
                pos = open_pos[pair]
                if ts >= pos["expires"]:
                    close(pair, bar.open, ts, "HORIZON_EXPIRED")
                elif any(c < ts for c in pos["contradictions"]):
                    close(pair, bar.open, ts, "CONTRADICTORY_OR_RETRACTED_NEWS")

            for _, thesis, ev, pair, decision_ts in [e for e in entries if e[0] == ts]:
                bar = bar_at[pair][ts]
                eq = equity()
                px_rate = rate(ts)
                entry_px = bar.open * (1.0 + self.cost_rate)
                invested = sum(p["notional"] for p in open_pos.values())
                reason = None
                if px_rate is None:
                    reason = f"No EUR/USD rate for {_day(ts)}."
                elif pair in open_pos:
                    reason = "Position already open in this asset."
                elif len(open_pos) >= self.max_open_positions:
                    reason = "Maximum open positions reached."
                elif daily_loss.get(_day(ts), 0.0) >= self.starting_capital_eur * self.max_daily_loss_pct / 100.0:
                    reason = "Daily realised-loss limit reached."
                atr = _atr_before(series[pair], ts)
                stop_dist = max((atr or bar.open * 0.02) * self.stop_atr_multiplier, entry_px * 0.015)
                size = min(
                    eq * self.risk_per_trade_pct / 100.0 / (stop_dist / entry_px),
                    eq * self.max_position_pct / 100.0,
                    max(0.0, eq * self.max_total_exposure_pct / 100.0 - invested),
                    cash / (1.0 + self.fee_rate + fx_cost_rate),
                )
                linked = sum(
                    p["notional"] for other_pair, p in open_pos.items()
                    if (corr := _correlation_before(series[pair], series[other_pair], ts)) is None or corr >= self.correlation_threshold
                )
                headroom = max(0.0, eq * self.max_correlated_exposure_pct / 100.0 - linked)
                if reason is None and linked and headroom < self.min_order_eur:
                    reason = "Correlated exposure limit reached."
                size = min(size, headroom)
                if reason is None and size < self.min_order_eur:
                    reason = f"Executable €{size:.2f} is below the minimum order, or no capital/exposure headroom."
                if reason or px_rate is None:
                    skipped.append({"event_id": ev.id, "pair": pair, "reason": reason or "No FX rate."})
                    continue
                entry_fee = size * self.fee_rate
                entry_fx = size * fx_cost_rate
                cash -= size + entry_fee + entry_fx
                contradictions = [
                    t for other in events
                    if other.id != ev.id and other.confirmed and not other.retracted
                    and other.sentiment == "BEARISH" and other.expected_impact == "HIGH"
                    and thesis.selected_asset in other.affected_assets
                    and (t := _to_unix(other.published_at or other.occurred_at)) is not None and t > decision_ts
                ]
                retracted_at = _to_unix(ev.revised_at) if ev.retracted else None
                if retracted_at:
                    contradictions.append(retracted_at)
                last_px[pair] = bar.open
                open_pos[pair] = {
                    "qty": size * px_rate / entry_px,
                    "notional": size,
                    "fx": px_rate,
                    "entry_fee": entry_fee,
                    "entry_fx": entry_fx,
                    "stop": entry_px - stop_dist,
                    "target": entry_px * (1.0 + max(0.01, thesis.bull_scenario.expected_return_pct / 100.0)),
                    "expires": ts + min(thesis.expected_horizon_hours, self.hold_hours) * 3600,
                    "contradictions": contradictions,
                    "meta": {
                        "event_id": ev.id,
                        "thesis_id": thesis.id,
                        "pair": pair,
                        "categories": ev.categories,
                        "macro_regime": regimes.get(thesis.analysis_id, "unrecorded"),
                        "decision_ts": decision_ts,
                        "entry_bar_ts": ts,
                        "entry_price": round(entry_px, 6),
                        "entry_fee_eur": round(entry_fee, 4),
                        "notional_eur": round(size, 4),
                    },
                }

            for pair in list(open_pos):
                bar = bar_at[pair].get(ts)
                if bar is None:
                    continue
                pos = open_pos[pair]
                if bar.low <= pos["stop"]:  # pessimistic when both levels sit inside one bar
                    close(pair, min(bar.open, pos["stop"]), ts, "STOP_LOSS")
                elif bar.high >= pos["target"]:
                    close(pair, pos["target"], ts, "TAKE_PROFIT")
                else:
                    last_px[pair] = bar.close

            eq = equity()
            peak = max(peak, eq)
            max_dd = max(max_dd, (peak - eq) / peak * 100.0)
            utilisation.append(sum(p["notional"] for p in open_pos.values()) / eq * 100.0 if eq > 0 else 0.0)

        for pair in list(open_pos):
            last = series[pair][-1]
            close(pair, last.close, last.timestamp, "DATA_END")

        return self._metrics(trades, skipped, cash, max_dd, utilisation, len(entries))

    def _metrics(
        self,
        trades: list[dict[str, Any]],
        skipped: list[dict[str, str]],
        cash: float,
        max_dd: float,
        utilisation: list[float],
        evaluated: int,
    ) -> dict[str, Any]:
        wins = [t["net_pnl_eur"] for t in trades if t["net_pnl_eur"] > 0]
        losses = [t["net_pnl_eur"] for t in trades if t["net_pnl_eur"] <= 0]
        returns = [t["return_pct"] for t in trades]
        sharpe = None
        if len(returns) >= MIN_TRADES_FOR_SHARPE and pstdev(returns) > 0:
            sharpe = round(mean(returns) / pstdev(returns), 4)

        def group(key: str) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for t in trades:
                for label in t[key] if isinstance(t[key], list) else [t[key]]:
                    row = out.setdefault(label, {"trades": 0, "net_pnl_eur": 0.0})
                    row["trades"] += 1
                    row["net_pnl_eur"] = round(row["net_pnl_eur"] + t["net_pnl_eur"], 4)
            return out

        return {
            "evaluable": True,
            "sample_warning": "Too few trades to infer profitability." if len(trades) < MIN_TRADES_FOR_SHARPE else None,
            "events_evaluated": evaluated,
            "trade_count": len(trades),
            "ending_capital_eur": round(cash, 2),
            "net_pnl_eur": round(cash - self.starting_capital_eur, 2),
            "return_pct": round((cash - self.starting_capital_eur) / self.starting_capital_eur * 100.0, 4),
            "win_rate_pct": round(len(wins) / len(trades) * 100.0, 2) if trades else None,
            "profit_factor": round(sum(wins) / abs(sum(losses)), 4) if losses and sum(losses) < 0 else None,
            "sharpe_per_trade": sharpe,
            "max_drawdown_pct": round(max_dd, 4),
            "avg_trade_return_pct": round(mean(returns), 4) if returns else None,
            "expectancy_eur": round(mean(t["net_pnl_eur"] for t in trades), 4) if trades else None,
            "avg_holding_hours": round(mean(t["holding_hours"] for t in trades), 2) if trades else None,
            "total_fees_eur": round(sum(t["entry_fee_eur"] + t["exit_fee_eur"] for t in trades), 4),
            "total_fx_cost_eur": round(sum(t["fx_cost_eur"] for t in trades), 4),
            "avg_capital_utilisation_pct": round(mean(utilisation), 4) if utilisation else 0.0,
            "by_event_category": group("categories"),
            "by_asset": group("pair"),
            "by_macro_regime": group("macro_regime"),
            "skipped": skipped,
            "trades": trades,
        }
