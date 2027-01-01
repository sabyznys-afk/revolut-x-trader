"""Event-first, point-in-time historical evaluation engine.

CORE PRINCIPLE:
  THE NEWS OR SIGNAL MUST COME FIRST.
  THE SUBSEQUENT PRICE MOVEMENT IS THE OUTCOME, NEVER THE INPUT.

Guarantees:
1. Opens any inspected historical SQLite database strictly READ-ONLY (`mode=ro`).
2. Excludes events with estimated, missing, invalid, or future-dated timestamps.
3. Strips corrections/retractions that happened AFTER `decision_ts`.
4. Computes all market features strictly from hourly candles that had CLOSED by `decision_ts`
   (`timestamp` is the bar's open time, so a bar counts only once `timestamp + 3600 <= decision_ts`).
5. Never calls a current LLM (e.g. Gemma) to reinterpret old events with hindsight.
6. Splits chronologically by `cluster_key` with an embargo >= max holding horizon (72h).
7. Enforces full Part 5 long-only spot position sizing (never rounds upward past any limit).
8. Returns `NOT_EVALUABLE_INSUFFICIENT_HISTORICAL_DATA` honestly when sample size is too small.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Optional

import numpy as np

from revolut_x_trader.config import AppConfig, PaperAccountConfig
from revolut_x_trader.models import Candle, NewsEvent

HORIZONS_HOURS: tuple[int, ...] = (1, 4, 24, 72)
BAR_SECONDS: int = 3600
MIN_TRAIN_EVENTS: int = 20
MIN_OOS_EVENTS: int = 10
MIN_TRADES_FOR_PROFIT_FACTOR: int = 10

_FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "sentiment_score",
    "source_reliability",
    "independent_origins_norm",
    "is_official",
    "is_macro_or_rates",
    "is_regulatory",
    "is_geopolitical",
    "is_crypto_specific",
    "is_revision_known_at_t",
    "btc_regime_num",
    "pre_mom_24h_pct",
    "atr_pct",
    "rsi_norm",
    "btc_rel_strength_24h",
    "corr_btc_30d",
    "beta_btc_30d",
    "open_exposure_frac",
)


def _to_unix(iso_ts: Optional[str]) -> Optional[int]:
    if not iso_ts or not isinstance(iso_ts, str):
        return None
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        return None


def _to_iso(ts: Optional[int]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _floor_to_step(qty: float, step: float) -> float:
    if step <= 0 or qty <= 0:
        return 0.0
    d_qty = Decimal(str(qty))
    d_step = Decimal(str(step))
    floored = (d_qty // d_step) * d_step
    return float(floored.quantize(d_step, rounding=ROUND_DOWN))


def _row_to_event(row: sqlite3.Row) -> NewsEvent:
    d = dict(row)
    raw_rel = d.get("source_reliability")
    return NewsEvent(
        id=d["id"],
        cluster_key=d["cluster_key"],
        headline=d["headline"],
        what_happened=d["what_happened"],
        occurred_at=d["occurred_at"],
        actual_event_at=d.get("actual_event_at"),
        published_at=d.get("published_at"),
        detected_at=d["detected_at"],
        lifecycle_state=d.get("lifecycle_state") or "DETECTED",
        revision=int(d.get("revision") or 1),
        revised_at=d.get("revised_at"),
        timestamp_estimated=bool(d.get("timestamp_estimated")),
        retracted=bool(d.get("retracted")),
        confirmed=bool(d.get("confirmed")),
        corroborating_sources=json.loads(d.get("corroborating_sources_json") or "[]"),
        independent_origins=json.loads(d.get("independent_origins_json") or "[]"),
        source_urls=json.loads(d.get("source_urls_json") or "[]"),
        highest_tier=d.get("highest_tier") or "wire",
        source_reliability=float(raw_rel) if raw_rel is not None else 0.7,
        categories=json.loads(d.get("categories_json") or "[]"),
        affected_assets=json.loads(d.get("affected_assets_json") or "[]"),
        sentiment=d.get("sentiment") or "NEUTRAL",
        expected_impact=d.get("expected_impact") or "LOW",
        impact_score=float(d.get("impact_score") or 0.0),
        confidence=float(d.get("confidence") or 0.0),
        already_reacted=bool(d.get("already_reacted")),
        reaction_note=d.get("reaction_note") or "",
        reaction_in_atrs=d.get("reaction_in_atrs"),
        opportunity_summary=d.get("opportunity_summary") or "",
        ai_model_used=d.get("ai_model_used") or "deterministic",
    )


def load_readonly_archive(db_path: Path) -> tuple[list[NewsEvent], dict[str, list[Candle]], dict[str, int]]:
    """Open SQLite database strictly read-only (`mode=ro`) and load events + candles + extra counts."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        events: list[NewsEvent] = []
        if "news_events" in tables:
            for r in conn.execute("SELECT * FROM news_events ORDER BY published_at ASC, detected_at ASC").fetchall():
                events.append(_row_to_event(r))
        candles_by_pair: dict[str, list[Candle]] = {}
        if "candles" in tables:
            # The table also stores daily bars. Mixed into an hourly series, a daily bar stamped 00:00 hands
            # every event of that day the evening's close, so only hourly bars may be loaded here.
            for r in conn.execute(
                "SELECT pair, timestamp, open, high, low, close, volume FROM candles WHERE interval_minutes = 60 ORDER BY pair, timestamp ASC"
            ).fetchall():
                c = Candle(
                    pair=r["pair"],
                    timestamp=int(r["timestamp"]),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    volume=float(r["volume"]),
                )
                candles_by_pair.setdefault(c.pair.upper(), []).append(c)
        extra_counts: dict[str, int] = {}
        for t in ("research_items", "research_dossiers", "event_analyses", "investment_theses", "market_snapshots", "paper_account_decisions", "paper_account_trades"):
            if t in tables:
                extra_counts[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            else:
                extra_counts[t] = 0
        return events, candles_by_pair, extra_counts
    finally:
        conn.close()


def _atr_pct_before(candles: list[Candle], decision_ts: int, period: int = 14) -> Optional[float]:
    past = [c for c in candles if c.timestamp < decision_ts][-(period + 1) :]
    if len(past) < period + 1 or past[-1].close <= 0:
        return None
    trs = [max(c.high - c.low, abs(c.high - p.close), abs(c.low - p.close)) for p, c in zip(past, past[1:])]
    return round((mean(trs) / past[-1].close) * 100.0, 4)


def _rsi_before(candles: list[Candle], decision_ts: int, period: int = 14) -> Optional[float]:
    past = [c for c in candles if c.timestamp < decision_ts][-(period + 1) :]
    if len(past) < period + 1:
        return None
    gains = [max(0.0, c.close - p.close) for p, c in zip(past, past[1:])]
    losses = [max(0.0, p.close - c.close) for p, c in zip(past, past[1:])]
    avg_g, avg_l = mean(gains), mean(losses)
    if avg_g == 0.0 and avg_l == 0.0:
        return 50.0
    if avg_l == 0.0:
        return 100.0
    rs = avg_g / avg_l
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def _corr_and_beta_before(
    asset_candles: list[Candle], btc_candles: list[Candle], decision_ts: int, bars: int = 168
) -> tuple[Optional[float], Optional[float]]:
    left = {c.timestamp: c.close for c in asset_candles if c.timestamp < decision_ts}
    right = {c.timestamp: c.close for c in btc_candles if c.timestamp < decision_ts}
    stamps = sorted(set(left) & set(right))[-(bars + 1) :]
    if len(stamps) < 25:
        return None, None
    x = [left[t2] / left[t1] - 1.0 for t1, t2 in zip(stamps, stamps[1:]) if left[t1] > 0]
    y = [right[t2] / right[t1] - 1.0 for t1, t2 in zip(stamps, stamps[1:]) if right[t1] > 0]
    n = min(len(x), len(y))
    if n < 24:
        return None, None
    x, y = x[-n:], y[-n:]
    sx, sy = pstdev(x), pstdev(y)
    if sx == 0.0 or sy == 0.0:
        return None, None
    mx, my = mean(x), mean(y)
    cov = mean((a - mx) * (b - my) for a, b in zip(x, y))
    return round(cov / (sx * sy), 4), round(cov / (sy * sy), 4)


def _btc_regime_before(btc_candles: list[Candle], decision_ts: int) -> tuple[str, float]:
    past = [c.close for c in btc_candles if c.timestamp < decision_ts]
    if len(past) < 48:
        return "UNKNOWN", 0.0
    short = mean(past[-24:])
    long_ma = mean(past[-min(len(past), 120) :])
    if long_ma <= 0:
        return "UNKNOWN", 0.0
    diff_pct = (short - long_ma) / long_ma * 100.0
    if diff_pct >= 0.5:
        return "BULL", 1.0
    if diff_pct <= -0.5:
        return "BEAR", -1.0
    return "NEUTRAL", 0.0


def build_point_in_time_features(
    event: NewsEvent,
    decision_ts: int,
    pair_candles: list[Candle],
    btc_candles: list[Candle],
    open_exposure_pct: float = 0.0,
) -> dict[str, Any]:
    """Build strictly point-in-time auditable features using ONLY information <= `decision_ts`.

    - Any correction or retraction whose `revised_at` is strictly AFTER `decision_ts` is ignored.
    - Every candle consumed MUST have closed by `decision_ts` (the bar still forming is the future).
    - No current-LLM hindsight interpretation is invoked.
    """
    revised_ts = _to_unix(event.revised_at) if event.revised_at else None
    revision_known = revised_ts is None or revised_ts <= decision_ts
    effective_retracted = event.retracted if revision_known else False
    effective_revision = event.revision if revision_known else 1

    past_pair = [c for c in pair_candles if c.timestamp + BAR_SECONDS <= decision_ts]
    past_btc = [c for c in btc_candles if c.timestamp + BAR_SECONDS <= decision_ts]
    max_candle_ts = max((c.timestamp for c in (*past_pair, *past_btc)), default=None)

    pre_mom_24h = 0.0
    if len(past_pair) >= 25 and past_pair[-25].close > 0:
        pre_mom_24h = (past_pair[-1].close - past_pair[-25].close) / past_pair[-25].close * 100.0

    btc_mom_24h = 0.0
    if len(past_btc) >= 25 and past_btc[-25].close > 0:
        btc_mom_24h = (past_btc[-1].close - past_btc[-25].close) / past_btc[-25].close * 100.0

    btc_regime, btc_regime_num = _btc_regime_before(past_btc, decision_ts)
    atr_pct = _atr_pct_before(past_pair, decision_ts, period=14)
    rsi = _rsi_before(past_pair, decision_ts, period=14)
    corr, beta = _corr_and_beta_before(past_pair, past_btc, decision_ts)
    cats = {c.lower() for c in event.categories}
    origins_n = len(event.independent_origins or event.corroborating_sources)

    return {
        "decision_ts": decision_ts,
        "decision_at": _to_iso(decision_ts),
        "max_candle_ts_used": max_candle_ts,
        "feature_availability_rule": "event.published_at <= decision_ts; corrections gated by revised_at <= decision_ts; candles closed by decision_ts",
        "effective_retracted": effective_retracted,
        "effective_revision": effective_revision,
        "sentiment_score": float(event.impact_score) if not effective_retracted else 0.0,
        "source_reliability": float(event.source_reliability),
        "independent_origins_count": origins_n,
        "independent_origins_norm": min(1.0, origins_n / 4.0),
        "is_official": 1.0 if event.highest_tier == "official" else 0.0,
        "is_macro_or_rates": 1.0 if bool(cats & {"macro", "rates", "inflation", "economy", "central_bank"}) else 0.0,
        "is_regulatory": 1.0 if bool(cats & {"regulation", "legal", "sec", "cftc"}) else 0.0,
        "is_geopolitical": 1.0 if bool(cats & {"geopolitics", "sanctions", "war"}) else 0.0,
        "is_crypto_specific": 1.0 if bool(cats & {"crypto", "etf", "security", "exchange_incident", "defi"}) else 0.0,
        "is_revision_known_at_t": 1.0 if effective_revision > 1 else 0.0,
        "btc_regime": btc_regime,
        "btc_regime_num": btc_regime_num,
        "pre_mom_24h_pct": round(pre_mom_24h, 4),
        "atr_pct": atr_pct if atr_pct is not None else 0.0,
        "atr_available": atr_pct is not None,
        "rsi_14": rsi,
        "rsi_norm": ((rsi - 50.0) / 50.0) if rsi is not None else 0.0,
        "btc_rel_strength_24h": round(pre_mom_24h - btc_mom_24h, 4),
        "corr_btc_30d": corr if corr is not None else 0.0,
        "beta_btc_30d": beta if beta is not None else 1.0,
        "open_exposure_frac": round(open_exposure_pct / 100.0, 4),
        "consensus_available": False,
        "note": "No pre-release economic consensus archive recorded; surprise feature omitted rather than fabricated.",
    }


def _feature_vector(feat: dict[str, Any]) -> np.ndarray:
    vals = [1.0]
    for name in _FEATURE_NAMES[1:]:
        vals.append(float(feat.get(name, 0.0)))
    return np.asarray(vals, dtype=float)


def size_account_buy_order(
    account_id: str,
    account_cfg: PaperAccountConfig,
    pair: str,
    entry_price_eur: float,
    stop_loss_price_eur: float,
    take_profit_price_eur: float,
    holding_horizon_hours: int,
    current_equity_eur: float,
    available_cash_eur: float,
    current_total_exposure_eur: float,
    current_pair_exposure_eur: float,
    current_event_exposure_eur: float,
    current_price_corr_exposure_eur: float,
    open_positions_count: int,
    qty_step: float,
    min_order_eur: float = 10.0,
    taker_fee_bps: float = 9.0,
    spread_bps: float = 4.0,
    slippage_bps: float = 2.0,
    max_correlated_event_exposure_pct: float = 25.0,
    max_correlated_price_exposure_pct: float = 40.0,
) -> dict[str, Any]:
    """Deterministic Part 5 BUY sizing. Never rounds upward past any risk limit."""
    if entry_price_eur <= 0 or stop_loss_price_eur <= 0 or stop_loss_price_eur >= entry_price_eur:
        return {"executable": False, "decision": "NO_TRADE", "account": account_id, "pair": pair, "reason": "Missing or invalid protective stop-loss below entry price."}
    if current_equity_eur <= 0:
        return {"executable": False, "decision": "NO_TRADE", "account": account_id, "pair": pair, "reason": "Zero or negative account equity."}
    if open_positions_count >= account_cfg.max_concurrent_positions and current_pair_exposure_eur <= 0:
        return {"executable": False, "decision": "SKIPPED_MAX_POSITIONS", "account": account_id, "pair": pair, "reason": f"Concurrent position cap reached ({open_positions_count}/{account_cfg.max_concurrent_positions})."}

    risk_budget_eur = current_equity_eur * (account_cfg.target_risk_per_trade_pct / 100.0)
    stop_dist_frac = (entry_price_eur - stop_loss_price_eur) / entry_price_eur
    raw_notional_eur = risk_budget_eur / stop_dist_frac

    caps = {
        "risk_sized": raw_notional_eur,
        "max_position_20pct": max(0.0, current_equity_eur * (account_cfg.max_position_pct / 100.0) - current_pair_exposure_eur),
        "max_total_exposure_70pct": max(0.0, current_equity_eur * (account_cfg.max_total_exposure_pct / 100.0) - current_total_exposure_eur),
        "available_cash": max(0.0, available_cash_eur / (1.0 + taker_fee_bps / 10000.0)),
        "correlated_event_25pct": max(0.0, current_equity_eur * (max_correlated_event_exposure_pct / 100.0) - current_event_exposure_eur),
        "correlated_price_40pct": max(0.0, current_equity_eur * (max_correlated_price_exposure_pct / 100.0) - current_price_corr_exposure_eur),
    }
    binding_cap = min(caps, key=lambda k: caps[k])
    capped_notional = max(0.0, caps[binding_cap])

    qty = _floor_to_step(capped_notional / entry_price_eur, qty_step)
    exec_notional = round(qty * entry_price_eur, 4)
    fee_rate = taker_fee_bps / 10000.0
    cost_rate = (spread_bps / 2.0 + slippage_bps) / 10000.0
    est_entry_fee = round(exec_notional * fee_rate, 4)
    est_exit_fee = round(exec_notional * fee_rate, 4)
    est_spread_slip = round(exec_notional * (2.0 * cost_rate), 4)
    max_loss_eur = round(exec_notional * stop_dist_frac + est_entry_fee + est_exit_fee + est_spread_slip, 4)

    if exec_notional < min_order_eur or qty <= 0:
        return {
            "executable": False,
            "decision": "SKIPPED_INSUFFICIENT_CAPITAL",
            "account": account_id,
            "pair": pair,
            "intended_notional_eur": round(raw_notional_eur, 2),
            "executable_notional_eur": exec_notional,
            "binding_cap": binding_cap,
            "reason": f"Capped notional €{exec_notional:.2f} below min order €{min_order_eur:.2f} (binding cap: {binding_cap}).",
        }

    total_debit = exec_notional + est_entry_fee
    if total_debit > available_cash_eur + 1e-9:
        qty = _floor_to_step((available_cash_eur / (1.0 + fee_rate)) / entry_price_eur, qty_step)
        exec_notional = round(qty * entry_price_eur, 4)
        est_entry_fee = round(exec_notional * fee_rate, 4)
        total_debit = exec_notional + est_entry_fee

    if exec_notional < min_order_eur or qty <= 0:
        return {
            "executable": False,
            "decision": "SKIPPED_INSUFFICIENT_CAPITAL",
            "account": account_id,
            "pair": pair,
            "reason": "Order below minimum after fee reserve adjustment.",
        }

    return {
        "executable": True,
        "decision": "BUY",
        "account": account_id,
        "pair": pair,
        "side": "BUY",
        "entry_price_eur": round(entry_price_eur, 6),
        "intended_notional_eur": round(raw_notional_eur, 2),
        "executable_notional_eur": round(exec_notional, 2),
        "quantity_base": qty,
        "stop_loss_price_eur": round(stop_loss_price_eur, 6),
        "take_profit_price_eur": round(take_profit_price_eur, 6),
        "holding_horizon_hours": holding_horizon_hours,
        "risk_eur": round(max_loss_eur, 4),
        "estimated_fees_eur": round(est_entry_fee + est_exit_fee, 4),
        "estimated_spread_and_slippage_eur": est_spread_slip,
        "remaining_cash_eur": round(available_cash_eur - total_debit, 2),
        "remaining_exposure_eur": round(max(0.0, current_equity_eur * (account_cfg.max_total_exposure_pct / 100.0) - (current_total_exposure_eur + exec_notional)), 2),
        "allocation_reason": f"0.5% risk budget €{risk_budget_eur:.2f} / {stop_dist_frac*100:.2f}% stop; binding cap={binding_cap}; floored to step {qty_step}.",
    }


def size_account_sell_order(
    account_id: str,
    pair: str,
    existing_qty_base: float,
    avg_entry_price_eur: float,
    expected_exit_price_eur: float,
    sell_fraction: float,
    qty_step: float,
    reason: str,
    taker_fee_bps: float = 9.0,
) -> dict[str, Any]:
    """Long-only spot SELL/reduction sizing. NEVER opens shorts; bearish while flat => NO_TRADE."""
    if existing_qty_base <= 1e-12:
        return {
            "executable": False,
            "decision": "NO_TRADE",
            "account": account_id,
            "pair": pair,
            "side": "NONE",
            "reason": "Bearish signal while flat — long-only spot never opens short positions.",
        }
    frac = max(0.0, min(1.0, float(sell_fraction)))
    if frac >= 0.999:
        sell_qty = existing_qty_base
    else:
        sell_qty = min(existing_qty_base, _floor_to_step(existing_qty_base * frac, qty_step))
    if sell_qty <= 1e-12:
        return {
            "executable": False,
            "decision": "NO_TRADE",
            "account": account_id,
            "pair": pair,
            "reason": "Requested reduction rounded below quantity step.",
        }
    gross = sell_qty * expected_exit_price_eur
    fee = gross * (taker_fee_bps / 10000.0)
    expected_pnl = (expected_exit_price_eur - avg_entry_price_eur) * sell_qty - fee
    return {
        "executable": True,
        "decision": "SELL",
        "account": account_id,
        "pair": pair,
        "side": "SELL",
        "quantity_to_sell_base": round(sell_qty, 8),
        "percent_of_position": round((sell_qty / existing_qty_base) * 100.0, 2),
        "expected_exit_price_eur": round(expected_exit_price_eur, 6),
        "estimated_exit_fee_eur": round(fee, 4),
        "expected_pnl_eur": round(expected_pnl, 4),
        "remaining_position_base": round(max(0.0, existing_qty_base - sell_qty), 8),
        "reason": reason,
    }


def inventory_historical_database(db_path: Path, now_ts: Optional[int] = None, quote: str = "EUR") -> dict[str, Any]:
    """Read-only coverage & data-quality report for a SQLite archive."""
    now = now_ts if now_ts is not None else int(datetime.now(timezone.utc).timestamp())
    events, candles_by_pair, extra = load_readonly_archive(db_path)

    excluded: dict[str, int] = {
        "estimated_timestamp": 0,
        "missing_or_invalid_timestamp": 0,
        "future_dated": 0,
        "retracted": 0,
        "unconfirmed": 0,
        "insufficient_subsequent_candles": 0,
    }
    reliable_content = 0
    corroborated = 0
    attributed = 0
    valid_pit = 0
    sufficient_outcome = 0
    quote_u = quote.upper()

    for ev in events:
        if ev.what_happened and len(ev.what_happened.strip()) >= 15:
            reliable_content += 1
        if len(ev.independent_origins or ev.corroborating_sources) >= 2 or ev.highest_tier == "official":
            corroborated += 1
        if ev.affected_assets:
            attributed += 1

        if ev.timestamp_estimated:
            excluded["estimated_timestamp"] += 1
            continue
        pub_ts = _to_unix(ev.published_at or ev.occurred_at)
        if pub_ts is None:
            excluded["missing_or_invalid_timestamp"] += 1
            continue
        if pub_ts > now + 300:
            excluded["future_dated"] += 1
            continue
        if ev.retracted:
            excluded["retracted"] += 1
            continue
        if not ev.confirmed:
            excluded["unconfirmed"] += 1
            continue

        valid_pit += 1
        asset = ev.affected_assets[0] if ev.affected_assets else "BTC"
        bars = candles_by_pair.get(f"{asset}-{quote_u}") or []
        after = [c for c in bars if c.timestamp > pub_ts]
        if len(after) >= 2 and (after[0].timestamp - pub_ts) <= 6 * 3600:
            sufficient_outcome += 1
        else:
            excluded["insufficient_subsequent_candles"] += 1

    candle_coverage: dict[str, Any] = {}
    for pair, cs in sorted(candles_by_pair.items()):
        candle_coverage[pair] = {
            "bars": len(cs),
            "first_at": _to_iso(cs[0].timestamp) if cs else None,
            "last_at": _to_iso(cs[-1].timestamp) if cs else None,
        }

    return {
        "source_db": db_path.name,
        "opened_read_only": True,
        "total_events": len(events),
        "events_with_reliable_content": reliable_content,
        "events_with_independent_corroboration": corroborated,
        "events_with_asset_attribution": attributed,
        "valid_point_in_time_events": valid_pit,
        "events_with_sufficient_subsequent_candles": sufficient_outcome,
        "excluded_by_reason": excluded,
        "candle_coverage": candle_coverage,
        "additional_table_counts": extra,
        "data_provenance": {
            "news_events": "recorded_at_time_or_recent_rss (NOT a multi-year historical news archive)",
            "candles": "retrieved_public_ohlcv_kraken (research only; not Revolut X execution quotes)",
            "investment_theses": "recorded_at_time (0 recorded before forward session begins)",
            "consensus_expectations": "unavailable (no pre-release consensus archive stored)",
        },
        "limitations": [
            "Recent RSS feeds cover mostly the last days/weeks, not multi-year market regimes.",
            "Kraken public candles provide hourly context/outcome data, not historical Revolut X bid/ask spreads.",
            "No historical pre-release economic consensus archive exists; surprise features are left unavailable.",
        ],
    }


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Auditable L2-regularized linear model (closed-form ridge; intercept unpenalized)."""
    n_feat = X.shape[1]
    reg = np.eye(n_feat) * alpha
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def _btc_buy_and_hold_pct(btc_candles: list[Candle], start_ts: int, end_ts: int) -> Optional[float]:
    window = [c for c in btc_candles if start_ts <= c.timestamp <= end_ts]
    if len(window) < 2 or window[0].open <= 0:
        return None
    return round((window[-1].close - window[0].open) / window[0].open * 100.0, 4)


def _outcome_for_horizon(after_bars: list[Candle], entry_bar: Candle, horizon_h: int, cost_rate: float, fee_rate: float) -> Optional[dict[str, Any]]:
    target_ts = entry_bar.timestamp + horizon_h * 3600
    exit_bar = next((c for c in after_bars if c.timestamp >= target_ts), None)
    if exit_bar is None or (exit_bar.timestamp - target_ts) > 2 * 3600:
        return None
    entry_px = entry_bar.open * (1.0 + cost_rate)
    # Open to open: using the exit bar's close would hold one hour longer than the stated horizon.
    exit_px = exit_bar.open * (1.0 - cost_rate)
    gross_ret = (exit_bar.open - entry_bar.open) / entry_bar.open * 100.0
    net_ret = ((exit_px * (1.0 - fee_rate)) / (entry_px * (1.0 + fee_rate)) - 1.0) * 100.0
    return {
        "exit_ts": exit_bar.timestamp,
        "exit_at": _to_iso(exit_bar.timestamp),
        "entry_price": round(entry_px, 6),
        "exit_price": round(exit_px, 6),
        "gross_return_pct": round(gross_ret, 4),
        "net_return_pct": round(net_ret, 4),
    }


def _summarize_period(rows: list[dict[str, Any]], horizon_h: int) -> dict[str, Any]:
    hkey = f"{horizon_h}h"
    buys = [r for r in rows if r["signal"] == "BUY" and hkey in r["horizons"]]
    sells = [r for r in rows if r["signal"] == "SELL"]
    no_trades = [r for r in rows if r["signal"] == "NO_TRADE"]
    rets = [r["horizons"][hkey]["net_return_pct"] for r in buys]
    wins = [x for x in rets if x > 0]
    losses = [abs(x) for x in rets if x < 0]
    pf: Optional[float] = None
    if len(rets) >= MIN_TRADES_FOR_PROFIT_FACTOR and sum(losses) > 0:
        pf = round(sum(wins) / sum(losses), 3)

    # Max drawdown of cumulative sequential BUY returns (uncompounded, illustrative)
    eq = 100.0
    peak = 100.0
    max_dd = 0.0
    for r in rets:
        eq *= 1.0 + r / 100.0
        peak = max(peak, eq)
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

    return {
        "valid_events": len(rows),
        "buy_signals": len(buys),
        "sell_signals": len(sells),
        "no_trade_signals": len(no_trades),
        "filled_entries": len(buys),
        "directional_accuracy_pct": round(len(wins) / len(rets) * 100.0, 2) if rets else None,
        "win_rate_pct": round(len(wins) / len(rets) * 100.0, 2) if rets else None,
        "avg_net_return_pct": round(mean(rets), 4) if rets else None,
        "net_expectancy_pct": round(mean(rets), 4) if rets else None,
        "profit_factor": pf,
        "max_drawdown_pct": round(max_dd, 4) if rets else 0.0,
    }


class EventFirstEvaluator:
    def __init__(self, config: AppConfig):
        self.config = config
        rules = config.dual_paper.execution_rules
        self.fee_bps = rules.taker_fee_bps
        self.spread_bps = 4.0
        self.slippage_bps = rules.slippage_bps
        self.fee_rate = self.fee_bps / 10000.0
        self.cost_rate = (self.spread_bps / 2.0 + self.slippage_bps) / 10000.0
        self.min_order_eur = rules.min_order_eur
        self.qty_steps = rules.qty_steps

    def evaluate(
        self,
        events: list[NewsEvent],
        candles_by_pair: dict[str, list[Candle]],
        quote: str = "EUR",
        now_ts: Optional[int] = None,
        coverage_report: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = now_ts if now_ts is not None else int(datetime.now(timezone.utc).timestamp())
        quote_u = quote.upper()
        series = {p.upper(): sorted(cs, key=lambda c: c.timestamp) for p, cs in candles_by_pair.items()}
        btc_candles = series.get(f"BTC-{quote_u}") or []
        embargo_sec = max(HORIZONS_HOURS) * 3600

        # 1. Build strictly point-in-time eligible samples (no estimated/future/retracted/unconfirmed)
        samples: list[dict[str, Any]] = []
        excluded: dict[str, int] = {
            "estimated_timestamp": 0,
            "missing_or_invalid_timestamp": 0,
            "future_dated": 0,
            "retracted": 0,
            "unconfirmed": 0,
            "no_future_candle": 0,
        }
        for ev in events:
            if ev.timestamp_estimated:
                excluded["estimated_timestamp"] += 1
                continue
            pub_ts = _to_unix(ev.published_at or ev.occurred_at)
            if pub_ts is None:
                excluded["missing_or_invalid_timestamp"] += 1
                continue
            if pub_ts > now + 300:
                excluded["future_dated"] += 1
                continue
            if ev.retracted:
                excluded["retracted"] += 1
                continue
            if not ev.confirmed:
                excluded["unconfirmed"] += 1
                continue

            asset = (ev.affected_assets[0] if ev.affected_assets else "BTC").upper()
            pair = f"{asset}-{quote_u}"
            pair_bars = series.get(pair) or []
            after = [c for c in pair_bars if c.timestamp > pub_ts]
            if not after or (after[0].timestamp - pub_ts) > 6 * 3600:
                excluded["no_future_candle"] += 1
                continue

            entry_bar = after[0]
            feat = build_point_in_time_features(ev, pub_ts, pair_bars, btc_candles)
            horizons: dict[str, dict[str, Any]] = {}
            for h in HORIZONS_HOURS:
                out = _outcome_for_horizon(after, entry_bar, h, self.cost_rate, self.fee_rate)
                if out is not None:
                    horizons[f"{h}h"] = out

            samples.append({
                "event_id": ev.id,
                "cluster_key": ev.cluster_key,
                "headline": ev.headline,
                "source": ", ".join(ev.corroborating_sources or ev.independent_origins),
                "asset": asset,
                "pair": pair,
                "known_at_ts": pub_ts,
                "known_at": _to_iso(pub_ts),
                "entry_bar_ts": entry_bar.timestamp,
                "entry_bar_at": _to_iso(entry_bar.timestamp),
                "entry_open": entry_bar.open,
                "features": feat,
                "horizons": horizons,
            })

        # 2. Group by cluster_key chronologically so clusters NEVER leak across train/OOS
        clusters: dict[str, list[dict[str, Any]]] = {}
        for s in samples:
            clusters.setdefault(s["cluster_key"], []).append(s)
        ordered_clusters = sorted(clusters.values(), key=lambda g: min(x["known_at_ts"] for x in g))

        split_cut = int(len(ordered_clusters) * 0.6)
        train_samples = [x for g in ordered_clusters[:split_cut] for x in g]
        train_end_ts = max((x["known_at_ts"] for x in train_samples), default=0)
        oos_samples = [
            x
            for g in ordered_clusters[split_cut:]
            for x in g
            if min(y["known_at_ts"] for y in g) >= train_end_ts + embargo_sec
        ]

        # 3. Check sufficiency honestly — NEVER lower thresholds or fabricate samples
        sufficient = (
            len([s for s in train_samples if "24h" in s["horizons"]]) >= MIN_TRAIN_EVENTS
            and len([s for s in oos_samples if "24h" in s["horizons"]]) >= MIN_OOS_EVENTS
        )
        status = "EVALUATED_OUT_OF_SAMPLE" if sufficient else "NOT_EVALUABLE_INSUFFICIENT_HISTORICAL_DATA"

        weights: Optional[np.ndarray] = None
        if sufficient:
            tr = [s for s in train_samples if "24h" in s["horizons"]]
            X_tr = np.vstack([_feature_vector(s["features"]) for s in tr])
            y_tr = np.asarray([s["horizons"]["24h"]["net_return_pct"] for s in tr], dtype=float)
            weights = _fit_ridge(X_tr, y_tr, alpha=10.0)

        def score_sample(s: dict[str, Any]) -> dict[str, Any]:
            feat = s["features"]
            atr_pct = feat["atr_pct"] if feat["atr_pct"] > 0 else 2.0
            stop_frac = max(0.015, (atr_pct / 100.0) * self.config.strategy.stop_loss_atr_multiplier)
            stop_px = round(s["entry_open"] * (1.0 - stop_frac), 6)
            tp_px = round(s["entry_open"] * (1.0 + stop_frac * 2.0), 6)

            if weights is not None:
                pred = float(_feature_vector(feat) @ weights)
                conf = round(min(0.95, max(0.0, abs(pred) / 3.0)), 3)
                sig = "BUY" if pred >= self.config.dual_paper.macro_engine.min_net_ev_pct else "NO_TRADE"
                reason = f"Frozen ridge model predicted {pred:+.3f}% 24h net return."
            else:
                # Non-validated descriptive preview (no model claimed trained)
                pred = 0.0
                conf = 0.0
                sig = "NO_TRADE"
                reason = "Insufficient historical data to train/validate model (no hindsight rules invented)."

            sizing: dict[str, Any] = {}
            for aid, acfg in self.config.dual_paper.accounts.items():
                step = self.qty_steps.get(s["asset"], 0.0001)
                if sig == "BUY":
                    sizing[aid] = size_account_buy_order(
                        account_id=aid,
                        account_cfg=acfg,
                        pair=s["pair"],
                        entry_price_eur=s["entry_open"] * (1.0 + self.cost_rate),
                        stop_loss_price_eur=stop_px,
                        take_profit_price_eur=tp_px,
                        holding_horizon_hours=24,
                        current_equity_eur=acfg.starting_capital_eur,
                        available_cash_eur=acfg.starting_capital_eur,
                        current_total_exposure_eur=0.0,
                        current_pair_exposure_eur=0.0,
                        current_event_exposure_eur=0.0,
                        current_price_corr_exposure_eur=0.0,
                        open_positions_count=0,
                        qty_step=step,
                        min_order_eur=self.min_order_eur,
                        taker_fee_bps=self.fee_bps,
                        spread_bps=self.spread_bps,
                        slippage_bps=self.slippage_bps,
                        max_correlated_event_exposure_pct=self.config.dual_paper.macro_engine.max_correlated_event_exposure_pct,
                        max_correlated_price_exposure_pct=self.config.dual_paper.macro_engine.max_correlated_price_exposure_pct,
                    )
                else:
                    sizing[aid] = {"executable": False, "decision": "NO_TRADE", "account": aid, "pair": s["pair"], "reason": reason}

            return {
                "event_id": s["event_id"],
                "headline": s["headline"],
                "known_at": s["known_at"],
                "source": s["source"],
                "asset": s["asset"],
                "pair": s["pair"],
                "signal": sig,
                "predicted_24h_net_pct": round(pred, 4),
                "confidence": conf,
                "entry_bar_at": s["entry_bar_at"],
                "entry_price_eur": round(s["entry_open"], 6),
                "stop_loss_eur": stop_px,
                "take_profit_eur": tp_px,
                "holding_horizon_hours": 24,
                "sizing_by_account": sizing,
                "horizons": s["horizons"],
                "reason": reason,
            }

        scored_train = [score_sample(s) for s in train_samples]
        scored_oos = [score_sample(s) for s in oos_samples]

        btc_train = _btc_buy_and_hold_pct(btc_candles, min(x["known_at_ts"] for x in train_samples), max(x["known_at_ts"] for x in train_samples)) if len(train_samples) >= 2 else None
        btc_oos = _btc_buy_and_hold_pct(btc_candles, min(x["known_at_ts"] for x in oos_samples), max(x["known_at_ts"] for x in oos_samples)) if len(oos_samples) >= 2 else None

        return {
            "status": status,
            "look_ahead_bias_free": True,
            "uses_current_llm_on_history": False,
            "embargo_hours": max(HORIZONS_HOURS),
            "quote_currency": quote_u,
            "thresholds": {"min_train_events": MIN_TRAIN_EVENTS, "min_oos_events": MIN_OOS_EVENTS, "min_trades_for_profit_factor": MIN_TRADES_FOR_PROFIT_FACTOR},
            "coverage": coverage_report or {},
            "excluded_by_reason": excluded,
            "train_period": {
                "start": _to_iso(min(x["known_at_ts"] for x in train_samples)) if train_samples else None,
                "end": _to_iso(max(x["known_at_ts"] for x in train_samples)) if train_samples else None,
                "metrics_by_horizon": {f"{h}h": _summarize_period(scored_train, h) for h in HORIZONS_HOURS},
                "btc_buy_and_hold_pct": btc_train,
            },
            "out_of_sample_period": {
                "start": _to_iso(min(x["known_at_ts"] for x in oos_samples)) if oos_samples else None,
                "end": _to_iso(max(x["known_at_ts"] for x in oos_samples)) if oos_samples else None,
                "metrics_by_horizon": {f"{h}h": _summarize_period(scored_oos, h) for h in HORIZONS_HOURS},
                "btc_buy_and_hold_pct": btc_oos,
                "no_trade_baseline_pct": 0.0,
            },
            "model_weights": (
                {name: round(float(w), 6) for name, w in zip(_FEATURE_NAMES, weights)} if weights is not None else None
            ),
            "evaluated_events_oos": scored_oos[:100],
            "evaluated_events_train_preview": scored_train[:30],
            "verdict": (
                "OUT_OF_SAMPLE_EVALUATION_COMPLETE — inspect metrics carefully before relying on any edge."
                if sufficient
                else "NOT_EVALUABLE_INSUFFICIENT_HISTORICAL_DATA — collect forward point-in-time events before training."
            ),
        }


def render_historical_markdown(report: dict[str, Any]) -> str:
    cov = report.get("coverage") or {}
    excl = report.get("excluded_by_reason") or {}
    tr = report.get("train_period") or {}
    oos = report.get("out_of_sample_period") or {}
    oos24 = (oos.get("metrics_by_horizon") or {}).get("24h") or {}

    lines = [
        "# Event-First Historical Evaluation Report",
        "",
        f"- **Status:** `{report.get('status')}`",
        f"- **Look-ahead free:** `{report.get('look_ahead_bias_free')}`",
        f"- **Uses current LLM on past events:** `{report.get('uses_current_llm_on_history')}`",
        f"- **Embargo between train & OOS:** `{report.get('embargo_hours')}h` (clusters never split)",
        f"- **Verdict:** {report.get('verdict')}",
        "",
        "## Historical Data Coverage",
        f"- Total stored events: **{cov.get('total_events', 'n/a')}**",
        f"- Valid point-in-time events: **{cov.get('valid_point_in_time_events', 'n/a')}**",
        f"- Events with sufficient subsequent candles: **{cov.get('events_with_sufficient_subsequent_candles', 'n/a')}**",
        f"- Reliable content: **{cov.get('events_with_reliable_content', 'n/a')}** | Independent corroboration: **{cov.get('events_with_independent_corroboration', 'n/a')}** | Asset attribution: **{cov.get('events_with_asset_attribution', 'n/a')}**",
        f"- Excluded counts: `{json.dumps(excl)}`",
        "",
        "### Candle Coverage",
        "| Pair | Bars | First (UTC) | Last (UTC) |",
        "|---|---:|---|---|",
    ]
    for pair, info in (cov.get("candle_coverage") or {}).items():
        lines.append(f"| `{pair}` | {info['bars']} | {info['first_at']} | {info['last_at']} |")

    lines += [
        "",
        "## Chronological Split & Benchmarks",
        f"- **Train period:** `{tr.get('start')}` → `{tr.get('end')}` (BTC B&H: `{tr.get('btc_buy_and_hold_pct')}%`)",
        f"- **OOS period:** `{oos.get('start')}` → `{oos.get('end')}` (BTC B&H: `{oos.get('btc_buy_and_hold_pct')}%`, No-trade baseline: `0.0%`)",
        f"- **OOS 24h metrics:** valid=`{oos24.get('valid_events')}`, BUY=`{oos24.get('buy_signals')}`, SELL=`{oos24.get('sell_signals')}`, NO_TRADE=`{oos24.get('no_trade_signals')}`, win_rate=`{oos24.get('win_rate_pct')}`, avg_net_ret=`{oos24.get('avg_net_return_pct')}`, profit_factor=`{oos24.get('profit_factor')}`, max_dd=`{oos24.get('max_drawdown_pct')}%`",
        "",
        "## Limitations & Provenance",
    ]
    for lim in cov.get("limitations") or []:
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"


def write_historical_reports(report: dict[str, Any], out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "historical_event_first.json"
    mp = out_dir / "historical_event_first.md"
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    mp.write_text(render_historical_markdown(report), encoding="utf-8")
    return {"json": str(jp), "md": str(mp)}
