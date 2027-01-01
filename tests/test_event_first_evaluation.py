"""Tests for Part 7: event-first historical evaluation, zero look-ahead, and €1,000 / €500 sizing."""

from datetime import datetime, timezone

from revolut_x_trader.browser import scripts as browser_scripts
from revolut_x_trader.config import PaperAccountConfig, load_config
from revolut_x_trader.evaluation.event_first import (
    EventFirstEvaluator,
    _outcome_for_horizon,
    build_point_in_time_features,
    inventory_historical_database,
    load_readonly_archive,
    size_account_buy_order,
    size_account_sell_order,
)
from revolut_x_trader.models import Candle, NewsEvent
from revolut_x_trader.storage.db import Database


def _make_candles(pair: str, start_ts: int, count: int, step_sec: int = 3600, base: float = 100.0, drift: float = 0.0) -> list[Candle]:
    out = []
    px = base
    for i in range(count):
        ts = start_ts + i * step_sec
        nxt = px * (1.0 + drift)
        out.append(Candle(pair=pair, timestamp=ts, open=px, high=max(px, nxt) * 1.005, low=min(px, nxt) * 0.995, close=nxt, volume=100.0))
        px = nxt
    return out


def _make_event(
    event_id: str,
    pub_ts: int,
    cluster_key: str,
    confirmed: bool = True,
    estimated: bool = False,
    retracted: bool = False,
    revised_at_ts: int | None = None,
    impact_score: float = 0.6,
    asset: str = "BTC",
) -> NewsEvent:
    iso = datetime.fromtimestamp(pub_ts, tz=timezone.utc).isoformat()
    rev_iso = datetime.fromtimestamp(revised_at_ts, tz=timezone.utc).isoformat() if revised_at_ts else None
    return NewsEvent(
        id=event_id,
        cluster_key=cluster_key,
        headline=f"Event {event_id}",
        what_happened=f"Verified event summary for {event_id}",
        occurred_at=iso,
        published_at=iso,
        detected_at=iso,
        timestamp_estimated=estimated,
        confirmed=confirmed,
        retracted=retracted,
        revision=2 if rev_iso else 1,
        revised_at=rev_iso,
        corroborating_sources=["Federal Reserve"],
        independent_origins=["federal reserve"],
        highest_tier="official",
        source_reliability=0.95,
        categories=["macro", "rates"],
        affected_assets=[asset],
        sentiment="BULLISH" if impact_score > 0 else "BEARISH",
        expected_impact="HIGH",
        impact_score=impact_score,
        confidence=0.85,
    )


def _acct(aid: str, capital: float) -> PaperAccountConfig:
    return PaperAccountConfig(
        account_id=aid,
        label=aid,
        starting_capital_eur=capital,
        target_risk_per_trade_pct=0.5,
        max_position_pct=20.0,
        max_total_exposure_pct=70.0,
        max_concurrent_positions=3,
        max_daily_loss_pct=2.0,
    )


def test_1_price_move_without_event_creates_no_buy():
    cfg = load_config()
    candles = {"BTC-EUR": _make_candles("BTC-EUR", 1_700_000_000, 200, drift=0.01)}
    res = EventFirstEvaluator(cfg).evaluate([], candles, quote="EUR", now_ts=1_701_000_000)
    assert res["status"] == "NOT_EVALUABLE_INSUFFICIENT_HISTORICAL_DATA"
    assert res["out_of_sample_period"]["metrics_by_horizon"]["24h"]["buy_signals"] == 0


def test_2_article_published_after_move_cannot_predict_earlier_move():
    cfg = load_config()
    base = 1_700_000_000
    candles = _make_candles("BTC-EUR", base, 200)
    # Huge spike BEFORE publication at bar 50
    candles[50] = Candle(pair="BTC-EUR", timestamp=base + 50 * 3600, open=100.0, high=150.0, low=100.0, close=150.0, volume=500.0)
    for i in range(51, 200):
        ts = base + i * 3600
        candles[i] = Candle(pair="BTC-EUR", timestamp=ts, open=150.0, high=150.5, low=149.5, close=150.0, volume=100.0)

    pub_ts = base + 52 * 3600  # published AFTER spike
    ev = _make_event("late_ev", pub_ts, "late_c")
    res = EventFirstEvaluator(cfg).evaluate([ev], {"BTC-EUR": candles}, quote="EUR", now_ts=base + 220 * 3600)
    # Even if inspected as a descriptive sample, entry is strictly AFTER pub_ts (bar 53 at 150, NOT bar 50 at 100)
    all_rows = res["evaluated_events_train_preview"] + res["evaluated_events_oos"]
    assert all_rows[0]["entry_price_eur"] == 150.0


def test_3_estimated_timestamps_excluded():
    cfg = load_config()
    base = 1_700_000_000
    candles = {"BTC-EUR": _make_candles("BTC-EUR", base, 120)}
    ev = _make_event("est_ev", base + 10 * 3600, "est_c", estimated=True)
    res = EventFirstEvaluator(cfg).evaluate([ev], candles, quote="EUR", now_ts=base + 200 * 3600)
    assert res["excluded_by_reason"]["estimated_timestamp"] == 1
    assert res["evaluated_events_train_preview"] == []
    assert res["evaluated_events_oos"] == []


def test_4_future_correction_or_retraction_hidden_at_earlier_decision_time():
    base = 1_700_000_000
    candles = _make_candles("BTC-EUR", base, 100)
    ev = _make_event("rev_ev", base + 50 * 3600, "rev_c", retracted=True, revised_at_ts=base + 70 * 3600, impact_score=0.8)
    feat_early = build_point_in_time_features(ev, base + 50 * 3600, candles, candles)
    feat_late = build_point_in_time_features(ev, base + 75 * 3600, candles, candles)
    assert feat_early["effective_retracted"] is False
    assert feat_early["effective_revision"] == 1
    assert feat_early["sentiment_score"] == 0.8
    assert feat_late["effective_retracted"] is True
    assert feat_late["sentiment_score"] == 0.0


def test_5_historical_features_never_read_candles_after_decision_ts():
    base = 1_700_000_000
    candles = _make_candles("BTC-EUR", base, 120)
    dec_ts = base + 60 * 3600
    # Inject absurd future spike at dec_ts and after
    candles[60] = Candle(pair="BTC-EUR", timestamp=dec_ts, open=100.0, high=9999.0, low=1.0, close=9999.0, volume=1000.0)
    feat = build_point_in_time_features(_make_event("f_ev", dec_ts, "f_c"), dec_ts, candles, candles)
    assert feat["max_candle_ts_used"] < dec_ts
    assert feat["atr_pct"] < 10.0


def test_bar_still_forming_at_the_decision_is_not_a_feature():
    base = 1_700_000_000
    candles = _make_candles("BTC-EUR", base, 120)
    dec_ts = base + 60 * 3600 + 1800  # half way through bar 60
    candles[60] = Candle(pair="BTC-EUR", timestamp=base + 60 * 3600, open=100.0, high=9999.0, low=1.0, close=9999.0, volume=1000.0)
    feat = build_point_in_time_features(_make_event("f_ev", dec_ts, "f_c"), dec_ts, candles, candles)
    assert feat["max_candle_ts_used"] == base + 59 * 3600
    assert feat["atr_pct"] < 10.0 and abs(feat["pre_mom_24h_pct"]) < 1.0


def test_daily_bars_never_enter_the_hourly_archive(tmp_path):
    db_path = tmp_path / "archive.db"
    db = Database(db_path)
    day = 1_700_006_400
    db.save_candles(_make_candles("BTC-EUR", day, 24))
    db.save_candles([Candle(pair="BTC-EUR", interval_minutes=1440, timestamp=day - 86400, open=100.0, high=900.0, low=1.0, close=900.0, volume=1.0)])
    _, candles, _ = load_readonly_archive(db_path)
    assert len(candles["BTC-EUR"]) == 24
    assert max(c.high for c in candles["BTC-EUR"]) < 900.0


def test_horizon_is_measured_open_to_open():
    base = 1_700_000_000
    c = _make_candles("BTC-EUR", base, 30, drift=0.01)
    out = _outcome_for_horizon(c, c[0], 4, cost_rate=0.0, fee_rate=0.0)
    assert out is not None and out["exit_ts"] == base + 4 * 3600
    assert abs(out["gross_return_pct"] - (1.01**4 - 1) * 100) < 1e-3


def test_6_to_9_chronological_split_embargo_no_cluster_leak_and_costs():
    cfg = load_config()
    base = 1_700_000_000
    candles = {"BTC-EUR": _make_candles("BTC-EUR", base, 1200, drift=0.002)}
    events = []
    # 50 distinct chronological clusters spaced 12h apart (plenty for 20+ train, 72h embargo, 10+ OOS)
    for i in range(50):
        ts = base + (60 + i * 12) * 3600
        events.append(_make_event(f"ev_{i}", ts, f"cluster_{i}", impact_score=0.7))
    # Duplicate inside cluster_0 with later timestamp to ensure cluster stays together
    events.append(_make_event("ev_0_dup", base + 65 * 3600, "cluster_0", impact_score=0.7))

    res = EventFirstEvaluator(cfg).evaluate(events, candles, quote="EUR", now_ts=base + 1500 * 3600)
    assert res["status"] == "EVALUATED_OUT_OF_SAMPLE"
    assert res["look_ahead_bias_free"] is True
    assert res["embargo_hours"] == 72

    tr_end = datetime.fromisoformat(res["train_period"]["end"]).timestamp()
    oos_start = datetime.fromisoformat(res["out_of_sample_period"]["start"]).timestamp()
    assert oos_start - tr_end >= 72 * 3600

    # Verify entry strictly after known_at and costs deducted (net < gross)
    first_oos = res["evaluated_events_oos"][0]
    assert first_oos["entry_bar_at"] > first_oos["known_at"]
    h24 = first_oos["horizons"]["24h"]
    assert h24["net_return_pct"] < h24["gross_return_pct"]


def test_10_to_15_sizing_stops_spot_sells_and_account_isolation():
    large = _acct("PAPER_LARGE", 1000.0)
    small = _acct("PAPER_SMALL", 500.0)

    b_large = size_account_buy_order(
        "PAPER_LARGE", large, "BTC-EUR", 50000.0, 49000.0, 52000.0, 24,
        1000.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0, qty_step=0.00001,
    )
    b_small = size_account_buy_order(
        "PAPER_SMALL", small, "BTC-EUR", 50000.0, 49000.0, 52000.0, 24,
        500.0, 500.0, 0.0, 0.0, 0.0, 0.0, 0, qty_step=0.00001,
    )
    assert b_large["executable"] is True and b_small["executable"] is True
    # 20% single-pos cap: €200 max on €1,000, €100 max on €500 (never rounded upward past cap!)
    assert b_large["executable_notional_eur"] <= 200.0
    assert b_small["executable_notional_eur"] <= 100.0
    assert b_large["quantity_base"] > b_small["quantity_base"]
    assert b_large["risk_eur"] > 0 and b_large["stop_loss_price_eur"] == 49000.0
    assert b_large["estimated_fees_eur"] > 0 and b_large["remaining_cash_eur"] < 1000.0

    # Invalid/missing stop blocked
    bad_stop = size_account_buy_order(
        "PAPER_SMALL", small, "BTC-EUR", 50000.0, 51000.0, 55000.0, 24,
        500.0, 500.0, 0.0, 0.0, 0.0, 0.0, 0, qty_step=0.00001,
    )
    assert bad_stop["executable"] is False and bad_stop["decision"] == "NO_TRADE"

    # Bearish while flat => NO_TRADE (never short)
    flat_sell = size_account_sell_order("PAPER_SMALL", "BTC-EUR", 0.0, 0.0, 50000.0, 1.0, 0.00001, "Bearish news")
    assert flat_sell["executable"] is False and flat_sell["decision"] == "NO_TRADE"

    # SELL cannot exceed existing long quantity
    valid_sell = size_account_sell_order("PAPER_LARGE", "BTC-EUR", 0.004, 48000.0, 50000.0, 1.5, 0.00001, "Full exit")
    assert valid_sell["executable"] is True
    assert valid_sell["quantity_to_sell_base"] == 0.004
    assert valid_sell["remaining_position_base"] == 0.0


def test_16_insufficient_history_returns_not_evaluable_and_readonly_inventory(tmp_path):
    db_path = tmp_path / "archive.db"
    db = Database(db_path)
    base = 1_700_000_000
    ev = _make_event("tiny_1", base + 5 * 3600, "tiny_c")
    db.upsert_news_event(ev)
    cov = inventory_historical_database(db_path, now_ts=base + 100 * 3600)
    assert cov["opened_read_only"] is True
    assert cov["total_events"] == 1
    assert cov["valid_point_in_time_events"] == 1

    cfg = load_config()
    res = EventFirstEvaluator(cfg).evaluate([ev], {}, quote="EUR", now_ts=base + 100 * 3600, coverage_report=cov)
    assert res["status"] == "NOT_EVALUABLE_INSUFFICIENT_HISTORICAL_DATA"


def test_17_no_forbidden_browser_api_or_transaction_click_in_scan_script():
    scan_js = browser_scripts.compile_multi_pair_scan_script(["BTC-EUR", "ETH-EUR", "SOL-EUR", "XRP-EUR"])
    for tok in browser_scripts.FORBIDDEN_API_TOKENS:
        assert tok not in scan_js
    assert "setViewportSize" in scan_js
    body = scan_js.split("const pairs =", 1)[1]
    assert "selectAndVerifyOrderForm(" not in body
    for banned in (".click(", "Submit", "Confirm", "Withdraw", "Transfer"):
        assert banned not in body
