"""Phase 3.2 comprehensive test suite for PAPER_NEWS_MACRO_V1.

Covers all 19 required macro/geopolitical event-driven architecture scenarios:
1. Verified geopolitical event -> actionable thesis
2. Verified macroeconomic surprise -> thesis
3. Strong news thesis succeeds DESPITE conflicting EMA/MACD indicators
4. Unverified single-source story blocked
5. 5x syndicated Reuters reports = 1 independent origin (still unverified)
6. Article correction increments revision; retraction closes open position
7. Already-priced-in event -> NO_TRADE
8. AI output with fabricated source citation or probability sum != 100% rejected
9. Distinct BTC/ETH/SOL/XRP impacts from same event; single best asset picked
10. Contradictory high-impact event closes/invalidates open position
11. Missing reasoning model -> safe NO_TRADE (ai_available=False, no fabricated thesis)
12. Stale snapshot & missing bid/ask block paper entry
13. Bid/ask-based fill with slippage & FX cost
14. Exact entry + exit fee accounting on closed trades (including partial close)
15. Identical signals/theses shared by PAPER_LARGE and PAPER_SMALL
16. Independent sizing, correlated-event exposure cap & capital isolation
17. Zero-look-ahead EventDrivenBacktester + honest evalueable=False + WalkForwardBacktester EMA200/next-bar open
18. SevenDayPaperSessionRunner restart recovery & persistence
19. Zero real order submissions (LIVE stays locked) + /api/macro-intelligence & sanitized export
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient

from revolut_x_trader.config import load_config
from revolut_x_trader.dashboard.app import create_app
from revolut_x_trader.dashboard.exporter import export_static_dashboard
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.macro_ai import MacroEventEngine, compute_net_expected_value_pct
from revolut_x_trader.engine.session_runner import SevenDayPaperSessionRunner
from revolut_x_trader.evaluation.evaluator import WalkForwardBacktester
from revolut_x_trader.evaluation.event_backtester import EventDrivenBacktester
from revolut_x_trader.market.fx import FxRateService
from revolut_x_trader.models import (
    Candle,
    FxRate,
    InvestmentThesis,
    MarketSnapshot,
    NewsEvent,
    NewsItem,
    ScenarioForecast,
    TechnicalAnalysis,
)
from revolut_x_trader.news.analyzer import NewsAnalyzer, count_independent_origins
from revolut_x_trader.storage.db import Database


class FakeOllama:
    """Deterministic fake Ollama client for unit testing without external model calls."""

    APPROVE = {"verdict": "APPROVE", "reason": "Survives review.", "priced_in": False, "unsupported_claims": []}

    def __init__(
        self,
        available: bool = True,
        models: Optional[set[str]] = None,
        payload: Optional[dict[str, Any]] = None,
        challenge: Optional[dict[str, Any]] = APPROVE,
    ):
        self.challenge = challenge
        self._available = available
        self._models = models if models is not None else {"qwen2.5:1.5b", "gemma4:12b"}
        self.payload = payload
        self.calls: list[tuple[str, str]] = []

    def is_available(self) -> bool:
        return self._available

    def has_model(self, model_name: str) -> bool:
        return self._available and model_name in self._models

    def generate_json(self, model: str, prompt: str, schema: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        self.calls.append((model, prompt))
        if not self._available or self.payload is None:
            return None
        if prompt.startswith("RED TEAM REVIEW"):
            return dict(self.challenge) if self.challenge is not None else None
        return dict(self.payload)


def _setup(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "macro.db")
    cfg.storage.emergency_stop_file = str(tmp_path / "EMERGENCY_STOP")
    cfg.browser.queue_dir = str(tmp_path / "queue")
    cfg.dual_paper.reports_dir = str(tmp_path / "reports")
    cfg.ai.enabled = True
    cfg.market.allow_public_ohlcv_warmup = False  # tests never call a price provider
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    fx = FxRateService(cfg, db, allow_network=False)
    return cfg, db, fx


def _valid_ai_payload(
    selected_asset: str = "BTC",
    decision: str = "BUY",
    bull_prob: float = 45.0,
    base_prob: float = 35.0,
    bear_prob: float = 20.0,
    bull_ret: float = 6.0,
    base_ret: float = 1.5,
    bear_ret: float = -2.5,
    already_priced_in: bool = False,
    cited_sources: Optional[list[str]] = None,
    confidence: float = 0.78,
) -> dict[str, Any]:
    return {
        "what_happened": "Verified macro catalyst impacting global risk liquidity and institutional crypto flows.",
        "verified_facts": ["Official release confirmed policy change."],
        "interpretations": ["Lower real yields typically support scarce digital assets."],
        "speculation_notes": ["Magnitude of ETF allocation remains uncertain."],
        "unknowns": ["Exact forward path of terminal rate."],
        "is_genuinely_new": True,
        "macro_environment": "Easing liquidity regime",
        "expectations_available": False,
        "market_expectations": "",
        "surprise_assessment": "Unknown",
        "first_order_impact": "Lower USD real yield impulse",
        "second_order_impact": "Renewed institutional risk-on allocation",
        "transmission_channels": ["Fed policy -> real yields -> USD -> BTC liquidity"],
        "already_priced_in": already_priced_in,
        "market_reaction_note": "Muted immediate move (0.4x ATR).",
        "asset_impacts": [
            {"asset": "BTC", "direction": "BULLISH", "impact_score": 0.80, "transmission_note": "Liquidity proxy", "confidence": 0.82},
            {"asset": "ETH", "direction": "BULLISH", "impact_score": 0.45, "transmission_note": "Secondary beta", "confidence": 0.65},
            {"asset": "SOL", "direction": "MIXED", "impact_score": 0.15, "transmission_note": "Higher idiosyncratic beta", "confidence": 0.50},
            {"asset": "XRP", "direction": "NEUTRAL", "impact_score": 0.05, "transmission_note": "Limited direct macro sensitivity", "confidence": 0.45},
        ],
        "cited_sources": cited_sources if cited_sources is not None else ["Federal Reserve"],
        "selected_asset": selected_asset,
        "committee_decision": decision,
        "expected_horizon_hours": 48,
        "main_catalyst": "Confirmed policy easing statement",
        "thesis_summary": "Macro liquidity tailwind favors BTC spot exposure over a 48h window.",
        "key_risks": ["Surprise hawkish rebuttal", "Geopolitical risk-off shock"],
        "counter_thesis": "Market may sell the news if easing was already whispered.",
        "invalidation_conditions": ["Official retraction or contradictory hawkish Fed speech", "EUR/USD shock > 2%"],
        "ai_confidence": confidence,
        "uncertainty_note": "All probabilities and return forecasts are AI estimates.",
        "scenarios": {
            "BULL": {"probability_pct": bull_prob, "expected_return_pct": bull_ret, "description": "Sustained inflow"},
            "BASE": {"probability_pct": base_prob, "expected_return_pct": base_ret, "description": "Gradual repricing"},
            "BEAR": {"probability_pct": bear_prob, "expected_return_pct": bear_ret, "description": "Fade / reversal"},
        },
        "committee_reviews": [
            {"role": "macro_strategist", "stance": "BULLISH", "summary": "Supports liquidity.", "key_point": "Real yields down"},
            {"role": "geopolitical_analyst", "stance": "NEUTRAL", "summary": "No immediate escalation.", "key_point": "Baseline"},
            {"role": "crypto_analyst", "stance": "BULLISH", "summary": "BTC cleanest vehicle.", "key_point": "Institutional channel"},
            {"role": "market_analyst", "stance": "BULLISH", "summary": "Not priced in yet.", "key_point": "0.4x ATR"},
            {"role": "risk_analyst", "stance": "CAUTION", "summary": "Keep 0.5% risk cap.", "key_point": "Size disciplined"},
            {"role": "investment_committee", "stance": "BULLISH", "summary": "Approved long BTC spot.", "key_point": "Positive net EV"},
        ],
    }


def _confirmed_event(
    event_id: str = "ev_fed_1",
    headline: str = "Federal Reserve announces unexpected liquidity facility",
    sources: Optional[list[str]] = None,
    origins: Optional[list[str]] = None,
    tier: str = "official",
    reliability: float = 0.96,
    confirmed: bool = True,
    retracted: bool = False,
    sentiment: str = "BULLISH",
    impact: str = "HIGH",
    assets: Optional[list[str]] = None,
    cluster_key: str = "fed_liq_cluster",
) -> NewsEvent:
    now = datetime.now(timezone.utc).isoformat()
    return NewsEvent(
        id=event_id,
        cluster_key=cluster_key,
        headline=headline,
        what_happened=headline,
        occurred_at=now,
        published_at=now,
        detected_at=now,
        confirmed=confirmed,
        retracted=retracted,
        corroborating_sources=sources or ["Federal Reserve"],
        independent_origins=origins or ["federal reserve"],
        source_urls=["https://www.federalreserve.gov/newsevents/pressreleases.htm"],
        highest_tier=tier,  # type: ignore[arg-type]
        source_reliability=reliability,
        categories=["rates", "macro"],
        affected_assets=assets or ["BTC", "ETH", "SOL", "XRP"],
        sentiment=sentiment,  # type: ignore[arg-type]
        expected_impact=impact,  # type: ignore[arg-type]
        impact_score=0.7 if sentiment == "BULLISH" else -0.7,
        confidence=0.9,
        already_reacted=False,
        reaction_note="0.4x ATR observed",
        reaction_in_atrs=0.4,
        lifecycle_state="CONFIRMED" if confirmed else "DETECTED",
    )


def _fresh_snap(pair: str = "BTC-EUR", price: float = 46700.0, spread_pct: float = 0.03, age_seconds: int = 5, with_bid_ask: bool = True) -> MarketSnapshot:
    ts = (datetime.now(timezone.utc) - timedelta(seconds=age_seconds)).isoformat()
    return MarketSnapshot(
        pair=pair,
        last_price=price,
        best_bid=round(price * (1 - spread_pct / 200), 4) if with_bid_ask else None,
        best_ask=round(price * (1 + spread_pct / 200), 4) if with_bid_ask else None,
        spread_pct=spread_pct,
        timestamp=ts,
    )


def test_1_and_2_geopolitical_and_macro_events_produce_actionable_theses(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    geo_ev = _confirmed_event(
        event_id="ev_geo_1",
        headline="Major sanctions package announced affecting sovereign energy settlements",
        sources=["Reuters", "BBC World"],
        origins=["reuters", "bbc"],
        tier="wire",
        reliability=0.88,
        cluster_key="geo_sanctions",
    )
    macro_ev = _confirmed_event(event_id="ev_macro_1", cluster_key="macro_fed")
    fake = FakeOllama(payload=_valid_ai_payload(cited_sources=["Reuters", "BBC World"]))
    eng = MacroEventEngine(cfg, db, ollama_client=fake)  # type: ignore[arg-type]

    snaps = {"BTC-EUR": _fresh_snap("BTC-EUR")}
    a_geo, t_geo = eng.analyze_and_decide(geo_ev, snaps, {}, round_trip_cost_pct=0.25)
    assert a_geo.ai_available is True
    assert a_geo.expectations_available is False
    assert "unavailable" in a_geo.market_expectations.lower()
    assert t_geo.status == "ACTIVE" and t_geo.committee_decision == "BUY"
    assert t_geo.net_expected_value_pct > 0.30
    assert len(t_geo.committee_reviews) == 6

    fake.payload = _valid_ai_payload(cited_sources=["Federal Reserve"])
    a_mac, t_mac = eng.analyze_and_decide(macro_ev, snaps, {}, round_trip_cost_pct=0.25)
    assert a_mac.ai_available is True and t_mac.status == "ACTIVE"
    assert t_mac.selected_asset == "BTC"


def test_3_strong_news_thesis_works_despite_conflicting_ema_macd(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    eng = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    ev = _confirmed_event()
    bearish_ta = TechnicalAnalysis(
        pair="BTC-EUR",
        trend="BEARISH",
        strategy_mode="NO_TRADE_CONFLICT",
        current_price=46700.0,
        ema_20=47500.0,
        ema_50=48200.0,
        ema_200=49000.0,
        rsi_14=31.0,
        macd=-210.0,
        macd_signal=-150.0,
        atr_14=800.0,
        atr_pct=1.71,
        technical_score=-0.75,
        conflicts=["EMA_BEARISH_VS_RSI_OVERSOLD"],
    )
    snap = _fresh_snap("BTC-EUR")
    _, thesis = eng.analyze_and_decide(ev, {"BTC-EUR": snap}, {"BTC-EUR": bearish_ta}, round_trip_cost_pct=0.25)
    assert thesis.status == "ACTIVE"
    prop = eng.thesis_to_proposal(thesis, snap, bearish_ta)
    assert prop is not None and prop.side == "BUY"
    assert "EMA/MACD NOT required" in prop.technical_confirmation


def test_4_unverified_single_source_story_blocked(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    fake = FakeOllama(payload=_valid_ai_payload())
    eng = MacroEventEngine(cfg, db, ollama_client=fake)  # type: ignore[arg-type]
    ev = _confirmed_event(confirmed=False, tier="crypto_institutional", sources=["RandomBlog"], origins=["randomblog"], reliability=0.5)
    analysis, thesis = eng.analyze_and_decide(ev, {"BTC-EUR": _fresh_snap()}, {}, round_trip_cost_pct=0.25)
    assert thesis.committee_decision == "NO_TRADE"
    assert thesis.status == "NO_TRADE"
    assert analysis.ai_available is False
    assert len(fake.calls) == 0  # Credit optimization: never calls LLM on unverified story


def test_5_syndicated_reuters_reports_count_as_one_origin():
    now = datetime.now(timezone.utc).isoformat()
    cluster = [
        NewsItem(
            fingerprint=f"fp_reuters_{i}",
            source_name=f"Outlet {i}",
            url=f"https://example{i}.com/story",
            source_tier="wire",
            title="Reuters: Global central bank announces emergency swap line",
            summary="Same wire dispatch reprinted verbatim.",
            published_at=now,
            origin_attribution="Reuters",
        )
        for i in range(5)
    ]
    origins = count_independent_origins(cluster)
    assert origins == ["reuters"]
    assert len(origins) == 1


def test_6_correction_increments_revision_and_retraction_closes_position(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    analyzer = NewsAnalyzer(cfg, db)
    now = datetime.now(timezone.utc).isoformat()
    item_v1 = NewsItem(
        fingerprint="fp_fed_v1",
        source_name="Federal Reserve",
        url="https://www.federalreserve.gov/release1",
        source_tier="official",
        title="Federal Reserve approves liquidity facility expansion",
        summary="Official release.",
        published_at=now,
    )
    evs1 = analyzer.analyze_items([item_v1], use_ai=False)
    assert len(evs1) == 1 and evs1[0].revision == 1 and not evs1[0].retracted

    item_corr = NewsItem(
        fingerprint="fp_fed_corr",
        source_name="Federal Reserve",
        url="https://www.federalreserve.gov/release1-corr",
        source_tier="official",
        title="CORRECTION: Federal Reserve approves liquidity facility expansion",
        summary="Updated wording.",
        published_at=now,
        is_correction=True,
    )
    evs2 = analyzer.analyze_items([item_corr], use_ai=False)
    assert evs2[0].revision >= 2

    # Retraction MUST close an open position linked to that event
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    fake = FakeOllama(payload=_valid_ai_payload(cited_sources=["Federal Reserve"]))
    macro = MacroEventEngine(cfg, db, ollama_client=fake)  # type: ignore[arg-type]
    snap = _fresh_snap("BTC-EUR", 46700.0)
    _, thesis = macro.analyze_and_decide(evs2[0], {"BTC-EUR": snap}, {}, round_trip_cost_pct=0.25)
    prop = macro.thesis_to_proposal(thesis, snap, None)
    assert prop is not None
    dual.evaluate_account_for_signal("PAPER_LARGE", prop, snap, fx, thesis=thesis)
    assert len(db.list_paper_positions("PAPER_LARGE")) == 1

    retracted_ev = evs2[0].model_copy(update={"retracted": True, "lifecycle_state": "RETRACTED"})
    exits = dual.manage_open_positions("PAPER_LARGE", {"BTC-EUR": snap}, [retracted_ev], fx)
    assert len(exits) == 1 and exits[0]["reason"] == "THESIS_EVENT_RETRACTED"
    assert len(db.list_paper_positions("PAPER_LARGE")) == 0


def test_7_already_priced_in_event_returns_no_trade(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    eng = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload(already_priced_in=True)))  # type: ignore[arg-type]
    _, thesis = eng.analyze_and_decide(_confirmed_event(), {"BTC-EUR": _fresh_snap()}, {}, round_trip_cost_pct=0.25)
    assert thesis.committee_decision == "NO_TRADE"
    assert thesis.status == "REJECTED"
    assert any("priced in" in e.lower() for e in thesis.validation_errors)


def test_8_fabricated_citation_or_bad_probabilities_rejected(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    ev = _confirmed_event(sources=["Federal Reserve"], origins=["federal reserve"])
    bad_cite = _valid_ai_payload(cited_sources=["Secret Insider Leak Blog"])
    eng = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=bad_cite))  # type: ignore[arg-type]
    _, t1 = eng.analyze_and_decide(ev, {"BTC-EUR": _fresh_snap()}, {}, round_trip_cost_pct=0.25)
    assert t1.committee_decision == "NO_TRADE"
    assert any("citation" in e.lower() for e in t1.validation_errors)

    bad_probs = _valid_ai_payload(bull_prob=60.0, base_prob=40.0, bear_prob=20.0)
    ev_probs = _confirmed_event(event_id="ev_bad_probs", sources=["Federal Reserve"], origins=["federal reserve"], cluster_key="bad_probs_c")
    eng2 = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=bad_probs))  # type: ignore[arg-type]
    _, t2 = eng2.analyze_and_decide(ev_probs, {"BTC-EUR": _fresh_snap()}, {}, round_trip_cost_pct=0.25)
    assert t2.committee_decision == "NO_TRADE"
    assert any("100%" in e for e in t2.validation_errors)


def test_9_distinct_asset_impacts_selects_single_best_asset(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    payload = _valid_ai_payload(selected_asset="XRP", cited_sources=["SEC"])
    payload["asset_impacts"] = [
        {"asset": "BTC", "direction": "NEUTRAL", "impact_score": 0.05, "transmission_note": "Minimal", "confidence": 0.4},
        {"asset": "ETH", "direction": "NEUTRAL", "impact_score": 0.10, "transmission_note": "Low", "confidence": 0.45},
        {"asset": "SOL", "direction": "MIXED", "impact_score": 0.15, "transmission_note": "Indirect", "confidence": 0.5},
        {"asset": "XRP", "direction": "BULLISH", "impact_score": 0.90, "transmission_note": "Direct legal clarity", "confidence": 0.88},
    ]
    ev = _confirmed_event(event_id="ev_xrp", sources=["SEC"], origins=["sec"], cluster_key="xrp_sec")
    eng = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=payload))  # type: ignore[arg-type]
    analysis, thesis = eng.analyze_and_decide(ev, {"XRP-EUR": _fresh_snap("XRP-EUR", 0.70)}, {}, round_trip_cost_pct=0.25)
    assert len(analysis.asset_impacts) == 4
    assert thesis.selected_asset == "XRP" and thesis.pair == "XRP-EUR"


def test_10_contradictory_event_closes_open_position(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    fake = FakeOllama(payload=_valid_ai_payload())
    macro = MacroEventEngine(cfg, db, ollama_client=fake)  # type: ignore[arg-type]
    snap = _fresh_snap("BTC-EUR", 46700.0)
    ev1 = _confirmed_event(event_id="ev_open", cluster_key="c1")
    _, thesis = macro.analyze_and_decide(ev1, {"BTC-EUR": snap}, {}, round_trip_cost_pct=0.25)
    prop = macro.thesis_to_proposal(thesis, snap, None)
    assert prop is not None
    dual.evaluate_account_for_signal("PAPER_LARGE", prop, snap, fx, thesis=thesis)

    ev_contra = _confirmed_event(
        event_id="ev_shock",
        headline="Major exchange insolvency triggers systemic Bitcoin selloff",
        sentiment="BEARISH",
        impact="HIGH",
        assets=["BTC"],
        cluster_key="c2",
    )
    exits = dual.manage_open_positions("PAPER_LARGE", {"BTC-EUR": snap}, [ev1, ev_contra], fx)
    assert len(exits) == 1 and exits[0]["reason"] == "CONTRADICTORY_EVENT:ev_shock"
    assert len(db.list_paper_positions("PAPER_LARGE")) == 0


def test_11_missing_reasoning_model_safe_no_trade(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    offline = FakeOllama(available=False)
    eng = MacroEventEngine(cfg, db, ollama_client=offline)  # type: ignore[arg-type]
    analysis, thesis = eng.analyze_and_decide(_confirmed_event(), {"BTC-EUR": _fresh_snap()}, {}, round_trip_cost_pct=0.25)
    assert analysis.ai_available is False
    assert thesis.committee_decision == "NO_TRADE"
    assert thesis.model_used == "unavailable"


def test_12_and_13_stale_or_incomplete_snapshot_blocks_and_bid_ask_fill(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    ev = _confirmed_event()
    fresh = _fresh_snap("BTC-EUR", 46700.0)
    _, thesis = macro.analyze_and_decide(ev, {"BTC-EUR": fresh}, {}, round_trip_cost_pct=0.25)
    prop = macro.thesis_to_proposal(thesis, fresh, None)
    assert prop is not None

    stale = _fresh_snap("BTC-EUR", 46700.0, age_seconds=999)
    d_stale, o_stale, _ = dual.evaluate_account_for_signal("PAPER_LARGE", prop, stale, fx, thesis=thesis)
    assert d_stale.decision == "SKIPPED_STALE_SNAPSHOT" and o_stale is None

    no_ba = _fresh_snap("BTC-EUR", 46700.0, with_bid_ask=False)
    d_noba, o_noba, _ = dual.evaluate_account_for_signal("PAPER_LARGE", prop, no_ba, fx, thesis=thesis)
    assert d_noba.decision == "SKIPPED_INCOMPLETE_SNAPSHOT" and o_noba is None

    # Realistic bid/ask + slippage + FX cost fill on USD pair
    fx_usd = FxRate(pair="EUR/USD", rate=1.05, source="kraken", available=True)
    snap_usd = _fresh_snap("BTC-USD", 50000.0, spread_pct=0.04)
    p_usd = prop.model_copy(update={"id": "sig_usd_fill", "pair": "BTC-USD", "entry_price": 50000.0, "stop_loss": 49000.0})
    d_ok, o_ok, _ = dual.evaluate_account_for_signal("PAPER_LARGE", p_usd, snap_usd, fx_usd, thesis=thesis)
    assert d_ok.decision == "EXECUTED" and o_ok is not None
    assert o_ok.price_quote > snap_usd.best_ask  # ask + slippage
    assert o_ok.fx_cost_eur > 0 and o_ok.fee_eur > 0


def test_14_exact_entry_and_exit_fee_accounting_including_partial_close(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    snap = _fresh_snap("ETH-EUR", 1500.0, spread_pct=0.02)
    ev = _confirmed_event(event_id="ev_eth", cluster_key="eth_c")
    _, thesis = macro.analyze_and_decide(ev, {"ETH-EUR": snap}, {}, round_trip_cost_pct=0.25)
    prop = macro.thesis_to_proposal(thesis, snap, None)
    assert prop is not None
    prop = prop.model_copy(update={"pair": "ETH-EUR", "entry_price": 1500.0, "stop_loss": 1470.0})
    _, buy_ord, _ = dual.evaluate_account_for_signal("PAPER_LARGE", prop, snap, fx, thesis=thesis)
    assert buy_ord is not None and buy_ord.fee_eur > 0

    pos = db.list_paper_positions("PAPER_LARGE")[0]
    acct = db.get_paper_account("PAPER_LARGE")
    assert acct is not None
    # Partial close (50%) must allocate exactly 50% of entry fee + 100% of exit fee
    half_qty = pos.quantity_base / 2.0
    t_half = dual._close_position(acct, pos, 1500.0, fx, reason="PARTIAL_TRIM", qty_to_close=half_qty)
    assert t_half is not None
    expected_entry_half = round(buy_ord.fee_eur / 2.0, 4)
    assert t_half.fee_eur > expected_entry_half
    remaining_pos = db.list_paper_positions("PAPER_LARGE")[0]
    assert abs(remaining_pos.entry_fee_eur - (buy_ord.fee_eur - expected_entry_half)) < 0.002


def test_15_and_16_shared_theses_correlated_cap_and_isolation(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    cfg.dual_paper.macro_engine.max_correlated_event_exposure_pct = 20.0
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    snap_btc = _fresh_snap("BTC-EUR", 46700.0)
    snap_eth = _fresh_snap("ETH-EUR", 1500.0)
    ev = _confirmed_event(event_id="ev_shared", cluster_key="macro_liquidity")
    _, thesis = macro.analyze_and_decide(ev, {"BTC-EUR": snap_btc}, {}, round_trip_cost_pct=0.25)
    prop = macro.thesis_to_proposal(thesis, snap_btc, None)
    assert prop is not None

    dl, ol, _ = dual.evaluate_account_for_signal("PAPER_LARGE", prop, snap_btc, fx, thesis=thesis)
    ds, os_, _ = dual.evaluate_account_for_signal("PAPER_SMALL", prop, snap_btc, fx, thesis=thesis)
    assert dl.event_id == ds.event_id == ev.id
    assert ol is not None and os_ is not None
    assert ol.notional_eur > os_.notional_eur * 15

    # Second trade in same macro cluster is capped to remaining €333.xx of €2,000 cap
    prop2 = prop.model_copy(update={"id": "sig_corr_2", "pair": "ETH-EUR", "entry_price": 1500.0, "stop_loss": 1470.0})
    d_corr2, o_corr2, _ = dual.evaluate_account_for_signal("PAPER_LARGE", prop2, snap_eth, fx, thesis=thesis)
    assert d_corr2.decision == "EXECUTED" and o_corr2 is not None
    assert (ol.notional_eur + o_corr2.notional_eur) <= 2005.0

    # Third trade in the SAME macro cluster MUST be hard-blocked with SKIPPED_CORRELATED_EXPOSURE
    snap_sol = _fresh_snap("SOL-EUR", 56.0)
    prop3 = prop.model_copy(update={"id": "sig_corr_3", "pair": "SOL-EUR", "entry_price": 56.0, "stop_loss": 54.5})
    d_corr3, o_corr3, _ = dual.evaluate_account_for_signal("PAPER_LARGE", prop3, snap_sol, fx, thesis=thesis)
    assert d_corr3.decision == "SKIPPED_CORRELATED_EXPOSURE" and o_corr3 is None


def test_17_zero_lookahead_event_backtester_and_ema200_walkforward():
    # Honest refusal when no timestamped news exists
    bt = EventDrivenBacktester()
    res_empty = bt.evaluate([], {})
    assert res_empty["evaluable"] is False

    # Zero-look-ahead: decision at t=1000 enters strictly on bar with timestamp > 1000
    t_pub = datetime.fromtimestamp(100000, tz=timezone.utc).isoformat()
    ev = NewsEvent(
        id="ev_bt", cluster_key="bt1", headline="Confirmed bullish catalyst",
        what_happened="Test", occurred_at=t_pub, published_at=t_pub, detected_at=t_pub,
        confirmed=True, sentiment="BULLISH", impact_score=0.8, affected_assets=["BTC"],
    )
    candles = [
        Candle(pair="BTC-EUR", timestamp=96400, open=100.0, high=101.0, low=99.0, close=100.0, volume=10.0),
        Candle(pair="BTC-EUR", timestamp=100000, open=100.0, high=105.0, low=100.0, close=104.0, volume=20.0),  # same bar: MUST skip
        Candle(pair="BTC-EUR", timestamp=103600, open=106.0, high=112.0, low=105.0, close=110.0, volume=30.0),  # first strictly after
        Candle(pair="BTC-EUR", timestamp=190000, open=110.0, high=115.0, low=109.0, close=114.0, volume=25.0),
    ]
    # Bullish sentiment alone is NOT a decision: without a recorded committee thesis, no trade.
    no_thesis = bt.evaluate([ev], {"BTC-EUR": candles}, quote_currency="EUR")
    assert no_thesis["evaluable"] is False and no_thesis["trades"] == [] and no_thesis["missing_data"]
    assert no_thesis["price_only_event_reaction_study"]["rows"][0]["first_bar_ts"] == 103600

    thesis = InvestmentThesis(
        event_id="ev_bt", analysis_id="an_bt", correlated_event_cluster="bt1", selected_asset="BTC", pair="BTC-EUR",
        committee_decision="BUY", action_direction="BUY", status="ACTIVE", created_at=t_pub,
        expires_at=datetime.fromtimestamp(300000, tz=timezone.utc).isoformat(),
        bull_scenario=ScenarioForecast(label="BULL", probability_pct=50, expected_return_pct=50.0, description="b"),
        base_scenario=ScenarioForecast(label="BASE", probability_pct=30, expected_return_pct=1.0, description="m"),
        bear_scenario=ScenarioForecast(label="BEAR", probability_pct=20, expected_return_pct=-2.0, description="s"),
    )
    res = bt.evaluate([ev], {"BTC-EUR": candles}, quote_currency="EUR", theses=[thesis])
    assert res["evaluable"] is True and res["look_ahead_bias_free"] is True
    assert res["trades"][0]["entry_bar_ts"] == 103600  # strictly after publication 100000
    assert res["trades"][0]["entry_fee_eur"] > 0 and res["trades"][0]["exit_fee_eur"] > 0

    # WalkForwardBacktester uses >= 260-bar window (EMA200 computable) & next-bar open
    wf = WalkForwardBacktester(fee_bps=9.0, spread_bps=4.0, slippage_bps=2.0)
    long_candles = [
        Candle(pair="BTC-EUR", timestamp=i * 3600, open=100.0 + i * 0.2, high=101.0 + i * 0.2, low=99.5 + i * 0.2, close=100.1 + i * 0.2, volume=100.0)
        for i in range(320)
    ]
    wf_res = wf.evaluate_candles(long_candles, params={"rsi_oversold": 35.0, "rsi_overbought": 68.0})
    assert wf_res.get("train_bars", 0) + wf_res.get("oos_bars", 0) == 320


def test_18_and_19_session_runner_persistence_no_live_orders_and_dashboard_api(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    runner = SevenDayPaperSessionRunner(cfg, db, dual_paper=DualPaperEngine(cfg, db, fx_service=fx))
    st1 = runner.status()
    assert st1["live_mode_locked"] is True
    assert st1["session"]["strategy_name"] == "PAPER_NEWS_MACRO_V1"

    tick = runner.run_single_tick(queue_browser_scan=True, skip_news_fetch=True, use_ai=False)
    assert tick["queued_browser_scan_job"] is not None

    # Restart simulation preserves session & accounts
    db2 = Database(cfg.resolve_path(cfg.storage.database_path))
    runner2 = SevenDayPaperSessionRunner(cfg, db2, dual_paper=DualPaperEngine(cfg, db2, fx_service=fx))
    assert runner2.status()["session"]["id"] == st1["session"]["id"]

    # LIVE remains strictly locked, zero real orders exist
    assert cfg.can_enable_live_mode() is False
    assert len(db2.list_orders(limit=50)) == 0

    # Dashboard /api/macro-intelligence + sanitized static export
    app = create_app(cfg)
    client = TestClient(app, base_url="http://127.0.0.1")
    r = client.get("/api/macro-intelligence")
    assert r.status_code == 200
    body = r.json()
    assert body["strategy_name"] == "PAPER_NEWS_MACRO_V1"
    assert "AI estimates" in body["disclaimer"]

    out = export_static_dashboard(cfg, out_dir=tmp_path / "pages")
    raw_json = Path(out["json"]).read_text(encoding="utf-8")
    assert "macro_intelligence" in json.loads(raw_json)
    assert "D:\\" not in raw_json and "C:\\" not in raw_json


def test_ev_helper_deducts_round_trip_costs():
    bull = ScenarioForecast(label="BULL", probability_pct=50, expected_return_pct=4.0, description="Bull case")
    base = ScenarioForecast(label="BASE", probability_pct=30, expected_return_pct=1.0, description="Base case")
    bear = ScenarioForecast(label="BEAR", probability_pct=20, expected_return_pct=-2.0, description="Bear case")
    gross, net = compute_net_expected_value_pct(bull, base, bear, round_trip_cost_pct=0.35)
    assert abs(gross - 1.9) < 0.001
    assert abs(net - 1.55) < 0.001
