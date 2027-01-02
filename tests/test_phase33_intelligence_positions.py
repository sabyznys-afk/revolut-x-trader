"""News integrity, committee gates, exits, dual-account independence and historical honesty."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from revolut_x_trader.dashboard.app import create_app
from revolut_x_trader.dashboard.exporter import export_static_dashboard
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.macro_ai import MacroEventEngine
from revolut_x_trader.evaluation.event_backtester import EventDrivenBacktester
from revolut_x_trader.models import Candle, InvestmentThesis, NewsItem, ScenarioForecast
from revolut_x_trader.news.analyzer import NewsAnalyzer, _detect_assets
from revolut_x_trader.news.collector import parse_feed_xml
from revolut_x_trader.news.sources import NEWS_SOURCES
from tests.test_macro_event_engine import (
    FakeOllama,
    _confirmed_event,
    _fresh_snap,
    _setup,
    _valid_ai_payload,
)


def test_keywords_match_whole_words_and_never_default_to_btc():
    assert _detect_assets("A method to resolve the warning") == []
    assert _detect_assets("Ether and Solana rally") == ["ETH", "SOL"]


@pytest.mark.parametrize("pub", ["", "not a date", "Fri, 01 Jan 2100 00:00:00 GMT"], ids=["missing", "garbage", "future"])
def test_unreliable_publication_times_are_flagged(pub):
    xml = f"<rss><channel><item><title>Policy note</title><link>https://example.org/a</link><pubDate>{pub}</pubDate></item></channel></rss>"
    assert parse_feed_xml(xml, NEWS_SOURCES[0])[0].timestamp_estimated


def test_distinct_stories_with_a_shared_prefix_get_distinct_events(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    events = NewsAnalyzer(cfg, db).analyze_items(
        [_item("Alphabet antitrust ruling appealed", "p1"), _item("Alphabet antitrust windfall disclosed", "p2")],
        use_ai=False,
    )
    assert len({e.id for e in events}) == 2


def _item(title, fingerprint, retraction=False):
    now = datetime.now(timezone.utc).isoformat()
    return NewsItem(
        fingerprint=fingerprint, source_name="SEC", source_tier="official", reliability_weight=0.95,
        title=title, summary=title, url=f"https://www.sec.gov/{fingerprint}", published_at=now,
        is_retraction=retraction,
    )


def test_retraction_updates_the_original_event_and_reprints_cannot_revive_it(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    analyzer = NewsAnalyzer(cfg, db)
    title = "SEC approves spot Ethereum staking products for listing"
    original = analyzer.analyze_items([_item(title, "a")], use_ai=False)[0]
    retracted = analyzer.analyze_items([_item("Retraction: " + title, "b", retraction=True)], use_ai=False)[0]
    assert retracted.id == original.id and retracted.retracted and retracted.revision == original.revision + 1
    again = analyzer.analyze_items([_item("Retraction: " + title, "b", retraction=True)], use_ai=False)[0]
    assert again.revision == retracted.revision  # an already-known retraction is not a new revision
    revived = analyzer.analyze_items([_item(title, "a")], use_ai=False)[0]
    assert revived.retracted


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(counter_thesis=""),
        lambda p: p.update(invalidation_conditions=[]),
        lambda p: p.update(committee_reviews=p["committee_reviews"][:3]),
        lambda p: p.update(asset_impacts=p["asset_impacts"][:1]),
        lambda p: p.update(selected_asset="SOL"),  # SOL is assessed MIXED, not BULLISH
        lambda p: p.update(cited_sources=[]),
        lambda p: p["scenarios"]["BULL"].update(probability_pct=float("nan")),
        lambda p: p["scenarios"]["BEAR"].update(expected_return_pct=9.0),
    ],
    ids=["no_counter", "no_invalidation", "missing_roles", "one_asset", "not_bullish", "no_citation", "nan", "unordered"],
)
def test_incomplete_or_malformed_committee_output_is_no_trade(tmp_path, mutate):
    cfg, db, _ = _setup(tmp_path)
    payload = _valid_ai_payload()
    mutate(payload)
    engine = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=payload))  # type: ignore[arg-type]
    _, thesis = engine.analyze_and_decide(_confirmed_event(), {}, {}, round_trip_cost_pct=0.25)
    assert thesis.committee_decision == "NO_TRADE"


def test_object_keyed_model_output_is_accepted(tmp_path):
    """The schema sent to Ollama returns impacts and reviews keyed by asset and role."""
    cfg, db, _ = _setup(tmp_path)
    payload = _valid_ai_payload()
    payload["asset_impacts"] = {r.pop("asset"): r for r in payload["asset_impacts"]}
    payload["committee_reviews"] = {r.pop("role"): r for r in payload["committee_reviews"]}
    engine = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=payload))  # type: ignore[arg-type]
    _, thesis = engine.analyze_and_decide(_confirmed_event(), {}, {}, round_trip_cost_pct=0.25)
    assert thesis.committee_decision == "BUY" and len(thesis.committee_reviews) == 6


def test_market_data_feeds_do_not_become_events(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    item = _item("1.0585 USD = 1 EUR ECB Reference rate", "fx").model_copy(update={"source_name": "ECB FX Reference"})
    assert NewsAnalyzer(cfg, db).analyze_items([item], use_ai=False) == []


def _open_position(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    cfg.market.allow_public_ohlcv_warmup = False
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    event = _confirmed_event()
    db.upsert_news_event(event)
    snap = _fresh_snap("BTC-EUR", 46700.0)
    _, thesis = macro.analyze_and_decide(event, {"BTC-EUR": snap}, {}, round_trip_cost_pct=0.25)
    prop = macro.thesis_to_proposal(thesis, snap, None)
    decisions = {a: dual.evaluate_account_for_signal(a, prop, snap, fx, thesis=thesis)[0] for a in ("PAPER_LARGE", "PAPER_SMALL")}
    assert {d.decision for d in decisions.values()} == {"EXECUTED"}
    return dual, db, fx, event


@pytest.mark.parametrize("price,reason", [(40000.0, "STOP_LOSS_HIT"), (60000.0, "TAKE_PROFIT_HIT")])
def test_stop_and_target_exit_on_fresh_prices_only(tmp_path, price, reason):
    dual, db, fx, event = _open_position(tmp_path)
    stale = _fresh_snap("BTC-EUR", price, age_seconds=900)
    assert dual.manage_open_positions("PAPER_LARGE", {"BTC-EUR": stale}, [event], fx) == []
    exits = dual.manage_open_positions("PAPER_LARGE", {"BTC-EUR": _fresh_snap("BTC-EUR", price)}, [event], fx)
    assert [e["reason"] for e in exits] == [reason]
    assert abs(dual.get_account_summary("PAPER_LARGE")["reconciliation_residual_eur"]) < 0.01
    # the other account is untouched by this account's exit
    assert len(db.list_paper_positions("PAPER_SMALL")) == 1


def test_expired_horizon_closes_position(tmp_path):
    dual, db, fx, event = _open_position(tmp_path)
    pos = db.list_paper_positions("PAPER_LARGE")[0]
    pos.thesis_expires_at = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    db.upsert_paper_position(pos)
    exits = dual.manage_open_positions("PAPER_LARGE", {"BTC-EUR": _fresh_snap()}, [event], fx)
    assert [e["reason"] for e in exits] == ["THESIS_HORIZON_EXPIRED"]


def test_small_account_records_why_it_skips_and_is_not_funded_by_the_large_one(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    cfg.dual_paper.execution_rules.min_order_eur = 110.0  # above the €500 account's 20% cap
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    snap = _fresh_snap()
    _, thesis = macro.analyze_and_decide(_confirmed_event(), {"BTC-EUR": snap}, {}, round_trip_cost_pct=0.25)
    prop = macro.thesis_to_proposal(thesis, snap, None)
    large, order_large, _ = dual.evaluate_account_for_signal("PAPER_LARGE", prop, snap, fx, thesis=thesis)
    small, order_small, _ = dual.evaluate_account_for_signal("PAPER_SMALL", prop, snap, fx, thesis=thesis)
    assert large.decision == "EXECUTED" and order_large is not None
    assert order_small is None and small.decision == "SKIPPED_INSUFFICIENT_CAPITAL" and small.reason
    assert db.get_paper_account("PAPER_SMALL").cash_eur == 500.0


def test_dashboard_view_shows_reasoning_and_the_export_leaks_no_local_paths(tmp_path):
    dual, db, _, _ = _open_position(tmp_path)
    cfg = dual.config
    client = TestClient(create_app(cfg), base_url="http://127.0.0.1")
    view = client.get("/api/intelligence-view").json()
    entry = view["journal"][0]
    assert entry["asset_comparison"] and entry["counter_thesis"] and len(entry["scenarios"]) == 3
    assert entry["outcome"]["verdict"] == "Not yet evaluable"
    assert view["portfolios"]["PAPER_SMALL"]["positions"] and view["runner"]["runner_state"] != "RUNNING"
    assert client.get("/intel.js").status_code == 200

    signed_in = _fresh_snap().model_copy(update={"available_quote_balance": 98765.43, "authenticated": True})
    db.save_market_snapshot(signed_in)
    out = export_static_dashboard(cfg, out_dir=tmp_path / "pages")
    raw = Path(out["json"]).read_text(encoding="utf-8")
    assert "intelligence_view" in raw and str(tmp_path) not in raw
    assert "script_path" not in raw and "inbox" not in raw
    assert "98765.43" not in raw and "available_quote_balance" not in raw
    assert (tmp_path / "pages" / "intel.js").exists()


def _thesis(event_id, asset, created, **overrides):
    values = dict(
        event_id=event_id, analysis_id=f"an_{event_id}", correlated_event_cluster=event_id,
        selected_asset=asset, pair=f"{asset}-EUR", committee_decision="BUY", action_direction="BUY",
        status="ACTIVE", created_at=created, expires_at=created,
        bull_scenario=ScenarioForecast(label="BULL", probability_pct=50, expected_return_pct=30.0, description="b"),
        base_scenario=ScenarioForecast(label="BASE", probability_pct=30, expected_return_pct=1.0, description="m"),
        bear_scenario=ScenarioForecast(label="BEAR", probability_pct=20, expected_return_pct=-2.0, description="s"),
    )
    values.update(overrides)
    return InvestmentThesis(**values)


def _iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _bars(pair, price):
    return [
        Candle(pair=pair, timestamp=3600 * i, open=price, high=price * 1.002, low=price * 0.998, close=price, volume=1.0)
        for i in range(1, 100)
    ]


def _events(*ids, at=36_000, assets=("BTC", "ETH")):
    return [
        _confirmed_event(event_id=i, cluster_key=i, assets=list(assets)).model_copy(
            update={"published_at": _iso(at), "occurred_at": _iso(at)}
        )
        for i in ids
    ]


def test_replay_uses_the_thesis_asset_and_blocks_overlapping_duplicates():
    candles = {"BTC-EUR": _bars("BTC-EUR", 100.0), "ETH-EUR": _bars("ETH-EUR", 10.0)}
    events = _events("e1", "e2")
    theses = [_thesis("e1", "ETH", _iso(36_100)), _thesis("e2", "ETH", _iso(36_200))]
    res = EventDrivenBacktester().evaluate(events, candles, theses=theses)
    assert [t["pair"] for t in res["trades"]] == ["ETH-EUR"]  # not the first affected asset
    assert res["skipped"][0]["reason"] == "Position already open in this asset."
    assert res["trades"][0]["entry_bar_ts"] > res["trades"][0]["decision_ts"]
    assert res["total_fees_eur"] > 0 and res["sharpe_per_trade"] is None and res["sample_warning"]


def test_replay_refuses_hindsight_theses_and_missing_fx():
    candles = {"BTC-EUR": _bars("BTC-EUR", 100.0), "BTC-USD": _bars("BTC-USD", 110.0)}
    events = _events("e1")
    late = EventDrivenBacktester().evaluate(events, candles, theses=[_thesis("e1", "BTC", _iso(36_000 + 8 * 3600))])
    assert late["evaluable"] is False and "hindsight" in late["skipped"][0]["reason"]

    theses = [_thesis("e1", "BTC", _iso(36_100), pair="BTC-USD")]
    no_fx = EventDrivenBacktester().evaluate(events, candles, quote_currency="USD", theses=theses)
    assert no_fx["evaluable"] is False and any("EUR/USD" in m for m in no_fx["missing_data"])
    with_fx = EventDrivenBacktester().evaluate(
        events, candles, quote_currency="USD", theses=theses, eur_usd_by_day={_iso(36_000 + i * 86400)[:10]: 1.1 for i in range(6)}
    )
    assert with_fx["evaluable"] and with_fx["total_fx_cost_eur"] > 0


def test_replay_reports_benchmark_and_chronological_hold_out():
    from revolut_x_trader.evaluation.event_backtester import EventDrivenBacktester, _correlation_before
    from revolut_x_trader.models import Candle

    bars = [Candle(pair="BTC-EUR", timestamp=3600 * i, open=100 + i % 5, high=106, low=99, close=100 + i % 5) for i in range(200)]
    bench = EventDrivenBacktester()._benchmark(bars, 3600 * 10)
    assert bench["available"] and bench["max_drawdown_pct"] > 0
    assert EventDrivenBacktester()._benchmark(bars, 3600 * 500)["available"] is False
    assert _correlation_before(bars, bars, 3600 * 150) > 0.99
    assert _correlation_before(bars, bars, 3600 * 20) is None  # too little history before the decision
    trades = [{"entry_bar_ts": i, "net_pnl_eur": 10.0 if i < 7 else -10.0} for i in range(10)]
    split = EventDrivenBacktester._split(trades)
    assert split["in_sample"]["net_pnl_eur"] == 70 and split["out_of_sample"]["net_pnl_eur"] == -30
    assert split["sufficient"] is False
