"""Several independent positions, ranked, capped by correlation, per account."""

import json

from revolut_x_trader.engine.allocator import correlated_exposure_eur, rank
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.macro_ai import MacroEventEngine
from revolut_x_trader.research.cross_asset import STATE_KEY
from tests.scan_helpers import validated_scan
from tests.test_macro_event_engine import FakeOllama, _confirmed_event, _setup, _valid_ai_payload

PRICES = {"BTC-EUR": 46700.0, "ETH-EUR": 1500.0, "SOL-EUR": 56.0, "XRP-EUR": 0.7}
UNCORRELATED = {"correlations_30d": {f"{a}|{b}": 0.1 for a in PRICES for b in PRICES if a < b}}


def _payload(asset, ev_bull):
    payload = _valid_ai_payload()
    payload["selected_asset"] = asset
    for impact in payload["asset_impacts"]:
        impact["direction"] = "BULLISH" if impact["asset"] == asset else "NEUTRAL"
    payload["scenarios"]["BULL"]["expected_return_pct"] = ev_bull
    return payload


def _engine(tmp_path, assets, cross_asset, linked_cap_pct=None):
    cfg, db, fx = _setup(tmp_path)
    if linked_cap_pct:
        cfg.dual_paper.macro_engine.max_correlated_price_exposure_pct = linked_cap_pct
    dual = DualPaperEngine(cfg, db, fx_service=fx)
    for i, (asset, bull) in enumerate(assets):
        macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_payload(asset, bull)))  # type: ignore[arg-type]
        event = _confirmed_event(event_id=f"ev_{asset}", cluster_key=f"c_{asset}", headline=f"Federal Reserve action {i} {asset}")
        db.upsert_news_event(event)
        _, thesis = macro.analyze_and_decide(event, {}, {}, round_trip_cost_pct=0.25)
        assert thesis.status == "ACTIVE", thesis.validation_errors
    db.set_state(STATE_KEY, json.dumps(cross_asset))
    job = validated_scan(cfg, db, PRICES)
    intel = {"pairs": cfg.dual_paper.pairs, "technicals": {}, "analyses": [], "theses": [], "use_ai": False, "news_events": []}
    return cfg, db, dual, dual.execute_cycle(intel, scan_job_id=job)


def _open(db, account):
    return {p.pair for p in db.list_paper_positions(account)}


def test_two_uncorrelated_opportunities_open_together_best_first(tmp_path):
    _, db, _, cycle = _engine(tmp_path, [("BTC", 6.0), ("ETH", 12.0)], UNCORRELATED)
    assert [a["pair"] for a in cycle["allocation"]] == ["ETH-EUR", "BTC-EUR"]
    assert _open(db, "PAPER_LARGE") == {"BTC-EUR", "ETH-EUR"}
    # The small account decides for itself and never borrows from the large one.
    small = db.get_paper_account("PAPER_SMALL")
    assert 0 <= small.cash_eur <= 500 and _open(db, "PAPER_SMALL") <= {"BTC-EUR", "ETH-EUR"}


def test_correlated_assets_share_one_exposure_budget(tmp_path):
    cfg, db, _, cycle = _engine(tmp_path, [("BTC", 12.0), ("ETH", 9.0), ("SOL", 7.0)], {}, linked_cap_pct=15.0)
    account = db.get_paper_account("PAPER_LARGE")
    invested = account.starting_capital_eur - account.cash_eur
    assert invested <= account.starting_capital_eur * (cfg.dual_paper.macro_engine.max_correlated_price_exposure_pct / 100.0) + 5
    decisions = [d["decision"] for d in cycle["decisions"]["PAPER_LARGE"]]
    assert "SKIPPED_CORRELATED_EXPOSURE" in decisions


def test_one_signal_per_pair_per_cycle_and_unknown_correlation_is_linked(tmp_path):
    _, db, _, _ = _engine(tmp_path, [("BTC", 6.0)], UNCORRELATED)
    positions = db.list_paper_positions("PAPER_LARGE")
    assert correlated_exposure_eur({}, "ETH-EUR", positions, 0.8) > 0
    assert correlated_exposure_eur(UNCORRELATED, "ETH-EUR", positions, 0.8) == 0
    thesis = db.list_investment_theses(limit=1)[0]
    macro = MacroEventEngine(db=db, config=_setup(tmp_path)[0])
    from tests.test_macro_event_engine import _fresh_snap

    proposal = macro.thesis_to_proposal(thesis, _fresh_snap("BTC-EUR"), None)
    other = thesis.model_copy(update={"event_id": "ev_other", "net_expected_value_pct": thesis.net_expected_value_pct / 2})
    kept, dropped = rank([(other, proposal), (thesis, proposal)])
    assert [c.thesis.event_id for c in kept] == [thesis.event_id] and "better-ranked" in dropped[0][1]
