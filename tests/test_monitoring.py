"""Every open position is assessed each cycle; exits wait for real prices instead of inventing them."""

from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.macro_ai import MacroEventEngine
from revolut_x_trader.engine.preflight import activation_blockers, preflight
from tests.scan_helpers import validated_scan
from tests.test_macro_event_engine import FakeOllama, _confirmed_event, _fresh_snap, _setup, _valid_ai_payload

PRICES = {"BTC-EUR": 46700.0, "ETH-EUR": 1500.0, "SOL-EUR": 56.0, "XRP-EUR": 0.7}
ACCOUNT = "PAPER_LARGE"


def _with_position(tmp_path, ollama=None):
    cfg, db, fx = _setup(tmp_path)
    macro = MacroEventEngine(cfg, db, ollama_client=ollama or FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    event = _confirmed_event()
    db.upsert_news_event(event)
    macro.analyze_and_decide(event, {}, {}, round_trip_cost_pct=0.25)
    job = validated_scan(cfg, db, PRICES)
    intel = {"pairs": cfg.dual_paper.pairs, "technicals": {}, "analyses": [], "theses": [], "use_ai": False, "news_events": []}
    dual.execute_cycle(intel, scan_job_id=job)
    assert db.list_paper_positions(ACCOUNT)
    return cfg, db, dual, event


def _outcomes(db):
    return [r["outcome"] for r in reversed(db.list_position_monitoring(ACCOUNT, "BTC-EUR"))]


def test_retraction_without_a_price_pends_and_fills_later_even_if_the_event_has_aged_out(tmp_path):
    _, db, dual, event = _with_position(tmp_path)
    db.upsert_news_event(event.model_copy(update={"retracted": True, "revision": 2}))
    assert dual.manage_open_positions(ACCOUNT, {"BTC-EUR": _fresh_snap(age_seconds=900)}, [], None) == []
    assert db.list_paper_positions(ACCOUNT) and _outcomes(db)[-1] == "PENDING_EXIT_DATA"

    db.upsert_news_event(event)  # the trigger is no longer visible
    exits = dual.manage_open_positions(ACCOUNT, {"BTC-EUR": _fresh_snap()}, [], None)
    assert len(exits) == 1 and "RETRACTED" in exits[0]["reason"]
    assert not db.list_paper_positions(ACCOUNT) and _outcomes(db)[-1] == "EXIT"


def test_missing_price_is_no_action_and_a_healthy_position_is_held_with_its_risk(tmp_path):
    _, db, dual, _ = _with_position(tmp_path)
    dual.manage_open_positions(ACCOUNT, {}, [], None)
    dual.manage_open_positions(ACCOUNT, {"BTC-EUR": _fresh_snap()}, [], None)
    assert _outcomes(db)[-2:] == ["NO_ACTION", "HOLD"]
    held = db.list_position_monitoring(ACCOUNT, "BTC-EUR")[0]
    assert held["risk_to_stop_eur"] > 0 and held["pnl_eur"] is not None


def test_clock_does_not_start_without_the_reasoning_model(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(available=False))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    job = validated_scan(cfg, db, PRICES)
    intel = {"pairs": cfg.dual_paper.pairs, "technicals": {}, "analyses": [], "theses": [], "use_ai": True, "news_events": []}
    assert dual.execute_cycle(intel, scan_job_id=job)["session"]["status"] == "PAUSED"
    assert any("Reasoning model" in b for b in activation_blockers(dual, require_model=True))
    report = preflight(dual)
    assert report["ready"] is False and report["live_mode_locked"] is True


def test_experiment_report_compares_accounts_and_warns_about_the_sample(tmp_path):
    _, db, dual, _ = _with_position(tmp_path)
    import json
    from pathlib import Path

    session = db.get_latest_paper_session()
    report = json.loads(Path(dual.write_experiment_report(session)).read_text(encoding="utf-8"))
    assert set(report["accounts"]) == {"PAPER_LARGE", "PAPER_SMALL"} and "no conclusion" in report["sample_warning"]


def _committee_order(db, decision):
    from revolut_x_trader.models import utc_now_iso

    thesis = db.list_investment_theses(limit=1)[0]
    order = thesis.model_copy(update={
        "id": f"ith_{decision.lower()}", "event_id": f"ev_{decision.lower()}", "committee_decision": decision,
        "action_direction": "SELL", "status": "ACTIVE", "created_at": utc_now_iso(), "expires_at": None,
    })
    db.save_investment_thesis(order)
    return order


def test_committee_exit_without_a_price_stays_pending(tmp_path):
    _, db, dual, _ = _with_position(tmp_path)
    _committee_order(db, "EXIT")
    assert dual.manage_open_positions(ACCOUNT, {}, [], None) == []
    assert _outcomes(db)[-1] == "PENDING_EXIT_DATA"
    exits = dual.manage_open_positions(ACCOUNT, {"BTC-EUR": _fresh_snap()}, [], None)
    assert len(exits) == 1 and exits[0]["reason"].startswith("COMMITTEE_EXIT")


def test_committee_reduce_is_audited(tmp_path):
    cfg, db, dual, _ = _with_position(tmp_path)
    order = _committee_order(db, "REDUCE")
    proposal = dual.macro_engine.thesis_to_proposal(order, _fresh_snap(), None)
    held = db.list_paper_positions(ACCOUNT)[0].quantity_base
    dual.evaluate_account_for_signal(ACCOUNT, proposal, _fresh_snap(), None, thesis=order)
    assert db.list_paper_positions(ACCOUNT)[0].quantity_base < held and _outcomes(db)[-1] == "REDUCE"
