"""Regressions for the Phase 4 review findings: cycle scan proof and recorded consensus."""

from datetime import datetime, timedelta, timezone

import pytest

from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.engine.macro_ai import MacroEventEngine
from revolut_x_trader.engine.session_runner import SevenDayPaperSessionRunner
from revolut_x_trader.market.scan_proof import verify_scan
from revolut_x_trader.models import MarketExpectationObservation, utc_now_iso
from revolut_x_trader.research.expectations import ExpectationStore
from tests.scan_helpers import validated_scan
from tests.test_macro_event_engine import FakeOllama, _confirmed_event, _fresh_snap, _setup, _valid_ai_payload

PRICES = {"BTC-EUR": 46700.0, "ETH-EUR": 1500.0, "SOL-EUR": 56.0, "XRP-EUR": 0.7}


def _ready(tmp_path):
    cfg, db, fx = _setup(tmp_path)
    macro = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    dual = DualPaperEngine(cfg, db, fx_service=fx, macro_engine=macro)
    event = _confirmed_event()
    db.upsert_news_event(event)
    return cfg, db, macro, dual, event


def _intel(cfg):
    return {"pairs": cfg.dual_paper.pairs, "technicals": {}, "analyses": [], "theses": [], "use_ai": False, "news_events": []}


def _buys(db):
    return [o for a in ("PAPER_LARGE", "PAPER_SMALL") for o in db.list_paper_orders(a) if o.side == "BUY"]


@pytest.mark.parametrize("scan", ["none", "failed", "unknown_id"])
def test_active_session_never_enters_on_cached_prices_without_this_cycles_scan(tmp_path, scan):
    cfg, db, macro, dual, event = _ready(tmp_path)
    validated_scan(cfg, db, PRICES)  # an earlier cycle's perfectly fresh prices remain cached
    dual.activate_session()
    macro.analyze_and_decide(event, {"BTC-EUR": _fresh_snap()}, {}, round_trip_cost_pct=0.25)
    job_id = None
    if scan == "unknown_id":
        job_id = "bjob_nope"
    elif scan == "failed":
        job = SevenDayPaperSessionRunner(cfg, db, dual_paper=dual).browser.queue_multi_pair_scan(cfg.dual_paper.pairs)
        db.transition_browser_job(job.id, ("PENDING", "EXPORTED"), "FAILED")
        job_id = job.id
    cycle = dual.execute_cycle(_intel(cfg), scan_job_id=job_id)
    assert cycle["scan"]["ok"] is False and cycle["shared_signals_count"] == 0
    assert _buys(db) == []
    assert cycle["decisions"]["PAPER_SMALL"][0]["decision"] == "WAITING_FOR_BROWSER_WORKER"


def test_the_same_thesis_is_entered_once_the_cycle_has_a_validated_scan(tmp_path):
    cfg, db, macro, dual, event = _ready(tmp_path)
    macro.analyze_and_decide(event, {"BTC-EUR": _fresh_snap()}, {}, round_trip_cost_pct=0.25)
    job_id = validated_scan(cfg, db, PRICES)
    cycle = dual.execute_cycle(_intel(cfg), scan_job_id=job_id)
    assert cycle["scan"]["ok"] is True and len(_buys(db)) == 2


def test_scan_proof_rejects_missing_pairs_wrong_type_and_old_observations(tmp_path):
    cfg, db, _, dual, _ = _ready(tmp_path)
    job_id = validated_scan(cfg, db, PRICES)
    assert verify_scan(db, job_id, cfg.dual_paper.pairs, 120).ok
    assert "not requested" in " ".join(verify_scan(db, job_id, [*cfg.dual_paper.pairs, "ADA-EUR"], 120).failures)
    assert not verify_scan(db, job_id, cfg.dual_paper.pairs, -1).ok  # older than the age limit
    health = SevenDayPaperSessionRunner(cfg, db, dual_paper=dual).browser.queue_health_check("BTC-EUR")
    assert "not a multi_pair_scan" in " ".join(verify_scan(db, health.id, cfg.dual_paper.pairs, 120).failures)


def _observation(release_minutes_ago=5, retrieved_minutes_before=60, **changes):
    release = datetime.now(timezone.utc) - timedelta(minutes=release_minutes_ago)
    data = {
        "release_id": "us-cpi-test", "country": "US", "indicator": "CPI", "unit": "%",
        "published_at": release.isoformat(), "actual_value": 3.1, "consensus_estimate": 2.9, "previous_value": 3.0,
        "consensus_source": "operator survey", "actual_source": "BLS",
        "consensus_retrieved_at": (release - timedelta(minutes=retrieved_minutes_before)).isoformat(),
    }
    data.update(changes)
    return MarketExpectationObservation(**data)


def _cpi_event():
    return _confirmed_event(event_id="ev_cpi", cluster_key="cpi", headline="Consumer Price Index for June released by BLS",
                            sources=["BLS"], origins=["bls"])


@pytest.mark.parametrize(
    "changes,status",
    [
        ({}, "VERIFIED"),
        ({"consensus_estimate": None}, "MISSING_CONSENSUS"),
        ({"actual_value": None}, "MISSING_ACTUAL"),
        ({"retrieved_minutes_before": -5}, "CONSENSUS_AFTER_RELEASE"),
        ({"retrieved_minutes_before": 60 * 24 * 40}, "STALE_CONSENSUS"),
    ],
)
def test_consensus_quality_is_decided_from_the_record(tmp_path, changes, status):
    _, db, _ = _setup(tmp_path)
    before = changes.pop("retrieved_minutes_before", 60)
    assert ExpectationStore(db).record(_observation(retrieved_minutes_before=before, **changes)).quality_status == status


def test_later_import_cannot_rewrite_the_consensus_captured_before_release(tmp_path):
    _, db, _ = _setup(tmp_path)
    store = ExpectationStore(db)
    store.record(_observation(actual_value=None, actual_source=None))
    merged = store.record(_observation(consensus_estimate=3.1))
    assert merged.consensus_estimate == 2.9 and merged.actual_value == 3.1 and merged.quality_status == "VERIFIED"


def test_model_cannot_declare_expectations_available(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    payload = _valid_ai_payload(cited_sources=["BLS"])
    payload.update(expectations_available=True, market_expectations="Consensus was 2.9%")
    engine = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=payload))  # type: ignore[arg-type]
    analysis, _ = engine.analyze_and_decide(_cpi_event(), {}, {}, round_trip_cost_pct=0.25)
    assert analysis.expectations_available is False and "2.9" not in analysis.market_expectations


def test_unrecorded_surprise_claim_blocks_the_buy_and_recorded_figures_are_preserved(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    payload = _valid_ai_payload(cited_sources=["BLS"])
    payload["thesis_summary"] = "CPI came in below consensus expectations."
    engine = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=payload))  # type: ignore[arg-type]
    _, thesis = engine.analyze_and_decide(_cpi_event(), {}, {}, round_trip_cost_pct=0.25)
    assert thesis.committee_decision == "NO_TRADE"
    assert any("without recorded consensus" in e for e in thesis.validation_errors)

    ExpectationStore(db).record(_observation(published_at=utc_now_iso()))
    event = _cpi_event().model_copy(update={"revision": 2})
    analysis, _ = engine.analyze_and_decide(event, {}, {}, round_trip_cost_pct=0.25)
    assert analysis.expectations_available is True
    assert analysis.expectation_observations[0]["consensus_estimate"] == 2.9
    assert "above consensus" in analysis.market_expectations
