"""Assets become tradable only on Revolut X evidence plus explicit approval."""

import pytest

from revolut_x_trader.engine.macro_ai import MacroEventEngine
from revolut_x_trader.news.analyzer import _detect_assets
from revolut_x_trader.research.universe import Universe
from tests.scan_helpers import validated_scan
from tests.test_macro_event_engine import FakeOllama, _confirmed_event, _setup, _valid_ai_payload

BASE = ["BTC-EUR", "ETH-EUR", "SOL-EUR", "XRP-EUR"]


def test_candidates_are_only_discovered_until_observed_and_approved(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    universe = Universe(cfg, db)
    assert universe.active_pairs() == BASE and universe.entries()["ADA-EUR"]["state"] == "DISCOVERED"
    with pytest.raises(ValueError):
        universe.approve("ADA-EUR")

    validated_scan(cfg, db, {"ADA-EUR": 0.5})
    assert universe.entries()["ADA-EUR"]["state"] == "AVAILABLE" and "ADA-EUR" not in universe.active_pairs()
    universe.approve("ADA-EUR")
    assert universe.active_pairs() == [*BASE, "ADA-EUR"] and universe.active_assets()[-1] == "ADA"
    universe.disable("XRP-EUR")
    assert "XRP-EUR" not in universe.active_pairs()


def test_committee_must_compare_every_approved_asset(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    validated_scan(cfg, db, {"ADA-EUR": 0.5})
    Universe(cfg, db).approve("ADA-EUR")
    fake = FakeOllama(payload=_valid_ai_payload())  # compares only the original four
    engine = MacroEventEngine(cfg, db, ollama_client=fake)  # type: ignore[arg-type]
    _, thesis = engine.analyze_and_decide(_confirmed_event(), {}, {}, round_trip_cost_pct=0.25)
    assert thesis.committee_decision == "NO_TRADE"
    assert any("Every approved asset" in e for e in thesis.validation_errors)
    assert '"asset": "ADA"' in fake.calls[0][1] and "Cardano protocol upgrades" in fake.calls[0][1]


def test_altcoin_news_is_attributed_to_that_asset():
    assert _detect_assets("Chainlink announces tokenisation partnership") == ["LINK"]
    assert _detect_assets("Federal Reserve holds interest rate") == ["BTC", "ETH", "SOL", "XRP"]
