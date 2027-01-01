"""Shadow mode must record honest forecasts and be unable to trade, rewrite history or touch the live experiment."""

from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import revolut_x_trader.prediction as prediction_package
from revolut_x_trader.cli import main
from revolut_x_trader.config import AppConfig, load_config
from revolut_x_trader.prediction import llm, shadow
from revolut_x_trader.prediction.evaluation import DOWN, UP, Costs
from revolut_x_trader.prediction.features import HOUR, MARKET_FEATURES
from revolut_x_trader.prediction.model import VOL, HorizonModel, artifact_hash, fit_softmax, load_artifact, train
from revolut_x_trader.storage.db import Database
from tests.test_prediction_leakage import make_panel

NOW_ROW = 1300
BUNDLED = Path(shadow.__file__).with_name("shadow_model_v1.json")


def eager_model(path: Path, up: float) -> Path:
    """An artifact whose only opinion is a constant probability of UP."""
    rest = (1 - up) / 2
    k = len(MARKET_FEATURES)
    models = [
        {
            "horizon_h": h, "median": [0.0] * k, "mean": [0.0] * k, "std": [1.0] * k, "weights": [list(np.log([rest, rest, up]))] + [[0.0] * 3] * k,
            "class_mean_sigmas": [-1.0, 0.0, 1.0], "residual_q10_sigmas": -1.3, "residual_q90_sigmas": 1.3, "adverse_sigmas": -0.8,
            "favorable_sigmas": 0.8, "buy_score_threshold": 0.0, "forecast_basis": "model", "calibration": {},
        }
        for h in (1, 24)
    ]  # fmt: skip
    body: dict[str, Any] = {"version": 1, "features": list(MARKET_FEATURES), "trained_from": "", "data_to": "", "models": models}
    body["sha256"] = artifact_hash(body)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


class World:
    def __init__(self, tmp: Path, up: float = 0.8) -> None:
        self.config: AppConfig = load_config()
        self.panel = make_panel()
        self.now = (self.panel.start_hour + NOW_ROW) * HOUR + 600.0
        self.source = tmp / "live.db"
        Database(self.source)
        self.shadow_db = tmp / "shadow.db"
        self.engine = shadow.ShadowEngine(self.config, eager_model(tmp / "m.json", up), self.shadow_db, self.source, clock=lambda: self.now)

    def add_event(self, event_id: str, age_h: float, assets: str = '["BTC"]', confirmed: int = 1, estimated: int = 0) -> None:
        ts = shadow.datetime.fromtimestamp(self.now - age_h * HOUR, shadow.timezone.utc).isoformat()
        with closing(sqlite3.connect(self.source)) as c, c:
            c.execute(
                "INSERT INTO news_events(id, cluster_key, headline, what_happened, occurred_at, published_at, detected_at, confirmed, corroborating_sources_json, source_urls_json,"
                " highest_tier, categories_json, affected_assets_json, sentiment, expected_impact, impact_score, confidence, already_reacted, reaction_note, opportunity_summary,"
                " ai_model_used, timestamp_estimated) VALUES (?,?,?,'',?,?,?,?,'[]','[]','TIER_1','[]',?,'neutral','',0,0,0,'','','',?)",
                (event_id, event_id, f"headline {event_id}", ts, ts, ts, confirmed, assets, estimated),
            )


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def rows(w: World, where: str = "1=1") -> list[sqlite3.Row]:
    return w.engine.db.execute(f"SELECT * FROM predictions WHERE {where} ORDER BY rowid").fetchall()


def test_a_strong_signal_is_recorded_but_never_becomes_a_decision(world: World) -> None:
    world.engine.predict(world.panel, [])
    got = rows(world, "kind='grid' AND horizon_h=24")
    assert {r["raw_signal"] for r in got} >= {"BUY"}
    assert {r["decision"] for r in rows(world)} == {"NO_TRADE"}
    assert shadow.EDGE_VALIDATED is False


def test_buy_ticket_has_every_required_field_and_respects_the_risk_limits(world: World) -> None:
    world.engine.predict(world.panel, [])
    p = json.loads(next(r for r in rows(world, "horizon_h=24") if r["raw_signal"] == "BUY")["payload_json"])
    for k in ("pair", "reference_price_eur", "p_up", "p_down", "p_neutral", "expected_net_pct", "range80_pct", "uncertainty", "expected_adverse_pct", "expected_favorable_pct",
              "cost_pct", "supporting", "challenging", "invalidated_if"):  # fmt: skip
        assert k in p
    assert p["p_up"] + p["p_down"] + p["p_neutral"] == pytest.approx(1, abs=1e-3)
    for name, t in p["tickets"].items():
        capital = world.config.dual_paper.accounts[name].starting_capital_eur
        if t["executable"]:
            assert t["executable_notional_eur"] <= capital * 0.20 + 0.01
            assert t["stop_loss_price_eur"] < t["entry_price_eur"] < t["take_profit_price_eur"]


def test_open_hypotheses_stay_within_three_positions_per_account(world: World) -> None:
    world.engine.predict(world.panel, [])
    for (n,) in world.engine.db.execute("SELECT count(*) FROM hypothetical_positions WHERE closed_hour IS NULL GROUP BY account"):
        assert n <= 3


def test_bearish_while_flat_is_no_trade_and_bearish_while_long_only_closes(tmp_path: Path) -> None:
    w = World(tmp_path, up=0.02)
    w.engine.predict(w.panel, [])
    assert {r["raw_signal"] for r in rows(w)} == {"NO_TRADE"}
    price = float(w.panel.eur["BTC"].close[NOW_ROW])
    w.now += HOUR
    w.engine.db.execute("INSERT INTO hypothetical_positions VALUES ('PAPER_LARGE','BTC',0,24,0.5,?,?,?,NULL,NULL,NULL)", (price, price * 0.5, price * 2))
    w.engine.predict(w.panel, [])
    sell = json.loads(rows(w, "raw_signal='SELL'")[0]["payload_json"])["tickets"]["PAPER_LARGE"]
    assert sell["quantity_to_sell_base"] == pytest.approx(0.5)
    assert w.engine.db.execute("SELECT count(*) FROM hypothetical_positions WHERE closed_hour IS NULL").fetchone()[0] == 0


def test_forecast_uses_closed_bars_only_and_the_outcome_starts_later(world: World) -> None:
    world.engine.predict(world.panel, [])
    r = rows(world)[0]
    assert r["entry_hour"] * HOUR > world.now
    assert json.loads(r["payload_json"])["reference_price_eur"] == float(world.panel.eur[r["asset"]].close[NOW_ROW - 1])


def test_running_twice_in_one_hour_adds_nothing(world: World) -> None:
    assert world.engine.predict(world.panel, [])["written"] > 0
    world.now += 60
    assert world.engine.predict(world.panel, [])["written"] == 0


def test_only_fresh_confirmed_events_with_real_timestamps_are_used(world: World) -> None:
    world.add_event("good", 1, '["BTC", "ETH"]')
    world.add_event("old", 50)
    world.add_event("future", -5)
    world.add_event("rumour", 1, confirmed=0)
    world.add_event("guessed_time", 1, estimated=1)
    world.add_event("other_coin", 1, '["DOGE"]')
    res = world.engine.predict(world.panel, [])
    assert {(r["event_id"], r["asset"]) for r in rows(world, "kind='event'")} == {("good", "BTC"), ("good", "ETH")}
    assert res["events_skipped"] == {"unconfirmed": 1, "retracted": 0, "estimated_timestamp": 1, "stale_or_future": 2, "no_covered_asset": 1}


def test_llm_opinion_is_stored_apart_and_changes_nothing(world: World) -> None:
    world.add_event("e", 1)
    world.engine.predict(world.panel, [], lambda e, x: {"chair": {"decision": "BUY", "p_up": 99}})
    r = rows(world, "kind='event'")[0]
    assert json.loads(r["payload_json"])["llm_opinion_not_used"]["chair"]["p_up"] == 99
    assert r["decision"] == "NO_TRADE"


def test_missing_prices_mean_no_forecast(world: World) -> None:
    world.panel.eur["SOL"].close[NOW_ROW - 1] = np.nan
    res = world.engine.predict(world.panel, ["VIXCLS"])
    assert res["assets_without_fresh_bars"] == ["SOL"]
    assert not rows(world, "asset='SOL'")
    assert json.loads(rows(world)[0]["payload_json"])["missing_inputs"] == ["VIXCLS"]


def test_outcomes_wait_for_the_horizon_and_are_net_of_costs(world: World) -> None:
    world.engine.predict(world.panel, [])
    early = make_panel()
    for b in early.eur.values():
        b.open[NOW_ROW + 2 :] = np.nan
    assert world.engine.resolve(early) == 0
    assert world.engine.resolve(world.panel) == len(rows(world))
    o = world.engine.db.execute("SELECT * FROM outcomes LIMIT 1").fetchone()
    assert o["net"] == pytest.approx(o["gross"] - Costs().round_trip, abs=5e-4)
    assert world.engine.resolve(world.panel) == 0


def test_records_cannot_be_changed_and_tampering_is_detected(world: World) -> None:
    world.engine.predict(world.panel, [])
    for sql in ("UPDATE predictions SET raw_signal='SELL'", "DELETE FROM predictions"):
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            world.engine.db.execute(sql)
    assert world.engine.verify_chain()
    world.engine.db.execute("DROP TRIGGER predictions_are_final")
    world.engine.db.execute("UPDATE predictions SET raw_signal='SELL' WHERE rowid=2")
    assert not world.engine.verify_chain()


def test_the_experiment_database_is_never_written(world: World) -> None:
    world.add_event("e", 1)
    before = hashlib.sha256(world.source.read_bytes()).hexdigest()
    world.engine.predict(world.panel, [])
    world.engine.resolve(world.panel)
    world.engine.report()
    assert hashlib.sha256(world.source.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="separate"):
        shadow.ShadowEngine(world.config, world.shadow_db.with_name("m.json"), world.source, world.source)


def test_every_fresh_event_v1_judged_is_compared_even_when_v1_named_no_pair(world: World) -> None:
    world.add_event("e", 40, "[]", confirmed=0)
    with sqlite3.connect(world.source) as c:
        c.execute("INSERT INTO investment_theses(id, event_id, analysis_id, pair, committee_decision, status, net_expected_value_pct, payload_json, created_at) VALUES ('t','e','a',NULL,'NO_TRADE','REJECTED',-0.1,'{}','2027-01-01')")
    world.engine.predict(world.panel, [])
    world.engine.resolve(world.panel)
    rep = world.engine.report()
    assert [x["asset"] for x in rep["same_events_as_v1"]] == ["BTC"]
    assert json.loads(rows(world, "kind='event'")[0]["payload_json"])["coin_named"] is False
    assert rep["same_events_as_v1"][0]["v1_decision"] == "NO_TRADE"
    assert rep["same_events_as_v1"][0]["net_24h_pct"] is not None
    assert rep["evidence"] == "INSUFFICIENT" and rep["record_intact"] and not rep["edge_validated"]


def test_prediction_package_has_no_route_to_orders_browser_or_paper_accounts() -> None:
    banned = ("revolut_x_trader.browser", "revolut_x_trader.engine", "revolut_x_trader.storage")
    for f in Path(prediction_package.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n.startswith(banned) for n in names), f"{f.name} imports {names}"


def test_cli_skips_while_the_emergency_stop_is_active(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    Database(world.source).set_state("emergency_stop", "true")
    monkeypatch.setattr(shadow.ShadowEngine, "predict", lambda *a, **k: pytest.fail("predicted during an emergency stop"))
    args = ["ai-shadow", "run", "--source-db", str(world.source), "--shadow-db", str(tmp_path / "s2.db"), "--model", str(tmp_path / "m.json")]
    assert main(args) == 0
    assert "EMERGENCY STOP" in capsys.readouterr().out


# --- model ---------------------------------------------------------------------------------------------------


def test_softmax_recovers_a_known_signal_and_ignores_noise() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 3))
    y = np.where(x[:, 0] + rng.normal(0, 0.5, 4000) > 0, UP, DOWN)
    w = fit_softmax(x, y, l2=1.0)
    assert w[1, UP] - w[1, DOWN] > 2
    assert abs(w[2, UP] - w[2, DOWN]) < 0.3


def test_training_is_reproducible_and_blind_to_data_after_its_end() -> None:
    big = make_big_panel()
    a, b = train(big, 0, step=6, horizons=(4, 72)), train(make_big_panel(), 0, step=6, horizons=(4, 72))
    assert a["sha256"] == b["sha256"]
    assert [m["forecast_basis"] for m in a["models"]] == ["model", "class_frequencies"]


def make_big_panel() -> Any:
    import tests.test_prediction_leakage as t

    old = t.N
    try:
        t.N = 24 * 120 + 2500
        return t.make_panel(3)
    finally:
        t.N = old


def test_artifact_rejects_corruption(tmp_path: Path) -> None:
    f = eager_model(tmp_path / "a.json", 0.5)
    load_artifact(f)
    f.write_text(f.read_text(encoding="utf-8").replace('"favorable_sigmas": 0.8', '"favorable_sigmas": 0.9', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        load_artifact(f)


def test_bundled_model_loads_and_admits_where_it_has_no_skill() -> None:
    models, _ = load_artifact(BUNDLED)
    assert set(models) == {1, 4, 24, 72, 168}
    x = np.zeros(len(MARKET_FEATURES))
    x[VOL] = 0.006
    for h in (72, 168):
        f = models[h].forecast(x, Costs())
        assert f["forecast_basis"] == "class_frequencies" and not f["score_clears_threshold"]


def test_forecast_range_brackets_the_expected_return() -> None:
    m: HorizonModel = load_artifact(BUNDLED)[0][24]
    x = np.zeros(len(MARKET_FEATURES))
    x[VOL] = 0.006
    f = m.forecast(x, Costs())
    assert f["range80_pct"][0] < f["expected_gross_pct"] < f["range80_pct"][1]
    assert f["expected_net_pct"] == pytest.approx(f["expected_gross_pct"] - 0.26, abs=1e-3)


# --- LLM roles -----------------------------------------------------------------------------------------------


def test_llm_answers_with_impossible_probabilities_are_rejected() -> None:
    ok = {"reason": "x", "p_up": 30, "p_neutral": 40, "p_down": 30, "expected_return_pct": 0.1, "decision": "BUY"}
    assert llm.validate("single", ok)
    assert not llm.validate("single", ok | {"p_up": 4500000000000000})
    assert not llm.validate("single", ok | {"p_up": 90})
    assert not llm.validate("single", {k: v for k, v in ok.items() if k != "p_down"})


def test_chair_does_not_sit_without_both_sides() -> None:
    from revolut_x_trader.prediction.events import EventSample, Story

    e = EventSample(1, "BTC", Story("x", "t", "", 0, 1, ["a"], [0], ["BTC"], [], 0, 0, False, False), 1)
    asked: list[str] = []

    def call(role: str, text: str) -> Any:
        asked.append(role)
        return None if role == "bear" else {"ok": 1}

    assert llm.analyse(e, "facts", call=call)["chair"] is None
    assert "chair" not in asked


def test_llm_study_scores_all_configurations_on_identical_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from revolut_x_trader.prediction import llm_study

    panel = make_big_panel()
    monkeypatch.setattr(llm_study, "TRAIN_START", panel.iso(720))
    monkeypatch.setattr(llm_study, "DEV_START", panel.iso(3000))
    monkeypatch.setattr(llm_study, "HOLD_START", panel.iso(4200))
    rng = np.random.default_rng(5)
    forecast = {"reason": "x", "p_up": 40, "p_neutral": 20, "p_down": 40, "expected_return_pct": 0.0, "decision": "NO_TRADE"}
    lines = []
    for i, r in enumerate(range(3000, 5300, 20)):
        up = int(rng.integers(20, 60))
        facts = {"event_type": "macro", "scope": "market", "horizon_hours": 24} | {k: int(rng.integers(0, 10)) for k in llm.EXTRACT_FEATURES}
        rec = {"key": str(i), "row": r, "asset": "BTC", "extract": facts, "single": forecast | {"p_up": up, "p_down": 80 - up}, "bull": {"p_up": 50}, "bear": {"p_down": 50}, "chair": forecast | {"decision": "BUY"}}
        lines.append(json.dumps(rec | ({"chair": None} if i == 0 else {})))
    (tmp_path / "a.jsonl").write_text("\n".join(lines), encoding="utf-8")
    res = llm_study.evaluate(panel, tmp_path / "a.jsonl", 24)
    assert res["incomplete_answers_dropped"] == 1
    assert len(res["holdout"]) == 7
    assert res["explicit_decisions"]["chair"]["holdout"]["buys"] == res["holdout_events"] > 30
    assert res["explicit_decisions"]["single"]["holdout"]["buys"] == 0
    assert json.dumps(res)
