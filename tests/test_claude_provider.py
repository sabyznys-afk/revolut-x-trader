"""Claude as an optional analyst: no key, no money and no trade may ever slip through."""

from __future__ import annotations

import copy
import json
import sqlite3
import sys
import types
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from revolut_x_trader.cli import main
from revolut_x_trader.config import AppConfig, ClaudeConfig, load_config
from revolut_x_trader.prediction import claude, claude_study, packets
from revolut_x_trader.prediction.claude import BudgetExceeded, ClaudeProvider, ClaudeUnavailable, Ledger
from revolut_x_trader.prediction.claude_shadow import STRATEGY, ClaudeShadow, open_shadow
from revolut_x_trader.prediction.evaluation import HORIZONS, Costs
from revolut_x_trader.prediction.events import EventSample, Story
from revolut_x_trader.prediction.features import HOUR, Outcomes, market_matrix
from tests.test_prediction_leakage import make_panel
from tests.test_prediction_shadow import NOW_ROW, World


class _StatusError(Exception):
    def __init__(self, code: int, text: str = "no") -> None:
        super().__init__(text)
        self.status_code = code


class _ConnectionError(Exception):
    pass


@pytest.fixture(autouse=True)
def sdk(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A stand-in for the optional SDK, so these tests never need it and can never reach the network."""
    m = types.ModuleType("anthropic")
    vars(m).update(APIStatusError=_StatusError, APIConnectionError=_ConnectionError)
    monkeypatch.setitem(sys.modules, "anthropic", m)
    monkeypatch.delenv(claude.KEY_VARIABLE, raising=False)
    return m


def answer(decision: str = "NO_TRADE", up: int = 30) -> dict[str, Any]:
    f = {"p_up": up, "p_neutral": 20, "p_down": 80 - up, "expected_return_pct": 1.0, "adverse_pct": -2.0, "favorable_pct": 3.0}
    return {
        **{k: "x" for k in ("what_is_new", "market_expected", "already_priced_in", "alternative_explanation", "first_order_effect", "second_order_effect", "sizing_rationale", "invalidation", "decision_reason")},
        **{k: ["x"] for k in ("bullish_evidence", "bearish_evidence", "missing_information")}, **{f"h{h}": dict(f) for h in HORIZONS},
        "priced_in_score": 5, "uncertainty": 7, "confidence": 3, "decision": decision, "hold_hours": 24, "stop_pct": 3.0 if decision == "BUY" else 0.0, "target_pct": 6.0 if decision == "BUY" else 0.0,
    }  # fmt: skip


CASE = {"case": "x", "evidence": ["x"], "strength": 4, "priced_in_score": 5, "weakest_point": "x"}


class FakeClient:
    """Answers like the SDK. ``plan`` holds replies or exceptions, the last one repeats."""

    default_headers = {"anthropic-version": "2026-10-21"}

    def __init__(self, *plan: Any, stop: str = "end_turn", model: str = claude.MODEL) -> None:
        self.plan, self.stop, self.model, self.sent = list(plan), stop, model, []  # type: ignore[var-annotated]
        self.messages = self

    def create(self, **kw: Any) -> Any:
        self.sent.append(copy.deepcopy(kw))
        r = self.plan.pop(0) if len(self.plan) > 1 else self.plan[0]
        if isinstance(r, Exception):
            raise r
        text = r if isinstance(r, str) else json.dumps(r)
        usage = SimpleNamespace(input_tokens=500, cache_creation_input_tokens=1000, cache_read_input_tokens=None, output_tokens=2000)
        return SimpleNamespace(model=self.model, stop_reason=self.stop, content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)], usage=usage, _request_id="req_1")


def packet(title: str = "Bank opens Bitcoin trading") -> packets.Packet:
    panel = make_panel()
    row = NOW_ROW
    ts = (panel.start_hour + row) * HOUR - 1200.0
    s = Story("s1", title, "Body.", ts, ts, ["a.com", "b.com"], [ts, ts + 9 * HOUR], ["BTC"], ["etf"], 0.0, 0.0, False, False)
    old = Story("s0", "Old news", "", ts - 5 * HOUR, None, ["a.com"], [ts - 5 * HOUR], ["BTC"], [], 0.0, 0.0, False, False)
    later = Story("s2", "FUTURE HEADLINE", "", ts + 3 * HOUR, None, ["a.com"], [ts + 3 * HOUR], ["BTC"], [], 0.0, 0.0, False, False)
    return packets.historical(panel, [s, old, later], [EventSample(row, "BTC", s, 1)])[0]


def provider(tmp_path: Path, client: Any, usd: float = 5.0, tokens: int = 80_000) -> ClaudeProvider:
    return ClaudeProvider(ClaudeConfig(max_budget_usd=usd), Ledger(tmp_path / "ledger.db", usd, tokens), client)


# --- access ----------------------------------------------------------------------------------------------------
def test_without_key_or_budget_claude_is_unavailable_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ClaudeUnavailable, match="ANTHROPIC_API_KEY is not set.*max_budget_usd is 0"):
        ClaudeProvider(ClaudeConfig(), Ledger(tmp_path / "l.db", 0, 1))
    monkeypatch.setitem(sys.modules, "anthropic", None)
    assert any("package is not installed" in t for t in claude.blockers(ClaudeConfig(max_budget_usd=1)))


def test_the_shipped_configuration_cannot_spend_money() -> None:
    assert load_config().claude.max_budget_usd == 0


def test_the_key_goes_only_to_the_official_address_and_never_into_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sdk: Any) -> None:
    secret, made = "test-value-not-a-key", []
    monkeypatch.setenv(claude.KEY_VARIABLE, secret)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example")
    sdk.Anthropic = lambda **kw: made.append(kw) or FakeClient(_StatusError(401, f"bad key {secret}"))  # type: ignore[func-returns-value]
    p = ClaudeProvider(ClaudeConfig(max_budget_usd=1), Ledger(tmp_path / "l.db", 1, 80_000))
    assert made[0]["base_url"] == "https://api.anthropic.com" and made[0]["max_retries"] == 0
    with pytest.raises(ClaudeUnavailable) as e:
        p.single(packet())
    assert secret not in str(e.value) and secret.encode() not in (tmp_path / "l.db").read_bytes()
    assert p.ledger.spent() == 0


# --- request -----------------------------------------------------------------------------------------------------
def test_request_is_opus_5_6_without_tools_browsing_or_a_fallback_model(tmp_path: Path) -> None:
    c = FakeClient(answer())
    r = provider(tmp_path, c).single(packet())
    sent = c.sent[0]
    assert sent["model"] == "claude-opus-5-6" and sent["output_config"]["effort"] == "medium"
    assert set(sent) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert r.status == "ok" and r.meta["request_id"] == "req_1" and r.meta["api_version"] == "2026-10-21" and r.meta["prompt_version"] == packets.PROMPT_VERSION
    assert r.cost_usd == pytest.approx((500 * 4 + 1000 * 5 + 2000 * 20) / 1e6)


def test_the_schema_avoids_keywords_the_api_rejects() -> None:
    def walk(s: Any) -> None:
        if isinstance(s, dict):
            assert not {"minimum", "maximum", "minLength", "maxLength", "maxItems"} & set(s)
            if s.get("type") == "object":
                assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
            for v in s.values():
                walk(v)

    walk(packets.ANALYST_SCHEMA)
    walk(packets.CASE_SCHEMA)
    assert packets.bounded(packets.ANALYST_SCHEMA)["properties"]["h24"]["properties"]["p_up"]["maximum"] == 100
    assert "maximum" not in json.dumps(packets.ANALYST_SCHEMA)


def test_quant_features_are_added_but_never_the_quant_forecast_and_the_committee_is_independent(tmp_path: Path) -> None:
    p = packet()
    c = FakeClient(answer())
    provider(tmp_path, c).with_quant(p)
    text = c.sent[0]["messages"][0]["content"]
    assert text == p.facts + p.quant_facts and "rsi_14h" in text and "p_up" not in text
    c = FakeClient({**CASE, "case": "BULL SAYS"}, {**CASE, "case": "BEAR SAYS"}, answer())
    r = provider(tmp_path, c).committee(packet("Other"))
    bull, bear, chair = (s["messages"][0]["content"] for s in c.sent)
    assert "BULL SAYS" not in bear and bull == bear and "BULL SAYS" in chair and "BEAR SAYS" in chair
    assert r.status == "ok" and r.cost_usd == pytest.approx(3 * 0.047)


# --- answers that must not count -----------------------------------------------------------------------------
@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_an_unfinished_answer_is_missing_but_still_paid_for(tmp_path: Path, stop: str) -> None:
    p = provider(tmp_path, FakeClient(answer("BUY"), stop=stop))
    r = p.single(packet())
    assert r.data is None and r.status == stop and p.ledger.spent() == pytest.approx(0.047)


def test_another_model_or_impossible_numbers_are_rejected(tmp_path: Path) -> None:
    assert provider(tmp_path, FakeClient(answer(), model="claude-opus-4-8")).single(packet()).data is None
    bad = answer()
    bad["h24"]["p_up"] = 95
    assert "h24 probabilities do not sum to 100" in provider(tmp_path, FakeClient(bad)).single(packet()).status
    assert packets.problems({**answer("BUY"), "stop_pct": 0}, packets.ANALYST_SCHEMA) == ["BUY without a usable stop and target"]
    assert provider(tmp_path, FakeClient("not json")).single(packet()).status == "invalid: no JSON"


# --- money -------------------------------------------------------------------------------------------------------
def test_budget_is_checked_before_the_call_with_the_worst_case(tmp_path: Path) -> None:
    c = FakeClient(answer())
    with pytest.raises(BudgetExceeded, match="research budget"):
        provider(tmp_path, c, usd=0.10).single(packet())
    with pytest.raises(BudgetExceeded, match="one event"):
        provider(tmp_path / "b", c, tokens=5_000).single(packet())
    assert c.sent == []


def test_budget_survives_restarts_and_never_overshoots(tmp_path: Path) -> None:
    c, calls = FakeClient(answer()), 0
    with pytest.raises(BudgetExceeded):
        for i in range(50):
            provider(tmp_path, c, usd=0.60).single(packet(f"event {i}"))  # a new ledger object on the same file each time
            calls += 1
    with closing(sqlite3.connect(tmp_path / "ledger.db")) as con:
        spent = con.execute("SELECT SUM(cost_usd) FROM calls").fetchone()[0]
    assert 3 <= calls < 50 and spent <= 0.60


def test_a_lost_reply_keeps_its_reservation_and_a_rejected_request_costs_nothing(tmp_path: Path) -> None:
    p = provider(tmp_path, FakeClient(_ConnectionError("gone")))
    assert p.single(packet()).status == "error: _ConnectionError" and p.ledger.spent() > 0.15 and p.ledger.attempted(packet().id)
    q = provider(tmp_path / "b", FakeClient(_StatusError(429)))
    assert q.single(packet()).data is None and q.ledger.spent() == 0 and not q.ledger.attempted(packet().id)
    with pytest.raises(ClaudeUnavailable, match="no credit"):
        provider(tmp_path / "c", FakeClient(_StatusError(400, "Your credit balance is too low"))).single(packet())


# --- packets -----------------------------------------------------------------------------------------------------
def test_packet_holds_nothing_from_after_the_decision() -> None:
    p = packet()
    assert "Old news" in p.facts and "FUTURE HEADLINE" not in p.facts
    assert "a.com" in p.facts and "b.com" not in p.facts.split("Carried so far by:")[1]  # the second outlet came nine hours later
    panel = make_panel()
    x = market_matrix(panel, "BTC")[NOW_ROW]
    for bars in (*panel.eur.values(), *panel.usdt.values()):
        for col in vars(bars).values():
            col[NOW_ROW:] *= 7
    assert np.array_equal(x, market_matrix(panel, "BTC")[NOW_ROW], equal_nan=True)
    assert p.price_eur == pytest.approx(float(panel.eur["BTC"].close[NOW_ROW - 1]))


def test_buy_gets_a_ticket_for_both_accounts_within_the_limits_and_sell_while_flat_is_no_trade() -> None:
    config = load_config()
    f = packets.complete(packet(), answer("BUY"), config)
    for name, capital in (("PAPER_LARGE", 1000.0), ("PAPER_SMALL", 500.0)):
        t = f["tickets"][name]
        assert t["executable"] and t["executable_notional_eur"] <= capital * 0.20 + 0.01
        assert t["stop_loss_price_eur"] < t["entry_price_eur"] < t["take_profit_price_eur"] and t["quantity_base"] > 0
    assert f["horizons"]["24"]["expected_net_pct"] == pytest.approx(1.0 - Costs().round_trip * 100)
    flat = packets.complete(packet(), answer("SELL"), config)
    assert flat["decision"] == "NO_TRADE" and flat["stated_decision"] == "SELL" and flat["tickets"] == {}


# --- comparison --------------------------------------------------------------------------------------------------
def test_quant_reference_is_blind_to_everything_after_the_cut() -> None:
    panel = make_panel()
    past = claude_study.until(panel, 900)
    assert past.n == 900 and len(past.eur["BTC"].close) == 900 and len(panel.eur["BTC"].close) == panel.n


def test_consensus_buys_only_when_both_agree_and_the_stop_counts_first() -> None:
    p = {h: np.array([0.3, 0.2, 0.5]) for h in HORIZONS}
    a = {"p": p, "ret": {h: 1.0 for h in HORIZONS}, "buy": True, "hold": 24, "stop": 2.0, "target": 3.0, "usd": 0.1}
    down = {**a, "p": {h: v[::-1] for h, v in p.items()}, "ret": {h: -1.0 for h in HORIZONS}}
    assert claude_study.consensus(a, a)["buy"] is True and claude_study.consensus(a, down)["buy"] is False
    assert claude_study.consensus({**a, "buy": False}, a)["buy"] is False
    o = Outcomes(np.array([0.01]), np.array([-0.025]), np.array([0.05]))
    assert claude_study.planned_return(a, o, 0, Costs()) < -0.02


def test_collect_asks_each_event_once_even_after_a_bad_answer(tmp_path: Path) -> None:
    asked: list[str] = []

    def ask(p: packets.Packet) -> dict[str, Any]:
        asked.append(p.id)
        return {"status": "refusal", "data": None, "cost_usd": 0.1, "meta": {}}

    for _ in range(2):
        claude_study.collect([packet()], "claude_single", tmp_path / "a.jsonl", ask, lambda s: None)
    assert len(asked) == 1


# --- shadow ------------------------------------------------------------------------------------------------------
@pytest.fixture
def live(tmp_path: Path) -> tuple[World, ClaudeShadow]:
    w = World(tmp_path)
    w.add_event("e1", 1.0)
    return w, open_shadow(w.config, tmp_path / "claude_shadow.db", w.source, clock=lambda: w.now)


def test_shadow_records_the_view_before_the_outcome_and_decides_no_trade(live: tuple[World, ClaudeShadow], tmp_path: Path) -> None:
    w, s = live
    before = w.source.read_bytes()
    out = s.ask(w.panel, provider(tmp_path, FakeClient(answer("BUY", 60))))
    rows = s.db.execute("SELECT * FROM predictions").fetchall()
    assert out["written"] == len(HORIZONS) == len(rows) and {r["raw_signal"] for r in rows} == {"BUY"} and {r["decision"] for r in rows} == {"NO_TRADE"}
    assert all(r["entry_hour"] * HOUR > w.now for r in rows) and s.verify_chain()
    pay = json.loads(next(r for r in rows if r["horizon_h"] == 24)["payload_json"])
    assert pay["strategy"] == STRATEGY == "PAPER_CLAUDE_OPUS_V1" and pay["usage"]["model"] == claude.MODEL and set(pay["forecast"]["tickets"]) == {"PAPER_LARGE", "PAPER_SMALL"}
    assert s.ask(w.panel, provider(tmp_path, FakeClient(answer())))["written"] == 0  # one forecast per event
    assert w.source.read_bytes() == before and not w.engine.db.execute("SELECT 1 FROM predictions").fetchall()


def test_hybrid_shadow_keeps_working_when_claude_cannot_be_used(live: tuple[World, ClaudeShadow], tmp_path: Path) -> None:
    w, s = live
    out = s.ask(w.panel, provider(tmp_path, FakeClient(_StatusError(401))))
    assert out["written"] == 0 and "rejected the key" in out["stopped"]
    assert w.engine.predict(w.panel, [])["written"] > 0


def test_cli_without_a_key_reports_the_blocker_and_exits_with_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    w = World(tmp_path)
    monkeypatch.setattr("revolut_x_trader.prediction.shadow.fetch_live_panel", lambda: (w.panel, []))
    monkeypatch.setattr(ClaudeShadow, "__init__", lambda self, *a, **k: super(ClaudeShadow, self).__init__(*a, panel_source=lambda: (w.panel, []), **k))
    args = ["--source-db", str(w.source), "--shadow-db", str(tmp_path / "c.db"), "--ledger", str(tmp_path / "l.db")]
    assert main(["claude-shadow", "run", *args]) == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().out
    assert main(["claude-shadow", "report", *args]) == 0
    assert '"INSUFFICIENT"' in capsys.readouterr().out


def test_claude_settings_do_not_touch_the_accounts_or_the_live_switches() -> None:
    c: AppConfig = load_config()
    assert c.mode == "RESEARCH" and not c.live_trading.user_acknowledged_risks and c.dual_paper.strategy_name == "PAPER_NEWS_MACRO_V1"


# --- answers taken over from a Claude Code run --------------------------------------------------------------------
def _agent(run: Path, name: str, prompt: str, data: Any, tools: tuple[str, ...] = ("StructuredOutput",), model: str = claude.MODEL) -> None:
    shown = "[Workflow harness] The computed task text follows:\n" + "\n".join("  " + t for t in prompt.split("\n"))
    usage = {"input_tokens": 2, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 0, "output_tokens": 100}
    blocks = [{"type": "tool_use", "name": t} for t in tools]
    log = [
        {"type": "user", "timestamp": "2027-01-01T15:00:00Z", "message": {"content": shown}},
        *({"type": "assistant", "timestamp": "2027-01-01T15:00:09Z", "message": {"id": "m1", "model": model, "usage": usage, "content": [b]}} for b in blocks),
    ]
    (run / f"agent-{name}.jsonl").write_text("\n".join(json.dumps(x) for x in log), encoding="utf-8")
    with (run / "journal.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "result", "agentId": name, "result": data}) + "\n")


def test_claude_code_answers_count_only_with_the_exact_packet_the_right_model_and_no_other_tool(tmp_path: Path) -> None:
    good, searched, other = packet("Good"), packet("Searched"), packet("Other model")
    searched, other = (claude_study.replace(p, id=i) for p, i in ((searched, "b"), (other, "c")))
    _agent(tmp_path, "a", good.facts, answer())
    _agent(tmp_path, "b", searched.facts, answer(), ("WebSearch", "StructuredOutput"))
    _agent(tmp_path, "c", other.facts, answer(), model="claude-opus-4-8")
    _agent(tmp_path, "d", good.facts + " and a hint", answer())
    out = tmp_path / "answers.jsonl"
    assert claude_study.from_claude_code([good, searched, other], tmp_path, out) == {"ok": 1, "invalid": 2, "already_stored": 0, "not_a_packet": 1}
    rows = {r["packet_id"]: r for r in claude_study.read(out)}
    assert rows[good.id]["data"] and rows[good.id]["cost_usd"] == pytest.approx((2 * 4 + 1000 * 5 + 100 * 20) / 1e6)  # one reply in two log lines is paid once
    assert rows["b"]["status"] == "invalid: used WebSearch" and rows["c"]["data"] is None
    assert claude_study.from_claude_code([good, searched, other], tmp_path, out)["already_stored"] == 3


def test_a_call_without_an_answer_is_made_again_but_an_answer_is_final(tmp_path: Path) -> None:
    replies = [{"status": "error: HTTPStatusError", "data": None, "cost_usd": 0.0, "meta": {}}, {"status": "ok", "data": answer(), "cost_usd": 0.0, "meta": {}}]
    asked = [claude_study.collect([packet()], "gemma_single", tmp_path / "a.jsonl", lambda p: replies.pop(0), lambda s: None) for _ in range(3)]
    assert asked == [1, 1, 0] and len(claude_study.read(tmp_path / "a.jsonl")) == 1
