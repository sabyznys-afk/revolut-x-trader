"""Claude Opus 5.6 as an optional, budgeted forecasting provider.

It runs only when three things hold: the official ``anthropic`` package is installed, ``ANTHROPIC_API_KEY`` is set in
the local environment, and a budget above zero is configured. Every call reserves its worst-case cost in a ledger
before it is sent, so neither a crash nor two parallel processes can spend more than the budget.

The key is read from the environment and handed to the SDK. It is never logged, stored or put in an error message.
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from revolut_x_trader.config import ClaudeConfig
from revolut_x_trader.prediction import packets
from revolut_x_trader.prediction.packets import Packet

MODEL = "claude-opus-5-6"
BASE_URL = "https://api.anthropic.com"  # fixed: an inherited ANTHROPIC_BASE_URL must not redirect research or the key
KEY_VARIABLE = "ANTHROPIC_API_KEY"
# US dollars per million tokens, platform.claude.com/docs/en/about-claude/pricing, checked 2027-01-01.
PRICE = {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00}


class ClaudeUnavailable(RuntimeError):
    """Claude cannot be used here; the message says exactly what is missing."""


class BudgetExceeded(RuntimeError):
    """The next call could exceed a limit, so it was not sent."""


def blockers(config: ClaudeConfig) -> list[str]:
    out = []
    try:
        import anthropic  # noqa: F401
    except ImportError:
        out.append("the official 'anthropic' Python package is not installed")
    if not os.environ.get(KEY_VARIABLE):
        out.append(f"the environment variable {KEY_VARIABLE} is not set")
    if config.max_budget_usd <= 0:
        out.append("claude.max_budget_usd is 0, which switches paid calls off")
    return out


def cost_usd(input_tokens: int, cache_write: int, cache_read: int, output_tokens: int) -> float:
    return (input_tokens * PRICE["input"] + cache_write * PRICE["cache_write"] + cache_read * PRICE["cache_read"] + output_tokens * PRICE["output"]) / 1e6


class Ledger:
    """Append-first record of every call. Spend includes reservations of calls whose result never came back."""

    def __init__(self, path: Path, max_usd: float, max_event_tokens: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.max_usd, self.max_event_tokens = max_usd, max_event_tokens
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, made_at TEXT NOT NULL, packet_id TEXT NOT NULL, purpose TEXT NOT NULL, model TEXT NOT NULL, model_served TEXT,"
            " api_version TEXT, prompt_version TEXT NOT NULL, effort TEXT NOT NULL, status TEXT NOT NULL, request_id TEXT, input_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL DEFAULT 0,"
            " cache_read_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0, reserved_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL)"
        )

    def attempted(self, packet_id: str) -> bool:
        """True once a call for this event reached the API, whatever came back, so that no event is asked twice."""
        return self.db.execute("SELECT 1 FROM calls WHERE packet_id = ? AND (reserved_tokens > 0 OR output_tokens > 0)", (packet_id,)).fetchone() is not None

    def spent(self) -> float:
        return float(self.db.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM calls").fetchone()[0])

    def event_tokens(self, packet_id: str) -> int:
        q = "SELECT COALESCE(SUM(reserved_tokens + input_tokens + cache_write_tokens + cache_read_tokens + output_tokens), 0) FROM calls WHERE packet_id = ?"
        return int(self.db.execute(q, (packet_id,)).fetchone()[0])

    def reserve(self, packet_id: str, purpose: str, effort: str, input_bound: int, output_bound: int) -> int:
        worst = cost_usd(0, input_bound, 0, output_bound)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.spent() + worst > self.max_usd:
                raise BudgetExceeded(f"research budget: ${self.spent():.2f} of ${self.max_usd:.2f} used, next call could cost ${worst:.2f}")
            if self.event_tokens(packet_id) + input_bound + output_bound > self.max_event_tokens:
                raise BudgetExceeded(f"token budget of {self.max_event_tokens} for one event would be exceeded")
            cur = self.db.execute(
                "INSERT INTO calls(made_at, packet_id, purpose, model, prompt_version, effort, status, reserved_tokens, cost_usd) VALUES (?,?,?,?,?,?,'reserved',?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), packet_id, purpose, MODEL, packets.PROMPT_VERSION, effort, input_bound + output_bound, worst),
            )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return int(cur.lastrowid or 0)

    def release(self, call_id: int, status: str) -> None:
        """The API turned the request away before running it, so nothing was billed."""
        self.db.execute("UPDATE calls SET status = ?, reserved_tokens = 0, cost_usd = 0 WHERE id = ?", (status, call_id))

    def settle(self, call_id: int, status: str, served: str, api_version: str, request_id: Optional[str], tokens: tuple[int, int, int, int]) -> float:
        cost = cost_usd(*tokens)
        self.db.execute(
            "UPDATE calls SET status=?, model_served=?, api_version=?, request_id=?, input_tokens=?, cache_write_tokens=?, cache_read_tokens=?, output_tokens=?, reserved_tokens=0, cost_usd=? WHERE id=?",
            (status, served, api_version, request_id, *tokens, cost, call_id),
        )
        return cost

    def summary(self) -> dict[str, Any]:
        rows = self.db.execute("SELECT purpose, COUNT(*) n, SUM(cost_usd) usd, SUM(output_tokens) out FROM calls GROUP BY purpose").fetchall()
        return {"spent_usd": round(self.spent(), 4), "budget_usd": self.max_usd, "by_purpose": {r["purpose"]: {"calls": r["n"], "usd": round(r["usd"], 4), "output_tokens": r["out"]} for r in rows}}

    def close(self) -> None:
        self.db.close()


@dataclass
class Reply:
    data: Optional[dict[str, Any]]
    status: str  # ok, refusal, max_tokens, schema_enforcement_failed, invalid: ..., error: ...
    cost_usd: float
    meta: dict[str, Any]


class ClaudeProvider:
    def __init__(self, config: ClaudeConfig, ledger: Ledger, client: Any = None) -> None:
        if client is None:
            missing = blockers(config)
            if missing:
                raise ClaudeUnavailable("Claude is not available: " + "; ".join(missing) + ".")
            import anthropic

            # No automatic retries: a retried timeout could be billed twice without appearing in the ledger.
            client = anthropic.Anthropic(api_key=os.environ[KEY_VARIABLE], base_url=BASE_URL, max_retries=0, timeout=300.0)
        self.client, self.config, self.ledger = client, config, ledger

    def ask(self, packet_id: str, purpose: str, role: str, user: str, schema: dict[str, Any]) -> Reply:
        import anthropic

        system = packets.SYSTEM + packets.SCORES + role
        # Every token covers at least one byte, so the byte count is a safe upper bound for the input.
        bound = len((system + user + json.dumps(schema)).encode()) + 1000
        call = self.ledger.reserve(packet_id, purpose, self.config.effort, bound, self.config.max_output_tokens)
        try:
            # No refusal fallback on purpose: another model's answer would be scored as if it were Opus 5.6.
            r = self.client.messages.create(
                model=MODEL, max_tokens=self.config.max_output_tokens, system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}], output_config={"effort": self.config.effort, "format": {"type": "json_schema", "schema": schema}},
            )  # fmt: skip
        except anthropic.APIStatusError as exc:
            kind, code = type(exc).__name__, int(exc.status_code)
            if 400 <= code < 500 and code not in (408, 499):  # turned away before running: not billed
                self.ledger.release(call, kind)
            if code in (401, 403):
                raise ClaudeUnavailable(f"The API rejected the key ({kind}).") from None
            if code == 402 or "credit balance" in str(exc):
                raise ClaudeUnavailable("The API account has no credit left.") from None
            return Reply(None, f"error: {kind}", 0.0, {})
        except anthropic.APIConnectionError as exc:  # may have been billed: the reservation stays
            return Reply(None, f"error: {type(exc).__name__}", 0.0, {})
        u = r.usage
        tokens = (u.input_tokens, u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0, u.output_tokens)
        status, data = str(r.stop_reason), None
        if r.model != MODEL:
            status = f"invalid: answered by {r.model}"
        elif r.stop_reason == "end_turn":
            try:
                data = json.loads(next(b.text for b in reversed(r.content) if b.type == "text"))
                bad = packets.problems(data, schema)
            except (StopIteration, ValueError):
                bad = ["no JSON"]
            status, data = ("ok", data) if not bad else ("invalid: " + ", ".join(bad[:3]), None)
        api_version = str(getattr(self.client, "default_headers", {}).get("anthropic-version", "unknown"))
        cost = self.ledger.settle(call, status, r.model, api_version, r._request_id, tokens)
        meta = {
            "model": r.model, "api_version": api_version, "prompt_version": packets.PROMPT_VERSION, "effort": self.config.effort, "request_id": r._request_id,
            "input_tokens": tokens[0], "cache_write_tokens": tokens[1], "cache_read_tokens": tokens[2], "output_tokens": tokens[3], "cost_usd": round(cost, 6),
        }  # fmt: skip
        return Reply(data, status, cost, meta)

    # --- the three ways Claude is tested ---------------------------------------------------------------------
    def single(self, p: Packet) -> Reply:
        """A: the facts alone."""
        return self.ask(p.id, "claude_single", "", p.facts, packets.ANALYST_SCHEMA)

    def with_quant(self, p: Packet) -> Reply:
        """B: the same facts plus calculated features. The quantitative forecast itself is not shown."""
        return self.ask(p.id, "claude_quant_features", "", p.facts + p.quant_facts, packets.ANALYST_SCHEMA)

    def committee(self, p: Packet) -> Reply:
        """F: bull and bear answer separately from the facts; the chair sees both and forecasts."""
        bull = self.ask(p.id, "claude_committee", packets.BULL, p.facts, packets.CASE_SCHEMA)
        bear = self.ask(p.id, "claude_committee", packets.BEAR, p.facts, packets.CASE_SCHEMA)
        spent = bull.cost_usd + bear.cost_usd
        if bull.data is None or bear.data is None:
            return Reply(None, f"no committee: bull {bull.status}, bear {bear.status}", spent, {})
        notes = f"\n\n<bull_case>{json.dumps(bull.data, ensure_ascii=False)}</bull_case>\n<bear_case>{json.dumps(bear.data, ensure_ascii=False)}</bear_case>"
        chair = self.ask(p.id, "claude_committee", packets.CHAIR, p.facts + notes, packets.ANALYST_SCHEMA)
        return Reply(chair.data, chair.status, spent + chair.cost_usd, chair.meta | {"bull": bull.data, "bear": bear.data})

    def probe(self, question: str) -> Reply:
        """Asks what the model remembers. A blank answer does not prove that it knows nothing."""
        schema = packets._obj(knows=dict(type="boolean"), answer=dict(type="string"), price_usd=dict(type="number"))
        text = "\n\nThis call is a memory check, not a forecast. Ignore the packet rules. Say what you actually remember; if you do not remember, set knows to false and price_usd to 0."
        return self.ask(f"probe|{question}", "knowledge_probe", text, question, schema)
