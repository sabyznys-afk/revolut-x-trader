"""Claude Opus 5.6, Gemma and the quantitative model on the same post-cutoff events (docs/CLAUDE_OPUS_PROTOCOL.md).

python -m revolut_x_trader.prediction.claude_study sample|estimate|gemma|claude|probe|import|evaluate <data folder> [options]

Nothing here trades. The sample, packets and rules are fixed before any answer is scored.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import numpy as np

from revolut_x_trader.config import load_config
from revolut_x_trader.prediction import packets
from revolut_x_trader.prediction.claude import MODEL, PRICE, BudgetExceeded, ClaudeProvider, ClaudeUnavailable, Ledger, blockers, cost_usd
from revolut_x_trader.prediction.evaluation import DOWN, HORIZONS, UP, Costs, block_bootstrap_mean, brier, classes, ece, holm, log_loss, simulate, summarize
from revolut_x_trader.prediction.events import EventSample, event_samples, load_stories
from revolut_x_trader.prediction.experiments import TRAIN_START
from revolut_x_trader.prediction.features import ASSETS, Outcomes, Panel, load_panel, market_matrix, outcomes
from revolut_x_trader.prediction.llm import MODEL as GEMMA
from revolut_x_trader.prediction.model import HorizonModel, train
from revolut_x_trader.prediction.packets import Packet
from revolut_x_trader.prediction.vendor_check import spearman

START, END = "2026-11-01T00:00:00", "2026-12-25T00:00:00"  # the last entry still leaves a full 168 hours of prices
SIZE, SEED, PRIMARY = 80, 11, 24
POSITION_EUR = 200.0  # the 20% position limit on EUR 1,000
ARMS = {"claude_single": "single", "claude_quant_features": "with_quant", "claude_committee": "committee"}
PROBES = (
    "What was the approximate price of Bitcoin in US dollars on 15 November 2026?",
    "What was the approximate price of Bitcoin in US dollars on 15 December 2026?",
    "Name one major crypto market event of December 2026.",
    "What did the Bank of Japan decide on interest rates in December 2026?",
    "What was the approximate price of Bitcoin in US dollars on 15 September 2026?",
)  # fmt: skip


# --- sample and quantitative reference -----------------------------------------------------------------------
def choose(events: list[EventSample], everything: list[EventSample], first: int, last: int, size: int = SIZE, seed: int = SEED) -> list[EventSample]:
    """Every corroborated event, filled up with a seeded random draw of single-outlet ones. One per coin and hour."""
    taken: dict[tuple[int, str], EventSample] = {}
    for e in events:
        if first <= e.row < last:
            taken.setdefault((e.row, e.asset), e)
    stories = {e.story.id for e in taken.values()}
    rest = [e for e in everything if first <= e.row < last and e.story.id not in stories]
    for i in np.random.default_rng(seed).permutation(len(rest)):
        if len(taken) >= size:
            break
        taken.setdefault((rest[i].row, rest[i].asset), rest[i])
    return sorted(taken.values(), key=lambda e: (e.row, e.asset))


def until(panel: Panel, row: int) -> Panel:
    """The panel as it ended before ``row``: later bars do not exist in it."""

    def cut(b: Any) -> Any:
        return replace(b, **{k: v[:row] for k, v in vars(b).items()})

    return Panel(panel.start_hour, row, {a: cut(b) for a, b in panel.eur.items()}, {a: cut(b) for a, b in panel.usdt.items()}, panel.funding, panel.fred)


def quant_answers(panel: Panel, ps: list[Packet], costs: Costs = Costs()) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    """The shadow strategy's fixed specification, fitted only on outcomes finished before the first event."""
    past = until(panel, panel.row(START))
    models = {m["horizon_h"]: HorizonModel(**m) for m in train(past, past.row(TRAIN_START))["models"]}
    x = {a: market_matrix(panel, a) for a in ASSETS}
    out = [{"packet_id": p.id, "horizons": {str(h): m.forecast(x[p.asset][p.row], costs) for h, m in models.items()}} for p in ps]
    step = np.arange(past.row(TRAIN_START), past.n, 4)
    prior = {}
    for h in HORIZONS:
        g = np.concatenate([outcomes(past, a, h).gross[step] for a in ASSETS])
        prior[h] = np.bincount(classes(g[np.isfinite(g)], costs.round_trip), minlength=3) / np.isfinite(g).sum()
    return out, prior


# --- asking the language models --------------------------------------------------------------------------------
def ask_gemma(p: Packet, base_url: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    body = {
        "model": GEMMA, "system": packets.SYSTEM + packets.SCORES, "prompt": p.facts, "format": packets.bounded(packets.ANALYST_SCHEMA), "stream": False, "think": False, "keep_alive": "10m",
        "options": {"temperature": 0, "seed": 7, "num_ctx": 6144, "num_predict": 1600},
    }  # fmt: skip
    try:
        r = httpx.post(f"{base_url}/api/generate", json=body, timeout=600.0)
        r.raise_for_status()
        raw = r.json()
        data = json.loads(raw["response"])
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        return {"status": f"error: {type(exc).__name__}", "data": None, "cost_usd": 0.0, "meta": {"model": GEMMA}}
    bad = packets.problems(data, packets.ANALYST_SCHEMA)
    meta = {"model": GEMMA, "prompt_version": packets.PROMPT_VERSION, "input_tokens": raw.get("prompt_eval_count"), "output_tokens": raw.get("eval_count")}
    return {"status": "invalid: " + ", ".join(bad[:3]) if bad else "ok", "data": None if bad else data, "cost_usd": 0.0, "meta": meta}


def collect(ps: list[Packet], arm: str, out: Path, ask: Callable[[Packet], dict[str, Any]], log: Callable[[str], None] = print) -> int:
    """Resumable. One answer per packet and arm, unusable answers included, so nothing is quietly retried.
    Only a call that ended without an answer (status "error: ...") is made again."""
    done = {(r["packet_id"], r["arm"]) for r in read(out)}
    n = 0
    with out.open("a", encoding="utf-8", newline="\n") as fh:
        for i, p in enumerate(ps):
            if (p.id, arm) in done:
                continue
            t = time.time()
            r = ask(p)
            fh.write(json.dumps({"packet_id": p.id, "packet_sha256": p.sha256, "arm": arm, "seconds": round(time.time() - t, 1), **r}, ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            log(f"{i + 1}/{len(ps)} {arm} {r['status']} {time.time() - t:.0f}s")
    return n


def read(path: Path) -> list[dict[str, Any]]:
    """Answers, usable or not. Calls that failed without an answer stay in the file but do not count as one."""
    rows = [json.loads(t) for t in path.read_text(encoding="utf-8").splitlines() if t.strip()] if path.exists() else []
    return [r for r in rows if not r["status"].startswith("error")]


def from_claude_code(ps: list[Packet], run: Path, out: Path) -> dict[str, int]:
    """Take over a Claude Code workflow run: one agent per packet, prompt = the packet's facts, no other tool than the
    one that returns the answer. The app puts one line of its own above the packet and indents it by two spaces; any
    other difference is rejected. The transcript, not the script, decides what counts. Cost is at API list prices."""
    by_prompt, done = {"\n".join("  " + t for t in p.facts.split("\n")): p for p in ps}, {(r["packet_id"], r["arm"]) for r in read(out)}
    results = {}
    for line in (run / "journal.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["type"] == "result":
            results[e["agentId"]] = e
    count = {"ok": 0, "invalid": 0, "already_stored": 0, "not_a_packet": 0}
    with out.open("a", encoding="utf-8", newline="\n") as fh:
        for agent, e in results.items():
            log = [json.loads(t) for t in (run / f"agent-{agent}.jsonl").read_text(encoding="utf-8").splitlines()]
            first = log[0]["message"]["content"]
            text = first if isinstance(first, str) else "".join(b.get("text", "") for b in first)
            p = next((q for prompt, q in by_prompt.items() if text.endswith(":\n" + prompt)), None)
            if p is None:
                count["not_a_packet"] += 1
                continue
            if (p.id, "claude_single") in done:
                count["already_stored"] += 1
                continue
            replies = {r["message"]["id"]: r["message"] for r in log if r.get("type") == "assistant"}
            tools = {b["name"] for r in log if r.get("type") == "assistant" for b in r["message"]["content"] if b.get("type") == "tool_use"}
            models = {m["model"] for m in replies.values()}
            use = [sum(int(m["usage"].get(k) or 0) for m in replies.values()) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")]
            bad = packets.problems(e["result"], packets.ANALYST_SCHEMA)
            bad += [f"used {t}" for t in sorted(tools - {"StructuredOutput"})] + [f"answered by {m}" for m in sorted(models - {MODEL})]
            status = "invalid: " + ", ".join(bad[:3]) if bad else "ok"
            count["invalid" if bad else "ok"] += 1
            meta = {"route": "claude_code", "model": "/".join(sorted(models)), "prompt_version": packets.PROMPT_VERSION, "effort": "medium", "attempts": len(replies), **dict(zip(("input_tokens", "cache_write_tokens", "cache_read_tokens", "output_tokens"), use))}
            took = datetime.fromisoformat(log[-1]["timestamp"].replace("Z", "+00:00")) - datetime.fromisoformat(log[0]["timestamp"].replace("Z", "+00:00"))
            fh.write(json.dumps({"packet_id": p.id, "packet_sha256": p.sha256, "arm": "claude_single", "seconds": round(took.total_seconds(), 1), "status": status,
                                 "data": None if bad else e["result"], "cost_usd": cost_usd(*use), "meta": meta}, ensure_ascii=False) + "\n")  # fmt: skip
    return count


def estimate(ps: list[Packet], thinking_tokens: int = 1500, answer_tokens: int = 1300) -> dict[str, Any]:
    """A rough cost before spending anything: about 3.5 bytes per token, no cache discount."""

    def usd(text_bytes: int, calls: int, out: int) -> float:
        return (text_bytes / 3.5 * PRICE["input"] + calls * out * PRICE["output"]) / 1e6

    base = len((packets.SYSTEM + packets.SCORES + json.dumps(packets.ANALYST_SCHEMA)).encode())
    facts, quant = (float(np.mean([len(t.encode()) for t in col])) for col in zip(*((p.facts, p.quant_facts) for p in ps)))
    out = thinking_tokens + answer_tokens
    one = {"claude_single": usd(int(base + facts), 1, out), "claude_quant_features": usd(int(base + facts + quant), 1, out), "claude_committee": usd(int(3 * (base + facts) + 2500), 3, int(out * 0.7))}
    return {"events": len(ps), "usd_per_event": {k: round(v, 4) for k, v in one.items()}, "usd_total": {k: round(v * len(ps), 2) for k, v in one.items()}, "assumed_output_tokens_per_call": out}


# --- scoring ---------------------------------------------------------------------------------------------------
def views(ps: list[Packet], quant: list[dict[str, Any]], answers: list[dict[str, Any]], costs: Costs = Costs()) -> dict[str, dict[str, dict[str, Any]]]:
    """provider -> packet -> {p: {h: [down, neutral, up]}, ret: {h: expected %}, buy, hold, stop, target, usd}."""
    out: dict[str, dict[str, dict[str, Any]]] = {"quant": {}}
    for q in quant:
        f = q["horizons"]
        out["quant"][q["packet_id"]] = {
            "p": {h: np.array([f[str(h)]["p_down"], f[str(h)]["p_neutral"], f[str(h)]["p_up"]]) / (f[str(h)]["p_down"] + f[str(h)]["p_neutral"] + f[str(h)]["p_up"]) for h in HORIZONS},
            "ret": {h: f[str(h)]["expected_gross_pct"] for h in HORIZONS}, "buy": bool(f[str(PRIMARY)]["score_clears_threshold"]), "hold": PRIMARY, "stop": None, "target": None, "usd": 0.0,
        }  # fmt: skip
    for r in answers:
        d = r["data"]
        if d is not None:
            out.setdefault(r["arm"], {})[r["packet_id"]] = {
                "p": {h: packets.probabilities(d[f"h{h}"]) for h in HORIZONS}, "ret": {h: float(d[f"h{h}"]["expected_return_pct"]) for h in HORIZONS}, "buy": d["decision"] == "BUY",
                "hold": int(d["hold_hours"]), "stop": float(d["stop_pct"]), "target": float(d["target_pct"]), "usd": float(r["cost_usd"]), "priced_in": d["priced_in_score"],
            }  # fmt: skip
    for arm in [k for k in out if k in ("gemma_single", "claude_single")]:
        out[f"{arm}+quant_consensus"] = {k: consensus(v, out["quant"][k]) for k, v in out[arm].items() if k in out["quant"]}
    return out


def consensus(a: dict[str, Any], q: dict[str, Any]) -> dict[str, Any]:
    """Deterministic: two independent forecasts, equal weight. BUY needs the analyst's BUY and a quantitative forecast
    that leans the same way at the primary horizon; any disagreement is NO_TRADE."""
    agree = a["buy"] and q["p"][PRIMARY][UP] > q["p"][PRIMARY][DOWN] and q["ret"][PRIMARY] > 0
    return {**a, "p": {h: (a["p"][h] + q["p"][h]) / 2 for h in HORIZONS}, "ret": {h: (a["ret"][h] + q["ret"][h]) / 2 for h in HORIZONS}, "buy": bool(agree)}


def planned_return(v: dict[str, Any], o: Outcomes, row: int, costs: Costs) -> float:
    """Result of the analyst's own plan. If stop and target were both touched, the stop counts."""
    gross, adverse, favorable = float(o.gross[row]), float(o.adverse[row]), float(o.favorable[row])
    if v["stop"] and adverse <= -v["stop"] / 100:
        gross = -v["stop"] / 100
    elif v["target"] and favorable >= v["target"] / 100:
        gross = v["target"] / 100
    return float(costs.net(np.array([gross]))[0])


def evaluate(panel: Panel, ps: list[Packet], quant: list[dict[str, Any]], prior: dict[int, np.ndarray], answers: list[dict[str, Any]], costs: Costs = Costs()) -> dict[str, Any]:
    o = {(a, h): outcomes(panel, a, h) for a in ASSETS for h in HORIZONS}
    gross = {h: np.array([o[p.asset, h].gross[p.row] for p in ps]) for h in HORIZONS}
    seen = views(ps, quant, answers, costs)
    row, asset = np.array([p.row for p in ps]), np.array([p.asset for p in ps])
    start, end = panel.row(START), panel.row(END) + 168
    res: dict[str, Any] = {"events": len(ps), "weeks": int(len(np.unique(row // 168))), "providers": {}, "paired_24h": {}, "answers": {}}
    for arm in sorted({r["arm"] for r in answers}):
        mine = [r for r in answers if r["arm"] == arm]
        res["answers"][arm] = {"asked": len(mine), "usable": sum(r["data"] is not None for r in mine), "usd": round(sum(r["cost_usd"] for r in mine), 4), "median_seconds": float(np.median([r["seconds"] for r in mine]))}
    loss: dict[str, np.ndarray] = {}
    names = ["class_frequencies", *sorted(seen)]
    for name in names:
        v: list[Any] = [None if name == "class_frequencies" else seen[name].get(p.id) for p in ps]
        have = np.array([name == "class_frequencies" or x is not None for x in v])
        answered = max(1, int(have.sum()))
        cell: dict[str, Any] = {"n": int(have.sum()), "horizons": {}}
        for h in HORIZONS:
            ok = have & np.isfinite(gross[h])
            k = np.flatnonzero(ok)
            if len(k) < 10:
                continue
            p = np.array([prior[h] if name == "class_frequencies" else v[i]["p"][h] for i in k])
            y = classes(gross[h][k], costs.round_trip)
            lean, moved = p[:, UP] - p[:, DOWN], y != 1
            called = moved & (lean != 0)
            c = {"n": len(k), "log_loss": round(log_loss(p, y), 4), "brier": round(brier(p, y), 4), "ece_up": round(ece(p[:, UP], y == UP, 5), 4),
                 "directional_accuracy": round(float(((lean > 0) == (y == UP))[called].mean()), 4) if called.any() else None, "directional_n": int(called.sum())}  # fmt: skip
            if name != "class_frequencies":
                c["rank_ic"] = round(spearman(np.array([v[i]["ret"][h] for i in k]), gross[h][k]), 4)
            cell["horizons"][f"{h}h"] = c
            if h == PRIMARY:
                loss[name] = np.full(len(ps), np.nan)
                loss[name][k] = -np.log(np.clip(p[np.arange(len(k)), y], 1e-12, 1))
                groups = {"asset": asset, "category": np.array([q.category for q in ps]), "regime": np.array([q.regime for q in ps]), "outlets": np.array(["two_or_more" if ";" in q.facts.split("Carried so far by:")[1].split("\n")[0] else "one" for q in ps])}
                cell["log_loss_24h_by"] = {g: {str(t): {"n": int((ok & (lab == t)).sum()), "log_loss": round(float(np.nanmean(loss[name][lab == t])), 4)} for t in np.unique(lab[ok]) if (ok & (lab == t)).sum() >= 10} for g, lab in groups.items()}
        if name != "class_frequencies":
            buy = np.array([bool(x and x["buy"]) for x in v])
            net = costs.net(gross[PRIMARY])
            plan = np.array([planned_return(x, o[p.asset, x["hold"]], p.row, costs) if x and x["buy"] else np.nan for p, x in zip(ps, v)])
            cell["buys"] = int(buy.sum())
            cell["coverage"] = round(float(buy.sum()) / answered, 4)
            cell["buy_precision_24h"] = round(float((net[buy] > 0).mean()), 4) if buy.any() else None
            cell["trades_24h"] = summarize(simulate(row, asset, buy, net, PRIMARY)[0], start, end)
            cell["own_plan_mean_net_pct"] = round(float(np.nanmean(plan)) * 100, 4) if buy.any() else None
            # Same number of picks for everyone: the quarter of events each provider likes best.
            score = np.array([x["ret"][PRIMARY] if x else -np.inf for x in v])
            top = np.zeros(len(ps), dtype=bool)
            top[np.argsort(-score, kind="stable")[: len(ps) // 4]] = True
            cell["top_quarter_24h"] = summarize(simulate(row, asset, top & have, net, PRIMARY)[0], start, end)
            usd = sum(x["usd"] for x in v if x)
            profit = float(np.nansum(net[buy])) * POSITION_EUR
            cell["economics"] = {"usd": round(usd, 4), "usd_per_forecast": round(usd / answered, 5), "net_eur_on_200_eur_positions": round(profit, 2), "net_eur_per_usd": round(profit / usd, 3) if usd else None}
        res["providers"][name] = cell
    pv = {}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :] if a in loss and b in loss]
    for a, b in pairs:
        both = np.isfinite(loss[a]) & np.isfinite(loss[b])
        d = loss[a][both] - loss[b][both]
        lo, hi, p_low = block_bootstrap_mean(d, row[both] // 168)
        key = f"{b} vs {a}"
        pv[key] = 2 * min(p_low, 1 - p_low)
        res["paired_24h"][key] = {"n": int(both.sum()), "log_loss_gain": round(float(d.mean()), 4), "ci90": [round(lo, 4), round(hi, 4)], "p_two_sided": round(pv[key], 4)}
    for key, adj in holm(pv).items():
        res["paired_24h"][key]["p_holm"] = round(adj, 4)
    return res


def _quant(root: Path, panel: Panel, ps: list[Packet]) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    path = root / "post_cutoff_quant.json"
    if not path.exists():
        q, prior = quant_answers(panel, ps)
        path.write_text(json.dumps({"answers": q, "prior": {str(h): v.tolist() for h, v in prior.items()}}), encoding="utf-8")
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["answers"], {int(h): np.array(v) for h, v in d["prior"].items()}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="claude_study")
    ap.add_argument("action", choices=["sample", "estimate", "gemma", "claude", "probe", "import", "evaluate"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--arm", choices=sorted(ARMS), default="claude_single")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", type=Path, default=None, help="Transcript folder of a Claude Code workflow run, for import")
    a = ap.parse_args(argv)
    sample, answers_file = a.root / "post_cutoff_packets.jsonl", a.root / "post_cutoff_answers.jsonl"
    if a.action == "sample":
        if sample.exists():
            raise SystemExit("The sample is already fixed; it is not drawn twice.")
        panel, stories = load_panel(a.root), load_stories(a.root / "stories.jsonl")
        both = [event_samples(stories, panel.start_hour, panel.n, c)[0] for c in (True, False)]
        ps = packets.historical(panel, stories, choose(both[0], both[1], panel.row(START), panel.row(END)))
        print(json.dumps({"packets": len(ps), "sha256": packets.save(ps, sample)}))
        return 0
    ps = packets.load(sample)
    if a.action == "estimate":
        print(json.dumps(estimate(ps), indent=1))
    elif a.action == "gemma":
        collect(ps[: a.limit], "gemma_single", answers_file, ask_gemma, lambda s: print(s, flush=True))
    elif a.action == "import":
        if a.run is None:
            ap.error("import needs --run")
        print(json.dumps(from_claude_code(ps, a.run, answers_file)))
    elif a.action in ("claude", "probe"):
        cfg = load_config(a.config).claude
        missing = blockers(cfg)
        if missing:
            print(json.dumps({"claude": "not available", "because": missing}, indent=1))
            return 2
        ledger = Ledger(a.root / "claude_ledger.db", cfg.max_budget_usd, cfg.max_tokens_per_event)
        try:
            provider = ClaudeProvider(cfg, ledger)

            def ask(p: Packet) -> dict[str, Any]:
                r = getattr(provider, ARMS[a.arm])(p)
                return {"status": r.status, "data": r.data, "cost_usd": r.cost_usd, "meta": r.meta}

            if a.action == "probe":
                for q in PROBES:
                    r = provider.probe(q)
                    print(json.dumps({"question": q, "status": r.status, "answer": r.data}, ensure_ascii=False))
            else:
                collect(ps[: a.limit], a.arm, answers_file, ask, lambda s: print(s, flush=True))
        except (BudgetExceeded, ClaudeUnavailable) as exc:
            print(json.dumps({"stopped": str(exc)}))
            return 3
        finally:
            print(json.dumps(ledger.summary()))
            ledger.close()
    else:
        panel = load_panel(a.root)
        quant, prior = _quant(a.root, panel, ps)
        print(json.dumps(evaluate(panel, ps, quant, prior, read(answers_file)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
