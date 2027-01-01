"""PAPER_AI_HYBRID_V1 in shadow mode.

What it does: each pass forecasts every asset and horizon, attaches forecasts to the verified events the live
strategy also sees, and appends everything to its own database before the outcome exists. Later passes add the
outcomes. What it cannot do: it opens the live experiment's database read-only, knows no paper account and has no
code path to the browser or to an order. ``EDGE_VALIDATED`` stays False until forward evidence meets the gates in
docs/AI_PREDICTION_PROTOCOL.md; until then every decision is NO_TRADE and the would-be trade is kept as a
hypothesis with its full sizing, so it can be scored.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from revolut_x_trader.config import AppConfig
from revolut_x_trader.evaluation.event_first import size_account_buy_order, size_account_sell_order
from revolut_x_trader.prediction import llm
from revolut_x_trader.prediction.datasets import ASSETS, FRED_SERIES, FRED_URL, FUNDING_URL, KLINES_URL, _get, _HEADERS
from revolut_x_trader.prediction.evaluation import DOWN, UP, Costs, block_bootstrap_mean, classes, log_loss, trades_needed
from revolut_x_trader.prediction.events import EventSample, Story
from revolut_x_trader.prediction.features import FRED_LAG_HOURS, HOUR, MARKET_FEATURES, Panel, bars_from_rows, hour_of, market_matrix, outcomes, regime
from revolut_x_trader.prediction.model import HorizonModel, load_artifact

STRATEGY = "PAPER_AI_HYBRID_V1"
EDGE_VALIDATED = False  # never flip this by hand: see docs/AI_PREDICTION_EVALUATION.md
PRIMARY_HORIZON = 24
LIVE_HOURS = 1000  # the longest feature window is 720 hours
MIN_FORWARD_TRADES = 50
MAX_QUOTE_AGE_SECONDS = 900

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY, made_at TEXT NOT NULL, entry_hour INTEGER NOT NULL, kind TEXT NOT NULL, event_id TEXT NOT NULL,
    asset TEXT NOT NULL, horizon_h INTEGER NOT NULL, raw_signal TEXT NOT NULL, decision TEXT NOT NULL,
    payload_json TEXT NOT NULL, previous_hash TEXT NOT NULL, hash TEXT NOT NULL,
    UNIQUE (entry_hour, kind, event_id, asset, horizon_h)
);
CREATE TABLE IF NOT EXISTS outcomes (
    prediction_id TEXT PRIMARY KEY REFERENCES predictions(id), resolved_at TEXT NOT NULL,
    gross REAL NOT NULL, net REAL NOT NULL, adverse REAL NOT NULL, favorable REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS hypothetical_positions (
    account TEXT NOT NULL, asset TEXT NOT NULL, opened_hour INTEGER NOT NULL, horizon_h INTEGER NOT NULL, quantity REAL NOT NULL,
    entry_price REAL NOT NULL, stop_price REAL NOT NULL, take_profit_price REAL NOT NULL, closed_hour INTEGER, exit_price REAL,
    exit_reason TEXT, PRIMARY KEY (account, asset, opened_hour)
);
CREATE TRIGGER IF NOT EXISTS predictions_are_final BEFORE UPDATE ON predictions BEGIN SELECT RAISE(ABORT, 'predictions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS predictions_stay BEFORE DELETE ON predictions BEGIN SELECT RAISE(ABORT, 'predictions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_are_final BEFORE UPDATE ON outcomes BEGIN SELECT RAISE(ABORT, 'outcomes are append-only'); END;
"""


def fetch_live_panel(now: Optional[float] = None) -> tuple[Panel, list[str]]:
    """Recent closed bars, funding and macro series from public endpoints. Missing optional inputs are named."""
    import csv
    import io

    import httpx

    t = now if now is not None else time.time()
    h1 = int(t // HOUR)
    start = h1 - LIVE_HOURS
    missing: list[str] = []
    with httpx.Client(timeout=30, headers=_HEADERS, follow_redirects=True) as c:

        def bars(symbol: str) -> Any:
            r = _get(c, KLINES_URL, {"symbol": symbol, "interval": "1h", "startTime": start * HOUR * 1000, "limit": 1000})
            r.raise_for_status()
            rows = np.array([[int(b[0]) // 1000, *(float(b[i]) for i in (1, 2, 3, 4, 7, 10))] for b in r.json() if int(b[6]) < t * 1000])
            return bars_from_rows(rows, start, LIVE_HOURS + 1)

        panel = Panel(start, LIVE_HOURS + 1, {a: bars(f"{a}EUR") for a in ASSETS}, {a: bars(f"{a}USDT") for a in ASSETS})
        for a in ASSETS:
            try:
                f = _get(c, FUNDING_URL, {"symbol": f"{a}USDT", "limit": 100}).json()
                panel.funding[a] = (np.array([x["fundingTime"] / 1000 for x in f]), np.array([float(x["fundingRate"]) for x in f]))
            except (RuntimeError, ValueError, KeyError, TypeError):
                missing.append(f"funding_{a}")
        since = datetime.fromtimestamp(t - 60 * 86400, timezone.utc).date().isoformat()
        for s in FRED_SERIES:
            try:
                rows = [x for x in list(csv.reader(io.StringIO(_get(c, FRED_URL, {"id": s, "cosd": since}).text)))[1:] if len(x) == 2 and x[1] not in (".", "")]
                panel.fred[s] = (np.array([hour_of(x[0] + "T00:00:00") + FRED_LAG_HOURS[s] for x in rows], dtype=float), np.array([float(x[1]) for x in rows]))
            except (RuntimeError, ValueError):
                missing.append(s)
    return panel, missing


def read_live_events(source_db: Path, now: float, max_age_hours: float) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Verified, fresh events, plus every fresh event V1 has judged, so both strategies answer for the same ones.
    An event V1 judged without naming a covered coin is forecast for BTC and marked. The connection cannot write."""
    skipped = {"unconfirmed": 0, "retracted": 0, "estimated_timestamp": 0, "stale_or_future": 0, "no_covered_asset": 0}
    con = sqlite3.connect(f"{source_db.resolve().as_uri()}?mode=ro", uri=True, timeout=15)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT id, headline, published_at, occurred_at, detected_at, confirmed, retracted, timestamp_estimated, affected_assets_json, highest_tier, source_reliability, independent_origins_json FROM news_events").fetchall()
        try:
            judged = {t[0] for t in con.execute("SELECT DISTINCT event_id FROM investment_theses")}
        except sqlite3.OperationalError:
            judged = set()
    finally:
        con.close()
    out = []
    for r in rows:
        if not r["confirmed"] and r["id"] not in judged:
            skipped["unconfirmed"] += 1
        elif r["retracted"]:
            skipped["retracted"] += 1
        elif r["timestamp_estimated"]:
            skipped["estimated_timestamp"] += 1
        else:
            try:
                ts = datetime.fromisoformat(str(r["published_at"] or r["occurred_at"]).replace("Z", "+00:00"))
            except ValueError:
                skipped["estimated_timestamp"] += 1
                continue
            age = now - (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).timestamp()
            assets = [a for a in json.loads(r["affected_assets_json"]) if a in ASSETS]
            if not 0 <= age <= max_age_hours * HOUR:
                skipped["stale_or_future"] += 1
            elif not assets and r["id"] not in judged:
                skipped["no_covered_asset"] += 1
            else:
                out += [{**dict(r), "asset": a, "age_h": round(age / HOUR, 2), "coin_named": bool(assets)} for a in assets or ["BTC"]]
    return out, skipped


def emergency_stopped(source_db: Path) -> bool:
    con = sqlite3.connect(f"{source_db.resolve().as_uri()}?mode=ro", uri=True, timeout=15)
    try:
        row = con.execute("SELECT value FROM system_state WHERE key = 'emergency_stop'").fetchone()
    finally:
        con.close()
    return bool(row and row[0] == "true")


def read_revolut_quotes(source_db: Path, now: float) -> dict[str, dict[str, Any]]:
    """Latest Revolut X bid/ask the experiment observed, if fresh. Never invented, never interpolated."""
    con = sqlite3.connect(f"{source_db.resolve().as_uri()}?mode=ro", uri=True, timeout=15)
    try:
        rows = con.execute("SELECT pair, timestamp, best_bid, best_ask FROM market_snapshots WHERE best_bid IS NOT NULL AND best_ask IS NOT NULL AND source = 'revolut_x_browser' ORDER BY timestamp").fetchall()
    finally:
        con.close()
    out: dict[str, dict[str, Any]] = {}
    for pair, ts, bid, ask in rows:
        age = now - datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        if pair.endswith("-EUR") and 0 <= age <= MAX_QUOTE_AGE_SECONDS:
            out[pair[:-4]] = {"bid": bid, "ask": ask, "observed_at": ts}
    return out


def explain(asset: str, x: np.ndarray, m: HorizonModel, f: dict[str, Any]) -> dict[str, list[str]]:
    """The three largest pushes for and against UP, straight from the coefficients: no story is invented."""
    w = np.array(m.weights)
    push = m.scale(x[None, :])[0] * (w[1:, UP] - w[1:, DOWN])
    order = np.argsort(push)

    def line(i: int) -> str:
        v = f"{x[i]:.4g}" if np.isfinite(x[i]) else "missing, training median used"
        return f"{MARKET_FEATURES[i]} = {v} (log-odds {push[i]:+.3f})"

    against = [line(i) for i in order[:3] if push[i] < 0]
    if f["expected_net_pct"] <= 0:
        against.append(f"expected net return {f['expected_net_pct']:+.3f}% does not cover the {f['cost_pct']:.2f}% round trip")
    return {"supporting": [line(i) for i in order[::-1][:3] if push[i] > 0], "challenging": against}


def committee_opinion(e: dict[str, Any], x: np.ndarray) -> dict[str, Any]:
    """Local Gemma analyst and committee, recorded for later scoring. It never influences the decision."""
    ts = datetime.fromisoformat(str(e["published_at"] or e["occurred_at"]).replace("Z", "+00:00")).timestamp()
    outlets = [str(o) for o in json.loads(e["independent_origins_json"] or "[]")] or ["unknown"]
    story = Story(e["id"], e["headline"], "", ts, ts, outlets, [ts] * len(outlets), [e["asset"]], [], 0.0, 0.0, False, False)
    market = llm.describe_market(e["asset"], x, None)
    return {"prompt_version": llm.PROMPT_VERSION, "model": llm.MODEL, **llm.analyse(EventSample(0, e["asset"], story, len(outlets)), market)}


class ShadowEngine:
    def __init__(self, config: AppConfig, artifact: Path, shadow_db: Path, source_db: Path, panel_source: Callable[[], tuple[Panel, list[str]]] = fetch_live_panel, clock: Callable[[], float] = time.time):
        if shadow_db.resolve() == source_db.resolve():
            raise ValueError("The shadow database must be separate from the experiment's database.")
        self.config, self.source_db, self.panel_source, self.clock = config, source_db, panel_source, clock
        self.models, self.model_hash = load_artifact(artifact)
        rules = config.dual_paper.execution_rules
        self.costs = Costs(fee_bps=rules.taker_fee_bps, slippage_bps=rules.slippage_bps)
        shadow_db.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(shadow_db, timeout=15)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    def close(self) -> None:
        self.db.close()

    # --- predict -------------------------------------------------------------------------------------------
    def _append(self, kind: str, event_id: str, asset: str, horizon: int, entry_hour: int, signal: str, decision: str, payload: dict[str, Any]) -> bool:
        if self.db.execute("SELECT 1 FROM predictions WHERE entry_hour=? AND kind=? AND event_id=? AND asset=? AND horizon_h=?", (entry_hour, kind, event_id, asset, horizon)).fetchone():
            return False
        last = self.db.execute("SELECT hash FROM predictions ORDER BY rowid DESC LIMIT 1").fetchone()
        prev = last["hash"] if last else ""
        body = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        made = datetime.fromtimestamp(self.clock(), timezone.utc).isoformat(timespec="seconds")
        digest = hashlib.sha256(f"{prev}|{made}|{entry_hour}|{kind}|{event_id}|{asset}|{horizon}|{signal}|{decision}|{body}".encode()).hexdigest()
        self.db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (digest[:20], made, entry_hour, kind, event_id, asset, horizon, signal, decision, body, prev, digest))
        return True

    def _plan_buy(self, asset: str, price: float, x: np.ndarray, f: dict[str, Any], entry_hour: int) -> dict[str, Any]:
        """Full order ticket for both account sizes using V1's sizing rules and limits."""
        stop = price * (1 - max(0.015, float(x[MARKET_FEATURES.index("atr_14h")]) * self.config.strategy.stop_loss_atr_multiplier))
        target = price * (1 + max(f["expected_favorable_pct"], 2 * (1 - stop / price) * 100) / 100)
        tickets = {}
        for name, acc in self.config.dual_paper.accounts.items():
            held = self.db.execute("SELECT asset, quantity, entry_price FROM hypothetical_positions WHERE account=? AND closed_hour IS NULL", (name,)).fetchall()
            closed = self.db.execute("SELECT quantity, entry_price, exit_price FROM hypothetical_positions WHERE account=? AND closed_hour IS NOT NULL", (name,)).fetchall()
            side = self.costs.side
            equity = acc.starting_capital_eur + sum(c["quantity"] * (c["exit_price"] * (1 - side) - c["entry_price"] * (1 + side)) for c in closed)
            exposure = sum(h["quantity"] * h["entry_price"] for h in held)
            mine = sum(h["quantity"] * h["entry_price"] for h in held if h["asset"] == asset)
            t = size_account_buy_order(
                account_id=name, account_cfg=acc, pair=f"{asset}-EUR", entry_price_eur=price, stop_loss_price_eur=stop, take_profit_price_eur=target,
                holding_horizon_hours=PRIMARY_HORIZON, current_equity_eur=equity, available_cash_eur=equity - exposure, current_total_exposure_eur=exposure,
                current_pair_exposure_eur=mine, current_event_exposure_eur=0.0, current_price_corr_exposure_eur=exposure, open_positions_count=len(held),
                qty_step=self.config.dual_paper.execution_rules.qty_steps.get(asset, 0.0001), min_order_eur=self.config.dual_paper.execution_rules.min_order_eur,
            )  # fmt: skip
            t["expected_net_return_pct"] = f["expected_net_pct"]
            if t["executable"] and mine == 0:
                self.db.execute("INSERT OR IGNORE INTO hypothetical_positions VALUES (?,?,?,?,?,?,?,?,NULL,NULL,NULL)", (name, asset, entry_hour, PRIMARY_HORIZON, t["quantity_base"], price, stop, target))
            tickets[name] = t
        return tickets

    def _manage_hypotheses(self, asset: str, price: float, hour: int, f: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """HOLD or SELL for hypothetical longs. Flat and bearish is simply no trade: nothing is ever shorted."""
        held = self.db.execute("SELECT rowid, * FROM hypothetical_positions WHERE asset=? AND closed_hour IS NULL", (asset,)).fetchall()
        if not held:
            return "NO_TRADE", {}
        signal, tickets = "HOLD", {}
        for h in held:
            if price <= h["stop_price"]:
                why = "stop loss reached"
            elif price >= h["take_profit_price"]:
                why = "take profit reached"
            elif hour >= h["opened_hour"] + h["horizon_h"]:
                why = "prediction horizon ended"
            elif f["expected_gross_pct"] < -f["cost_pct"]:
                why = f"forecast turned to {f['expected_gross_pct']:+.2f}%"
            else:
                tickets[h["account"]] = {"decision": "HOLD", "quantity_base": h["quantity"], "entry_price_eur": h["entry_price"]}
                continue
            step = self.config.dual_paper.execution_rules.qty_steps.get(asset, 0.0001)
            tickets[h["account"]] = size_account_sell_order(h["account"], f"{asset}-EUR", h["quantity"], h["entry_price"], price, 1.0, step, why)
            self.db.execute("UPDATE hypothetical_positions SET closed_hour=?, exit_price=?, exit_reason=? WHERE rowid=?", (hour, price, why, h["rowid"]))
            signal = "SELL"
        return signal, tickets

    def predict(self, panel: Panel, missing: list[str], opinions: Optional[Callable[[dict[str, Any], np.ndarray], Optional[dict[str, Any]]]] = None) -> dict[str, Any]:
        now = self.clock()
        row = int(now // HOUR) - panel.start_hour  # bars closed by the last full hour
        entry_hour = int(-(-now // HOUR))  # outcomes start at the NEXT hourly open, after this record exists
        if not 0 < row < panel.n:
            raise ValueError("The price panel does not reach the current hour.")
        quotes = read_revolut_quotes(self.source_db, now)
        events, skipped = read_live_events(self.source_db, now, self.config.news.max_event_age_hours)
        reg = {1: "bull", 0: "sideways", -1: "bear"}[int(regime(panel)[row])]
        written, stale = 0, []
        feats: dict[str, np.ndarray] = {}
        forecasts: dict[str, dict[int, dict[str, Any]]] = {}
        for a in ASSETS:
            x = market_matrix(panel, a)[row]
            price = float(panel.eur[a].close[row - 1])
            if not (np.isfinite(price) and np.isfinite(x[MARKET_FEATURES.index("vol_168h")]) and np.isfinite(x[MARKET_FEATURES.index("ret_1h")])):
                stale.append(a)  # no fresh bar means no forecast, not a guess
                continue
            feats[a] = x
            forecasts[a] = {h: m.forecast(x, self.costs) for h, m in self.models.items()}
            for h, f in forecasts[a].items():
                # One set of forecasts per entry hour: a second pass in the same hour must not touch the hypotheses.
                if self.db.execute("SELECT 1 FROM predictions WHERE entry_hour=? AND kind='grid' AND asset=? AND horizon_h=?", (entry_hour, a, h)).fetchone():
                    continue
                signal = "NO_TRADE"
                tickets: dict[str, Any] = {}
                if h == PRIMARY_HORIZON:
                    signal, tickets = self._manage_hypotheses(a, price, entry_hour, f)
                    if signal == "NO_TRADE" and f["score_clears_threshold"]:
                        tickets = self._plan_buy(a, price, x, f, entry_hour)
                        signal = "BUY" if any(t["executable"] for t in tickets.values()) else "NO_TRADE"
                elif f["score_clears_threshold"]:
                    signal = "BUY"
                written += self._append("grid", "", a, h, entry_hour, signal, signal if EDGE_VALIDATED else "NO_TRADE", {
                    "strategy": STRATEGY, "model": self.model_hash, "pair": f"{a}-EUR", "reference_price_eur": price, "reference_source": "binance_eur_close",
                    "revolut_x_quote": quotes.get(a), "regime": reg, "missing_inputs": missing, **f, **explain(a, x, self.models[h], f), "tickets": tickets,
                    "invalidated_if": ["a later forecast for the same horizon turns negative", "price reaches the stop in the ticket", "the horizon ends"],
                    "decision_reason": "Forward evidence has not validated an edge; the raw signal is recorded as a hypothesis only.",
                    "features": {k: (None if not np.isfinite(v) else round(float(v), 6)) for k, v in zip(MARKET_FEATURES, x)},
                })  # fmt: skip
        for e in events:
            a = e["asset"]
            if a not in feats or self.db.execute("SELECT 1 FROM predictions WHERE kind='event' AND event_id=? AND asset=?", (e["id"], a)).fetchone():
                continue
            view = opinions(e, feats[a]) if opinions else None
            for h, f in forecasts[a].items():
                written += self._append("event", e["id"], a, h, entry_hour, "BUY" if f["score_clears_threshold"] else "NO_TRADE", "NO_TRADE", {
                    "strategy": STRATEGY, "model": self.model_hash, "pair": f"{a}-EUR", "headline": e["headline"], "published_at": e["published_at"],
                    "first_observed_at": e["detected_at"], "event_age_h": e["age_h"], "confirmed": bool(e["confirmed"]), "coin_named": e["coin_named"], "regime": reg, **f, "llm_opinion_not_used": view,
                })  # fmt: skip
        self.db.commit()
        return {"written": written, "events_considered": len(events), "events_skipped": skipped, "assets_without_fresh_bars": stale, "missing_inputs": missing}

    # --- resolve and report --------------------------------------------------------------------------------
    def resolve(self, panel: Panel) -> int:
        n = 0
        cache: dict[tuple[str, int], Any] = {}
        stamp = datetime.fromtimestamp(self.clock(), timezone.utc).isoformat(timespec="seconds")
        for p in self.db.execute("SELECT id, asset, horizon_h, entry_hour FROM predictions WHERE id NOT IN (SELECT prediction_id FROM outcomes)").fetchall():
            i = p["entry_hour"] - panel.start_hour
            if not 0 <= i < panel.n:
                continue
            key = (p["asset"], p["horizon_h"])
            o = cache.setdefault(key, outcomes(panel, *key))
            if np.isfinite(o.gross[i]):
                g = float(o.gross[i])
                self.db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?)", (p["id"], stamp, g, float(self.costs.net(np.array([g]))[0]), float(o.adverse[i]), float(o.favorable[i])))
                n += 1
        self.db.commit()
        return n

    def verify_chain(self) -> bool:
        """True when no stored prediction was altered, inserted or removed after the fact."""
        prev = ""
        for r in self.db.execute("SELECT * FROM predictions ORDER BY rowid"):
            text = f"{prev}|{r['made_at']}|{r['entry_hour']}|{r['kind']}|{r['event_id']}|{r['asset']}|{r['horizon_h']}|{r['raw_signal']}|{r['decision']}|{r['payload_json']}"
            if r["previous_hash"] != prev or hashlib.sha256(text.encode()).hexdigest() != r["hash"]:
                return False
            prev = r["hash"]
        return True

    def _v1_decisions(self) -> dict[str, dict[str, Any]]:
        con = sqlite3.connect(f"{self.source_db.resolve().as_uri()}?mode=ro", uri=True, timeout=15)
        try:
            rows = con.execute("SELECT event_id, pair, committee_decision, status, net_expected_value_pct, created_at FROM investment_theses ORDER BY created_at").fetchall()
        except sqlite3.OperationalError:
            rows = []
        finally:
            con.close()
        return {r[0]: {"pair": r[1], "decision": r[2], "status": r[3], "net_ev_pct": r[4], "created_at": r[5]} for r in rows}

    def report(self) -> dict[str, Any]:
        rows = self.db.execute("SELECT p.*, o.gross, o.net FROM predictions p LEFT JOIN outcomes o ON o.prediction_id = p.id ORDER BY p.rowid").fetchall()
        by_h: dict[str, Any] = {}
        for h in sorted(self.models):
            done = [r for r in rows if r["horizon_h"] == h and r["kind"] == "grid" and r["gross"] is not None]
            cell: dict[str, Any] = {"resolved": len(done)}
            if len(done) >= 30:
                pay = [json.loads(r["payload_json"]) for r in done]
                p = np.array([[x["p_down"], x["p_neutral"], x["p_up"]] for x in pay])
                y = classes(np.array([r["gross"] for r in done]), self.costs.round_trip)
                freq = np.tile((np.bincount(y, minlength=3) + 1) / (len(y) + 3), (len(y), 1))
                cell |= {"log_loss": round(log_loss(p / p.sum(1, keepdims=True), y), 4), "log_loss_in_hindsight_frequencies": round(log_loss(freq, y), 4)}
            buys = [r for r in done if r["raw_signal"] == "BUY"]
            if buys:
                net = np.array([r["net"] for r in buys])
                lo, hi, pv = block_bootstrap_mean(net, np.array([r["entry_hour"] // 168 for r in buys]))
                cell |= {"raw_buys": len(buys), "mean_net_pct": round(float(net.mean()) * 100, 4), "ci90_pct": [round(lo * 100, 3), round(hi * 100, 3)], "p_value": round(pv, 4)}
            by_h[f"{h}h"] = cell
        v1 = self._v1_decisions()
        same = []
        for r in rows:
            if r["kind"] == "event" and r["horizon_h"] == PRIMARY_HORIZON:
                v = v1.get(r["event_id"])
                same.append({
                    "event_id": r["event_id"], "asset": r["asset"], "made_at": r["made_at"], "hybrid_signal": r["raw_signal"],
                    "v1_decision": v["decision"] if v else "NOT_ANALYSED", "v1_pair": v["pair"] if v else None, "v1_at": v["created_at"] if v else None,
                    "v1_net_ev_pct": v["net_ev_pct"] if v else None,
                    "net_24h_pct": round(r["net"] * 100, 3) if r["net"] is not None else None,
                })  # fmt: skip
        n = by_h.get(f"{PRIMARY_HORIZON}h", {}).get("raw_buys", 0)
        return {
            "strategy": STRATEGY, "edge_validated": EDGE_VALIDATED, "predictions": len(rows), "resolved": sum(r["gross"] is not None for r in rows),
            "record_intact": self.verify_chain(), "by_horizon": by_h, "same_events_as_v1": same,
            "evidence": "INSUFFICIENT" if n < MIN_FORWARD_TRADES else "REVIEW_AGAINST_PROTOCOL",
            "needed": {"resolved_raw_buys_24h": MIN_FORWARD_TRADES, "independent_trades_to_prove_0.3pct_edge": trades_needed(0.3, 3.0)},
        }  # fmt: skip
