"""PAPER_CLAUDE_OPUS_V1: Claude Opus 5.6 forecasting live events, recorded before the outcome exists.

It is separate from PAPER_AI_HYBRID_V1 in every way that matters: its own command, its own database and its own
budget. If Claude is unavailable this command records nothing and says why; the hybrid shadow never notices.
It reads the experiment's database read-only and has no path to a paper account, the browser or an order.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from revolut_x_trader.config import AppConfig
from revolut_x_trader.prediction import packets, shadow
from revolut_x_trader.prediction.claude import BudgetExceeded, ClaudeProvider, ClaudeUnavailable, Reply
from revolut_x_trader.prediction.evaluation import HORIZONS, UP, block_bootstrap_mean, brier, classes, log_loss
from revolut_x_trader.prediction.features import HOUR, MARKET_FEATURES, Panel, market_matrix, regime
from revolut_x_trader.prediction.packets import Packet

STRATEGY = "PAPER_CLAUDE_OPUS_V1"
EDGE_VALIDATED = False  # see the last section of docs/CLAUDE_OPUS_PROTOCOL.md
MIN_EVENTS, MIN_BUYS, MIN_WEEKS = 200, 50, 12


def _time(text: str) -> float:
    d = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


class ClaudeShadow(shadow.ShadowEngine):
    """Reuses the append-only, hash-chained record and the outcome scoring of the hybrid shadow."""

    def _earlier(self, asset: str, now: float, skip: str) -> list[tuple[float, str]]:
        con = sqlite3.connect(f"{self.source_db.resolve().as_uri()}?mode=ro", uri=True, timeout=15)
        try:
            rows = con.execute("SELECT id, headline, published_at, occurred_at, affected_assets_json FROM news_events WHERE retracted = 0 AND timestamp_estimated = 0").fetchall()
        finally:
            con.close()
        found = []
        for key, headline, published, occurred, assets in rows:
            try:
                ts = _time(str(published or occurred))
            except ValueError:
                continue
            if key != skip and asset in json.loads(assets) and now - 48 * HOUR <= ts <= now:
                found.append((ts, headline))
        return sorted(found, reverse=True)[:6]

    def packet(self, panel: Panel, e: dict[str, Any], now: float) -> Optional[Packet]:
        a, row = e["asset"], int(now // HOUR) - panel.start_hour
        x = market_matrix(panel, a)[row]
        price = float(panel.eur[a].close[row - 1])
        if not (np.isfinite(price) and np.isfinite(x[MARKET_FEATURES.index("vol_168h")]) and np.isfinite(x[MARKET_FEATURES.index("ret_1h")])):
            return None
        ts = _time(str(e["published_at"] or e["occurred_at"]))
        close, first = panel.usdt[a].close, int(ts // HOUR) - panel.start_hour
        moved = float(close[row - 1] / close[first - 1] - 1) * 100 if 0 < first < row else None
        outlets = [(str(o), ts) for o in json.loads(e["independent_origins_json"] or "[]")] or [("unknown outlet", ts)]
        return packets.build(f"{e['id']}|{a}", a, row, now, price, x, int(regime(panel)[row]), e["headline"], "", ts, outlets, "live", self._earlier(a, now, e["id"]), moved)

    def ask(self, panel: Panel, provider: ClaudeProvider) -> dict[str, Any]:
        """One forecast per fresh event, newest first. Never raises because of Claude: the reason is returned."""
        cfg, now = self.config.claude, self.clock()
        events, skipped = shadow.read_live_events(self.source_db, now, cfg.max_event_age_hours)
        arms: dict[str, Callable[[Packet], Reply]] = {"claude_single": provider.single}
        if cfg.committee:
            arms["claude_committee"] = provider.committee
        out: dict[str, Any] = {"written": 0, "events_fresh": len(events), "events_skipped": skipped, "unusable_answers": [], "stopped": None}
        asked = 0
        for e in sorted(events, key=lambda v: float(v["age_h"])):
            if asked >= cfg.max_events_per_pass:
                break
            p = self.packet(panel, e, now)
            if p is None or provider.ledger.attempted(p.id):
                continue
            asked += 1
            quant = {h: m.forecast(market_matrix(panel, p.asset)[p.row], self.costs) for h, m in self.models.items()}
            try:
                for arm, call in arms.items():
                    r = call(p)
                    if r.data is None:
                        out["unusable_answers"].append({"event_id": e["id"], "arm": arm, "status": r.status})
                        continue
                    out["written"] += self._record(arm, e, p, packets.complete(p, r.data, self.config, self.costs), r, quant)
            except (BudgetExceeded, ClaudeUnavailable) as exc:
                out["stopped"] = str(exc)
                break
        self.db.commit()
        return out

    def _record(self, arm: str, e: dict[str, Any], p: Packet, f: dict[str, Any], r: Reply, quant: dict[int, dict[str, Any]]) -> int:
        entry_hour = int(-(-self.clock() // HOUR))  # after the answer: outcomes start at the next hourly open
        q = quant[shadow.PRIMARY_HORIZON]
        agrees = f["decision"] == "BUY" and q["p_up"] > q["p_down"] and q["expected_gross_pct"] > 0
        n = 0
        for h in HORIZONS:
            main = h == shadow.PRIMARY_HORIZON
            n += self._append(arm, e["id"], p.asset, h, entry_hour, f["decision"], f["decision"] if EDGE_VALIDATED else "NO_TRADE", {
                "strategy": STRATEGY, "pair": f["pair"], "headline": e["headline"], **f["horizons"][str(h)], "hold_hours": f["hold_hours"], "regime": p.regime, "usage": r.meta, "cost_usd": r.cost_usd,
                "quant_forecast": quant[h], "consensus_signal": "BUY" if agrees else "NO_TRADE", **({"forecast": f, "packet": p.facts} if main else {}),
                "decision_reason": "No validated edge: the view is stored as a hypothesis and never acted on.",
            })  # fmt: skip
        return n

    def report(self) -> dict[str, Any]:
        rows = self.db.execute("SELECT p.*, o.net, o.gross FROM predictions p LEFT JOIN outcomes o ON o.prediction_id = p.id ORDER BY p.rowid").fetchall()
        out: dict[str, Any] = {"strategy": STRATEGY, "edge_validated": EDGE_VALIDATED, "record_intact": self.verify_chain(), "arms": {}}
        ready = False
        for arm in sorted({r["kind"] for r in rows}):
            cell: dict[str, Any] = {}
            for h in HORIZONS:
                done = [(r, json.loads(r["payload_json"])) for r in rows if r["kind"] == arm and r["horizon_h"] == h and r["gross"] is not None]
                cell[f"{h}h"] = {"resolved": len(done)}
                if len(done) < 30:
                    continue
                y = classes(np.array([r["gross"] for r, _ in done]), self.costs.round_trip)
                week = np.array([r["entry_hour"] // 168 for r, _ in done])
                p, q = (np.array([[v["p_down"], v["p_neutral"], v["p_up"]] for v in col]) for col in ([v for _, v in done], [v["quant_forecast"] for _, v in done]))
                p, q = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
                i = np.arange(len(y))
                lo, hi, _ = block_bootstrap_mean(np.log(p[i, y]) - np.log(q[i, y]), week)
                cell[f"{h}h"] |= {"log_loss": round(log_loss(p, y), 4), "brier": round(brier(p, y), 4), "quant_log_loss": round(log_loss(q, y), 4), "gain_over_quant_ci90": [round(lo, 4), round(hi, 4)], "up_share": round(float((y == UP).mean()), 3)}
                buys = [(r, v) for r, v in done if r["raw_signal"] == "BUY"]
                if buys:
                    cell[f"{h}h"] |= {"buys": len(buys), "buy_precision": round(float(np.mean([r["net"] > 0 for r, _ in buys])), 3), "mean_net_pct": round(float(np.mean([r["net"] for r, _ in buys])) * 100, 4)}
                if h == shadow.PRIMARY_HORIZON:
                    ready |= len(done) >= MIN_EVENTS and len(buys) >= MIN_BUYS and len(set(week.tolist())) >= MIN_WEEKS
            out["arms"][arm] = cell
        return out | {"evidence": "REVIEW_AGAINST_PROTOCOL" if ready else "INSUFFICIENT", "needed": {"resolved_events_24h": MIN_EVENTS, "buys_24h": MIN_BUYS, "weeks": MIN_WEEKS}}


def open_shadow(config: AppConfig, shadow_db: Path, source_db: Path, **kw: Any) -> ClaudeShadow:
    return ClaudeShadow(config, Path(shadow.__file__).with_name("shadow_model_v1.json"), shadow_db, source_db, **kw)
