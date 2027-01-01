"""Chronological model comparison. Needs scikit-learn and LightGBM, which the trading runtime does not.

``validate`` scores every candidate on the 2023-2025 folds. ``holdout`` refuses to run until a selection file
has been frozen, so 2026 cannot influence any choice. See docs/AI_PREDICTION_PROTOCOL.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from revolut_x_trader.prediction.datasets import ASSETS
from revolut_x_trader.prediction.evaluation import (
    DOWN, UP, Costs, Fold, Trades, brier, classes, daily_returns, ece, log_loss, quarterly_folds, simulate, summarize,
)  # fmt: skip
from revolut_x_trader.prediction.events import EVENT_FEATURES, EventSample, Story, event_row_features, news_flow
from revolut_x_trader.prediction.features import MARKET_FEATURES, Panel, market_matrix, outcomes, regime

BASE, STRESS = Costs(), Costs(fee_bps=9, spread_bps=12, slippage_bps=5)
TRAIN_START = "2022-02-01T00:00:00"
VALID_Q = [f"{y}-{m:02d}-01T00:00:00" for y in (2023, 2024, 2025) for m in (1, 4, 7, 10)] + ["2026-01-01T00:00:00"]
HOLD_Q = ["2026-01-01T00:00:00", "2026-04-01T00:00:00", "2026-07-01T00:00:00", "2026-10-01T00:00:00", "2026-12-25T00:00:00"]
COVERAGE = (1.0, 0.2, 0.1, 0.05)
N_MARKET = len(MARKET_FEATURES)
VOL = MARKET_FEATURES.index("vol_168h")


@dataclass
class Samples:
    name: str
    row: np.ndarray
    asset: np.ndarray  # index into ASSETS
    x: np.ndarray
    columns: list[str]
    titles: list[str]

    def pick(self, inputs: str) -> np.ndarray:
        """Column mask for market / news / both. Asset identity always stays in."""
        c = np.array(self.columns)
        ident = np.char.startswith(c, "is_")
        news = np.array([x in EVENT_FEATURES for x in c])
        return {"market": ~news, "news": news | ident, "both": np.ones(len(c), bool)}[inputs]


def grid_samples(panel: Panel, stories: list[Story], start: str = TRAIN_START, step: int = 4) -> Samples:
    lo = panel.row(start)
    rows = np.array([r for r in range(lo, panel.n) if (panel.start_hour + r) % step == 0])
    parts = [np.column_stack([market_matrix(panel, a)[rows], news_flow(stories, a, panel.start_hour, panel.n)[rows]]) for a in ASSETS]
    cols = [*MARKET_FEATURES, *(c for c in EVENT_FEATURES if c.startswith("flow"))]
    s = Samples("grid", np.tile(rows, len(ASSETS)), np.repeat(np.arange(len(ASSETS)), len(rows)), np.vstack(parts), cols, [])
    order = np.lexsort((s.asset, s.row))
    return Samples(s.name, s.row[order], s.asset[order], s.x[order], cols, [])


def story_samples(panel: Panel, stories: list[Story], events: list[EventSample], name: str = "events", start: str = TRAIN_START) -> Samples:
    """One row per (hour, asset). Stories actionable in the same hour share one label, so they share one row."""
    mkt = {a: market_matrix(panel, a) for a in ASSETS}
    flow = {a: news_flow(stories, a, panel.start_hour, panel.n) for a in ASSETS}
    groups: dict[tuple[int, int], list[EventSample]] = {}
    for e in events:
        if e.row >= panel.row(start):
            groups.setdefault((e.row, ASSETS.index(e.asset)), []).append(e)
    keys = sorted(groups)
    x = np.array([[*mkt[ASSETS[a]][r], *np.mean([event_row_features(e, panel.start_hour) for e in groups[r, a]], axis=0), *flow[ASSETS[a]][r]] for r, a in keys])
    titles = [" . ".join(e.story.title for e in groups[k]) for k in keys]
    return Samples(name, np.array([r for r, _ in keys]), np.array([a for _, a in keys]), x, [*MARKET_FEATURES, *EVENT_FEATURES], titles)


# --- models: fit(X, y, titles) -> predict(X, titles) -> (n, 3) probabilities ---------------------------------
Predict = Callable[[np.ndarray, list[str]], np.ndarray]


def _full(model: Any, p: np.ndarray) -> np.ndarray:
    out = np.full((len(p), 3), 1e-6)
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out / out.sum(1, keepdims=True)


def _prep(x: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Median fill and scaling learned from the training rows only."""
    with np.errstate(all="ignore"):
        med = np.nan_to_num(np.nanmedian(x, axis=0))
        z = np.where(np.isfinite(x), x, med)
        mu, sd = z.mean(0), z.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return lambda v: np.clip((np.where(np.isfinite(v), v, med) - mu) / sd, -5, 5)


def fit_logistic(x: np.ndarray, y: np.ndarray, titles: list[str]) -> Predict:
    from sklearn.linear_model import LogisticRegression

    prep = _prep(x)
    m = LogisticRegression(alpha=100.0, solver="newton-cholesky", max_iter=100).fit(prep(x), y)
    return lambda v, _t: _full(m, m.predict_proba(prep(v)))


def fit_forest(x: np.ndarray, y: np.ndarray, titles: list[str]) -> Predict:
    from sklearn.ensemble import RandomForestClassifier

    prep = _prep(x)
    m = RandomForestClassifier(150, min_samples_leaf=max(20, len(y) // 100), max_features="sqrt", max_samples=0.5, n_jobs=4, random_state=7).fit(prep(x), y)
    return lambda v, _t: _full(m, m.predict_proba(prep(v)))


def fit_lgbm(x: np.ndarray, y: np.ndarray, titles: list[str]) -> Predict:
    import lightgbm as lgb

    m = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=max(20, len(y) // 100), subsample=0.7, subsample_freq=1,
        colsample_bytree=0.5, reg_lambda=10.0, n_jobs=4, random_state=7, verbose=-1, deterministic=True, force_row_wise=True,
    ).fit(x, y)  # fmt: skip
    return lambda v, _t: _full(m, np.asarray(m.booster_.predict(v)))


def fit_text(x: np.ndarray, y: np.ndarray, titles: list[str]) -> Predict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
    m = LogisticRegression(alpha=3.0, max_iter=400).fit(vec.fit_transform(titles), y)
    return lambda _v, t: _full(m, m.predict_proba(vec.transform(t)))


FITTERS: dict[str, Callable[[np.ndarray, np.ndarray, list[str]], Predict]] = {
    "logistic": fit_logistic, "forest": fit_forest, "lgbm": fit_lgbm, "text": fit_text,
}  # fmt: skip


@dataclass
class Oof:
    p: np.ndarray  # class probabilities, NaN outside the test folds
    prior: np.ndarray  # training class frequencies for the same rows
    expected: np.ndarray  # expected gross return
    fold: np.ndarray  # -1 outside the test folds


def walk_forward(panel: Panel, s: Samples, gross: np.ndarray, horizon: int, folds: list[Fold], fit: Callable[[np.ndarray, np.ndarray, list[str]], Predict], mask: np.ndarray) -> Oof:
    n = len(s.row)
    out = Oof(np.full((n, 3), np.nan), np.full((n, 3), np.nan), np.full(n, np.nan), np.full(n, -1))
    sigma = s.x[:, VOL] * np.sqrt(horizon)
    y = classes(gross, BASE.round_trip)
    usable = np.isfinite(gross) & np.isfinite(sigma) & (sigma > 0)
    for k, f in enumerate(folds):
        tr = np.flatnonzero(usable & (s.row < f.train_end))
        te = np.flatnonzero(np.isfinite(sigma) & (s.row >= f.test_start) & (s.row < f.test_end))
        if len(tr) < 200 or not len(te):
            continue
        predict = fit(s.x[tr][:, mask], y[tr], [s.titles[i] for i in tr] if s.titles else [])
        p = predict(s.x[te][:, mask], [s.titles[i] for i in te] if s.titles else [])
        # Class means are learned in units of each asset's own volatility, then rescaled to today's.
        unit = gross[tr] / sigma[tr]
        means = np.array([unit[y[tr] == c].mean() if np.any(y[tr] == c) else 0.0 for c in range(3)])
        out.p[te], out.fold[te] = p, k
        out.prior[te] = np.bincount(y[tr], minlength=3) / len(tr)
        out.expected[te] = (p @ means) * sigma[te]
    return out


def average(parts: list[Oof]) -> Oof:
    return Oof(np.mean([o.p for o in parts], 0), parts[0].prior, np.mean([o.expected for o in parts], 0), parts[0].fold)


def signals(o: Oof, coverage: float, adaptive: bool = False, recent: int = 2) -> np.ndarray:
    """Buy when the expected net return is positive and the score beats the (1 - coverage) quantile of the
    model's own EARLIER folds (all of them, or only the last ``recent`` when adaptive). Fold 0 never trades."""
    score = o.expected - BASE.round_trip
    sig = np.zeros(len(score), bool)
    for k in range(1, int(o.fold.max()) + 1):
        now = o.fold == k
        past = score[(o.fold >= (max(0, k - recent) if adaptive else 0)) & (o.fold < k)]
        if len(past):
            sig[now] = (score[now] > 0) & (score[now] >= np.quantile(past, 1 - coverage))
    return sig


def score(s: Samples, gross: np.ndarray, horizon: int, o: Oof, sig: np.ndarray, start: int, end: int, folds: list[Fold]) -> dict[str, Any]:
    use = (o.fold >= 0) & np.isfinite(gross)
    y = classes(gross, BASE.round_trip)
    pr = np.where(np.isfinite(o.expected), o.expected, -np.inf)
    tr, skipped = simulate(s.row, s.asset, sig, BASE.net(gross), horizon, pr)
    ts, _ = simulate(s.row, s.asset, sig, STRESS.net(gross), horizon, pr)
    res = summarize(tr, start, end)
    per = [float(tr.net[(tr.row >= f.test_start) & (tr.row < f.test_end)].sum()) for f in folds if f.test_start >= start]
    res |= {
        "stress_mean_net_pct": round(float(ts.net.mean()) * 100, 4) if len(ts.net) else None,
        "quarters_positive": round(float(np.mean([x > 0 for x in per])), 3) if per else None,
        "coverage": round(float(sig[use].mean()), 4) if use.any() else 0.0,
        "log_loss": round(log_loss(o.p[use], y[use]), 5),
        "log_loss_prior": round(log_loss(o.prior[use], y[use]), 5),
        "brier": round(brier(o.p[use], y[use]), 5),
        "brier_prior": round(brier(o.prior[use], y[use]), 5),
        "ece_up": round(ece(o.p[use, UP], y[use] == UP), 4),
        "directional_accuracy": round(float(np.mean((o.p[use, UP] > o.p[use, DOWN]) == (gross[use] > 0))), 4),
        "up_rate": round(float(np.mean(gross[use] > 0)), 4),
        "samples": int(use.sum()),
        "skipped": skipped,
    }
    return res


def breakdown(panel: Panel, tr: Trades) -> dict[str, Any]:
    reg = regime(panel, tr.row)

    def cell(m: np.ndarray) -> dict[str, Any]:
        return {"trades": int(m.sum()), "mean_net_pct": round(float(tr.net[m].mean()) * 100, 4) if m.any() else None}

    return {
        "asset": {a: cell(tr.asset == i) for i, a in enumerate(ASSETS)},
        "regime": {n: cell(reg == v) for n, v in (("bull", 1), ("sideways", 0), ("bear", -1))},
    }


def buy_and_hold(panel: Panel, start: int, end: int, exposure: float = 0.6) -> dict[str, Any]:
    """Equal weight in all four assets at the exposure three full positions would use, one entry and one exit."""
    daily = np.zeros((end - start) // 24)
    for a in ASSETS:
        px = panel.eur[a].open[start : end + 1 : 24].copy()
        for i in range(1, len(px)):  # a missing hour carries the last price for valuation only
            px[i] = px[i] if np.isfinite(px[i]) else px[i - 1]
        r = np.diff(px) / px[:-1]
        daily[: len(r)] += exposure / len(ASSETS) * r[: len(daily)]
    daily[0] -= exposure * BASE.side
    daily[-1] -= exposure * BASE.side
    sd, dn = daily.std(), float(np.sqrt(np.mean(np.minimum(daily, 0) ** 2)))
    eq = np.cumprod(1 + daily)
    return {
        "account_return_pct": round(float(eq[-1] - 1) * 100, 3),
        "max_drawdown_pct": round(float(np.max(1 - eq / np.maximum.accumulate(eq))) * 100, 3),
        "sharpe": round(float(daily.mean() / sd * np.sqrt(365)), 3),
        "sortino": round(float(daily.mean() / dn * np.sqrt(365)), 3),
    }


def eligible(r: dict[str, Any]) -> list[str]:
    """Reasons a candidate fails the validation gates; empty means eligible."""
    why = []
    if r["trades"] < 100:
        why.append("fewer than 100 trades")
    if not (r["stress_mean_net_pct"] or 0) > 0:
        why.append("loses money at stress cost")
    if (r["quarters_positive"] or 0) < 0.6:
        why.append("positive in under 60% of quarters")
    if not r["log_loss"] < r["log_loss_prior"]:
        why.append("probabilities no better than class frequencies")
    return why


def fold_rows(panel: Panel, quarters: list[str], horizon: int) -> list[Fold]:
    return quarterly_folds([panel.row(q) for q in quarters], [q[:7] for q in quarters[:-1]], horizon)


def run(panel: Panel, sets: dict[str, Samples], horizons: list[int], out: Path, holdout: bool = False, only: Optional[set[str]] = None, log: Callable[[str], None] = print) -> None:
    """Writes one JSON line per configuration, plus the daily returns needed for the deflated Sharpe ratio.
    ``only`` restricts the run to frozen configuration keys (the finalists on the holdout)."""
    if holdout and not (out.parent / "selection.json").exists():
        raise RuntimeError("The holdout stays closed until selection.json has been frozen.")
    quarters = VALID_Q + HOLD_Q[1:] if holdout else VALID_Q
    with out.open("a", encoding="utf-8") as fh:
        for h in horizons:
            folds = fold_rows(panel, quarters, h)
            hold0 = panel.row(HOLD_Q[0])
            start, end = (hold0, panel.row(HOLD_Q[-1])) if holdout else (folds[1].test_start, folds[-1].test_end)
            gross_by = {a: outcomes(panel, a, h).gross for a in ASSETS}
            for s in sets.values():
                gross = np.choose(s.asset, [gross_by[a][s.row] for a in ASSETS])
                if not holdout:
                    gross = np.where(s.row + h <= end, gross, np.nan)  # no validation label may look into 2026

                wanted = {tuple(k.split("/")[1:3]) for k in only if k.startswith(f"{s.name}/") and k.split("/")[3] == str(h)} if only is not None else None
                if wanted is not None and not wanted:
                    continue

                def emit(model: str, inputs: str, o: Oof, sig: np.ndarray, **kw: Any) -> None:
                    head = {"samples_from": s.name, "model": model, "inputs": inputs, "horizon_h": h, **kw}
                    if only is not None and config_key(head) not in only:
                        return
                    o2 = o if not holdout else Oof(o.p, o.prior, o.expected, np.where(s.row >= hold0, o.fold, -1))
                    sg = sig & (s.row >= start) & (s.row < end)
                    res = score(s, gross, h, o2, sg, start, end, folds)
                    tr, _ = simulate(s.row, s.asset, sg, BASE.net(gross), h, np.where(np.isfinite(o.expected), o.expected, -np.inf))
                    rec = {**head, **res, "by": breakdown(panel, tr), "daily": [round(float(v), 7) for v in daily_returns(tr, start, end)]}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()

                plans = [(m, i) for i in ("market", "news", "both") for m in ("logistic", "forest", "lgbm")]
                if s.titles:
                    plans.append(("text", "news"))
                blends = {i for i in ("market", "news", "both") if wanted is None or ("average", i) in wanted}
                if wanted is not None:
                    plans = [x for x in plans if x in wanted or (x[1] in blends and x[0] != "text")]
                done: dict[tuple[str, str], Oof] = {}
                for m, i in plans:
                    done[m, i] = walk_forward(panel, s, gross, h, folds, FITTERS[m], s.pick(i))
                for i in sorted(blends):
                    done["average", i] = average([done[m, i] for m in ("logistic", "forest", "lgbm")])
                for (m, i), o in done.items():
                    for c in COVERAGE:
                        emit(m, i, o, signals(o, c), coverage_target=c, threshold="fixed")
                    emit(m, i, o, signals(o, 0.1, adaptive=True), coverage_target=0.1, threshold="adaptive")
                if s.name == "grid" and done:
                    flat = next(iter(done.values()))
                    null = Oof(flat.prior, flat.prior, np.zeros(len(s.row)), flat.fold)
                    z, r7 = s.x[:, MARKET_FEATURES.index("zscore_168h")], s.x[:, MARKET_FEATURES.index("ret_168h")]
                    traded = flat.fold >= 1
                    emit("momentum_7d", "rule", null, (r7 > 0) & traded, threshold="rule")
                    emit("mean_reversion", "rule", null, (z < -1.5) & traded, threshold="rule")
                log(f"{s.name} h={h} done ({len(done)} models)")


def load_results(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def config_key(r: dict[str, Any]) -> str:
    return "/".join(str(r.get(k)) for k in ("samples_from", "model", "inputs", "horizon_h", "threshold", "coverage_target"))


def select(results: list[dict[str, Any]], trials: Optional[int] = None) -> dict[str, Any]:
    from revolut_x_trader.prediction.evaluation import deflated_sharpe

    sharpes = np.array([np.mean(r["daily"]) / np.std(r["daily"]) for r in results if np.std(r["daily"]) > 0])
    ok = sorted((r for r in results if not eligible(r) and r["inputs"] != "rule"), key=lambda r: -r["sharpe"])
    ranked = sorted((r for r in results if r["inputs"] != "rule" and r["trades"] >= 100), key=lambda r: -r["sharpe"])
    return {
        "configurations_tried": trials or len(results),
        "eligible": [config_key(r) for r in ok],
        "champion": config_key(ok[0]) if ok else None,
        "champion_deflated_sharpe_probability": deflated_sharpe(np.array(ok[0]["daily"]), sharpes) if ok else None,
        "best_ineligible": [{"config": config_key(r), "sharpe": r["sharpe"], "why": eligible(r)} for r in ranked[:5] if eligible(r)],
    }
