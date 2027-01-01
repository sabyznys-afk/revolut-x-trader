"""Scores the single analyst, the committee, the quantitative model and both hybrids on identical events.

Combiners and calibrators are fitted on the development period only (2025-04 to 2025-12); the 2026 events are scored once.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from revolut_x_trader.prediction.evaluation import DOWN, UP, Costs, block_bootstrap_mean, classes, ece, log_loss
from revolut_x_trader.prediction.experiments import TRAIN_START
from revolut_x_trader.prediction.features import ASSETS, MARKET_FEATURES, Panel, market_matrix, outcomes
from revolut_x_trader.prediction.llm import EXTRACT_FEATURES, probabilities
from revolut_x_trader.prediction.model import HorizonModel, _softmax, _stack, fit_softmax
from revolut_x_trader.prediction.vendor_check import ic

DEV_START, HOLD_START = "2025-04-01T00:00:00", "2026-01-01T00:00:00"


def quant_probabilities(panel: Panel, rows: np.ndarray, assets: np.ndarray, horizon: int, cut: int) -> np.ndarray:
    """Market-only softmax model fitted on outcomes that were complete a day before ``cut``."""
    x, gross, _, _, row = _stack(panel, horizon, 4)
    tr = (row >= panel.row(TRAIN_START)) & (row < cut - horizon - 24)
    med = np.nan_to_num(np.nanmedian(x[tr], axis=0))
    z = np.where(np.isfinite(x[tr]), x[tr], med)
    m = HorizonModel(horizon, med.tolist(), z.mean(0).tolist(), np.where(z.std(0) > 1e-12, z.std(0), 1).tolist(), [], [], 0, 0, 0, 0, 0, "model", {})
    m.weights = fit_softmax(m.scale(x[tr]), classes(gross[tr], Costs().round_trip)).tolist()
    return m.probabilities(np.array([market_matrix(panel, a)[r] for r, a in zip(rows, assets)]))


def stack(dev_x: np.ndarray, dev_y: np.ndarray, x: np.ndarray, l2: float = 30.0) -> np.ndarray:
    """A heavily penalised combiner: with about a hundred events, anything freer would memorise them."""
    mu, sd = dev_x.mean(0), np.where(dev_x.std(0) > 1e-9, dev_x.std(0), 1)
    w = fit_softmax((dev_x - mu) / sd, dev_y, l2=l2)
    z = (x - mu) / sd
    return _softmax(np.column_stack([np.ones(len(z)), z]) @ w)


def evaluate(panel: Panel, answers: Path, horizon: int) -> dict[str, Any]:
    raw = [json.loads(t) for t in answers.read_text(encoding="utf-8").splitlines()]
    complete = [r for r in raw if all(r.get(k) for k in ("extract", "single", "bull", "bear", "chair"))]
    costs = Costs()
    out_by = {a: outcomes(panel, a, horizon) for a in ASSETS}
    recs = [r for r in complete if np.isfinite(out_by[r["asset"]].gross[r["row"]])]
    row, asset = np.array([r["row"] for r in recs]), np.array([r["asset"] for r in recs])
    gross = np.array([out_by[a].gross[i] for i, a in zip(row, asset)])
    net, y = costs.net(gross), classes(gross, costs.round_trip)
    dev = (row >= panel.row(DEV_START)) & (row < panel.row(HOLD_START) - horizon)
    hold = row >= panel.row(HOLD_START)
    quant = np.zeros((len(recs), 3))
    for m, cut in ((~hold, panel.row(DEV_START)), (hold, panel.row(HOLD_START))):
        quant[m] = quant_probabilities(panel, row[m], asset[m], horizon, cut)
    single, chair = (np.array([probabilities(r[k]) for r in recs]) for k in ("single", "chair"))
    facts = np.array([[float(r["extract"][k]) for k in EXTRACT_FEATURES] for r in recs])
    lq, ls, lc = np.log(quant), np.log(single), np.log(chair)
    y_dev = y[dev]
    configs = {
        "1_single_analyst": single, "1b_single_calibrated": stack(ls[dev], y_dev, ls), "2_committee": chair, "2b_committee_calibrated": stack(lc[dev], y_dev, lc),
        "3_quant": quant, "4_extraction_plus_quant": stack(np.hstack([facts, lq])[dev], y_dev, np.hstack([facts, lq])),
        "5_committee_quant_calibrated": stack(np.hstack([lc, lq])[dev], y_dev, np.hstack([lc, lq])),
    }  # fmt: skip
    _, past, _, _, past_row = _stack(panel, horizon, 4)
    base = classes(past[(past_row >= panel.row(TRAIN_START)) & (past_row < panel.row(DEV_START) - horizon - 24)], costs.round_trip)
    prior = np.bincount(base, minlength=3) / len(base)
    week = (panel.start_hour + row) // 168
    nll = {k: -np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1)) for k, p in configs.items()}
    nll["0_class_frequencies"] = -np.log(prior[y])

    def measure(p: np.ndarray, name: str, m: np.ndarray) -> dict[str, Any]:
        gain = (nll["0_class_frequencies"] - nll[name])[m]
        lo, hi, _ = block_bootstrap_mean(gain, week[m])
        moved = m & (y != 1)
        buy = m & (p[:, UP] > p[:, DOWN]) & (p[:, UP] >= 0.5)
        res = {
            "log_loss": round(log_loss(p[m], y[m]), 4), "gain_over_class_frequencies": round(float(gain.mean()), 4), "gain_ci90": [round(lo, 4), round(hi, 4)],
            "ece_up": round(ece(p[m, UP], y[m] == UP), 3), "ic": ic(np.where(m, p[:, UP] - p[:, DOWN], np.nan), gross, row, 168),
            "direction_right": round(float(np.mean((p[moved, UP] > p[moved, DOWN]) == (y[moved] == UP))), 3), "buys_p_up_50": int(buy.sum()),
        }  # fmt: skip
        return res | ({"buy_mean_net_pct": round(float(net[buy].mean()) * 100, 3)} if buy.any() else {})

    def paired(a: str, b: str, m: np.ndarray) -> dict[str, Any]:
        d = (nll[b] - nll[a])[m]
        lo, hi, _ = block_bootstrap_mean(d, week[m])
        return {"log_loss_gain": round(float(d.mean()), 4), "ci90": [round(lo, 4), round(hi, 4)]}

    def said_buy(role: str, m: np.ndarray) -> dict[str, Any]:
        b = m & np.array([r[role]["decision"] == "BUY" for r in recs])
        if not b.any():
            return {"buys": 0}
        lo, hi, _ = block_bootstrap_mean(net[b], week[b])
        return {"buys": int(b.sum()), "mean_net_pct": round(float(net[b].mean()) * 100, 3), "ci90_pct": [round(lo * 100, 3), round(hi * 100, 3)]}

    prev = np.array([market_matrix(panel, a)[i, MARKET_FEATURES.index("ret_24h")] for i, a in zip(row, asset)])
    after = row >= panel.row(DEV_START)
    col = {k: facts[:, i] for i, k in enumerate(EXTRACT_FEATURES)}
    res: dict[str, Any] = {
        "horizon_h": horizon, "answered": len(raw), "incomplete_answers_dropped": len(raw) - len(complete), "no_outcome_dropped": len(complete) - len(recs),
        "development_events": int(dev.sum()), "holdout_events": int(hold.sum()),
        "class_frequencies_holdout_log_loss": round(float(nll["0_class_frequencies"][hold].mean()), 4),
        "development": {k: measure(p, k, dev) for k, p in configs.items()}, "holdout": {k: measure(p, k, hold) for k, p in configs.items()},
        "incremental_on_holdout": {
            "committee_over_single": paired("2_committee", "1_single_analyst", hold), "extraction_over_quant": paired("4_extraction_plus_quant", "3_quant", hold),
            "committee_over_quant": paired("5_committee_quant_calibrated", "3_quant", hold),
        },
        "explicit_decisions": {k: {"development": said_buy(k, dev), "holdout": said_buy(k, hold)} for k in ("single", "chair")},
        "news_direction_ic_all_events": {"next": ic(np.where(after, col["direction"], np.nan), gross, row, 168), "previous_24h": ic(np.where(after, col["direction"], np.nan), prev, row, 168)},
        "mean_probability_up": {"single": round(float(single[:, UP].mean()), 3), "chair": round(float(chair[:, UP].mean()), 3), "realised": round(float(np.mean(y == UP)), 3)},
        "single_chair_correlation": round(float(np.corrcoef(single[:, UP] - single[:, DOWN], chair[:, UP] - chair[:, DOWN])[0, 1]), 3),
    }  # fmt: skip
    kinds = np.array([r["extract"]["event_type"] for r in recs])
    res["holdout_by_event_type"] = {str(k): {"events": int((hold & (kinds == k)).sum()), "mean_gross_pct": round(float(gross[hold & (kinds == k)].mean()) * 100, 3)} for k in np.unique(kinds[hold])}
    return res
