"""The runtime forecaster: one regularised softmax regression per horizon, fitted and applied with NumPy only.

It is stored as JSON (coefficients, scaling, class means, conformal residual quantiles), so every forecast can be
recomputed by hand and the trading runtime needs no machine-learning library.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from revolut_x_trader.prediction.evaluation import DOWN, HORIZONS, UP, Costs, classes, ece, log_loss
from revolut_x_trader.prediction.features import ASSETS, MARKET_FEATURES, Panel, market_matrix, outcomes

ARTIFACT_VERSION = 1
VOL = MARKET_FEATURES.index("vol_168h")
CALIBRATION_HOURS = 24 * 120
# Horizons where this model family beat plain class frequencies in the 2023-2025 walk-forward. At 72 h and 168 h it did
# worse than knowing nothing, so those horizons report historical class frequencies instead of a forecast.
SKILLED_HORIZONS = (1, 4, 24)


def fit_softmax(x: np.ndarray, y: np.ndarray, l2: float = 100.0, iters: int = 30) -> np.ndarray:
    """Newton's method on the penalised multinomial log likelihood; intercept (column 0) unpenalised."""
    a = np.column_stack([np.ones(len(x)), x])
    d, k = a.shape[1], 3
    w, t = np.zeros((d, k)), np.eye(k)[y]
    pen = np.full(d, l2)
    pen[0] = 1e-6
    for _ in range(iters):
        p = _softmax(a @ w)
        g = a.T @ (p - t) + pen[:, None] * w
        h = np.zeros((d * k, d * k))
        for i in range(k):
            for j in range(k):
                block = (a * (p[:, i] * ((i == j) - p[:, j]))[:, None]).T @ a
                h[i * d : (i + 1) * d, j * d : (j + 1) * d] = block + (np.diag(pen) if i == j else 0)
        step = np.linalg.solve(h, g.T.ravel()).reshape(k, d).T
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class HorizonModel:
    horizon_h: int
    median: list[float]
    mean: list[float]
    std: list[float]
    weights: list[list[float]]
    class_mean_sigmas: list[float]  # mean return of each class in units of sigma
    residual_q10_sigmas: float  # split-conformal residual quantiles from the calibration window
    residual_q90_sigmas: float
    adverse_sigmas: float
    favorable_sigmas: float
    buy_score_threshold: float  # top 5% of calibration-window scores
    forecast_basis: str  # "model" or "class_frequencies"
    calibration: dict[str, Any]

    def scale(self, x: np.ndarray) -> np.ndarray:
        v = np.where(np.isfinite(x), x, np.array(self.median))
        return np.clip((v - np.array(self.mean)) / np.array(self.std), -5, 5)

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        z = self.scale(x)
        return _softmax(np.column_stack([np.ones(len(z)), z]) @ np.array(self.weights))

    def forecast(self, x: np.ndarray, costs: Costs) -> dict[str, Any]:
        """One row of features in, one complete quantitative forecast out (percentages)."""
        p = self.probabilities(x[None, :])[0]
        sigma = float(x[VOL]) * self.horizon_h**0.5
        expected = float(p @ np.array(self.class_mean_sigmas)) * sigma
        entropy = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(3))
        return {
            "horizon_h": self.horizon_h,
            "forecast_basis": self.forecast_basis,
            "p_down": round(float(p[DOWN]), 4),
            "p_neutral": round(float(p[1]), 4),
            "p_up": round(float(p[UP]), 4),
            "expected_gross_pct": round(expected * 100, 4),
            "expected_net_pct": round((expected - costs.round_trip) * 100, 4),
            "range80_pct": [round((expected + q * sigma) * 100, 3) for q in (self.residual_q10_sigmas, self.residual_q90_sigmas)],
            "expected_adverse_pct": round(self.adverse_sigmas * sigma * 100, 3),
            "expected_favorable_pct": round(self.favorable_sigmas * sigma * 100, 3),
            "cost_pct": round(costs.round_trip * 100, 3),
            "uncertainty": round(entropy, 4),
            "score_clears_threshold": self.forecast_basis == "model" and bool(expected - costs.round_trip > max(0.0, self.buy_score_threshold)),
        }


def _stack(panel: Panel, horizon: int, step: int) -> tuple[np.ndarray, ...]:
    xs, ys, lo, hi, rows = [], [], [], [], []
    r = np.array([i for i in range(panel.n) if (panel.start_hour + i) % step == 0])
    for a in ASSETS:
        m, o = market_matrix(panel, a)[r], outcomes(panel, a, horizon)
        ok = np.isfinite(o.gross[r]) & np.isfinite(m[:, VOL]) & (m[:, VOL] > 0) & np.isfinite(m[:, MARKET_FEATURES.index("ret_720h")])
        xs.append(m[ok])
        ys.append(o.gross[r][ok])
        lo.append(o.adverse[r][ok])
        hi.append(o.favorable[r][ok])
        rows.append(r[ok])
    return np.vstack(xs), np.concatenate(ys), np.concatenate(lo), np.concatenate(hi), np.concatenate(rows)


def train(panel: Panel, train_start_row: int, costs: Costs = Costs(), step: int = 4, horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    """Fit on everything except the last 120 days, which set the thresholds, ranges and calibration report."""
    models = []
    for h in horizons:
        x, gross, lo, hi, row = _stack(panel, h, step)
        cut = int(row.max()) + 1 - CALIBRATION_HOURS
        tr, ca = (row >= train_start_row) & (row < cut - h - 24), row >= cut
        y = classes(gross, costs.round_trip)
        sigma = x[:, VOL] * h**0.5
        med = np.nan_to_num(np.nanmedian(x[tr], axis=0))
        z = np.where(np.isfinite(x[tr]), x[tr], med)
        sd = np.where(z.std(0) > 1e-12, z.std(0), 1.0)
        unit = gross / sigma
        m = HorizonModel(
            h, med.tolist(), z.mean(0).tolist(), sd.tolist(), [], [float(unit[tr][y[tr] == c].mean()) for c in range(3)],
            0.0, 0.0, float((lo / sigma)[tr].mean()), float((hi / sigma)[tr].mean()), 0.0,
            "model" if h in SKILLED_HORIZONS else "class_frequencies", {},
        )  # fmt: skip
        prior = np.bincount(y[tr], minlength=3) / tr.sum()
        if h in SKILLED_HORIZONS:
            m.weights = fit_softmax(m.scale(x[tr]), y[tr]).tolist()
        else:
            m.weights = [np.log(prior).tolist()] + [[0.0] * 3 for _ in MARKET_FEATURES]
        p = m.probabilities(x[ca])
        expected = p @ np.array(m.class_mean_sigmas)
        m.residual_q10_sigmas, m.residual_q90_sigmas = (float(q) for q in np.quantile(unit[ca] - expected, [0.1, 0.9]))
        m.buy_score_threshold = float(np.quantile(expected * sigma[ca] - costs.round_trip, 0.95))
        flat = np.tile(prior, (int(ca.sum()), 1))
        m.calibration = {
            "samples": int(ca.sum()), "log_loss": round(log_loss(p, y[ca]), 5), "log_loss_class_frequencies": round(log_loss(flat, y[ca]), 5),
            "ece_up": round(ece(p[:, UP], y[ca] == UP), 4), "from": panel.iso(cut), "to": panel.iso(int(row.max())),
        }  # fmt: skip
        models.append(asdict(m))
    body = {"version": ARTIFACT_VERSION, "features": list(MARKET_FEATURES), "trained_from": panel.iso(train_start_row), "data_to": panel.iso(panel.n - 1), "models": models}
    body["sha256"] = artifact_hash(body)
    return body


def artifact_hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


def load_artifact(path: Path) -> tuple[dict[int, HorizonModel], str]:
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("version") != ARTIFACT_VERSION or body.get("features") != list(MARKET_FEATURES) or body.get("sha256") != artifact_hash(body):
        raise ValueError("Model artifact is corrupt or was trained for different features; retrain it.")
    return {m["horizon_h"]: HorizonModel(**m) for m in body["models"]}, body["sha256"]


def main(argv: list[str]) -> int:
    """python -m revolut_x_trader.prediction.model <data folder> <output file>"""
    from revolut_x_trader.prediction.experiments import TRAIN_START
    from revolut_x_trader.prediction.features import load_panel

    panel = load_panel(Path(argv[0]))
    body = train(panel, panel.row(TRAIN_START))
    Path(argv[1]).write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    for m in body["models"]:
        print(m["horizon_h"], m["forecast_basis"], json.dumps(m["calibration"]))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
