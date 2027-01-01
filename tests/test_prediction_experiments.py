"""The comparison harness: reproducible, chronological, and the holdout stays shut until a choice is frozen."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from revolut_x_trader.prediction import experiments as ex
from revolut_x_trader.prediction.evaluation import holm
from tests.test_prediction_shadow import make_big_panel


def row(**kw: object) -> dict[str, object]:
    base = {
        "samples_from": "grid", "model": "m", "inputs": "market", "horizon_h": 24, "coverage_target": "fixed", "threshold": 0.05, "trades": 200, "mean_net_pct": 0.3,
        "stress_mean_net_pct": 0.1, "quarters_positive": 0.7, "log_loss": 0.9, "log_loss_prior": 1.0, "sharpe": 1.0, "daily": [0.01, -0.005, 0.02],
    }  # fmt: skip
    return base | kw


def test_holdout_is_refused_until_a_selection_is_frozen(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="(?i)selection"):
        ex.run(make_big_panel(), {}, [24], tmp_path / "h.jsonl", holdout=True)


def test_champion_must_pass_every_gate_even_with_a_lower_sharpe() -> None:
    lucky = row(model="lucky", sharpe=3.0, log_loss=1.1)
    thin = row(model="thin", sharpe=4.0, trades=20)
    costly = row(model="costly", sharpe=2.0, stress_mean_net_pct=-0.1)
    patchy = row(model="patchy", sharpe=2.5, quarters_positive=0.5)
    good = row(model="good", sharpe=1.0)
    assert ex.select([lucky, thin, costly, patchy, good])["champion"] == ex.config_key(good)
    assert ex.select([lucky, thin])["champion"] is None


def test_committed_selection_matches_the_gates_and_lists_every_finalist() -> None:
    d = json.loads((Path(__file__).parents[1] / "docs" / "ai_prediction_selection.json").read_text(encoding="utf-8"))
    assert d["frozen_before_holdout"] and d["champion"] in d["finalists"]
    v = d["validation"][d["champion"]]
    assert v["trades"] >= 100 and v["stress_mean_net_pct"] > 0 and v["quarters_positive"] >= 0.6 and v["log_loss"] < v["log_loss_prior"]
    assert "events/lgbm/market/168/fixed/0.05" in d["finalists"], "the best-looking rejected candidate must be shown too"


def test_holm_keeps_order_and_never_lowers_a_p_value() -> None:
    p = {"a": 0.01, "b": 0.04, "c": 0.5}
    adj = holm(p)
    assert adj["a"] == pytest.approx(0.03)
    assert all(adj[k] >= p[k] for k in p)


@pytest.mark.parametrize("model", ["logistic", "forest", "lgbm"])
def test_model_fits_are_reproducible(model: str) -> None:
    pytest.importorskip("lightgbm" if model == "lgbm" else "sklearn")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 5))
    y = np.clip(np.digitize(x[:, 0] + rng.normal(size=600), [-0.5, 0.5]), 0, 2)
    fit = ex.FITTERS[model]
    a, b = (fit(x[:400], y[:400], [])(x[400:], []) for _ in range(2))
    assert np.allclose(a, b, rtol=0, atol=1e-12)  # threads may add the same trees in a different order
    assert np.allclose(a.sum(axis=1), 1)
