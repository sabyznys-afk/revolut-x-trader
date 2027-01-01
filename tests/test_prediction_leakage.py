"""The prediction pipeline must be unable to see the future. Synthetic data only."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from revolut_x_trader.prediction.datasets import ASSETS
from revolut_x_trader.prediction.evaluation import (
    DOWN, NEUTRAL, UP, Costs, block_bootstrap_mean, classes, deflated_sharpe, ece, holm, quarterly_folds, simulate, trades_needed,
)  # fmt: skip
from revolut_x_trader.prediction.events import build_stories, decision_hour, event_samples, news_flow
from revolut_x_trader.prediction.features import HOUR, MARKET_FEATURES, Bars, Panel, market_matrix, outcomes, regime

N = 1500
CUT = 1200


def make_panel(seed: int = 1) -> Panel:
    rng = np.random.default_rng(seed)

    def bars() -> Bars:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))
        open_ = np.concatenate([[100.0], close[:-1]])
        qv = rng.uniform(1e5, 1e6, N)
        return Bars(open_, np.maximum(open_, close) * 1.003, np.minimum(open_, close) * 0.997, close, qv, qv * rng.uniform(0.3, 0.7, N))

    start = 450_000
    p = Panel(start, N, {a: bars() for a in ASSETS}, {a: bars() for a in ASSETS})
    stamps = (start + np.arange(0, N, 8)) * float(HOUR)
    for a in ASSETS:
        p.funding[a] = (stamps, rng.normal(0, 1e-4, len(stamps)))
    days = start + np.arange(0, N, 24, dtype=float)
    for s in ("VIXCLS", "DGS2", "DGS10", "DTWEXBGS", "NASDAQCOM"):
        p.fred[s] = (days, rng.uniform(10, 20, len(days)))
    return p


def test_features_ignore_everything_from_the_decision_hour_onwards() -> None:
    p = make_panel()
    q = copy.deepcopy(p)
    for book in (q.eur, q.usdt):
        for b in book.values():
            for name in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote"):
                getattr(b, name)[CUT:] *= 7.0  # the bar OPENING at the decision hour is already the future
    for a in ASSETS:
        t, v = q.funding[a]
        v[t > (q.start_hour + CUT) * HOUR - HOUR] = 9.0
    for t, v in q.fred.values():
        v[t > q.start_hour + CUT] = 999.0
    for a in ASSETS:
        x, y = market_matrix(p, a), market_matrix(q, a)
        np.testing.assert_array_equal(x[: CUT + 1], y[: CUT + 1])
        assert np.isfinite(x[CUT]).all(), [f for f, v in zip(MARKET_FEATURES, x[CUT]) if not np.isfinite(v)]
        assert not np.allclose(x[CUT + 30], y[CUT + 30])  # the corruption really was visible later
    np.testing.assert_array_equal(regime(p)[: CUT + 1], regime(q)[: CUT + 1])


def test_outcome_runs_from_open_to_open_and_is_missing_without_a_future() -> None:
    p = make_panel()
    o = outcomes(p, "BTC", 24)
    b = p.eur["BTC"]
    assert o.gross[10] == pytest.approx(b.open[34] / b.open[10] - 1)
    assert o.adverse[10] == pytest.approx(b.low[10:34].min() / b.open[10] - 1)
    assert np.isnan(o.gross[-24:]).all()


def test_training_rows_are_purged_by_horizon_and_embargo() -> None:
    f = quarterly_folds([1000, 2000, 3000], ["a", "b"], horizon=72, embargo=24)
    assert [(x.train_end, x.test_start) for x in f] == [(904, 1000), (1904, 2000)]
    assert all(x.train_end - 1 + 72 < x.test_start for x in f)


def row(src: str, i: int, title: str, ts: float, edit_h: float = 0.0) -> dict[str, object]:
    return {"source": src, "id": i, "title": title, "summary": "body", "ts": ts, "edit_h": edit_h, "url": f"https://{src}/{i}"}


T0 = 450_100 * 3600.0


def test_story_is_stamped_first_and_corroboration_has_its_own_later_time() -> None:
    title = "SEC approves spot Solana ETF applications from three issuers"
    stories = build_stories([row("a.com", 1, title, T0), row("b.com", 2, title + " today", T0 + 3 * 3600), row("a.com", 3, "Ripple wins court dismissal in lawsuit appeal", T0 + 4 * 3600)])  # type: ignore[arg-type]
    assert [s.outlets for s in stories] == [["a.com", "b.com"], ["a.com"]]
    early, _ = event_samples(stories, 450_000, N)
    late, dropped = event_samples(stories, 450_000, N, corroborated=True)
    assert early[0].row == 101 and early[0].outlets_known == 1
    assert late[0].row == 104 and late[0].outlets_known == 2
    assert dropped == {"single_outlet": 1}


def test_a_story_is_never_tradable_in_the_hour_it_is_too_fresh_for() -> None:
    assert decision_hour(T0) == 450_101  # published on the hour: the next hour, never the same instant
    assert decision_hour(T0 + 49 * 60) == 450_101
    assert decision_hour(T0 + 55 * 60) == 450_102  # five minutes of notice is less than the latency allowance


def test_excerpt_edited_after_the_story_became_actionable_is_discarded() -> None:
    kept, cut = build_stories([row("a.com", 1, "Kraken lists new staking product for institutions", T0, 0.1), row("a.com", 2, "Ethereum foundation sells treasury holdings publicly", T0 + 60, 5.0)])  # type: ignore[arg-type]
    assert kept.summary == "body" and cut.summary == ""


def test_news_flow_is_unchanged_by_later_stories() -> None:
    a = build_stories([row("a.com", i, f"Bitcoin alpha{i} bravo{i} charlie{i} delta{i}", T0 + i * 7200) for i in range(40)])  # type: ignore[misc]
    full = news_flow(a, "BTC", 450_000, N)
    part = news_flow(a[:20], "BTC", 450_000, N)
    k = decision_hour(a[20].first_ts) - 450_000
    np.testing.assert_array_equal(full[:k], part[:k])
    assert full[k, 1] > part[k, 1]


def test_costs_and_classes() -> None:
    c = Costs()
    assert c.round_trip == pytest.approx(0.0026)
    assert float(c.net(np.array([0.0]))[0]) == pytest.approx(-0.0026, abs=1e-5)
    assert list(classes(np.array([0.003, 0.001, -0.003]), c.round_trip)) == [UP, NEUTRAL, DOWN]


def test_simulation_respects_open_positions_and_is_deterministic() -> None:
    rows, assets = np.array([0, 0, 0, 0, 4, 24]), np.array([0, 1, 2, 3, 0, 0])
    net = np.array([0.01, 0.02, 0.03, 0.04, 0.05, np.nan])
    tr, skipped = simulate(rows, assets, np.ones(6, bool), net, 24, priority=np.array([1, 2, 3, 4, 9, 9.0]))
    assert list(tr.asset) == [3, 2, 1]
    assert skipped == {"already_in_position": 0, "max_positions": 2, "no_outcome": 1}


def test_statistics_do_not_find_an_edge_in_noise() -> None:
    rng = np.random.default_rng(3)
    x, weeks = rng.normal(0, 0.03, 400), np.arange(400) // 8
    lo, hi, p = block_bootstrap_mean(x, weeks)
    assert lo < 0 < hi and p > 0.05
    assert block_bootstrap_mean(x + 0.01, weeks)[2] < 0.01
    assert (lo, hi, p) == block_bootstrap_mean(x, weeks)  # reproducible
    assert holm({"a": 0.01, "b": 0.04, "c": 0.5}) == {"a": 0.03, "b": 0.08, "c": 0.5}
    best = max((rng.normal(0, 0.01, 1000) for _ in range(100)), key=lambda d: d.mean() / d.std())
    assert deflated_sharpe(best, rng.normal(0, 1 / np.sqrt(1000), 100)) < 0.95
    assert ece(np.full(1000, 0.5), (rng.random(1000) < 0.5).astype(float)) < 0.08
    assert trades_needed(0.3, 3.0) > 600
