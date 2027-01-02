"""Backtest engine, signals and statistics, checked against numbers worked out by hand."""

from itertools import accumulate

import numpy as np
import pytest

from revolut_x_trader.quant import signals as sg
from revolut_x_trader.quant import stats
from revolut_x_trader.quant.backtest import FlatCosts, look_ahead, run
from revolut_x_trader.quant.bars import DAY_MS, HOUR_MS, Bars, load_bars

NAN = np.nan


def bars(opens: list, closes: list | None = None, lows: list | None = None, volume: float = 1e9, step: int = DAY_MS) -> Bars:
    o = np.array(opens, dtype=float).reshape(len(opens), -1)
    c = o if closes is None else np.array(closes, dtype=float).reshape(o.shape)
    low = np.fmin(o, c) if lows is None else np.array(lows, dtype=float).reshape(o.shape)
    return Bars(tuple("ABCDEFGH"[: o.shape[1]]), np.arange(len(o)) * step, step, o, np.fmax(o, c), low, c, np.where(np.isfinite(o), volume, NAN))


def walk(rows: int = 400, coins: int = 5, seed: int = 1, step: int = DAY_MS) -> Bars:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (rows, coins)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.002, (rows, coins)))
    high, low = np.maximum(open_, close) * 1.01, np.minimum(open_, close) * 0.99
    return Bars(tuple("ABCDEFGH"[:coins]), np.arange(rows) * step, step, open_, high, low, close, np.full((rows, coins), 1e8))


def column(*values: float) -> np.ndarray:
    return np.array(values, dtype=float)[:, None]


# --- engine ---------------------------------------------------------------------------------------------------------
def test_a_decision_is_carried_out_at_the_next_open_and_pays_costs_both_ways() -> None:
    b = bars([100, 110, 120, 130], closes=[105, 115, 125, 135])
    r = run(b, column(1, 1, 0, 0), FlatCosts(100), capital=1000, band=0)
    # bought at 110 on day 1: all cash, 1% of the trade is cost -> 1000 / 1.01 of coin; sold at 130 on day 3
    units = 1000 / 1.01 / 110
    assert r.equity[0] == 1000
    assert r.equity[1] == pytest.approx(units * 115)
    assert r.equity[3] == pytest.approx(units * 130 * 0.99)
    (trip,) = r.trips
    assert (trip.opened_ms, trip.closed_ms) == (DAY_MS, 3 * DAY_MS)
    assert trip.invested == pytest.approx(1000) and trip.result == pytest.approx(r.equity[3] - 1000)
    assert r.cost.sum() == pytest.approx(1000 / 1.01 * 0.01 + units * 130 * 0.01)


def test_money_is_never_created_or_borrowed() -> None:
    b = walk()
    w = sg.cap(np.random.default_rng(3).random(b.close.shape), total=1.0)
    free, costly = run(b, w, FlatCosts(0), band=0), run(b, w, FlatCosts(50), band=0)
    assert costly.equity[-1] < free.equity[-1]
    for r in (free, costly):
        assert r.invested.max() <= 1 + 1e-9 and r.invested.min() >= 0
        assert sum(t.result for t in r.trips) == pytest.approx(r.equity[-1] - r.capital)  # every cent of profit belongs to a trade


def test_shorting_and_borrowing_are_refused() -> None:
    b = bars([100, 100, 100])
    for bad in (column(-0.1, 0, 0), column(1.1, 0, 0), column(np.inf, 0, 0)):
        with pytest.raises(ValueError):
            run(b, bad, FlatCosts(0))
    with pytest.raises(ValueError):
        run(b, column(1, 1, 1), FlatCosts(0), delay=0)


def test_no_decision_means_no_trade_and_small_changes_are_ignored() -> None:
    b = bars([[100, 100], [100, 100], [200, 100], [200, 100], [200, 100]])
    w = np.array([[0.5, 0.5], [NAN, NAN], [0.5, 0.5], [0.52, 0.48], [NAN, NAN]])
    r = run(b, w, FlatCosts(0), capital=1000, band=0.05)
    assert list(r.traded) == pytest.approx([0, 1000, 0, 500, 0])  # 1000/500 becomes 750/750; the 2% change is below the band
    assert r.weights[2] == pytest.approx([2 / 3, 1 / 3])


def test_a_stop_sells_at_the_stop_or_at_a_worse_open_and_then_pauses() -> None:
    b = bars([100, 100, 100, 80, 80, 80], closes=[100, 100, 95, 80, 80, 80], lows=[100, 100, 89, 79, 79, 79])
    hold, stop = np.ones((6, 1)), np.full((6, 1), 90.0)
    r = run(b, hold, FlatCosts(0), capital=1000, stops=stop, stop_slippage_bps=100, stop_pause=2)
    assert r.equity[2] == pytest.approx(1000 * 0.9 * 0.99)  # touched inside the bar: 90 minus 1%
    assert r.trips[0].stopped and r.invested[3] == r.invested[4] == 0 and r.traded[5] > 0
    gap = run(bars([100, 100, 80], lows=[100, 100, 75]), np.ones((3, 1)), FlatCosts(0), capital=1000, stops=np.full((3, 1), 90.0), stop_slippage_bps=0)
    assert gap.equity[2] == pytest.approx(800)  # opened below the stop: the stop price was never available


def test_a_coin_that_disappears_is_sold_with_a_loss_and_a_gap_cannot_be_traded() -> None:
    b = bars([[100, 100], [100, 100], [100, NAN], [100, NAN]])
    r = run(b, np.full((4, 2), 0.5), FlatCosts(0), capital=1000, band=0, gone_haircut=0.5)
    assert r.equity[2] == pytest.approx(750)
    gap = bars([[100], [100], [NAN], [50]])
    w = column(1, 0, 0, 0)  # the sale is decided while the coin does not trade
    assert run(gap, w, FlatCosts(0), capital=1000).equity[-1] == pytest.approx(500)


def test_costs_see_only_turnover_known_at_the_decision() -> None:
    seen = []

    class Spy:
        def one_way_bps(self, symbols, order, daily):  # type: ignore[no-untyped-def]
            seen.append(float(daily[0]))
            return np.zeros(len(order))

    b = bars([100, 100, 100])
    b.volume[:, 0] = [30, 60, 9e9]
    run(b, column(NAN, 1, 0), Spy())
    assert seen == [pytest.approx(3.0)]


def test_daily_returns_from_hourly_bars_chain_to_the_same_total() -> None:
    b = walk(rows=24 * 20 + 5, coins=2, step=HOUR_MS)
    r = run(b, np.full(b.close.shape, 0.5), FlatCosts(5))
    days, returns = r.daily()
    assert len(days) == 21 and np.prod(1 + returns) == pytest.approx(r.equity[-1] / r.capital)


# --- signals --------------------------------------------------------------------------------------------------------
def test_rolling_windows_match_a_plain_loop_and_respect_gaps() -> None:
    x = np.random.default_rng(5).normal(0, 1, (97, 3)) + 1e6
    x[40, 1] = NAN
    for n in (2, 7, 30):
        for fast, slow in ((sg.rolling_mean, np.mean), (sg.rolling_max, np.max), (sg.rolling_min, np.min), (sg.rolling_std, lambda v, axis: np.std(v, axis=axis, ddof=1))):
            want = np.full(x.shape, NAN)
            for t in range(n - 1, len(x)):
                want[t] = slow(x[t - n + 1 : t + 1], axis=0)
            np.testing.assert_allclose(fast(x, n), want, rtol=1e-6, atol=1e-6)


def test_ema_rank_hysteresis_schedule_and_caps() -> None:
    assert sg.ema(column(1, 2, NAN, 4), 1)[:, 0] == pytest.approx([1, 2, NAN, 4], nan_ok=True)
    r = sg.rank(np.array([[3.0, 9.0, NAN, 5.0]]), np.array([[True, False, True, True]]))
    assert r[0] == pytest.approx([1, NAN, NAN, 0], nan_ok=True)
    on = sg.hold_between(column(0, 1, 0, 0, 1) > 0, column(0, 0, 0, 1, 1) > 0)
    assert list(on[:, 0]) == [0, 1, 1, 0, 0]
    w = sg.every(np.ones((48, 1)), np.arange(48) * HOUR_MS, HOUR_MS, days=1, hour=6)
    assert list(np.flatnonzero(np.isfinite(w[:, 0]))) == [5, 29]
    assert sg.cap(np.array([[0.5, 0.4, 0.3, 0.0]]), per_coin=0.35, total=0.6, positions=2)[0] == pytest.approx([0.3, 0.3, 0, 0])


@pytest.mark.parametrize(
    "signal",
    [
        lambda b: sg.ema(b.close, 10),
        lambda b: sg.rolling_std(sg.log_returns(b.close), 20),
        lambda b: sg.rolling_max(b.high, 15),
        lambda b: sg.rolling_quantile(b.close, 12, 0.3),
        lambda b: sg.atr(b.high, b.low, b.close, 14),
        lambda b: sg.rsi(b.close, 5),
        lambda b: sg.ewma_vol(sg.log_returns(b.close), 11),
        lambda b: sg.zscore(b.close, 25),
    ],
)
def test_signals_never_look_ahead(signal) -> None:  # type: ignore[no-untyped-def]
    b = walk(120)
    full = signal(b)
    for row in (30, 77, 118):
        np.testing.assert_allclose(signal(b.until(row))[row], full[row], rtol=1e-6)


def test_the_look_ahead_check_catches_a_cheat() -> None:
    b = walk(100)
    allowed = np.ones(b.close.shape, dtype=bool)

    def honest(x: Bars, ok: np.ndarray) -> np.ndarray:
        return np.nan_to_num(x.close > sg.rolling_mean(x.close, 10)) / 5.0

    def cheat(x: Bars, ok: np.ndarray) -> np.ndarray:
        return (x.close < np.vstack([x.close[1:], x.close[-1:]])) / 5.0

    assert look_ahead(honest, b, allowed, {}, range(20, 99)) == []
    assert look_ahead(cheat, b, allowed, {}, range(20, 99))


# --- statistics -----------------------------------------------------------------------------------------------------
def test_performance_figures_by_hand() -> None:
    r = np.array([0.10, -0.50, 0.20, 0.50])
    d = stats.describe(r)
    equity = list(accumulate(1 + r, lambda a, x: a * x))
    assert d["total_return"] == pytest.approx(equity[-1] - 1) and d["max_drawdown"] == pytest.approx(0.5)
    assert d["longest_drawdown_days"] == 3
    assert d["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * 365**0.5)
    assert d["sortino"] == pytest.approx(r.mean() / (0.25 / 4) ** 0.5 * 365**0.5)
    assert stats.describe(np.full(400, 0.001))["sharpe"] == 0.0  # no variation is not infinite skill


def test_alpha_separates_skill_from_market_exposure() -> None:
    rng = np.random.default_rng(2)
    market, noise = rng.normal(0.002, 0.04, 2000), rng.normal(0, 0.005, 2000)
    copy, skill = stats.alpha(0.5 * market + noise, market), stats.alpha(0.5 * market + noise + 0.001, market)
    assert copy["beta"] == pytest.approx(0.5, abs=0.02) and copy["p"] > 0.05
    assert skill["alpha_per_year"] == pytest.approx(0.365, abs=0.1) and skill["p"] < 0.001


def test_the_best_of_many_worthless_strategies_is_recognised_as_luck() -> None:
    # Averages over 12 random samples: on a single one these figures jump around too much to say anything.
    alone, counted, chosen_badly, real_counted, real_p, real_badly = [], [], [], [], [], []
    for seed in range(12):
        luck = np.random.default_rng(seed).normal(0, 0.02, (1000, 200))
        ratios = luck.mean(axis=0) / luck.std(axis=0, ddof=1)
        best = luck[:, ratios.argmax()]
        alone.append(stats.probabilistic_sharpe(best))
        counted.append(stats.deflated_sharpe(best, ratios))
        chosen_badly.append(stats.overfitting(luck))
        real = luck.copy()
        real[:, 0] += 0.003
        ratios = real.mean(axis=0) / real.std(axis=0, ddof=1)
        real_counted.append(stats.deflated_sharpe(real[:, 0], ratios))
        real_p.append(stats.superior(real, draws=300))
        real_badly.append(stats.overfitting(real))
    assert np.mean(alone) > 0.95  # the best worthless strategy looks convincing on its own
    assert 0.3 < np.mean(counted) < 0.7  # and like a coin flip once the other 199 attempts are counted
    assert 0.35 < np.mean(chosen_badly) < 0.65
    assert np.mean(real_counted) > 0.85 and np.mean(real_p) < 0.05 and np.mean(real_badly) < 0.2


def test_intervals_cover_the_truth_about_as_often_as_they_say() -> None:
    hit = 0
    for seed in range(60):
        r = np.random.default_rng(seed).normal(0.001, 0.02, 700)
        x = stats.interval(r, draws=500, seed=seed)
        hit += x["mean_low"] <= 0.365 <= x["mean_high"]
    assert 46 <= hit <= 60


def test_saving_and_loading_bars(tmp_path) -> None:  # type: ignore[no-untyped-def]
    b = walk(30)
    b.save(tmp_path / "x" / "b.npz")
    again = load_bars(tmp_path / "x" / "b.npz")
    assert again.symbols == b.symbols and again.step_ms == DAY_MS and np.array_equal(again.close, b.close)
    with pytest.raises(ValueError):
        Bars(b.symbols, np.append(b.time[:-1], b.time[-2]), DAY_MS, b.open, b.high, b.low, b.close, b.volume)


def test_the_luck_test_rarely_calls_noise_significant() -> None:
    alarms = [stats.superior(np.random.default_rng(seed).normal(0, 0.02, (1000, 200)), draws=300, seed=seed) < 0.05 for seed in range(100)]
    assert sum(alarms) <= 11  # 5 expected; a correct test exceeds 11 in less than 1% of such runs
