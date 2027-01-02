"""Cleaning, coin lives, the universe without hindsight, and the seal on the final year."""

from pathlib import Path

import numpy as np
import pytest

from revolut_x_trader.quant import data
from revolut_x_trader.quant.bars import DAY_MS, Bars

T0 = 1_600_041_600_000 // DAY_MS * DAY_MS


def rows(days: list[int], price: float = 10.0, turnover: float = 1000.0) -> np.ndarray:
    return np.array([[T0 + d * DAY_MS, price, price * 1.1, price * 0.9, price, turnover] for d in days], dtype=float)


def test_cleaning_drops_what_cannot_be_right_and_fills_nothing() -> None:
    raw = rows([0, 1, 2, 3, 4, 5, 6])
    raw[1, 0] += 5          # off the grid
    raw[2, 2] = 5.0         # high below the close
    raw[3, 5] = 0.0         # nobody traded
    raw[4, 2] = 500.0       # absurd wick
    twice = np.vstack([raw, rows([6], price=11.0, turnover=5.0)])
    good, found = data.clean(twice, DAY_MS)
    assert ((good[:, 0] - T0) // DAY_MS).tolist() == [0, 4, 5, 6]
    assert good[1, 2] == 10.0 * data.MAX_WICK and good[-1, 4] == 10.0
    assert found == {"off_grid": 1, "duplicate": 1, "impossible": 1, "no_trade": 1, "cut_high": 1, "cut_low": 0}


def test_a_reused_ticker_becomes_a_new_coin() -> None:
    swapped = np.vstack([rows([0, 1, 2]), rows([5, 6], price=0.01)])
    assert list(data.split_lives("LUNA", swapped, DAY_MS)) == ["LUNA", "LUNA#2"]
    crash = np.vstack([rows([0, 1, 2]), rows([3, 4], price=0.01)])
    assert list(data.split_lives("LUNA", crash, DAY_MS)) == ["LUNA"]  # a crash without a pause stays a loss


def test_pegged_and_leveraged_tokens_are_left_out() -> None:
    names = ["BTC", "USDC", "BTCUP", "BTCDOWN", "JUP", "SYRUP", "ETHBULL", "WBTC"]
    assert [n for n in names if not data.excluded(n, names)] == ["BTC", "JUP", "SYRUP"]


def test_the_universe_does_not_know_the_future() -> None:
    rng = np.random.default_rng(1)
    coins = {name: rows(list(range(k * 40, 300)), turnover=1.0) for k, name in enumerate("ABCDE")}
    for r in coins.values():
        r[:, 5] = rng.lognormal(10, 1, len(r))
    bars = data.assemble(coins, DAY_MS, T0, T0 + 300 * DAY_MS)
    full = data.liquid_universe(bars, 2)
    assert full.any() and full.sum(axis=1).max() == 2 and not full[:89].any()
    for cut in (120, 200, 250):
        early = Bars(bars.symbols, bars.time[:cut], bars.step_ms, *(getattr(bars, f)[:cut] for f in ("open", "high", "low", "close", "volume")))
        assert np.array_equal(data.liquid_universe(early, 2), full[:cut])


def test_the_final_year_stays_sealed_under_any_file_name(tmp_path: Path) -> None:
    start = data.SEAL_MS - 5 * DAY_MS
    r = rows(list(range(10)))
    r[:, 0] += start - T0
    data.assemble({"BTC": r}, DAY_MS, start, start + 10 * DAY_MS).save(tmp_path / "harmless.npz")
    data.assemble({"BTC": r}, DAY_MS, start, data.SEAL_MS).save(tmp_path / "old.npz")
    with pytest.raises(data.SealedError):
        data.load(tmp_path / "harmless.npz")
    assert len(data.load(tmp_path / "harmless.npz", unseal=True)) == 10 and len(data.load(tmp_path / "old.npz")) == 5


def test_collecting_leaves_out_pegged_and_empty_coins_and_never_asks_for_the_final_year(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ends = []

    def klines(_: object, pair: str, interval: str, start: int, end: int) -> np.ndarray:
        ends.append(end)
        step = data.STEPS[interval]
        time = np.arange(end - 200 * data.DAY_MS, end, step, dtype=float)
        return np.column_stack([time, *[np.full(len(time), 10.0)] * 4, np.full(len(time), 1e6)]) if pair != "NEWUSDT" else np.empty((0, 6))

    monkeypatch.setattr(data, "list_pairs", lambda _: ["BTC", "ETH", "NEW", "USDC"])
    monkeypatch.setattr(data, "fetch_klines", klines)
    data.collect(None, tmp_path)  # type: ignore[arg-type]
    for name, step in (("daily", data.DAY_MS), ("hourly", data.HOUR_MS)):
        bars = data.load(tmp_path / f"{name}.npz")
        assert bars.symbols == ("BTC", "ETH") and bars.step_ms == step and bars.time[-1] == data.SEAL_MS - step
    assert set(ends) == {data.SEAL_MS}
