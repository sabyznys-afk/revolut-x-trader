import json
from pathlib import Path

import numpy as np

from revolut_x_trader.quant.costs import CostModel


def test_costs_rise_with_order_size_and_fall_with_turnover() -> None:
    m, names = CostModel(), ["A", "B", "C", "D"]
    by_volume = m.one_way_bps(names, np.full(4, 1000.0), np.array([5e9, 1e8, 1e6, np.nan]))
    assert (np.diff(by_volume) > 0).all() and 11 <= by_volume[0] < 13 and by_volume[3] == 209
    by_size = m.one_way_bps(names, np.array([10.0, 1e3, 1e4, 1e5]), np.full(4, 1e8))
    assert by_size[0] == by_size[1] < by_size[2] < by_size[3]


def test_three_quarters_of_the_measured_coins_are_cheaper_than_the_model() -> None:
    measured = json.loads((Path(__file__).parent / "fixtures" / "revolut_x_costs_2027_01_01.json").read_text("utf-8"))["coins"]
    real, turnover = np.array(list(measured.values())).T
    model = CostModel(fee_bps=0).one_way_bps(list(measured), np.full(len(real), 1000.0), turnover)
    assert len(measured) == 59 and (model >= real).mean() >= 0.74


def test_stress_multiplies_everything() -> None:
    a = CostModel().one_way_bps(["A"], np.array([500.0]), np.array([1e7]))
    assert np.allclose(CostModel().stressed(2).stressed(1.5).one_way_bps(["A"], np.array([500.0]), np.array([1e7])), 3 * a)
