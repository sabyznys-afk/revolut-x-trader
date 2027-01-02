"""What one order costs on Revolut X, measured on 2027-01-01.

627 order books of 63 pairs were recorded through the public API (40 minutes in the evening and two minutes at night of a public
holiday: a narrow sample). For 59 coins against EUR, the cost of an order of 1,000 EUR against the middle price, on the worse side
of the book, follows the coin's daily turnover on Binance, which is the turnover that historical data has:

    6.4 bps * (turnover / 100 million USDT) ^ -0.43        correlation of the logarithms -0.78

The model adds 52%, so that three quarters of the measured coins are cheaper than the model. Orders above 1,000 EUR cost more:
1.2 times at 10,000 and 1.45 times at 25,000 EUR. The fee is that of a market order, 9 bps; resting orders are free.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

TAKER_FEE_BPS = 9.0


@dataclass(frozen=True)
class CostModel:
    fee_bps: float = TAKER_FEE_BPS
    at_100m_bps: float = 6.4 * 1.52
    exponent: float = -0.43
    least_bps: float = 2.5
    most_bps: float = 200.0
    factor: float = 1.0

    def one_way_bps(self, symbols: Sequence[str], order_value_quote: np.ndarray, daily_volume_quote: np.ndarray) -> np.ndarray:
        """Fee, half the spread and slippage together. A coin without known turnover gets the highest price."""
        turnover = np.maximum(np.nan_to_num(np.asarray(daily_volume_quote, dtype=float)), 1.0)
        size = np.maximum(np.asarray(order_value_quote, dtype=float) / 1000.0, 1.0) ** 0.12
        return (self.fee_bps + np.clip(self.at_100m_bps * (turnover / 1e8) ** self.exponent * size, self.least_bps, self.most_bps)) * self.factor

    def stressed(self, factor: float) -> "CostModel":
        return replace(self, factor=self.factor * factor)
