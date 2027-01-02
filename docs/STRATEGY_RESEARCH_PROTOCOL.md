# Strategy research protocol

Written on 2027-01-02, before any strategy was evaluated with the new backtesting engine. Later changes are listed at the end
with their date and reason; nothing above that list is edited afterwards.

## Question

Is there a long-only spot strategy on Revolut X that earns more than its costs, beyond what simply holding Bitcoin explains,
and that is not just the luckiest of many attempts?

## Data

- Daily and hourly prices of coins against USDT on Binance, **including coins that were later delisted**, because a list of
  today's survivors would flatter every strategy. Revolut X itself has no history that reaches back far enough.
- On every day a strategy may only choose among the coins that were the most traded in the days before it.
- Costs are measured on Revolut X: fee, half the spread, and slippage that grows with order size.

| Stage | Period | Use |
|---|---|---|
| Development | 2018 to 2022 | Free experimenting. Every variant is registered. |
| Validation | 2023 to 2025 | At most three variants per family, chosen on development results only. |
| Final | 2026 | Opened once, for at most three frozen finalists. |

## Rules

1. `revolut_x_trader.quant.trials.evaluate` is the only way to obtain a result. It registers the attempt.
2. A decision at the close of a bar is carried out at the next open, never earlier. The register refuses a strategy whose
   past decisions change when later bars are added.
3. Costs are never lowered to rescue a strategy.
4. A variant changed after its validation result is a new variant and uses up another of the three places.
5. Failed families are reported with the same detail as successful ones.

## What counts as an edge

A variant becomes a finalist only if **all** of this holds on validation data, after costs:

| # | Requirement |
|---|---|
| 1 | Positive return, and a Sharpe ratio above both Bitcoin and an equally weighted basket of the tradable coins |
| 2 | Return not explained by holding Bitcoin: alpha above zero with a one-sided p-value below 0.05 |
| 3 | Deflated Sharpe ratio of at least 0.95, counting every registered attempt of all families |
| 4 | Probability of backtest overfitting in its family of at most 0.20 |
| 5 | Still profitable with doubled costs, and when every order is one bar late |
| 6 | Profitable in at least two of the three years |
| 7 | Neighbouring parameters reach at least 60% of its Sharpe ratio (median) |
| 8 | Largest drawdown of at most 35% |
| 9 | At least 100 trades, and no single trade brings more than 20% of the profit |

If nothing passes, the answer is "no edge demonstrated". The best risk-controlled candidate may then still run in paper mode,
labelled as unproven.

The final year can only refute: with one year of data even a good strategy (Sharpe ratio 1) has about one chance in six of
losing money. A finalist is rejected if it loses money after costs or does not beat Bitcoin's Sharpe ratio.

## Known weaknesses

- Prices of BTC, ETH, SOL and XRP in 2026 were already used by an earlier study in this repository, so the final year is not
  completely unseen for them.
- The language model that writes these strategies was trained on text reaching into 2026 and knows roughly how markets moved.
  No historical test can remove that. Only results from paper trading after this date are truly out of sample.
- Binance prices in USDT stand in for Revolut X prices in EUR or USD.

## Changes

- 2027-01-02, before any validation result existed. Clarifications, no change of a threshold: the three variants per family are
  those with the best median Sharpe ratio of themselves and their direct neighbours in the parameter grid, not the best single
  results. Requirements 4 and 7 are measured on development data, because measuring neighbours on validation data would use up
  more of it. The code is `revolut_x_trader/quant/judge.py`.
- 2027-01-02, after round one (396 attempts, 30 candidates on validation, none qualified) and before any result of round two.
  Round two adds two families; every attempt counts towards requirement 3 together with round one, and no threshold changes.
  - `panic`, on hourly bars: buy one of the 30 most traded coins after a fall that is several times larger than usual for that coin,
    hold it for a fixed time. 36 variants (`PANIC` in `quant/search.py`). The idea comes from the family `dip`, which won 37 of 41
    trades in round one but made far too few of them to prove anything. **That includes its validation trades, so validation is no
    longer untouched for `panic`.** A pass there would be weaker evidence than in round one, and only 2026 and paper trading would
    be clean.
  - `blend`, on daily bars: equal parts of the first-ranked variant of several families. Two variants: all ten families, and the
    families whose median alpha t-value on development data is above 1. Validation results play no part in the choice of members.
- 2027-01-02, after round one and before the validation of round two: an independent review confirmed the engine and the verdict, and
  measured how strict the requirements are. A strategy needs a true Sharpe ratio of about 2.75 for an even chance to pass and about 3.25
  for 80%. A real but ordinary advantage (Sharpe ratio 1 to 2) would almost always be rejected, mainly because requirement 3 applies the
  number and spread of the development attempts to a separate period. "No edge demonstrated" therefore does not mean "no edge exists".
  The thresholds stay as they are, because the results are known. A future protocol should deflate by the number of validated variants,
  use requirement 4 only as a diagnosis (it rejects families whose variants are all equally good), and average over rebalancing days.
