# Evaluation: can any of this predict crypto prices well enough to trade?

**No, not on this evidence.** No model, news source or combination passed the gates we fixed in advance. The best
validation result failed in 2026. The recommendation is to keep paper trading on `NO_TRADE` for AI signals and let
`PAPER_AI_HYBRID_V1` collect forward evidence in shadow mode.

The rules were committed before any model was trained ([protocol](AI_PREDICTION_PROTOCOL.md)), and the champion and
finalists before the holdout was opened ([selection](ai_prediction_selection.json)). All results are after 0.26%
round-trip cost, long-only, at most three positions of 20% each. Intervals are 90%, from a calendar-week bootstrap.

## Why V1's historical evaluation failed
The reported result was +2.20% per trade in training and -0.87% out of sample (37 and 23 events, 12.35% drawdown). It is
not evidence about the strategy in either direction. The evaluation itself was broken:

1. **Daily and hourly candles were mixed.** Of 72 samples, 22 entered at a daily bar, so "24 hours later" was not.
2. **It read bars that had not closed.** In 49 samples the last feature bar was still open at the decision: look-ahead.
3. **The holding period was one hour too long.**
4. **Far too few events for the model:** 18 features on about 37 rows. Any fit would look good in training.
5. **Events were not independent.** Many shared one timestamp and therefore one outcome.
6. **Weak events.** General stories with no coin named fell back to BTC.

With a few more hours of data the same code gave +0.56% out of sample instead of -0.87%. With the errors fixed, the
honest answer is `NOT_EVALUABLE_INSUFFICIENT_HISTORICAL_DATA`: 30 training events and no test events.

Replaying V1's historical model on the new multi-year data, using confirmed stories:

| Period | Trades | Mean net | Interval | Sharpe | Max drawdown |
|---|---:|---:|---|---:|---:|
| 2023-Q2 to 2025 | 84 | -0.05% | -0.73 to +0.66 | -0.07 | 11.3% |
| 2026 | 6 | -1.95% | -4.60 to +0.25 | -1.19 | 2.8% |

Its ranking of 2026 events was worse than chance (rank correlation -0.17, interval -0.31 to -0.03). This tests V1's
statistical model, not its live LLM committee, whose past answers do not exist.

## Method
- Training from February 2022, expanding, quarterly refits, with a gap of the horizon plus 24 hours before each test.
- Validation 2023 to 2025: 960 configurations over five horizons. Holdout: 2026 to 25 December, opened once.
- To be chosen, a model needed 100 trades, profit at higher cost, 60% positive quarters and better probabilities than
  plain class frequencies.

## Validation, 2023 to 2025
- 35 configurations were eligible; 31 of them use price features, alone or with news. All but one trade at 4 or 24 hours.
- Champion: the average of logistic regression, random forest and LightGBM on market plus news, 24 hours, top 5% of
  signals. 661 trades, +0.46% each (0.13 to 0.83), Sharpe 1.25, drawdown 13.4%. Buy and hold had Sharpe 1.08, 33.0%.
- **Warning sign:** allowing for 960 attempts, the probability that the champion's Sharpe is real was 0.7%; counting only
  horizons of 24 hours or more, 24%.
- At 168 hours 98% of configurations made money. That is a rising market, not skill: their probabilities were worse than
  class frequencies.

## Holdout, 2026
Buy and hold at the same exposure lost 26.4% with a 37.7% drawdown (Sharpe -0.76).

| Model (24 h, top 5% unless noted) | Validation Sharpe | Trades | Mean net | Interval | Return | Max DD | Sharpe |
|---|---:|---:|---:|---|---:|---:|---:|
| **Champion: average, market + news** | 1.25 | 58 | +0.09% | -0.79 to +1.59 | -0.2% | 11.5% | 0.07 |
| Average, market only | 1.08 | 70 | +0.64% | -0.21 to +2.04 | +7.8% | 11.5% | 0.54 |
| Average, news only | 0.55 | 33 | +0.85% | +0.30 to +1.62 | +5.6% | 3.5% | 0.87 |
| LightGBM, market + news | 1.25 | 70 | +0.18% | -0.77 to +1.56 | +1.6% | 9.9% | 0.19 |
| Random forest, market + news | 1.20 | 67 | -0.32% | -1.42 to +1.25 | -5.1% | 10.9% | -0.31 |
| Logistic, market + news | 0.98 | 54 | -0.36% | -1.71 to +1.55 | -5.1% | 13.6% | -0.24 |
| Champion, adaptive threshold (10%) | 0.87 | 206 | -0.48% | -1.03 to +0.14 | -19.5% | 28.0% | -1.10 |
| Average, only at news events | 0.14 | 47 | -0.14% | -1.54 to +1.17 | -1.9% | 8.1% | -0.12 |
| Average, only at confirmed events | 0.12 | 4 | -0.10% | -5.50 to +5.09 | -0.1% | 1.8% | -0.03 |
| Headline words only | -1.28 | 169 | -0.31% | -0.90 to +0.30 | -10.6% | 16.3% | -0.80 |
| Average, market only, 4 h | 0.78 | 86 | -0.33% | -0.86 to +0.59 | -6.0% | 9.6% | -0.56 |
| LightGBM at events, 168 h (best in validation, ineligible) | 1.73 | 26 | -4.47% | -8.54 to -0.92 | -21.3% | 22.8% | -1.93 |
| Forest, news only, 168 h (10%) | 1.45 | 31 | +0.39% | -1.74 to +2.67 | +2.0% | 6.3% | 0.28 |
| Chronos-Bolt, zero-shot | -0.15 | 637 | -0.43% | -0.76 to -0.11 | -44.4% | 48.3% | -2.10 |
| V1 replay | -0.07 | 6 | -1.95% | -4.60 to +0.25 | -2.3% | 2.8% | -1.19 |
| 7-day momentum | -0.26 | 601 | -0.20% | -0.48 to +0.07 | -22.4% | 29.0% | -1.31 |
| Mean reversion | -0.57 | 303 | -0.47% | -0.90 to +0.02 | -25.9% | 30.2% | -1.56 |
| No trade | | 0 | 0 | | 0 | 0 | |

V1's validation runs on a different sample, from 2023-Q2.

### The champion against the gates
| Gate | Result |
|---|---|
| At least 50 trades | 58, pass |
| Lower bound of the mean above zero, after correction | -0.79%, **fail** |
| Sharpe above buy and hold | 0.07 against -0.76, pass |
| Still positive without the three best trades | -0.63%, **fail** |
| Better probabilities than class frequencies | pass |

More champion detail: win rate 51.7%, average win 4.41%, average loss -4.55%, profit factor 1.04, Sortino 0.09, calibration
error for "up" 0.027, direction right 53.4% of the time, signals in 2.8% of the coin-hours tested. By coin: BTC -3.38% (5 trades), ETH +0.45%
(20), SOL -0.11% (18), XRP +0.99% (15). By regime: 55 of 58 trades fell in a bear market, at -0.09%.

### Reading the table
- **The news-only model is not a discovery.** It has the best interval, but it is one of 17 tested: its corrected p-value is
  0.49, it made 33 trades, and without its best three the mean is -0.08%.
- **Validation rank did not carry over.** For the 13 fitted finalists, mean Sharpe fell from 0.78 to -0.24, and the rank
  correlation between the periods was 0.08.
- **The models know something, but not enough.** Probabilities beat class frequencies clearly at 1 and 4 hours and slightly
  at 24. That is mostly knowing when moves will be large, not which way: direction was right 51 to 53% of the time.
- **Abstaining helped most.** The same champion without a threshold made -0.02% per trade in validation with a 50% drawdown.
  In a falling year, most of the benefit over buy and hold is simply holding less.

## Does news predict, or describe?
Two public datasets store LLM scores made when each headline arrived, so no hindsight is possible. Rank correlation of the
score with returns:

| Dataset | Previous 24 h | Next 24 h |
|---|---|---|
| katelabs, 6,434 coin-hours | +0.23 (0.18 to 0.28) | -0.07 (-0.13 to -0.01) |
| katelabs, excluding stories about price moves, 2,682 | +0.04 | -0.04 (-0.09 to 0.01) |
| takashi, BTC, 720 | +0.18 | +0.03 (-0.11 to 0.15) |
| takashi, market-wide, 468 | +0.29 | +0.12 (-0.05 to 0.27) |

Positive news mostly reports that prices already rose.

## Language models: single analyst, committee and hybrids
**Not finished.** The comparison over 240 events was stopped after 47 and its answers were not scored, so this study makes no
claim about language models, committees or hybrids. A separate, smaller comparison of Claude Opus 5.6, Gemma and the
quantitative model is in [CLAUDE_OPUS_EVALUATION.md](CLAUDE_OPUS_EVALUATION.md).

## Ablations
| Question | Answer |
|---|---|
| Market, news or both (24 h, average model) | Validation Sharpe 1.07, 0.55, 1.25; holdout 0.54, 0.87, 0.07. No stable order |
| Ensemble or single model | No gain: 1.25 against 0.98 to 1.25, then 0.07 against -0.31 to 0.19 |
| Trading at any hour or only at events | Waiting for events was worse: 1.25 against 0.14, then 0.07 against -0.12 |
| One outlet or two | Confirmation leaves too few trades and no gain |
| Fixed or adaptive threshold | Adaptive was worse in both periods |
| Horizon | 1 h cannot cover costs; 24 h was best; 72 h and 168 h only followed the market |

## PAPER_AI_HYBRID_V1 against PAPER_NEWS_MACRO_V1
| | V1 | Hybrid, shadow |
|---|---|---|
| Starting point | A news event | Every hour, plus every event V1 judged and every other verified event of the last 48 hours |
| Probabilities | The LLM's own estimate | Fitted, checked against outcomes |
| Coin for a general story | One coin | Every covered coin named |
| LLM | Decides, within risk checks | Recorded, no vote |
| 2026 evidence | 6 trades, -1.95% | No validated edge |
| Live decisions compared on the same events | 8 so far: 6 `NO_TRADE`, 2 `HOLD` | Recorded for the same events; outcomes pending |

Neither has shown an edge. The hybrid's advantage is that its forecasts can be scored.

## Recommendation for the next paper strategy
1. Leave the seven-day V1 session running as it is. Do not replace it with a model that failed its own test.
2. Run `PAPER_AI_HYBRID_V1` in shadow beside it and keep its decision at `NO_TRADE`.
3. Review after 50 resolved 24-hour buy signals, by the same gates. At the 2026 rate that takes most of a year. Proving an
   edge of 0.3% per trade needs about 620 independent trades; a few weeks of paper profit prove nothing.
4. The best untested idea is order flow: recent work finds signals at quarter-hour opens that last 4 to 12 hours. It needs
   minute-level trade data and a new holdout, because 2026 has now been used.
5. Keep live trading disabled.
