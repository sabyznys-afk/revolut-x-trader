# Evaluation protocol, fixed before any model result was seen

Strategy under study: `PAPER_AI_HYBRID_V1` (shadow only). This file was committed before the first model was
trained. Later changes must be listed at the bottom under "Deviations".

## Data and timing
- Outcomes: Binance EUR hourly bars for BTC, ETH, SOL, XRP. Features: the matching USDT pairs, funding, FRED.
- A decision at hour `T` may use bars that closed at or before `T`, funding stamps at least one hour old, FRED
  values 48 hours after their date (dollar index: 9 days), and stories published at least 10 minutes earlier.
- Entry is the open of hour `T`; exit is the open of hour `T + h`, for h = 1, 4, 24, 72, 168.
- Costs match the paper engine: 9 bps fee, 2 bps half-spread, 2 bps slippage per side (0.26% round trip).
  Stress case: 20 bps per side (0.40% round trip).
- Story time is the outlet's own GMT publication time. Retrieval time is never used as publication time.

## Periods
| Use | Decisions |
|---|---|
| Training | from 2022-02-01, expanding, purged by the horizon plus a 24 hour embargo |
| Validation (all choices are made here) | 12 quarterly folds, 2023-Q1 to 2025-Q4; the first fold only seeds thresholds |
| Final holdout | 2026-01-01 to 2026-12-25, run once, after the choice is frozen and committed |

## Candidates
- Baselines: no trade, buy and hold, momentum (7-day return > 0), mean reversion (168h z-score < -1.5).
- V1: `PAPER_NEWS_MACRO_V1`'s historical ridge model and its +0.30% rule, on corrected candles.
- Logistic regression, random forest, LightGBM, and their average. Hyperparameters are fixed in code, not tuned.
- Input sets: market only, news only, market plus news.
- A pretrained time-series model (Chronos-Bolt) zero-shot, on price history only.
- Every classifier predicts DOWN / NEUTRAL / UP, where UP must clear the round-trip cost.

## Decision rule
Expected net return = class probabilities times the class mean returns of the training data, minus cost. Buy when it is
positive and the score is in the top 100%, 20%, 10% or 5% of the model's own earlier out-of-fold scores.
One position per asset, three at most, 20% of equity each: the paper accounts' limits.

## Choosing the champion (validation only)
A candidate is eligible only if all hold: at least 100 trades; positive mean net return at stress cost; positive in at
least 60% of quarters; log loss better than the training class frequencies. The eligible candidate with the highest
annualised Sharpe ratio becomes champion. The deflated Sharpe ratio is reported with the full number of trials.
If nobody is eligible there is no champion, and the system's recommendation is to abstain.

## Holdout success (all required before anyone may call this an edge)
1. At least 50 trades.
2. The 5th percentile of mean net return per trade is above zero (calendar-week block bootstrap), and the p-value
   survives Holm correction across every candidate evaluated on the holdout.
3. Sharpe ratio above buy and hold over the same period.
4. Mean still positive without the three best trades.
5. Log loss better than the training class frequencies.

Detecting +0.3% per trade when trades have a 3% standard deviation needs about 620 independent trades. Smaller samples
can reject a bad model, but cannot prove a good one.

## LLM study
- Model: local `gemma4:12b`. Documented pre-training cutoff: January 2025. A recall probe is reported with the results.
- Only stories after the cutoff are used: development 2025-04-01 to 2025-12-31, holdout 2026-01-01 to 2026-12-25.
- Sample: stories that do not merely describe a price move, confirmed by a second outlet, timed at that second
  outlet; 200 per period, drawn with seed 7, spread evenly over the months.
- Configurations, scored on identical events: single analyst; bull, bear and chair committee; quantitative model alone;
  LLM event extraction plus quantitative model; committee plus quantitative model with calibration.
- Primary horizon 24h, secondary 4h. Calibrators and combiners are fitted on the development period only.
- Primary measures: rank correlation with realised return, and log loss against class frequencies.
- Independent check: two public datasets whose LLM scores were stored when the headline arrived.

## Forward
Shadow predictions are written before outcomes exist. Forward results outrank every backtest in this repository.

## Deviations
Recorded before the affected outcomes were looked at.
1. Class mean returns are learned in units of each asset's 7-day volatility and rescaled to the current one, because
   one pooled mean would fit neither BTC nor SOL. Decided before the first run.
2. Stories actionable in the same hour for the same asset are merged into one sample, because they share one label.
3. LLM study: 120 events per period instead of 200, and shorter free-text fields. The local model writes about 11
   tokens per second, so the original size needed over four hours. Decided before any LLM output was joined to a price.
4. `cryptobriefing.com` stopped answering after 1,000 posts and was dropped entirely.
5. The first attempt at the holdout's event samples ran out of memory and wrote no result; it was rerun unchanged.
6. The quantitative member of the LLM study is the NumPy softmax model on market inputs, trained up to each period's
   start, because it is the one the shadow engine uses. Buys are counted at a stated or estimated P(up) of at least 50%.
   The scoring code was committed before any LLM answer was joined to a price.
