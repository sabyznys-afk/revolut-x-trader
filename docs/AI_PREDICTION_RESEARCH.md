# AI prediction research

Literature as of 1 January 2027, and what it implies for this project. Our own measurements are in
[AI_PREDICTION_EVALUATION.md](AI_PREDICTION_EVALUATION.md).

## Short answer
The literature does not support a system in which language models decide trades. It supports a narrow one: simple,
regularised quantitative forecasts with honest probabilities, LLMs used to turn text into structured facts, strict
costs, and abstaining most of the time. Claims of large LLM trading returns mostly come from short bull-market tests,
from periods the model had already read about, or from tests without costs.

Titles and dates of the arXiv entries were checked against arXiv on 1 January 2027; arXiv dates are the first version. Most entries are preprints: treat single results as leads, not as facts.

## 1. LLM reasoning and trading agents
| Source | Date | What it shows | Consequence here |
|---|---|---|---|
| [The Alpha Illusion](https://arxiv.org/abs/2605.16895) | 2026-05-16 | Reported LLM alpha often does not survive a stricter evaluation | Costs, holdout and corrections are mandatory |
| [LLM Trading Agents Earn Beta, Not Alpha](https://arxiv.org/abs/2611.19530) | 2026-11-14 | 91 runs, no significant alpha; 78% of return was market exposure | Always compare with buy and hold |
| [Profit Mirage](https://arxiv.org/abs/2510.07920) | 2025-10-09 | Results collapse once the test period lies after the training cutoff | Score LLMs only on events after their cutoff |
| [StockBench](https://arxiv.org/abs/2510.02209) | 2025-10-02 | A contamination-free, multi-month trading benchmark | Post-cutoff design |
| [Can LLM-based Financial Investing Strategies Outperform the Market in Long Run?](https://arxiv.org/abs/2505.07078) | 2025-05-11 | LLM advantages shrink over longer periods and broader samples | Several years, several regimes |
| [LiveTradeBench](https://arxiv.org/abs/2511.03628) | 2025-11 | Live evaluation avoids backtest leakage | Forward shadow record |
| [TradingAgents](https://arxiv.org/abs/2412.20138) | 2024-12 | The analyst, bull/bear and manager pattern | The committee tested here |
| [AlphaQuanter](https://arxiv.org/abs/2510.14264) | 2025-10-16 | For smaller models one agent beat a debate | Our model is small: test one agent first |
| [Market-Dependent Communication](https://arxiv.org/abs/2511.13614) | 2025-11-17 | Quality of agent conversation was unrelated to returns | Persuasive reasoning is not evidence |
| [Unanimously Bullish](https://arxiv.org/abs/2611.38503) | 2026-11-28 | Errors of agents correlate at 0.96, about 1.03 effective voters | Roles on one model are not independent votes |
| [Reliable Evaluation of Financial Multi-Agent Systems](https://arxiv.org/abs/2603.27539) | 2026-03-29 | Evaluation pitfalls specific to agent systems | Identical events for every configuration |
| [Can ChatGPT Forecast Stock Price Movements?](https://arxiv.org/abs/2304.07619) | 2023-04-15 | Headline scores predicted next-day stock returns; the effect is strongest where trading is hard | Motivates news scoring; crypto majors are the opposite case |
| [LLMLagBench](https://arxiv.org/abs/2511.12116) | 2025-11 | True knowledge cutoffs can differ from stated ones | We probe recall ourselves |
| [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770) | 2026-07 | States the local model's training cutoff | Test window starts April 2025 |

## 2. Forecasting by language models and calibration
| Source | Date | What it shows | Consequence here |
|---|---|---|---|
| [ForecastBench](https://arxiv.org/abs/2409.19839) | 2024-09 | A leak-free benchmark of questions about the future | Predictions are stored before outcomes exist |
| [Evaluating LLMs on Real-World Forecasting](https://arxiv.org/abs/2507.04562) | 2025-07 | 464 questions: frontier models still clearly behind expert forecasters | Raw LLM probabilities need checking |
| [Conformal Predictive Portfolio Selection](https://arxiv.org/abs/2410.16333) | 2024-10-19 | Conformal ranges for return forecasts | 80% ranges come from held-out residuals |
| [Coverage-constrained selective prediction for crypto](https://eprints.gla.ac.uk/392802) | n/a | Trading fewer, more confident signals under a coverage limit | Coverage thresholds of 100/20/10/5% |

## 3. Quantitative forecasting
| Source | Date | What it shows | Consequence here |
|---|---|---|---|
| [Re(Visiting) Time Series Foundation Models in Finance](https://arxiv.org/abs/2511.18578) | 2025-11-23 | Zero-shot models underperform boosted trees on returns | Chronos is a baseline, not the core |
| [Machine Learning-Based Bitcoin Trading Under Transaction Costs](https://arxiv.org/abs/2606.00060) | 2026-05-19 | 27-fold walk-forward; a cost-aware filter is needed; no model dominates statistically | Trade only above cost |
| [Explainable patterns in crypto microstructure](https://arxiv.org/abs/2602.00776) | 2026-01-31 | Order-book patterns repeat across coins at short horizons | Useful only with order-book history, which we lack |
| [The Quarter-Hour Effect](https://arxiv.org/abs/2607.09426) | 2026-07-10 | Order imbalance at quarter-hour opens predicts returns over 4 to 12 hours | The best untested lead; needs minute-level trade data |
| [Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) | 2014 | Corrects a Sharpe ratio for the number of trials | Reported with all 960 trials |
| [Probability of Backtest Overfitting](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253) | 2015 | The best backtest is often the most overfitted | Champion fixed before the holdout |

## 4. News, macro and crypto
| Source | Date | What it shows | Consequence here |
|---|---|---|---|
| [Crypto news outlets', influencers' Twitter activity and market prices](https://arxiv.org/abs/2411.05577) | 2024-11-08 | LLM-detected buy signals show a mixed relation to prices across coins and periods | Extraction tested separately from deciding |
| [CryptoPulse](https://arxiv.org/abs/2502.19349) | 2025-02 | Joins market, macro and news sentiment inputs | Market, news and combined inputs are compared |
| [The Bitcoin-Macro Disconnect, New York Fed](https://www.newyorkfed.org/research/staff_reports/sr1052) | 2023-02 | Bitcoin barely reacts to macro announcements | A macro story is not a crypto signal by default |
| [Bitcoin Does Not Hedge Inflation](https://arxiv.org/abs/2301.10117) | 2023-01-24 | Questions the inflation-hedge story | Same |

## What was not covered
TFT, LSTM/GRU, TCN, TimesFM, XGBoost and CatBoost were not benchmarked. LightGBM stands in for boosted trees and
Chronos-Bolt for pretrained sequence models. With price features this weak, more architectures would mainly add trials
to correct for. Order-book models were not tested because no legitimate multi-year order-book history was available.

## Recommended architecture
1. Deterministic event verification and timestamps.
2. A small, regularised, calibrated quantitative model.
3. An LLM for structured extraction and for an explicit counter-case, recorded but without a vote until it earns one.
4. A decision rule that trades only above cost and above an uncertainty threshold, and abstains otherwise.
5. An append-only forward record as the only evidence that can promote a strategy.
