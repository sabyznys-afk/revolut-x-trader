# PAPER_AI_HYBRID_V1: architecture

**Status: shadow mode.** It records forecasts. It cannot trade, and every decision it stores is `NO_TRADE`, because
no candidate has passed the holdout gates. `PAPER_NEWS_MACRO_V1`, its accounts and its session are unchanged.

## Data flow
```
experiment database (opened read-only)      public Binance bars, funding, FRED
   verified events, V1 decisions, quotes                 |
                 |                                       v
                 |                     37 point-in-time market features
                 |                                       |
                 v                                       v
        event filter  ------------------->  softmax forecaster, 5 horizons
                 |                                       |
     optional Gemma committee                 cost and confidence rule
     (stored, no influence)                              |
                 |                                       v
                 +------------->  raw signal + decision (NO_TRADE)  ---> shadow database
                                                                            |
                         outcome added once the horizon has passed  <-------+
```

## Modules in `revolut_x_trader/prediction/`
| Module | Job |
|---|---|
| `datasets.py` | Collects public history: prices, funding, macro series, publisher archives |
| `features.py` | Hourly features from closed bars only; later corrections and release delays are respected |
| `events.py` | Groups headlines into stories, stamps them at first publication, dates corroboration separately |
| `evaluation.py` | Costs, folds, trade simulation, bootstrap, Holm, deflated Sharpe, calibration |
| `experiments.py` | Walk-forward comparison, champion selection, holdout lock |
| `llm.py`, `llm_study.py` | Gemma roles with fixed answer formats; scoring on identical events |
| `v1_replay.py` | V1's own historical model on the corrected data |
| `model.py` | The runtime forecaster, NumPy only; `shadow_model_v1.json` holds every coefficient |
| `shadow.py` | Predict, record, resolve, report |

## Roles
| Role | Who does it | Influence today |
|---|---|---|
| Event intelligence | Deterministic filter: confirmed, not retracted, real timestamp, within V1's 48-hour limit, covered coin. Fresh events V1 judged are always included, and marked | Decides which events get a forecast |
| Extraction: novelty, surprise, priced in, materiality | Gemma 4 12B | None, recorded |
| Macro and market structure | Features: VIX, yields, dollar, Nasdaq, BTC, funding, volume, volatility, trend | Forecast |
| Bull, bear, chair | Gemma 4 12B | None, recorded |
| Decision | Fixed rule in code | Full |

An LLM cannot raise a size, skip a check or turn a `NO_TRADE` into a trade. News text is passed as untrusted data.

## Prediction
For each asset (BTC, ETH, SOL, XRP) and horizon (1, 4, 24, 72, 168 hours): P(down), P(neutral), P(up), expected gross and
net return, an 80% range, expected adverse and favourable move, cost, uncertainty, the three strongest coefficients for
and against, what would invalidate it, and which inputs were missing. The reasons are read off the coefficients; no
explanation is generated after the fact.

- "Up" means a rise larger than the 0.26% round-trip cost.
- Features use bars that closed before the forecast. The outcome starts at the next full hour.
- At 72 and 168 hours this model did worse than plain class frequencies, so it reports those frequencies, labelled
  `class_frequencies`, and never signals.
- A missing price bar means no forecast for that asset. Nothing is filled in.

The forecaster is the logistic model, not the research champion. The champion is an average of three models that needs two
more libraries at run time, and it did not earn them: it failed the holdout.

## Decision
| Signal | When |
|---|---|
| `BUY` | Flat, expected net return above zero and in the top 5% of recent scores, and the account limits allow a size |
| `SELL` | Only closes an existing hypothetical long: stop, target, horizon end, or a forecast below minus the cost |
| `HOLD` | A hypothetical long is open and none of the above applies |
| `NO_TRADE` | Everything else, including bearish while flat. Nothing is ever shorted |

A `BUY` ticket carries pair, entry, EUR amount, quantity, stop, target, horizon, expected net return, fees, slippage,
maximum risk and the sizing reason, for both the 1,000 and 500 euro accounts. It reuses V1's sizing code and limits:
0.5% risk per trade, 20% per position, 70% total exposure, three positions. The signal is stored as a hypothesis while
the stored decision stays `NO_TRADE`. Stops and targets are checked once per pass against the last hourly close, so
hypothetical exits are approximate; the scored outcome is always the fixed-horizon return.

## Safety
- The experiment's database is opened read-only, and a test compares its bytes before and after a run.
- The package imports nothing from the browser, engine or storage modules; a test enforces this.
- Predictions are append-only and hash-chained. `verify` detects later changes.
- The emergency stop halts shadow passes too.

## Use
```powershell
python -m revolut_x_trader.cli --config <your config> ai-shadow run --interval 3600
python -m revolut_x_trader.cli --config <your config> ai-shadow report
python -m revolut_x_trader.cli --config <your config> ai-shadow verify
```
`--source-db` picks the experiment database, `--shadow-db` the output, `--llm` also records the Gemma committee.

## Optional: PAPER_CLAUDE_OPUS_V1

Claude Opus 5.6 as an independent analyst through the official Claude API. It is a second, separate shadow strategy:
own command, own database, own budget. The hybrid shadow above neither imports nor waits for it.

| Module | Job |
|---|---|
| `packets.py` | One event packet for every provider, the instructions, the answer format, the validator and the tickets |
| `claude.py` | The provider, the access check and the cost ledger |
| `claude_study.py` | The comparison on fixed events ([protocol](CLAUDE_OPUS_PROTOCOL.md), [results](CLAUDE_OPUS_EVALUATION.md)) |
| `claude_shadow.py` | Forward forecasts for live events, recorded before the outcome |

To switch it on, all three are needed:
1. `pip install anthropic`
2. the environment variable `ANTHROPIC_API_KEY`, set on this computer with a key from the
   [Claude Console](https://platform.claude.com/). A claude.ai or Claude Code sign-in is not used.
3. `claude.max_budget_usd` above 0 in the configuration. It is the lifetime limit for the whole ledger.

```powershell
python -m revolut_x_trader.cli --config <your config> claude-shadow status
python -m revolut_x_trader.cli --config <your config> claude-shadow run
python -m revolut_x_trader.cli --config <your config> claude-shadow report
```

- Before a call is sent, its worst-case cost is reserved in the ledger. If that would exceed the total budget or the
  token limit for one event, the call is not made. If a reply is lost, the reservation stays counted as spent.
- The ledger stores model, API version, prompt version, effort, request id, tokens and cost for each call. It never
  stores the key.
- The address is fixed to `api.anthropic.com`, there are no automatic retries, no tools and no fallback model. Another
  model's answer would be scored as if it were Opus 5.6, so it is rejected.
- `BUY` views carry a full ticket for EUR 1,000 and EUR 500. The stored decision is always `NO_TRADE`.
- Claude Opus 5.6 requires 30-day data retention at Anthropic. Packets contain public news and market data only, no
  account information.
