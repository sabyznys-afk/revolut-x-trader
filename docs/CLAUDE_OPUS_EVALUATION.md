# Claude Opus 5.6 as the primary investment analyst: results

2027-01-01. Rules, sample and scoring: [CLAUDE_OPUS_PROTOCOL.md](CLAUDE_OPUS_PROTOCOL.md). Paper research only; no
forecast here could reach a paper account or an exchange.

**Conclusion: no evidence of a tradable edge.** Claude gave far better probabilities than Gemma 4 12B, but not
measurably better ones than fixed historical class frequencies or the quantitative model. It recommended no trade on
any of the 80 events, so its BUY selection could not be tested. It should not become the primary intelligence provider.

## What was run

| Arm | Events | Status |
|---|---|---|
| A Claude alone | 80 of 80 | Complete, through Claude Code instead of the API (protocol, deviation 1) |
| C Gemma alone | 58 of 80 | Stopped early; the 22 missing events include the last 19 in time |
| D Quantitative model | 80 of 80 | Complete |
| E Consensus with the quantitative model | 80 Claude, 58 Gemma | Complete for the answers available |
| B Claude with quantitative features | 0 | Not run, by the owner's decision |
| F Bull, bear and chair committee | 0 | Not run, by the owner's decision |
| Memory questions for Claude | 0 | Not run |

Events run from 1 November to 24 December 2026: nine calendar weeks, 67 of 80 on Bitcoin, all in a falling market.

## Forecast quality at 24 hours (primary measure)

Lower log loss and Brier score are better. Outcomes: 38 down, 9 neutral, 33 up.

| Provider | Log loss, 80 events | Log loss, 58 common events | Brier, 58 common events |
|---|---|---|---|
| Claude alone | 0.958 | 0.967 | 0.594 |
| Claude + quantitative consensus | 0.960 | 0.969 | 0.594 |
| Quantitative model | 0.967 | 0.976 | 0.598 |
| Class frequencies before November | 0.968 | 0.980 | 0.599 |
| Gemma + quantitative consensus | | 1.084 | 0.658 |
| Gemma alone | | 1.462 | 0.881 |

Paired differences, 90% interval from resampling whole weeks, Holm adjustment over all pairs:

| Comparison | Events | Log loss gain | Interval | Adjusted p |
|---|---|---|---|---|
| Claude over Gemma | 58 | +0.495 | 0.246 to 0.718 | < 0.01 |
| Claude over class frequencies | 80 | +0.009 | -0.007 to 0.026 | 1.0 |
| Claude over the quantitative model | 80 | +0.009 | -0.033 to 0.051 | 1.0 |
| Claude alone over its consensus with the quantitative model | 80 | +0.002 | -0.019 to 0.023 | 1.0 |
| Quantitative model over Gemma | 58 | +0.486 | 0.245 to 0.709 | 0.01 |

Seven to nine weeks are few for this kind of interval, so small p-values are approximate.

**Why Gemma scored badly.** It gave "neutral" (a move within 0.26%) an average probability of 52% at 24 hours, although the
instructions define it. That happened in 9 of 80 events. Claude gave it 8%. The gap is mostly about knowing how much these
coins move, not about knowing the direction.

### Other horizons, all 80 events (log loss)

| Provider | 1 h | 4 h | 24 h | 72 h | 168 h |
|---|---|---|---|---|---|
| Claude alone | 1.082 | 1.071 | 0.958 | 0.890 | 0.762 |
| Quantitative model | 1.095 | 1.072 | 0.967 | 0.883 | 0.752 |
| Class frequencies | 1.106 | 1.068 | 0.968 | 0.883 | 0.753 |
| Gemma alone (58 events) | 1.138 | 1.351 | 1.462 | 1.630 | 1.759 |

Claude is ahead of class frequencies at 1 and 24 hours and behind at 4, 72 and 168 hours. Only the 24-hour differences were
tested. Claude's direction was right in 57% of the 51 events where it leaned and the price moved; its rank correlation
with returns was -0.01.

Breakdowns had at least 10 events only for Bitcoin, the category "other" and the number of outlets. Claude's largest lead
over class frequencies in any of them was 0.02. No comparison of market regimes is possible.

## Trades at 24 hours, after costs

| Provider | BUYs | Coverage | BUYs that gained | Non-overlapping trades | Mean per trade | Interval |
|---|---|---|---|---|---|---|
| Claude alone | 0 of 80 | 0% | | 0 | | |
| Gemma alone | 0 of 58 | 0% | | 0 | | |
| Quantitative model | 24 of 80 | 30% | 42% | 16 | +0.15% | -2.34% to +3.05% |

Without its three best trades the quantitative model averages -1.66% per trade. Counting all 24 BUYs, overlapping ones
included, EUR 200 each would have lost EUR 62.

To compare selection without BUYs, the protocol takes the quarter of events each provider likes best (all 80 events):

| Provider | Non-overlapping trades | Mean per trade | Interval |
|---|---|---|---|
| Claude alone | 13 | -1.62% | -2.98% to -0.14% |
| Quantitative model | 13 | -0.44% | -2.96% to +3.41% |
| Claude + quantitative consensus | 12 | +0.49% | -2.82% to +4.06% (-2.01% without the best three) |

Claude's probability of a rise stayed between 43% and 48%, so this ranking rests on very small differences.

## Cost

491,000 tokens in total. At list prices the 80 forecasts would have cost $3.43, or $0.043 each, with a median of 11
seconds. Nothing was billed per forecast, because the run used a subscription. With no BUYs there is no profit to set
against it. At $0.064 per event (the planning estimate) and one BUY in ten events, Claude would need about 0.32% extra
profit per EUR 200 trade, or 0.64% per EUR 100 trade, just to pay for itself.

## The ten questions

1. **Is Claude better than Gemma?** Yes at estimating probabilities, clearly and at 24 hours, on 58 events. Not shown for
   trading: neither recommended a single BUY.
2. **Better than the quantitative models?** Not shown. The lead is 0.009 and the interval includes zero.
3. **Does quantitative information improve Claude?** Unknown for features in the prompt (arm B was not run). Averaging
   Claude with the quantitative forecast made no measurable difference.
4. **Does a multi-agent Opus committee help?** Unknown. Arm F was not run.
5. **Does Claude see implications ordinary models miss?** Not shown. Its written reasoning was not graded, and its
   forecasts carry no measurable extra information.
6. **Does it understand what is priced in?** Not shown. It rated every event 7 to 9 out of 10, so the score does not
   separate events.
7. **Are its BUY selections better?** Cannot be judged: there were none. The events it liked best lost money.
8. **Does the advantage cover the API cost?** No. There is no trading advantage to pay for it.
9. **Can it show a genuinely prospective edge?** Not yet. All 80 outcomes were already known when it was asked. Only
   forecasts stored before the outcome count, and there are none.
10. **Should Claude become the primary provider?** No. It may be worth testing further as a hypothesis generator. The gates
    in the protocol (200 resolved forward events, 50 BUYs, 12 weeks) stay in force.

## Limits

- The agents could see a project note saying that an earlier study "found no edge". It could have pushed Claude towards
  even odds and NO_TRADE. The absence of BUYs is therefore not clean evidence of caution, and this result is not clean
  evidence about the API version.
- Gemma's run was cut short before its answers were scored, but after Claude and the quantitative model had been. The
  missing events are mostly the latest ones, so its column covers a slightly different period.
- Without the memory questions, leakage of November and December events into Claude's training was not probed. Claude's
  flat forecasts give no sign of it, which proves nothing.
- The quantitative model had already been evaluated on this period. Its scores here are not fresh evidence.
