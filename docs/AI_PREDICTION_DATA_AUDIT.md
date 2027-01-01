# Data audit

## What the project had already collected
Read-only copies of the main and demo databases, 1 January 2027.

| Check | Main | Demo |
|---|---:|---:|
| News events | 462 | 485 |
| Confirmed | 194 | 229 |
| Median delay from publication to detection | 93 h | 219 h |
| Detected within one hour | 27 | 10 |
| Publication time in the future | 1 to 2 | 1 to 2 |
| Events with an estimated timestamp | 1 | 1 |

- Hourly candles start on 21 December 2026. Everything older is daily. The two were stored in one table and the old
  evaluator mixed them; see [the evaluation](AI_PREDICTION_EVALUATION.md#why-v1s-historical-evaluation-failed).
- 29 Revolut X order-book snapshots exist. That is enough to check spreads, not to train anything.
- There is no archive of market expectations, so "surprise" versus consensus cannot be measured historically.
- Most events concern no covered coin: 318 of the demo's 485 name no asset.

**Conclusion:** the collected history cannot evaluate any strategy. Most events were found days after publication.

## History collected for this study
| Data | Source | Coverage |
|---|---|---|
| Hourly prices in EUR | Binance public data | BTC, ETH, XRP from 2020-01; SOL from 2021-05 |
| Hourly prices in USDT, volume, taker buying | Binance public data | Same coins |
| Perpetual funding | Binance public data | About 7,700 readings per coin |
| VIX, 2- and 10-year yields, dollar index, Nasdaq | FRED | About 1,850 days each |
| Headlines | Public archives of six crypto publishers | 168,465 from 2022-01 to 2026-12 |

Two EUR price hours are missing since 2022; they stay missing. The price venue is Binance, not Revolut X.

## Keeping the history point-in-time
- Every feature uses bars that closed before the decision. Tests rewrite the future and check that nothing changes.
- FRED values count as known 48 hours after their date, the dollar index after 9 days.
- A story gets its first publisher's publication time, and is tradable 10 minutes later at the earliest. Retrieval time is
  never used as publication time.
- A "confirmed" story is dated at its second independent outlet, a median of 4.5 hours after the first.
- 16.2% of pages were edited more than 10 minutes after publication. Their excerpts are discarded. Titles could also
  have been edited and this cannot be detected, which is a remaining leak in the news features' favour.

## Every exclusion
| Step | Left out | Remaining |
|---|---|---:|
| Promotional or sponsored posts | 1,120 | 168,465 headlines |
| Same story at several outlets, merged | 3,972 | 164,493 stories |
| No tradable coin named | 69,846 | |
| Reports or opinions about a past price move | 30,665 | 63,981 samples |
| Same coin and hour, merged into one sample | 24,604 | 39,377 |
| Outside the usable time window | 1 | |
| For the confirmed sample: only one outlet | 62,606 | 1,375 |

One publisher, cryptobriefing.com, was excluded because its archive stopped after 1,000 posts.
CoinDesk and CryptoCompare need a key, and GDELT refused the requests; none of these was used.

Sample balance: BTC 49,871, ETH 7,371, XRP 3,780, SOL 2,959 before merging.

## Language-model contamination
Gemma 4 12B states a January 2025 training cutoff. We asked it for BTC prices on past dates: it knew them roughly until
early February 2025, was 31% off for 8 April 2025, and gave none after that. Only events from April 2025 on are used to
score it. This limits recall of outcomes; it cannot prove that there is none. Earlier periods would not be a fair test of
any LLM, so no LLM result before April 2025 is reported.

## Limits that remain
1. No order-book history, no consensus expectations, no social-media archive.
2. Six English-language crypto publishers. No wire services, so stories arrive later than a professional sees them.
3. Binance prices stand in for Revolut X. Spread is an assumption, checked against only 29 snapshots.
4. Four coins that move together: 26,000 samples contain far fewer independent observations.
5. These four coins are today's survivors, which flatters every long-only backtest.

## Forward collection
The shadow engine stores inputs, forecasts and outcomes from now on. To add what cannot be bought later: keep the
Revolut X snapshots, record expectations before scheduled releases with the existing `expectations-import`, and cut
detection delay, since a story found 93 hours late is not tradable.
