# What the strategy research found

**No edge demonstrated.** 455 variants from 15 families were tested on 2018 to 2022. The 44 chosen ones were tested on 2023 to 2025, and
none met all nine requirements of the [protocol](STRATEGY_RESEARCH_PROTOCOL.md). In those three years none of them had a better Sharpe
ratio than simply holding Bitcoin. The data of 2026 was therefore never opened.

All figures here are backtests on Binance prices with the trading costs measured on Revolut X. None of them is real or paper trading.
Every attempt is listed in [strategy_attempts.csv](strategy_attempts.csv).

## What this does and does not mean

- **Nothing here justifies trading real money.**
- The requirements are strict. A strategy needs a true Sharpe ratio of about 2.75 for an even chance to pass. An ordinary advantage
  (1 to 2) would almost always be rejected. So the result is "no very strong edge", not "no edge exists".
- The thresholds were fixed before the results and were not loosened afterwards.

## The tested period for comparison

| Benchmark 2023–2025 | Sharpe | Return | Largest fall |
|---|---|---|---|
| Holding Bitcoin | 1.42 | 430% | 32% |
| Equal parts of the 50 most traded coins | 0.13 | -39% | 78% |

## Development, 2018 to 2022

Rounds one and two. These figures were used to choose, so they flatter. Bitcoin had a Sharpe ratio of 0.43 in this period.

| Family | Variants | Sharpe, median | Sharpe, best | Share better than Bitcoin |
|---|---|---|---|---|
| `blend` | 2 | 1.73 | 1.78 | 100% |
| `learned` | 36 | 1.15 | 1.76 | 100% |
| `breakout` | 42 | 1.04 | 1.39 | 100% |
| `volume_momentum` | 24 | 0.89 | 1.69 | 92% |
| `timing` | 44 | 0.84 | 1.16 | 98% |
| `momentum` | 60 | 0.84 | 1.73 | 75% |
| `calm` | 24 | 0.81 | 1.35 | 75% |
| `trend` | 48 | 0.64 | 0.90 | 90% |
| `relative_value` | 36 | 0.20 | 0.80 | 31% |
| `panic` | 36 | -0.09 | 0.20 | 0% |
| `dip` | 54 | -0.16 | 1.17 | 24% |
| `weekday` | 28 | -0.30 | 1.10 | 14% |

What looked best here mostly fell apart later: `learned` and `momentum` went from 1.5 to 1.8 down to 0.3 to 0.9.

## Validation, round one

The numbers in the last column are the requirements of the protocol.

| Strategy | Parameters | Sharpe 2018–2022 | Sharpe 2023–2025 | Return | Largest fall | Alpha p | Deflated Sharpe | Trades | Failed requirements |
|---|---|---|---|---|---|---|---|---|---|
| `dip` | n 5, below 10, trend_days 200, coins 10 | 0.93 | 1.07 | 24% | 4% | 0.02 | 0.08 | 12 | 1, 3, 9 |
| `calm` | days 90, coins 20, hold 3, market 100 | 1.32 | 1.35 | 274% | 33% | 0.18 | 0.22 | 52 | 1, 2, 3, 9 |
| `dip` | n 5, below 10, trend_days 200, coins 30 | 1.17 | 1.35 | 66% | 7% | 0.01 | 0.17 | 23 | 1, 3, 7, 9 |
| `calm` | days 90, coins 50, hold 5, market 100 | 1.35 | 1.01 | 169% | 33% | 0.39 | 0.08 | 92 | 1, 2, 3, 9 |
| `breakout` | enter 50, leave 10, coins 20, market 100 | 1.30 | 0.94 | 121% | 32% | 0.37 | 0.07 | 312 | 1, 2, 3, 4 |
| `calm` | days 90, coins 50, hold 3, market 100 | 1.24 | 0.91 | 143% | 30% | 0.39 | 0.05 | 53 | 1, 2, 3, 9 |
| `dip` | n 5, below 10, trend_days 100, coins 10 | 0.57 | 0.75 | 6% | 3% | 0.06 | 0.02 | 4 | 1, 2, 3, 9 |
| `relative_value` | n 10, z 2, coins 10, market 100 | 0.69 | 0.53 | 43% | 26% | 0.65 | 0.01 | 150 | 1, 2, 3, 4 |
| `timing` | fast 5, slow 50, vol_target 0.5, eth 0.5 | 1.16 | 1.08 | 144% | 33% | 0.44 | 0.10 | 39 | 1, 2, 3, 4, 9 |
| `relative_value` | n 40, z 2.5, coins 10, market 100 | 0.59 | 1.01 | 121% | 23% | 0.29 | 0.07 | 49 | 1, 2, 3, 4, 9 |
| `timing` | fast 10, slow 50, vol_target 0.5, eth 0.5 | 1.12 | 0.98 | 123% | 35% | 0.55 | 0.08 | 28 | 1, 2, 3, 4, 9 |
| `learned` | ahead 7, ridge 3000, hold 3, market 100 | 1.76 | 0.92 | 128% | 51% | 0.56 | 0.06 | 88 | 1, 2, 3, 8, 9 |
| `trend` | windows 10/20/40, coins 2, vol_target 0.4, every 1 | 0.79 | 0.90 | 69% | 26% | 0.67 | 0.05 | 145 | 1, 2, 3, 4, 9 |
| `learned` | ahead 7, ridge 100, hold 5, market 100 | 1.50 | 0.77 | 108% | 55% | 0.65 | 0.04 | 158 | 1, 2, 3, 8, 9 |
| `learned` | ahead 7, ridge 3000, hold 10, market 100 | 1.65 | 0.75 | 110% | 55% | 0.66 | 0.03 | 286 | 1, 2, 3, 8, 9 |
| `breakout` | enter 100, leave 10, coins 20, market 100 | 1.39 | 0.64 | 57% | 33% | 0.57 | 0.02 | 236 | 1, 2, 3, 4, 9 |
| `momentum` | days 14, coins 50, hold 3, market 100 | 1.59 | 0.48 | 41% | 58% | 0.72 | 0.01 | 223 | 1, 2, 3, 8, 9 |
| `volume_momentum` | days 14, surge 1.5, coins 50, market 100 | 1.62 | 0.44 | 34% | 53% | 0.73 | 0.01 | 230 | 1, 2, 3, 8, 9 |
| `volume_momentum` | days 30, surge 1.5, coins 50, market 100 | 1.52 | 0.36 | 22% | 46% | 0.76 | 0.01 | 163 | 1, 2, 3, 8, 9 |
| `timing` | fast 5, slow 50, vol_target 1, eth 0.5 | 1.08 | 1.06 | 160% | 37% | 0.45 | 0.10 | 39 | 1, 2, 3, 4, 8, 9 |
| `trend` | windows 20/50/100, coins 10, vol_target 0.4, every 1 | 0.86 | 0.75 | 105% | 43% | 0.80 | 0.03 | 462 | 1, 2, 3, 4, 8, 9 |
| `breakout` | enter 20, leave 10, coins 20, market 100 | 1.29 | 0.69 | 78% | 38% | 0.64 | 0.03 | 466 | 1, 2, 3, 4, 8, 9 |
| `trend` | windows 10/20/40, coins 10, vol_target 0.4, every 1 | 0.90 | 0.66 | 78% | 46% | 0.82 | 0.02 | 765 | 1, 2, 3, 4, 8, 9 |
| `momentum` | days 30, coins 50, hold 5, market 100 | 1.68 | 0.30 | 3% | 54% | 0.87 | 0.00 | 263 | 1, 2, 3, 5, 8, 9 |
| `volume_momentum` | days 30, surge 1, coins 50, market 100 | 1.69 | 0.27 | -1% | 56% | 0.88 | 0.00 | 257 | 1, 2, 3, 5, 8, 9 |
| `relative_value` | n 10, z 2.5, coins 10, market 100 | 0.80 | 0.06 | 0% | 17% | 0.74 | 0.00 | 23 | 1, 2, 3, 4, 5, 9 |
| `momentum` | days 14, coins 50, hold 5, market 100 | 1.69 | 0.47 | 36% | 63% | 0.75 | 0.01 | 346 | 1, 2, 3, 5, 6, 8, 9 |
| `weekday` | days 4, coins 1, trend_days 50 | 0.56 | -0.22 | -14% | 30% | 0.90 | 0.00 | 98 | 1, 2, 3, 5, 6, 7, 9 |
| `weekday` | days 5, coins 5, trend_days 50 | 1.10 | -0.56 | -22% | 30% | 0.92 | 0.00 | 485 | 1, 2, 3, 5, 6, 7, 9 |
| `weekday` | days 5, coins 1, trend_days 50 | 0.49 | -0.98 | -22% | 27% | 0.98 | 0.00 | 97 | 1, 2, 3, 5, 6, 7, 9 |

The chance of seeing a best result like this among the 30 if none of them really beats Bitcoin is 89%.

## Validation, round two

Two more families, registered after round one. `panic` is based on an observation from round one, so its validation data was no longer
untouched.

| Strategy | Parameters | Sharpe 2018–2022 | Sharpe 2023–2025 | Return | Largest fall | Alpha p | Deflated Sharpe | Trades | Failed requirements |
|---|---|---|---|---|---|---|---|---|---|
| `blend` | 10 families | 1.78 | 0.90 | 80% | 24% | 0.61 | 0.05 | 713 | 1, 2, 3 |
| `blend` | 7 families | 1.69 | 0.85 | 104% | 35% | 0.65 | 0.04 | 821 | 1, 2, 3 |
| `panic` | fall_hours 24, sigmas 5, hold_hours 24, trend_days 100 | 0.20 | 0.58 | 30% | 12% | 0.14 | 0.00 | 47 | 1, 2, 3, 4, 9 |
| `panic` | fall_hours 72, sigmas 5, hold_hours 24, trend_days 100 | 0.13 | 0.33 | 6% | 5% | 0.29 | 0.00 | 21 | 1, 2, 3, 4, 9 |
| `panic` | fall_hours 24, sigmas 5, hold_hours 72, trend_days 100 | 0.18 | 0.42 | 21% | 21% | 0.26 | 0.00 | 52 | 1, 2, 3, 4, 7, 9 |

The same chance for these 5 is 65%.

## Round three: announcements and funding rates

Rounds one and two used prices alone. Round three asked whether two other kinds of information help.

### Scheduled announcements

Fed decisions, US inflation figures and US jobs figures have exact times that are known in advance. That makes them the cleanest possible
test of trading on events. 159 announcements from 2018 to 2022, half Bitcoin and half Ether:

| Rule | Held | Trades | Average after costs | Same rule on ordinary days | t | Smallest average that could be proven |
|---|---|---|---|---|---|---|
| Buy 24 hours before, sell just before | 24 h | 156 | -0.10% | -0.24% | -0.3 | 0.8% |
| Buy after a strong rise | 24 h | 35 | -0.38% | -0.05% | -0.6 | 1.7% |
| Buy after a strong rise | 72 h | 34 | -0.82% | 0.77% | -0.7 | 2.9% |
| Buy after a strong fall | 24 h | 19 | -2.82% | 0.40% | -2.0 | 3.5% |
| Buy after a strong fall | 72 h | 19 | -3.52% | 1.24% | -1.8 | 5.0% |
| Always buy after it | 24 h | 156 | -0.33% | -0.18% | -0.8 | 1.0% |
| Always buy after it | 72 h | 144 | -0.32% | 0.08% | -0.5 | 1.6% |

**No rule made money, so none was tested on 2023 to 2025.** After a strong fall prices kept falling, if anything, but a long-only spot
account cannot use that, and 19 trades prove little. The last column shows the limit of this test: an average gain below it would
probably have been missed. Forecasts of economists were not available, so the surprise itself was not tested, only the first reaction.

### Funding rates

What holders of perpetual futures pay each other, as a sign of crowding. 21 variants, nine on validation, the same nine requirements:

| Strategy | Parameters | Sharpe 2018–2022 | Sharpe 2023–2025 | Return | Largest fall | Alpha p | Deflated Sharpe | Trades | Failed requirements |
|---|---|---|---|---|---|---|---|---|---|
| `capitulation` | days 7, hold 3 | 0.80 | 1.06 | 23% | 5% | 0.04 | 0.06 | 13 | 1, 3, 4, 9 |
| `crowding` | days 1, above 0.8 | 0.31 | 1.30 | 285% | 32% | 0.43 | 0.16 | 39 | 1, 2, 3, 4, 9 |
| `crowding` | days 3, above 0.9 | 0.29 | 1.25 | 273% | 32% | 0.59 | 0.14 | 14 | 1, 2, 3, 4, 9 |
| `capitulation` | days 7, hold 7 | 0.70 | 1.20 | 51% | 8% | 0.07 | 0.05 | 13 | 1, 2, 3, 4, 9 |
| `crowding` | days 7, above 0.8 | 0.19 | 1.13 | 205% | 32% | 0.64 | 0.10 | 13 | 1, 2, 3, 4, 9 |
| `capitulation` | days 7, hold 14 | 0.57 | 1.04 | 54% | 14% | 0.13 | 0.05 | 12 | 1, 2, 3, 4, 9 |
| `unloved` | days 14, market 100 | 1.05 | 0.24 | -14% | 64% | 0.94 | 0.00 | 199 | 1, 2, 3, 5, 8, 9 |
| `unloved` | days 7, market 100 | 1.15 | 0.22 | -18% | 73% | 0.93 | 0.00 | 251 | 1, 2, 3, 5, 6, 8, 9 |
| `unloved` | days 3, market 100 | 1.19 | -0.15 | -58% | 72% | 0.99 | 0.00 | 303 | 1, 2, 3, 5, 6, 8, 9 |

`unloved`, the coins with the lowest funding, looked good in 2018 to 2022 and lost money afterwards. `crowding` was mostly just holding
Bitcoin, with less return. `capitulation` repeats the picture of `dip`: small, almost independent of Bitcoin, and only 13 trades in three
years. That is not evidence of skill, but both buy after panic, and it is the one idea worth watching on paper.

### What this means for the news-driven experiment

`python run_bot.py event-testability` counts what the collected events contain. On 2027-01-02, of 555 events in the database of the
running session, 229 were confirmed, 500 had an exact time, 27 were seen within an hour, 4 had a direction from the AI, none had a
recorded market expectation, and **none had everything a testable hypothesis needs**. Part of the delay is the first import of old
articles. Even with perfect events, a strategy that gains 1% per trade needs about 149 independent trades to be recognized. Seven days can
only show that the machinery works, not that the strategy earns money.

## The most interesting candidate

`dip` buys a sharp fall of a coin in a long uptrend and sells the recovery. It missed three requirements, fewer than any other round one
candidate, and it was almost independent of Bitcoin (alpha p = 0.02 with 10 coins, 0.01 with 30). But it made only 12 and 23 trades in
three years, in a few clusters. That is far too little to tell skill from luck, and with 35 candidates one or two such p-values are
expected by chance. `panic` was built to test the same idea with more trades, and it did not hold up.

`dip` with 10 coins is the default for **paper trading**, because it failed the fewest requirements (among equals, the higher Sharpe ratio
decides). It is labelled unproven everywhere. Expect weeks or months without a trade.

## With the limits of the platform

The platform risks at most 0.5% per trade, so its positions are small. The same signals, 2023 to 2025, with these limits and stops:

| Strategy | Return in three years | Sharpe | Largest fall | Invested on average |
|---|---|---|---|---|
| Bitcoin, bought at the start of 2023 | 24.6% | 1.41 | 4.1% | 11.4% |
| `calm`, 20 coins, hold 3 | 39.7% | 1.42 | 5.9% | 14.6% |
| `calm`, 50 coins, hold 5 | 39.0% | 1.39 | 5.9% | 14.1% |
| `breakout`, enter 50, leave 10 | 20.2% | 0.92 | 6.9% | 8.5% |
| `blend`, 7 families | 9.9% | 0.95 | 3.5% | 5.2% |
| `blend`, 10 families | 6.3% | 0.74 | 2.8% | 4.0% |
| `dip`, 30 coins | 4.1% | 0.90 | 1.4% | 0.5% |
| `dip`, 10 coins (paper default) | 2.9% | 0.92 | 1.0% | 0.3% |

This table was made after the verdict and played no part in it. `calm` earned more than Bitcoin here because more was invested. Per unit
of risk it was the same.

## Checks of the method

An independent review rebuilt the simulation and compared one variant of each round one family. The results agreed. It found no error that
flatters the results. It did find these weaknesses:

- Requirement 3 is stricter than it needs to be, and requirement 4 rejects families whose variants are all equally good.
- Requirement 9 was out of reach for `timing`, which trades too rarely.
- The three variants per family are often nearly the same strategy, so there were fewer than 35 independent tests.
- Weekly strategies depend on the weekday. The best `momentum` variant shows 0.47, and on the six other weekdays -0.21 to 0.34.
- The check for look-ahead did not look at weekly decisions. This is fixed. One variant per family was tested again and was clean.

None of this changes the verdict. For these checks the review looked at 2023 to 2025 outside the register, and nothing was chosen from it.

Limits that remain: Binance prices in USDT stand in for Revolut X prices, the writer of the strategies is a language model that roughly
knows how markets moved, and only paper trading from 2027 on is truly unseen.

## Repeat it

```powershell
python -m revolut_x_trader.quant.data data/research
python -m revolut_x_trader.quant.search data/research/daily.npz data/research/register
python -m revolut_x_trader.quant.judge data/research/daily.npz data/research/register data/research/judge.json
python -m revolut_x_trader.quant.report data/research/register attempts.csv tables.md data/research/judge.json
```

The first command may download for an hour or more. Price files are not in the repository. Round two adds `panic` to the search and the hourly file to
the judge, as described at the top of both files. Round three is `revolut_x_trader.quant.events` and `revolut_x_trader.quant.funding`.

## Known issues in the browser experiment

Found in the same review and left alone, because a change would alter the running seven-day experiment:

- The fee of an entry counts twice in the daily loss of a position opened and closed on the same day. This makes the limit stricter.
- The source filter finds the agency name "bea" inside words like "beats".
