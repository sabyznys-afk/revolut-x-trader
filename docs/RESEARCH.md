# Research, universe, portfolio and evaluation

Code collects data, a local model reasons over one prepared dossier, deterministic rules decide what may
trade, and only validated Revolut X observations can fill a paper order.

## Collector

```powershell
python run_bot.py research-collect --once
```

```powershell
python run_bot.py research-daemon --interval 300
```

```powershell
python run_bot.py research-status
```

```powershell
python run_bot.py research-sources
```

It runs without the reasoning model and independently of the trading loop. Each source has its own
health, failure count and cooldown; one outage does not stop the others. Items are stored with their
retrieval time and content hash, and syndicated copies count as one origin. Article text is fetched only
from allowlisted publishers, over HTTPS, to public addresses, with size and redirect limits.

## Optional X connector

Off by default. Posts are billed per read, so there is a daily cap (`research.x.max_posts_per_day`).

1. Get a bearer token for the official X API.
2. Set `research.x.enabled: true` in `config/trading_config.yaml`.
3. Set the token in the environment of the collector process, never in a file in this repository:

```powershell
$env:X_API_BEARER_TOKEN = "<your token>"
```

`python run_bot.py x-status` shows `X_CONNECTOR_DISABLED`, `AUTH_MISSING` or the current state, posts read
and estimated cost. Posts are passed to the model as untrusted chatter and can never confirm an event.

## Market data

| Data | Source | Limit |
| --- | --- | --- |
| Rates, USD index, oil, S&P 500, Nasdaq, VIX, EUR/USD, inflation, employment, GDP | FRED CSV | Published with a lag; the broad USD index is not DXY |
| Crypto history for relative strength, correlation, beta | Kraken public OHLC | Research only, never a fill price |
| Executable bid/ask | Revolut X page, read by the Antigravity worker | The only price a paper order can use |
| Gold, ETF flows, stablecoins, exchange flows, funding, open interest, liquidations, dominance, breadth, rate expectations | none bundled | Import your own records, or they show as unavailable |

Yahoo Finance is not used: its terms forbid automated collection and it has no official public API.

Import records you sourced yourself:

```powershell
python run_bot.py observations-import observations.json
```

```json
[{"metric": "gold_usd", "value": 0, "unit": "USD/oz", "source": "name of your source",
  "observed_at": "2027-01-01T12:00:00Z"}]
```

A result counts as a surprise only if a consensus was recorded before the release:

```powershell
python run_bot.py expectations-import expectations.json
```

```json
[{"release_id": "US-CPI-2027-01", "country": "US", "indicator": "CPI", "unit": "% y/y",
  "published_at": "2027-01-14T13:30:00Z", "consensus_estimate": 0, "consensus_source": "name of your source",
  "consensus_retrieved_at": "2027-01-13T09:00:00Z", "actual_value": null, "actual_source": null}]
```

Replace the zeros with real figures. FRED actuals are not consensus.

## Asset universe

Candidates: BTC, ETH, SOL, XRP, ADA, DOGE, LINK, AVAX, DOT, LTC, BCH against EUR. The four configured
pairs are approved by configuration. Nothing here has confirmed that Revolut X lists the others.

```powershell
python run_bot.py universe-verify
```

With the Antigravity worker running, this queues one read-only scan. Then approve a pair that was observed
with a real bid and ask:

```powershell
python run_bot.py universe-approve ADA-EUR
```

`python run_bot.py market-universe` shows each asset's state and evidence.

## Several positions at once

Exits run first. Entries are ranked by confidence-weighted net expected value per unit of stop distance,
with one signal per pair and per event. Each account then applies its own limits:

| Limit | Value |
| --- | --- |
| Risk per trade | 0.5% of equity |
| One position | 20% |
| Total exposure | 70% |
| Open positions | 3 |
| Daily realised loss | 2% |
| Same event cluster | 25% |
| Price-correlated assets (30-day correlation 0.8+, or unknown) | 40% |

Long-only spot. No margin, leverage, borrowing or shorting.

Each open position records `HOLD`, `EXIT`, `PENDING_EXIT_DATA` or `NO_ACTION` every cycle. An exit asked
for while prices are stale stays pending until a validated price can fill it.

## Historical evaluation

```powershell
python run_bot.py dual-paper-backtest
```

It replays only theses the committee actually wrote near publication time, separately for each account,
with fees, spread, slippage, FX, minimum size and the limits above. With enough data it adds a BTC
buy-and-hold benchmark and a chronological 70/30 hold-out. It does not re-ask today's model about past
news, so it reports `evaluable: false` until forward theses exist. Candle history is short.

## Seven-day forward experiment

```powershell
python run_bot.py dual-paper-preflight
```

Lists what still blocks the start. The clock starts only on a tick whose own Revolut X scan validates, with
the reasoning model available, both ledgers reconciled and no emergency stop. At the end the runner writes
daily reports and one experiment comparison. Worker setup: [ANTIGRAVITY_WORKER.md](ANTIGRAVITY_WORKER.md).
