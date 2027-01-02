# The algorithmic trading platform

A second application beside the browser experiment (`PAPER_NEWS_MACRO_V1`). It talks to the official
[Revolut X REST API](https://developer.revolut.com/docs/x-api/revolut-x-crypto-exchange-rest-api), trades by fixed rules without a
language model, and has its own books, configuration and terminal. The browser experiment is unchanged and shares nothing with it.

**No strategy has shown a reliable advantage so far.** Read [STRATEGY_RESEARCH_RESULTS.md](STRATEGY_RESEARCH_RESULTS.md) before
thinking about real money.

## Modes

| Mode | Prices | Orders | How to reach it |
|---|---|---|---|
| Research | historical | none | `python -m revolut_x_trader.quant.search` and `.judge` |
| Paper (default) | real, from Revolut X | simulated against the real order book, with fees and slippage | `mode: PAPER` in `config/platform.yaml` |
| Live | real | **real money** | locked, see below |

The mode is fixed when the program starts. Paper and live have separate folders and separate books, and neither ever falls back to the
other.

## Start

```powershell
pip install fastapi uvicorn pydantic httpx aiohttp lxml numpy pyyaml jinja2 cryptography
python -m revolut_x_trader.trading run        # trades on paper until you press Ctrl+C
python -m revolut_x_trader.trading terminal   # second window: http://127.0.0.1:8790
```

Paper trading needs no account and no key. Further commands: `once`, `status`, `stop "reason"`, `release`, `sell-all`, `check-api`,
`activate-live`, `deactivate-live`.

## How it trades

Once a day, two minutes after midnight UTC, the strategy reads the finished daily candles and says which share of the capital each coin
should have. The loop then compares that with what it holds, sells first, buys second, and puts a stop order at the exchange under every
holding. In between it checks every minute for fills, missing stops and differences between its books and the account. If the price is
already below the planned stop, it sells at the market. After a stop was hit, that coin is not bought again for five days.

| Part | Job |
|---|---|
| `quant/strategies.py` | Strategies. The backtest and the trading loop call the same function. |
| `trading/risk.py` | Decides on every order. Knows nothing about strategies. |
| `trading/orders.py` | Stores an order before sending it, sends it at most once, books fills, keeps the stops in place. |
| `trading/paper.py` | Simulated exchange: fills against the real order book. |
| `exchange/` | The real exchange. Strategies never see it. |
| `trading/killswitch.py` | Emergency stop. A file on disk, independent of everything else. |

## Limits

Defaults in `config/platform.yaml`, as shares of the capital:

| Limit | Default |
|---|---|
| Loss of one trade if its stop is hit | 0.5% |
| One coin | 20% |
| All coins together | 70% |
| Positions at the same time | 3 |
| Loss in one day | 2%, then no purchases until the next day |
| Losing trades in a row | 4, then no purchases for 24 hours |
| Fall from the highest value | 10%, then emergency stop |

Every purchase is also checked for spread, order book depth, age of the price, free balance and orders still open. Selling is never
blocked by a loss limit. There is no leverage, no short selling and no withdrawal function in the code.

A wide stop makes a position small: with a stop 15% away, 0.5% risk allows only 3.3% of the capital. Returns are therefore far smaller
than in an unlimited backtest, and so are losses.

## Emergency stop

Any of these blocks every purchase and every sale by the strategy at once:

- the red button in the terminal
- `python -m revolut_x_trader.trading stop`, or without the rest of the program
  `python -m revolut_x_trader.trading.killswitch engage --folder data/platform/paper`
- creating a file named `TRADING_STOP` in that folder

Protective stops stay at the exchange, and a missing one is still placed while the program runs. To also sell everything, use
`sell-all`: it engages the emergency stop, lets a running loop do the selling or does it itself, and repeats until nothing is left. It
works even if the live activation has expired. Only `release` ends the stop. If it was
the largest allowed fall that engaged it, use `release --accept-drawdown`; otherwise it engages again in the next cycle.

## Connecting a Revolut X account

Nobody but you should do this, and it is not needed for paper trading.

1. Create a key pair **outside this repository**:
   ```powershell
   openssl genpkey -algorithm ed25519 -out C:\keys\revx_private.pem
   openssl pkey -in C:\keys\revx_private.pem -pubout -out C:\keys\revx_public.pem
   ```
2. Register the **public** key as described in
   [Revolut's guide](https://developer.revolut.com/docs/guides/crypto-exchange/get-started/create-an-api-key). Allow only viewing and
   spot trading.
3. Set two environment variables: `REVX_API_KEY` (the 64 characters Revolut X shows) and `REVX_PRIVATE_KEY_FILE` (the path of the
   private key).
4. `python -m revolut_x_trader.trading check-api` reads fees and the names of the currencies you hold. It cannot send an order.

Keys are never written to logs, messages or the database.

## Live trading

Locked until all of this is true, and checked again in every cycle:

1. `mode: LIVE` in the configuration
2. `max_order_value` and `max_capital` hold numbers you chose
3. the two environment variables above
4. you typed the sentence that `activate-live` asks for. It is valid for 30 days and for exactly this configuration. An unproven strategy
   asks for a longer sentence.

The connector has been tested against simulated answers and, for public market data, against the real service. **No real order has ever
been sent, so the first one should be tiny.**

## When something goes wrong

| You see | Meaning | What to do |
|---|---|---|
| An order that stays in state `submitting` | The answer to an order got lost. The pair is blocked, nothing is sent again. | Usually resolves itself in the next cycles. Otherwise look at the order in Revolut X. |
| `another runner is already working` | A second copy was started. | Use the first one. |
| `live trading is locked: ...` | A condition above is missing. | The message names it. |
| Terminal: "The trading loop is not running" | No cycle for five minutes. | Start `run` again. It continues from its books. |
| `the last daily candle is missing` | The exchange has not finished it yet. | Nothing for the first hour. After that the coin is left as it is that day. |
| `PROBLEM balance ...` | Books and account differ, for example after a manual trade. | Nothing is corrected by guessing. Compare with your account. |
| Terminal: "not covered" | A holding has no complete stop order. | The next cycle places it. If it stays, check the connection. |

## Tests

`python -m pytest -q`. Exchange answers are simulated, and no test can reach a real account.
