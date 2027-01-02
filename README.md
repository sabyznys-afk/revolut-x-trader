# Revolut X Trader

Two separate applications for the crypto exchange Revolut X. Both trade on paper, and neither has shown that it can earn money.

| | Algorithmic platform | Browser experiment `PAPER_NEWS_MACRO_V1` |
|---|---|---|
| Decides by | fixed, tested rules | news and a local language model |
| Reaches Revolut X by | the official REST API | the website, in Antigravity's built-in browser |
| Real orders | possible, locked by default | locked |
| Start | `python -m revolut_x_trader.trading run` | `python run_bot.py dual-paper-daemon` |
| Read | [docs/PLATFORM.md](docs/PLATFORM.md) | the rest of this page |

**What the strategy research found:** [docs/STRATEGY_RESEARCH_RESULTS.md](docs/STRATEGY_RESEARCH_RESULTS.md), by the rules fixed beforehand in
[docs/STRATEGY_RESEARCH_PROTOCOL.md](docs/STRATEGY_RESEARCH_PROTOCOL.md).

---

# Browser experiment: Macro & Geopolitical Event Trader (`PAPER_NEWS_MACRO_V1`)

An AI-driven **macroeconomic, geopolitical, and global-events** trading intelligence system that observes and operates **directly through the Revolut X web interface** (`https://exchange.revolut.com`) inside **Google Antigravity's native built-in browser** (`webview_browser`) — with no exchange API in this part, no separate browser instances, and strict fail-closed capital protections.

## Strategic Hierarchy (`PAPER_NEWS_MACRO_V1`)

1. **Verified global events & breaking news** (30 official, regulator, wire and crypto sources, 29 answering on 2027-01-01, across Fed, ECB, SEC, CFTC, BLS, BEA, BIS, World Bank JSON API, European Commission, Bank of England, Bank of Japan, Reuters, AP, Bloomberg, FT, CNBC, BBC, CoinDesk, The Block, Cointelegraph, Ethereum Foundation, Rekt News).
2. **Macroeconomic & geopolitical causal reasoning** (two-tier local Ollama: `qwen2.5:1.5b` triage → `gemma4:12b` one model answering in 6 roles — Macro Strategist, Geopolitical Analyst, Crypto Analyst, Market Analyst, Risk Analyst, Investment Committee — plus a second red-team call to the same model; not independent agents).
3. **Structured `EventAnalysis` & `InvestmentThesis`** (facts vs. interpretations vs. speculation vs. unknowns; explicit missing-consensus flag; Bull/Base/Bear scenarios strictly summing to 100%; deterministic net EV after fees, spread, slippage & FX; citation verification; counter-thesis & invalidation conditions).
4. **Asset-specific impact mapping** (every approved asset evaluated independently, BTC and altcoins compared; up to three positions across events, with event-cluster and price-correlation exposure caps). See [docs/RESEARCH.md](docs/RESEARCH.md).
5. **Event lifecycle & continuous position management** (`DETECTED -> VERIFYING -> CONFIRMED -> ANALYZED -> ACTIVE_THESIS -> REACTION_MONITORING -> RESOLVED` + corrections, retractions, contradictory high-impact events, horizon expiry, protective stops).
6. **Technical indicators strictly as secondary context** (liquidity, spread, volatility, ATR-relative priced-in check, protective stop distance — EMA/MACD alignment is **never** required to enter a verified event thesis).
7. **Dual isolated EUR paper portfolios** (`PAPER_LARGE` €10,000 + `PAPER_SMALL` €500) receiving identical theses and timestamps while independently enforcing proportional risk limits, realistic bid/ask fills, freshness gates, exact entry+exit fee & FX accounting, and minimum order skipping.

## Non-Negotiable Safety Locks

- **Native browser only:** Compiled Playwright-locator scripts (`revolut_x_trader/browser/scripts.py`) contain zero `page.evaluate`, `window`, or `document` tokens.
- **No fabricated data:** Missing reasoning model → safe `NO_TRADE` (`ai_available=False`). Missing EUR/USD FX rate → skips USD-quoted entries (never 1:1). Missing timestamped historical news → `EventDrivenBacktester` returns `evaluable: False`.
- **Stale/incomplete snapshot blocking:** Entries require fresh browser timestamps and valid bid/ask quotes (`SKIPPED_STALE_SNAPSHOT`, `SKIPPED_INCOMPLETE_SNAPSHOT`).
- **`LIVE` hard-locked OFF** (`mode: RESEARCH`, `live_trading.enabled: false`, `user_acknowledged_risks: false`, all four `live_risk_limits: null`), `allow_withdrawals: false` immutable, Emergency STOP active across CLI, dashboard, DB, and sentinel file.

## Quick Start & 7-Day Paper Session Commands

The forward test needs two processes: the runner (Python) and the observation worker (an agent inside
the Antigravity app). Setup and the worker prompt: [docs/ANTIGRAVITY_WORKER.md](docs/ANTIGRAVITY_WORKER.md).

```powershell
python run_bot.py status
python run_bot.py research-collect --once
python run_bot.py dual-paper-preflight          # what still blocks the seven-day start
python run_bot.py dual-paper-start              # archives any previous session; never silent
python run_bot.py dual-paper-daemon --interval 300
python run_bot.py dual-paper-runner-status      # NOT_RUNNING / WAITING_FOR_BROWSER_WORKER / RUNNING / ...
python run_bot.py browser-worker-status
python run_bot.py worker-prompt                 # the text to paste into Antigravity
python run_bot.py research-pipeline             # where items stop between news and paper decision, and why
python run_bot.py research-analyze --max 1      # let the local model judge a waiting event now
python run_bot.py event-testability             # which collected events could support a real test
python run_bot.py paper-reconcile               # old paper orders, cash and positions against each other
python run_bot.py dual-paper-status
python run_bot.py dual-paper-report
python run_bot.py dual-paper-backtest
python run_bot.py eval-events --quote EUR --hold-hours 24
python run_dashboard.py                         # http://127.0.0.1:8787
python run_bot.py export-dashboard-pages
python -m pytest -q
```

No profitability has been demonstrated. Unit tests use synthetic observations and a stub model; they
show the rules are enforced, not that the strategy earns money.

## Documentation

- [docs/ANTIGRAVITY_WORKER.md](docs/ANTIGRAVITY_WORKER.md) — Browser worker protocol, job lifecycle and recovery.
- [docs/RESEARCH.md](docs/RESEARCH.md) — Collector, X setup, market data, universe, portfolio rules, evaluation.
- [docs/AI_REVIEW_GUIDE.md](docs/AI_REVIEW_GUIDE.md) — Architecture map, constraints, and audit checklist for independent AI reviewers.
- [docs/BROWSER_ARCHITECTURE.md](docs/BROWSER_ARCHITECTURE.md) — Verified Antigravity `webview_browser` capabilities, live Revolut X ARIA selectors, and MFA rules.
- `config/trading_config.yaml` — Mode, LIVE locks, `macro_engine` thresholds, dual-paper risk limits, and Ollama model settings.
- `config/selectors_revolut_x.yaml` — Verified semantic selector registry and UI drift fingerprints.
