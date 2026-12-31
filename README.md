# Revolut X Autonomous Macro & Geopolitical Event Trader (`PAPER_NEWS_MACRO_V1`)

An AI-driven **macroeconomic, geopolitical, and global-events** trading intelligence system that observes and operates **directly through the Revolut X web interface** (`https://exchange.revolut.com`) inside **Google Antigravity's native built-in browser** (`webview_browser`) — with zero exchange execution APIs, zero separate browser instances, and strict fail-closed capital protections.

## Strategic Hierarchy (`PAPER_NEWS_MACRO_V1`)

1. **Verified global events & breaking news** (27 live-validated primary & media feeds across Fed, ECB, SEC, CFTC, BLS, BEA, BIS, World Bank JSON API, European Commission, Bank of England, Bank of Japan, Reuters, AP, Bloomberg, FT, CNBC, BBC, CoinDesk, The Block, Cointelegraph, Ethereum Foundation, Rekt News).
2. **Macroeconomic & geopolitical causal reasoning** (two-tier local Ollama: `qwen2.5:1.5b` triage → `gemma4:12b` 6-role investment committee: Macro Strategist, Geopolitical Analyst, Crypto Analyst, Market Analyst, Risk Analyst, Investment Committee).
3. **Structured `EventAnalysis` & `InvestmentThesis`** (facts vs. interpretations vs. speculation vs. unknowns; explicit missing-consensus flag; Bull/Base/Bear scenarios strictly summing to 100%; deterministic net EV after fees, spread, slippage & FX; citation verification; counter-thesis & invalidation conditions).
4. **Asset-specific impact mapping** (`BTC`, `ETH`, `SOL`, `XRP` evaluated independently — single best justified asset chosen; correlated-event cluster exposure capped).
5. **Event lifecycle & continuous position management** (`DETECTED -> VERIFYING -> CONFIRMED -> ANALYZED -> ACTIVE_THESIS -> REACTION_MONITORING -> RESOLVED` + corrections, retractions, contradictory high-impact events, horizon expiry, protective stops).
6. **Technical indicators strictly as secondary context** (liquidity, spread, volatility, ATR-relative priced-in check, protective stop distance — EMA/MACD alignment is **never** required to enter a verified event thesis).
7. **Dual isolated EUR paper portfolios** (`PAPER_LARGE` €10,000 + `PAPER_SMALL` €500) receiving identical theses and timestamps while independently enforcing proportional risk limits, realistic bid/ask fills, freshness gates, exact entry+exit fee & FX accounting, and minimum order skipping.

## Non-Negotiable Safety Locks

- **Native browser only:** Compiled Playwright-locator scripts (`revolut_x_trader/browser/scripts.py`) contain zero `page.evaluate`, `window`, or `document` tokens.
- **No fabricated data:** Missing reasoning model → safe `NO_TRADE` (`ai_available=False`). Missing EUR/USD FX rate → skips USD-quoted entries (never 1:1). Missing timestamped historical news → `EventDrivenBacktester` returns `evaluable: False`.
- **Stale/incomplete snapshot blocking:** Entries require fresh browser timestamps and valid bid/ask quotes (`SKIPPED_STALE_SNAPSHOT`, `SKIPPED_INCOMPLETE_SNAPSHOT`).
- **`LIVE` hard-locked OFF** (`mode: RESEARCH`, `live_trading.enabled: false`, `user_acknowledged_risks: false`, all four `live_risk_limits: null`), `allow_withdrawals: false` immutable, Emergency STOP active across CLI, dashboard, DB, and sentinel file.

## Quick Start & 7-Day Paper Session Commands

```powershell
# 1. Inspect system status, LIVE locks, and runner status
python run_bot.py status
python run_bot.py dual-paper-runner-status

# 2. Queue a read-only batched Revolut X browser observation scan
python run_bot.py browser-script scan --pairs BTC-EUR,ETH-EUR,SOL-EUR,XRP-EUR
python run_bot.py ingest-browser --job-id <bjob_id> --file <result.json>

# 3. Run one shared PAPER_NEWS_MACRO_V1 cycle or start the 7-day persistent runner (NO real orders)
python run_bot.py dual-paper-cycle
python run_bot.py dual-paper-daemon --interval 300
python run_bot.py dual-paper-status
python run_bot.py dual-paper-report

# 4. Run zero-look-ahead event-driven historical evaluator
python run_bot.py eval-events --quote EUR --hold-hours 24

# 5. Launch local dashboard (http://127.0.0.1:8787) or export read-only GitHub Pages snapshot
python run_dashboard.py
python run_bot.py export-dashboard-pages

# 6. Run full test suite
pytest -v
```

## Documentation

- [docs/AI_REVIEW_GUIDE.md](docs/AI_REVIEW_GUIDE.md) — Architecture map, constraints, and audit checklist for independent AI reviewers.
- [docs/BROWSER_ARCHITECTURE.md](docs/BROWSER_ARCHITECTURE.md) — Verified Antigravity `webview_browser` capabilities, live Revolut X ARIA selectors, and MFA rules.
- `config/trading_config.yaml` — Mode, LIVE locks, `macro_engine` thresholds, dual-paper risk limits, and Ollama model settings.
- `config/selectors_revolut_x.yaml` — Verified semantic selector registry and UI drift fingerprints.
