# Independent AI Code & Architecture Review Guide

This guide gives an independent AI reviewer (or human engineer) full context on **what this system must preserve**, **where every component lives**, **what has already been verified live**, and **the highest-value areas to audit and improve**.

---

## 1. Non-Negotiable Constraints (Do Not Violate in Suggestions)

1. **Execution surface:** All trading MUST happen through the actual **Revolut X web interface** (`https://exchange.revolut.com`) inside Google Antigravity's native built-in browser (`webview_browser`).
   - Do **not** replace browser execution with Revolut API or any other exchange execution API.
   - Do **not** launch a separate Playwright/Selenium/headless browser instance for trading.
   - Do **not** probe undocumented local CDP ports.
2. **Authentication & security:** Users authenticate manually (including MFA). Never store credentials, never bypass MFA/CAPTCHA, and never enable withdrawals or external transfers (`allow_withdrawals: false` is immutable).
3. **Browser worker API limit:** Antigravity's `webview_browser` runs Playwright-style semantic locators inside an isolated Web Worker with **no** `window`/`document` access (`page.evaluate`, `evaluateAll`, `$eval`, `$$eval`, `waitForFunction`, `page.$`, `page.$$` are unsupported). All compiled scripts in `revolut_x_trader/browser/scripts.py` must stay free of those tokens.
4. **Fail-closed capital safety:**
   - Default operating mode is `RESEARCH`.
   - `LIVE` mode stays locked until the user sets `live_trading.enabled: true`, `live_trading.user_acknowledged_risks: true`, and all four `null` limits under `live_risk_limits` in `config/trading_config.yaml`.
   - Strategy versions may never mutate risk limits.
   - A news headline alone must never trigger an order.
5. **Credit minimization:** Repetitive deterministic operations belong in local Python/JS scripts; optional local Ollama models (`qwen2.5:1.5b` triage, `gemma4:12b` deep analysis) analyze only confirmed `MEDIUM`/`HIGH` events.

---

## 2. Repository Map

| Path | Responsibility |
| --- | --- |
| `docs/BROWSER_ARCHITECTURE.md` | Verified `webview_browser` capabilities, live Revolut X ARIA selectors, and auth/MFA policy. |
| `docs/ANTIGRAVITY_WORKER.md` | Worker protocol, job lifecycle, recovery. |
| `config/trading_config.yaml` | Operating mode, LIVE lock, user-set risk limits (`null` by default), paper sandbox limits, cache TTLs, pairs, Ollama config. |
| `config/selectors_revolut_x.yaml` | Semantic ARIA selector registry and required health fingerprint landmarks. |
| `revolut_x_trader/config.py` | Pydantic config validation, immutable `allow_withdrawals=False`, `live_activation_blockers()`. |
| `revolut_x_trader/models.py` | Typed Pydantic schemas (`MarketSnapshot`, `NewsEvent`, `TechnicalAnalysis`, `TradeProposal`, `OrderPreview`, `OrderRecord`, `TradeRecord`, `PortfolioState`, `BrowserJob`). |
| `revolut_x_trader/storage/db.py` | SQLite WAL database (15 tables: news, snapshots, candles, signals, predictions, orders, trades, positions, portfolios, strategies, evaluations, system state/events, browser jobs, HTTP cache). |
| `revolut_x_trader/market/quality.py` | The single freshness / bid-ask / source / drift gate used by ingestion, entries, exits and marking. |
| `revolut_x_trader/market/macro_context.py`, `news/evidence.py` | FRED indicators and primary-source excerpts with retrieval times. |
| `revolut_x_trader/dashboard/view.py`, `dashboard/intel.js` | Sanitized view model and renderer shared by the local dashboard and public export. |
| `revolut_x_trader/browser/selectors.py` | Selector registry loader and `check_ui_drift()` fingerprint checker. |
| `revolut_x_trader/browser/parsers.py` | Deterministic parsers for Revolut X ticker heading, spread, depth bar, order book rows, available balance, and order previews. |
| `revolut_x_trader/browser/scripts.py` | Single-shot batched `webview_browser` JS script compiler (`health_check`, `market_snapshot`, `multi_pair_scan`, `portfolio_sync`, `prepare_order`, `submit_and_verify`, `reconcile_timeout`). |
| `revolut_x_trader/browser/bridge.py` | `BrowserJobQueue`, `OrderPreviewValidator`, `AntigravityNativeBrowserAdapter`, and `PaperBrowserExecutionAdapter`. |
| `revolut_x_trader/news/sources.py` | 27 live-verified primary & media sources (Fed, ECB, SEC, CFTC, BLS, BEA, BIS, World Bank JSON API, European Commission, BoE, BoJ, Reuters, AP, BBC, CNBC, FT, Bloomberg, CoinDesk, The Block, Cointelegraph, Ethereum Foundation, Rekt News). |
| `revolut_x_trader/news/collector.py` | Async `httpx` RSS/Atom/JSON poller with HTTP 429 `Retry-After` cooldowns, fallback URLs, ETag/Last-Modified caching, retraction/correction flags, and fault isolation. |
| `revolut_x_trader/news/analyzer.py` | Event clustering, syndicated wire-origin deduplication, lifecycle state tracking (`DETECTED`/`VERIFYING`/`CONFIRMED`/`RETRACTED`), revision increments, ATR-relative reaction check, and resilient Ollama TTL client. |
| `revolut_x_trader/engine/macro_ai.py` | `PAPER_NEWS_MACRO_V1` two-tier AI macro & geopolitical investment committee (`qwen2.5:1.5b` triage → `gemma4:12b` 6-role review), raw evidence input, citation validation, scenario probability sum=100% check, deterministic net EV gate, and fail-closed `NO_TRADE`. |
| `revolut_x_trader/engine/dual_paper.py` | Simultaneous isolated EUR ledgers (`PAPER_LARGE` €10,000 & `PAPER_SMALL` €500) sharing event-driven theses with freshness/bid-ask gates, correlated-event cluster caps, exact entry+exit fee & FX PnL accounting, and continuous thesis-driven position management. |
| `revolut_x_trader/engine/session_runner.py` | 7-day runner: intelligence, queue scan, wait for worker, validate, then trade. Single-instance lock, restart recovery, explicit session start. |
| `revolut_x_trader/evaluation/event_backtester.py` | Replays only committee theses recorded near publication; separate price-only reaction study; `evaluable: false` with the missing data otherwise. |
| `revolut_x_trader/market/indicators.py` | Pure NumPy/Python EMA(20/50/200), RSI(14), MACD(12/26/9), ATR(14), momentum, volatility, S&R levels, order-book imbalance, correlations. |
| `revolut_x_trader/market/data_feed.py` | Browser snapshot reader + cached read-only public OHLCV warm-up (Kraken public candles strictly for indicator history, never execution). |
| `revolut_x_trader/engine/decision.py` | Combines verified news + technical confirmation + liquidity into full `TradeProposal` objects. |
| `revolut_x_trader/engine/orchestrator.py` | Runs end-to-end `RESEARCH` / `PAPER` / `LIVE` cycles. |
| `revolut_x_trader/risk/guardrails.py` | Hard deterministic fail-closed `RiskManager` + Emergency STOP (DB + sentinel file). |
| `revolut_x_trader/evaluation/evaluator.py` | Post-trade & prediction accuracy evaluator + `StrategyRegistry` (versioned, tested before promotion). |
| `revolut_x_trader/dashboard/app.py` | FastAPI API & server (`127.0.0.1:8787`). |
| `revolut_x_trader/dashboard/templates/index.html` | Single-page 6-panel dashboard with Emergency STOP button. |
| `revolut_x_trader/cli.py`, `run_bot.py`, `run_dashboard.py` | CLI and dashboard entry points. |
| `tests/test_*.py` | Automated unit/integration tests + `tests/fixtures/revolut_x_fixtures.json` covering lifecycle, reconciliation, spot SELL, concurrency, parsers, HTTP 429, Ollama recovery, conflicts, paper partial fills, walk-forward backtest, and dashboard locks. |
| `.github/workflows/ci.yml` | GitHub Actions CI running `compileall`, `ruff`, **gating `mypy`**, forbidden `webview_browser` API check, and `pytest`. |

---

## 3. Verified vs. Not Verified (2026-12-31)

**Verified:**
- Automated tests, mypy and ruff (see the latest CI run for exact counts).
- All 27 news feeds and 12 FRED series answered a live fetch.
- Earlier read-only Antigravity scans reached the Revolut X trade pages and matched the required landmarks.

**Not verified:**
- A live Antigravity worker completing the job protocol end to end with EUR bid/ask.
- A multi-day forward run, and any profitability.
- Authenticated-session DOM (balances, open orders, order history).
- Live order execution: never run; `LIVE` stays locked.

## 4. Suggested Review Checklist

1. `browser/scripts.py` / `parsers.py`: does a real EUR scan always yield `order_book_text` that parses to bid and ask?
2. `engine/macro_ai.py`: can any path produce a BUY without citations, six roles, four assets, counter-thesis, invalidation and an approving red-team call?
3. `engine/dual_paper.py`: does cash + invested reconcile with realised and unrealised PnL after partial closes?
4. `news/analyzer.py`: clustering false merges, especially when matching a correction to an earlier event.
5. `engine/session_runner.py`: behaviour across sleep, restart and worker loss.
