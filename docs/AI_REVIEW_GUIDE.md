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
| `docs/BROWSER_ARCHITECTURE.md` | Verified `webview_browser` capabilities, live Revolut X ARIA selectors, auth/MFA policy, and optional Chrome DevTools MCP note. |
| `config/trading_config.yaml` | Operating mode, LIVE lock, user-set risk limits (`null` by default), paper sandbox limits, cache TTLs, pairs, Ollama config. |
| `config/selectors_revolut_x.yaml` | Semantic ARIA selector registry and required health fingerprint landmarks. |
| `revolut_x_trader/config.py` | Pydantic config validation, immutable `allow_withdrawals=False`, `live_activation_blockers()`. |
| `revolut_x_trader/models.py` | Typed Pydantic schemas (`MarketSnapshot`, `NewsEvent`, `TechnicalAnalysis`, `TradeProposal`, `OrderPreview`, `OrderRecord`, `TradeRecord`, `PortfolioState`, `BrowserJob`). |
| `revolut_x_trader/storage/db.py` | SQLite WAL database (15 tables: news, snapshots, candles, signals, predictions, orders, trades, positions, portfolios, strategies, evaluations, system state/events, browser jobs, HTTP cache). |
| `revolut_x_trader/browser/selectors.py` | Selector registry loader and `check_ui_drift()` fingerprint checker. |
| `revolut_x_trader/browser/parsers.py` | Deterministic parsers for Revolut X ticker heading, spread, depth bar, order book rows, available balance, and order previews. |
| `revolut_x_trader/browser/scripts.py` | Single-shot batched `webview_browser` JS script compiler (`health_check`, `market_snapshot`, `multi_pair_scan`, `portfolio_sync`, `prepare_order`, `submit_and_verify`, `reconcile_timeout`). |
| `revolut_x_trader/browser/bridge.py` | `BrowserJobQueue`, `OrderPreviewValidator`, `AntigravityNativeBrowserAdapter`, and `PaperBrowserExecutionAdapter`. |
| `revolut_x_trader/news/sources.py` | 27 live-verified primary & media sources (Fed, ECB, SEC, CFTC, BLS, BEA, BIS, World Bank JSON API, European Commission, BoE, BoJ, Reuters, AP, BBC, CNBC, FT, Bloomberg, CoinDesk, The Block, Cointelegraph, Ethereum Foundation, Rekt News). |
| `revolut_x_trader/news/collector.py` | Async `httpx` RSS/Atom/JSON poller with HTTP 429 `Retry-After` cooldowns, fallback URLs, ETag/Last-Modified caching, retraction/correction flags, and fault isolation. |
| `revolut_x_trader/news/analyzer.py` | Event clustering, syndicated wire-origin deduplication, lifecycle state tracking (`DETECTED`/`VERIFYING`/`CONFIRMED`/`RETRACTED`), revision increments, ATR-relative reaction check, and resilient Ollama TTL client. |
| `revolut_x_trader/engine/macro_ai.py` | `PAPER_NEWS_MACRO_V1` two-tier AI macro & geopolitical investment committee (`qwen2.5:1.5b` triage → `gemma4:12b` 6-role review), raw evidence input, citation validation, scenario probability sum=100% check, deterministic net EV gate, and fail-closed `NO_TRADE`. |
| `revolut_x_trader/engine/dual_paper.py` | Simultaneous isolated EUR ledgers (`PAPER_LARGE` €10,000 & `PAPER_SMALL` €500) sharing event-driven theses with freshness/bid-ask gates, correlated-event cluster caps, exact entry+exit fee & FX PnL accounting, and continuous thesis-driven position management. |
| `revolut_x_trader/engine/session_runner.py` | Persistent 7-day forward paper session runner with restart recovery and read-only `multi_pair_scan` browser job queueing. |
| `revolut_x_trader/evaluation/event_backtester.py` | Zero-look-ahead historical event-driven backtester (returns `evaluable: False` when suitable timestamped news is absent). |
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

## 3. Verified Baseline vs. Known Gaps

**Verified live (read-only / PAPER):**
- Live batched `multi_pair_scan` across `BTC-USD`, `ETH-USD`, `SOL-USD`, `XRP-USD` on `exchange.revolut.com` passed with **8/8 required ARIA landmarks** (`ui_drift_detected: false`).
- Read-only `Limit` tab switching verified `Execution` (`Allow-Taker`), `Time in force` (`Good-till-Canceled`), `Quantity`, `Amount`, and the limit price textbox.
- 12/14 RSS feeds returned HTTP `200`; `Associated Press (via Google News)` and `CoinDesk` returned HTTP `429` (handled gracefully without halting collection).
- `pytest -v`: 17/17 passing.

**Known areas NOT yet verified live (high-priority review targets):**
- Authenticated Revolut X session DOM (real balance cards, Open orders tab, Order history tab, filled/partial-fill rows, post-submit confirmation modal).
- Live order execution (`submit_and_verify` and `reconcile_timeout`) has only been unit-checked / script-linted — never executed with real money.
- Historical candle warm-up and `PAPER` cycle latency can be improved (parallelize Kraken OHLCV fetches, tighten timeouts, add retry/backoff on HTTP 429 feeds).

---

## 4. Suggested Review Checklist

1. **Browser Automation & Selector Resilience**
   - In `revolut_x_trader/browser/parsers.py`: improve `order_book_text` parsing when Revolut X concatenates `Price`, `Value`, and `Sum` without spaces (e.g. `49,184.955.00K5.00K`), so `best_bid`/`best_ask` and top-of-book depth are populated reliably from live scans.
   - In `revolut_x_trader/browser/scripts.py`: check `compile_prepare_order_script` and `compile_submit_and_verify_order_script` on the `Limit` tab (disambiguating the 2 matches of `getByLabel(/limit\s*price|price/i)` and parsing `Execution`/`Time in force`).
   - Check authenticated `Open orders` / `Order history` parsing and partial-fill / rejection detection.
2. **Risk, Idempotency & Timeout Safety**
   - Audit `RiskManager.evaluate_proposal()` for edge cases: SELL orders without an existing long position in spot mode, partial fills, exposure accounting across base-asset SELL/BUY, rounding/precision rules per pair, daily PnL UTC vs local midnight, and concurrency/race conditions between dashboard `/api/cycle` and CLI `loop`.
   - Audit `compile_submit_and_verify_order_script()` slippage check regex escaping and confirmation dialog handling.
   - Audit `browser_queue` lifecycle so failed/stale `PENDING` jobs cannot silently pile up or execute later.
3. **News Intelligence & Rate Limits**
   - Evaluate HTTP `429` handling and alternative feeds for AP / CoinDesk / Reuters.
   - Audit clustering false positives/negatives in `cluster_news_items()`, timezone handling, and the `already_reacted` heuristic (currently checks fixed `3.5%` move rather than ATR-relative `already_reacted_atr_multiplier` from config).
4. **Trading Logic, Indicators & Evaluation**
   - Review `evaluate_pair()` asymmetry (`RSI oversold` adds `+0.20`, so in a downtrend XRP with `RSI 32.9` got `SELL` signal even when oversold — check whether mean-reversion vs momentum rules conflict).
   - Review `PaperBrowserExecutionAdapter` handling of `SELL` when flat (currently marks `OPEN` with `pnl_quote=0.0`).
   - Review `StrategyRegistry.test_and_promote()` (should run an actual walk-forward / replay backtest across recorded candles & signals rather than checking total closed trade PnL).
   - Review `MarketDataFeed.fetch_public_ohlcv_warmup()` async/parallelization and caching.
5. **Credit Optimization & Observability**
   - Audit Ollama prompt schemas, retry/availability re-checking (currently caches `_available=False` forever on transient startup failure), and dashboard auto-refresh efficiency.
6. **Tests & CI**
   - Recommend high-value missing unit tests, property/edge-case tests, and a GitHub Actions workflow (`pytest` + static check that no forbidden `webview_browser` API tokens exist in `scripts.py`).
