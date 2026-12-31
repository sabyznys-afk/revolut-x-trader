# Revolut X Autonomous Native-Browser Trader

An autonomous cryptocurrency research, signal-generation, and browser-execution system designed to operate **directly through the Revolut X web interface** (`https://exchange.revolut.com`) using **Google Antigravity's native built-in browser** — with zero exchange execution APIs, zero separate browser instances, and local deterministic automation scripts to minimize AI credits.

## Key Design Guarantees

- **Native browser execution only:** Compiles batched Playwright-locator scripts (`revolut_x_trader/browser/scripts.py`) compatible with Antigravity's `webview_browser` (no `page.evaluate`, no `window`/`document`, no fixed screen coordinates), including Limit price disambiguation, concatenated order-book parsing, and mid-session expiry detection.
- **Full order lifecycle & reconciliation:** Persistent SQLite state machine (`PROPOSED -> RISK_APPROVED -> PREVIEW_PENDING -> PREVIEW_VALIDATED -> SUBMISSION_PENDING -> SUBMITTED -> OPEN/PARTIALLY_FILLED/FILLED/REJECTED/TIMEOUT_UNRECONCILED -> RECONCILED`), authoritative Revolut X `PortfolioReconciler` (suspends LIVE & preserves previous snapshots on missing/expired/drifted data), and distributed cycle locking.
- **Long-only spot risk & realistic simulation:** Enforces unreserved base inventory on spot SELLs, atomic unique `idempotency_key` reservation, UTC daily PnL+fees loss limits, partial fills, resting limit orders, cancellation, and configurable slippage.
- **Resilient news & Ollama intelligence:** HTTP `429` `Retry-After` + exponential backoff/jitter + cooldown + fallback URLs, independent wire-origin deduplication, ATR-relative market reaction evaluation, Ollama TTL availability recovery + persistent AI cache.
- **Conflict-aware signals & walk-forward backtesting:** Separates trend-following, momentum, and mean-reversion with explicit conflict flags; `WalkForwardBacktester` gates strategy promotions out-of-sample with fees, spread, slippage, Sharpe, Sortino, profit factor, and drawdown.
- **Fail-closed safety locks:**
  - Defaults to `RESEARCH` mode.
  - `LIVE` mode is **disabled** until you explicitly set `live_trading.enabled: true`, `user_acknowledged_risks: true`, and all four `live_risk_limits` (`max_trade_amount_usd`, `max_daily_loss_usd`, `max_total_exposure_usd`, `max_open_positions`) in `config/trading_config.yaml`.
  - Withdrawals and external transfers are permanently hard-blocked.
  - UI drift detection halts LIVE trading immediately if verified Revolut X ARIA landmarks disappear.
  - Emergency STOP (dashboard button, CLI, DB flag, and `data/EMERGENCY_STOP` sentinel file).
  - Timeout reconciliation inspects Open orders & Order history before ever retrying.

## Quick Start

```powershell
# 1. Inspect system status & LIVE lock checklist
python run_bot.py status

# 2. Generate a single batched multi-pair scan script for Antigravity's built-in browser
python run_bot.py browser-script scan --pairs BTC-USD,ETH-USD,SOL-USD,XRP-USD

# 3. Ingest JSON output produced by the Antigravity browser subagent
python run_bot.py ingest-browser --job-id <bjob_id> --file <result.json>

# 4. Run a RESEARCH or PAPER trading cycle
python run_bot.py cycle --mode paper

# 5. Launch the local trading dashboard (http://127.0.0.1:8787)
python run_dashboard.py

# 6. Run automated tests
pytest -v
```

## Documentation

- [docs/AI_REVIEW_GUIDE.md](docs/AI_REVIEW_GUIDE.md) — Guide, repository map, non-negotiable constraints, and audit checklist for independent AI reviewers.
- [docs/BROWSER_ARCHITECTURE.md](docs/BROWSER_ARCHITECTURE.md) — Verified Antigravity `webview_browser` capabilities, Revolut X ARIA selectors, session/MFA rules, and optional Chrome DevTools plugin note.
- `config/trading_config.yaml` — Mode, risk limits, cache TTLs, pairs, and Ollama configuration.
- `config/selectors_revolut_x.yaml` — Verified semantic selector registry and UI drift fingerprint list.
