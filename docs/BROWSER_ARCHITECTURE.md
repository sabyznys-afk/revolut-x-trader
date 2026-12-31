# Revolut X Trader — Antigravity Native Browser Architecture

This document records the **verified** capabilities and boundaries of Google Antigravity's native built-in browser (`webview_browser`) on this machine and defines how `revolut-x-trader` interacts with `https://exchange.revolut.com` without using any Revolut API, exchange execution API, or separate browser instance.

## 1. Verified Capabilities (Audited Live on `https://exchange.revolut.com/trade/BTC-USD`)

| Capability | Status | Details |
| --- | --- | --- |
| Built-in Antigravity browser | **Supported** | Operates via Antigravity's `browser` subagent (`webview_browser`) inside the desktop app. |
| Revolut X navigation | **Verified (HTTP 200)** | Loaded `https://exchange.revolut.com/home` and `/trade/BTC-USD` with zero origin blocks. |
| Accessibility & DOM inspection | **Supported** | Every turn provides accessibility trees (`[WEBVIEW_BROWSER_HUD]`), `page.ariaSnapshot()`, `page.formSchema()`, `page.content()`, and Playwright-style semantic locators (`getByRole`, `getByLabel`, `getByPlaceholder`, `getByText`, `locator`). |
| Batched reads in one script | **Supported** | Isolated Web Worker supports `Promise.all(...)` async locator reads (`allInnerTexts()`, `allTextContents()`, chunked attribute reads). |
| Direct JS `window`/`document` / `page.evaluate` | **NOT supported** | Scripts run in an isolated Web Worker without `window` or `document` access (`page.evaluate`, `evaluateAll`, `$eval`, `$$eval`, `waitForFunction`, `page.$`, `page.$$` are unavailable). |
| External CDP port for Python | **NOT exposed** | Antigravity's built-in webview does not expose a documented external Chrome DevTools Protocol port to arbitrary local Python processes. This repo never probes undocumented local ports and never launches a separate browser. |
| Authenticated session persistence | **Supported** | Keeping the `browser` subagent alive and resuming it with `send_message` retains the active tab, cookies, and authentication state across turns. |
| Public market view without login | **Verified** | `/trade/BTC-USD` displays live ticker stats, TradingView chart iframe, order book, spread, and depth bar even while signed out (`Available · $0`, CTA `Start trading`). |

## 2. Selector Stability Findings on Revolut X

- Dynamic React IDs (e.g. `:r13:`, `:r14:`, `input-label-:r13:`) change between renders and are **never** used.
- Only two `data-testid` attributes exist on the trading page (`""` and `"maximum-track"`).
- **Stable automation hooks** verified live are semantic ARIA roles, `aria-label`s, accessible names, and `placeholder`s — stored in `config/selectors_revolut_x.yaml`:
  - Pair selector button: `getByRole('button', { name: 'Currency pair selector' })`
  - Ticker stats heading: `h1` (`Last price`, `Index price`, `24h change`, `24h high`, `24h low`)
  - Tabs: `Order book`, `Last trades`, `Price chart`, `Depth chart`, `About`
  - Available balance group: `getByRole('group', { name: 'Available' })`
  - Order sides tablist (`Order sides`): tabs `Buy`, `Sell` (`aria-selected`)
  - Order types tablist (`Order types`): tabs `Market`, `Limit`, `More`
  - Inputs: `getByLabel('Quote currency')`, `getByLabel('Base currency')`, `getByRole('slider', { name: 'Amount' })`
  - Summary groups: `Quantity`, `Reference price` (`Market` tab), `Execution` (`Allow-Taker`) + `Time in force` (`Good-till-Canceled`) (`Limit` tab), `Amount`, `TP/SL`
  - **Live EUR pairs verified (`2026-12-31`):** `BTC-EUR` (`€46,729.30`, `0.03%` spread), `ETH-EUR` (`€1,507.87`, `0.03%` spread), `SOL-EUR` (`€56.325`, `0.04%` spread), and `XRP-EUR` (`€0.7016`, `0.07%` spread) are all available under the `EUR` selector tab and `/trade/*-EUR` routes. Unauthenticated Market Buy forms display no explicit minimum order text (`placeholder="€0"`).

## 3. Credit-Minimizing Execution Bridge

Because Python cannot directly call into Antigravity's isolated `webview_browser` worker, the system uses a **batched file + SQLite job bridge** (`data/browser_queue/`):

1. Local Python scripts (`revolut_x_trader/browser/scripts.py`) compile **single-shot, batched Playwright-locator JavaScript** snippets (e.g., scan all 4 pairs in one script, or fill & preview an order form in one script).
2. Jobs are queued in `data/browser_queue/pending/` and tracked in SQLite (`browser_jobs`).
3. The Antigravity `browser` subagent executes the compiled script in a single turn against the **existing Revolut X tab** — zero AI reasoning about individual clicks or price reads.
4. Returned JSON is ingested deterministically via `python run_bot.py ingest-browser <job_id> <result.json>`, validated by `parsers.py` and `check_ui_drift(...)`, and stored in SQLite.

## 4. Authentication, MFA & Safety Rules

- The user **always** logs into Revolut X manually inside the Antigravity browser pane when switching from public market observation to authenticated portfolio sync / LIVE trading.
- The bot **never** asks for credentials, **never** stores passwords/tokens, and **never** attempts to bypass MFA, CAPTCHA, or security prompts.
- If a login prompt, MFA challenge, CAPTCHA, or unexpected page state appears, execution stops cleanly and reports the state.
- If any required ARIA landmark disappears (`ui_drift_detected = true`), LIVE trading is locked immediately until `config/selectors_revolut_x.yaml` is reviewed and updated.

## 5. Optional Alternative: Existing Local Google Chrome via Chrome DevTools MCP

If in the future you prefer connecting to an already-open desktop Google Chrome (v144+) session with remote debugging enabled (`chrome://inspect/#remote-debugging`), Antigravity's official **Chrome DevTools** plugin (`antigravity-plugins-official/plugin/chrome-devtools-plugin`) can drive that authenticated Chrome profile. This repository stays built around Antigravity's **native built-in browser** by default and never silently launches an unrelated browser instance.
