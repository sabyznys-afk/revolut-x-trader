# Antigravity Browser Worker Protocol

Python cannot drive Antigravity's built-in browser. The runner writes jobs; an agent **inside the
Antigravity desktop app** executes them with `webview_browser` and writes the results back. The
`agy` command-line agent has no built-in browser tool (checked 2026-12-31), so it cannot be the worker.

Paper observation only. The worker never clicks Buy/Sell, never fills an order form, never submits anything.

## Start the worker

Print the instructions with this installation's folder and configuration, and paste them into an Antigravity agent:

```powershell
python run_bot.py worker-prompt
```

With a second configuration, name it, or the worker looks at the wrong queue and finds nothing:

```powershell
python run_bot.py --config config/trading_config.demo.local.yaml worker-prompt
```

The worker reads public prices, so **no login is needed**. "Log in" and "Sign up" buttons on the trade page are normal. Only when the
page itself is replaced by a login, MFA or CAPTCHA page does the worker stop and ask.

Then, in a terminal (`dual-paper-preflight` lists anything still blocking the start, and
`universe-verify` queues a scan of candidate pairs that have no recent observation):

```powershell
python run_bot.py dual-paper-start
```

```powershell
python run_bot.py dual-paper-preflight
```

```powershell
python run_bot.py dual-paper-daemon --interval 300
```

## Where things live

| Item | Location |
| --- | --- |
| Job scripts and metadata | `data/browser_queue/pending/<job_id>.js` / `.json` |
| Worker writes results to | `data/browser_queue/inbox/<job_id>.json` |
| Ingested results | `data/browser_queue/completed/` |
| Failed, expired or rejected | `data/browser_queue/failed/` and `browser_jobs.error` in SQLite |

## When a scan goes wrong

| Cause in `browser-worker-status` | Meaning | What happens |
| --- | --- | --- |
| `LOGIN_BUTTON_SEEN` | The worker stopped although prices were visible | The job is offered once more with a note |
| `HUMAN_ACTION_NEEDED` | A login, MFA or CAPTCHA page replaced the trade page | You have to act |
| `WORKER_HAS_NO_BROWSER_TOOL` | The agent has no `webview_browser`, for example in a scheduled run | Start it in the app itself |
| `NO_WORKER` | Nobody took the job | Start the worker |
| `WORKER_SILENT` | The job was taken but nothing came back | Queued again |
| `SCRIPT_TIMEOUT` | The page was too slow for the 30 second limit | Queued again |
| `DELIVERED_TOO_LATE` | Prices were older than 120 seconds on arrival | Queued again |

The scan script stops itself after 26 seconds and marks pairs it did not reach as `skipped`; the queue asks for those again, in up to
three passes. A failed scan is repeated twice within a tick. This shorter script gives the same prices as the old one on recorded
pages, but **it has not yet run in the real Antigravity browser** (2027-01-02).

## Lifecycle

`PENDING -> EXPORTED -> EXECUTING -> COMPLETED -> INGESTED -> VALIDATED`, or `FAILED` / `EXPIRED`.
Every transition is recorded in `browser_jobs.history_json`.

- A job is claimed atomically; two workers cannot take the same one.
- Unclaimed jobs expire after `browser.job_ttl_seconds` (600). A claimed job with no result expires
  after `browser.job_lease_seconds` (300). The next tick queues a new job.
- A result is accepted once. Replays, late results and results for closed jobs are refused.
- A pair is saved only if it matches the request and URL, is no older than 120 s, was observed after the
  job was created, and has a real, uncrossed bid and ask. `VALIDATED` means every requested pair passed.

## Check on it

```powershell
python run_bot.py browser-worker-status
```

```powershell
python run_bot.py dual-paper-runner-status
```

`runner_state` is `RUNNING` only while the daemon process is alive **and** validated scans are recent.
Manual recovery of one result: `python run_bot.py browser-worker submit --job-id <id> --file <result.json>`.

The worker loop ends if the Antigravity agent stops, hits a quota or the machine sleeps. The runner then
shows `WAITING_FOR_BROWSER_WORKER`, trades nothing, and resumes when the worker returns.

## Phase 2 Supervision & Antigravity Lifecycle Boundary

- **Platform limitation:** Antigravity's native `webview_browser` tool can only execute inside an active
  Antigravity agent turn. A standalone Python daemon (`dual-paper-daemon` or `research-daemon`) cannot
  call `webview_browser`, and this repository explicitly forbids Playwright, Selenium, CDP, external
  browsers, and direct Revolut API execution.
- **Implication for a 7-day experiment:** A continuous 7-day browser-observed run requires an active
  Antigravity agent session keeping the worker loop alive (with periodic heartbeats). When the agent
  turn pauses or closes, the worker heartbeat goes stale after `supervision.worker_heartbeat_stale_seconds`
  (default `120s`).
- **Fail-closed `DEGRADED` behavior:** Whenever the worker heartbeat expires, a scan misses its deadline,
  market pairs go stale, Ollama becomes unavailable, ledgers fail reconciliation, or research becomes
  stale, the session immediately transitions from `ACTIVE` to `DEGRADED` (recording the transition in
  `session_state_transitions` without altering the original 7-day `started_at`/`ends_at`). While `DEGRADED`,
  no new entries are opened and cached scans from earlier cycles are never reused.
- **Recovery gate:** Returning `DEGRADED -> ACTIVE` requires a fresh heartbeat, a fresh validated scan
  from the **current** cycle, reconciled ledgers, and all 8 health checks passing.
- **Supervision commands:**

```powershell
python run_bot.py browser-worker heartbeat --worker-id antigravity-native-worker --state POLLING
python run_bot.py paper-worker-health
python run_bot.py paper-session-health
python run_bot.py paper-supervisor-status
python run_bot.py paper-supervisor-check
python run_bot.py paper-checkpoint-report
```
