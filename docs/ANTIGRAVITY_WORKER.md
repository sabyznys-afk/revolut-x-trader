# Antigravity Browser Worker Protocol

Python cannot drive Antigravity's built-in browser. The runner writes jobs; an agent **inside the
Antigravity desktop app** executes them with `webview_browser` and writes the results back. The
`agy` command-line agent has no built-in browser tool (checked 2026-12-31), so it cannot be the worker.

Paper observation only. The worker never clicks Buy/Sell, never fills an order form, never submits anything.

## Paste this into an Antigravity agent

```text
You are the read-only market observation worker for D:\revolut-x-trader. Use only the built-in
browser (webview_browser), in its existing tab and session. Never use another browser, any Revolut
API, page.evaluate, window, document or screen coordinates. Never click Buy, Sell or any order,
transfer or withdrawal control, and never type into a form. If a login, MFA or CAPTCHA page appears,
stop and ask me.

Repeat until I tell you to stop:
1. Run: python run_bot.py browser-worker next
2. If job_id is null, wait 30 seconds and go to step 1.
3. Run the JavaScript in script_path, unchanged, with webview_browser.
4. Save exactly the JSON it returns to the path in write_result_to. Never edit, complete or invent
   values. Write to a .tmp file first, then rename it.
5. If the script cannot run, run:
   python run_bot.py browser-worker fail --job-id <job_id> --error "<what happened>"
6. Go to step 1.
```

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
