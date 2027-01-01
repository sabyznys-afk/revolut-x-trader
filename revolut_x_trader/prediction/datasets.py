"""Collectors for public historical research data (prices, funding, headlines, macro series).

Everything is written under ``data/ai_research/`` (local only, never committed). Nothing here is an
execution source: the prices come from Binance's public archive and are used only to measure outcomes.

Each headline keeps the outlet's own GMT publication time, the outlet's last-modified time and our retrieval
time. Retrieval time is never used as a publication time.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
HOUR_MS = 3_600_000
ASSETS: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP")
FRED_SERIES: tuple[str, ...] = ("VIXCLS", "DGS2", "DGS10", "DTWEXBGS", "NASDAQCOM")
# Newsrooms whose public WordPress endpoint answers anonymous requests with a GMT publication time.
NEWSROOMS: tuple[str, ...] = (
    "cryptoslate.com",
    "cryptopotato.com",
    "crypto.news",
    "cryptobriefing.com",
    "bitcoinmagazine.com",
    "dailyhodl.com",
    "ambcrypto.com",
)
_HEADERS = {"User-Agent": "research-collector/1.0"}


def _ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _get(client: httpx.Client, url: str, params: dict[str, Any], tries: int = 4) -> httpx.Response:
    last: Optional[Exception] = None
    for attempt in range(tries):
        try:
            r = client.get(url, params=params)
            if r.status_code in (429, 418, 500, 502, 503, 504):
                time.sleep(5.0 * (attempt + 1))
                continue
            return r
        except httpx.HTTPError as exc:
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"gave up on {url}: {last}")


def fetch_klines(symbol: str, start: str, out: Path) -> int:
    """Hourly bars. Column ``t`` is the bar OPEN time; the bar is only knowable at ``t`` + 3600."""
    now_ms = int(time.time() * 1000)
    cursor, rows = _ms(start), []
    with httpx.Client(timeout=30, headers=_HEADERS) as client:
        while cursor < now_ms:
            r = _get(client, KLINES_URL, {"symbol": symbol, "interval": "1h", "startTime": cursor, "limit": 1000})
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            # Drop the bar that is still forming.
            rows += [b for b in batch if int(b[6]) < now_ms]
            cursor = int(batch[-1][0]) + HOUR_MS
            if len(batch) < 1000:
                break
            time.sleep(0.05)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_quote"])
        for b in rows:
            w.writerow([int(b[0]) // 1000, b[1], b[2], b[3], b[4], b[5], b[7], b[8], b[10]])
    return len(rows)


def fetch_funding(symbol: str, start: str, out: Path) -> int:
    cursor, rows = _ms(start), []
    with httpx.Client(timeout=30, headers=_HEADERS) as client:
        while True:
            r = _get(client, FUNDING_URL, {"symbol": symbol, "startTime": cursor, "limit": 1000})
            r.raise_for_status()
            batch = r.json()
            rows += batch
            if len(batch) < 1000:
                break
            cursor = int(batch[-1]["fundingTime"]) + 1
            time.sleep(0.6)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "rate"])
        w.writerows([int(x["fundingTime"]) // 1000, x["fundingRate"]] for x in rows)
    return len(rows)


def fetch_fred(series: str, start: str, out: Path) -> int:
    with httpx.Client(timeout=40, headers=_HEADERS, follow_redirects=True) as client:
        r = _get(client, FRED_URL, {"id": series, "cosd": start})
    r.raise_for_status()
    rows = [x for x in csv.reader(io.StringIO(r.text))][1:]
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "value"])
        w.writerows(x for x in rows if len(x) == 2 and x[1] not in (".", ""))
    return len(rows)


def clean_title(raw: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(raw))).strip()


def fetch_newsroom(site: str, start: str, out: Path, pause: float = 0.7) -> int:
    """Resumable oldest-first crawl of one newsroom's public post index (title, excerpt and times only)."""
    cursor = start
    if out.exists():
        lines = out.read_text(encoding="utf-8").splitlines()
        if lines:
            cursor = json.loads(lines[-1])["published_at"][:19]
    n = 0
    with httpx.Client(timeout=40, headers=_HEADERS, follow_redirects=True) as client, out.open("a", encoding="utf-8") as fh:
        while True:
            r = _get(
                client,
                f"https://{site}/wp-json/wp/v2/posts",
                {"per_page": 100, "after": cursor, "orderby": "date", "order": "asc", "_fields": "id,date,date_gmt,modified_gmt,title,excerpt,link"},
            )
            if r.status_code != 200:
                break
            batch = r.json()
            if not isinstance(batch, list) or not batch:
                break
            seen_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for p in batch:
                fh.write(
                    json.dumps(
                        {
                            "source": site,
                            "id": p["id"],
                            "published_at": p["date_gmt"] + "+00:00",
                            "modified_at": p["modified_gmt"] + "+00:00",
                            "retrieved_at": seen_at,
                            "title": clean_title(p["title"]["rendered"]),
                            "summary": clean_title(p["excerpt"]["rendered"])[:400],
                            "url": p["link"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            fh.flush()
            n += len(batch)
            # ``after`` filters on the site's LOCAL date, so the cursor must be the local one.
            nxt = batch[-1]["date"]
            if nxt <= cursor or len(batch) < 100:
                break
            cursor = nxt
            time.sleep(pause)
    return n


def collect_all(root: Path, log: Callable[[str], None] = print) -> dict[str, Any]:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, Callable[[], int]]] = []
    for a in ASSETS:
        for q in ("EUR", "USDT"):
            jobs.append((f"klines_{a}{q}", partial(fetch_klines, f"{a}{q}", "2020-01-01", raw / f"klines_{a}{q}.csv")))
        jobs.append((f"funding_{a}", partial(fetch_funding, f"{a}USDT", "2020-01-01", raw / f"funding_{a}.csv")))
    for s in FRED_SERIES:
        jobs.append((f"fred_{s}", partial(fetch_fred, s, "2019-12-01", raw / f"fred_{s}.csv")))
    for site in NEWSROOMS:
        jobs.append((f"news_{site}", partial(fetch_newsroom, site, "2022-01-01T00:00:00", raw / f"news_{site}.jsonl")))

    def run(job: tuple[str, Callable[[], int]]) -> tuple[str, Any]:
        t0 = time.time()
        try:
            res: Any = job[1]()
        except Exception as exc:  # one dead source must not lose the others; the failure is reported
            res = f"FAILED {type(exc).__name__}: {exc}"
        log(f"{job[0]}: {res} ({time.time() - t0:.0f}s)")
        return job[0], res

    with ThreadPoolExecutor(12) as ex:
        report = dict(ex.map(run, jobs))
    (root / "collection_report.json").write_text(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "sources": report}, indent=2), encoding="utf-8")
    return report
