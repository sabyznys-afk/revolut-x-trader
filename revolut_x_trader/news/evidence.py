"""Primary-source excerpt retrieval so the committee is not reasoning from headlines alone.

Read-only GETs of the article/statement URLs already recorded on an event. Excerpts are
stored with their retrieval time, so a historical decision can be audited against exactly
the text it saw. Fetched text is untrusted data and is labelled as such in the prompt.
"""

import html
import logging
import re
from typing import Any
from urllib.parse import urlparse

import httpx

from revolut_x_trader.models import NewsEvent, utc_now_iso
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.news.evidence")

_DROP = re.compile(r"<(script|style|nav|header|footer|aside|form|svg|noscript)\b.*?</\1\s*>", re.I | re.S)
_TAG = re.compile(r"<[^>]+>")


def extract_text(page: str) -> str:
    cleaned = _DROP.sub(" ", page)
    paragraphs = re.findall(r"<(?:p|li|h1|h2)\b[^>]*>(.*?)</(?:p|li|h1|h2)\s*>", cleaned, re.I | re.S)
    text = " ".join(_TAG.sub(" ", p) for p in paragraphs) if paragraphs else _TAG.sub(" ", cleaned)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _fetchable(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or "." not in host:
        return False
    if re.fullmatch(r"[\d.]+", host) or host.endswith((".local", ".internal", ".localhost")):
        return False
    return host != "news.google.com" and not parsed.path.lower().endswith(".pdf")


class EvidenceFetcher:
    def __init__(self, db: Database, timeout_seconds: float = 8.0, max_chars: int = 2500, max_urls: int = 2):
        self.db = db
        self.timeout_seconds = timeout_seconds
        self.max_chars = max_chars
        self.max_urls = max_urls

    def fetch(self, event: NewsEvent) -> list[dict[str, Any]]:
        cache_key = f"evidence_{event.id}_{event.revision}"
        cached = self.db.get_ai_cache(cache_key)
        if cached:
            return list(cached["response"].get("excerpts", []))
        excerpts: list[dict[str, Any]] = []
        for url in [u for u in event.source_urls if _fetchable(u)][: self.max_urls]:
            try:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                    r = client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; RevolutXResearchBot/1.0)"})
                if r.status_code != 200 or "html" not in r.headers.get("content-type", ""):
                    continue
                text = extract_text(r.text[:600_000])
                if len(text) >= 200:  # paywalls and script shells yield almost nothing
                    excerpts.append({"url": url, "fetched_at": utc_now_iso(), "text": text[: self.max_chars]})
            except httpx.HTTPError as exc:
                logger.debug("Evidence fetch failed for %s: %s", url, exc)
        self.db.set_ai_cache(cache_key, "evidence", {"excerpts": excerpts})
        return excerpts
