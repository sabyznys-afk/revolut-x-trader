"""Primary-source excerpt retrieval so the committee is not reasoning from headlines alone.

Pages are fetched only through `safe_fetch` (allowlist, pinned DNS, checked redirects, size limits).
Excerpts are stored with retrieval time and content hash, so a decision can be audited against
exactly the text it saw. Fetched text is untrusted data and is labelled as such in the prompt.
"""

import hashlib
import html
import logging
import re
from typing import Any, Callable, Optional

import httpx

from revolut_x_trader.models import NewsEvent, utc_now_iso
from revolut_x_trader.news.safe_fetch import BlockedURL, safe_get_text
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.news.evidence")

_DROP = re.compile(r"<(script|style|nav|header|footer|aside|form|svg|noscript)\b.*?</\1\s*>", re.I | re.S)
_TAG = re.compile(r"<[^>]+>")


def extract_text(page: str) -> str:
    cleaned = _DROP.sub(" ", page)
    paragraphs = re.findall(r"<(?:p|li|h1|h2)\b[^>]*>(.*?)</(?:p|li|h1|h2)\s*>", cleaned, re.I | re.S)
    text = " ".join(_TAG.sub(" ", p) for p in paragraphs) if paragraphs else _TAG.sub(" ", cleaned)
    text = html.unescape(text)
    # A page must not be able to forge the delimiters that mark its text as untrusted.
    text = re.sub(r"<{2,}|>{2,}", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class EvidenceFetcher:
    def __init__(
        self,
        db: Database,
        max_chars: int = 2500,
        max_urls: int = 2,
        fetch_text: Callable[[str], str] = safe_get_text,
    ):
        self.db = db
        self.max_chars = max_chars
        self.max_urls = max_urls
        self.fetch_text = fetch_text

    def cached(self, event: NewsEvent) -> Optional[list[dict[str, Any]]]:
        row = self.db.get_ai_cache(f"evidence_{event.id}_{event.revision}")
        return list(row["response"].get("excerpts", [])) if row else None

    def fetch(self, event: NewsEvent) -> list[dict[str, Any]]:
        stored = self.cached(event)
        if stored is not None:
            return stored
        excerpts: list[dict[str, Any]] = []
        for url in event.source_urls:
            if len(excerpts) >= self.max_urls:
                break
            try:
                text = extract_text(self.fetch_text(url))
            except (BlockedURL, httpx.HTTPError, ValueError) as exc:
                logger.debug("Evidence not retrieved from %s: %s", url, exc)
                continue
            if len(text) >= 200:  # paywalls and script shells yield almost nothing
                excerpt = text[: self.max_chars]
                excerpts.append({
                    "url": url,
                    "fetched_at": utc_now_iso(),
                    "content_hash": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
                    "text": excerpt,
                })
        self.db.set_ai_cache(f"evidence_{event.id}_{event.revision}", "evidence", {"excerpts": excerpts})
        return excerpts
