import asyncio
import hashlib
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import httpx

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import NewsItem, utc_now_iso
from revolut_x_trader.news.sources import NEWS_SOURCES, NewsFeedSource
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.news.collector")


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _parse_pub_date(raw: Optional[str]) -> str:
    if not raw:
        return utc_now_iso()
    text = raw.strip()
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        pass
    for candidate in (text.replace("Z", "+00:00"),):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except Exception:
            pass
    return utc_now_iso()


def _fingerprint(url: str, title: str) -> str:
    basis = f"{url.strip().lower()}|{title.strip().lower()}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:24]


def _clean_text(raw: Optional[str]) -> str:
    if not raw:
        return ""
    import re

    txt = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", txt).strip()[:600]


def parse_feed_xml(xml_text: str, source: NewsFeedSource, max_items: int = 20) -> list[NewsItem]:
    items: list[NewsItem] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.debug("XML parse failed for %s: %s", source.name, exc)
        return items

    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag not in ("item", "entry"):
            continue
        title = ""
        link = ""
        summary = ""
        pub = ""
        for child in elem:
            ctag = _strip_ns(child.tag)
            if ctag == "title" and child.text:
                title = _clean_text(child.text)
            elif ctag == "link":
                if child.attrib.get("href"):
                    link = child.attrib["href"].strip()
                elif child.text:
                    link = child.text.strip()
            elif ctag in ("description", "summary", "content") and child.text and not summary:
                summary = _clean_text(child.text)
            elif ctag in ("pubdate", "published", "updated", "date") and child.text and not pub:
                pub = child.text.strip()

        if not title:
            continue
        if not link:
            link = source.url
        items.append(
            NewsItem(
                fingerprint=_fingerprint(link, title),
                source_name=source.name,
                source_tier=source.tier,  # type: ignore[arg-type]
                reliability_weight=source.reliability_weight,
                title=title,
                summary=summary,
                url=link,
                published_at=_parse_pub_date(pub),
                categories=list(source.categories),
            )
        )
        if len(items) >= max_items:
            break
    return items


class NewsCollector:
    def __init__(self, config: AppConfig, db: Database, sources: Optional[list[NewsFeedSource]] = None):
        self.config = config
        self.db = db
        self.sources = sources if sources is not None else NEWS_SOURCES

    async def _fetch_one(self, client: httpx.AsyncClient, source: NewsFeedSource) -> tuple[str, list[NewsItem], Optional[str]]:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; RevolutXResearchBot/1.0)"}
        etag, last_mod = self.db.get_http_cache(source.url)
        if etag:
            headers["If-None-Match"] = etag
        if last_mod:
            headers["If-Modified-Since"] = last_mod

        try:
            resp = await client.get(source.url, headers=headers, follow_redirects=True)
            if resp.status_code == 304:
                return source.name, [], "304_not_modified"
            if resp.status_code >= 400:
                return source.name, [], f"http_{resp.status_code}"
            self.db.set_http_cache(source.url, resp.headers.get("etag"), resp.headers.get("last-modified"))
            parsed = parse_feed_xml(resp.text, source, max_items=self.config.news.max_items_per_feed)
            return source.name, parsed, None
        except Exception as exc:
            return source.name, [], str(exc)

    async def collect_all_async(self) -> tuple[list[NewsItem], dict[str, str]]:
        timeout = httpx.Timeout(self.config.news.request_timeout_seconds)
        seen: set[str] = set()
        items: list[NewsItem] = []
        status_map: dict[str, str] = {}

        async with httpx.AsyncClient(timeout=timeout) as client:
            results = await asyncio.gather(*(self._fetch_one(client, s) for s in self.sources))

        for name, batch, err in results:
            if err:
                status_map[name] = err
            else:
                status_map[name] = f"ok:{len(batch)}"
            for item in batch:
                if item.fingerprint not in seen:
                    seen.add(item.fingerprint)
                    items.append(item)

        self.db.log_event(
            "news",
            f"Collected {len(items)} deduplicated news items from {len(self.sources)} sources",
            payload={"sources": status_map},
        )
        return items, status_map

    def collect_all(self) -> tuple[list[NewsItem], dict[str, str]]:
        return asyncio.run(self.collect_all_async())
