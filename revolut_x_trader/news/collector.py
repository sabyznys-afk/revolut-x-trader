import asyncio
import hashlib
import logging
import random
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import urlsplit

import httpx

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import NewsItem, utc_now_iso
from revolut_x_trader.news.sources import NEWS_SOURCES, NewsFeedSource
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.news.collector")

_ORIGIN_PATTERNS: list[tuple[str, str]] = [
    (r"\breuters\b", "reuters"),
    (r"\bassociated press\b|\b\(ap\)\b|\bap news\b", "ap"),
    (r"\bbloomberg\b", "bloomberg"),
    (r"\bafp\b|agence france-presse", "afp"),
    (r"\bpr newswire\b|\bbusiness wire\b|\bglobenewswire\b", "newswire"),
    (r"\bwall street journal\b|\bwsj\b", "wsj"),
    (r"\bfinancial times\b", "ft"),
]


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _date_is_known(raw: Optional[str]) -> bool:
    if not raw:
        return False
    text = raw.strip()
    for parse in (parsedate_to_datetime, lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))):
        try:
            parse(text)
            return True
        except Exception:
            continue
    return False


def _is_unreliable_date(raw: Optional[str], parsed_iso: str) -> bool:
    """Missing, unparseable or future-dated: none of these can establish when news broke."""
    return not _date_is_known(raw) or datetime.fromisoformat(parsed_iso) > datetime.now(timezone.utc) + timedelta(hours=1)


def _parse_pub_date(raw: Optional[str]) -> str:
    """Falls back to the detection time; callers must flag that with timestamp_estimated."""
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
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return utc_now_iso()


def _fingerprint(url: str, title: str) -> str:
    basis = f"{url.strip().lower()}|{title.strip().lower()}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:24]


def _clean_text(raw: Optional[str]) -> str:
    if not raw:
        return ""
    txt = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", txt).strip()[:600]


def detect_origin_attribution(title: str, summary: str, url: str, source_name: str) -> str:
    combined = f"{title} {summary} {url}".lower()
    for pat, origin in _ORIGIN_PATTERNS:
        if re.search(pat, combined):
            return origin
    return source_name.lower().split("(")[0].strip()


def is_correction_headline(title: str) -> bool:
    return bool(re.match(r"^(correction|corrected|update\s*\d*|revised)", (title or "").strip(), re.IGNORECASE))


def is_retraction_headline(title: str) -> bool:
    return bool(re.match(r"^(retract|retracted|retraction|withdrawn|kills?\s+story|false\s+report)", (title or "").strip(), re.IGNORECASE))


MAX_RETRY_AFTER_SECONDS = 86_400.0
MAX_BACKOFF_SECONDS = 21_600.0
CHALLENGE_COOLDOWN_SECONDS = 86_400.0
_CHALLENGE_TEXT = re.compile(r"security checkpoint|just a moment\.\.\.|captcha|verify you are human", re.I)


def is_bot_challenge(resp: httpx.Response) -> bool:
    """The site asks for proof of a human browser. That is a refusal, not a rate limit: retrying cannot
    help and getting past it is not ours to attempt, so the source is left alone for a day."""
    if "challenge" in (resp.headers.get("x-vercel-mitigated", ""), resp.headers.get("cf-mitigated", "")):
        return True
    return resp.status_code in (403, 429, 503) and "html" in resp.headers.get("content-type", "") and bool(
        _CHALLENGE_TEXT.search(resp.text[:4000])
    )


def _is_xml(text: str) -> bool:
    try:
        ET.fromstring(text)
        return True
    except ET.ParseError:
        return False


def parse_retry_after_seconds(header_value: Optional[str], default_seconds: float) -> float:
    if not header_value:
        return default_seconds
    val = header_value.strip()
    if val.isdigit():
        return max(5.0, min(MAX_RETRY_AFTER_SECONDS, float(val)))
    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(5.0, min(MAX_RETRY_AFTER_SECONDS, delta))
    except Exception:
        return default_seconds


def compute_backoff_seconds(consecutive_failures: int, retry_after: Optional[str] = None, rng: Optional[random.Random] = None) -> float:
    """Doubles per failure up to six hours. The server's Retry-After can only make the wait longer."""
    r = rng or random
    base = min(MAX_BACKOFF_SECONDS, 60.0 * (2 ** min(20, max(0, consecutive_failures - 1))))
    wait = base + r.uniform(0.0, base * 0.15)
    return round(max(wait, parse_retry_after_seconds(retry_after, 0.0)), 1)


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
        pub_iso = _parse_pub_date(pub)
        items.append(
            NewsItem(
                fingerprint=_fingerprint(link, title),
                source_name=source.name,
                source_tier=source.tier,  # type: ignore[arg-type]
                reliability_weight=source.reliability_weight,
                title=title,
                summary=summary,
                url=link,
                published_at=pub_iso,
                occurred_at=None,  # feeds publish release times, not the time the event happened
                timestamp_estimated=_is_unreliable_date(pub, pub_iso),
                origin_attribution=detect_origin_attribution(title, summary, link, source.name),
                is_correction=is_correction_headline(title),
                is_retraction=is_retraction_headline(title),
                categories=list(source.categories),
            )
        )
        if len(items) >= max_items:
            break
    return items


def parse_worldbank_json(json_text: str, source: NewsFeedSource, max_items: int = 20) -> list[NewsItem]:
    """Parse documented World Bank public JSON News API (search.worldbank.org/api/v2/news)."""
    import json

    items: list[NewsItem] = []
    try:
        data = json.loads(json_text)
    except Exception:
        return items
    docs = data.get("documents", {})
    if not isinstance(docs, dict):
        return items
    for doc_id, doc in docs.items():
        if not isinstance(doc, dict) or doc_id == "facets":
            continue
        title = _clean_text(str(doc.get("title", {}).get("cdata!", "") if isinstance(doc.get("title"), dict) else doc.get("title", "")))
        if not title:
            continue
        summary = _clean_text(str(doc.get("descr", {}).get("cdata!", "") if isinstance(doc.get("descr"), dict) else doc.get("descr", "")))
        link = str(doc.get("url") or source.url).strip()
        pub_raw = str(doc.get("lnchdt") or doc.get("docdt") or "")
        pub_iso = _parse_pub_date(pub_raw)
        items.append(
            NewsItem(
                fingerprint=_fingerprint(link, title),
                source_name=source.name,
                source_tier=source.tier,  # type: ignore[arg-type]
                reliability_weight=source.reliability_weight,
                title=title,
                summary=summary,
                url=link,
                published_at=pub_iso,
                occurred_at=None,
                timestamp_estimated=_is_unreliable_date(pub_raw, pub_iso),
                origin_attribution="world bank",
                is_correction=is_correction_headline(title),
                is_retraction=is_retraction_headline(title),
                categories=list(source.categories),
            )
        )
        if len(items) >= max_items:
            break
    return items


class NewsCollector:
    """Async RSS/Atom collector with HTTP 429 Retry-After, exponential backoff+jitter, cooldown & fallbacks."""

    def __init__(self, config: AppConfig, db: Database, sources: Optional[list[NewsFeedSource]] = None):
        self.config = config
        self.db = db
        self.sources = sources if sources is not None else NEWS_SOURCES

    def _is_in_cooldown(self, source_name: str, now_utc: datetime) -> tuple[bool, Optional[str]]:
        health = self.db.get_news_source_health(source_name)
        if not health or not health.get("cooldown_until"):
            return False, None
        try:
            cd = datetime.fromisoformat(str(health["cooldown_until"]).replace("Z", "+00:00"))
            if cd.tzinfo is None:
                cd = cd.replace(tzinfo=timezone.utc)
            if cd > now_utc:
                return True, health["cooldown_until"]
        except Exception:
            pass
        return False, None

    def _record_failure(self, source_name: str, status_label: str, error_msg: str, retry_after: Optional[str] = None) -> float:
        health = self.db.get_news_source_health(source_name) or {}
        failures = int(health.get("consecutive_failures") or 0) + 1
        delay = CHALLENGE_COOLDOWN_SECONDS if status_label == "bot_challenge" else compute_backoff_seconds(failures, retry_after=retry_after)
        cooldown_until = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
        self.db.upsert_news_source_health(
            source_name=source_name,
            consecutive_failures=failures,
            last_status=status_label,
            last_error=error_msg[:240],
            cooldown_until=cooldown_until,
        )
        return delay

    def _record_success(self, source_name: str, status_label: str) -> None:
        self.db.upsert_news_source_health(
            source_name=source_name,
            consecutive_failures=0,
            last_status=status_label,
            last_error=None,
            cooldown_until=None,
            last_success_at=utc_now_iso(),
        )

    async def _try_url(self, client: httpx.AsyncClient, url: str, source: NewsFeedSource) -> tuple[int, list[NewsItem], Optional[str], Optional[str]]:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; RevolutXResearchBot/1.0)"}
        etag, last_mod = self.db.get_http_cache(url)
        if etag:
            headers["If-None-Match"] = etag
        if last_mod:
            headers["If-Modified-Since"] = last_mod

        try:
            resp = await client.get(url, headers=headers, follow_redirects=True)
            if resp.status_code == 304:
                return 304, [], None, None
            if is_bot_challenge(resp):
                return resp.status_code, [], "bot_challenge", resp.headers.get("retry-after")
            if resp.status_code == 429:
                return 429, [], "http_429", resp.headers.get("retry-after")
            if resp.status_code >= 400:
                return resp.status_code, [], f"http_{resp.status_code}", resp.headers.get("retry-after")
            if source.feed_format == "worldbank_json":
                parsed = parse_worldbank_json(resp.text, source, max_items=self.config.news.max_items_per_feed)
            else:
                parsed = parse_feed_xml(resp.text, source, max_items=self.config.news.max_items_per_feed)
                if not parsed and not _is_xml(resp.text):
                    return resp.status_code, [], "not_a_feed", None
            self.db.set_http_cache(url, resp.headers.get("etag"), resp.headers.get("last-modified"))
            return resp.status_code, parsed, None, None
        except Exception as exc:
            return 0, [], str(exc), None

    async def _fetch_one(self, client: httpx.AsyncClient, source: NewsFeedSource) -> tuple[str, list[NewsItem], Optional[str]]:
        now_utc = datetime.now(timezone.utc)
        in_cd, cd_until = self._is_in_cooldown(source.name, now_utc)
        if in_cd:
            return source.name, [], f"cooldown_until:{cd_until}"

        urls_to_try = [source.url, *source.fallback_urls]
        last_err = None
        last_retry_after = None
        last_status = "error"

        refused_hosts: set[str] = set()
        for idx, url in enumerate(urls_to_try):
            host = urlsplit(url).netloc.lower()
            if host in refused_hosts:
                continue  # a second request to a site that just refused one is what earns a longer ban
            code, batch, err, retry_after = await self._try_url(client, url, source)
            if code == 304:
                self._record_success(source.name, "304_not_modified")
                return source.name, [], "304_not_modified"
            if code == 200 and err is None:
                label = "ok" if idx == 0 else f"ok_fallback_{idx}"
                self._record_success(source.name, f"{label}:{len(batch)}")
                return source.name, batch, None
            last_err = err or f"http_{code}"
            if err in ("bot_challenge", "not_a_feed"):
                last_status = err
            else:
                last_status = f"http_{code}" if code else "transport_error"
            last_retry_after = retry_after
            if code == 429 or err == "bot_challenge":
                refused_hosts.add(host)

        # All primary/fallback attempts failed -> enter exponential cooldown (zero retry storms)
        delay = self._record_failure(source.name, last_status, last_err or "failed", retry_after=last_retry_after)
        return source.name, [], f"{last_status};cooldown={int(delay)}s"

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
