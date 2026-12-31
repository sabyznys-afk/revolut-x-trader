"""Optional X (Twitter) connector over the official v2 recent-search API.

Off unless `research.x.enabled` is true AND the bearer token is in the environment: reads are
billed per post, so a token alone must not spend money. Posts are chatter, never confirmation:
they are stored separately, are not turned into news events and cannot authorise a trade.
The token is read from the environment on each call and is never stored or logged.
"""

import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import utc_now_iso
from revolut_x_trader.storage.db import Database

SEARCH_URL = "https://api.x.com/2/tweets/search/recent"
_PROMOTION = re.compile(r"giveaway|airdrop|guaranteed|\b\d{2,4}x\b|to the moon|join (?:our|my) (?:telegram|discord)|presale|pump signal", re.I)
_CLAIM = re.compile(r"\b(?:breaking|just in|confirmed|reportedly|sources say|hack(?:ed)?|exploit|halt(?:ed|s)?|approv(?:es|ed|al)|ban(?:s|ned)?)\b", re.I)


def _day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def classify_post(text: str, username: str, config: AppConfig, duplicate_authors: int = 1) -> str:
    handle = username.lower()
    x = config.research.x
    if handle in {a.lower() for a in x.official_accounts}:
        return "OFFICIAL_ANNOUNCEMENT"
    if _PROMOTION.search(text) or duplicate_authors >= 3:
        return "POTENTIAL_PROMOTION_OR_MANIPULATION"
    if handle in {a.lower() for a in x.analyst_accounts}:
        return "ANALYST_COMMENTARY"
    if handle in {a.lower() for a in x.influencer_accounts}:
        return "INFLUENCER_COMMENTARY"
    return "UNVERIFIED_CLAIM" if _CLAIM.search(text) else "GENERAL_SENTIMENT"


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+|[@#$]\w+", "", text.lower())).strip()


class XConnector:
    def __init__(self, config: AppConfig, db: Database, transport: Optional[httpx.BaseTransport] = None):
        self.config = config
        self.db = db
        self.transport = transport

    def _token(self) -> str:
        return os.environ.get(self.config.research.x.token_env, "").strip()

    def reads_today(self) -> int:
        return int(self.db.get_state(f"x_reads_{_day()}", "0") or 0)

    def access_state(self) -> str:
        if not self.config.research.x.enabled:
            return "X_CONNECTOR_DISABLED"
        if not self._token():
            return "AUTH_MISSING"
        if self.reads_today() >= self.config.research.x.max_posts_per_day:
            return "BUDGET_EXHAUSTED"
        return self.db.get_state("x_last_status", "") or "READY"

    def status(self) -> dict[str, Any]:
        x = self.config.research.x
        reads = self.reads_today()
        return {
            "state": self.access_state(),
            "token_env_var": x.token_env,
            "posts_read_today": reads,
            "daily_post_limit": x.max_posts_per_day,
            "estimated_cost_usd_today": round(reads * x.usd_per_post_read, 3),
            "usd_per_post_read": x.usd_per_post_read,
            "stored_posts": self.db.count_social_posts(),
            "last_collect_at": self.db.get_state("x_last_collect", "") or None,
        }

    def collect(self) -> dict[str, Any]:
        x = self.config.research.x
        if self.access_state() in ("X_CONNECTOR_DISABLED", "AUTH_MISSING", "BUDGET_EXHAUSTED"):
            return {"state": self.access_state(), "new_posts": 0}
        state, new = "OK", 0
        headers = {"Authorization": f"Bearer {self._token()}"}
        try:
            with httpx.Client(timeout=15.0, trust_env=False, transport=self.transport) as client:
                for query in x.queries:
                    state, added = self._search(client, headers, query)
                    new += added
                    if state != "OK":
                        break
        except httpx.HTTPError as exc:
            state = f"ERROR: {type(exc).__name__}"
        self.db.set_state("x_last_status", state)
        self.db.set_state("x_last_collect", utc_now_iso())
        return {"state": state, "new_posts": new}

    def _search(self, client: httpx.Client, headers: dict[str, str], query: str) -> tuple[str, int]:
        x = self.config.research.x
        since_key = "x_since_id_" + hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        since_id = self.db.get_state(since_key, "")
        token: Optional[str] = None
        newest = since_id
        added = 0
        for _ in range(x.max_pages_per_query):
            remaining = x.max_posts_per_day - self.reads_today()
            if remaining < 10:  # the API's minimum page size
                return "BUDGET_EXHAUSTED", added
            params: dict[str, Any] = {
                "query": query,
                "max_results": max(10, min(100, x.max_results, remaining)),
                "tweet.fields": "created_at,public_metrics,author_id",
                "expansions": "author_id",
                "user.fields": "username",
            }
            if since_id:
                params["since_id"] = since_id
            if token:
                params["next_token"] = token
            resp = client.get(SEARCH_URL, params=params, headers=headers)
            if resp.status_code in (401, 403):
                return "AUTH_FAILED", added
            if resp.status_code == 429:
                return "RATE_LIMITED", added
            if resp.status_code == 400 and since_id:  # since_id older than the 7-day window
                self.db.set_state(since_key, "")
                return "OK", added
            if resp.status_code != 200:
                return f"ERROR: HTTP {resp.status_code}", added
            body = resp.json()
            posts = body.get("data") or []
            meta = body.get("meta") or {}
            self.db.set_state(f"x_reads_{_day()}", str(self.reads_today() + len(posts)))
            users = {u["id"]: u.get("username", "") for u in (body.get("includes") or {}).get("users", [])}
            added += self._store(posts, users, query)
            if meta.get("newest_id") and (not newest or int(meta["newest_id"]) > int(newest)):
                newest = str(meta["newest_id"])
            token = meta.get("next_token")
            if not token:
                break
        if newest:
            self.db.set_state(since_key, newest)
        return "OK", added

    def _store(self, posts: list[dict[str, Any]], users: dict[str, str], query: str) -> int:
        same_text: dict[str, set[str]] = {}
        for p in posts:
            same_text.setdefault(_normalised(p.get("text", "")), set()).add(str(p.get("author_id")))
        rows = []
        for p in posts:
            text = str(p.get("text", ""))
            username = users.get(str(p.get("author_id")), "")
            rows.append({
                "post_id": str(p["id"]),
                "author": username,
                "created_at": str(p.get("created_at") or ""),
                "retrieved_at": utc_now_iso(),
                "text": text[:1000],
                "url": f"https://x.com/{username or 'i'}/status/{p['id']}",
                "metrics": p.get("public_metrics") or {},
                "category": classify_post(text, username, self.config, len(same_text[_normalised(text)])),
                "query": query,
            })
        return self.db.save_social_posts(rows)
