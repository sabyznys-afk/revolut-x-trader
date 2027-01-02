"""The research collector: scripts gather and verify, no reasoning model is called here.

Runs on its own (`research-daemon`) or as the first step of a trading tick. Every source can
fail independently; failures are recorded with a cooldown and never stop the others.
"""

import hashlib
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.supervision import remove_pid_file, write_pid_file
from revolut_x_trader.locks import process_lock
from revolut_x_trader.market.macro_context import MacroContextService
from revolut_x_trader.models import NewsEvent, NewsItem, utc_now_iso
from revolut_x_trader.news.analyzer import NewsAnalyzer
from revolut_x_trader.news.collector import NewsCollector
from revolut_x_trader.news.evidence import EvidenceFetcher
from revolut_x_trader.research.cross_asset import refresh_cross_asset
from revolut_x_trader.news.sources import NEWS_SOURCES, NewsFeedSource
from revolut_x_trader.research.pipeline import pipeline_status
from revolut_x_trader.research.social_x import XConnector
from revolut_x_trader.research.universe import Universe
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.research")

_IMPACT_RANK = {"HIGH": 2, "MEDIUM": 1, "LOW": 0}


def content_hash(item: NewsItem) -> str:
    return hashlib.sha256(f"{item.title}\n{item.summary}".encode("utf-8")).hexdigest()


def enabled_sources(config: AppConfig) -> list[NewsFeedSource]:
    disabled = {n.lower() for n in config.research.disabled_sources}
    return [s for s in NEWS_SOURCES if s.name.lower() not in disabled]


class ResearchService:
    def __init__(
        self,
        config: AppConfig,
        db: Database,
        news_collector: Optional[NewsCollector] = None,
        analyzer: Optional[NewsAnalyzer] = None,
        evidence_fetcher: Optional[EvidenceFetcher] = None,
        macro_context: Optional[MacroContextService] = None,
    ):
        self.config = config
        self.db = db
        self.collector = news_collector or NewsCollector(config, db, sources=enabled_sources(config))
        self.analyzer = analyzer or NewsAnalyzer(config, db)
        self.evidence = evidence_fetcher or EvidenceFetcher(db)
        self.macro = macro_context or MacroContextService(db)
        self.social = XConnector(config, db)

    def collect_once(self) -> dict[str, Any]:
        """One collection pass. Each stage is isolated so an outage degrades, never aborts."""
        summary: dict[str, Any] = {"started_at": utc_now_iso(), "errors": {}}

        def stage(name: str, work: Any) -> Any:
            try:
                return work()
            except Exception as exc:  # a failing provider must not take the collector down
                logger.exception("Research stage %s failed", name)
                summary["errors"][name] = f"{type(exc).__name__}: {exc}"
                return None

        collected = stage("news", self.collector.collect_all)
        items, status = collected if collected else ([], {})
        summary["sources_ok"] = sum(1 for v in status.values() if v.startswith(("ok", "304")))
        summary["sources_total"] = len(status)
        summary["items"] = len(items)
        summary["new_items"] = stage("store", lambda: self.db.save_research_items([(i, content_hash(i)) for i in items])) or 0
        events = stage("verify", lambda: self.analyzer.analyze_items(items, use_ai=False)) or []
        summary["events"] = len(events)
        summary["excerpts"] = stage("articles", lambda: self._prefetch_evidence(events)) or 0
        social = stage("x", self.social.collect) or {}
        summary["x_state"] = social.get("state", "ERROR")
        summary["x_new_posts"] = social.get("new_posts", 0)
        indicators = stage("macro", self.macro.get)
        summary["macro_indicators"] = len((indicators or {}).get("indicators", {}))
        cross = stage("markets", lambda: refresh_cross_asset(self.config, self.db, Universe(self.config, self.db).active_pairs())) or {}
        summary["btc_regime"] = cross.get("btc_regime", {}).get("state", "UNAVAILABLE")
        summary["finished_at"] = utc_now_iso()
        self.db.set_state("research_last_collect", summary["finished_at"])
        self.db.log_event("research", "Research collection finished", payload=summary)
        return summary

    def _prefetch_evidence(self, events: list[NewsEvent]) -> int:
        """Bounded article retrieval, only for confirmed events that could matter."""
        since = datetime.now(timezone.utc) - timedelta(hours=self.config.news.max_event_age_hours)
        ranked = sorted(
            (e for e in events if e.confirmed and not e.retracted and (e.published_at or e.occurred_at or "") >= since.isoformat()),
            key=lambda e: (_IMPACT_RANK[e.expected_impact], e.published_at or e.occurred_at or ""),
            reverse=True,
        )
        fetched = 0
        for event in ranked[: self.config.research.max_article_events_per_cycle]:
            if self.evidence.cached(event) is None:
                fetched += len(self.evidence.fetch(event))
        return fetched

    def run_loop(
        self, interval_seconds: int, max_passes: Optional[int] = None, after_pass: Optional[Callable[[], Any]] = None
    ) -> None:
        interval = max(60, interval_seconds)
        data_dir = self.config.resolve_path(self.config.storage.database_path).parent
        lock = data_dir / "research_daemon.lock"
        pid_path = data_dir / "research_daemon.pid"
        with process_lock(lock) as acquired:
            if not acquired:
                raise RuntimeError("A research daemon is already running for this database.")
            import os

            my_pid = os.getpid()
            write_pid_file(pid_path, my_pid)
            try:
                passes = 0
                while True:
                    passes += 1
                    started = time.monotonic()
                    result = self.collect_once()
                    logger.info(
                        "research pass #%d: sources %s/%s, %s new items, %s events, errors=%s",
                        passes, result["sources_ok"], result["sources_total"], result["new_items"], result["events"],
                        list(result["errors"]),
                    )
                    if after_pass is not None:
                        try:
                            after_pass()
                        except Exception:  # analysis may fail; collection goes on
                            logger.exception("Analysis after research pass #%d failed", passes)
                    if max_passes is not None and passes >= max_passes:
                        return
                    time.sleep(max(5.0, interval - (time.monotonic() - started)))
            finally:
                remove_pid_file(pid_path, owner_pid=my_pid)


def source_health(config: AppConfig, db: Database) -> list[dict[str, Any]]:
    """One row per configured source, including those never tried or disabled."""
    known = {h["source_name"]: h for h in db.list_news_source_health()}
    disabled = {n.lower() for n in config.research.disabled_sources}
    rows: list[dict[str, Any]] = []
    for source in NEWS_SOURCES:
        health = known.get(source.name, {})
        failures = int(health.get("consecutive_failures") or 0)
        if source.name.lower() in disabled:
            state = "DISABLED"
        elif not health:
            state = "NEVER_TRIED"
        elif failures and health.get("last_status") == "bot_challenge":
            state = "BLOCKED"
        elif failures:
            state = "FAILING"
        else:
            state = "OK"
        rows.append({
            "name": source.name, "tier": source.tier, "state": state,
            "last_success_at": health.get("last_success_at"), "last_status": health.get("last_status"),
            "last_error": health.get("last_error"), "consecutive_failures": failures,
            "cooldown_until": health.get("cooldown_until"),
        })
    return rows


def research_status(config: AppConfig, db: Database) -> dict[str, Any]:
    rows = source_health(config, db)
    states = [r["state"] for r in rows]
    lock = config.resolve_path(config.storage.database_path).parent / "research_daemon.lock"
    with process_lock(lock) as acquired:
        running = not acquired
    return {
        "daemon_running": running,
        "last_collect_at": db.get_state("research_last_collect", "") or None,
        "sources": {s: states.count(s) for s in sorted(set(states))},
        "failing": [{"name": r["name"], "error": r["last_error"]} for r in rows if r["state"] in ("FAILING", "BLOCKED")],
        "stored_items": db.count_research_items(),
        "stored_dossiers": db.count_research_dossiers(),
        "pipeline": pipeline_status(config, db),
        "x": XConnector(config, db).status(),
    }
