"""The script-only research collector: provenance, isolation of failures and source health."""

import httpx

from revolut_x_trader.news.collector import NewsCollector
from revolut_x_trader.news.sources import NEWS_SOURCES, NewsFeedSource
from revolut_x_trader.research.service import ResearchService, enabled_sources, research_status, source_health
from tests.test_macro_event_engine import FakeOllama, _confirmed_event, _setup, _valid_ai_payload

RSS = """<?xml version="1.0"?><rss><channel><item><title>Federal Reserve announces liquidity facility</title>
<link>https://www.federalreserve.gov/a.htm</link><description>New facility.</description>
<pubDate>{date}</pubDate></item></channel></rss>"""


class _NoFetch:
    def cached(self, event):
        return None

    def fetch(self, event):
        return []


class _NoMacro:
    def get(self):
        raise OSError("provider down")


def _service(cfg, db, monkeypatch, handler, sources):
    real = httpx.AsyncClient

    def client(*args, **kwargs):
        return real(*args, **{**kwargs, "transport": httpx.MockTransport(handler)})

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return ResearchService(cfg, db, news_collector=NewsCollector(cfg, db, sources=sources),
                           evidence_fetcher=_NoFetch(), macro_context=_NoMacro())  # type: ignore[arg-type]


def test_items_are_stored_once_and_one_outage_does_not_stop_the_rest(tmp_path, monkeypatch):
    cfg, db, _ = _setup(tmp_path)
    from email.utils import format_datetime
    from datetime import datetime, timezone

    body = RSS.format(date=format_datetime(datetime.now(timezone.utc)))

    def handler(request):
        if request.url.host == "good.example":
            return httpx.Response(200, text=body)
        return httpx.Response(429, headers={"retry-after": "600"})

    sources = [
        NewsFeedSource("Federal Reserve", "https://good.example/rss", "official", 1.0, ["fed"]),
        NewsFeedSource("ECB", "https://limited.example/rss", "official", 1.0, ["ecb"]),
    ]
    service = _service(cfg, db, monkeypatch, handler, sources)
    first = service.collect_once()
    assert (first["sources_ok"], first["sources_total"], first["new_items"]) == (1, 2, 1)
    assert "macro" in first["errors"]  # reported, and the pass still finished
    stored = db.list_research_items()[0]
    assert stored["retrieved_at"] and len(stored["content_hash"]) == 64 and stored["source_name"] == "Federal Reserve"

    assert service.collect_once()["new_items"] == 0
    assert db.list_research_items()[0]["retrieved_at"] == stored["retrieved_at"]

    health = {h["name"]: h for h in source_health(cfg, db)}
    assert health["ECB"]["state"] == "FAILING" and health["ECB"]["cooldown_until"]
    assert health["SEC"]["state"] == "NEVER_TRIED"
    assert research_status(cfg, db)["stored_items"] == 1


def test_sources_can_be_disabled_and_each_publisher_keeps_its_own_name(tmp_path):
    cfg, db, _ = _setup(tmp_path)
    cfg.research.disabled_sources = ["Decrypt"]
    assert "Decrypt" not in [s.name for s in enabled_sources(cfg)]
    assert {h["name"]: h["state"] for h in source_health(cfg, db)}["Decrypt"] == "DISABLED"
    for source in NEWS_SOURCES:  # a fallback on another publisher's domain would mislabel provenance
        for url in source.fallback_urls:
            host = httpx.URL(url).host
            assert host.split(".")[-2] == httpx.URL(source.url).host.split(".")[-2], source.name


def test_the_dossier_shown_to_the_model_is_stored(tmp_path):
    from revolut_x_trader.engine.macro_ai import MacroEventEngine

    cfg, db, _ = _setup(tmp_path)
    engine = MacroEventEngine(cfg, db, ollama_client=FakeOllama(payload=_valid_ai_payload()))  # type: ignore[arg-type]
    event = _confirmed_event()
    engine.analyze_and_decide(event, {}, {}, round_trip_cost_pct=0.25)
    dossier = db.get_latest_dossier(event.id)
    assert dossier["event"]["id"] == event.id and "market_context" in dossier and dossier["unavailable"]
