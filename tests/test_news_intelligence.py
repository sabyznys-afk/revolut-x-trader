from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from revolut_x_trader.config import load_config
from revolut_x_trader.models import Candle, NewsItem
from revolut_x_trader.news.analyzer import (
    NewsAnalyzer,
    OllamaClient,
    count_independent_origins,
    evaluate_market_reaction,
)
from revolut_x_trader.news.collector import (
    NewsCollector,
    compute_backoff_seconds,
    parse_feed_xml,
    parse_retry_after_seconds,
)
from revolut_x_trader.news.sources import NewsFeedSource
from revolut_x_trader.storage.db import Database


def test_rss_parsing():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Fed</title>
    <item>
      <title>Federal Reserve cuts interest rates by 25 bps</title>
      <link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261231a.htm</link>
      <description>FOMC lowers target range amid cooling inflation.</description>
      <pubDate>Thu, 31 Dec 2026 19:00:00 GMT</pubDate>
    </item>
    </channel></rss>"""
    src = NewsFeedSource("Federal Reserve", "https://federalreserve.gov/rss", "official", 1.0, ["fed", "rates"])
    items = parse_feed_xml(xml, src)
    assert len(items) == 1
    assert "cuts interest rates" in items[0].title
    assert items[0].source_tier == "official"


def test_http_429_retry_after_and_cooldown(tmp_path):
    assert parse_retry_after_seconds("120", 60.0) == 120.0
    assert compute_backoff_seconds(2, retry_after="90") >= 90.0

    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "n429.db")
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    src = NewsFeedSource("CoinDesk", "https://example.com/rss", "crypto_institutional", 0.8)
    collector = NewsCollector(cfg, db, sources=[src])

    # Simulate 429 cooldown persisted in DB
    future = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    db.upsert_news_source_health("CoinDesk", 2, "http_429", "http_429", cooldown_until=future)
    items, status = collector.collect_all()
    assert items == []
    assert "cooldown_until" in status["CoinDesk"]


def test_syndicated_wire_counts_as_one_independent_origin(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "synd.db")
    cfg.ai.enabled = False
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    analyzer = NewsAnalyzer(cfg, db)

    # Two outlets BOTH citing Reuters -> only 1 independent origin -> NOT confirmed!
    reprints = [
        NewsItem(
            fingerprint="r1",
            source_name="CNBC Top News",
            source_tier="wire",
            reliability_weight=0.88,
            title="Major bank explores crypto custody services - Reuters",
            summary="Reuters reports bank executives are reviewing custody rules.",
            url="https://cnbc.com/r1",
            origin_attribution="reuters",
            published_at="2026-12-31T18:00:00+00:00",
        ),
        NewsItem(
            fingerprint="r2",
            source_name="BBC Business",
            source_tier="wire",
            reliability_weight=0.9,
            title="Major bank explores crypto custody services according to Reuters",
            summary="Via Reuters: bank executives reviewing custody rules.",
            url="https://bbc.co.uk/r2",
            origin_attribution="reuters",
            published_at="2026-12-31T18:05:00+00:00",
        ),
    ]
    origins = count_independent_origins(reprints)
    assert origins == ["reuters"]
    events = analyzer.analyze_items(reprints, use_ai=False)
    assert events[0].confirmed is False


def test_corroboration_gate_and_official_autoconfirm(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "news.db")
    cfg.ai.enabled = False
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    analyzer = NewsAnalyzer(cfg, db)

    items = [
        NewsItem(
            fingerprint="fp1",
            source_name="CoinDesk",
            source_tier="crypto_institutional",
            reliability_weight=0.8,
            title="Rumor claims mysterious whale bought Solana tokens overnight",
            url="https://coindesk.com/1",
            origin_attribution="coindesk",
            published_at="2026-12-31T18:00:00+00:00",
        ),
        NewsItem(
            fingerprint="fp2",
            source_name="Federal Reserve",
            source_tier="official",
            reliability_weight=1.0,
            title="Federal Reserve approves rate cut easing policy for inflation outlook",
            url="https://federalreserve.gov/1",
            origin_attribution="federal reserve",
            published_at="2026-12-31T18:10:00+00:00",
        ),
        NewsItem(
            fingerprint="fp3",
            source_name="CNBC Top News",
            source_tier="wire",
            reliability_weight=0.9,
            title="Bitcoin ETF sees record institutional inflows after SEC approval",
            summary="CNBC sources confirm strong asset manager demand today.",
            url="https://cnbc.com/1",
            origin_attribution="cnbc",
            published_at="2026-12-31T18:20:00+00:00",
        ),
        NewsItem(
            fingerprint="fp4",
            source_name="BBC Business",
            source_tier="wire",
            reliability_weight=0.9,
            title="Spot Bitcoin ETF posts record inflows following regulatory approval",
            summary="BBC correspondent reports pension allocations expanding steadily.",
            url="https://bbc.co.uk/1",
            origin_attribution="bbc",
            published_at="2026-12-31T18:25:00+00:00",
        ),
    ]

    events = analyzer.analyze_items(items, recent_returns_pct={"BTC-USD": 0.8}, use_ai=False)
    by_headline = {e.headline: e for e in events}
    assert not next(e for h, e in by_headline.items() if "whale" in h.lower()).confirmed
    assert next(e for h, e in by_headline.items() if "Federal Reserve" in h).confirmed
    etf = next(e for h, e in by_headline.items() if "ETF" in h)
    assert etf.confirmed and len(etf.independent_origins) == 2


def test_atr_relative_market_reaction():
    candles = []
    base = 50000.0
    for i in range(25):
        px = base + (i * 10.0) if i < 20 else base + 200.0 + (i - 19) * 400.0
        candles.append(Candle(pair="BTC-USD", timestamp=1700000000 + i * 3600, open=px - 40, high=px + 60, low=px - 60, close=px, volume=100.0))
    pub_iso = datetime.fromtimestamp(1700000000 + 20 * 3600, tz=timezone.utc).isoformat()
    reacted, ratio, _ = evaluate_market_reaction(["BTC"], pub_iso, {"BTC-USD": candles}, None, atr_multiplier=1.5)
    assert reacted is True and ratio is not None and ratio >= 1.5


def test_ollama_recovers_after_failure_ttl():
    client = OllamaClient("http://127.0.0.1:11434", failure_ttl_seconds=0, success_ttl_seconds=300)
    mock_fail = MagicMock()
    mock_fail.status_code = 503
    mock_ok = MagicMock()
    mock_ok.status_code = 200
    mock_ok.json.return_value = {"models": [{"name": "qwen2.5:1.5b"}, {"name": "gemma4:12b"}]}

    with patch("httpx.Client.get", side_effect=[mock_fail, mock_ok]):
        assert client.is_available() is False
        assert client.is_available() is True
        assert client.has_model("gemma4:12b") is True
