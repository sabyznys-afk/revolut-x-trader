from revolut_x_trader.config import load_config
from revolut_x_trader.models import NewsItem
from revolut_x_trader.news.analyzer import NewsAnalyzer
from revolut_x_trader.news.collector import parse_feed_xml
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


def test_corroboration_gate_and_official_autoconfirm(tmp_path):
    cfg = load_config()
    cfg.storage.database_path = str(tmp_path / "news.db")
    cfg.ai.enabled = False
    db = Database(cfg.resolve_path(cfg.storage.database_path))
    analyzer = NewsAnalyzer(cfg, db)

    items = [
        # Single unverified crypto rumor -> MUST remain confirmed=False
        NewsItem(
            fingerprint="fp1",
            source_name="CoinDesk",
            source_tier="crypto_institutional",
            reliability_weight=0.8,
            title="Rumor claims mysterious whale bought Solana tokens overnight",
            url="https://coindesk.com/1",
            published_at="2026-12-31T18:00:00+00:00",
        ),
        # Official Fed press release -> MUST auto-confirm
        NewsItem(
            fingerprint="fp2",
            source_name="Federal Reserve",
            source_tier="official",
            reliability_weight=1.0,
            title="Federal Reserve approves rate cut easing policy for inflation outlook",
            url="https://federalreserve.gov/1",
            published_at="2026-12-31T18:10:00+00:00",
        ),
        # Two independent wires reporting same story -> MUST confirm
        NewsItem(
            fingerprint="fp3",
            source_name="CNBC Top News",
            source_tier="wire",
            reliability_weight=0.9,
            title="Bitcoin ETF sees record institutional inflows after SEC approval",
            url="https://cnbc.com/1",
            published_at="2026-12-31T18:20:00+00:00",
        ),
        NewsItem(
            fingerprint="fp4",
            source_name="BBC Business",
            source_tier="wire",
            reliability_weight=0.9,
            title="Bitcoin ETF record institutional inflows follow SEC approval decision",
            url="https://bbc.co.uk/1",
            published_at="2026-12-31T18:25:00+00:00",
        ),
    ]

    events = analyzer.analyze_items(items, recent_returns_pct={"BTC-USD": 0.8}, use_ai=False)
    by_headline = {e.headline: e for e in events}

    unverified = next(e for h, e in by_headline.items() if "whale" in h.lower())
    assert not unverified.confirmed

    fed = next(e for h, e in by_headline.items() if "Federal Reserve" in h)
    assert fed.confirmed
    assert fed.highest_tier == "official"
    assert fed.expected_impact == "HIGH"

    etf = next(e for h, e in by_headline.items() if "ETF" in h)
    assert etf.confirmed
    assert len(etf.corroborating_sources) == 2
    assert "BTC" in etf.affected_assets
