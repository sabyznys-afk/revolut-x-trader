from dataclasses import dataclass, field


@dataclass(frozen=True)
class NewsFeedSource:
    name: str
    url: str
    tier: str  # "official" | "wire" | "crypto_institutional"
    reliability_weight: float
    categories: list[str] = field(default_factory=list)
    fallback_urls: list[str] = field(default_factory=list)


# Official central bank / regulator, top-tier financial wires, and crypto institutional sources
NEWS_SOURCES: list[NewsFeedSource] = [
    # Official central banks & regulators (single official release is self-confirming)
    NewsFeedSource(
        name="Federal Reserve",
        url="https://www.federalreserve.gov/feeds/press_all.xml",
        tier="official",
        reliability_weight=1.0,
        categories=["fed", "rates", "inflation", "macro"],
    ),
    NewsFeedSource(
        name="ECB",
        url="https://www.ecb.europa.eu/rss/press.html",
        tier="official",
        reliability_weight=1.0,
        categories=["ecb", "rates", "inflation", "macro"],
    ),
    NewsFeedSource(
        name="SEC",
        url="https://www.sec.gov/news/pressreleases.rss",
        tier="official",
        reliability_weight=1.0,
        categories=["sec", "regulation", "etf", "crypto"],
    ),
    NewsFeedSource(
        name="CFTC",
        url="https://www.cftc.gov/RSS/RSSGP/rssgp.xml",
        tier="official",
        reliability_weight=0.95,
        categories=["cftc", "regulation", "crypto"],
    ),
    # Major global financial & geopolitical wires
    NewsFeedSource(
        name="CNBC Top News",
        url="https://www.cnbc.com/id/100003114/device/rss/rss.html",
        tier="wire",
        reliability_weight=0.88,
        categories=["macro", "markets", "politics", "rates"],
        fallback_urls=["https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"],
    ),
    NewsFeedSource(
        name="BBC Business",
        url="https://feeds.bbci.co.uk/news/business/rss.xml",
        tier="wire",
        reliability_weight=0.90,
        categories=["macro", "geopolitics", "markets", "economy"],
    ),
    NewsFeedSource(
        name="BBC World",
        url="https://feeds.bbci.co.uk/news/world/rss.xml",
        tier="wire",
        reliability_weight=0.90,
        categories=["geopolitics", "sanctions", "politics"],
    ),
    NewsFeedSource(
        name="Financial Times",
        url="https://www.ft.com/markets?format=rss",
        tier="wire",
        reliability_weight=0.92,
        categories=["markets", "macro", "rates", "institutional"],
    ),
    NewsFeedSource(
        name="Bloomberg Markets",
        url="https://feeds.bloomberg.com/markets/news.rss",
        tier="wire",
        reliability_weight=0.92,
        categories=["markets", "macro", "rates", "etf"],
    ),
    NewsFeedSource(
        name="Reuters (via Google News)",
        url="https://news.google.com/rss/search?q=site:reuters.com+(bitcoin+OR+crypto+OR+federal+reserve+OR+ECB+OR+inflation+OR+sanctions)&hl=en-US&gl=US&ceid=US:en",
        tier="wire",
        reliability_weight=0.92,
        categories=["geopolitics", "sanctions", "macro", "crypto"],
    ),
    NewsFeedSource(
        name="Associated Press (via Google News)",
        url="https://news.google.com/rss/search?q=site:apnews.com+(economy+OR+federal+reserve+OR+sanctions+OR+crypto+OR+bitcoin)&hl=en-US&gl=US&ceid=US:en",
        tier="wire",
        reliability_weight=0.90,
        categories=["geopolitics", "politics", "macro", "crypto"],
        fallback_urls=["https://news.google.com/rss/search?q=%22Associated+Press%22+economy+OR+bitcoin+OR+fed&hl=en-US&gl=US&ceid=US:en"],
    ),
    # Crypto & institutional intelligence
    NewsFeedSource(
        name="CoinDesk",
        url="https://www.coindesk.com/arc/outboundfeeds/rss/",
        tier="crypto_institutional",
        reliability_weight=0.84,
        categories=["crypto", "etf", "institutional", "regulation", "security"],
        fallback_urls=["https://decrypt.co/feed"],
    ),
    NewsFeedSource(
        name="The Block",
        url="https://www.theblock.co/rss.xml",
        tier="crypto_institutional",
        reliability_weight=0.82,
        categories=["crypto", "etf", "institutional", "exchange_incident", "security"],
    ),
    NewsFeedSource(
        name="Cointelegraph",
        url="https://cointelegraph.com/rss",
        tier="crypto_institutional",
        reliability_weight=0.72,
        categories=["crypto", "regulation", "institutional", "security"],
    ),
]
