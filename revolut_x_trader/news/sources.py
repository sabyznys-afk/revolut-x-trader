from dataclasses import dataclass, field


@dataclass(frozen=True)
class NewsFeedSource:
    name: str
    url: str
    tier: str  # "official" | "wire" | "crypto_institutional"
    reliability_weight: float
    categories: list[str] = field(default_factory=list)
    fallback_urls: list[str] = field(default_factory=list)
    feed_format: str = "rss"  # "rss" | "worldbank_json"
    data_only: bool = False  # market data published as a feed: never an "event"


# All endpoints validated live (HTTP 200) on 2026-12-31.
# Official central banks, statistical agencies, regulators & multilateral institutions
# are self-confirming; wires and crypto outlets require >= 2 independent origins.
NEWS_SOURCES: list[NewsFeedSource] = [
    # --- Central banks & monetary policy ---
    NewsFeedSource(
        name="Federal Reserve",
        url="https://www.federalreserve.gov/feeds/press_all.xml",
        tier="official",
        reliability_weight=1.0,
        categories=["fed", "rates", "inflation", "macro", "liquidity"],
    ),
    NewsFeedSource(
        name="ECB",
        url="https://www.ecb.europa.eu/rss/press.html",
        tier="official",
        reliability_weight=1.0,
        categories=["ecb", "rates", "inflation", "macro", "liquidity"],
    ),
    NewsFeedSource(
        name="ECB FX Reference",
        url="https://www.ecb.europa.eu/rss/fxref-usd.html",
        tier="official",
        reliability_weight=0.95,
        categories=["fx", "usd", "macro"],
        data_only=True,
    ),
    NewsFeedSource(
        name="Bank of England",
        url="https://www.bankofengland.co.uk/rss/news",
        tier="official",
        reliability_weight=0.98,
        categories=["boe", "rates", "inflation", "macro", "banking_stress"],
    ),
    NewsFeedSource(
        name="Bank of Japan",
        url="https://www.boj.or.jp/en/rss/whatsnew.xml",
        tier="official",
        reliability_weight=0.98,
        categories=["boj", "rates", "fx", "liquidity", "macro"],
    ),
    NewsFeedSource(
        name="BIS Press Releases",
        url="https://www.bis.org/doclist/all_pressrels.rss",
        tier="official",
        reliability_weight=0.97,
        categories=["bis", "banking_stress", "systemic_risk", "macro", "regulation"],
    ),
    NewsFeedSource(
        name="BIS Central Bank Speeches",
        url="https://www.bis.org/doclist/cbspeeches.rss",
        tier="official",
        reliability_weight=0.93,
        categories=["bis", "rates", "liquidity", "macro"],
    ),
    # --- Statistical agencies & fiscal / multilateral bodies ---
    NewsFeedSource(
        name="US BLS Latest",
        url="https://www.bls.gov/feed/bls_latest.rss",
        tier="official",
        reliability_weight=1.0,
        categories=["macro", "employment", "inflation", "cpi"],
    ),
    NewsFeedSource(
        name="US BLS CPI",
        url="https://www.bls.gov/feed/cpi.rss",
        tier="official",
        reliability_weight=1.0,
        categories=["macro", "inflation", "cpi"],
    ),
    NewsFeedSource(
        name="US BLS Employment",
        url="https://www.bls.gov/feed/empsit.rss",
        tier="official",
        reliability_weight=1.0,
        categories=["macro", "employment", "recession"],
    ),
    NewsFeedSource(
        name="US BEA",
        url="https://apps.bea.gov/rss/rss.xml",
        tier="official",
        reliability_weight=1.0,
        categories=["macro", "gdp", "inflation", "pce"],
    ),
    NewsFeedSource(
        name="European Commission Press",
        url="https://ec.europa.eu/commission/presscorner/api/rss?language=en",
        tier="official",
        reliability_weight=0.96,
        categories=["geopolitics", "sanctions", "regulation", "fiscal", "macro"],
    ),
    NewsFeedSource(
        name="World Bank News API",
        url="https://search.worldbank.org/api/v2/news?format=json&rows=10",
        tier="official",
        reliability_weight=0.94,
        categories=["macro", "geopolitics", "debt", "recession"],
        feed_format="worldbank_json",
    ),
    # --- Financial & crypto regulators ---
    NewsFeedSource(
        name="SEC",
        url="https://www.sec.gov/news/pressreleases.rss",
        tier="official",
        reliability_weight=1.0,
        categories=["sec", "regulation", "etf", "crypto", "legal"],
    ),
    NewsFeedSource(
        name="CFTC",
        url="https://www.cftc.gov/RSS/RSSGP/rssgp.xml",
        tier="official",
        reliability_weight=0.95,
        categories=["cftc", "regulation", "crypto", "legal"],
    ),
    # --- Major global financial & geopolitical wires ---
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
        categories=["geopolitics", "sanctions", "politics", "energy"],
    ),
    NewsFeedSource(
        name="Financial Times",
        url="https://www.ft.com/markets?format=rss",
        tier="wire",
        reliability_weight=0.92,
        categories=["markets", "macro", "rates", "institutional", "yields"],
    ),
    NewsFeedSource(
        name="Bloomberg Markets",
        url="https://feeds.bloomberg.com/markets/news.rss",
        tier="wire",
        reliability_weight=0.92,
        categories=["markets", "macro", "rates", "etf", "yields"],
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
    # --- Crypto protocol, institutional & security incident sources ---
    NewsFeedSource(
        name="Ethereum Foundation Blog",
        url="https://blog.ethereum.org/feed.xml",
        tier="official",
        reliability_weight=0.95,
        categories=["crypto", "ethereum", "protocol_upgrade"],
    ),
    NewsFeedSource(
        name="Rekt News",
        url="https://rekt.news/rss/feed.xml",
        tier="crypto_institutional",
        reliability_weight=0.80,
        categories=["crypto", "security", "exchange_incident"],
    ),
    NewsFeedSource(
        name="CoinDesk",
        url="https://www.coindesk.com/arc/outboundfeeds/rss/",
        tier="crypto_institutional",
        reliability_weight=0.84,
        categories=["crypto", "etf", "institutional", "regulation", "security"],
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
    NewsFeedSource(
        name="Decrypt",
        url="https://decrypt.co/feed",
        tier="crypto_institutional",
        reliability_weight=0.74,
        categories=["crypto", "regulation", "institutional", "security"],
    ),
    NewsFeedSource(
        name="Eurostat",
        url="https://ec.europa.eu/eurostat/en/search?p_p_id=estatsearchportlet_WAR_estatsearchportlet&p_p_lifecycle=2&p_p_resource_id=atom&_estatsearchportlet_WAR_estatsearchportlet_collection=CAT_PREREL",
        tier="official",
        reliability_weight=0.97,
        categories=["macro", "inflation", "employment", "gdp", "euro"],
    ),
    # Treasury and IMF publish no usable feed; an aggregator needs corroboration like any wire.
    NewsFeedSource(
        name="US Treasury and IMF (via Google News)",
        url="https://news.google.com/rss/search?q=site:home.treasury.gov+OR+site:imf.org&hl=en-US&gl=US&ceid=US:en",
        tier="wire",
        reliability_weight=0.90,
        categories=["macro", "sanctions", "yields", "economy"],
    ),
]
