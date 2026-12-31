import json
import logging
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import NewsEvent, NewsItem, utc_now_iso
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.news.analyzer")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "after",
    "amid", "says", "said", "will", "about", "more", "than", "have", "has", "been",
    "were", "what", "when", "where", "which", "would", "could", "should", "their",
    "new", "news", "report", "reports", "reuters", "associated", "press", "bloomberg",
    "cnbc", "bbc", "financial", "times", "coindesk", "cointelegraph", "theblock",
}

_ASSET_KEYWORDS: dict[str, list[str]] = {
    "BTC": ["bitcoin", "btc", "spot bitcoin", "bitcoin etf", "microstrategy", "strategy inc"],
    "ETH": ["ethereum", "eth", "ether", "eth etf", "vitalik"],
    "SOL": ["solana", "sol", "sol etf"],
    "XRP": ["xrp", "ripple", "rlusd"],
}

_BULLISH_TERMS = {
    "approval", "approved", "inflow", "inflows", "rally", "surge", "adoption", "rate cut",
    "cuts rates", "easing", "dovish", "settlement", "clarity", "institutional", "buy",
    "accumulation", "record high", "partnership", "launch", "stimulus", "cooling inflation",
}
_BEARISH_TERMS = {
    "hack", "hacked", "breach", "exploit", "insolvent", "bankruptcy", "lawsuit", "sues",
    "enforcement", "ban", "banned", "sanction", "sanctions", "war", "missile", "strike",
    "escalation", "rate hike", "hawkish", "hot inflation", "outflow", "outflows", "crash",
    "plunge", "halt", "halted", "investigation", "subpoena", "tariff", "tariffs", "default",
}
_HIGH_IMPACT_TERMS = {
    "federal reserve", "fomc", "interest rate", "rate cut", "rate hike", "ecb", "cpi",
    "inflation", "sec ", "cftc", "etf", "hack", "exploit", "bankruptcy", "sanction",
    "war", "missile", "tariff", "emergency", "blackrock", "fidelity",
}


def _extract_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS}


def _detect_assets(text: str) -> list[str]:
    low = (text or "").lower()
    assets: list[str] = []
    for asset, kws in _ASSET_KEYWORDS.items():
        if any(kw in low for kw in kws):
            assets.append(asset)
    # Macro / Fed / ECB / broad crypto affects all major pairs
    macro_triggers = (
        "federal reserve", "fomc", "ecb", "inflation", "cpi", "interest rate",
        "tariff", "sanction", "crypto", "stablecoin", "sec ", "cftc", "etf",
    )
    if not assets and any(t in low for t in macro_triggers):
        assets = ["BTC", "ETH", "SOL", "XRP"]
    return assets or ["BTC"]


def _detect_categories(text: str, base_categories: list[str]) -> list[str]:
    low = (text or "").lower()
    cats = set(base_categories)
    checks = {
        "geopolitics": ["war", "missile", "strike", "conflict", "nato", "china", "russia", "ukraine", "iran", "israel"],
        "sanctions": ["sanction", "embargo", "ofac"],
        "rates": ["rate cut", "rate hike", "interest rate", "fomc", "powell", "lagarde"],
        "inflation": ["inflation", "cpi", "pce", "ppi"],
        "etf": ["etf", "inflow", "outflow", "blackrock", "fidelity"],
        "regulation": ["sec", "cftc", "lawsuit", "mica", "regulation", "bill", "ban"],
        "security": ["hack", "breach", "exploit", "drain", "phishing"],
        "exchange_incident": ["outage", "halt", "withdrawal", "insolvent", "bankruptcy"],
        "institutional": ["institutional", "treasury", "jpmorgan", "goldman", "citibank", "custody"],
    }
    for cat, kws in checks.items():
        if any(k in low for k in kws):
            cats.add(cat)
    return sorted(cats)


def _deterministic_sentiment_and_impact(text: str, confirmed: bool, highest_tier: str) -> tuple[str, str, float, float]:
    low = (text or "").lower()
    bull_hits = sum(1 for t in _BULLISH_TERMS if t in low)
    bear_hits = sum(1 for t in _BEARISH_TERMS if t in low)
    high_hits = sum(1 for t in _HIGH_IMPACT_TERMS if t in low)

    raw_score = (bull_hits - bear_hits) * 0.25
    score = max(-1.0, min(1.0, raw_score))
    if bull_hits > 0 and bear_hits > 0 and abs(bull_hits - bear_hits) <= 1:
        sentiment = "MIXED"
    elif score > 0.15:
        sentiment = "BULLISH"
    elif score < -0.15:
        sentiment = "BEARISH"
    else:
        sentiment = "NEUTRAL"

    if high_hits >= 2 or (high_hits >= 1 and highest_tier == "official"):
        impact = "HIGH"
    elif high_hits >= 1 or bull_hits + bear_hits >= 2:
        impact = "MEDIUM"
    else:
        impact = "LOW"

    base_conf = 0.85 if highest_tier == "official" else (0.72 if confirmed else 0.35)
    conf = min(0.95, base_conf + (0.08 if high_hits > 0 else 0.0))
    return sentiment, impact, round(score, 3), round(conf, 3)


def _parse_iso(ts: str) -> datetime:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def cluster_news_items(items: list[NewsItem], window_hours: int = 12) -> list[list[NewsItem]]:
    """Cluster similar stories across independent sources using token Jaccard overlap."""
    sorted_items = sorted(items, key=lambda x: x.published_at, reverse=True)
    clusters: list[tuple[set[str], datetime, list[NewsItem]]] = []

    for item in sorted_items:
        tokens = _extract_tokens(item.title)
        ts = _parse_iso(item.published_at)
        matched = False
        for c_tokens, c_ts, c_items in clusters:
            if abs((c_ts - ts).total_seconds()) > window_hours * 3600:
                continue
            if not tokens or not c_tokens:
                continue
            jaccard = len(tokens & c_tokens) / max(1, len(tokens | c_tokens))
            overlap = len(tokens & c_tokens)
            if jaccard >= 0.34 or overlap >= 4:
                c_items.append(item)
                c_tokens |= tokens
                matched = True
                break
        if not matched:
            clusters.append((tokens, ts, [item]))
    return [c[2] for c in clusters]


class OllamaClient:
    """Optional zero-cloud-credit local Ollama client (qwen2.5:1.5b triage, gemma4:12b deep reasoning)."""

    def __init__(self, base_url: str, timeout_seconds: int = 25):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._available: Optional[bool] = None

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            with httpx.Client(timeout=2.0) as client:
                r = client.get(f"{self.base_url}/api/tags")
                self._available = r.status_code == 200
        except Exception:
            self._available = False
        return self._available

    def generate_json(self, model: str, prompt: str) -> Optional[dict[str, Any]]:
        if not self.is_available():
            return None
        try:
            with httpx.Client(timeout=float(self.timeout_seconds)) as client:
                r = client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "format": "json",
                        "options": {"temperature": 0.1},
                    },
                )
            if r.status_code != 200:
                return None
            raw_text = r.json().get("response", "").strip()
            return json.loads(raw_text)
        except Exception as exc:
            logger.debug("Ollama call failed (%s): %s", model, exc)
            return None


class NewsAnalyzer:
    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db
        self.ollama = OllamaClient(config.ai.base_url, config.ai.request_timeout_seconds) if config.ai.enabled else None

    def _should_use_deep_model(self, impact: str, confirmed: bool) -> bool:
        if not confirmed or not self.ollama or not self.config.ai.enabled:
            return False
        order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
        return order.get(impact, 0) >= order.get(self.config.ai.min_impact_for_deep_analysis, 1)

    def _analyze_with_ollama(self, event: NewsEvent) -> Optional[dict[str, Any]]:
        if not self.ollama or not self.ollama.is_available():
            return None
        model = (
            self.config.ai.reasoning_model
            if self._should_use_deep_model(event.expected_impact, event.confirmed)
            else self.config.ai.triage_model
        )
        prompt = (
            "Analyze this verified financial/crypto news event and respond strictly in JSON with keys: "
            "sentiment (BULLISH|BEARISH|NEUTRAL|MIXED), expected_impact (LOW|MEDIUM|HIGH), "
            "impact_score (float -1.0 to 1.0), confidence (float 0.0 to 1.0), "
            "affected_assets (subset of BTC,ETH,SOL,XRP), opportunity_summary (max 25 words).\n"
            f"Headline: {event.headline}\n"
            f"Summary: {event.what_happened}\n"
            f"Sources ({len(event.corroborating_sources)}): {', '.join(event.corroborating_sources)}\n"
            f"Confirmed: {event.confirmed}"
        )
        parsed = self.ollama.generate_json(model, prompt)
        if parsed:
            self.db.increment_state_int("ai_calls_local", 1)
            parsed["_model"] = model
        return parsed

    def analyze_items(
        self,
        items: list[NewsItem],
        recent_returns_pct: Optional[dict[str, float]] = None,
        use_ai: bool = True,
    ) -> list[NewsEvent]:
        clusters = cluster_news_items(items, window_hours=self.config.news.cluster_window_hours)
        existing_keys = {ev.cluster_key: ev for ev in self.db.list_news_events(limit=200)}
        events: list[NewsEvent] = []

        for cluster in clusters:
            primary = max(cluster, key=lambda x: x.reliability_weight)
            distinct_sources = sorted({i.source_name for i in cluster})
            urls = sorted({i.url for i in cluster})
            tiers = {i.source_tier for i in cluster}
            highest_tier = (
                "official"
                if "official" in tiers
                else ("wire" if "wire" in tiers else "crypto_institutional")
            )

            # Confirmation gate: official release OR >= N independent corroborating sources
            confirmed = (
                highest_tier == "official"
                or len(distinct_sources) >= self.config.news.min_corroborating_sources
            )

            combined_text = " ".join(f"{i.title} {i.summary}" for i in cluster)
            tokens = sorted(_extract_tokens(primary.title))[:6]
            cluster_key = "-".join(tokens) if tokens else primary.fingerprint[:16]

            # Reuse cached analysis when already stored with same source count (credit optimization)
            prev = existing_keys.get(cluster_key)
            if prev and len(prev.corroborating_sources) == len(distinct_sources) and prev.confirmed == confirmed:
                self.db.increment_state_int("ai_calls_skipped_cache", 1)
                events.append(prev)
                continue

            base_cats: list[str] = []
            for i in cluster:
                base_cats.extend(i.categories)
            categories = _detect_categories(combined_text, base_cats)
            affected_assets = _detect_assets(combined_text)
            sentiment, impact, score, conf = _deterministic_sentiment_and_impact(
                combined_text, confirmed, highest_tier
            )

            # Check if market already reacted significantly to avoid chasing stale moves
            already_reacted = False
            reaction_note = "No large post-event move detected yet."
            if recent_returns_pct:
                max_move = max(abs(recent_returns_pct.get(f"{a}-USD", 0.0)) for a in affected_assets)
                if max_move >= 3.5:
                    already_reacted = True
                    reaction_note = f"Affected asset already moved {max_move:.2f}% recently; risk of chasing."

            event = NewsEvent(
                cluster_key=cluster_key,
                headline=primary.title,
                what_happened=primary.summary or primary.title,
                occurred_at=min(i.published_at for i in cluster),
                detected_at=utc_now_iso(),
                confirmed=confirmed,
                corroborating_sources=distinct_sources,
                source_urls=urls[:6],
                highest_tier=highest_tier,  # type: ignore[arg-type]
                categories=categories,
                affected_assets=affected_assets,
                sentiment=sentiment,  # type: ignore[arg-type]
                expected_impact=impact,  # type: ignore[arg-type]
                impact_score=score,
                confidence=conf,
                already_reacted=already_reacted,
                reaction_note=reaction_note,
                opportunity_summary=(
                    f"{sentiment.title()} bias on {', '.join(affected_assets)} — requires technical confirmation."
                    if confirmed
                    else "Unverified single-source report; excluded from trade triggers."
                ),
                ai_model_used="deterministic",
            )

            # Only invoke local AI on confirmed MEDIUM/HIGH events (credit & latency optimization)
            if use_ai and confirmed and impact in ("MEDIUM", "HIGH"):
                ai_res = self._analyze_with_ollama(event)
                if ai_res:
                    if ai_res.get("sentiment") in ("BULLISH", "BEARISH", "NEUTRAL", "MIXED"):
                        event.sentiment = ai_res["sentiment"]
                    if ai_res.get("expected_impact") in ("LOW", "MEDIUM", "HIGH"):
                        event.expected_impact = ai_res["expected_impact"]
                    try:
                        event.impact_score = max(-1.0, min(1.0, float(ai_res.get("impact_score", event.impact_score))))
                        event.confidence = max(0.0, min(1.0, float(ai_res.get("confidence", event.confidence))))
                    except (TypeError, ValueError):
                        pass
                    if isinstance(ai_res.get("affected_assets"), list):
                        filtered = [a.upper() for a in ai_res["affected_assets"] if a.upper() in _ASSET_KEYWORDS]
                        if filtered:
                            event.affected_assets = filtered
                    if ai_res.get("opportunity_summary"):
                        event.opportunity_summary = str(ai_res["opportunity_summary"])[:220]
                    event.ai_model_used = str(ai_res.get("_model", "ollama"))

            self.db.upsert_news_event(event)
            events.append(event)

        events.sort(key=lambda e: (int(e.confirmed), abs(e.impact_score), e.confidence), reverse=True)
        return events
