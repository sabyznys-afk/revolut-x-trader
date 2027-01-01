import hashlib
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Optional

import httpx

from revolut_x_trader.config import AppConfig
from revolut_x_trader.market.indicators import atr as calc_atr
from revolut_x_trader.models import Candle, NewsEvent, NewsItem, utc_now_iso
from revolut_x_trader.news.sources import NEWS_SOURCES
from revolut_x_trader.research.universe import PROFILES
from revolut_x_trader.storage.db import Database

logger = logging.getLogger("revolut_x_trader.news.analyzer")

_DATA_ONLY_SOURCES = {s.name for s in NEWS_SOURCES if s.data_only}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "after",
    "amid", "says", "said", "will", "about", "more", "than", "have", "has", "been",
    "were", "what", "when", "where", "which", "would", "could", "should", "their",
    "new", "news", "report", "reports", "reuters", "associated", "press", "bloomberg",
    "cnbc", "bbc", "financial", "times", "coindesk", "cointelegraph", "theblock",
    "update", "corrected", "correction",
}

_ASSET_KEYWORDS: dict[str, list[str]] = {
    "BTC": ["bitcoin", "btc", "spot bitcoin", "bitcoin etf", "microstrategy", "strategy inc"],
    "ETH": ["ethereum", "eth", "ether", "eth etf", "vitalik"],
    "SOL": ["solana", "sol", "sol etf"],
    "XRP": ["xrp", "ripple", "rlusd"],
}
for _asset, (_names, _) in PROFILES.items():
    _ASSET_KEYWORDS.setdefault(_asset, list(_names))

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


def _strip_wire_prefix(title: str) -> str:
    return re.sub(
        r"^(update\s*\d*|corrected|correction|revised|retracted|retraction|retract|withdrawn|false report)\s*[-:]?\s*",
        "",
        (title or "").strip(),
        flags=re.IGNORECASE,
    )


@lru_cache(maxsize=512)
def _term_pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9]){re.escape(term.strip())}(?:s|es)?(?![a-z0-9])")


def _has(low: str, term: str) -> bool:
    """Whole-word match, so 'method' is not ETH, 'resolve' is not SOL and 'warning' is not war."""
    return _term_pattern(term).search(low) is not None


def _same_story(a: set[str], b: set[str], correction: bool = False) -> bool:
    """A correction may reword a headline; any other match must be close, because official
    releases share boilerplate ("Federal Reserve Board announces approval of application by ...")."""
    if not a or not b:
        return False
    overlap = len(a & b)
    jaccard = overlap / len(a | b)
    return (overlap >= 4 or jaccard >= 0.34) if correction else jaccard >= 0.7


def _extract_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", _strip_wire_prefix(text).lower())
    return {w for w in words if w not in _STOPWORDS}


def _detect_assets(text: str) -> list[str]:
    low = (text or "").lower()
    assets: list[str] = []
    for asset, kws in _ASSET_KEYWORDS.items():
        if any(_has(low, kw) for kw in kws):
            assets.append(asset)
    macro_triggers = (
        "federal reserve", "fomc", "ecb", "inflation", "cpi", "interest rate",
        "tariff", "sanction", "crypto", "stablecoin", "sec ", "cftc", "etf",
    )
    if not assets and any(_has(low, t) for t in macro_triggers):
        assets = ["BTC", "ETH", "SOL", "XRP"]
    return assets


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
        if any(_has(low, k) for k in kws):
            cats.add(cat)
    return sorted(cats)


def _deterministic_sentiment_and_impact(text: str, confirmed: bool, highest_tier: str) -> tuple[str, str, float, float]:
    low = (text or "").lower()
    bull_hits = sum(1 for t in _BULLISH_TERMS if _has(low, t))
    bear_hits = sum(1 for t in _BEARISH_TERMS if _has(low, t))
    high_hits = sum(1 for t in _HIGH_IMPACT_TERMS if _has(low, t))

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


def count_independent_origins(cluster: list[NewsItem]) -> list[str]:
    """Deduplicate syndicated wire reprints so 2 outlets repeating Reuters count as 1 independent origin."""
    origins: set[str] = set()
    lead_signatures: list[set[str]] = []
    for item in cluster:
        origin = (item.origin_attribution or item.source_name).lower().split("(")[0].strip()
        if origin in ("reuters", "ap", "bloomberg", "afp", "newswire"):
            origins.add(origin)
            continue
        # Detect near-identical syndicated lead copy across different publishers
        toks = _extract_tokens(f"{item.title} {item.summary[:120]}")
        is_syndicated_copy = False
        for prev in lead_signatures:
            if toks and prev:
                j = len(toks & prev) / max(1, len(toks | prev))
                if j >= 0.80:
                    is_syndicated_copy = True
                    break
        if not is_syndicated_copy:
            origins.add(origin)
            if toks:
                lead_signatures.append(toks)
    return sorted(origins)


def cluster_news_items(items: list[NewsItem], window_hours: int = 12) -> list[list[NewsItem]]:
    """Cluster similar stories across sources using normalized title token overlap."""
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
            if jaccard >= 0.34 or (overlap >= 4 and jaccard >= 0.2):
                c_items.append(item)
                c_tokens |= tokens
                matched = True
                break
        if not matched:
            clusters.append((tokens, ts, [item]))
    return [c[2] for c in clusters]


def evaluate_market_reaction(
    affected_assets: list[str],
    published_at_iso: str,
    candles_by_pair: Optional[dict[str, list[Candle]]],
    recent_returns_pct: Optional[dict[str, float]],
    atr_multiplier: float = 1.5,
) -> tuple[bool, Optional[float], str]:
    """ATR-relative market reaction evaluation (replaces fixed 3.5% heuristic)."""
    if not affected_assets:
        return False, None, "No tradable asset identified for this event."
    if candles_by_pair:
        pub_ts = int(_parse_iso(published_at_iso).timestamp())
        max_atr_ratio = 0.0
        best_note = "No elevated volatility-adjusted post-event move detected."
        for asset in affected_assets:
            pair = f"{asset}-EUR" if candles_by_pair.get(f"{asset}-EUR") else f"{asset}-USD"
            cs = candles_by_pair.get(pair) or []
            if len(cs) < 16:
                continue
            atr_val = calc_atr(cs, 14)
            if not atr_val or atr_val <= 0:
                continue
            pre_cs = [c for c in cs if c.timestamp <= pub_ts]
            post_cs = [c for c in cs if c.timestamp >= pub_ts]
            if post_cs and pre_cs:
                pre_ref = pre_cs[-1].close
                post_move = abs(post_cs[-1].close - pre_ref)
                pre_move = abs(pre_cs[-1].close - pre_cs[max(0, len(pre_cs) - 4)].close)
                ratio = post_move / atr_val
                if ratio > max_atr_ratio:
                    max_atr_ratio = ratio
                    best_note = (
                        f"{pair} moved {ratio:.2f}x ATR after publication "
                        f"(pre-move {pre_move / atr_val:.2f}x ATR, threshold {atr_multiplier:.2f}x)."
                    )
            else:
                # Fallback to last 3-bar swing if event timestamp falls outside candle window
                recent_move = abs(cs[-1].close - cs[-4].close)
                ratio = recent_move / atr_val
                if ratio > max_atr_ratio:
                    max_atr_ratio = ratio
                    best_note = f"{pair} recent 3-bar move is {ratio:.2f}x ATR (threshold {atr_multiplier:.2f}x)."
        if max_atr_ratio > 0:
            return (max_atr_ratio >= atr_multiplier, round(max_atr_ratio, 3), best_note)

    # Fallback when candle history is unavailable
    if recent_returns_pct:
        max_move = max(abs(recent_returns_pct.get(f"{a}-EUR", recent_returns_pct.get(f"{a}-USD", 0.0))) for a in affected_assets)
        if max_move >= 3.5:
            return True, None, f"Affected asset moved {max_move:.2f}% recently (no candles for ATR)."
    return False, None, "No large post-event move detected yet."


class OllamaClient:
    """Resilient local Ollama client with availability TTL, model inventory check & bounded retry."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: int = 25,
        success_ttl_seconds: int = 300,
        failure_ttl_seconds: int = 60,
        num_ctx: Optional[int] = None,
    ):
        self.num_ctx = num_ctx
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.success_ttl_seconds = success_ttl_seconds
        self.failure_ttl_seconds = failure_ttl_seconds
        self._last_check_ts: float = 0.0
        self._available: bool = False
        self._models: set[str] = set()

    def _refresh_status(self) -> None:
        now = time.monotonic()
        ttl = self.success_ttl_seconds if self._available else self.failure_ttl_seconds
        if self._last_check_ts > 0 and (now - self._last_check_ts) < ttl:
            return
        self._last_check_ts = now
        try:
            with httpx.Client(timeout=2.5) as client:
                r = client.get(f"{self.base_url}/api/tags")
            if r.status_code == 200:
                data = r.json()
                self._models = {str(m.get("name", "")) for m in data.get("models", []) if m.get("name")}
                self._available = True
            else:
                self._available = False
                self._models = set()
        except Exception as exc:
            logger.debug("Ollama health check failed: %s", exc)
            self._available = False
            self._models = set()

    def is_available(self) -> bool:
        self._refresh_status()
        return self._available

    def has_model(self, model_name: str) -> bool:
        self._refresh_status()
        if not self._available:
            return False
        if not self._models:
            return True
        return any(m == model_name or m.startswith(model_name + ":") for m in self._models)

    def generate_json(
        self, model: str, prompt: str, max_retries: int = 1, schema: Optional[dict[str, Any]] = None
    ) -> Optional[dict[str, Any]]:
        if not self.is_available() or not self.has_model(model):
            return None
        for attempt in range(max_retries + 1):
            try:
                with httpx.Client(timeout=float(self.timeout_seconds)) as client:
                    r = client.post(
                        f"{self.base_url}/api/generate",
                        json={
                            "model": model,
                            "prompt": prompt,
                            "stream": False,
                            "format": schema or "json",
                            "think": False,
                            "options": {"temperature": 0.1, **({"num_ctx": self.num_ctx} if self.num_ctx else {})},
                        },
                    )
                if r.status_code == 200:
                    raw_text = r.json().get("response", "").strip()
                    return json.loads(raw_text)
                logger.warning("Ollama HTTP %s for model=%s (attempt %d)", r.status_code, model, attempt + 1)
            except Exception as exc:
                logger.warning("Ollama call error for model=%s (attempt %d): %s", model, attempt + 1, exc)
                if attempt < max_retries:
                    time.sleep(0.5)
                else:
                    # Short-circuit future calls until failure_ttl expires
                    self._available = False
                    self._last_check_ts = time.monotonic()
        return None


class NewsAnalyzer:
    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db
        self.ollama = OllamaClient(config.ai.base_url, config.ai.request_timeout_seconds) if config.ai.enabled else None

    def _analyze_with_ollama(self, event: NewsEvent) -> Optional[dict[str, Any]]:
        if not self.ollama:
            return None
        # Triage only: the reasoning model is reserved for the investment committee.
        model = self.config.ai.triage_model
        # Persistent cache avoids repeat LLM calls across restarts on unchanged news
        cache_basis = f"{model}|{event.headline}|{event.what_happened}|{len(event.independent_origins)}|{event.confirmed}"
        cache_key = hashlib.sha256(cache_basis.encode("utf-8")).hexdigest()[:28]
        cached = self.db.get_ai_cache(cache_key)
        if cached:
            self.db.increment_state_int("ai_calls_skipped_cache", 1)
            res = dict(cached["response"])
            res["_model"] = cached["model"]
            return res

        if not self.ollama.is_available():
            self.db.set_state("ollama_status", "UNAVAILABLE")
            return None
        self.db.set_state("ollama_status", "AVAILABLE")

        prompt = (
            "Analyze this verified financial/crypto news event and respond strictly in JSON with keys: "
            "sentiment (BULLISH|BEARISH|NEUTRAL|MIXED), expected_impact (LOW|MEDIUM|HIGH), "
            "impact_score (float -1.0 to 1.0), confidence (float 0.0 to 1.0), "
            "affected_assets (subset of BTC,ETH,SOL,XRP), opportunity_summary (max 25 words).\n"
            f"Headline: {event.headline}\n"
            f"Summary: {event.what_happened}\n"
            f"Independent origins ({len(event.independent_origins)}): {', '.join(event.independent_origins)}\n"
            f"Confirmed: {event.confirmed}"
        )
        parsed = self.ollama.generate_json(model, prompt)
        if parsed:
            self.db.increment_state_int("ai_calls_local", 1)
            self.db.set_ai_cache(cache_key, model, parsed)
            self.db.log_event("ai_analysis", f"Analyzed event with {model}", payload={"headline": event.headline[:120], "model": model, "sentiment": parsed.get("sentiment")})
            parsed["_model"] = model
        return parsed

    def analyze_items(
        self,
        items: list[NewsItem],
        recent_returns_pct: Optional[dict[str, float]] = None,
        candles_by_pair: Optional[dict[str, list[Candle]]] = None,
        use_ai: bool = True,
    ) -> list[NewsEvent]:
        items = [i for i in items if i.source_name not in _DATA_ONLY_SOURCES]
        clusters = cluster_news_items(items, window_hours=self.config.news.cluster_window_hours)
        since = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        recent = self.db.list_recent_news_events(since, limit=1000)
        existing_keys = {ev.cluster_key: ev for ev in recent}
        events: list[NewsEvent] = []
        skipped_cache = 0

        for cluster in clusters:
            # Prefer non-correction original or highest-reliability source; record corrections
            primary = max(cluster, key=lambda x: (x.reliability_weight, int(not x.is_correction)))
            distinct_sources = sorted({i.source_name for i in cluster})
            independent_origins = count_independent_origins(cluster)
            urls = sorted({i.url for i in cluster})
            tiers = {i.source_tier for i in cluster}
            highest_tier = (
                "official"
                if "official" in tiers
                else ("wire" if "wire" in tiers else "crypto_institutional")
            )

            # Confirmation gate uses INDEPENDENT origins (not syndicated reprints!)
            confirmed = (
                highest_tier == "official"
                or len(independent_origins) >= self.config.news.min_corroborating_sources
            )

            combined_text = " ".join(f"{i.title} {i.summary}" for i in cluster)
            tokens = sorted(_extract_tokens(primary.title))[:6]
            cluster_key = "-".join(tokens) if tokens else primary.fingerprint[:16]

            has_retraction = any(i.is_retraction for i in cluster)
            has_correction = any(i.is_correction for i in cluster)

            prev = existing_keys.get(cluster_key)
            if prev is None:
                # A new headline for a known story (especially a correction or retraction) must
                # update that event rather than create a sibling the original never hears about.
                headline_tokens = _extract_tokens(primary.title)
                correcting = has_correction or has_retraction
                prev = next(
                    (ev for ev in recent if _same_story(headline_tokens, _extract_tokens(ev.headline), correcting)), None
                )
                if prev is not None:
                    cluster_key = prev.cluster_key

            if prev is not None:
                new_urls = set(urls) - set(prev.source_urls)
                same_evidence = len(prev.independent_origins or prev.corroborating_sources) == len(independent_origins)
                if (has_correction or has_retraction) and not new_urls:
                    unchanged = True  # this revision is already recorded
                elif prev.retracted:
                    unchanged = not has_retraction  # reprints never un-retract a story
                else:
                    unchanged = same_evidence and prev.confirmed == confirmed and not (has_correction or has_retraction)
                if unchanged:
                    skipped_cache += 1
                    events.append(prev)
                    continue
                urls = sorted(set(urls) | set(prev.source_urls))

            base_cats: list[str] = []
            for i in cluster:
                base_cats.extend(i.categories)
            categories = _detect_categories(combined_text, base_cats)
            affected_assets = _detect_assets(combined_text)
            sentiment, impact, score, conf = _deterministic_sentiment_and_impact(
                combined_text, confirmed, highest_tier
            )

            occurred_at = min((i.occurred_at or i.published_at) for i in cluster)
            published_at = min(i.published_at for i in cluster)
            if prev is not None:
                occurred_at = min(occurred_at, prev.occurred_at)
                published_at = min(published_at, prev.published_at or published_at)
            reliability = round(max(i.reliability_weight for i in cluster), 3)
            revision = (prev.revision + 1) if (prev and (has_correction or has_retraction)) else (prev.revision if prev else 1)

            if has_retraction:
                lifecycle_state = "RETRACTED"
                confirmed = False
            elif confirmed:
                lifecycle_state = "CONFIRMED"
            elif len(distinct_sources) >= 1:
                lifecycle_state = "VERIFYING"
            else:
                lifecycle_state = "DETECTED"

            already_reacted, reaction_in_atrs, reaction_note = evaluate_market_reaction(
                affected_assets=affected_assets,
                published_at_iso=published_at,
                candles_by_pair=candles_by_pair,
                recent_returns_pct=recent_returns_pct,
                atr_multiplier=self.config.news.already_reacted_atr_multiplier,
            )

            event = NewsEvent(
                id=prev.id if prev else "news_" + hashlib.sha256(cluster_key.encode("utf-8")).hexdigest()[:16],
                cluster_key=cluster_key,
                headline=primary.title,
                what_happened=primary.summary or primary.title,
                occurred_at=occurred_at,
                actual_event_at=min((i.occurred_at for i in cluster if i.occurred_at), default=None),
                published_at=published_at,
                detected_at=prev.detected_at if prev else utc_now_iso(),
                lifecycle_state=lifecycle_state,  # type: ignore[arg-type]
                revision=revision,
                revised_at=utc_now_iso() if (has_correction or has_retraction) else (prev.revised_at if prev else None),
                timestamp_estimated=all(i.timestamp_estimated for i in cluster),
                retracted=has_retraction,
                confirmed=confirmed,
                corroborating_sources=distinct_sources,
                independent_origins=independent_origins,
                source_urls=urls[:10],
                highest_tier=highest_tier,  # type: ignore[arg-type]
                source_reliability=reliability,
                categories=categories,
                affected_assets=affected_assets,
                sentiment=sentiment,  # type: ignore[arg-type]
                expected_impact=impact,  # type: ignore[arg-type]
                impact_score=score,
                confidence=conf,
                already_reacted=already_reacted,
                reaction_note=reaction_note,
                reaction_in_atrs=reaction_in_atrs,
                opportunity_summary=(
                    "Event retracted — excluded from active theses."
                    if has_retraction
                    else (
                        f"Verified {highest_tier} event affecting {', '.join(affected_assets) or 'no tracked asset directly'} — ready for AI macro committee analysis."
                        if confirmed
                        else "Unverified or single-origin syndicated report; excluded from trade triggers."
                    )
                ),
                ai_model_used="deterministic",
            )
            if prev is None or prev.lifecycle_state != event.lifecycle_state or has_correction or has_retraction:
                self.db.record_event_lifecycle(
                    event.id,
                    event.lifecycle_state,
                    from_state=prev.lifecycle_state if prev else None,
                    reason=(
                        "Retraction detected"
                        if has_retraction
                        else ("Correction/update merged (rev " + str(revision) + ")" if has_correction else "Cluster ingested")
                    ),
                )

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

        if skipped_cache:
            self.db.increment_state_int("ai_calls_skipped_cache", skipped_cache)
        events.sort(key=lambda e: (int(e.confirmed), abs(e.impact_score), e.confidence), reverse=True)
        return events
