"""Turns raw headlines into point-in-time events.

A story is stamped with its FIRST publication. Corroboration by a second outlet is a separate, later fact with
its own timestamp, so a sample that requires two outlets is only tradable once the second one has published.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from revolut_x_trader.news.analyzer import (
    _detect_assets,
    _detect_categories,
    _deterministic_sentiment_and_impact,
    _extract_tokens,
)
from revolut_x_trader.prediction.datasets import ASSETS

LATENCY_MINUTES = 10  # feed polling plus analysis; a story can never be traded in the same instant
EDIT_TOLERANCE_HOURS = 24.0

# Describes a price move that already happened, a chart reading or an opinion: not new information.
_REACTIVE = re.compile(
    r"\b(price (?:prediction|analysis|watch|forecast)|technical analysis|analysts?|trader|chart|could|might|will .{0,30}\?|why (?:is|did|are)|here'?s|"
    r"rall(?:y|ies|ied)|surg(?:e|es|ed|ing)|soar(?:s|ed)?|jump(?:s|ed)?|spik(?:e|es|ed)|pump(?:s|ed)?|climb(?:s|ed)?|"
    r"plung(?:e|es|ed)|crash(?:es|ed)?|drop(?:s|ped)?|slump(?:s|ed)?|slid(?:e|es)|tumbl(?:e|es|ed)|dip(?:s|ped)?|fall(?:s|ing)?|fell|"
    r"breaks? (?:above|below|out)|support|resistance|bull run|bullish|bearish|target|outlook|this week|weekly|recap|top \d+|best )",
    re.IGNORECASE,
)
_PROMO = re.compile(r"\b(presale|pre-sale|sponsored|casino|airdrop guide|how to buy|press release|bonus|promo code)\b", re.IGNORECASE)
EVENT_CATEGORIES: tuple[str, ...] = (
    "etf", "regulation", "security", "exchange_incident", "institutional", "rates", "inflation", "geopolitics", "sanctions",
)  # fmt: skip
EVENT_FEATURES: tuple[str, ...] = (
    "ev_sentiment", "ev_impact", "ev_outlets", "ev_reactive", "ev_age_h",
    *(f"ev_{c}" for c in EVENT_CATEGORIES),
    "flow_4h", "flow_24h", "flow_z", "flow_sent_24h", "flow_reactive_24h",
)  # fmt: skip


def _ts(iso: str) -> float:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


@dataclass
class Story:
    id: str
    title: str
    summary: str
    first_ts: float
    second_ts: Optional[float]
    outlets: list[str]
    outlet_ts: list[float]
    assets: list[str]
    categories: list[str]
    sentiment: float
    impact: float
    reactive: bool
    edited_later: bool
    urls: list[str] = field(default_factory=list)


def load_headlines(root: Path, sources: Iterable[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Every dropped row is counted by reason."""
    rows: list[dict[str, Any]] = []
    dropped: dict[str, int] = defaultdict(int)
    seen: set[tuple[str, Any]] = set()
    now = datetime.now(timezone.utc).timestamp()
    for s in sources:
        path = root / "raw" / f"news_{s}.jsonl"
        if not path.exists():
            dropped[f"missing_source:{s}"] += 1
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = (r["source"], r["id"])
            if key in seen:
                dropped["duplicate_row"] += 1
                continue
            seen.add(key)
            try:
                r["ts"] = _ts(r["published_at"])
                r["edit_h"] = (_ts(r["modified_at"]) - r["ts"]) / 3600
            except ValueError:
                dropped["invalid_timestamp"] += 1
                continue
            if r["ts"] > now:
                dropped["future_dated"] += 1
            elif not r["title"]:
                dropped["empty_title"] += 1
            elif _PROMO.search(r["title"]):
                dropped["promotional"] += 1
            else:
                rows.append(r)
    rows.sort(key=lambda r: r["ts"])
    return rows, dict(dropped)


def build_stories(rows: list[dict[str, Any]], window_hours: float = 24.0, min_jaccard: float = 0.45) -> list[Story]:
    """Single pass in time order: a headline can only join a story that already exists."""
    stories: list[Story] = []
    tokens: list[set[str]] = []
    index: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        tok = _extract_tokens(r["title"])
        if len(tok) < 3:
            continue
        counts: dict[int, int] = defaultdict(int)
        for w in tok:
            for sid in reversed(index[w]):
                if r["ts"] - stories[sid].first_ts > window_hours * 3600:
                    break
                counts[sid] += 1
        best = max(counts, key=lambda s: counts[s] / len(tok | tokens[s]), default=None)
        if best is not None and counts[best] / len(tok | tokens[best]) >= min_jaccard:
            st = stories[best]
            if r["source"] not in st.outlets:
                st.outlets.append(r["source"])
                st.outlet_ts.append(r["ts"])
                st.urls.append(r["url"])
                if st.second_ts is None:
                    st.second_ts = r["ts"]
            continue
        # Tags come from the headline only. An excerpt is kept only if the page was not touched after the story
        # became actionable, because a later rewrite could describe what the price did next.
        title = r["title"]
        _, _, score, _ = _deterministic_sentiment_and_impact(title, True, "wire")
        sid = len(stories)
        stories.append(
            Story(
                id=f"{r['source']}:{r['id']}", title=title, summary=r.get("summary", "") if r["edit_h"] * 60 <= LATENCY_MINUTES else "", first_ts=r["ts"], second_ts=None,
                outlets=[r["source"]], outlet_ts=[r["ts"]], assets=[a for a in _detect_assets(title) if a in ASSETS],
                categories=[c for c in _detect_categories(title, []) if c in EVENT_CATEGORIES],
                sentiment=score, impact=abs(score), reactive=bool(_REACTIVE.search(title)),
                edited_later=r["edit_h"] > EDIT_TOLERANCE_HOURS, urls=[r["url"]],
            )
        )  # fmt: skip
        tokens.append(tok)
        for w in tok:
            index[w].append(sid)
    return stories


def decision_hour(ts: float, latency_minutes: int = LATENCY_MINUTES) -> int:
    """First whole hour (hours since epoch) at which the story could have been acted on."""
    return int(-(-(ts + latency_minutes * 60) // 3600))


def news_flow(stories: list[Story], asset: str, start_hour: int, n: int) -> np.ndarray:
    """Columns flow_4h..flow_reactive_24h: what had been published by each row's instant, latency included."""
    cnt, sent, react = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in stories:
        if asset in s.assets:
            i = decision_hour(s.first_ts) - start_hour
            if 0 <= i < n:
                cnt[i] += 1
                sent[i] += s.sentiment
                react[i] += s.reactive

    def trail(a: np.ndarray, w: int) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(a)])
        lo = np.maximum(np.arange(n) + 1 - w, 0)
        return c[1:] - c[lo]

    c24 = trail(cnt, 24)
    mean30 = trail(c24, 720) / 720
    std30 = np.sqrt(np.maximum(trail(c24 * c24, 720) / 720 - mean30**2, 1e-9))
    safe = np.maximum(c24, 1)
    return np.column_stack([trail(cnt, 4), c24, (c24 - mean30) / np.maximum(std30, 0.5), trail(sent, 24) / safe, trail(react, 24) / safe])


@dataclass
class EventSample:
    row: int
    asset: str
    story: Story
    outlets_known: int


def event_samples(stories: list[Story], start_hour: int, n: int, corroborated: bool = False, proactive_only: bool = True) -> tuple[list[EventSample], dict[str, int]]:
    """One sample per (story, primary asset). Every story left out is counted."""
    out: list[EventSample] = []
    dropped: dict[str, int] = defaultdict(int)
    for s in stories:
        if not s.assets:
            dropped["no_tradable_asset"] += 1
        elif proactive_only and s.reactive:
            dropped["describes_past_move_or_opinion"] += 1
        elif corroborated and s.second_ts is None:
            dropped["single_outlet"] += 1
        else:
            ts = s.second_ts if corroborated and s.second_ts is not None else s.first_ts
            row = decision_hour(ts) - start_hour
            if not 0 <= row < n:
                dropped["outside_price_history"] += 1
                continue
            known = sum(t <= ts for t in s.outlet_ts)
            # A story naming all four assets is market-wide; BTC represents it once instead of four correlated copies.
            out.append(EventSample(row, s.assets[0], s, known))
    out.sort(key=lambda e: (e.row, e.story.id))
    return out, dict(dropped)


def event_row_features(e: EventSample, start_hour: int) -> list[float]:
    s = e.story
    age = (start_hour + e.row) - s.first_ts / 3600
    # ``edited_later`` is hindsight about the archive, so it is audited but never given to a model.
    return [s.sentiment, s.impact, float(e.outlets_known), float(s.reactive), age, *(float(c in s.categories) for c in EVENT_CATEGORIES)]


def save_stories(stories: list[Story], path: Path) -> None:
    path.write_text("\n".join(json.dumps(asdict(s), ensure_ascii=False) for s in stories), encoding="utf-8")


def load_stories(path: Path) -> list[Story]:
    with path.open(encoding="utf-8") as fh:  # line by line: the file is too big to hold twice
        return [Story(**json.loads(x)) for x in fh if x.strip()]
