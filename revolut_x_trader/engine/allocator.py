"""Deterministic ordering of candidate trades and price-correlation exposure.

The committee may propose several opportunities; this decides which get the risk budget first.
Per-account sizing limits are still applied afterwards by the paper engine.
"""

from dataclasses import dataclass
from typing import Any, Optional

from revolut_x_trader.models import InvestmentThesis, PaperAccountPosition, TradeProposal


@dataclass
class Candidate:
    thesis: InvestmentThesis
    proposal: TradeProposal
    score: float


def score(thesis: InvestmentThesis, proposal: TradeProposal) -> float:
    """Confidence-weighted net expected value per unit of stop distance."""
    stop_pct = abs(proposal.entry_price - proposal.stop_loss) / max(1e-9, proposal.entry_price) * 100.0
    return round(thesis.net_expected_value_pct * thesis.ai_confidence / max(stop_pct, 0.5), 6)


def rank(items: list[tuple[InvestmentThesis, TradeProposal]]) -> tuple[list[Candidate], list[tuple[Candidate, str]]]:
    """Exits first (they free risk), then best entries; one signal per pair and per event."""
    candidates = [Candidate(t, p, score(t, p)) for t, p in items]
    candidates.sort(key=lambda c: (c.proposal.side != "SELL", -c.score, c.thesis.created_at))
    kept: list[Candidate] = []
    dropped: list[tuple[Candidate, str]] = []
    pairs: set[tuple[str, str]] = set()
    events: set[str] = set()
    for c in candidates:
        key = (c.proposal.side, c.proposal.pair)
        if key in pairs:
            dropped.append((c, f"A better-ranked {c.proposal.side} signal for {c.proposal.pair} takes this cycle."))
        elif c.thesis.event_id in events:
            dropped.append((c, "A better-ranked signal already represents this event."))
        else:
            kept.append(c)
            pairs.add(key)
            events.add(c.thesis.event_id)
    return kept, dropped


def pair_correlation(cross_asset: dict[str, Any], a: str, b: str) -> Optional[float]:
    table = cross_asset.get("correlations_30d", {})
    value = table.get(f"{a}|{b}", table.get(f"{b}|{a}"))
    return None if value is None else float(value)


def correlated_exposure_eur(
    cross_asset: dict[str, Any], pair: str, positions: list[PaperAccountPosition], threshold: float
) -> float:
    """Value held in this pair plus everything that moves with it. Unknown correlation counts as linked."""
    total = 0.0
    for pos in positions:
        corr = 1.0 if pos.pair == pair else pair_correlation(cross_asset, pair, pos.pair)
        if corr is None or corr >= threshold:
            total += pos.quantity_base * pos.current_price_eur
    return total
