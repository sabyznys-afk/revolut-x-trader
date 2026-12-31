import re
from typing import Any, Optional

from revolut_x_trader.models import MarketSnapshot, OrderBookLevel, OrderPreview, utc_now_iso

_SUFFIX_MULTIPLIERS = {
    "K": 1e3,
    "M": 1e6,
    "B": 1e9,
}


def parse_number(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Strip currency symbols, signs handled explicitly, commas, spaces, NBSP, bullets
    s = s.replace("\u00a0", " ").replace(",", "")
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*([KMB])?", s, re.IGNORECASE)
    if not m:
        return None
    value = float(m.group(1))
    suffix = (m.group(2) or "").upper()
    if suffix in _SUFFIX_MULTIPLIERS:
        value *= _SUFFIX_MULTIPLIERS[suffix]
    return value


def parse_ticker_heading(h1_text: str) -> dict[str, Optional[float]]:
    """Parse Revolut X header h1 text containing Last price, Index price, 24h change/high/low."""
    text = (h1_text or "").replace("\u00a0", " ")
    result: dict[str, Optional[float]] = {
        "last_price": None,
        "index_price": None,
        "change_24h_pct": None,
        "high_24h": None,
        "low_24h": None,
    }

    def _extract_after_or_before(label: str) -> Optional[float]:
        # Revolut X renders "$49,083.80 Last price $49,092.15 Index price" (value BEFORE label)
        m_before = re.search(rf"([+-]?\$?\d[\d,]*(?:\.\d+)?%?)\s*{re.escape(label)}", text, re.IGNORECASE)
        if m_before:
            return parse_number(m_before.group(1))
        m_after = re.search(rf"{re.escape(label)}[^0-9+\-]*([+-]?\$?\d[\d,]*(?:\.\d+)?%?)", text, re.IGNORECASE)
        if m_after:
            return parse_number(m_after.group(1))
        return None

    result["last_price"] = _extract_after_or_before("Last price")
    result["index_price"] = _extract_after_or_before("Index price")
    result["change_24h_pct"] = _extract_after_or_before("24h change")
    result["high_24h"] = _extract_after_or_before("24h high")
    result["low_24h"] = _extract_after_or_before("24h low")

    # Handle explicit negative arrow/minus before percentage if present
    neg_match = re.search(r"([▼\-]\s*\d+(?:\.\d+)?%)\s*24h change", text, re.IGNORECASE)
    if neg_match and result["change_24h_pct"] is not None:
        result["change_24h_pct"] = -abs(result["change_24h_pct"])
    return result


def parse_spread_text(spread_text: str) -> tuple[Optional[float], Optional[float]]:
    """Parse e.g. '49,092.36 (0.02% spread)' -> (mid_price, spread_pct)."""
    if not spread_text:
        return None, None
    mid = parse_number(spread_text.split("(")[0])
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*spread", spread_text, re.IGNORECASE)
    spread_pct = float(m.group(1)) if m else None
    return mid, spread_pct


def parse_depth_bar(depth_text: str) -> tuple[Optional[float], Optional[float]]:
    """Parse e.g. 'Bid 50.38% Ask 49.62%' -> (50.38, 49.62)."""
    if not depth_text:
        return None, None
    bm = re.search(r"Bid\s*(\d+(?:\.\d+)?)\s*%", depth_text, re.IGNORECASE)
    am = re.search(r"Ask\s*(\d+(?:\.\d+)?)\s*%", depth_text, re.IGNORECASE)
    return (float(bm.group(1)) if bm else None, float(am.group(1)) if am else None)


def parse_order_book_rows(rows: list[str]) -> list[OrderBookLevel]:
    levels: list[OrderBookLevel] = []
    for raw in rows:
        tokens = re.findall(r"\d[\d,]*(?:\.\d+)?[KMB]?", (raw or "").replace("\u00a0", " "))
        if not tokens:
            continue
        price = parse_number(tokens[0])
        if price is None or price <= 0:
            continue
        val = parse_number(tokens[1]) if len(tokens) > 1 else None
        total = parse_number(tokens[2]) if len(tokens) > 2 else None
        levels.append(OrderBookLevel(price=price, value_quote=val, sum_quote=total))
    return levels


def parse_available_balance(text: str) -> Optional[float]:
    """Parse e.g. 'Available · $0' or 'Available $1,250.40' -> float."""
    if not text:
        return None
    return parse_number(text)


def parse_order_preview(raw: dict[str, Any], pair: str, side: str, order_type: str) -> OrderPreview:
    qty_text = str(raw.get("quantity_text", ""))
    ref_price_text = str(raw.get("reference_price_text", ""))
    amount_text = str(raw.get("amount_text", ""))
    fee_text = str(raw.get("fee_text", ""))
    avail_text = str(raw.get("available_text", ""))

    return OrderPreview(
        pair=pair.upper(),
        side="BUY" if side.upper() == "BUY" else "SELL",
        order_type="limit" if order_type.lower() == "limit" else "market",
        displayed_quantity_base=parse_number(qty_text) or 0.0,
        displayed_reference_price=parse_number(ref_price_text) or 0.0,
        displayed_total_quote=parse_number(amount_text) or 0.0,
        estimated_fee_quote=parse_number(fee_text) or 0.0,
        available_balance_quote=parse_available_balance(avail_text),
        authenticated=bool(raw.get("authenticated", False)),
        submit_button_label=raw.get("submit_button_label"),
        error_banner=raw.get("error_banner") or None,
        captured_at=raw.get("captured_at") or utc_now_iso(),
    )


def parse_snapshot_payload(raw: dict[str, Any], ui_drift_detected: bool = False) -> MarketSnapshot:
    pair = str(raw.get("pair") or "BTC-USD").upper().strip()
    h1_parsed = parse_ticker_heading(str(raw.get("ticker_heading_text", "")))
    last_price = raw.get("last_price")
    if last_price is None:
        last_price = h1_parsed["last_price"]
    else:
        last_price = parse_number(str(last_price))

    index_price = raw.get("index_price")
    index_price = parse_number(str(index_price)) if index_price is not None else h1_parsed["index_price"]

    asks = parse_order_book_rows(list(raw.get("ask_rows") or []))
    bids = parse_order_book_rows(list(raw.get("bid_rows") or []))

    # Fallback: parse combined order_book_text if separate ask/bid arrays not provided
    mid_spread_price, spread_pct = parse_spread_text(str(raw.get("spread_text", "")))
    if not asks and not bids and raw.get("order_book_text"):
        ob_text = str(raw["order_book_text"])
        if mid_spread_price is None or spread_pct is None:
            m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*\((\d+(?:\.\d+)?)%\s*spread\)", ob_text, re.IGNORECASE)
            if m:
                mid_spread_price = parse_number(m.group(1))
                spread_pct = float(m.group(2))

    bid_depth_pct, ask_depth_pct = parse_depth_bar(str(raw.get("depth_text", "")))

    best_ask = min((a.price for a in asks), default=None)
    best_bid = max((b.price for b in bids), default=None)
    if last_price is None:
        last_price = mid_spread_price or index_price or best_ask or best_bid or 0.0

    if spread_pct is None and best_ask and best_bid and best_ask > best_bid:
        mid = (best_ask + best_bid) / 2.0
        spread_pct = ((best_ask - best_bid) / mid) * 100.0

    return MarketSnapshot(
        pair=pair,
        source="revolut_x_browser",
        timestamp=str(raw.get("timestamp") or utc_now_iso()),
        last_price=float(last_price),
        index_price=index_price,
        change_24h_pct=h1_parsed["change_24h_pct"],
        high_24h=h1_parsed["high_24h"],
        low_24h=h1_parsed["low_24h"],
        best_bid=best_bid,
        best_ask=best_ask,
        spread_pct=round(spread_pct, 5) if spread_pct is not None else None,
        bid_depth_pct=bid_depth_pct,
        ask_depth_pct=ask_depth_pct,
        asks=asks[:15],
        bids=bids[:15],
        available_quote_balance=parse_available_balance(str(raw.get("available_text", ""))),
        authenticated=bool(raw.get("authenticated", False)),
        raw_url=str(raw.get("url", "")),
        ui_drift_detected=ui_drift_detected,
    )
