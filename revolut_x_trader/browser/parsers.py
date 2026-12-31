import re
from typing import Any, Optional

from revolut_x_trader.models import (
    AssetBalance,
    ExchangeOrderRow,
    MarketSnapshot,
    OrderBookLevel,
    OrderPreview,
    utc_now_iso,
)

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

    def _extract_value(label: str) -> Optional[float]:
        # Revolut X renders "€46,729.30 Last price" or "$49,083.80 Last price" (value BEFORE label)
        m_before = re.search(rf"([+-]?[€$£]?\d[\d,]*(?:\.\d+)?%?)\s*{re.escape(label)}", text, re.IGNORECASE)
        if m_before:
            return parse_number(m_before.group(1))
        m_after = re.search(rf"{re.escape(label)}[^0-9+\-]*([+-]?[€$£]?\d[\d,]*(?:\.\d+)?%?)", text, re.IGNORECASE)
        if m_after:
            return parse_number(m_after.group(1))
        return None

    result["last_price"] = _extract_value("Last price")
    result["index_price"] = _extract_value("Index price")
    result["change_24h_pct"] = _extract_value("24h change")
    result["high_24h"] = _extract_value("24h high")
    result["low_24h"] = _extract_value("24h low")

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


def _split_concatenated_ob_line(line: str, price_decimals: int) -> Optional[OrderBookLevel]:
    """Parse space-less Revolut X order book lines like:
    '49,184.955.00K5.00K', '1,581.625.00K5.00K', '59.30015.00K15.00K', '0.7364999.65999.65'.
    """
    cleaned = (line or "").replace("\u00a0", "").strip()
    if not cleaned or not cleaned[0].isdigit():
        return None
    # First try space-delimited tokens if present
    if " " in cleaned or "\t" in cleaned:
        parsed = parse_order_book_rows([cleaned])
        return parsed[0] if parsed else None

    if price_decimals > 0:
        m = re.match(rf"^(\d{{1,3}}(?:,\d{{3}})*\.\d{{{price_decimals}}}|\d+\.\d{{{price_decimals}}})(.*)$", cleaned)
    else:
        m = re.match(r"^(\d[\d,]*\.\d{2})(.*)$", cleaned)
    if not m:
        return None
    price = parse_number(m.group(1))
    if price is None or price <= 0:
        return None
    rest = m.group(2)
    rest_tokens = re.findall(r"\d+(?:\.\d{1,2})?[KMB]?", rest)
    val = parse_number(rest_tokens[0]) if len(rest_tokens) >= 1 else None
    total = parse_number(rest_tokens[1]) if len(rest_tokens) >= 2 else None
    return OrderBookLevel(price=price, value_quote=val, sum_quote=total)


def parse_concatenated_order_book(
    order_book_text: str,
    reference_price: Optional[float] = None,
) -> tuple[list[OrderBookLevel], list[OrderBookLevel], Optional[float], Optional[float]]:
    """Parse Revolut X order book text into (asks, bids, mid_price, spread_pct).

    Handles both spaced rows and concatenated PriceValueSum rows by inferring exact
    decimal precision from the spread line (e.g. '49,181.40 (0.01% spread)' -> 2 decimals,
    '59.290 (0.03% spread)' -> 3 decimals, '0.7366 (0.04% spread)' -> 4 decimals).
    """
    if not order_book_text:
        return [], [], None, None

    lines = [ln.strip() for ln in str(order_book_text).splitlines() if ln.strip()]
    spread_idx = -1
    mid_price: Optional[float] = None
    spread_pct: Optional[float] = None
    price_decimals = 2

    for i, ln in enumerate(lines):
        if "spread" in ln.lower():
            m = re.search(r"(\d[\d,]*(?:\.(\d+))?)\s*\((\d+(?:\.\d+)?)\s*%\s*spread\)", ln, re.IGNORECASE)
            if m:
                spread_idx = i
                mid_price = parse_number(m.group(1))
                spread_pct = float(m.group(3))
                price_decimals = len(m.group(2) or "")
                break

    # Fallback precision inference from reference price if spread line was missing
    if spread_idx < 0 and reference_price is not None:
        if reference_price < 2:
            price_decimals = 4
        elif reference_price < 200:
            price_decimals = 3
        else:
            price_decimals = 2

    asks: list[OrderBookLevel] = []
    bids: list[OrderBookLevel] = []
    pivot = mid_price or reference_price

    for i, ln in enumerate(lines):
        if i == spread_idx:
            continue
        low = ln.lower()
        if low.startswith("price") or low.startswith("bid ") or low.startswith("ask "):
            continue
        lvl = _split_concatenated_ob_line(ln, price_decimals)
        if lvl is None:
            continue
        # Guard against malformed extreme outlier rows (> 25% from mid)
        if pivot and pivot > 0 and abs(lvl.price - pivot) / pivot > 0.25:
            continue
        if spread_idx >= 0:
            if i < spread_idx:
                asks.append(lvl)
            else:
                bids.append(lvl)
        elif pivot:
            if lvl.price >= pivot:
                asks.append(lvl)
            else:
                bids.append(lvl)

    asks.sort(key=lambda x: x.price)
    bids.sort(key=lambda x: x.price, reverse=True)
    return asks, bids, mid_price, spread_pct


def parse_available_balance(text: str) -> Optional[float]:
    """Parse e.g. 'Available · $0' or 'Available $1,250.40' -> float."""
    if not text:
        return None
    return parse_number(text)


def parse_balances_rows(rows: list[str]) -> list[AssetBalance]:
    """Parse structured authenticated balance rows (e.g. 'BTC  0.0250  0.0050  $1,230.00')."""
    balances: list[AssetBalance] = []
    seen: set[str] = set()
    for raw in rows:
        text = (raw or "").replace("\u00a0", " ").strip()
        if not text:
            continue
        m_asset = re.search(r"\b(USD|EUR|GBP|USDC|USDT|BTC|ETH|SOL|XRP|ADA|DOT|AVAX|LINK|LTC)\b", text.upper())
        if not m_asset:
            continue
        asset = m_asset.group(1)
        if asset in seen:
            continue
        # Extract non-currency numeric quantities vs $-prefixed USD valuation
        usd_match = re.findall(r"\$\s*([\d,]+(?:\.\d+)?[KMB]?)", text)
        usd_val = parse_number(usd_match[-1]) if usd_match else None
        text_no_usd = re.sub(r"\$\s*[\d,]+(?:\.\d+)?[KMB]?", " ", text)
        qty_tokens = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text_no_usd)
        if not qty_tokens:
            if usd_val is not None and asset in ("USD", "USDC", "USDT"):
                balances.append(AssetBalance(asset=asset, available=usd_val, reserved=0.0, total=usd_val, usd_value=usd_val))
                seen.add(asset)
            continue
        nums = [parse_number(t) or 0.0 for t in qty_tokens]
        available = nums[0]
        reserved = nums[1] if len(nums) >= 2 and nums[1] <= max(available, nums[-1]) else 0.0
        total = max(available + reserved, nums[-1] if len(nums) >= 3 else available + reserved)
        balances.append(
            AssetBalance(
                asset=asset,
                available=round(available, 8),
                reserved=round(reserved, 8),
                total=round(total, 8),
                usd_value=usd_val if usd_val is not None else (total if asset == "USD" else None),
            )
        )
        seen.add(asset)
    return balances


def parse_exchange_order_rows(rows: list[str], default_source: str = "history") -> list[ExchangeOrderRow]:
    """Parse Revolut X Open orders / Order history row text into structured ExchangeOrderRow items."""
    parsed: list[ExchangeOrderRow] = []
    for raw in rows:
        text = (raw or "").replace("\u00a0", " ").strip()
        if not text:
            continue
        # Split multi-line combined blobs only when multiple order pairs appear on separate lines
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        candidates = lines if len(lines) > 1 and any(re.search(r"[A-Z]{2,5}-[A-Z]{3,4}", ln) for ln in lines) else [text]

        for line in candidates:
            low = line.lower()
            pair_m = re.search(r"\b([A-Z]{2,6}-[A-Z]{3,5})\b", line.upper())
            side_m = re.search(r"\b(BUY|SELL)\b", line.upper())
            if not pair_m and not side_m:
                continue

            if "partially" in low or "partial" in low:
                status = "PARTIALLY_FILLED"
            elif "filled" in low or "executed" in low or "completed" in low:
                status = "FILLED"
            elif "reject" in low or "failed" in low:
                status = "REJECTED"
            elif "cancel" in low:
                status = "CANCELLED"
            elif "open" in low or "pending" in low or "active" in low or default_source == "open":
                status = "OPEN"
            else:
                status = "UNKNOWN"

            ref_m = re.search(r"\b(RX[-_]?[A-Z0-9]{4,}|ORD[-_]?[A-Z0-9]{4,}|#[A-Z0-9]{6,})\b", line, re.IGNORECASE)
            type_m = re.search(r"\b(LIMIT|MARKET|STOP|TWAP)\b", line.upper())
            fee_m = re.search(r"(?:fee|fees)[:\s]*\$?\s*(\d[\d,]*(?:\.\d+)?)", line, re.IGNORECASE)
            # Support "filled/requested" pattern e.g. "0.005/0.01"
            frac_m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*/\s*(\d[\d,]*(?:\.\d+)?)", line)
            filled_qty = 0.0
            req_qty: Optional[float] = None
            if frac_m:
                filled_qty = parse_number(frac_m.group(1)) or 0.0
                req_qty = parse_number(frac_m.group(2))
            else:
                qty_m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(?:BTC|ETH|SOL|XRP|ADA|DOT)\b", line, re.IGNORECASE)
                if qty_m:
                    q = parse_number(qty_m.group(1))
                    if status == "FILLED":
                        filled_qty = q or 0.0
                    req_qty = q

            price_m = re.search(r"(?:@|price[:\s]*)\$?\s*(\d[\d,]*(?:\.\d+)?)", line, re.IGNORECASE)
            dollar_m = re.search(r"\$\s*(\d[\d,]*(?:\.\d+)?)", line)
            price = parse_number(price_m.group(1)) if price_m else (parse_number(dollar_m.group(1)) if dollar_m else None)
            remaining = max(0.0, (req_qty - filled_qty)) if req_qty is not None else None

            parsed.append(
                ExchangeOrderRow(
                    order_ref=ref_m.group(1).lstrip("#") if ref_m else None,
                    pair=pair_m.group(1) if pair_m else None,
                    side=side_m.group(1) if side_m else None,  # type: ignore[arg-type]
                    order_type=type_m.group(1).lower() if type_m else None,
                    price=price,
                    requested_qty=req_qty,
                    filled_qty=filled_qty,
                    remaining_qty=round(remaining, 8) if remaining is not None else None,
                    avg_fill_price=price if filled_qty > 0 else None,
                    fee_quote=(parse_number(fee_m.group(1)) or 0.0) if fee_m else 0.0,
                    status=status,  # type: ignore[arg-type]
                    raw_text=line[:300],
                )
            )
    return parsed


def parse_order_preview(raw: dict[str, Any], pair: str, side: str, order_type: str) -> OrderPreview:
    qty_text = str(raw.get("quantity_text", ""))
    ref_price_text = str(raw.get("reference_price_text", ""))
    amount_text = str(raw.get("amount_text", ""))
    fee_text = str(raw.get("fee_text", ""))
    avail_text = str(raw.get("available_text", ""))
    avail_base_text = str(raw.get("available_base_text", ""))

    return OrderPreview(
        pair=pair.upper(),
        side="BUY" if side.upper() == "BUY" else "SELL",
        order_type="limit" if order_type.lower() == "limit" else "market",
        displayed_quantity_base=parse_number(qty_text) or 0.0,
        displayed_reference_price=parse_number(ref_price_text) or 0.0,
        displayed_total_quote=parse_number(amount_text) or 0.0,
        estimated_fee_quote=parse_number(fee_text) or 0.0,
        available_balance_quote=parse_available_balance(avail_text),
        available_balance_base=parse_available_balance(avail_base_text) if avail_base_text else None,
        execution_mode=str(raw.get("execution_text") or "") or None,
        time_in_force=str(raw.get("time_in_force_text") or "") or None,
        authenticated=bool(raw.get("authenticated", False)),
        session_expired=bool(raw.get("session_expired", False)),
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

    mid_spread_price, spread_pct = parse_spread_text(str(raw.get("spread_text", "")))

    # Parse concatenated live Revolut X order book text when explicit arrays absent
    if (not asks or not bids) and raw.get("order_book_text"):
        ob_asks, ob_bids, ob_mid, ob_spread = parse_concatenated_order_book(
            str(raw["order_book_text"]),
            reference_price=last_price or mid_spread_price or index_price,
        )
        if not asks and ob_asks:
            asks = ob_asks
        if not bids and ob_bids:
            bids = ob_bids
        if mid_spread_price is None:
            mid_spread_price = ob_mid
        if spread_pct is None:
            spread_pct = ob_spread

    bid_depth_pct, ask_depth_pct = parse_depth_bar(str(raw.get("depth_text", "")))
    if bid_depth_pct is not None and ask_depth_pct is None:
        ask_depth_pct = round(max(0.0, 100.0 - bid_depth_pct), 2)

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
