from revolut_x_trader.browser.bridge import OrderPreviewValidator
from revolut_x_trader.browser.parsers import (
    parse_available_balance,
    parse_depth_bar,
    parse_order_preview,
    parse_snapshot_payload,
    parse_spread_text,
    parse_ticker_heading,
)
from revolut_x_trader.browser.scripts import (
    FORBIDDEN_API_TOKENS,
    compile_health_and_auth_script,
    compile_multi_pair_scan_script,
    compile_portfolio_and_orders_script,
    compile_prepare_order_script,
    compile_reconcile_timeout_script,
    compile_submit_and_verify_order_script,
)
from revolut_x_trader.browser.selectors import check_ui_drift
from revolut_x_trader.models import TradeProposal


def test_parsers_handle_revolut_x_formats():
    h1 = "$49,083.80 Last price $49,092.15 Index price 1.65% 24h change $51,648.70 24h high $48,149.76 24h low"
    parsed = parse_ticker_heading(h1)
    assert parsed["last_price"] == 49083.80
    assert parsed["index_price"] == 49092.15
    assert parsed["change_24h_pct"] == 1.65
    assert parsed["high_24h"] == 51648.70
    assert parsed["low_24h"] == 48149.76

    mid, spread = parse_spread_text("49,092.36 (0.02% spread)")
    assert mid == 49092.36
    assert spread == 0.02

    bid_d, ask_d = parse_depth_bar("Bid 50.38% Ask 49.62%")
    assert bid_d == 50.38 and ask_d == 49.62
    assert parse_available_balance("Available · $1,250.45") == 1250.45

    snap = parse_snapshot_payload(
        {
            "pair": "BTC-USD",
            "ticker_heading_text": h1,
            "spread_text": "49,092.36 (0.02% spread)",
            "depth_text": "Bid 50.38% Ask 49.62%",
            "available_text": "Available · $0",
            "authenticated": False,
        }
    )
    assert snap.last_price == 49083.80
    assert snap.spread_pct == 0.02
    assert snap.available_quote_balance == 0.0


def test_generated_scripts_avoid_forbidden_webview_apis():
    scripts = [
        compile_health_and_auth_script("BTC-USD"),
        compile_multi_pair_scan_script(["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"]),
        compile_portfolio_and_orders_script(),
        compile_prepare_order_script("BTC-USD", "BUY", "limit", quote_amount=50.0, limit_price=49000.0),
        compile_submit_and_verify_order_script("BTC-USD", "BUY", "limit", 50.0, 0.001, 49000.0, 0.35, 49000.0),
        compile_reconcile_timeout_script("BTC-USD", "BUY", 50.0),
    ]
    for sc in scripts:
        for tok in FORBIDDEN_API_TOKENS:
            assert tok not in sc, f"Forbidden token {tok} found in script"


def test_ui_drift_detection():
    req = ["pair_selector_button", "order_sides_tablist", "quote_currency_input"]
    ok = check_ui_drift({k: True for k in req}, req)
    assert not ok["ui_drift_detected"]

    drifted = check_ui_drift({"pair_selector_button": True, "order_sides_tablist": False, "quote_currency_input": True}, req)
    assert drifted["ui_drift_detected"]
    assert drifted["missing_landmarks"] == ["order_sides_tablist"]


def test_order_preview_validator():
    prop = TradeProposal(
        pair="BTC-USD",
        side="BUY",
        order_type="limit",
        entry_price=50000.0,
        trade_size_quote=100.0,
        trade_size_base=0.002,
        expected_target=52000.0,
        stop_loss=49000.0,
        expected_fees=0.0,
        expected_risk_reward=2.0,
        technical_confirmation="test",
        reason="test",
        confidence_score=0.8,
    )
    good = parse_order_preview(
        {
            "quantity_text": "0.002 BTC",
            "reference_price_text": "$50,050.00",
            "amount_text": "$100.10",
            "fee_text": "$0.00",
            "available_text": "Available · $500.00",
            "authenticated": True,
        },
        "BTC-USD",
        "BUY",
        "limit",
    )
    ok, errs = OrderPreviewValidator.validate(prop, good, max_slippage_pct=0.35)
    assert ok and not errs

    bad_slip = parse_order_preview(
        {
            "quantity_text": "0.002 BTC",
            "reference_price_text": "$51,000.00",
            "amount_text": "$102.00",
            "available_text": "Available · $500.00",
            "authenticated": True,
        },
        "BTC-USD",
        "BUY",
        "limit",
    )
    ok2, errs2 = OrderPreviewValidator.validate(prop, bad_slip, max_slippage_pct=0.35)
    assert not ok2 and any("Slippage" in e for e in errs2)
