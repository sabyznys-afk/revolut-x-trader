import json
from pathlib import Path

from revolut_x_trader.browser.bridge import OrderPreviewValidator
from revolut_x_trader.browser.parsers import (
    parse_available_balance,
    parse_balances_rows,
    parse_concatenated_order_book,
    parse_depth_bar,
    parse_exchange_order_rows,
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

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "revolut_x_fixtures.json").read_text(encoding="utf-8"))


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
            "order_book_text": FIXTURES["btc_order_book_concatenated"],
            "depth_text": "Bid 50.38%",
            "available_text": "Available · $0",
            "authenticated": False,
        }
    )
    assert snap.last_price == 49083.80
    assert snap.spread_pct == 0.01
    assert snap.best_ask == 49184.95
    assert snap.best_bid == 49177.84
    assert snap.ask_depth_pct == 49.62


def test_concatenated_order_book_all_precisions_and_malformed():
    asks_sol, bids_sol, mid_sol, sp_sol = parse_concatenated_order_book(FIXTURES["sol_order_book_concatenated"])
    assert asks_sol[0].price == 59.300 and bids_sol[0].price == 59.280
    assert mid_sol == 59.290 and sp_sol == 0.03

    asks_xrp, bids_xrp, mid_xrp, sp_xrp = parse_concatenated_order_book(FIXTURES["xrp_order_book_concatenated"])
    assert asks_xrp[0].price == 0.7367 and bids_xrp[0].price == 0.7364
    assert mid_xrp == 0.7366 and sp_xrp == 0.04

    asks_bad, bids_bad, _, _ = parse_concatenated_order_book(FIXTURES["malformed_order_book"], reference_price=50000.0)
    assert asks_bad == [] and bids_bad == []


def test_balances_and_exchange_order_row_parsing():
    bals = parse_balances_rows(FIXTURES["authenticated_portfolio_ok"]["balances_rows"])
    by_asset = {b.asset: b for b in bals}
    assert by_asset["USD"].available == 1250.50
    assert by_asset["BTC"].total == 0.01

    open_rows = parse_exchange_order_rows(FIXTURES["authenticated_portfolio_ok"]["open_order_rows"], default_source="open")
    assert len(open_rows) == 1
    assert open_rows[0].status == "PARTIALLY_FILLED"
    assert open_rows[0].filled_qty == 0.002 and open_rows[0].remaining_qty == 0.003

    hist_rows = parse_exchange_order_rows(FIXTURES["authenticated_portfolio_ok"]["order_history_rows"])
    assert hist_rows[0].status == "FILLED" and hist_rows[0].fee_quote == 0.44
    assert hist_rows[1].status == "REJECTED"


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


def test_order_preview_validator_pair_type_and_slippage():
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
            "execution_text": "Allow-Taker",
            "time_in_force_text": "Good-till-Canceled",
            "authenticated": True,
        },
        "BTC-USD",
        "BUY",
        "limit",
    )
    ok, errs = OrderPreviewValidator.validate(prop, good, max_slippage_pct=0.35)
    assert ok and not errs

    wrong_pair = good.model_copy(update={"pair": "ETH-USD"})
    ok_wp, errs_wp = OrderPreviewValidator.validate(prop, wrong_pair, max_slippage_pct=0.35)
    assert not ok_wp and any("Pair mismatch" in e for e in errs_wp)

    wrong_type = good.model_copy(update={"order_type": "market"})
    ok_wt, errs_wt = OrderPreviewValidator.validate(prop, wrong_type, max_slippage_pct=0.35)
    assert not ok_wt and any("Order type mismatch" in e for e in errs_wt)

    bad_slip = good.model_copy(update={"displayed_reference_price": 51000.0})
    ok2, errs2 = OrderPreviewValidator.validate(prop, bad_slip, max_slippage_pct=0.35)
    assert not ok2 and any("Slippage" in e for e in errs2)
