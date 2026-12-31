"""Batched Playwright-locator JavaScript script compiler for Antigravity webview_browser.

STRICT CONSTRAINTS (verified live against Antigravity webview_browser):
- Runs inside an isolated Web Worker with NO window/document access.
- NEVER emits page.evaluate, evaluateAll, $eval, $$eval, waitForFunction, page.$, or page.$$.
- NEVER uses fixed screen coordinates.
- ONLY uses verified semantic ARIA locators + Promise.all batched reads.
- NEVER enters credentials, never attempts MFA/CAPTCHA bypass, never clicks withdraw/send/transfer.
"""

import json
from typing import Optional

BASE_URL = "https://exchange.revolut.com"

FORBIDDEN_API_TOKENS = (
    "page.evaluate",
    "evaluateAll",
    "$eval",
    "$$eval",
    "waitForFunction",
    "window.",
    "document.",
    "page.$(",
    "page.$$(",
)


def assert_webview_compatible(script: str) -> None:
    for tok in FORBIDDEN_API_TOKENS:
        if tok in script:
            raise ValueError(f"Generated browser script uses forbidden webview API token: {tok}")


def _common_helpers_js() -> str:
    return r"""
async function safeCount(loc) {
  try { return await loc.count(); } catch (_) { return 0; }
}
async function safeText(loc) {
  try {
    const c = await loc.count();
    if (c === 0) return "";
    return (await loc.first().innerText({ timeout: 3000 })).replace(/\s+/g, " ").trim();
  } catch (_) { return ""; }
}
async function readLandmarksAndAuth() {
  const [
    pairBtnCount,
    h1Count,
    obTabCount,
    availCount,
    sidesCount,
    typesCount,
    quoteInputCount,
    baseInputCount,
    loginBtnCount,
    signupBtnCount,
  ] = await Promise.all([
    safeCount(page.getByRole('button', { name: 'Currency pair selector' })),
    safeCount(page.getByRole('heading', { level: 1 })),
    safeCount(page.getByRole('tab', { name: 'Order book' })),
    safeCount(page.getByRole('group', { name: 'Available' })),
    safeCount(page.getByRole('tablist', { name: 'Order sides' })),
    safeCount(page.getByRole('tablist', { name: 'Order types' })),
    safeCount(page.getByLabel('Quote currency')),
    safeCount(page.getByLabel('Base currency')),
    safeCount(page.getByRole('button', { name: 'Log in' })),
    safeCount(page.getByRole('button', { name: 'Sign up' })),
  ]);
  const landmarks = {
    pair_selector_button: pairBtnCount > 0,
    ticker_heading: h1Count > 0,
    order_book_tab: obTabCount > 0,
    available_group: availCount > 0,
    order_sides_tablist: sidesCount > 0,
    order_types_tablist: typesCount > 0,
    quote_currency_input: quoteInputCount > 0,
    base_currency_input: baseInputCount > 0,
  };
  const authenticated = loginBtnCount === 0 && signupBtnCount === 0 && availCount > 0;
  return { landmarks, authenticated, login_visible: loginBtnCount > 0 };
}
async function readSinglePairData(expectedPair) {
  const pairBtnText = await safeText(page.getByRole('button', { name: 'Currency pair selector' }));
  const [
    { landmarks, authenticated, login_visible },
    tickerHeadingText,
    availableText,
    spreadText,
    depthText,
    orderBookText,
    buySelected,
    sellSelected,
    marketSelected,
    limitSelected,
  ] = await Promise.all([
    readLandmarksAndAuth(),
    safeText(page.getByRole('heading', { level: 1 })),
    safeText(page.getByRole('group', { name: 'Available' })),
    safeText(page.getByText(/%\s*spread/i)),
    safeText(page.getByText(/Bid\s*\d+(\.\d+)?%/i)),
    safeText(page.locator('main').first()),
    page.getByRole('tablist', { name: 'Order sides' }).getByRole('tab', { name: 'Buy' }).getAttribute('aria-selected').catch(() => ''),
    page.getByRole('tablist', { name: 'Order sides' }).getByRole('tab', { name: 'Sell' }).getAttribute('aria-selected').catch(() => ''),
    page.getByRole('tablist', { name: 'Order types' }).getByRole('tab', { name: 'Market' }).getAttribute('aria-selected').catch(() => ''),
    page.getByRole('tablist', { name: 'Order types' }).getByRole('tab', { name: 'Limit' }).getAttribute('aria-selected').catch(() => ''),
  ]);
  const obBody = await page.getByText(/Price \(/i).locator('..').locator('..').innerText({ timeout: 2500 }).catch(() => '');
  return {
    pair: expectedPair,
    displayed_pair: pairBtnText,
    pair_matched: pairBtnText.toUpperCase().includes(expectedPair.toUpperCase()),
    url: page.url(),
    timestamp: new Date().toISOString(),
    authenticated,
    login_visible,
    landmarks,
    ticker_heading_text: tickerHeadingText,
    available_text: availableText,
    spread_text: spreadText,
    depth_text: depthText,
    order_book_text: (obBody || orderBookText).slice(0, 2500),
    active_side: buySelected === 'true' ? 'BUY' : (sellSelected === 'true' ? 'SELL' : 'UNKNOWN'),
    active_order_type: marketSelected === 'true' ? 'market' : (limitSelected === 'true' ? 'limit' : 'other'),
  };
}
"""


def compile_health_and_auth_script(pair: str = "BTC-USD") -> str:
    pair_u = pair.upper().strip()
    url = f"{BASE_URL}/trade/{pair_u}"
    script = (
        _common_helpers_js()
        + f"""
const targetUrl = {json.dumps(url)};
if (!page.url().includes('/trade/')) {{
  await page.goto(targetUrl, {{ waitUntil: 'domcontentloaded' }});
  await page.waitForTimeout(2500);
}}
await page.getByRole('button', {{ name: 'Currency pair selector' }}).waitFor({{ state: 'visible', timeout: 12000 }}).catch(() => null);
const info = await readLandmarksAndAuth();
return {{
  job_type: 'health_check',
  url: page.url(),
  title: await page.title(),
  timestamp: new Date().toISOString(),
  ...info,
}};
"""
    )
    assert_webview_compatible(script)
    return script.strip()


def compile_market_snapshot_script(pair: str) -> str:
    pair_u = pair.upper().strip()
    url = f"{BASE_URL}/trade/{pair_u}"
    script = (
        _common_helpers_js()
        + f"""
const targetUrl = {json.dumps(url)};
if (!page.url().toUpperCase().includes('/TRADE/{pair_u}')) {{
  await page.goto(targetUrl, {{ waitUntil: 'domcontentloaded' }});
  await page.getByRole('button', {{ name: 'Currency pair selector' }}).waitFor({{ state: 'visible', timeout: 15000 }}).catch(() => null);
  await page.waitForTimeout(1800);
}}
const snap = await readSinglePairData({json.dumps(pair_u)});
return {{
  job_type: 'market_snapshot',
  snapshot: snap,
}};
"""
    )
    assert_webview_compatible(script)
    return script.strip()


def compile_multi_pair_scan_script(pairs: list[str]) -> str:
    clean_pairs = [p.upper().strip() for p in pairs if p.strip()]
    script = (
        _common_helpers_js()
        + f"""
const pairs = {json.dumps(clean_pairs)};
const snapshots = [];
for (const pair of pairs) {{
  const targetUrl = {json.dumps(BASE_URL)} + '/trade/' + pair;
  if (!page.url().toUpperCase().includes('/TRADE/' + pair)) {{
    await page.goto(targetUrl, {{ waitUntil: 'domcontentloaded' }});
    await page.getByRole('button', {{ name: 'Currency pair selector' }}).waitFor({{ state: 'visible', timeout: 15000 }}).catch(() => null);
    await page.waitForTimeout(1600);
  }}
  const snap = await readSinglePairData(pair);
  snapshots.push(snap);
}}
return {{
  job_type: 'multi_pair_scan',
  scanned_at: new Date().toISOString(),
  snapshots,
}};
"""
    )
    assert_webview_compatible(script)
    return script.strip()


def compile_portfolio_and_orders_script() -> str:
    script = (
        _common_helpers_js()
        + """
const health = await readLandmarksAndAuth();
if (!health.authenticated) {
  return {
    job_type: 'portfolio_sync',
    authenticated: false,
    reason: 'Session is unauthenticated. User must log in manually in Antigravity browser pane.',
    landmarks: health.landmarks,
    available_text: await safeText(page.getByRole('group', { name: 'Available' })),
    open_orders: [],
    order_history: [],
    balances_text: '',
    timestamp: new Date().toISOString(),
  };
}
const openOrdersTab = page.getByRole('tab', { name: /Open orders|Active orders/i });
const historyTab = page.getByRole('tab', { name: /Order history|Trade history|Filled orders/i });
let openOrdersText = '';
let historyText = '';
if (await safeCount(openOrdersTab) > 0) {
  await openOrdersTab.first().click();
  await page.waitForTimeout(500);
  openOrdersText = await safeText(page.locator('main').first());
}
if (await safeCount(historyTab) > 0) {
  await historyTab.first().click();
  await page.waitForTimeout(500);
  historyText = await safeText(page.locator('main').first());
}
return {
  job_type: 'portfolio_sync',
  authenticated: true,
  landmarks: health.landmarks,
  available_text: await safeText(page.getByRole('group', { name: 'Available' })),
  open_orders_text: openOrdersText.slice(0, 3000),
  order_history_text: historyText.slice(0, 3000),
  timestamp: new Date().toISOString(),
};
"""
    )
    assert_webview_compatible(script)
    return script.strip()


def compile_prepare_order_script(
    pair: str,
    side: str,
    order_type: str,
    quote_amount: Optional[float] = None,
    base_quantity: Optional[float] = None,
    limit_price: Optional[float] = None,
) -> str:
    """Fill order form and read back order preview WITHOUT clicking any submit/confirm button."""
    pair_u = pair.upper().strip()
    side_title = "Buy" if side.upper() == "BUY" else "Sell"
    type_title = "Limit" if order_type.lower() == "limit" else "Market"
    url = f"{BASE_URL}/trade/{pair_u}"

    script = (
        _common_helpers_js()
        + f"""
const targetUrl = {json.dumps(url)};
if (!page.url().toUpperCase().includes('/TRADE/{pair_u}')) {{
  await page.goto(targetUrl, {{ waitUntil: 'domcontentloaded' }});
  await page.getByRole('button', {{ name: 'Currency pair selector' }}).waitFor({{ state: 'visible', timeout: 15000 }}).catch(() => null);
  await page.waitForTimeout(1600);
}}
const health = await readLandmarksAndAuth();
const pairText = await safeText(page.getByRole('button', {{ name: 'Currency pair selector' }}));
if (!pairText.toUpperCase().includes({json.dumps(pair_u)})) {{
  return {{
    job_type: 'prepare_order',
    ok: false,
    error: 'Pair mismatch: displayed ' + pairText + ' != expected ' + {json.dumps(pair_u)},
    landmarks: health.landmarks,
  }};
}}

await page.getByRole('tablist', {{ name: 'Order sides' }}).getByRole('tab', {{ name: {json.dumps(side_title)} }}).click();
await page.getByRole('tablist', {{ name: 'Order types' }}).getByRole('tab', {{ name: {json.dumps(type_title)} }}).click();
await page.waitForTimeout(400);

const quoteInput = page.getByLabel('Quote currency');
const baseInput = page.getByLabel('Base currency');

let filledField = 'none';
if ({json.dumps(limit_price)} !== null && {json.dumps(type_title)} === 'Limit') {{
  const limitInput = page.getByLabel(/Limit price|Price/i).first();
  if (await safeCount(limitInput) > 0 && !(await limitInput.isDisabled().catch(() => true))) {{
    await limitInput.fill(String({json.dumps(limit_price)}));
  }}
}}
if ({json.dumps(quote_amount)} !== null && await safeCount(quoteInput) > 0 && !(await quoteInput.isDisabled().catch(() => true))) {{
  await quoteInput.fill(String({json.dumps(quote_amount)}));
  filledField = 'quote_currency';
}} else if ({json.dumps(base_quantity)} !== null && await safeCount(baseInput) > 0 && !(await baseInput.isDisabled().catch(() => true))) {{
  await baseInput.fill(String({json.dumps(base_quantity)}));
  filledField = 'base_currency';
}}
await page.waitForTimeout(500);

const [quantityText, referencePriceText, limitPriceVal, executionText, tifText, amountText, feeText, availableText, errorBanner] = await Promise.all([
  safeText(page.getByRole('group', {{ name: 'Quantity' }})),
  safeText(page.getByRole('group', {{ name: 'Reference price' }})),
  page.getByLabel(/Limit price|Price/i).first().inputValue().catch(() => ''),
  safeText(page.getByRole('group', {{ name: 'Execution' }})),
  safeText(page.getByRole('group', {{ name: 'Time in force' }})),
  safeText(page.getByRole('group', {{ name: 'Amount' }})),
  safeText(page.getByRole('group', {{ name: /Fee|Est\\. fee|Estimated fee/i }})),
  safeText(page.getByRole('group', {{ name: 'Available' }})),
  safeText(page.getByRole('alert')),
]);

// IMPORTANT: Preview only. NEVER clicks submit/login/buy/sell confirmation CTA.
const regionButtons = await page.getByRole('region', {{ name: 'Order form' }}).getByRole('button').allInnerTexts().catch(() => []);
const ctaCandidate = regionButtons.find(t => /^(buy|sell|place|confirm|start trading)/i.test(t.trim())) || '';

return {{
  job_type: 'prepare_order',
  ok: true,
  submitted: false,
  pair: {json.dumps(pair_u)},
  displayed_pair: pairText,
  side: {json.dumps(side_title.upper())},
  order_type: {json.dumps(type_title.lower())},
  filled_field: filledField,
  authenticated: health.authenticated,
  landmarks: health.landmarks,
  preview: {{
    quantity_text: quantityText,
    reference_price_text: referencePriceText || limitPriceVal,
    execution_text: executionText,
    time_in_force_text: tifText,
    amount_text: amountText,
    fee_text: feeText,
    available_text: availableText,
    error_banner: errorBanner,
    submit_button_label: ctaCandidate,
    authenticated: health.authenticated,
    captured_at: new Date().toISOString(),
  }},
}};
"""
    )
    assert_webview_compatible(script)
    return script.strip()


def compile_submit_and_verify_order_script(
    pair: str,
    side: str,
    order_type: str,
    expected_quote_amount: float,
    expected_base_qty: float,
    expected_reference_price: float,
    max_slippage_pct: float,
    limit_price: Optional[float] = None,
) -> str:
    """LIVE-only execution script.

    Verifies exact pair, authenticated session, absence of UI drift, absence of error alerts,
    and clicks ONLY the matched order-form submit button (never withdraw/send/transfer/login).
    Then checks Open orders / Order history for actual execution status.
    """
    pair_u = pair.upper().strip()
    side_title = "Buy" if side.upper() == "BUY" else "Sell"
    type_title = "Limit" if order_type.lower() == "limit" else "Market"
    url = f"{BASE_URL}/trade/{pair_u}"

    script = (
        _common_helpers_js()
        + f"""
const targetUrl = {json.dumps(url)};
if (!page.url().toUpperCase().includes('/TRADE/{pair_u}')) {{
  await page.goto(targetUrl, {{ waitUntil: 'domcontentloaded' }});
  await page.getByRole('button', {{ name: 'Currency pair selector' }}).waitFor({{ state: 'visible', timeout: 15000 }}).catch(() => null);
  await page.waitForTimeout(1600);
}}
const health = await readLandmarksAndAuth();
if (!health.authenticated) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'Not authenticated' }};
}}
const missing = Object.entries(health.landmarks).filter(([, v]) => !v).map(([k]) => k);
if (missing.length > 0) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'UI drift detected: ' + missing.join(', ') }};
}}
const pairText = await safeText(page.getByRole('button', {{ name: 'Currency pair selector' }}));
if (!pairText.toUpperCase().includes({json.dumps(pair_u)})) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'Pair mismatch: ' + pairText }};
}}
await page.getByRole('tablist', {{ name: 'Order sides' }}).getByRole('tab', {{ name: {json.dumps(side_title)} }}).click();
await page.getByRole('tablist', {{ name: 'Order types' }}).getByRole('tab', {{ name: {json.dumps(type_title)} }}).click();
await page.waitForTimeout(400);

if ({json.dumps(limit_price)} !== null && {json.dumps(type_title)} === 'Limit') {{
  const limitInput = page.getByLabel(/Limit price|Price/i).first();
  await limitInput.fill(String({json.dumps(limit_price)}));
}}
const quoteInput = page.getByLabel('Quote currency');
await quoteInput.fill(String({json.dumps(expected_quote_amount)}));
await page.waitForTimeout(600);

const [qtyText, refPriceText, amountText, errorBanner] = await Promise.all([
  safeText(page.getByRole('group', {{ name: 'Quantity' }})),
  safeText(page.getByRole('group', {{ name: 'Reference price' }})),
  safeText(page.getByRole('group', {{ name: 'Amount' }})),
  safeText(page.getByRole('alert')),
]);
if (errorBanner) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'REJECTED', error: 'Form error: ' + errorBanner }};
}}
const parsedRef = parseFloat((refPriceText.replace(/,/g, '').match(/\\d+(\\.\\d+)?/) || ['0'])[0]);
const expectedRef = {json.dumps(expected_reference_price)};
if (parsedRef > 0 && expectedRef > 0) {{
  const slipPct = Math.abs(parsedRef - expectedRef) / expectedRef * 100;
  if (slipPct > {json.dumps(max_slippage_pct)}) {{
    return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'Slippage exceeded: ' + slipPct.toFixed(3) + '%' }};
  }}
}}

const form = page.getByRole('region', {{ name: 'Order form' }});
const forbiddenRe = /(withdraw|send|transfer|sign up|log in|start trading)/i;
const targetRe = new RegExp('^(' + {json.dumps(side_title)} + '|place ' + {json.dumps(side_title)} + '|confirm ' + {json.dumps(side_title)} + ')', 'i');
const btns = form.getByRole('button');
const count = await btns.count();
let matchedIdx = -1;
let matchedLabel = '';
for (let i = 0; i < count; i++) {{
  const txt = (await btns.nth(i).innerText().catch(() => '')).trim();
  if (forbiddenRe.test(txt)) continue;
  if (targetRe.test(txt) && !(await btns.nth(i).isDisabled().catch(() => true))) {{
    matchedIdx = i;
    matchedLabel = txt;
    break;
  }}
}}
if (matchedIdx < 0) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'No unambiguous enabled submit button found for ' + {json.dumps(side_title)} }};
}}

await btns.nth(matchedIdx).click();
await page.waitForTimeout(1000);

// Handle optional secondary confirmation dialog if present
const confirmBtn = page.getByRole('dialog').getByRole('button', {{ name: targetRe }});
if (await safeCount(confirmBtn) > 0) {{
  const confirmLabel = (await confirmBtn.first().innerText().catch(() => '')).trim();
  if (!forbiddenRe.test(confirmLabel)) {{
    await confirmBtn.first().click();
    await page.waitForTimeout(1500);
  }}
}}

const openTab = page.getByRole('tab', {{ name: /Open orders|Active orders/i }});
const histTab = page.getByRole('tab', {{ name: /Order history|Trade history|Filled orders/i }});
let openText = '';
let histText = '';
if (await safeCount(openTab) > 0) {{
  await openTab.first().click();
  await page.waitForTimeout(600);
  openText = await safeText(page.locator('main').first());
}}
if (await safeCount(histTab) > 0) {{
  await histTab.first().click();
  await page.waitForTimeout(600);
  histText = await safeText(page.locator('main').first());
}}

return {{
  job_type: 'submit_and_verify',
  ok: true,
  status: 'SUBMITTED_CHECK_REQUIRED',
  clicked_button: matchedLabel,
  pair: {json.dumps(pair_u)},
  side: {json.dumps(side_title.upper())},
  preview: {{ quantity_text: qtyText, reference_price_text: refPriceText, amount_text: amountText }},
  open_orders_text: openText.slice(0, 2500),
  order_history_text: histText.slice(0, 2500),
  verified_at: new Date().toISOString(),
}};
"""
    )
    assert_webview_compatible(script)
    return script.strip()


def compile_reconcile_timeout_script(pair: str, side: str, expected_quote_amount: float) -> str:
    """NEVER resubmits. Inspects Open orders & Order history after a timeout."""
    script = (
        _common_helpers_js()
        + f"""
const health = await readLandmarksAndAuth();
if (!health.authenticated) {{
  return {{ job_type: 'reconcile_timeout', ok: false, error: 'Not authenticated' }};
}}
let openText = '';
let histText = '';
const openTab = page.getByRole('tab', {{ name: /Open orders|Active orders/i }});
const histTab = page.getByRole('tab', {{ name: /Order history|Trade history|Filled orders/i }});
if (await safeCount(openTab) > 0) {{
  await openTab.first().click();
  await page.waitForTimeout(600);
  openText = await safeText(page.locator('main').first());
}}
if (await safeCount(histTab) > 0) {{
  await histTab.first().click();
  await page.waitForTimeout(600);
  histText = await safeText(page.locator('main').first());
}}
return {{
  job_type: 'reconcile_timeout',
  ok: true,
  pair: {json.dumps(pair.upper())},
  side: {json.dumps(side.upper())},
  expected_quote_amount: {json.dumps(expected_quote_amount)},
  open_orders_text: openText.slice(0, 3000),
  order_history_text: histText.slice(0, 3000),
  checked_at: new Date().toISOString(),
}};
"""
    )
    assert_webview_compatible(script)
    return script.strip()
