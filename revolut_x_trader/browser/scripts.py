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
async function safeRows(loc, limit = 40) {
  try {
    const texts = await loc.allInnerTexts();
    return texts.map(t => t.replace(/\s+/g, " ").trim()).filter(Boolean).slice(0, limit);
  } catch (_) { return []; }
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
  const currentUrl = page.url().toLowerCase();
  const redirectedToAuth = currentUrl.includes('/login') || currentUrl.includes('/sign-in');
  const authenticated = !redirectedToAuth && loginBtnCount === 0 && signupBtnCount === 0 && availCount > 0;
  const session_expired = redirectedToAuth || loginBtnCount > 0;
  return { landmarks, authenticated, session_expired, login_visible: loginBtnCount > 0 };
}
async function findLimitPriceInput(form) {
  const explicit = form.getByLabel('Limit price', { exact: true });
  if (await safeCount(explicit) === 1) return explicit.first();
  const boxes = form.getByRole('textbox');
  const n = await safeCount(boxes);
  const candidates = [];
  for (let i = 0; i < n; i++) {
    const b = boxes.nth(i);
    const lbl = (await b.getAttribute('aria-label').catch(() => '') || '').trim().toLowerCase();
    if (lbl === 'quote currency' || lbl === 'base currency') continue;
    candidates.push(b);
  }
  return candidates.length === 1 ? candidates[0] : null;
}
async function selectAndVerifyOrderForm(sideTitle, typeTitle) {
  const form = page.getByRole('region', { name: 'Order form' });
  const sideTab = form.getByRole('tablist', { name: 'Order sides' }).getByRole('tab', { name: sideTitle, exact: true });
  const typeTab = form.getByRole('tablist', { name: 'Order types' }).getByRole('tab', { name: typeTitle, exact: true });
  await sideTab.click();
  await typeTab.click();
  await page.waitForTimeout(350);
  const [sideSel, typeSel] = await Promise.all([
    sideTab.getAttribute('aria-selected').catch(() => ''),
    typeTab.getAttribute('aria-selected').catch(() => ''),
  ]);
  if (sideSel !== 'true' || typeSel !== 'true') {
    return { ok: false, error: 'Failed to verify selected tabs: side=' + sideSel + ', type=' + typeSel, form };
  }
  return { ok: true, form };
}
async function readSinglePairData(expectedPair) {
  const pairBtnText = await safeText(page.getByRole('button', { name: 'Currency pair selector' }));
  const [
    { landmarks, authenticated, session_expired, login_visible },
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
    page.getByRole('tablist', { name: 'Order sides' }).getByRole('tab', { name: 'Buy', exact: true }).getAttribute('aria-selected').catch(() => ''),
    page.getByRole('tablist', { name: 'Order sides' }).getByRole('tab', { name: 'Sell', exact: true }).getAttribute('aria-selected').catch(() => ''),
    page.getByRole('tablist', { name: 'Order types' }).getByRole('tab', { name: 'Market', exact: true }).getAttribute('aria-selected').catch(() => ''),
    page.getByRole('tablist', { name: 'Order types' }).getByRole('tab', { name: 'Limit', exact: true }).getAttribute('aria-selected').catch(() => ''),
  ]);
  const obBody = await page.getByText(/Price \(/i).locator('..').locator('..').innerText({ timeout: 2500 }).catch(() => '');
  return {
    pair: expectedPair,
    displayed_pair: pairBtnText,
    pair_matched: pairBtnText.toUpperCase().includes(expectedPair.toUpperCase()),
    url: page.url(),
    timestamp: new Date().toISOString(),
    authenticated,
    session_expired,
    login_visible,
    landmarks,
    ticker_heading_text: tickerHeadingText,
    available_text: availableText,
    spread_text: spreadText,
    depth_text: depthText,
    order_book_text: (obBody || orderBookText).slice(0, 8000),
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


# Antigravity stops a webview script after 30 s. The scan stops itself earlier and reports the pairs
# it did not reach, so a slow page costs a second pass instead of the whole scan.
SCAN_LIMIT_MS = 26_000


def compile_multi_pair_scan_script(pairs: list[str]) -> str:
    """Read-only. Kept short on purpose: the worker is a language model that copies this script into
    its browser tool and copies the result into a file, so every character costs observation age."""
    clean_pairs = [p.upper().strip() for p in pairs if p.strip()]
    script = (
        "// Public market data: a visible 'Log in' button is normal here and is not a failure.\n"
        f"const pairs = {json.dumps(clean_pairs)};\n"
        f"const LIMIT = {SCAN_LIMIT_MS};\n"
        f"const BASE = {json.dumps(BASE_URL + '/trade/')};\n"
        + r"""const T0 = Date.now(), snapshots = [];
let read = 0;
const left = (cap) => Math.max(300, Math.min(cap, LIMIT - (Date.now() - T0)));
const count = (loc) => loc.count().catch(() => 0);
const raw = (loc) => loc.first().innerText({ timeout: left(2500) }).catch(() => '');
const text = async (loc) => (await raw(loc)).replace(/\s+/g, ' ').trim();
const byRole = (role, name) => page.getByRole(role, { name });
await page.setViewportSize({ width: 1280, height: 938 }).catch(() => null);
for (const pair of pairs) {
  const used = Date.now() - T0;
  if (read > 0 && LIMIT - used < 1.2 * used / read) { snapshots.push({ pair, skipped: 'time_limit' }); continue; }
  read += 1;
  try {
    if (!page.url().toUpperCase().endsWith('/TRADE/' + pair)) {
      await page.goto(BASE + pair, { waitUntil: 'domcontentloaded', timeout: left(12000) });
    }
    const spread = page.getByText(/%\s*spread/i);
    await spread.first().waitFor({ state: 'visible', timeout: left(8000) }).catch(() => null);
    await page.waitForTimeout(300);
    const [shown, heading, spreadText, book, login, signup, h1, tab, avail, sides, types, quote, base] = await Promise.all([
      text(byRole('button', 'Currency pair selector')),
      text(page.getByRole('heading', { level: 1 })),
      text(spread),
      raw(page.getByText(/Price \(/i).locator('..').locator('..')),
      count(byRole('button', 'Log in')),
      count(byRole('button', 'Sign up')),
      count(page.getByRole('heading', { level: 1 })),
      count(byRole('tab', 'Order book')),
      count(byRole('group', 'Available')),
      count(byRole('tablist', 'Order sides')),
      count(byRole('tablist', 'Order types')),
      count(page.getByLabel('Quote currency')),
      count(page.getByLabel('Base currency')),
    ]);
    const timestamp = new Date().toISOString();
    const url = page.url();
    const lines = book.split('\n').map((l) => l.trim()).filter(Boolean);
    const mid = lines.findIndex((l) => /spread/i.test(l));
    const loginPage = /\/(login|sign-in)/i.test(url);
    snapshots.push({
      pair, url, timestamp,
      displayed_pair: shown,
      pair_matched: shown.toUpperCase().includes(pair),
      authenticated: !loginPage && login === 0 && signup === 0 && avail > 0,
      login_visible: login > 0,
      login_page: loginPage,
      landmarks: {
        pair_selector_button: shown !== '', ticker_heading: h1 > 0, order_book_tab: tab > 0, available_group: avail > 0,
        order_sides_tablist: sides > 0, order_types_tablist: types > 0, quote_currency_input: quote > 0, base_currency_input: base > 0,
      },
      ticker_heading_text: heading,
      spread_text: spreadText,
      order_book_text: lines.slice(Math.max(0, mid - 8), mid < 0 ? 40 : mid + 10).join('\n'),
    });
  } catch (err) {
    snapshots.push({ pair, error: String(err).slice(0, 200) });
  }
}
return { job_type: 'multi_pair_scan', scanned_at: new Date().toISOString(), elapsed_ms: Date.now() - T0, snapshots };
"""
    )
    assert_webview_compatible(script)
    return script.strip()


def compile_portfolio_and_orders_script() -> str:
    script = (
        _common_helpers_js()
        + """
const health = await readLandmarksAndAuth();
const availableText = await safeText(page.getByRole('group', { name: 'Available' }));
if (!health.authenticated || health.session_expired) {
  return {
    job_type: 'portfolio_sync',
    authenticated: false,
    session_expired: health.session_expired,
    reason: 'Session is unauthenticated or expired. User must log in manually in Antigravity browser pane.',
    landmarks: health.landmarks,
    available_text: availableText,
    balances_rows: [],
    open_order_rows: [],
    order_history_rows: [],
    timestamp: new Date().toISOString(),
  };
}
const balancesTab = page.getByRole('tab', { name: /^(Balances|Assets|Portfolio)$/i });
const openOrdersTab = page.getByRole('tab', { name: /^(Open orders|Active orders)$/i });
const historyTab = page.getByRole('tab', { name: /^(Order history|Trade history|Filled orders)$/i });

let balancesRows = [];
let openOrderRows = [];
let orderHistoryRows = [];
if (await safeCount(balancesTab) > 0) {
  await balancesTab.first().click();
  await page.waitForTimeout(500);
  balancesRows = await safeRows(page.getByRole('row'), 50);
}
if (await safeCount(openOrdersTab) > 0) {
  await openOrdersTab.first().click();
  await page.waitForTimeout(500);
  openOrderRows = await safeRows(page.getByRole('row'), 50);
}
if (await safeCount(historyTab) > 0) {
  await historyTab.first().click();
  await page.waitForTimeout(500);
  orderHistoryRows = await safeRows(page.getByRole('row'), 50);
}
return {
  job_type: 'portfolio_sync',
  authenticated: true,
  session_expired: false,
  landmarks: health.landmarks,
  available_text: availableText,
  balances_rows: balancesRows,
  open_order_rows: openOrderRows,
  order_history_rows: orderHistoryRows,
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
if (health.session_expired) {{
  return {{ job_type: 'prepare_order', ok: false, session_expired: true, error: 'Session expired', landmarks: health.landmarks }};
}}
const pairText = await safeText(page.getByRole('button', {{ name: 'Currency pair selector' }}));
if (!pairText.toUpperCase().includes({json.dumps(pair_u)})) {{
  return {{
    job_type: 'prepare_order',
    ok: false,
    error: 'Pair mismatch: displayed ' + pairText + ' != expected ' + {json.dumps(pair_u)},
    landmarks: health.landmarks,
  }};
}}

const sel = await selectAndVerifyOrderForm({json.dumps(side_title)}, {json.dumps(type_title)});
if (!sel.ok) {{
  return {{ job_type: 'prepare_order', ok: false, error: sel.error, landmarks: health.landmarks }};
}}
const form = sel.form;

let limitPriceInputValue = '';
if ({json.dumps(limit_price)} !== null && {json.dumps(type_title)} === 'Limit') {{
  const limitInput = await findLimitPriceInput(form);
  if (!limitInput) {{
    return {{ job_type: 'prepare_order', ok: false, error: 'Limit price input missing or ambiguous', landmarks: health.landmarks }};
  }}
  if (!(await limitInput.isDisabled().catch(() => true))) {{
    await limitInput.fill(String({json.dumps(limit_price)}));
  }}
  limitPriceInputValue = await limitInput.inputValue().catch(() => '');
}} else if ({json.dumps(type_title)} === 'Limit') {{
  const limitInput = await findLimitPriceInput(form);
  if (limitInput) limitPriceInputValue = await limitInput.inputValue().catch(() => '');
}}

const quoteInput = form.getByLabel('Quote currency');
const baseInput = form.getByLabel('Base currency');
let filledField = 'none';
if ({json.dumps(quote_amount)} !== null && await safeCount(quoteInput) > 0 && !(await quoteInput.isDisabled().catch(() => true))) {{
  await quoteInput.fill(String({json.dumps(quote_amount)}));
  filledField = 'quote_currency';
}} else if ({json.dumps(base_quantity)} !== null && await safeCount(baseInput) > 0 && !(await baseInput.isDisabled().catch(() => true))) {{
  await baseInput.fill(String({json.dumps(base_quantity)}));
  filledField = 'base_currency';
}}
await page.waitForTimeout(500);

const [quantityText, referencePriceText, executionText, tifText, amountText, feeText, availableText, errorBanner] = await Promise.all([
  safeText(form.getByRole('group', {{ name: 'Quantity' }})),
  safeText(form.getByRole('group', {{ name: 'Reference price' }})),
  safeText(form.getByRole('group', {{ name: 'Execution' }})),
  safeText(form.getByRole('group', {{ name: 'Time in force' }})),
  safeText(form.getByRole('group', {{ name: 'Amount' }})),
  safeText(form.getByRole('group', {{ name: /Fee|Est\\. fee|Estimated fee|Maker fee|Taker fee/i }})),
  safeText(form.getByRole('group', {{ name: 'Available' }})),
  safeText(page.getByRole('alert')),
]);

// IMPORTANT: Preview only. NEVER clicks submit/login/buy/sell confirmation CTA.
const regionButtons = await form.getByRole('button').allInnerTexts().catch(() => []);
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
  session_expired: health.session_expired,
  landmarks: health.landmarks,
  preview: {{
    quantity_text: quantityText,
    reference_price_text: referencePriceText || limitPriceInputValue,
    execution_text: executionText,
    time_in_force_text: tifText,
    amount_text: amountText,
    fee_text: feeText,
    available_text: availableText,
    error_banner: errorBanner,
    submit_button_label: ctaCandidate,
    authenticated: health.authenticated,
    session_expired: health.session_expired,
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

    Verifies exact pair, authenticated session, absence of UI drift, verified side/type tabs,
    absence of error alerts, slippage bound, and clicks ONLY the matched order-form submit button
    (never withdraw/send/transfer/login). Returns structured Open orders & Order history rows.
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
if (!health.authenticated || health.session_expired) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', session_expired: health.session_expired, error: 'Not authenticated' }};
}}
const missing = Object.entries(health.landmarks).filter(([, v]) => !v).map(([k]) => k);
if (missing.length > 0) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'UI drift detected: ' + missing.join(', ') }};
}}
const pairText = await safeText(page.getByRole('button', {{ name: 'Currency pair selector' }}));
if (!pairText.toUpperCase().includes({json.dumps(pair_u)})) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'Pair mismatch: ' + pairText }};
}}

const sel = await selectAndVerifyOrderForm({json.dumps(side_title)}, {json.dumps(type_title)});
if (!sel.ok) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: sel.error }};
}}
const form = sel.form;

let limitVal = '';
if ({json.dumps(limit_price)} !== null && {json.dumps(type_title)} === 'Limit') {{
  const limitInput = await findLimitPriceInput(form);
  if (!limitInput) {{
    return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'Limit price input missing or ambiguous' }};
  }}
  await limitInput.fill(String({json.dumps(limit_price)}));
  limitVal = await limitInput.inputValue().catch(() => '');
}}
const quoteInput = form.getByLabel('Quote currency');
await quoteInput.fill(String({json.dumps(expected_quote_amount)}));
await page.waitForTimeout(600);

const [qtyText, refPriceText, amountText, feeText, errorBanner] = await Promise.all([
  safeText(form.getByRole('group', {{ name: 'Quantity' }})),
  safeText(form.getByRole('group', {{ name: 'Reference price' }})),
  safeText(form.getByRole('group', {{ name: 'Amount' }})),
  safeText(form.getByRole('group', {{ name: /Fee|Est\\. fee|Estimated fee|Maker fee|Taker fee/i }})),
  safeText(page.getByRole('alert')),
]);
if (errorBanner) {{
  return {{ job_type: 'submit_and_verify', ok: false, status: 'REJECTED', error: 'Form error: ' + errorBanner }};
}}
const priceSource = refPriceText || limitVal;
const priceMatch = priceSource.replace(/,/g, '').match(/\\d+(\\.\\d+)?/);
const parsedRef = priceMatch ? parseFloat(priceMatch[0]) : 0;
const expectedRef = {json.dumps(expected_reference_price)};
if (parsedRef > 0 && expectedRef > 0) {{
  const slipPct = Math.abs(parsedRef - expectedRef) / expectedRef * 100;
  if (slipPct > {json.dumps(max_slippage_pct)}) {{
    return {{ job_type: 'submit_and_verify', ok: false, status: 'BLOCKED', error: 'Slippage exceeded: ' + slipPct.toFixed(3) + '%' }};
  }}
}}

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

const confirmBtn = page.getByRole('dialog').getByRole('button', {{ name: targetRe }});
if (await safeCount(confirmBtn) > 0) {{
  const confirmLabel = (await confirmBtn.first().innerText().catch(() => '')).trim();
  if (!forbiddenRe.test(confirmLabel)) {{
    await confirmBtn.first().click();
    await page.waitForTimeout(1500);
  }}
}}

const openTab = page.getByRole('tab', {{ name: /^(Open orders|Active orders)$/i }});
const histTab = page.getByRole('tab', {{ name: /^(Order history|Trade history|Filled orders)$/i }});
let openOrderRows = [];
let orderHistoryRows = [];
if (await safeCount(openTab) > 0) {{
  await openTab.first().click();
  await page.waitForTimeout(600);
  openOrderRows = await safeRows(page.getByRole('row'), 30);
}}
if (await safeCount(histTab) > 0) {{
  await histTab.first().click();
  await page.waitForTimeout(600);
  orderHistoryRows = await safeRows(page.getByRole('row'), 30);
}}

return {{
  job_type: 'submit_and_verify',
  ok: true,
  status: 'SUBMITTED_CHECK_REQUIRED',
  clicked_button: matchedLabel,
  pair: {json.dumps(pair_u)},
  side: {json.dumps(side_title.upper())},
  preview: {{ quantity_text: qtyText, reference_price_text: priceSource, amount_text: amountText, fee_text: feeText }},
  open_order_rows: openOrderRows,
  order_history_rows: orderHistoryRows,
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
if (!health.authenticated || health.session_expired) {{
  return {{ job_type: 'reconcile_timeout', ok: false, session_expired: health.session_expired, error: 'Not authenticated' }};
}}
let openOrderRows = [];
let orderHistoryRows = [];
const openTab = page.getByRole('tab', {{ name: /^(Open orders|Active orders)$/i }});
const histTab = page.getByRole('tab', {{ name: /^(Order history|Trade history|Filled orders)$/i }});
if (await safeCount(openTab) > 0) {{
  await openTab.first().click();
  await page.waitForTimeout(600);
  openOrderRows = await safeRows(page.getByRole('row'), 50);
}}
if (await safeCount(histTab) > 0) {{
  await histTab.first().click();
  await page.waitForTimeout(600);
  orderHistoryRows = await safeRows(page.getByRole('row'), 50);
}}
return {{
  job_type: 'reconcile_timeout',
  ok: true,
  pair: {json.dumps(pair.upper())},
  side: {json.dumps(side.upper())},
  expected_quote_amount: {json.dumps(expected_quote_amount)},
  open_order_rows: openOrderRows,
  order_history_rows: orderHistoryRows,
  checked_at: new Date().toISOString(),
}};
"""
    )
    assert_webview_compatible(script)
    return script.strip()
