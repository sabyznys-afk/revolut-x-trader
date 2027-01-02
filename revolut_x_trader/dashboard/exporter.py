"""Exports a sanitized, read-only static dashboard snapshot for GitHub Pages.

Writes:
- docs/dashboard_data.json  (sanitized state; zero secrets, zero local filesystem paths)
- docs/index.html           (standalone read-only Phase 3.2 Macro & Geopolitical Event Dashboard)
"""

import json
import re
from pathlib import Path
from typing import Any

from revolut_x_trader.browser.bridge import OPEN_JOB_STATUSES
from revolut_x_trader.config import AppConfig
from revolut_x_trader.dashboard.view import build_intelligence_view
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.evaluation.evaluator import PerformanceEvaluator
from revolut_x_trader.models import utc_now_iso
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

# A drive path with either slash. Folder names may contain spaces; "https://" is no drive because a letter precedes its last one.
_WIN_PATH_RE = re.compile(r"""(?<![A-Za-z])[A-Za-z]:[\\/](?:[^\\/\s"']+(?: [^\\/\s"']+)*[\\/])*[^\s"']*""")
_UNIX_HOME_RE = re.compile(r"/(?:home|Users)/[^\s\"']+")


def _sanitize_value(obj: Any) -> Any:
    """Recursively strip local absolute filesystem paths and ensure JSON-safe data."""
    if isinstance(obj, str):
        s = _WIN_PATH_RE.sub("<local-path>", obj)
        s = _UNIX_HOME_RE.sub("<local-path>", s)
        return s
    if isinstance(obj, list):
        return [_sanitize_value(x) for x in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in (
                "script_path",
                "database_path",
                "emergency_stop_file",
                "log_file",
                "audit_log_file",
                "lock_file",
                "pid",
                "command",
                "pending_dir",
                "inbox_dir",
                "pending_job_dir",
                "result_inbox_dir",
            ):
                continue
            out[k] = _sanitize_value(v)
        return out
    return obj


STATIC_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Revolut X Macro & Geopolitical Event Trader (Read-Only Snapshot)</title>
  <style>
    :root {
      --bg: #0b0e14; --panel: #131924; --border: #253046; --text: #e6ecf5;
      --muted: #8a9ab5; --green: #22c55e; --red: #ef4444; --amber: #f59e0b; --blue: #38bdf8; --purple: #a78bfa;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); font-size: 13px; }
    header { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 20px; background: #0f141e; border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10; flex-wrap: wrap; }
    .brand { font-weight: 700; font-size: 15px; }
    .banner { background: rgba(245,158,11,.12); border-bottom: 1px solid rgba(245,158,11,.35); color: #fcd34d; padding: 7px 20px; font-size: 12px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 10px; font-weight: 700; border: 1px solid var(--border); background: #1a2232; letter-spacing: 0.3px; }
    .badge.ok { color: var(--green); border-color: rgba(34,197,94,.45); }
    .badge.bad { color: var(--red); border-color: rgba(239,68,68,.55); }
    .badge.warn { color: var(--amber); border-color: rgba(245,158,11,.5); }
    .badge.info { color: var(--blue); border-color: rgba(56,189,248,.45); }
    .badge.sim { color: var(--purple); border-color: rgba(167,139,250,.5); }
    .fact-tag { color: var(--green); border-color: rgba(34,197,94,.45); }
    .est-tag { color: var(--amber); border-color: rgba(245,158,11,.55); }
    main { display: grid; grid-template-columns: repeat(12, 1fr); gap: 12px; padding: 14px 20px 30px; max-width: 1440px; margin: 0 auto; }
    section { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; overflow: hidden; }
    .span-4 { grid-column: span 4; } .span-6 { grid-column: span 6; } .span-8 { grid-column: span 8; } .span-12 { grid-column: span 12; }
    @media (max-width: 1100px) { .span-4, .span-6, .span-8 { grid-column: span 12; } }
    h2 { margin: 0 0 10px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid rgba(37,48,70,.6); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    .kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin-bottom: 8px; }
    .card { background: #0f1520; border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
    .card .lbl { color: var(--muted); font-size: 10px; text-transform: uppercase; }
    .card .val { font-size: 14px; font-weight: 700; margin-top: 2px; }
    .thesis-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 10px; }
    .role-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
    .prob-bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin: 6px 0; background: #1d2638; }
    .notice { background: rgba(245,158,11,.10); border: 1px solid rgba(245,158,11,.35); color: #fcd34d; padding: 6px 10px; border-radius: 6px; font-size: 11px; margin-bottom: 10px; }
    .muted { color: var(--muted); }
    .scroll { max-height: 290px; overflow-y: auto; }
    a { color: var(--blue); text-decoration: none; }
    a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <header>
    <div class="brand">REVOLUT X TRADER — AI Macro & Geopolitical Event System (PAPER_NEWS_MACRO_V1)</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <span class="badge warn">READ-ONLY SNAPSHOT</span>
      <span id="modeBadge" class="badge info">MODE: --</span>
      <span id="liveLockBadge" class="badge bad">LIVE: LOCKED</span>
      <span id="fxBadge" class="badge info">EUR/USD: --</span>
    </div>
  </header>
  <div class="banner">
    <span><strong>GitHub Pages Read-Only View:</strong> Sanitized snapshot exported locally. No trading, reset, or LIVE controls exposed online.</span>
    <span id="exportedAt">Exported: --</span>
  </div>

  <main>
    <section class="span-12" style="border-color: rgba(56,189,248,.45);">
      <h2>
        <span>1. Global Event Intelligence & Lifecycle Timeline <span class="badge fact-tag">VERIFIED FACTS / SOURCES</span></span>
        <span class="muted" id="newsCount">0 events</span>
      </h2>
      <div class="scroll">
        <table>
          <thead><tr><th>Event / Headline</th><th>Lifecycle & Rev</th><th>Verification / Reliability</th><th>Impact & Assets</th><th>Independent Origins</th><th>Event vs Published</th></tr></thead>
          <tbody id="macroEventsTable"></tbody>
        </table>
      </div>
    </section>

    <section class="span-12" style="border-color: rgba(245,158,11,.45);">
      <h2>
        <span>2. AI Investment Analysis & 6-Role Committee <span class="badge est-tag">AI ESTIMATES — NOT GUARANTEED</span></span>
        <span class="muted" id="thesisCount">0 theses</span>
      </h2>
      <div class="notice" id="macroDisclaimer">All scenario probabilities, return projections, and expected values are AI estimates, distinct from verified factual source text.</div>
      <div class="thesis-grid" id="thesisCards"></div>
    </section>

    <section class="span-12" style="border-color: rgba(167,139,250,.45);">
      <h2>
        <span>3. Dual Paper Portfolios — PAPER_NEWS_MACRO_V1 (7-Day Forward Test)</span>
        <span class="muted" id="dpSession">--</span>
      </h2>
      <div class="kv" style="grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap:12px;">
        <div class="card" id="dpLargeCard"></div>
        <div class="card" id="dpSmallCard"></div>
      </div>
      <table style="margin-top:10px;">
        <thead><tr><th>Metric</th><th>PAPER LARGE (€10,000)</th><th>PAPER SMALL (€500)</th></tr></thead>
        <tbody id="dpCompareTable"></tbody>
      </table>
    </section>

    <section class="span-12">
      <h2><span>4. AI Decision History</span><span class="muted" id="decisionCount">0</span></h2>
      <div class="scroll">
        <table>
          <thead><tr><th>Time (UTC)</th><th>Account</th><th>Pair / Side</th><th>Decision</th><th>Event / Thesis</th><th>Alloc / Fees / Risk</th><th>Reasoning</th></tr></thead>
          <tbody id="decisionHistoryTable"></tbody>
        </table>
      </div>
    </section>

    <section class="span-4">
      <h2><span>Secondary Technical Context</span><span id="outlookRegime" class="badge">NEUTRAL</span></h2>
      <div class="kv">
        <div class="card"><div class="lbl">Ollama Status</div><div class="val" id="ollamaStatus">--</div></div>
        <div class="card"><div class="lbl">AI Calls / Cache</div><div class="val" id="aiCalls">--</div></div>
      </div>
      <table>
        <thead><tr><th>Pair</th><th>Trend</th><th>RSI</th><th>ATR / Conflicts</th></tr></thead>
        <tbody id="techTable"></tbody>
      </table>
    </section>

    <section class="span-8">
      <h2><span>Revolut X Browser Market Observations</span><span id="driftBadge" class="badge ok">UI: OK</span></h2>
      <table>
        <thead><tr><th>Pair</th><th>Last Price</th><th>Spread</th><th>24h</th><th>Bid/Ask Depth</th><th>Timestamp</th></tr></thead>
        <tbody id="snapshotTable"></tbody>
      </table>
    </section>

    <section class="span-12">
      <h2><span>Safety Locks & Repository Links</span><span class="badge ok">WITHDRAWALS: HARD BLOCKED</span></h2>
      <div id="liveBlockers" class="muted"></div>
      <div class="muted" style="margin-top:8px;">
        Source: <a href="https://github.com/sabyznys-afk/revolut-x-trader" target="_blank" rel="noopener">github.com/sabyznys-afk/revolut-x-trader</a> ·
        Refresh locally with <code>python run_bot.py export-dashboard-pages</code>.
      </div>
    </section>
    <div id="intel" style="display:contents"></div>
  </main>

<script src="./intel.js"></script>
<script>
const fmt = (n, d=2) => (n === null || n === undefined || isNaN(n)) ? '--' : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d});
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const sym = pair => String(pair || '').endsWith('-EUR') ? '€' : '$';

function sparkSvg(curve, color) {
  if (!curve || curve.length < 2) return '<div class="muted" style="font-size:10px;margin-top:6px;">Equity curve collecting forward cycles...</div>';
  const vals = curve.map(p => Number(p.equity_eur || 0));
  const min = Math.min(...vals), max = Math.max(...vals);
  const span = (max - min) || 1;
  const pts = vals.map((v, i) => `${(i / (vals.length - 1) * 260).toFixed(1)},${(38 - ((v - min) / span) * 32).toFixed(1)}`).join(' ');
  return `<svg width="260" height="42" viewBox="0 0 260 42" style="margin-top:6px"><polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/></svg>`;
}

function statusClass(label) {
  const s = String(label || '').toUpperCase();
  if (s.includes('SIMULATED') || s.includes('STRONG_BUY')) return 'sim';
  if (s === 'EXECUTED' || s === 'CONFIRMED' || s === 'ACTIVE' || s === 'BUY') return 'ok';
  if (s.includes('PARTIAL') || s.includes('OPEN') || s === 'ANALYZED' || s === 'ACTIVE_THESIS') return 'info';
  if (s.includes('UNRECONCILED') || s.includes('REJECT') || s.includes('BLOCKED') || s.includes('RETRACT') || s.includes('EXIT')) return 'bad';
  return 'warn';
}

async function loadSnapshot() {
  const data = await fetch('./dashboard_data.json', {cache: 'no-store'}).then(r => r.json());
  const sys = data.system || {};
  const macro = data.macro_intelligence || {};
  const dp = data.dual_paper || {};
  const fx = dp.fx_status || {};
  const sess = dp.session || {};
  const accts = dp.accounts || {};

  document.getElementById('exportedAt').textContent = 'Exported: ' + String(data.exported_at || '').replace('T', ' ').slice(0, 19) + ' UTC';
  document.getElementById('modeBadge').textContent = 'MODE: ' + (sys.active_mode || 'RESEARCH');
  document.getElementById('liveLockBadge').textContent = sys.live_can_activate ? 'LIVE: CONFIGURED' : 'LIVE: LOCKED';
  const fxb = document.getElementById('fxBadge');
  fxb.textContent = fx.available ? `EUR/USD ${fmt(fx.rate, 4)} (${fx.source})` : 'EUR/USD UNAVAILABLE';
  fxb.className = 'badge ' + (fx.available ? 'ok' : 'bad');

  const evs = macro.events || (data.news && data.news.events) || [];
  document.getElementById('newsCount').textContent = `${evs.length} events`;
  document.getElementById('macroEventsTable').innerHTML = evs.map(e => {
    const origins = (e.independent_origins && e.independent_origins.length ? e.independent_origins : e.corroborating_sources || []);
    return `
      <tr>
        <td><b>${esc(e.headline)}</b><div class="muted" style="font-size:10px;">${esc(e.id)}</div></td>
        <td><span class="badge ${statusClass(e.retracted ? 'RETRACTED' : e.lifecycle_state)}">${esc(e.retracted ? 'RETRACTED' : (e.lifecycle_state || 'DETECTED'))}</span> <span class="muted">rev ${e.revision||1}</span></td>
        <td><span class="badge ${e.confirmed ? 'ok' : 'warn'}">${e.confirmed ? 'CONFIRMED' : 'UNVERIFIED'}</span> ${fmt(e.source_reliability,2)}</td>
        <td><span class="badge ${e.expected_impact === 'HIGH' ? 'bad' : e.expected_impact === 'MEDIUM' ? 'warn' : ''}">${esc(e.expected_impact)}</span> ${esc((e.affected_assets || []).join(', '))}</td>
        <td class="muted">${esc(origins.join(', '))}</td>
        <td class="muted" style="font-size:11px;">Ev: ${esc((e.actual_event_at||'Unknown').slice(0,16))}<br/>Pub: ${esc((e.published_at||e.occurred_at||'').slice(0,16))}Z${e.timestamp_estimated ? ' (unreliable date)' : ''}</td>
      </tr>`;
  }).join('') || '<tr><td colspan="6" class="muted">No events exported yet.</td></tr>';

  if (macro.disclaimer) document.getElementById('macroDisclaimer').textContent = macro.disclaimer;
  const theses = macro.theses || [];
  document.getElementById('thesisCount').textContent = `${theses.length} theses`;
  document.getElementById('thesisCards').innerHTML = theses.slice(0, 8).map(t => {
    const bp = Number(t.bull_scenario?.probability_pct || 0);
    const mp = Number(t.base_scenario?.probability_pct || 0);
    const rp = Number(t.bear_scenario?.probability_pct || 0);
    const reviews = (t.committee_reviews || []).map(rv => `<span class="badge ${rv.stance==='BULLISH'?'ok':(rv.stance==='BEARISH'||rv.stance==='REJECT'?'bad':'warn')}">${esc(rv.role)}: ${esc(rv.stance)}</span>`).join('');
    return `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <span><b>${esc(t.pair || t.selected_asset || 'NO ASSET')}</b> <span class="badge ${statusClass(t.committee_decision)}">${esc(t.committee_decision)}</span> <span class="badge est-tag">AI ESTIMATE</span></span>
          <span class="muted" style="font-size:10px;">${esc(t.model_used)} · ${esc(t.expected_horizon_hours)}h</span>
        </div>
        <div style="margin:5px 0;font-weight:600;">${esc(t.main_catalyst)}</div>
        <div class="muted" style="font-size:11px;">${esc(t.thesis_summary)}</div>
        <div class="prob-bar"><div style="width:${bp}%;background:var(--green)"></div><div style="width:${mp}%;background:var(--blue)"></div><div style="width:${rp}%;background:var(--red)"></div></div>
        <div class="muted" style="font-size:10px;">Bull ${fmt(bp,0)}% (${fmt(t.bull_scenario?.expected_return_pct,1)}%) · Base ${fmt(mp,0)}% · Bear ${fmt(rp,0)}% (${fmt(t.bear_scenario?.expected_return_pct,1)}%) · Net EV: <b>${fmt(t.net_expected_value_pct,3)}%</b></div>
        <div style="font-size:11px;margin-top:5px;"><span class="badge bad">COUNTER</span> ${esc(t.counter_thesis || 'None')}</div>
        ${reviews ? `<div class="role-row">${reviews}</div>` : ''}
      </div>`;
  }).join('') || '<div class="muted">No AI investment theses exported yet.</div>';

  document.getElementById('dpSession').textContent = `Session ${sess.id || '--'} · ${String(sess.started_at||'').slice(0,10)} → ${String(sess.ends_at||'').slice(0,10)}`;
  function renderAcct(id, a, color) {
    if (!a) return;
    document.getElementById(id).innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;"><b>${esc(a.label || a.account_id)}</b><span class="badge sim">ISOLATED EUR LEDGER</span></div>
      <div style="font-size:19px;font-weight:800;margin:4px 0;">€${fmt(a.current_equity_eur)} <span class="badge ${a.total_net_pnl_eur >= 0 ? 'ok' : 'bad'}">${a.return_pct >= 0 ? '+' : ''}${fmt(a.return_pct, 3)}%</span></div>
      <div class="muted" style="font-size:11px;">Cash: €${fmt(a.available_cash_eur)} · Invested: €${fmt(a.invested_capital_eur)} · Fees: €${fmt(a.trading_fees_eur, 4)} · Trades: ${a.trade_count} · Skipped: ${a.skipped_decisions_count}</div>
      ${sparkSvg(a.equity_curve, color)}
    `;
  }
  renderAcct('dpLargeCard', accts.PAPER_LARGE, '#38bdf8');
  renderAcct('dpSmallCard', accts.PAPER_SMALL, '#a78bfa');
  document.getElementById('dpCompareTable').innerHTML = ((dp.comparison && dp.comparison.table) || []).map(r =>
    `<tr><td><b>${esc(r.metric)}</b></td><td>${esc(r.PAPER_LARGE)}</td><td>${esc(r.PAPER_SMALL)}</td></tr>`
  ).join('');

  const dh = macro.decision_history || [];
  document.getElementById('decisionCount').textContent = `${dh.length} records`;
  document.getElementById('decisionHistoryTable').innerHTML = dh.map(d => `
    <tr>
      <td class="muted" style="font-size:11px;">${esc(String(d.created_at||'').slice(0,19).replace('T',' '))}</td>
      <td><span class="badge sim">${esc(d.account_id)}</span></td>
      <td><b>${esc(d.pair)}</b> ${esc(d.side)}</td>
      <td><span class="badge ${statusClass(d.decision)}">${esc(d.decision)}</span></td>
      <td class="muted" style="font-size:10px;">${esc(d.event_id||'--')}<br/>${esc(d.thesis_id||'--')}</td>
      <td class="muted" style="font-size:11px;">€${fmt(d.executable_allocation_eur)} / €${fmt(d.estimated_fee_eur,3)} / €${fmt(d.risk_eur)}</td>
      <td class="muted">${esc(d.reason)}</td>
    </tr>`).join('') || '<tr><td colspan="7" class="muted">No decision records exported.</td></tr>';

  document.getElementById('outlookRegime').textContent = ((data.outlook||{}).outlook||{}).regime || 'NEUTRAL';
  document.getElementById('ollamaStatus').textContent = sys.ollama_status || 'UNKNOWN';
  document.getElementById('aiCalls').textContent = `${sys.ai_calls_local || 0} / ${sys.ai_calls_skipped_cache || 0}`;
  document.getElementById('techTable').innerHTML = Object.values((data.outlook||{}).technicals||{}).map(t => `
    <tr><td><b>${esc(t.pair)}</b></td><td>${esc(t.trend)}</td><td>${fmt(t.rsi_14,1)}</td><td class="muted">${fmt(t.atr_pct,2)}% · ${esc((t.conflicts||[]).join(', ')||'OK')}</td></tr>`
  ).join('') || '<tr><td colspan="4" class="muted">No indicator data exported.</td></tr>';

  document.getElementById('driftBadge').textContent = sys.ui_drift_detected ? 'UI DRIFT DETECTED' : 'UI SELECTORS: OK';
  document.getElementById('snapshotTable').innerHTML = Object.values((data.portfolio||{}).latest_browser_snapshots||{}).map(s => `
    <tr><td><b>${esc(s.pair)}</b></td><td>${sym(s.pair)}${fmt(s.last_price, s.last_price<10?4:2)}</td><td>${s.spread_pct!==null&&s.spread_pct!==undefined?fmt(s.spread_pct,3)+'%':'--'}</td><td>${s.change_24h_pct!==null&&s.change_24h_pct!==undefined?fmt(s.change_24h_pct,2)+'%':'--'}</td><td class="muted">${s.bid_depth_pct?fmt(s.bid_depth_pct,1)+'%/'+fmt(s.ask_depth_pct,1)+'%':'--'}</td><td class="muted">${esc((s.timestamp||'').slice(0,19).replace('T',' '))}Z</td></tr>`
  ).join('') || '<tr><td colspan="6" class="muted">No observations exported.</td></tr>';

  const blockers = sys.live_activation_blockers || [];
  document.getElementById('liveBlockers').innerHTML = blockers.length
    ? '<b>LIVE Mode Locked:</b> ' + blockers.map(esc).join(' · ')
    : 'LIVE risk limits configured locally.';
  window.renderIntel(data.intelligence_view);
}
loadSnapshot();
</script>
</body>
</html>
"""


def export_static_dashboard(config: AppConfig, out_dir: Path | str | None = None) -> dict[str, str]:
    target = Path(out_dir) if out_dir else config.resolve_path("docs")
    target.mkdir(parents=True, exist_ok=True)

    db = Database(config.resolve_path(config.storage.database_path))
    risk = RiskManager(config, db)
    evaluator = PerformanceEvaluator(db)
    dual = DualPaperEngine(config, db)

    stopped, stop_reason = risk.is_emergency_stopped()
    orders = db.list_orders(limit=100)
    enriched_orders = []
    # The public snapshot never carries real-account orders.
    orders = [o for o in orders if o.is_simulated or o.mode == "PAPER"]
    for o in orders:
        d = o.model_dump()
        if o.lifecycle_state == "TIMEOUT_UNRECONCILED":
            d["display_badge"] = "UNRECONCILED"
        elif o.is_simulated or o.mode == "PAPER":
            d["display_badge"] = f"SIMULATED · {o.status}"
        else:
            d["display_badge"] = o.status
        enriched_orders.append(d)

    raw_outlook = db.get_state("latest_outlook_json", "")
    raw_tech = db.get_state("latest_technicals_json", "{}")
    snaps: dict[str, Any] = {}
    for pair in config.allowed_pairs:
        s = db.get_latest_snapshot(pair)
        if s:
            # Balances and sign-in state belong to the user's account, not to a public page.
            snaps[pair] = s.model_dump(exclude={"available_quote_balance", "authenticated"})

    news_events = db.list_recent_news_events("1970-01-01", limit=30)
    analyses = db.list_event_analyses(limit=30)
    theses = db.list_investment_theses(limit=30)
    large_decs = db.list_paper_decisions("PAPER_LARGE", limit=20)
    small_decs = db.list_paper_decisions("PAPER_SMALL", limit=20)
    decision_history = sorted(
        [d.model_dump() for d in (*large_decs, *small_decs)],
        key=lambda x: str(x.get("created_at", "")),
        reverse=True,
    )[:30]

    payload = {
        "exported_at": utc_now_iso(),
        "snapshot_type": "READ_ONLY_GITHUB_PAGES",
        "system": {
            "active_mode": db.get_state("active_mode", config.mode),
            "emergency_stop": stopped,
            "emergency_stop_reason": stop_reason,
            "live_can_activate": config.can_enable_live_mode(),
            "live_activation_blockers": config.live_activation_blockers(),
            "live_suspended": db.get_state("live_suspended", "false") == "true",
            "allow_withdrawals": False,
            "ui_drift_detected": db.get_state("ui_drift_detected", "false") == "true",
            "reconciliation_status": db.get_state("reconciliation_status", "NEVER_SYNCED"),
            "ollama_status": db.get_state("ollama_status", "UNKNOWN"),
            "ai_calls_local": int(db.get_state("ai_calls_local", "0") or 0),
            "ai_calls_skipped_cache": int(db.get_state("ai_calls_skipped_cache", "0") or 0),
            "pending_browser_jobs": len(db.list_browser_jobs(200, statuses=OPEN_JOB_STATUSES)),
            "order_counts": {
                "pending": len([o for o in orders if o.status in ("PREPARED", "SUBMITTED", "OPEN", "PARTIALLY_FILLED")]),
                "filled": len([o for o in orders if o.status == "FILLED"]),
                "failed": len([o for o in orders if o.status in ("REJECTED", "BLOCKED")]),
                "unreconciled": len([o for o in orders if o.lifecycle_state == "TIMEOUT_UNRECONCILED"]),
            },
        },
        "news": {"events": [e.model_dump() for e in news_events]},
        "macro_intelligence": {
            "strategy_name": config.dual_paper.strategy_name,
            "disclaimer": "Verified facts come from primary/corroborated sources. Scenario probabilities, return forecasts, and EV values are AI estimates, NOT guaranteed outcomes.",
            "events": [e.model_dump() for e in news_events],
            "event_lifecycles": {e.id: db.list_event_lifecycle(e.id) for e in news_events[:20]},
            "analyses": [a.model_dump() for a in analyses],
            "theses": [t.model_dump() for t in theses],
            "decision_history": decision_history,
        },
        "outlook": {
            "outlook": json.loads(raw_outlook) if raw_outlook else {"regime": "NEUTRAL", "confidence": 0.5, "summary": ""},
            "technicals": json.loads(raw_tech) if raw_tech else {},
        },
        "signals": {"signals": [s.model_dump() for s in db.list_signals(limit=25)]},
        "portfolio": {
            "latest_browser_snapshots": snaps,
        },
        "trades": {
            "orders": enriched_orders,
            "summary": evaluator.summary_stats(),
        },
        "dual_paper": dual.get_comparison_summary(),
        "intelligence_view": build_intelligence_view(config, db, dual),
    }

    sanitized = _sanitize_value(payload)
    json_path = target / "dashboard_data.json"
    html_path = target / "index.html"
    json_path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path.write_text(STATIC_HTML, encoding="utf-8")
    renderer = Path(__file__).resolve().parent / "intel.js"
    (target / "intel.js").write_text(renderer.read_text(encoding="utf-8"), encoding="utf-8")
    return {"html": str(html_path), "json": str(json_path)}
