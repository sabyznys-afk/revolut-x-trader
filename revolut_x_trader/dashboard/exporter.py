"""Exports a sanitized, read-only static dashboard snapshot for GitHub Pages.

Writes:
- docs/dashboard_data.json  (sanitized state; zero secrets, zero local filesystem paths)
- docs/index.html           (standalone read-only Phase 3 Dual Paper & Trading Dashboard)
"""

import json
import re
from pathlib import Path
from typing import Any

from revolut_x_trader.config import AppConfig
from revolut_x_trader.engine.dual_paper import DualPaperEngine
from revolut_x_trader.evaluation.evaluator import PerformanceEvaluator
from revolut_x_trader.models import utc_now_iso
from revolut_x_trader.risk.guardrails import RiskManager
from revolut_x_trader.storage.db import Database

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"']+")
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
            if k in ("script_path", "database_path", "emergency_stop_file", "log_file", "audit_log_file"):
                continue
            out[k] = _sanitize_value(v)
        return out
    return obj


STATIC_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Revolut X Trader — Dual Paper Dashboard (Read-Only Snapshot)</title>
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
    .muted { color: var(--muted); }
    .scroll { max-height: 280px; overflow-y: auto; }
    a { color: var(--blue); text-decoration: none; }
    a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <header>
    <div class="brand">REVOLUT X TRADER — Dual Paper & Trading Dashboard</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <span class="badge warn">READ-ONLY SNAPSHOT</span>
      <span id="modeBadge" class="badge info">MODE: --</span>
      <span id="liveLockBadge" class="badge bad">LIVE: LOCKED</span>
      <span id="fxBadge" class="badge info">EUR/USD: --</span>
    </div>
  </header>
  <div class="banner">
    <span><strong>GitHub Pages Read-Only View:</strong> Displays exported snapshot data from the local system. No trading, reset, or mode controls are exposed online. LIVE mode remains hard-locked OFF.</span>
    <span id="exportedAt">Exported: --</span>
  </div>

  <main>
    <section class="span-12" style="border-color: rgba(167,139,250,.45);">
      <h2>
        <span>Dual Paper Portfolios — PAPER_TREND_V1 (7-Day Forward Test)</span>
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
      <div class="kv" style="grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap:12px; margin-top:10px;">
        <div class="card"><div class="lbl">PAPER_LARGE Recent Decisions</div><div id="dpLargeActivity" class="muted" style="margin-top:4px;font-size:11px;"></div></div>
        <div class="card"><div class="lbl">PAPER_SMALL Recent Decisions</div><div id="dpSmallActivity" class="muted" style="margin-top:4px;font-size:11px;"></div></div>
      </div>
    </section>

    <section class="span-4">
      <h2><span>AI Outlook & Strategy Regime</span><span id="outlookRegime" class="badge">NEUTRAL</span></h2>
      <div class="kv">
        <div class="card"><div class="lbl">Confidence</div><div class="val" id="outlookConf">--</div></div>
        <div class="card"><div class="lbl">Ollama Status</div><div class="val" id="ollamaStatus">--</div></div>
      </div>
      <p id="outlookSummary" class="muted" style="margin:6px 0 10px;"></p>
      <table>
        <thead><tr><th>Pair</th><th>Trend / Mode</th><th>Score</th><th>RSI</th><th>Conflicts</th></tr></thead>
        <tbody id="techTable"></tbody>
      </table>
    </section>

    <section class="span-8">
      <h2><span>Latest Revolut X Browser Market Observations</span><span id="driftBadge" class="badge ok">UI: OK</span></h2>
      <div class="kv" id="systemKvs"></div>
      <table>
        <thead><tr><th>Pair</th><th>Last Price</th><th>Spread</th><th>24h</th><th>Bid/Ask Depth</th><th>Timestamp</th></tr></thead>
        <tbody id="snapshotTable"></tbody>
      </table>
    </section>

    <section class="span-12">
      <h2><span>Trading Signals</span><span class="muted" id="signalCount">0</span></h2>
      <div class="scroll">
        <table>
          <thead><tr><th>Pair</th><th>Side</th><th>Type</th><th>Entry</th><th>Target</th><th>Stop</th><th>R:R</th><th>Conf</th><th>Status</th><th>Reason</th></tr></thead>
          <tbody id="signalsTable"></tbody>
        </table>
      </div>
    </section>

    <section class="span-6">
      <h2><span>Global News Intelligence</span><span class="muted" id="newsCount">0</span></h2>
      <div class="scroll">
        <table>
          <thead><tr><th>Headline</th><th>Verify</th><th>Impact</th><th>Assets</th><th>Origins</th></tr></thead>
          <tbody id="newsTable"></tbody>
        </table>
      </div>
    </section>

    <section class="span-6">
      <h2><span>Legacy Orders & Trade History</span><span class="muted" id="orderCounts">--</span></h2>
      <div class="scroll">
        <table>
          <thead><tr><th>Pair</th><th>Side</th><th>Badge</th><th>Qty / Filled</th><th>Price</th><th>Fees</th></tr></thead>
          <tbody id="ordersTable"></tbody>
        </table>
      </div>
    </section>

    <section class="span-12">
      <h2><span>Safety Locks & Repository Links</span><span class="badge ok">WITHDRAWALS: HARD BLOCKED</span></h2>
      <div id="liveBlockers" class="muted"></div>
      <div class="muted" style="margin-top:8px;">
        Source: <a href="https://github.com/sabyznys-afk/revolut-x-trader" target="_blank" rel="noopener">github.com/sabyznys-afk/revolut-x-trader</a> ·
        Refresh snapshot locally with <code>python run_bot.py export-dashboard-pages</code>.
      </div>
    </section>
  </main>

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
  if (s.includes('SIMULATED')) return 'sim';
  if (s.includes('FILLED') && !s.includes('PARTIAL')) return 'ok';
  if (s.includes('PARTIAL') || s.includes('OPEN') || s.includes('SUBMITTED')) return 'info';
  if (s.includes('UNRECONCILED') || s.includes('REJECTED') || s.includes('BLOCKED')) return 'bad';
  return 'warn';
}

async function loadSnapshot() {
  const data = await fetch('./dashboard_data.json', {cache: 'no-store'}).then(r => r.json());
  const sys = data.system || {};
  const dp = data.dual_paper || {};
  const fx = dp.fx_status || {};
  const sess = dp.session || {};
  const accts = dp.accounts || {};

  document.getElementById('exportedAt').textContent = 'Exported: ' + String(data.exported_at || '').replace('T', ' ').slice(0, 19) + ' UTC';
  document.getElementById('modeBadge').textContent = 'MODE: ' + (sys.active_mode || 'RESEARCH');
  const lb = document.getElementById('liveLockBadge');
  lb.textContent = sys.live_can_activate ? 'LIVE: CONFIGURED' : 'LIVE: LOCKED';
  lb.className = 'badge ' + (sys.live_can_activate ? 'warn' : 'bad');

  const fxb = document.getElementById('fxBadge');
  fxb.textContent = fx.available ? `EUR/USD ${fmt(fx.rate, 4)} (${fx.source})` : 'EUR/USD UNAVAILABLE';
  fxb.className = 'badge ' + (fx.available ? 'ok' : 'bad');
  document.getElementById('dpSession').textContent = `Session ${sess.id || '--'} · ${String(sess.started_at||'').slice(0,10)} → ${String(sess.ends_at||'').slice(0,10)}`;

  function renderAcct(id, a, color) {
    if (!a) return;
    const rs = a.risk_status || {};
    document.getElementById(id).innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;"><b>${esc(a.label || a.account_id)}</b><span class="badge sim">ISOLATED EUR LEDGER</span></div>
      <div style="font-size:19px;font-weight:800;margin:4px 0;">€${fmt(a.current_equity_eur)} <span class="badge ${a.total_net_pnl_eur >= 0 ? 'ok' : 'bad'}">${a.return_pct >= 0 ? '+' : ''}${fmt(a.return_pct, 3)}%</span></div>
      <div class="muted" style="font-size:11px;">Cash: €${fmt(a.available_cash_eur)} · Invested: €${fmt(a.invested_capital_eur)} · Open: ${a.open_positions_count}/${rs.max_concurrent_positions||3}</div>
      <div class="muted" style="font-size:11px;">Realized: €${fmt(a.realized_pnl_eur)} (Crypto €${fmt(a.realized_crypto_pnl_eur)} / FX €${fmt(a.realized_fx_pnl_eur)}) · Unrealized: €${fmt(a.unrealized_pnl_eur)}</div>
      <div class="muted" style="font-size:11px;">Target risk/trade: €${fmt(rs.target_risk_per_trade_eur)} · Max daily loss: €${fmt(rs.max_daily_loss_eur)} · Fees: €${fmt(a.trading_fees_eur, 4)}</div>
      <div class="muted" style="font-size:11px;">Win rate: ${fmt(a.win_rate_pct,1)}% · PF: ${a.profit_factor ?? '--'} · Max DD: ${fmt(a.max_drawdown_pct,3)}% · Trades: ${a.trade_count} · Skipped: ${a.skipped_decisions_count}</div>
      ${sparkSvg(a.equity_curve, color)}
    `;
  }
  renderAcct('dpLargeCard', accts.PAPER_LARGE, '#38bdf8');
  renderAcct('dpSmallCard', accts.PAPER_SMALL, '#a78bfa');
  document.getElementById('dpCompareTable').innerHTML = ((dp.comparison && dp.comparison.table) || []).map(r =>
    `<tr><td><b>${esc(r.metric)}</b></td><td>${esc(r.PAPER_LARGE)}</td><td>${esc(r.PAPER_SMALL)}</td></tr>`
  ).join('');
  function renderDecs(id, a) {
    const list = (a && a.decisions) || [];
    document.getElementById(id).innerHTML = list.slice(0, 5).map(d =>
      `<div style="margin-top:3px;"><span class="badge ${String(d.decision).startsWith('EXECUTED') ? 'ok' : (String(d.decision).startsWith('SKIPPED') ? 'warn' : '')}">${esc(d.decision)}</span> ${esc(d.pair)} — ${esc(d.reason)}</div>`
    ).join('') || 'No decisions recorded yet.';
  }
  renderDecs('dpLargeActivity', accts.PAPER_LARGE);
  renderDecs('dpSmallActivity', accts.PAPER_SMALL);

  const o = (data.outlook && data.outlook.outlook) || {};
  const rb = document.getElementById('outlookRegime');
  rb.textContent = o.regime || 'NEUTRAL';
  rb.className = 'badge ' + (o.regime === 'BULLISH' ? 'ok' : o.regime === 'BEARISH' ? 'bad' : 'warn');
  document.getElementById('outlookConf').textContent = fmt((o.confidence || 0) * 100, 0) + '%';
  document.getElementById('ollamaStatus').textContent = sys.ollama_status || 'UNKNOWN';
  document.getElementById('outlookSummary').textContent = o.summary || '';
  const techs = (data.outlook && data.outlook.technicals) || {};
  document.getElementById('techTable').innerHTML = Object.values(techs).map(t => `
    <tr>
      <td><b>${esc(t.pair)}</b></td>
      <td><span class="badge ${t.trend === 'BULLISH' ? 'ok' : t.trend === 'BEARISH' ? 'bad' : 'warn'}">${esc(t.trend)}</span> <span class="muted">${esc(t.strategy_mode || '')}</span></td>
      <td>${fmt(t.technical_score, 2)}</td>
      <td>${fmt(t.rsi_14, 1)}</td>
      <td class="muted">${esc((t.conflicts || []).join(', ') || 'None')}</td>
    </tr>`).join('') || '<tr><td colspan="5" class="muted">No indicator data exported.</td></tr>';

  const dbadge = document.getElementById('driftBadge');
  dbadge.textContent = sys.ui_drift_detected ? 'UI DRIFT DETECTED' : 'UI SELECTORS: OK';
  dbadge.className = 'badge ' + (sys.ui_drift_detected ? 'bad' : 'ok');
  document.getElementById('systemKvs').innerHTML = `
    <div class="card"><div class="lbl">Reconciliation</div><div class="val" style="font-size:12px">${esc(sys.reconciliation_status || 'NEVER_SYNCED')}</div></div>
    <div class="card"><div class="lbl">Local AI Calls</div><div class="val">${sys.ai_calls_local || 0}</div></div>
    <div class="card"><div class="lbl">Cache Hits</div><div class="val">${sys.ai_calls_skipped_cache || 0}</div></div>
    <div class="card"><div class="lbl">Pending Browser Jobs</div><div class="val">${sys.pending_browser_jobs || 0}</div></div>
  `;
  const snaps = Object.values((data.portfolio && data.portfolio.latest_browser_snapshots) || {});
  document.getElementById('snapshotTable').innerHTML = snaps.map(s => `
    <tr>
      <td><b>${esc(s.pair)}</b></td>
      <td>${sym(s.pair)}${fmt(s.last_price, s.last_price < 10 ? 4 : 2)}</td>
      <td>${s.spread_pct !== null && s.spread_pct !== undefined ? fmt(s.spread_pct, 3) + '%' : '--'}</td>
      <td>${s.change_24h_pct !== null && s.change_24h_pct !== undefined ? fmt(s.change_24h_pct, 2) + '%' : '--'}</td>
      <td class="muted">${s.bid_depth_pct ? fmt(s.bid_depth_pct,1)+'% / '+fmt(s.ask_depth_pct,1)+'%' : '--'}</td>
      <td class="muted">${esc((s.timestamp || '').slice(0,19).replace('T',' '))}Z</td>
    </tr>`).join('') || '<tr><td colspan="6" class="muted">No market observations exported.</td></tr>';

  const sigs = (data.signals && data.signals.signals) || [];
  document.getElementById('signalCount').textContent = sigs.length + ' signals';
  document.getElementById('signalsTable').innerHTML = sigs.map(s => `
    <tr>
      <td><b>${esc(s.pair)}</b></td>
      <td><span class="badge ${s.side === 'BUY' ? 'ok' : 'bad'}">${esc(s.side)}</span></td>
      <td>${esc(s.order_type)}</td>
      <td>${sym(s.pair)}${fmt(s.entry_price, s.entry_price < 10 ? 4 : 2)}</td>
      <td>${sym(s.pair)}${fmt(s.expected_target, s.entry_price < 10 ? 4 : 2)}</td>
      <td>${sym(s.pair)}${fmt(s.stop_loss, s.entry_price < 10 ? 4 : 2)}</td>
      <td>${fmt(s.expected_risk_reward, 2)}</td>
      <td>${fmt(s.confidence_score*100, 0)}%</td>
      <td>${esc(s.status)}</td>
      <td class="muted">${esc(s.reason)}</td>
    </tr>`).join('') || '<tr><td colspan="10" class="muted">No signals exported.</td></tr>';

  const evs = (data.news && data.news.events) || [];
  document.getElementById('newsCount').textContent = evs.length + ' events';
  document.getElementById('newsTable').innerHTML = evs.map(e => `
    <tr>
      <td>${esc(e.headline)}</td>
      <td><span class="badge ${e.confirmed ? 'ok' : 'warn'}">${e.confirmed ? 'CONFIRMED' : 'UNVERIFIED'}</span></td>
      <td><span class="badge ${e.expected_impact === 'HIGH' ? 'bad' : e.expected_impact === 'MEDIUM' ? 'warn' : ''}">${esc(e.expected_impact)} ${esc(e.sentiment)}</span></td>
      <td>${esc((e.affected_assets || []).join(', '))}</td>
      <td class="muted">${esc(((e.independent_origins && e.independent_origins.length) ? e.independent_origins : e.corroborating_sources || []).join(', '))}</td>
    </tr>`).join('') || '<tr><td colspan="5" class="muted">No news events exported.</td></tr>';

  const oc = sys.order_counts || {};
  document.getElementById('orderCounts').textContent = `Pending: ${oc.pending||0} · Filled: ${oc.filled||0} · Failed: ${oc.failed||0} · Unreconciled: ${oc.unreconciled||0}`;
  const orders = (data.trades && data.trades.orders) || [];
  document.getElementById('ordersTable').innerHTML = orders.map(o => `
    <tr>
      <td><b>${esc(o.pair)}</b></td>
      <td>${esc(o.side)}</td>
      <td><span class="badge ${statusClass(o.display_badge)}">${esc(o.display_badge)}</span></td>
      <td>${fmt(o.executed_base_qty || 0, 6)} / ${fmt(o.requested_base_qty, 6)}</td>
      <td>${sym(o.pair)}${fmt(o.executed_price || o.requested_price, o.requested_price < 10 ? 4 : 2)}</td>
      <td>${sym(o.pair)}${fmt(o.fees_quote, 4)}</td>
    </tr>`).join('') || '<tr><td colspan="6" class="muted">No legacy orders exported.</td></tr>';

  const blockers = sys.live_activation_blockers || [];
  document.getElementById('liveBlockers').innerHTML = blockers.length
    ? '<b>LIVE Mode Locked:</b> ' + blockers.map(esc).join(' · ')
    : 'LIVE risk limits configured locally.';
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
            snaps[pair] = s.model_dump()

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
            "pending_browser_jobs": len([j for j in db.list_browser_jobs(50) if j.status == "PENDING"]),
            "order_counts": {
                "pending": len([o for o in orders if o.status in ("PREPARED", "SUBMITTED", "OPEN", "PARTIALLY_FILLED")]),
                "filled": len([o for o in orders if o.status == "FILLED"]),
                "failed": len([o for o in orders if o.status in ("REJECTED", "BLOCKED")]),
                "unreconciled": len([o for o in orders if o.lifecycle_state == "TIMEOUT_UNRECONCILED"]),
            },
        },
        "news": {"events": [e.model_dump() for e in db.list_news_events(limit=30)]},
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
    }

    sanitized = _sanitize_value(payload)
    json_path = target / "dashboard_data.json"
    html_path = target / "index.html"
    json_path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path.write_text(STATIC_HTML, encoding="utf-8")
    return {"html": str(html_path), "json": str(json_path)}
