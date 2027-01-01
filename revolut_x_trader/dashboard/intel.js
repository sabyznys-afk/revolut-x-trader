/* Read-only renderer shared by the local dashboard and the static export. */
(function () {
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const num = (n, d = 2) => (n === null || n === undefined || isNaN(n)) ? '--' : Number(n).toFixed(d);
  const when = t => t ? esc(String(t).slice(0, 16).replace('T', ' ')) + 'Z' : 'unknown';
  const link = u => /^https?:\/\//i.test(u || '') ? `<a href="${esc(u)}" target="_blank" rel="noopener">${esc(new URL(u).hostname)}</a>` : esc(u || '');
  const list = (title, items) => (items && items.length) ? `<div><b>${title}:</b> ${items.map(esc).join(' · ')}</div>` : '';
  const line = (title, value) => value ? `<div><b>${title}:</b> ${esc(value)}</div>` : '';
  const table = (head, rows, empty) => `<table><thead><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('') || `<tr><td colspan="${head.length}" class="muted">${empty}</td></tr>`}</tbody></table>`;
  const section = (title, body) => `<section class="span-12"><h2><span>${title}</span></h2>${body}</section>`;

  function chart(curve) {
    if (!curve || curve.length < 2) return '<div class="muted">Equity curve needs at least two forward observations.</div>';
    const v = curve.map(p => p.equity_eur), min = Math.min(...v), span = (Math.max(...v) - min) || 1;
    const pts = v.map((x, i) => `${(i / (v.length - 1) * 600).toFixed(1)},${(70 - (x - min) / span * 60).toFixed(1)}`).join(' ');
    return `<svg viewBox="0 0 600 80" style="width:100%;height:80px" preserveAspectRatio="none"><polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}"/></svg>`;
  }

  function runner(r) {
    const s = r.session || {};
    const h = r.health_dimensions || {};
    const pill = (label, ok, text) => `<span class="badge ${ok ? 'ok' : 'warn'}">${label}: ${esc(text)}</span>`;
    const reasons = (r.degraded_reasons || []).length ? `<div class="muted" style="margin-top:4px;"><b>Degraded reasons:</b> ${r.degraded_reasons.map(esc).join(' · ')}</div>` : '';
    return section('Seven-day runner & health dimensions', `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px;">
      ${pill('PROCESS', h.process_running, h.process_running ? 'RUNNING' : 'STOPPED')}
      ${pill('BROWSER WORKER', h.worker_healthy, h.worker_healthy ? 'HEALTHY' : (r.worker_state || 'MISSING'))}
      ${pill('LAST CYCLE', h.last_cycle_succeeded, h.last_cycle_succeeded ? 'OK' : 'INCOMPLETE')}
      ${pill('EXPERIMENT', h.experiment_active, s.status || r.runner_state || 'UNKNOWN')}
      <span class="badge ${r.live_mode_locked ? 'ok' : 'bad'}">LIVE: ${r.live_mode_locked ? 'LOCKED' : 'NOT LOCKED'}</span>
    </div>
      <div>session ${esc(s.id)} (${esc(s.status)}) · cycles ${esc(r.completed_successful_cycles ?? 0)} ok / ${esc(r.current_cycle ?? 0)} total · clock ${r.seven_day_clock_started ? `started ${when(s.started_at)}, ends ${when(s.ends_at)}` : 'not started'}</div>
      <div class="muted">Last validated Revolut X scan: ${when(r.last_validated_scan_at)} · open browser jobs: ${esc(r.pending_browser_jobs)} · ${esc(r.reasoning_model)} ${r.reasoning_model_available ? 'available' : 'unavailable'}</div>${reasons}`);
  }

  function market(m) {
    const x = (m && m.cross_asset) || {}, regime = x.btc_regime || {};
    const cell = w => !w || w.status !== 'OK' ? '<td class="muted">no data</td>'
      : `<td>${num(w.relative_to_btc_pct)}% <span class="muted">corr ${num(w.correlation)} β ${num(w.beta)}</span></td>`;
    return section('Market regime', `<div><b>BTC:</b> <span class="badge ${regime.state === 'RISK_ON' ? 'ok' : 'warn'}">${esc(regime.state || 'NOT COMPUTED')}</span>
      30d ${num(regime.return_30d_pct)}% · from 90d high ${num(regime.drawdown_from_90d_high_pct)}%</div>
      <div class="muted">Relative to BTC. ${esc(x.source || '')} Past windows, not a forecast.</div>
      ${table(['Asset', '24h', '7d', '30d', '90d'], Object.entries(x.assets || {}).map(([a, d]) => `<tr><td>${esc(a)}</td>${['24h', '7d', '30d', '90d'].map(k => cell(d.windows[k])).join('')}</tr>`), 'Run research-collect.')}
      <h4>Macro indicators (FRED)</h4>${table(['Indicator', 'Value', 'Observed', 'Quality'], (m.macro || []).map(i => `<tr><td>${esc(i.description)}</td><td>${num(i.value)} ${esc(i.unit)}</td><td>${esc(i.observation_date)}</td><td>${esc(i.quality_status)}</td></tr>`), 'Not collected yet.')}
      <h4>Sourced observations and releases</h4>${table(['Metric', 'Value', 'Source', 'Observed'], (m.observations || []).map(o => `<tr><td>${esc(o.metric)} ${esc(o.asset || '')}</td><td>${num(o.value)} ${esc(o.unit)}</td><td>${esc(o.source)}</td><td>${when(o.observed_at)}</td></tr>`), 'None recorded (gold, flows and derivatives have no bundled feed).')}
      ${table(['Release', 'Actual', 'Consensus', 'Quality'], (m.releases || []).map(r => `<tr><td>${esc(r.country)} ${esc(r.indicator)} ${when(r.published_at)}</td><td>${num(r.actual_value)}</td><td>${num(r.consensus_estimate)} <span class="muted">${esc(r.consensus_source || '')}</span></td><td>${esc(r.quality_status)}</td></tr>`), 'No consensus recorded, so no surprise is scored.')}
      ${list('Unavailable', m.unavailable)}`);
  }

  function research(r) {
    if (!r) return '';
    const x = r.x || {};
    return section('Research infrastructure', `<div>Collector ${r.collector_running ? '<span class="badge ok">RUNNING</span>' : '<span class="badge warn">NOT RUNNING</span>'} · last collection ${when(r.last_collect_at)} · ${esc(r.stored_items)} items · ${esc(r.stored_dossiers)} dossiers · last AI analysis ${when(r.last_ai_analysis_at)}</div>
      <div>X connector: <b>${esc(x.state)}</b> · posts today ${esc(x.posts_read_today)} · est. cost $${num(x.estimated_cost_usd_today)}</div>
      <h4>Asset universe</h4>${table(['Pair', 'State', 'Last Revolut X observation', 'Active'], (r.universe || []).map(u => `<tr><td>${esc(u.pair)}</td><td>${esc(u.state)}</td><td>${when(u.verified_at)}</td><td>${u.active ? 'yes' : 'no'}</td></tr>`), '-')}
      <h4>Source health</h4><div class="scroll">${table(['Source', 'State', 'Last success', 'Last status'], (r.sources || []).map(s => `<tr><td>${esc(s.name)}</td><td><span class="badge ${s.state === 'OK' ? 'ok' : 'warn'}">${esc(s.state)}</span></td><td>${when(s.last_success_at)}</td><td class="muted">${esc(s.last_status)}</td></tr>`), '-')}</div>`);
  }

  function comparison(portfolios) {
    const ids = Object.keys(portfolios);
    const rows = [['Net return %', 'return_pct'], ['Realised €', 'realized_pnl_eur'], ['Unrealised €', 'unrealized_pnl_eur'], ['Fees €', 'trading_fees_eur'], ['FX costs €', 'fx_costs_eur'], ['Max drawdown %', 'max_drawdown_pct'], ['Trades', 'trade_count'], ['Open positions', 'open_positions_count'], ['Skipped', 'skipped_decisions_count'], ['Win rate %', 'win_rate_pct'], ['Profit factor', 'profit_factor']];
    return section('Portfolio comparison', table(['Measure', ...ids.map(esc)], rows.map(([label, key]) => `<tr><td>${label}</td>${ids.map(i => `<td>${num(portfolios[i][key], 2)}</td>`).join('')}</tr>`), '-'));
  }

  function events(rows) {
    return section('Global events', `<div class="scroll">${table(['Event', 'Category', 'Times', 'Verification', 'Sources', 'Lifecycle', 'Assets'], rows.map(e => `<tr>
      <td>${esc(e.headline)}</td><td class="muted">${esc((e.categories || []).join(', '))}</td>
      <td class="muted">published ${when(e.published_at)}${e.publication_time_estimated ? ' (estimated)' : ''}<br>event ${when(e.event_time)}<br>detected ${when(e.detected_at)}${e.revised_at ? `<br>revised ${when(e.revised_at)}` : ''}</td>
      <td><span class="badge ${e.retracted ? 'bad' : e.confirmed ? 'ok' : 'warn'}">${e.retracted ? 'RETRACTED' : e.confirmed ? 'CONFIRMED' : 'UNVERIFIED'}</span><div class="muted">impact ${esc(e.impact)}</div></td>
      <td>${link(e.primary_source)}${(e.corroborating_sources || []).length ? '<br>+ ' + e.corroborating_sources.map(link).join(', ') : ''}<div class="muted">${esc((e.independent_origins || []).join(', '))}</div></td>
      <td class="muted">${esc(e.lifecycle_state)} rev ${esc(e.revision)}</td><td>${esc((e.affected_assets || []).join(', ') || '-')}</td></tr>`), 'No events recorded yet.')}</div>`);
  }

  function entry(j) {
    const k = j.known_at_the_time || {}, o = j.outcome || {};
    return `<details class="card" style="margin-bottom:8px"><summary><b>${esc(j.decision)}</b> ${esc(j.pair || 'no asset')} — ${esc(j.headline)} <span class="muted">${when(j.at)} · ${esc(o.verdict)}</span></summary>
      <h4>What the AI knew (verified facts and sources)</h4>${line('What happened', k.what_happened)}${list('Verified facts', k.verified_facts)}<div>${(k.sources || []).map(link).join(', ')}</div>
      <h4>AI interpretation (estimate, not fact)</h4>${list('Interpretation', k.interpretations)}${list('Speculation', k.speculation)}${list('Unknowns', k.unknowns)}
      ${line('Macro context', k.macro_environment)}${line('Expectations', k.expectations)}${line('Surprise', k.surprise)}${line('First-order', k.first_order)}${line('Second-order', k.second_order)}${list('Transmission', k.transmission)}
      <h4>Asset comparison</h4>${table(['Asset', 'Direction', 'Impact', 'Confidence', 'Why'], (j.asset_comparison || []).map(a => `<tr><td>${esc(a.asset)}${a.chosen ? ' <span class="badge ok">CHOSEN</span>' : ''}</td><td>${esc(a.direction)}</td><td>${num(a.impact_score)}</td><td>${num(a.confidence)}</td><td>${esc(a.why)}</td></tr>`), 'No comparison recorded.')}
      <h4>Scenarios</h4>${table(['Case', 'Probability', 'Return', 'Description'], (j.scenarios || []).map(s => `<tr><td>${esc(s.label)}</td><td>${num(s.probability_pct, 0)}%</td><td>${num(s.expected_return_pct)}%</td><td>${esc(s.description)}</td></tr>`), '-')}
      <div><b>Net EV:</b> ${num(j.net_expected_value_pct, 3)}% · <b>Confidence:</b> ${num(j.confidence)} · <b>Model:</b> ${esc(j.model)}</div>
      ${line('Counter-thesis', j.counter_thesis)}${list('Invalidation', j.invalidation_conditions)}
      ${j.red_team ? line('Red-team', `${j.red_team.verdict}: ${j.red_team.reason}`) : ''}
      ${list('Roles', (j.roles || []).map(r => `${r.role} ${r.stance}`))}
      <h4>Decision and what happened after</h4>${line('Why', j.traded_or_refused_because)}${line('Thesis result', o.verdict)}${line('Learned (rule-based)', o.lesson)}
      ${list('Paper trades', (o.trades || []).map(t => `${t.account} ${t.pair} ${t.status} €${num(t.net_pnl_eur)}`))}</details>`;
  }

  function portfolio(id, p) {
    return section(`${esc(p.label || id)}`, `<div>Capital €${num(p.starting_capital_eur)} · equity €${num(p.current_equity_eur)} · cash €${num(p.available_cash_eur)} · invested €${num(p.invested_capital_eur)} · net €${num(p.total_net_pnl_eur)} (${num(p.return_pct, 3)}%) · max drawdown ${num(p.max_drawdown_pct, 3)}% · fees €${num(p.trading_fees_eur, 4)} · FX costs €${num(p.fx_costs_eur, 4)} ${p.reconciled ? '' : '<span class="badge bad">LEDGER NOT RECONCILED</span>'} ${p.stale_marks ? '<span class="badge warn">STALE MARKS</span>' : ''}</div>
      ${chart(p.equity_curve)}
      <h4>Open positions</h4>${table(['Pair', 'Quantity', 'Entry €', 'Mark €', 'Unrealised €', 'Stop / target', 'Risk to stop €', 'Horizon ends', 'Latest check', 'Thesis'], (p.positions || []).map(x => { const m = x.monitoring || {}; return `<tr><td>${esc(x.pair)}</td><td>${num(x.quantity_base, 8)}</td><td>${num(x.avg_entry_price_eur, 4)}</td><td>${num(x.current_price_eur, 4)}</td><td>${num(x.unrealized_pnl_eur)}</td><td>${num(x.stop_loss_quote, 4)} / ${num(x.take_profit_quote, 4)}</td><td>${num(m.risk_to_stop_eur)}</td><td>${when(x.horizon_ends_at)}</td><td>${esc(m.outcome || '-')}<div class="muted">${esc(m.reason || '')}</div></td><td>${esc(x.thesis_status || '-')}<div class="muted">${esc(x.thesis_summary || '')}</div></td></tr>`; }), 'No open positions.')}
      <h4>Trade history</h4>${table(['Pair', 'Status', 'Opened', 'Closed', 'Fees €', 'Net €'], (p.trade_history || []).map(t => `<tr><td>${esc(t.pair)}</td><td>${esc(t.status)}</td><td>${when(t.opened_at)}</td><td>${t.closed_at ? when(t.closed_at) : '-'}</td><td>${num(t.fee_eur, 4)}</td><td>${num(t.total_pnl_eur)}</td></tr>`), 'No trades yet.')}
      <h4>Skipped opportunities</h4>${table(['Time', 'Pair', 'Code', 'Reason'], (p.skipped || []).map(s => `<tr><td>${when(s.at)}</td><td>${esc(s.pair)}</td><td>${esc(s.code)}</td><td>${esc(s.reason)}</td></tr>`), 'None.')}
      <h4>Performance by event category</h4>${table(['Category', 'Closed trades', 'Net €'], Object.entries(p.by_event_category || {}).map(([c, v]) => `<tr><td>${esc(c)}</td><td>${v.trades}</td><td>${num(v.net_pnl_eur)}</td></tr>`), 'No closed trades.')}`);
  }

  window.renderIntel = function (view, target) {
    const el = document.getElementById(target || 'intel');
    if (!el || !view || !view.runner) return;
    const open = new Set([...el.querySelectorAll('details[open] summary')].map(s => s.textContent));
    el.innerHTML = runner(view.runner) + events(view.events || []) + market(view.market || {})
      + section('AI decision journal and committee reasoning', `<div class="notice">${esc(view.architecture_note)} ${esc(view.estimate_note)}</div>${(view.journal || []).map(entry).join('') || '<div class="muted">No committee decisions recorded yet.</div>'}`)
      + comparison(view.portfolios || {})
      + Object.entries(view.portfolios || {}).map(([id, p]) => portfolio(id, p)).join('')
      + research(view.research);
    el.querySelectorAll('details').forEach(d => { if (open.has(d.querySelector('summary').textContent)) d.open = true; });
  };
})();
