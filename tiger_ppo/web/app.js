'use strict';
const $ = id => document.getElementById(id);
const statusNames = {
  Queued: 'Queued',
  Pending: 'Admitted',
  Running: 'Running',
  Complete: 'Complete',
  Failed: 'Failed'
};
const policyNames = {
  fifo: 'FIFO',
  cost_only: 'Cost-only',
  frozen: 'Frozen PPO',
  joint: 'Joint PPO'
};
const colors = ['fifo', 'cost_only', 'frozen', 'joint'];
let state = null,
  config = null,
  research = null,
  loading = false,
  submitting = false;
let toastTimer;
const text = (id, value) => {
  $(id).textContent = value;
};
const element = (tag, value, className) => {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
};
const time = value => value ? new Date(value).toLocaleTimeString('en-US', {
  hour12: false
}) : '—';
const fmt = (n, digits = 2) => Number.isFinite(n) ? n.toLocaleString('en-US', {
  minimumFractionDigits: digits,
  maximumFractionDigits: digits
}) : '—';
async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function toast(message) {
  text('toast', message);
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    $('toast').hidden = true;
  }, 4200);
}

function switchPage(page) {
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('active', p.id === page));
  document.querySelectorAll('.nav').forEach(p => p.classList.toggle('active', p.dataset.page === page));
  text('crumb', {
    overview: 'Cluster Overview',
    jobs: 'Jobs & Scheduling',
    research: 'Performance Analysis', replay: 'Historical Replay'
  } [page]);
  if (page === 'research') drawResearch();
  if (page === 'jobs') drawJobs();
  if (page === 'replay') refreshReplay();
}
document.querySelectorAll('[data-page]').forEach(button => button.addEventListener('click', () => switchPage(button.dataset.page)));

function chip(connected) {
  const dot = element('span', undefined, 'dot ' + (connected ? 'ok' : 'bad'));
  $('connection').replaceChildren(dot, document.createTextNode(connected ? 'Connected to Kubernetes' : 'Disconnected'));
  $('side-dot').className = 'dot ' + (connected ? 'ok' : 'bad');
  text('side-status', connected ? 'Cluster online' : 'Cluster unavailable');
}

function empty(parent, message) {
  parent.replaceChildren(element('div', message, 'empty'));
}

function render() {
  if (!state) return;
  const s = state;
  chip(s.connected);
  $('connection-error').hidden = s.connected;
  if (!s.connected) text('connection-error', 'Cluster connection failed: ' + s.error);
  const virtualNodes = s.simulated_nodes || [];
  const c = s.counts;
  text('ready', s.connected ? `${virtualNodes.filter(n => n.ready).length} / ${virtualNodes.length}` : '—');
  text('reserved', s.connected ? `${s.allocated} / ${s.capacity}` : '—');
  text('active', s.connected ? `${c.Queued || 0} / ${c.Running || 0}` : '—');
  text('complete', s.connected ? c.Complete : '—');
  text('failed-foot', s.connected ? `All local runs · ${c.Failed || 0} failed` : 'Cluster disconnected');
  text('active-foot', s.connected ? `${c.Pending || 0} admitted, awaiting execution` : 'Awaiting admission / executing');
  text('slots-foot', s.connected ? `${s.capacity-s.allocated} GPUs unbound · ${s.reserved} admitted` : 'Capacity: 448 virtual GPU slots');
  text('percent', s.connected ? Math.round(100 * s.allocated / (s.capacity || 1)) + '%' : '—');
  $('slot-grid').replaceChildren(...Array.from({
    length: s.capacity
  }, (_, i) => {
    const node = virtualNodes[Math.floor(i / 8)];
    let used = s.connected && (node ? i % 8 < node.used : i < s.reserved);
    let box = element('div', undefined, 'slot' + (used ? ' used' : ''));
    box.title = `Virtual GPU ${i + 1} - ${s.connected ? (used ? 'Reserved' : 'Idle') : 'Unknown'}`;
    box.setAttribute('aria-label', box.title);
    return box;
  }));
  text('node-version', `${virtualNodes.length} nodes · ${s.capacity} GPUs`);
  if (!virtualNodes.length) empty($('node-list'), 'No simulated node data');
  else $('node-list').replaceChildren(...virtualNodes.map(node => {
    const card = element('article', undefined, 'sim-node');
    const header = element('div', undefined, 'sim-node-header');
    header.append(element('strong', node.name), element('span', `${node.used}/${node.capacity} GPUs · ${node.ready ? 'Ready' : 'Not ready'}`));
    const usage = element('div', undefined, 'sim-node-usage');
    const fill = element('div');
    fill.style.width = `${100 * node.used / (node.capacity || 1)}%`;
    usage.append(fill);
    const footer = element('div', undefined, 'sim-node-footer');
    footer.append(element('span', `${Math.round(100 * node.used / (node.capacity || 1))}% allocated`), element('span', `${node.jobs.length} jobs`));
    card.append(header, usage, footer);
    for (const job of node.jobs) {
      const assignment = element('small', `${job.name} · ${job.gpus} GPUs`, 'sim-node-job');
      assignment.title = assignment.textContent;
      card.append(assignment);
    }
    return card;
  }));
  text('last-update', `Last updated ${time(s.timestamp)}`);
  const controller = s.controller;
  text('controller-status', controller ? ({
    running: 'Running',
    complete: 'Completed',
    failed: 'Failed'
  } [controller.status] || controller.status) : 'Idle');
  text('controller-run', controller?.run || '—');
  text('active-policy', policyNames[controller?.policy] || 'FIFO');
  text('overview-policy', policyNames[controller?.policy] || 'FIFO');
  drawJobs();
  drawTimeline();
  document.querySelectorAll('.new-run').forEach(b => {
    b.disabled = !s.can_submit;
    b.title = s.can_submit ? 'Submit a new batch' : 'Jobs are still active or the cluster is unavailable';
  });
}
async function refresh() {
  if (loading) return;
  loading = true;
  $('refresh').disabled = true;
  try {
    state = await api('/api/state');
    render();
  } catch (error) {
    chip(false);
    $('connection-error').hidden = false;
    text('connection-error', error.message);
  } finally {
    loading = false;
    $('refresh').disabled = false;
  }
}
$('refresh').addEventListener('click', refresh);

function jobRow(job, actions) {
  const row = element('tr');
  const name = element('td', job.name);
  name.title = job.run;
  const status = element('td');
  status.append(element('span', statusNames[job.state] || job.state, 'status ' + job.state));
  row.append(name, status, element('td', String(job.slots)), element('td', Object.keys(job.simulated_nodes || {}).length ? `${Object.keys(job.simulated_nodes).length} bound nodes` : job.nodes?.join(', ') || '—'), element('td', time(job.created)));
  if (actions) {
    const cell = element('td');
    const btn = element('button', 'View logs', 'text-button');
    btn.disabled = !job.pods.length;
    btn.addEventListener('click', () => showLog(job.name));
    cell.append(btn);
    row.append(cell);
  }
  return row;
}

function rowsInto(id, jobs, actions) {
  const body = $(id);
  const rows = jobs.map(j => jobRow(j, actions));
  if (!rows.length) {
    const row = element('tr'),
      cell = element('td', 'No matching jobs', 'empty');
    cell.colSpan = actions ? 6 : 5;
    row.append(cell);
    rows.push(row);
  }
  body.replaceChildren(...rows);
}

function drawJobs() {
  if (!state) return;
  rowsInto('preview-jobs', state.jobs.slice(0, 5), false);
  const query = $('job-search').value.trim().toLowerCase(),
    filter = $('job-filter').value;
  rowsInto('all-jobs', state.jobs.filter(j => (filter === 'all' || j.state === filter) && j.name.toLowerCase().includes(query)), true);
}
$('job-search').addEventListener('input', drawJobs);
$('job-filter').addEventListener('change', drawJobs);

function drawTimeline() {
  const events = state?.events || [];
  if (!events.length) {
    empty($('timeline'), 'No scheduling events yet.');
    return;
  }
  $('timeline').replaceChildren(...events.slice().reverse().slice(0, 30).map(e => {
    const row = element('div', undefined, 'event');
    const content = element('div');
    const title = {
      queued: 'Job queued',
      released: 'Job admitted',
      finished: 'Batch finished',
      error: 'Controller error', policy_decision: 'Policy decision'
    } [e.event] || e.event;
    let detail = e.event === 'released' ? `${e.job} · Reserved ${e.reserved_slots_after}/${state.capacity}` : e.event === 'finished' ? `Complete ${e.complete} · Failed ${e.failed}` : e.event === 'queued' ? `${e.run} · ${e.jobs} jobs` : e.event === 'policy_decision' ? `${policyNames[e.policy]} · ${e.action} · ${e.reason}` : e.message || e.run;
    content.append(element('strong', title), element('span', detail));
    row.append(element('i', undefined, 'dot ' + (e.event === 'error' ? 'bad' : 'ok')), content, element('time', time(e.timestamp)));
    return row;
  }));
}
async function showLog(name) {
  text('log-title', name);
  text('log-content', 'Loading logs…');
  $('log-dialog').showModal();
  try {
    const data = await api('/api/logs?job=' + encodeURIComponent(name));
    text('log-content', data.logs || 'No logs yet');
  } catch (e) {
    text('log-content', e.message);
  }
}
$('close-log').addEventListener('click', () => $('log-dialog').close());

function newEditorRow(job = {
  name: '',
  slots: 1,
  seconds: 10
}) {
  const row = element('div', undefined, 'editor-row');
  for (const field of ['name', 'slots', 'seconds']) {
    const input = element('input');
    input.name = field;
    input.type = field === 'name' ? 'text' : 'number';
    input.value = job[field];
    input.required = true;
    input.setAttribute('aria-label', {
      name: 'Job name',
      slots: 'Logical slots',
      seconds: 'Duration (seconds)'
    } [field]);
    if (field === 'name') {
      input.placeholder = 'example-job';
      input.pattern = '[a-z0-9]([a-z0-9-]*[a-z0-9])?';
      input.maxLength = 38;
    } else {
      input.min = 1;
      input.max = field === 'slots' ? 448 : 3600;
    }
    row.append(input);
  }
  const remove = element('button', '×', 'icon-button');
  remove.type = 'button';
  remove.setAttribute('aria-label', 'Remove job');
  remove.addEventListener('click', () => {
    if ($('job-editor').children.length > 1) row.remove();
  });
  row.append(remove);
  $('job-editor').append(row);
}

function loadPreset() {
  if (!config) return;
  $('job-editor').replaceChildren();
  config.preset.forEach(newEditorRow);
}
document.querySelectorAll('.new-run').forEach(b => b.addEventListener('click', () => {
  $('form-error').hidden = true;
  if (!$('job-editor').children.length) loadPreset();
  $('submit-dialog').showModal();
}));
document.querySelectorAll('.close-dialog').forEach(b => b.addEventListener('click', () => {
  if (!submitting) $('submit-dialog').close();
}));
$('load-preset').addEventListener('click', loadPreset);
$('add-job').addEventListener('click', () => {
  if ($('job-editor').children.length < 16) newEditorRow();
});
$('submit-form').addEventListener('submit', async e => {
  e.preventDefault();
  if (submitting || !config) return;
  submitting = true;
  $('submit-run').disabled = true;
  $('form-error').hidden = true;
  try {
    const jobs = [...$('job-editor').children].map(row => ({
      name: row.querySelector('[name=name]').value,
      slots: Number(row.querySelector('[name=slots]').value),
      seconds: Number(row.querySelector('[name=seconds]').value)
    }));
    const result = await api('/api/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Tiger-Token': config.token
      },
      body: JSON.stringify({
        policy: $('live-policy').value,
        jobs
      })
    });
    $('submit-dialog').close();
    switchPage('jobs');
    toast(`Submitted ${result.jobs} Kubernetes jobs`);
    await refresh();
  } catch (error) {
    $('form-error').hidden = false;
    text('form-error', error.message);
  } finally {
    submitting = false;
    $('submit-run').disabled = false;
  }
});

function mean(rows, key) {
  return rows.length ? rows.reduce((a, r) => a + r[key], 0) / rows.length : NaN;
}

function bars(id, items, unit = '') {
  const vals = items.map(x => x.value).filter(Number.isFinite);
  if (!vals.length) {
    empty($(id), 'No historical data for these filters');
    return;
  }
  const max = Math.max(...vals, 0.00001);
  $(id).replaceChildren(...items.map(x => {
    const row = element('div', undefined, 'bar-row');
    const track = element('div', undefined, 'track');
    const bar = element('div', undefined, 'bar ' + x.policy);
    bar.style.width = `${Math.max(0,100*x.value/max)}%`;
    track.append(bar);
    row.append(element('span', policyNames[x.policy]), track, element('strong', fmt(x.value, unit.includes("$") ? 4 : 2) + unit));
    return row;
  }));
}

function energyBars(items) {
  const max = Math.max(...items.map(e => e.grid + e.pv), 1);
  if (!items.length) {
    empty($('energy-chart'), 'No historical data for these filters');
    return;
  }
  $('energy-chart').replaceChildren(...items.map(e => {
    const row = element('div', undefined, 'bar-row'),
      track = element('div', undefined, 'track');
    const grid = element('div', undefined, 'bar'),
      solar = element('div', undefined, 'bar secondary-bar');
    grid.style.width = `${100*e.grid/max}%`;
    solar.style.width = `${100*e.pv/max}%`;
    grid.title = `Grid ${fmt(e.grid)} kWh`;
    solar.title = `PV ${fmt(e.pv)} kWh`;
    track.append(grid, solar);
    row.append(element('span', policyNames[e.policy]), track, element('strong', fmt(e.grid + e.pv, 1)));
    return row;
  }));
}

function drawTariff(season) {
  const canvas = $("tariff-canvas"),
    data = research?.prices || [],
    ctx = canvas.getContext("2d"),
    w = canvas.clientWidth,
    h = 210;
  if (!w) return;
  canvas.width = w * devicePixelRatio;
  canvas.height = h * devicePixelRatio;
  ctx.scale(devicePixelRatio, devicePixelRatio);
  ctx.clearRect(0, 0, w, h);
  if (!data.length) {
    ctx.fillStyle = "#8a9bad";
    ctx.font = "13px Segoe UI";
    ctx.fillText("No tariff data. Supply a CSV with --prices.", 16, 30);
    $("tariff-legend").replaceChildren();
    return;
  }
  const keys = season === "all" ? ["spring", "summer", "autumn", "winter"] : [season],
    names = {
      spring: "Spring",
      summer: "Summer",
      autumn: "Autumn",
      winter: "Winter"
    },
    palette = {
      spring: "#087e75",
      summer: "#dc9140",
      autumn: "#7393a5",
      winter: "#7d6fb0"
    };
  const values = data.flatMap(r => keys.map(k => r[k])),
    low = Math.min(0, ...values),
    high = Math.max(...values),
    range = Math.max(high - low, .001),
    left = 55,
    right = w - 15,
    top = 12,
    bottom = h - 30;
  const x = hour => left + hour / 24 * (right - left),
    y = value => bottom - (value - low) / range * (bottom - top);
  ctx.font = "11px Segoe UI";
  ctx.textAlign = "right";
  ctx.fillStyle = "#738597";
  for (let i = 0; i <= 4; i++) {
    const v = low + i * range / 4,
      yy = y(v);
    ctx.strokeStyle = "#e4ebef";
    ctx.beginPath();
    ctx.moveTo(left, yy);
    ctx.lineTo(right, yy);
    ctx.stroke();
    ctx.fillText(v.toFixed(3), left - 8, yy + 4);
  }
  ctx.textAlign = "center";
  for (const hour of [0, 6, 12, 18, 24]) ctx.fillText(String(hour).padStart(2, "0") + ":00", x(hour), bottom + 18);
  for (const key of keys) {
    ctx.beginPath();
    ctx.strokeStyle = palette[key];
    ctx.lineWidth = 2.2;
    data.forEach((r, i) => {
      if (i === 0) ctx.moveTo(x(r.hour), y(r[key]));
      else ctx.lineTo(x(r.hour), y(r[key]));
    });
    ctx.stroke();
  }
  $("tariff-legend").replaceChildren(...keys.map(key => {
    const span = element("span");
    span.append(element("i", undefined, "legend-tariff tariff-" + key), document.createTextNode(names[key]));
    return span;
  }));
}

function analysisMatches(row, includePolicy = true) {
  return ($('season').value === 'all' || row.season === $('season').value) &&
    ($('load').value === 'all' || row.load === Number($('load').value)) &&
    (!includePolicy || $('policy').value === 'all' || row.policy === $('policy').value);
}
function analysisTable(id, rows) {
  $(id).replaceChildren(...rows.map(values => {
    const row = element('tr');
    values.forEach(value => row.append(element('td', String(value))));
    return row;
  }));
}
function pairedSummary(rows, policy) {
  const key = row => `${row.season}/${row.load}/${row.seed}`;
  const fifo = new Map(rows.filter(row => row.policy === 'fifo').map(row => [key(row), row]));
  const own = rows.filter(row => row.policy === policy);
  const matched = own.filter(row => fifo.has(key(row)));
  const base = matched.map(row => fifo.get(key(row)));
  const cost = mean(own, 'cost');
  const baseCost = mean(base, 'cost');
  const gpu = own.reduce((sum, row) => sum + row.gpu, 0);
  return {policy, count: own.length, paired: matched.length, cost, savings: 100 * (baseCost-mean(matched,'cost'))/baseCost,
    wait: mean(own, 'wait'), waitDelta: mean(matched, 'wait')-mean(base, 'wait'),
    sla: mean(own, 'sla'), pvShare: gpu ? 100*own.reduce((sum,row)=>sum+row.pv,0)/gpu : NaN};
}
function drawResearch() {
  if (!research) return;
  $('research-message').hidden = research.available;
  if (!research.available) text('research-message', 'Validated benchmark unavailable. Place full448-validated under outputs.');
  text('analysis-eyebrow',research.source==='Current experiment'?'CURRENT EXPERIMENT':'VALIDATED BENCHMARK');
  text('research-source', research.available ? `${research.source} · ${research.evaluations} runs` : 'No validated benchmark');
  const rows = research.rows.filter(row => analysisMatches(row, false));
  const selected = colors.filter(p => $('policy').value === 'all' || p === $('policy').value);
  const summary = selected.map(p => pairedSummary(rows, p)).filter(x => x.count);
  const joint = pairedSummary(rows, 'joint');
  const best = [...summary].sort((a,b)=>a.cost-b.cost)[0];
  text('analysis-count', `${rows.filter(row=>selected.includes(row.policy)).length} filtered runs`);
  text('analysis-scenarios', rows.filter(row=>row.policy==='fifo').length);
  text('analysis-best', best ? policyNames[best.policy] : '—');
  text('analysis-best-cost', best ? `$${best.cost.toFixed(4)} per scenario` : '—');
  text('analysis-saving', Number.isFinite(joint.savings) ? `${fmt(joint.savings,4)}%` : '—');
  text('analysis-wait', Number.isFinite(joint.waitDelta) ? `${fmt(joint.waitDelta,3)} min` : '—');
  analysisTable('analysis-summary', summary.map(x=>[policyNames[x.policy],fmt(x.cost,4),`${fmt(x.savings,4)}%`,fmt(x.wait,3),`${fmt(x.sla,4)}%`,`${fmt(x.pvShare,2)}%`]));
  bars('cost-chart', summary.map(x=>({policy:x.policy,value:x.cost})), ' $');
  bars('wait-chart', summary.map(x=>({policy:x.policy,value:x.wait})), ' min');
  energyBars(selected.map(policy=>({policy,grid:mean(rows.filter(r=>r.policy===policy),'grid'),pv:mean(rows.filter(r=>r.policy===policy),'pv')})).filter(x=>Number.isFinite(x.grid)));
  bars('forecast-chart', selected.map(policy=>{
    const scores=research.forecast.filter(r=>r.policy===policy && analysisMatches(r,false));
    return {policy,value:scores.reduce((a,r)=>a+r.error_sum,0)/scores.reduce((a,r)=>a+r.matches,0)};
  }).filter(x=>Number.isFinite(x.value)), ' W');
  const breakdown=[];
  for (const season of ['spring','summer','autumn','winter']) {
    for (const load of [0.7,0.9]) {
      const group=rows.filter(r=>r.season===season && r.load===load);
      for(const policy of selected.filter(p=>p!=='fifo')) {
        const result=pairedSummary(group,policy);
        if(result.paired) breakdown.push([season,`${load*100}%`,policyNames[policy],fmt(result.savings,4),fmt(result.waitDelta,3)]);
      }
    }
  }
  analysisTable('analysis-breakdown',breakdown);
  const scope=$('load').value;
  const stats=$('season').value==='all' ? research.statistics.filter(r=>r.scope===scope && selected.includes(r.policy)) : [];
  text('statistics-note', !research.statistics.length ? 'Inferential statistics are available for the validated benchmark only.' : $('season').value==='all' ? 'Three independent seed blocks. Exact two-sided sign-flip p-values; intervals are exploratory.' : 'Seed-block inference is available across all seasons only. Season-specific results above are descriptive.');
  analysisTable('analysis-stats',stats.map(r=>[policyNames[r.policy],r.independent_seed_blocks,`${Number(r.seed_block_ci_low_pct).toFixed(4)} to ${Number(r.seed_block_ci_high_pct).toFixed(4)}`,Number(r.exact_seed_signflip_p).toFixed(2),`${r.wins} / ${r.ties} / ${r.losses}`]));
  analysisTable('replay-results',rows.filter(row=>analysisMatches(row)).map(r=>[policyNames[r.policy],r.season,r.load,r.seed,fmt(r.cost,4),fmt(r.wait,3),r.completed]));
  drawTariff($('season').value);
}
window.addEventListener('resize', () => {
  if ($('research').classList.contains('active')) drawTariff($('season').value);
});
['season', 'load', 'policy'].forEach(id => $(id).addEventListener('change', drawResearch));
(async () => {
  try {
    config = await api('/api/config');
    loadPreset();
  } catch (e) {
    toast(e.message);
  }
  try {
    research = await api('/api/research');
    drawResearch();
  } catch (e) {
    toast(e.message);
  }
  await refresh();
  setInterval(refresh, 3000);
})();
const verifiedRun = 'full448-validated';
let currentReplay = verifiedRun;
function replayLabel(run) {
  return run === verifiedRun ? 'Validated benchmark · 96 runs' : 'Current experiment';
}
function refreshRunOptions(data) {
  const select = $('replay-run');
  const available = data.runs.includes(verifiedRun);
  if (available && !select.options.length) {
    const option = element('option', replayLabel(verifiedRun));
    option.value = verifiedRun;
    select.append(option);
  }
  if (!available) select.replaceChildren();
  select.disabled = currentReplay !== verifiedRun || !available;
  $('replay-back').hidden = currentReplay === verifiedRun;
}
let replayExpected = 96;
let replayRequest = 0;
function scenarioLabel(key) {
  const [policy,season,load,seed]=key.split('|');
  return `${policyNames[policy] || policy} · ${season} · ${Number(load)*100}% · seed ${seed}`;
}
async function refreshReplay() {
  const request=++replayRequest;
  const select=$('replay-scenario');
  const scenario=select.value;
  try {
    const query=new URLSearchParams({run:currentReplay});
    if(scenario) query.set('scenario',scenario);
    const data=await api('/api/replay?'+query);
    if(request!==replayRequest) return;
    refreshRunOptions(data);
    const signature=JSON.stringify(data.scenarios||[]);
    if(select.dataset.signature!==signature) {
      const latest=element('option','Latest scenario'); latest.value='';
      select.replaceChildren(latest,...(data.scenarios||[]).map(key=>{const op=element('option',scenarioLabel(key));op.value=key;return op;}));
      select.value=(data.scenarios||[]).includes(scenario)?scenario:'';
      select.dataset.signature=signature;
    }
    if(!data.runs.includes(currentReplay)) {text('replay-status','No experiment runs. Configure historical inputs to run an experiment.');return;}
    const expected=currentReplay===verifiedRun ? 96 : replayExpected;
    $('replay-progress').max=expected;
    $('replay-progress').value=data.results.length;
    text('replay-status',`${replayLabel(data.run)} · ${data.results.length}/${expected} scenarios · ${data.finished?'Complete':'Running or queued'}`);
    text('replay-count',`${data.results.length}/${expected}`);
    text('replay-events',data.events.slice(-18).map(e=>`${e.event.padEnd(9)} ${e.policy||''} ${e.minute??''} ${e.job??''}`).join('\n'));
    const sample=data.latest_sample;
    text('replay-context',sample?scenarioLabel([sample.policy,sample.season,sample.load,sample.seed].join('|')):'Awaiting samples');
    text('replay-gpu',sample?`${sample.used}/448`:'—');
    text('replay-queue',sample?String(sample.queue):'—');
    text('replay-cost',sample?`$${sample.cost.toFixed(4)}`:'—');
    if(sample) {
      drawReplayForecast(sample);
      text('replay-sample',`Simulation minute ${sample.minute} · ${policyNames[sample.policy]}\nObserved solar ${sample.pv_w.toFixed(1)} W · Tariff $${sample.price.toFixed(4)}/kWh`);
    } else {
      text('replay-sample','Waiting for the first sample…');
      const canvas=$('replay-forecast'); canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    }
  } catch(e) {if(request===replayRequest)text('replay-status',e.message);}
}
$('replay-start').addEventListener('click',async()=>{
  const button=$('replay-start'); button.disabled=true;
  try {
    const mode=$('replay-mode').value, season=$('replay-season').value, load=$('replay-load').value;
    const modes=mode==='all'?colors:[mode], seasons=season==='all'?['spring','summer','autumn','winter']:[season], loads=load==='all'?[.7,.9]:[Number(load)], seeds=[102,103,104];
    const started=await api('/api/replay',{method:'POST',headers:{'Content-Type':'application/json','X-Tiger-Token':config.token},body:JSON.stringify({modes,seasons,loads,seeds,hours:Number($('replay-hours').value)})});
    currentReplay=started.run; replayExpected=modes.length*seasons.length*loads.length*seeds.length;
    $('replay-scenario').value=''; await refreshReplay();
  } catch(e){toast(e.message);} finally{button.disabled=false;}
});
function replayExport(csv){const rows=(research?.raw||[]).filter(row=>analysisMatches(row));if(!rows.length)return;const keys=Object.keys(rows[0]);const content=csv?[keys.join(','),...rows.map(r=>keys.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n'):JSON.stringify(rows,null,2);const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:csv?'text/csv':'application/json'}));a.download=csv?'replay-results.csv':'replay-results.json';a.click();URL.revokeObjectURL(a.href);}
$('replay-export').addEventListener('click',()=>replayExport(true));$('replay-json').addEventListener('click',()=>replayExport(false));setInterval(()=>{if($('replay').classList.contains('active'))refreshReplay();},3000);

function drawReplayForecast(sample) {
  const canvas=$('replay-forecast'), width=canvas.clientWidth||400, height=200;
  canvas.width=width*devicePixelRatio; canvas.height=height*devicePixelRatio;
  const ctx=canvas.getContext('2d');ctx.scale(devicePixelRatio,devicePixelRatio);
  const max=Math.max(sample.pv_w,...sample.forecast.flat(),1);
  const x=i=>40+i*(width-55)/sample.forecast.length, y=v=>height-25-v/max*(height-40);
  ctx.fillStyle='#60768a';ctx.font='11px Segoe UI';ctx.fillText('W',5,12);
  for(let i=0;i<=4;i++){let v=i*max/4;ctx.fillText(v.toFixed(0),0,y(v));ctx.strokeStyle='#e4ebef';ctx.beginPath();ctx.moveTo(40,y(v));ctx.lineTo(width-8,y(v));ctx.stroke();}
  ctx.fillStyle='#d6eee8';ctx.beginPath();sample.forecast.forEach((v,i)=>i?ctx.lineTo(x(i+1),y(v[2])):ctx.moveTo(x(i+1),y(v[2])));sample.forecast.slice().reverse().forEach((v,i)=>ctx.lineTo(x(sample.forecast.length-i),y(v[0])));ctx.closePath();ctx.fill();
  ctx.strokeStyle='#087e75';ctx.beginPath();sample.forecast.forEach((v,i)=>i?ctx.lineTo(x(i+1),y(v[1])):ctx.moveTo(x(i+1),y(v[1])));ctx.stroke();ctx.fillStyle='#dc9140';ctx.beginPath();ctx.arc(x(0),y(sample.pv_w),4,0,2*Math.PI);ctx.fill();ctx.fillText('0 min',40,height-5);ctx.fillText('120 min',width-55,height-5);
}
$("replay-run").addEventListener('change',refreshReplay);
$('replay-scenario').addEventListener('change',refreshReplay);
async function openAnalysis(run) {
  try {
    research=await api('/api/research?run='+encodeURIComponent(run));
    $('analysis-benchmark').hidden=run===verifiedRun;
    switchPage('research');
  } catch(e){toast(e.message);}
}
$('replay-analyze').addEventListener('click',()=>openAnalysis(currentReplay));
$('analysis-benchmark').addEventListener('click',()=>openAnalysis(verifiedRun));
$('replay-back').addEventListener('click', () => {
  currentReplay = verifiedRun;
  $('replay-scenario').value='';
  refreshReplay();
});
