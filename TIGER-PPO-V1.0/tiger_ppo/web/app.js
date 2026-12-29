'use strict';
const $ = id => document.getElementById(id);
const statusNames = {
  Queued: '等待',
  Pending: '已准入',
  Running: '运行',
  Complete: '完成',
  Failed: '失败'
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
const time = value => value ? new Date(value).toLocaleTimeString('zh-CN', {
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
    overview: '集群总览',
    jobs: '任务与调度',
    research: '能源研究', replay: '历史回放'
  } [page]);
  if (page === 'research') drawResearch();
  if (page === 'jobs') drawJobs();
  if (page === 'replay') refreshReplay();
}
document.querySelectorAll('[data-page]').forEach(button => button.addEventListener('click', () => switchPage(button.dataset.page)));

function chip(connected) {
  const dot = element('span', undefined, 'dot ' + (connected ? 'ok' : 'bad'));
  $('connection').replaceChildren(dot, document.createTextNode(connected ? '已连接 Kubernetes' : '连接中断'));
  $('side-dot').className = 'dot ' + (connected ? 'ok' : 'bad');
  text('side-status', connected ? '集群在线' : '集群不可用');
}

function empty(parent, message) {
  parent.replaceChildren(element('div', message, 'empty'));
}

function render() {
  if (!state) return;
  const s = state;
  chip(s.connected);
  $('connection-error').hidden = s.connected;
  if (!s.connected) text('connection-error', '集群连接失败：' + s.error);
  const ready = s.nodes.filter(n => n.ready).length,
    c = s.counts;
  text('ready', s.connected ? `${ready} / ${s.nodes.length}` : '—');
  text('reserved', s.connected ? `${s.reserved} / ${s.capacity}` : '—');
  text('active', s.connected ? `${c.Queued || 0} / ${(c.Pending || 0)+(c.Running || 0)}` : '—');
  text('complete', s.connected ? c.Complete : '—');
  text('failed-foot', s.connected ? `失败 ${c.Failed} · 实际 Job 状态` : '集群未连接');
  text('active-foot', s.connected ? `Pending ${c.Pending} · Running ${c.Running}` : '等待、Pending 与 Running');
  text('slots-foot', s.connected ? `可用 ${s.capacity-s.reserved} 个逻辑槽` : '容量 4 个逻辑槽');
  text('percent', s.connected ? Math.round(100 * s.reserved / s.capacity) + '%' : '—');
  $('slot-grid').replaceChildren(...Array.from({
    length: s.capacity
  }, (_, i) => {
    let used = s.connected && i < s.reserved;
    let box = element('div', undefined, 'slot' + (used ? ' used' : ''));
    box.append(element('b', String(i + 1).padStart(2, '0')), element('span', s.connected ? (used ? '预留' : '空闲') : '未知'));
    return box;
  }));
  if (!s.nodes.length) empty($('node-list'), '无节点数据');
  else $('node-list').replaceChildren(...s.nodes.map(n => {
    const row = element('div', undefined, 'node');
    const icon = element('div', n.role === 'control-plane' ? '◆' : '▥', 'node-icon');
    const info = element('div');
    info.append(element('strong', n.name), element('small', `${n.role} · ${n.cpu} CPU · ${n.gpu} GPU`));
    const status = element('span', undefined, 'node-status' + (n.ready ? '' : ' bad'));
    status.append(element('i', undefined, 'dot ' + (n.ready ? 'ok' : 'bad')), document.createTextNode(n.ready ? 'Ready' : 'NotReady'));
    row.append(icon, info, status);
    return row;
  }));
  text('node-version', s.nodes[0]?.version || '—');
  text('last-update', `最后更新 ${time(s.timestamp)}`);
  const controller = s.controller;
  text('controller-status', controller ? ({
    running: '运行中',
    complete: '已完成',
    failed: '失败'
  } [controller.status] || controller.status) : '空闲');
  text('controller-run', controller?.run || '—');
  drawJobs();
  drawTimeline();
  document.querySelectorAll('.new-run').forEach(b => {
    b.disabled = !s.can_submit;
    b.title = s.can_submit ? '提交新的任务批次' : '当前有未完成任务或集群不可用';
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
  row.append(name, status, element('td', String(job.slots)), element('td', job.nodes?.join(', ') || '—'), element('td', time(job.created)));
  if (actions) {
    const cell = element('td');
    const btn = element('button', '查看日志', 'text-button');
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
      cell = element('td', '暂无匹配任务', 'empty');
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
    empty($('timeline'), '本控制台尚无新调度事件。');
    return;
  }
  $('timeline').replaceChildren(...events.slice().reverse().slice(0, 30).map(e => {
    const row = element('div', undefined, 'event');
    const content = element('div');
    const title = {
      queued: '任务已入队',
      released: 'Job 已准入',
      finished: '调度批次结束',
      error: '控制器错误'
    } [e.event] || e.event;
    let detail = e.event === 'released' ? `${e.job} · 已预留 ${e.reserved_slots_after}/4` : e.event === 'finished' ? `完成 ${e.complete} · 失败 ${e.failed}` : e.event === 'queued' ? `${e.run} · ${e.jobs} 个任务` : e.message || e.run;
    content.append(element('strong', title), element('span', detail));
    row.append(element('i', undefined, 'dot ' + (e.event === 'error' ? 'bad' : 'ok')), content, element('time', time(e.timestamp)));
    return row;
  }));
}
async function showLog(name) {
  text('log-title', name);
  text('log-content', '读取日志…');
  $('log-dialog').showModal();
  try {
    const data = await api('/api/logs?job=' + encodeURIComponent(name));
    text('log-content', data.logs || '暂无日志');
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
      name: '任务名',
      slots: '逻辑槽',
      seconds: '执行秒数'
    } [field]);
    if (field === 'name') {
      input.placeholder = 'example-job';
      input.pattern = '[a-z0-9]([a-z0-9-]*[a-z0-9])?';
      input.maxLength = 38;
    } else {
      input.min = 1;
      input.max = field === 'slots' ? 4 : 3600;
    }
    row.append(input);
  }
  const remove = element('button', '×', 'icon-button');
  remove.type = 'button';
  remove.setAttribute('aria-label', '删除任务');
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
    toast(`已提交 ${result.jobs} 个 Kubernetes Job`);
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
    empty($(id), '当前筛选无历史数据');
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
    empty($('energy-chart'), '当前筛选无历史数据');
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
    ctx.fillText("暂无典型电价数据，请指定 --prices CSV。", 16, 30);
    $("tariff-legend").replaceChildren();
    return;
  }
  const keys = season === "all" ? ["spring", "summer", "autumn", "winter"] : [season],
    names = {
      spring: "春季",
      summer: "夏季",
      autumn: "秋季",
      winter: "冬季"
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

function drawResearch() {
  if (!research) return;
  $('research-message').hidden = research.available;
  if (!research.available) text('research-message', '未连接历史实验目录。请使用 --results 指定原始结果目录。');
  text('research-source', research.available ? `${research.source} · ${research.evaluations} 次评估` : '暂无历史数据');
  const season = $('season').value,
    load = $('load').value,
    policy = $('policy').value;
  const selected = colors.filter(p => policy === 'all' || p === policy);
  const match = r => (season === 'all' || r.season === season) && (load === 'all' || r.load === Number(load));
  const rows = research.rows.filter(match),
    energies = research.energy.filter(match),
    forecasts = research.forecast.filter(r => season === 'all' || r.season === season);
  const by = (data, key) => selected.map(p => ({
    policy: p,
    value: mean(data.filter(r => r.policy === p), key)
  })).filter(e => Number.isFinite(e.value));
  bars('cost-chart', by(rows, 'cost'), ' $');
  bars('wait-chart', by(rows, 'wait'), ' m');
  energyBars(selected.map(p => ({
    policy: p,
    grid: mean(energies.filter(r => r.policy === p), 'grid'),
    pv: mean(energies.filter(r => r.policy === p), 'pv')
  })).filter(e => Number.isFinite(e.grid)));
  bars('forecast-chart', by(forecasts, 'pv_mae'), ' W');
  drawTariff(season);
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
let replayData;
async function refreshReplay(){
  try{replayData=await api('/api/replay'+($("replay-run").value?'?run='+encodeURIComponent($("replay-run").value):'')); const select=$("replay-run");select.replaceChildren(...replayData.runs.map(r=>{const o=element('option',r);o.value=r;return o;}));select.value=replayData.run;if(!select.options.length){text('replay-status','暂无实验记录，请配置历史数据后运行实验。');return;}text('replay-status',`${replayData.run} · ${replayData.results.length} 个已完成场景 ${replayData.finished?'· 完成':'· 运行或等待中'}`);text('replay-events',replayData.events.slice(-10).map(e=>`${e.event} ${e.policy||''} ${e.minute??''} ${e.job??''}`).join('\n')); const s=replayData.latest_sample;if(s)drawReplayForecast(s);drawMatched(replayData.results);if(s)text('replay-sample',`策略 ${s.policy}\n模拟分钟 ${s.minute}\nGPU ${s.used}/448 · 等待 ${s.queue}\n实际光伏 ${s.pv_w.toFixed(1)} W\n预测中位数 W: ${s.forecast.map(x=>x[1].toFixed(0)).join(', ')}\n累计电费 $${s.cost.toFixed(4)}`);$('replay-results').replaceChildren(...replayData.results.map(r=>{const tr=element('tr');[r.policy,r.season,r.load,r.seed,r.electricity_cost_usd.toFixed(4),r.mean_wait_minutes.toFixed(3),r.completed].forEach(v=>tr.append(element('td',String(v))));return tr;}));}catch(e){text('replay-status',e.message);}
}
$('replay-start').addEventListener('click',async()=>{try{let m=$('replay-mode').value,s=$('replay-season').value;const started=await api('/api/replay',{method:'POST',headers:{'Content-Type':'application/json','X-Tiger-Token':config.token},body:JSON.stringify({modes:m==='all'?colors:[m],seasons:s==='all'?['spring','summer','autumn','winter']:[s],loads:[.7,.9],seeds:[102,103,104],hours:Number($('replay-hours').value)})});const option=element("option",started.run);$("replay-run").append(option);$("replay-run").value=started.run;await refreshReplay();}catch(e){toast(e.message);}});
function replayExport(csv){const rows=replayData?.results||[];if(!rows.length)return;const keys=Object.keys(rows[0]);const content=csv?[keys.join(','),...rows.map(r=>keys.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n'):JSON.stringify(rows,null,2);const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:csv?'text/csv':'application/json'}));a.download=csv?'replay-results.csv':'replay-results.json';a.click();URL.revokeObjectURL(a.href);}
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
function drawMatched(rows){const parent=$('matched-comparison');const key=r=>`${r.season}/${r.load}/${r.seed}`;const baseline=new Map(rows.filter(r=>r.policy==='fifo').map(r=>[key(r),r]));parent.replaceChildren(...colors.map(mode=>{const matched=rows.filter(r=>r.policy===mode&&baseline.has(key(r)));const cost=matched.reduce((a,r)=>a+r.electricity_cost_usd,0),base=matched.reduce((a,r)=>a+baseline.get(key(r)).electricity_cost_usd,0);return element('p',`${policyNames[mode]} · ${matched.length} 配对场景 · 电费 ${cost.toFixed(4)} USD · 相对 FIFO ${base?((base-cost)/base*100).toFixed(4)+'%':'—'}`);}));}
$("replay-run").addEventListener('change',refreshReplay);
