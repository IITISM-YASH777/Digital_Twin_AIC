/* Shared helpers. Vanilla JS, no build step, no bundler, no CDN. */

const fmt = {
  n: (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toFixed(d),
  pct: (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : (Number(v) * 100).toFixed(d) + '%',
  money: (v) => (v === null || v === undefined || Number.isNaN(v)) ? '--'
    : Number(v).toLocaleString(undefined, { maximumFractionDigits: 0 }),
  int: (v) => (v === null || v === undefined || Number.isNaN(v)) ? '--'
    : Number(v).toLocaleString(),
  clock: (s) => {
    if (s === null || s === undefined) return '--:--';
    const t = Math.floor(s % 86400);
    return String(Math.floor(t / 3600)).padStart(2, '0') + ':' +
      String(Math.floor((t % 3600) / 60)).padStart(2, '0') + ':' +
      String(t % 60).padStart(2, '0');
  },
};

/* Pressure -> colour. Neutral below the knee, accent through it, red past 1.0,
   so the eye lands on exactly the stations the model is worried about. */
function pressureColour(p) {
  if (p === null || p === undefined || Number.isNaN(p)) return '#2A2A33';
  if (p < 0.75) return '#243042';
  if (p < 0.90) return '#2E4A6B';
  if (p < 0.97) return '#5B3E8F';
  if (p < 1.00) return '#8A2FD0';
  if (p < 1.10) return '#B02A8A';
  if (p < 1.25) return '#D93A5B';
  return '#FF4D5E';
}

/* Provenance tooltips: every KPI can say what computed it. */
function wireTips(root = document) {
  let tip = document.querySelector('.tip');
  if (!tip) {
    tip = document.createElement('div');
    tip.className = 'tip';
    document.body.appendChild(tip);
  }
  root.querySelectorAll('[data-prov]').forEach((el) => {
    el.onmouseenter = (e) => {
      tip.textContent = el.dataset.prov;
      tip.style.display = 'block';
      const r = el.getBoundingClientRect();
      tip.style.left = Math.min(r.left, window.innerWidth - 360) + 'px';
      tip.style.top = (r.bottom + 8) + 'px';
    };
    el.onmouseleave = () => { tip.style.display = 'none'; };
  });
}

function kpiTile(label, value, provenance, opts = {}) {
  const cls = opts.accent ? 'value accent num' : 'value num';
  const marker = provenance
    ? `<i class="info" data-prov="${escapeHtml(provenance)}">i</i>` : '';
  return `<div class="kpi">
    <div class="label">${escapeHtml(label)}${marker}</div>
    <div class="${cls}">${value}</div>
  </div>`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}

/* WebSocket with automatic reconnect -- a dropped socket must not end the demo. */
function connect(onMessage, onStatus) {
  let ws;
  const open = () => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => onStatus && onStatus(true);
    ws.onclose = () => { onStatus && onStatus(false); setTimeout(open, 1200); };
    ws.onerror = () => ws.close();
    ws.onmessage = (e) => { try { onMessage(JSON.parse(e.data)); } catch (_) {} };
  };
  open();
  return () => ws && ws.close();
}

function navBar(active) {
  const items = [['/', 'Overview'], ['/floor', 'Floor'],
                 ['/manager', 'Manager'], ['/leadership', 'Leadership']];
  return `<header>
    <h1>DigitalTwin<span>.ai</span></h1>
    <div class="clock"><span class="pulse" id="pulse"></span>
      <span id="simclock">--:--:--</span>
      <span class="muted" id="speed"></span></div>
    <nav>${items.map(([h, t]) =>
      `<a href="${h}" class="${h === active ? 'active' : ''}">${t}</a>`).join('')}</nav>
  </header>`;
}
