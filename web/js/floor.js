/* Floor supervisor view -- live, driven by the WebSocket. */

document.getElementById('chrome').innerHTML = navBar('/floor');

let LAST = null;

function renderKpis(d) {
  const k = d.kpi || {};
  const el = document.getElementById('kpis');
  el.innerHTML = [
    kpiTile('Stations over pressure 1.0', fmt.int(k.stations_over_pressure_1?.value),
            k.stations_over_pressure_1?.provenance, { accent: true }),
    kpiTile('Mean line pressure', fmt.n(k.mean_pressure?.value, 3),
            k.mean_pressure?.provenance),
    kpiTile('Grade A alerts', fmt.int(k.grade_a_alerts?.value),
            k.grade_a_alerts?.provenance),
    kpiTile('Stale stations', fmt.int(k.stale_stations?.value),
            k.stale_stations?.provenance),
  ].join('');
  wireTips(el);
}

function renderZones(stations) {
  const zones = [];
  let cur = null;
  stations.forEach((s) => {
    if (!cur || cur.zone !== s.zone) { cur = { zone: s.zone, n: 0 }; zones.push(cur); }
    cur.n += 1;
  });
  const total = stations.length;
  document.getElementById('zones').innerHTML = zones.map((z) =>
    `<div class="zone-tag" style="flex:${z.n / total} 0 0">${z.zone.replace('_', ' ')}</div>`
  ).join('');
}

function renderLine(stations) {
  const map = document.getElementById('linemap');
  map.innerHTML = stations.map((s) => {
    const p = s.pressure_now;
    const h = p === null ? 6 : Math.max(6, Math.min(100, (p / 1.4) * 100));
    const cls = ['station'];
    if (s.coverage === 'dark') cls.push('dark-tier');
    if (!s.up) cls.push('down');
    const title = `S${s.id} ${s.name} | ${s.coverage} | pressure ` +
      (p === null ? 'unknown' : p.toFixed(3)) +
      ` | buffer ${s.buffer_out}/${s.buffer_capacity}` +
      (s.staleness_s > 150 ? ` | STALE ${Math.round(s.staleness_s)}s` : '');
    return `<div class="${cls.join(' ')}" title="${escapeHtml(title)}"
              data-station="${s.id}" data-vin="${s.last_vin}">
      <div class="fill" style="height:${h}%;background:${pressureColour(p)}"></div>
      <div class="sid">${s.id}</div></div>`;
  }).join('');
  map.querySelectorAll('.station').forEach((el) => {
    el.onclick = () => traceCohort(+el.dataset.station, +el.dataset.vin);
  });
}

function renderHeat(d) {
  const g = d.heatmap.grid;
  const bins = d.heatmap.bins;
  const step = d.heatmap.horizon_min / bins;
  let head = '<tr><th></th>';
  for (let b = 0; b < bins; b++) {
    head += `<td class="axis">${(b % 5 === 0) ? Math.round(b * step) : ''}</td>`;
  }
  head += '</tr>';
  const rows = g.map((row, i) => {
    const cells = row.map((v) =>
      `<td style="background:${pressureColour(v)}" title="S${i + 1}: ${v === null ? 'n/a' : v.toFixed(3)}"></td>`
    ).join('');
    return `<tr><th>S${i + 1}</th>${cells}</tr>`;
  }).join('');
  document.getElementById('heat').innerHTML =
    `<table>${head}${rows}<tr><th></th><td class="axis" colspan="${bins}">minutes ahead</td></tr></table>`;
}

function renderAlerts(alerts) {
  const el = document.getElementById('alerts');
  if (!alerts || !alerts.length) {
    el.innerHTML = '<p class="muted">No candidate alerts in the current horizon.</p>';
    return;
  }
  el.innerHTML = alerts.map((a) => `
    <div class="alert ${a.grade}">
      <div class="row1">
        <span class="grade ${a.grade}">${a.grade}</span>
        <span class="where">S${a.station_id} ${escapeHtml(a.station_name)}</span>
        <span class="tag ${a.coverage}">${a.coverage}</span>
        <span class="money">${fmt.money(a.expected_cost)}</span>
      </div>
      <div class="meta">
        <span>${a.variant} ${a.vin}</span>
        <span>P ${fmt.pct(a.p_defect, 2)}</span>
        <span>pressure ${fmt.n(a.pred_pressure, 2)}</span>
        <span>in ${fmt.n(a.lead_min, 0)} min</span>
        <span>conf ${fmt.n(a.forecast_confidence, 2)}</span>
      </div>
      <div class="narr">${escapeHtml(a.narrative)}</div>
      <button data-s="${a.station_id}" data-v="${a.vin}">Trace cohort</button>
    </div>`).join('');
  el.querySelectorAll('button').forEach((b) => {
    b.onclick = () => traceCohort(+b.dataset.s, +b.dataset.v);
  });
}

async function traceCohort(station, vin) {
  const box = document.getElementById('cohort');
  box.innerHTML = '<p class="muted">tracing...</p>';
  try {
    const c = await getJSON(`/api/cohort/${station}/${vin}`);
    if (c.error) { box.innerHTML = `<p class="muted">${escapeHtml(c.error)}</p>`; return; }
    const s = c.summary;
    box.innerHTML = `
      <div class="warnbox" style="margin:10px 0 12px">${escapeHtml(c.narrative)}</div>
      <div class="kpis" style="margin-bottom:12px">
        ${kpiTile('Cohort size', fmt.int(s.n_members),
                  'vehicles that passed the attributed station inside the drift window, reconstructed from telemetry only (trace/cohort.py)', { accent: true })}
        ${kpiTile('Still on the line', fmt.int(s.n_still_in_line),
                  'cohort members whose last observed station is not the final one -- these can still be pulled')}
        ${kpiTile('Peak member risk', fmt.pct(s.max_risk, 2),
                  'highest calibrated P(defect) among cohort members at that station')}
      </div>
      <table class="data">
        <tr><th>VIN</th><th>var</th><th class="num">risk</th>
            <th class="num">at station</th><th>status</th></tr>
        ${c.members.map((m) => `<tr>
          <td class="num">${m.vin}</td><td>${m.variant}</td>
          <td class="num">${m.risk === null ? '--' : fmt.pct(m.risk, 2)}</td>
          <td class="num">${m.position}</td>
          <td>${m.in_line ? '<span style="color:var(--warn)">on line</span>'
                          : '<span class="muted">shipped</span>'}</td>
        </tr>`).join('')}
      </table>`;
    wireTips(box);
  } catch (e) {
    box.innerHTML = `<p class="muted">${escapeHtml(e.message)}</p>`;
  }
}

document.getElementById('demo-trace').onclick = async () => {
  const d = await getJSON('/api/demo_defect');
  if (d && d.vin) traceCohort(d.station_id, d.vin);
};

function apply(d) {
  if (d.error) return;
  LAST = d;
  document.getElementById('simclock').textContent = fmt.clock(d.t_now);
  document.getElementById('speed').textContent =
    d.speed ? `· day ${d.day} · ${d.speed}x` : '';
  if (d.stations) { renderZones(d.stations); renderLine(d.stations); }
  if (d.heatmap) renderHeat(d);
  renderKpis(d);
  renderAlerts(d.alerts);
}

connect(apply, (up) => {
  document.getElementById('pulse').style.background =
    up ? 'var(--ok)' : 'var(--bad)';
});
getJSON('/api/state').then(apply).catch(() => {});
