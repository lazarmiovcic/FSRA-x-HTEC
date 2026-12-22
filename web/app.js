const get = (id) => document.getElementById(id);
const format = (n, digits = 1) => n.toLocaleString('sr-Latn', {minimumFractionDigits: digits, maximumFractionDigits: digits});
const buttons = ['play', 'restart', 'tv', 'download'];
const wheels = [0, 1, 2, 3].map((n) => ({
  graphic: get(`wheel-${n}`), meter: get(`torque-${n}`), label: get(`torque-label-${n}`),
}));
const mapPoints = [];
let mapLayer, mapMarkers;
let busy = false;
let replay, projected, routeRequest, projectReplay;
let endurance;
let elapsed = 0;
let startedAt = null;
let animationFrame = 0;

function status(text, error = false) {
  const target = get('status');
  target.textContent = text;
  target.classList.toggle('error', error);
}

function syncMap() {
  if (mapLayer) {
    const line = mapPoints.length > 2 ? [...mapPoints, mapPoints[0]] : mapPoints;
    mapLayer.setLatLngs(line);
    mapMarkers.clearLayers();
    mapPoints.forEach((point, index) => L.circleMarker(point, {
      radius: index === 0 ? 5 : 3, color: '#12201f', fillColor: '#d0f276', fillOpacity: 1, weight: 1,
    }).addTo(mapMarkers));
  }
  get('point-count').textContent = `${mapPoints.length} tačaka`;
  get('undo').disabled = busy || mapPoints.length === 0;
  get('clear').disabled = busy || mapPoints.length === 0;
  get('simulate').disabled = busy || mapPoints.length < 4;
  get('example').disabled = busy;
  get('skidpad').disabled = busy;
  get('import').disabled = busy;
  get('mass').disabled = busy;
  ['width', 'model', 'optimize', 'endurance-run', 'endurance-km', 'dry-mass'].forEach((id) => { get(id).disabled = busy; });
}

function initMap() {
  const map = L.map('map').setView([44.8323, 20.3413], 17);
  get('map-message').remove();
  L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    attribution: 'Imagery © Esri', maxNativeZoom: 19, maxZoom: 22,
  }).addTo(map);
  mapLayer = L.polyline([], {color: '#d0f276', weight: 4}).addTo(map);
  mapMarkers = L.layerGroup().addTo(map);
  map.on('click', (event) => {
    if (!busy && mapPoints.length < 400) {
      mapPoints.push([event.latlng.lat, event.latlng.lng]);
      syncMap();
    }
  });
}

function loadMap() {
  const css = document.createElement('link');
  css.rel = 'stylesheet';
  css.href = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.css';
  css.integrity = 'sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=';
  css.crossOrigin = 'anonymous';
  document.head.append(css);
  const script = document.createElement('script');
  script.src = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.js';
  script.integrity = 'sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=';
  script.crossOrigin = 'anonymous';
  script.onload = initMap;
  script.onerror = () => { get('map-message').textContent = 'Mapa se nije učitala. Probna staza je dostupna.'; };
  document.head.append(script);
}

function projector(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const scale = Math.min(564 / Math.max(maxX - minX, 1), 236 / Math.max(maxY - minY, 1));
  return ([x, y]) => [320 + scale * (x - (minX + maxX) / 2), 155 - scale * (y - (minY + maxY) / 2)];
}

function svgPoints(points) {
  return points.map(([x, y]) => `${x},${y}`).join(' ');
}

function placeTrack() {
  const bounds = replay.bounds || {};
  const outlines = replay.outlines || [];
  const scene = [...replay.xy, ...(bounds.left || []), ...(bounds.right || []), ...outlines.flat()];
  for (const mode of Object.values(replay.modes)) scene.push(...(mode.positions || []));
  projectReplay = projector(scene);
  const route = replay.xy.map(projectReplay);
  const points = svgPoints(route);
  get('track-edge').setAttribute('points', outlines.length ? '' : points);
  get('track-surface').setAttribute('points', outlines.length ? '' : points);
  get('skidpad-outlines').setAttribute('d', outlines.map((line) => `M${svgPoints(line.map(projectReplay))}`).join(' '));
  get('left-boundary').setAttribute('points', svgPoints((bounds.left || []).map(projectReplay)));
  get('right-boundary').setAttribute('points', svgPoints((bounds.right || []).map(projectReplay)));
  get('centerline').setAttribute('points', svgPoints((bounds.optimized ? bounds.center : []).map(projectReplay)));
  get('car').setAttribute('visibility', 'visible');
  get('start').setAttribute('visibility', 'visible');
  get('start').setAttribute('cx', route[0][0]);
  get('start').setAttribute('cy', route[0][1]);
}

function segmentAt(time, values) {
  let first = 0;
  let last = values.length - 1;
  while (last - first > 1) {
    const middle = (first + last) >> 1;
    if (values[middle] <= time) first = middle;
    else last = middle;
  }
  return first;
}

function currentMode() {
  return replay.modes[get('tv').checked ? 'adaptive' : 'fixed'];
}

function draw(time) {
  const mode = currentMode();
  const i = segmentAt(time, mode.time);
  const fraction = (time - mode.time[i]) / (mode.time[i + 1] - mode.time[i]);
  const [x, y] = projected[i];
  const [nextX, nextY] = projected[i + 1];
  const cx = x + (nextX - x) * fraction, cy = y + (nextY - y) * fraction;
  let heading = Math.atan2(nextY - y, nextX - x) * 180 / Math.PI;
  if (mode.heading) {
    const change = mode.heading[i + 1] - mode.heading[i];
    heading = -(mode.heading[i] + fraction * Math.atan2(Math.sin(change), Math.cos(change))) * 180 / Math.PI;
  }
  get('car').setAttribute('transform', `translate(${cx} ${cy}) rotate(${heading})`);
  const trail = [...projected.slice(Math.max(0, i - 12), i + 1), [cx, cy]];
  get('trail').setAttribute('points', svgPoints(trail));
  const speed = mode.speed[i] + (mode.speed[i + 1] - mode.speed[i]) * fraction;
  get('elapsed').textContent = `${format(time)} s`;
  get('speed').textContent = `${format(speed, 0)} km/h`;
  get('power').textContent = `${format(mode.power[i])} / ${format(replay.powerLimit, 0)} kW`;
  get('yaw').textContent = `${format(mode.yaw[i], 0)} Nm`;
  if (mode.yawRate) {
    get('model-note').textContent = `Yaw rate ${format(mode.yawRate[i] * 180 / Math.PI)} °/s · `
      + `referenca ${format(mode.yawReference[i] * 180 / Math.PI)} °/s · zahtjev TV ${format(mode.yawCommand[i], 0)} Nm · `
      + `greška praćenja yaw rate-a (RMS) ${format(mode.rmsYawError * 180 / Math.PI)} °/s`
      + (mode.withinCorridor ? '' : ' · Izlazak iz koridora');
    const slip = Math.max(...mode.slip[i].map(Math.abs)) * 180 / Math.PI;
    get('tire-note').textContent = `Ugao prednjih točkova ${format(mode.steer[i] * 180 / Math.PI)}° · `
      + `najveći ugao klizanja ${format(slip)}° · referentni tempo vozača 84% QSS profila`;
  }
  wheels.forEach((wheel, n) => {
    const torque = mode.torque[i][n];
    wheel.meter.max = replay.torqueLimit;
    wheel.meter.value = torque;
    wheel.label.textContent = `${format(torque, 0)} Nm`;
    wheel.graphic.setAttribute('fill', `hsl(${202 - 123 * Math.min(1, torque / replay.torqueLimit)} 70% 59%)`);
  });
}

function pause() {
  cancelAnimationFrame(animationFrame);
  startedAt = null;
  get('play').textContent = 'Pokreni';
}

function resetReplay() {
  pause();
  elapsed = 0;
  const mode = currentMode();
  projected = (mode.positions || replay.xy).map(projectReplay);
  const valid = mode.lapTime !== null && mode.withinCorridor !== false;
  const base = replay.modes.fixed;
  get('lap-label').textContent = replay.geometry === 'skidpad' ? 'Mjereni prosjek' : 'Krug';
  if (replay.geometry === 'skidpad') {
    get('score-right').value = mode.timedRight.toFixed(4);
    get('score-left').value = mode.timedLeft.toFixed(4);
    updateSkidpadScore();
  }
  get('lap').textContent = valid ? `${format(mode.lapTime, 2)} s` : (mode.lapTime === null ? 'Prekid' : 'Van staze');
  const delta = valid && base.lapTime !== null && base.withinCorridor !== false ? mode.lapTime - base.lapTime : null;
  get('delta').textContent = delta === null ? '—' : `${delta > 0 ? '+' : ''}${format(delta, 2)} s`;
  get('model-note').hidden = !mode.yawRate;
  get('tire-note').hidden = !mode.yawRate;
  draw(0);
}

function tick(now) {
  if (startedAt === null) startedAt = now - elapsed * 1000;
  const duration = currentMode().time.at(-1);
  elapsed = Math.min((now - startedAt) / 1000, duration);
  draw(elapsed);
  if (elapsed >= duration) pause();
  else animationFrame = requestAnimationFrame(tick);
}

async function simulate(example, samples, skidpad = false) {
  if (busy) return;
  busy = true;
  pause();
  syncMap();
  buttons.forEach((id) => { get(id).disabled = true; });
  status('Računam fiksnu raspodjelu i torque vectoring…');
  try {
    const requested = {example, samples, skidpad, coordinates: mapPoints.slice(), mass: Number(get('mass').value),
      width: Number(get('width').value), model: get('model').value, optimize: get('optimize').checked};
    const response = await fetch('/simulate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(requested),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    replay = result;
    routeRequest = requested;
    placeTrack();
    get('empty').hidden = true;
    get('track-name').textContent = `${replay.name} · ${format(replay.length, 0)} m`;
    let message = 'Simulacija je spremna. Izaberi režim i pokreni vožnju.';
    if (result.geometry === 'skidpad') message = 'Skidpad · QSS simulacija četiri kruga (D, D, L, L). Mjere se drugi i četvrti krug.';
    if (replay.optimization) {
      const {solver, used, costBefore, costAfter, note} = replay.optimization;
      const reduction = costBefore > 0 ? 100 * (1 - costAfter / costBefore) : 0;
      message = used ? `${solver} · integral kvadrata zakrivljenosti je manji za ${format(reduction)}%.`
        : `${solver} · zadržana je središnja putanja unutar zadatog koridora.`;
      if (note) message += ` ${note}`;
    }
    status(message);
    resetReplay();
  } catch (error) {
    status(error.message || 'Simulacija nije završena.', true);
  } finally {
    busy = false;
    syncMap();
    buttons.forEach((id) => { get(id).disabled = !replay; });
  }
}

const scoreFields = ['score-right', 'score-left', 'score-best', 'score-cones', 'score-penalty', 'score-dq'];

function updateSkidpadScore() {
  const output = get('score-result');
  if (get('score-dq').checked) {
    output.textContent = 'Diskvalifikacija · 0 / 50 poena.';
    return;
  }
  const [right, left, best, cones, penalty] = scoreFields.slice(0, 5).map((field) => Number(get(field).value));
  if (![right, left, best].every((time) => Number.isFinite(time) && time > 0)
      || !Number.isInteger(cones) || cones < 0 || !Number.isFinite(penalty) || penalty < 0) {
    output.textContent = 'Unesi oba mjerena kruga, najbrže korigovano vrijeme i važeće kazne.';
    return;
  }
  const team = (right + left) / 2 + 0.2 * cones + penalty;
  const maximum = 1.35 * best;
  const fraction = Math.max(0, Math.min(1, (maximum - team) / (maximum - best)));
  const score = 2.5 + 47.5 * fraction ** 2;
  output.textContent = `${format(score, 2)} / 50 poena · korigovano vrijeme ${format(team, 3)} s.`;
  if (team < best) output.textContent += ' Rezultat je brži od unijete reference.';
}

async function importTrack(event) {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  try {
    if (file.size > 250000) throw new Error('CSV je prevelik.');
    const lines = (await file.text()).split(/\r?\n/).map((line) => line.trim());
    const samples = lines.filter((line) => line && !line.startsWith('#') && !line.startsWith('s_m;')).map((line) => {
      const fields = line.split(';');
      const point = [fields[1], fields[2]].map((field) => field?.trim() ? Number(field) : NaN);
      if (!point.every(Number.isFinite)) throw new Error('CSV treba da ima kolone s_m;x_m;y_m;psi_rad;kappa_radpm.');
      return point;
    });
    await simulate(false, samples);
  } catch (error) {
    status(error.message, true);
  }
}

function downloadTrack() {
  const rows = replay.curvature.map((kappa, i) => {
    const [x, y] = replay.xy[i];
    const [nextX, nextY] = replay.xy[i + 1];
    return [replay.distance[i], x, y, Math.atan2(nextY - y, nextX - x), kappa].join(';');
  });
  const file = new Blob([`# s_m;x_m;y_m;psi_rad;kappa_radpm\n${rows.join('\n')}\n`], {type: 'text/csv'});
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'custom_map_track.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function plotPack() {
  const pack = endurance.rows.find((row) => row.parallel === Number(get('pack-history').value));
  const chart = get('pack-plot');
  const add = (type, attrs, label) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', type);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (label) node.textContent = label;
    chart.append(node);
  };
  chart.replaceChildren();
  for (const y of [34, 68, 102, 136, 170]) {
    add('line', {x1: 36, y1: y, x2: 664, y2: y, stroke: '#344149'});
  }
  add('text', {x: 36, y: 19, fill: '#d0f276'}, 'SoC [%]');
  add('text', {x: 664, y: 19, fill: '#8bd3ed', 'text-anchor': 'end'}, 'Temperatura [°C]');
  for (const [value, y] of [[100, 38], [50, 106], [0, 174]]) {
    add('text', {x: 28, y, fill: '#adbdc2', 'text-anchor': 'end', 'font-size': 11}, String(value));
  }
  for (const [value, y] of [[60, 38], [40, 106], [20, 174]]) {
    add('text', {x: 672, y, fill: '#adbdc2', 'font-size': 11}, String(value));
  }
  const x = (km) => 36 + 628 * km / endurance.distanceKm;
  const traces = [
    [pack.history.map((p) => [x(p.km), 170 - 1.36 * p.soc]), '#d0f276'],
    [pack.history.map((p) => [x(p.km), 170 - 3.4 * (p.temp - 20)]), '#8bd3ed'],
  ];
  for (const [points, color] of traces) add('polyline', {points: svgPoints(points), fill: 'none', stroke: color, 'stroke-width': 2});
  add('text', {x: 36, y: 186, fill: '#adbdc2', 'font-size': 11}, '0 km');
  add('text', {x: 664, y: 186, fill: '#adbdc2', 'text-anchor': 'end', 'font-size': 11}, `${format(endurance.distanceKm)} km`);
}

function showEndurance(result) {
  endurance = result;
  const rows = get('endurance-rows');
  const select = get('pack-history');
  rows.replaceChildren();
  select.replaceChildren();
  for (const row of result.rows) {
    const tr = document.createElement('tr');
    tr.classList.toggle('best', row.parallel === result.lightest || row.parallel === result.fastest);
    const mins = Math.floor(row.time / 60);
    const values = [`${result.series}s${row.parallel}p`, `${format(row.nominalKwh, 2)} kWh`, `${format(row.packKg)} kg`,
      `${format(row.distanceKm)} km`, `${mins} min ${format(row.time % 60)} s`, `${format(row.energyKwh, 2)} kWh`,
      `${format(row.soc)}%`, `${format(row.peakTemp)} °C`, row.status];
    for (const text of values) {
      const td = document.createElement('td');
      td.textContent = text;
      tr.append(td);
    }
    rows.append(tr);
    const option = document.createElement('option');
    option.value = row.parallel;
    option.textContent = values[0];
    select.append(option);
  }
  select.value = result.fastest ?? result.rows.at(-1).parallel;
  get('endurance-results').hidden = false;
  get('endurance-status').textContent = result.lightest === null
    ? `${result.track} · Nijedan testirani paket ne završava zadatu distancu.`
    : `${result.track} · Najlakši koji završava: ${result.series}s${result.lightest}p. Najbrži: ${result.series}s${result.fastest}p.`;
  plotPack();
}

async function runEndurance() {
  if (busy) return;
  busy = true;
  syncMap();
  const statusNode = get('endurance-status');
  statusNode.classList.remove('error');
  statusNode.textContent = 'Računam potrošnju, temperaturu i SoC kroz više krugova…';
  get('endurance-results').hidden = true;
  try {
    const route = routeRequest || {example: true, width: Number(get('width').value), optimize: get('optimize').checked};
    const options = {...route, dryMass: Number(get('dry-mass').value), distanceKm: Number(get('endurance-km').value)};
    const response = await fetch('/endurance', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(options),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    showEndurance(result);
  } catch (error) {
    statusNode.classList.add('error');
    statusNode.textContent = error.message || 'Endurance proračun nije završen.';
  } finally {
    busy = false;
    syncMap();
  }
}

get('mass').addEventListener('input', () => { get('mass-value').textContent = `${get('mass').value} kg`; });
get('undo').addEventListener('click', () => { mapPoints.pop(); syncMap(); });
get('clear').addEventListener('click', () => { mapPoints.length = 0; syncMap(); });
get('simulate').addEventListener('click', () => simulate(false));
get('example').addEventListener('click', () => simulate(true));
get('skidpad').addEventListener('click', () => simulate(false, undefined, true));
scoreFields.forEach((field) => get(field).addEventListener('input', updateSkidpadScore));
get('import').addEventListener('click', () => get('track-file').click());
get('track-file').addEventListener('change', importTrack);
get('download').addEventListener('click', downloadTrack);
get('restart').addEventListener('click', resetReplay);
get('tv').addEventListener('change', resetReplay);
get('endurance-run').addEventListener('click', runEndurance);
get('pack-history').addEventListener('change', plotPack);
get('play').addEventListener('click', () => {
  if (startedAt !== null) return pause();
  if (elapsed >= currentMode().time.at(-1)) elapsed = 0;
  startedAt = performance.now() - elapsed * 1000;
  get('play').textContent = 'Pauza';
  animationFrame = requestAnimationFrame(tick);
});
loadMap();
