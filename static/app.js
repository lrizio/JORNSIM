// JORNSIM front end: Three.js globe fed by the FastAPI server.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const RE_KM = 6371, HEIGHT_EXAG = 3, E_F_SPLIT_KM = 150;
const $ = id => document.getElementById(id);
const DEG = Math.PI / 180;

// ---------------------------------------------------------------- colours
const PLASMA = [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]];
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
const TURBO = [[48, 18, 59], [70, 134, 251], [26, 229, 182], [164, 252, 60], [251, 185, 56], [227, 68, 10], [122, 4, 3]];

function ramp(stops, x) {
  x = Math.min(1, Math.max(0, x)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x)), t = x - i;
  return stops[i].map((c, k) => (c + t * (stops[i + 1][k] - c)) / 255);
}
const css = (stops, x) => `rgb(${ramp(stops, x).map(c => Math.round(c * 255)).join(',')})`;
const gradient = stops => `linear-gradient(90deg, ${stops.map((_, i) => css(stops, i / (stops.length - 1))).join(',')})`;

// ------------------------------------------------------------------ scene
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.01, 50);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
renderer.setClearColor(0x070b12);
$('globe').appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = false;
controls.minDistance = 1.15;
controls.maxDistance = 6;
controls.rotateSpeed = 0.4;
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// geographic -> scene (unit sphere, y up)
function xyz(lat, lon, hKm = 0) {
  const r = 1 + hKm * HEIGHT_EXAG / RE_KM, la = lat * DEG, lo = lon * DEG;
  return [r * Math.cos(la) * Math.cos(lo), r * Math.sin(la), -r * Math.cos(la) * Math.sin(lo)];
}

const globe = new THREE.Mesh(new THREE.SphereGeometry(1, 96, 64),
                             new THREE.MeshBasicMaterial({ color: 0x0b1a2a }));
scene.add(globe);

function graticule() {
  const pts = [];
  for (let lat = -60; lat <= 60; lat += 30)
    for (let lon = -180; lon < 180; lon += 3) pts.push(...xyz(lat, lon, 1), ...xyz(lat, lon + 3, 1));
  for (let lon = -180; lon < 180; lon += 30)
    for (let lat = -87; lat < 87; lat += 3) pts.push(...xyz(lat, lon, 1), ...xyz(lat + 3, lon, 1));
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  scene.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x1b2c42 })));
}
graticule();

const ionoMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({
  vertexColors: true, transparent: true, opacity: 0.4, side: THREE.DoubleSide, depthWrite: false }));
scene.add(ionoMesh);

const footGeom = new THREE.BufferGeometry();
const footprint = new THREE.Points(footGeom, new THREE.PointsMaterial({
  size: 0.009, vertexColors: true, sizeAttenuation: true }));
scene.add(footprint);

const rayGroup = new THREE.Group();
scene.add(rayGroup);
const RAY_MAT = {
  F: new THREE.LineBasicMaterial({ color: 0xff5a3c }),
  E: new THREE.LineBasicMaterial({ color: 0x4aa3ff }),
  out: new THREE.LineBasicMaterial({ color: 0x566578, transparent: true, opacity: 0.5 }),
};

// ------------------------------------------------------------------ state
let tx = { lat: 0, lon: 0 }, beams = [], shown = -1, scanning = false, socket = null;
let fof2Range = [0, 1];

function params() {
  return { freq: +$('freq').value, ut: +$('ut').value, boresight: +$('bore').value,
           date: $('date').value, f107: +$('f107').value, mode: $('mode').value, target: $('target').value, hops: +$('hops').value,
           sector: 90, beam_step: 2, elev_max: 60 };
}

function labels() {
  const p = params();
  $('freqv').textContent = p.freq.toFixed(1) + ' MHz';
  $('utv').textContent = String(Math.floor(p.ut)).padStart(2, '0') + ':' + (p.ut % 1 ? '30' : '00');
  $('borev').textContent = p.boresight + '°';
}

// ------------------------------------------------------------ ionosphere
async function loadIonosphere() {
  const p = params();
  const g = await (await fetch(`/api/ionosphere?date=${p.date}&ut=${p.ut}&f107=${p.f107}&hops=${p.hops}`)).json();
  const nLat = g.lats.length, nLon = g.lons.length, pos = [], col = [], idx = [];
  const flat = g.fof2.flat();
  fof2Range = [Math.min(...flat), Math.max(...flat)];
  for (let i = 0; i < nLat; i++)
    for (let j = 0; j < nLon; j++) {
      pos.push(...xyz(g.lats[i], g.lons[j], 2));
      col.push(...ramp(VIRIDIS, (g.fof2[i][j] - fof2Range[0]) / (fof2Range[1] - fof2Range[0])));
    }
  for (let i = 0; i < nLat - 1; i++)
    for (let j = 0; j < nLon - 1; j++) {
      const a = i * nLon + j, b = a + 1, c = a + nLon, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geom.setIndex(idx);
  ionoMesh.geometry.dispose();
  ionoMesh.geometry = geom;
  legend();
}

// ------------------------------------------------------------------ scan
function startScan() {
  if (socket) socket.close();
  beams = [];
  shown = -1;
  scanning = true;
  drawFootprint();
  rayGroup.clear();
  status();
  const ws = socket = new WebSocket(`ws://${location.host}/ws/scan`);
  ws.onopen = () => ws.send(JSON.stringify(params()));
  ws.onmessage = ev => {
    if (ws !== socket) return;                  // a newer scan has started
    const m = JSON.parse(ev.data);
    if (m.done) { scanning = false; status(); return; }
    beams.push(m);
    drawFootprint();
    showBeam(beams.length - 1);
    status(m.count);
  };
}

function colourOf(landing, i) {
  if ($('colour').value === 'snr') return ramp(TURBO, (landing.snr[i] - 0) / 60);
  return ramp(PLASMA, (landing.apogee[i] - 90) / 230);
}

// a beam's landings: its first hop, then any further hops
const landings = b => [b, ...b.more];

function drawFootprint() {
  const pos = [], col = [];
  for (const b of beams)
    for (const hop of landings(b))
      hop.landed.forEach((ok, i) => {
        if (!ok) return;
        pos.push(...xyz(hop.lat[i], hop.lon[i], 3));
        col.push(...colourOf(hop, i));
      });
  footGeom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  footGeom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  footGeom.computeBoundingSphere();
  updateTarget();
}

// ----------------------------------------------------------------- target
// One target sits in the scan area, ringed so it stands out. It starts
// 1500 km out on the boresight; a click on the globe moves it.
const RING_KM = 90, NEAR_KM = 120, DETECT_DB = 10;
let target = null, targetPlaced = false;
const targetMat = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide });
const targetRing = new THREE.Mesh(
  new THREE.RingGeometry((RING_KM - 9) / RE_KM, (RING_KM + 9) / RE_KM, 64), targetMat);
const targetDot = new THREE.Mesh(new THREE.SphereGeometry(0.0035, 12, 8), targetMat);
targetRing.visible = targetDot.visible = false;
scene.add(targetRing, targetDot);

function destination(lat, lon, az, km) {
  const la = lat * DEG, d = km / RE_KM, a = az * DEG;
  const la2 = Math.asin(Math.sin(la) * Math.cos(d) + Math.cos(la) * Math.sin(d) * Math.cos(a));
  const lo2 = lon * DEG + Math.atan2(Math.sin(a) * Math.sin(d) * Math.cos(la),
                                     Math.cos(d) - Math.sin(la) * Math.sin(la2));
  return { lat: la2 / DEG, lon: lo2 / DEG };
}

function rangeBearing(lat1, lon1, lat2, lon2) {
  const a = xyz(lat1, lon1), b = xyz(lat2, lon2);
  const km = RE_KM * Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  const dl = (lon2 - lon1) * DEG, la1 = lat1 * DEG, la2 = lat2 * DEG;
  const az = Math.atan2(Math.sin(dl) * Math.cos(la2),
                        Math.cos(la1) * Math.sin(la2) - Math.sin(la1) * Math.cos(la2) * Math.cos(dl));
  return [km, (az / DEG + 360) % 360];
}

function updateTarget() {
  const p = params();
  if (!targetPlaced) target = destination(tx.lat, tx.lon, p.boresight, 1500);
  const here = xyz(target.lat, target.lon, 8);
  targetRing.position.set(...here);
  targetRing.lookAt(0, 0, 0);
  targetDot.position.set(...here);
  targetRing.visible = targetDot.visible = true;

  // the strongest ray landing near the target says how well it is seen
  const c = xyz(target.lat, target.lon), near = Math.cos(NEAR_KM / RE_KM);
  let best = null;
  for (const b of beams)
    for (const hop of landings(b))
      hop.landed.forEach((ok, i) => {
        if (!ok || hop.snr[i] === null) return;
        const q = xyz(hop.lat[i], hop.lon[i]);
        if (c[0] * q[0] + c[1] * q[1] + c[2] * q[2] >= near && (best === null || hop.snr[i] > best))
          best = hop.snr[i];
      });
  let verdict, colour;
  if (scanning && !beams.length) { verdict = 'computing…'; colour = 0xffffff; }
  else if (best === null) { verdict = '<b>not illuminated</b> at this frequency'; colour = 0xff5050; }
  else if (best >= DETECT_DB) { verdict = `<b>detectable</b>, ${best.toFixed(0)} dB above noise and clutter`; colour = 0x4dff88; }
  else { verdict = `<b>too weak</b>, ${best.toFixed(0)} dB against noise and clutter`; colour = 0xff5050; }
  targetMat.color.setHex(colour);
  const [km, az] = rangeBearing(tx.lat, tx.lon, target.lat, target.lon);
  $('targetinfo').innerHTML = `Target: ${$('target').selectedOptions[0].text}, <b>${km.toFixed(0)} km</b> ` +
    `at <b>${az.toFixed(0)}°</b><br>${verdict}`;
}

// a click (not a drag) on the globe moves the target there
const picker = new THREE.Raycaster();
let pressedAt = null;
renderer.domElement.addEventListener('pointerdown', e => { pressedAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!pressedAt || Math.hypot(e.clientX - pressedAt[0], e.clientY - pressedAt[1]) > 4) return;
  picker.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1), camera);
  const hit = picker.intersectObject(globe)[0];
  if (!hit) return;
  const v = hit.point.normalize();
  target = { lat: Math.asin(v.y) / DEG, lon: Math.atan2(-v.z, v.x) / DEG };
  targetPlaced = true;
  $('preset').value = '';
  updateTarget();
});

// named places: value is "type|lat|lon"; picking one sets the target type too
$('preset').addEventListener('change', e => {
  if (!e.target.value) return;
  const [type, lat, lon] = e.target.value.split('|');
  $('target').value = type;
  target = { lat: +lat, lon: +lon };
  targetPlaced = true;
  $('target').dispatchEvent(new Event('change'));   // refresh the link budget for the new type
  updateTarget();
});

$('resettarget').addEventListener('click', () => {
  targetPlaced = false;
  $('preset').value = '';
  updateTarget();
});

function showBeam(k) {
  shown = k;
  for (const line of rayGroup.children) line.geometry.dispose();
  rayGroup.clear();
  const b = beams[k];
  if (!b) return;
  b.paths.forEach((path, i) => {
    if (i % 2) return;                          // every 2nd degree is plenty
    const pts = [];
    for (const [lat, lon, h] of path) pts.push(...xyz(lat, lon, h));
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    const mat = !b.landed[i] ? RAY_MAT.out : b.apogee[i] < E_F_SPLIT_KM ? RAY_MAT.E : RAY_MAT.F;
    rayGroup.add(new THREE.Line(g, mat));
  });
}

function status(count) {
  const p = params();
  let landed = 0, total = 0, skip = Infinity, far = 0;
  const gridEdge = p.hops > 1 ? 8300 : 5500;    // beyond this the ionosphere grid ends
  for (const b of beams) {
    b.landed.forEach((ok, i) => {
      total++;
      if (!ok) return;
      landed++;
      skip = Math.min(skip, b.range[i]);
    });
    for (const hop of landings(b))
      hop.landed.forEach((ok, i) => {
        if (ok && hop.range[i] < gridEdge) far = Math.max(far, hop.range[i]);
      });
  }
  const head = scanning ? (beams.length ? `Scanning… beam ${beams.length}${count ? ' of ' + count : ''}`
                                        : 'Computing the scan…')
                        : `Scan complete, ${beams.length} beams`;
  const az = beams[shown] ? `beam <b>${beams[shown].az.toFixed(0)}°</b>` : '';
  $('status').innerHTML = `${head} ${az}<br>` + (landed
    ? `<b>${landed}</b> of ${total} rays return<br>skip distance <b>${skip.toFixed(0)} km</b>, far edge <b>${far.toFixed(0)} km</b>`
    : total ? `No returns: ${p.freq} MHz penetrates the ionosphere` : '');
}

function legend() {
  const snr = $('colour').value === 'snr';
  $('legtitle').textContent = snr ? 'Signal / (noise + clutter), dB' : 'Reflection height (km)';
  $('bar').style.background = gradient(snr ? TURBO : PLASMA);
  $('leglo').textContent = snr ? '0' : '90';
  $('leghi').textContent = snr ? '60' : '320';
}

// ----------------------------------------------------------- link budget
async function runLink() {
  const p = params(), btn = $('runlink');
  btn.disabled = true;
  btn.textContent = 'Sweeping 5–30 MHz…';
  try {
    const r = await (await fetch(`/api/link?date=${p.date}&ut=${p.ut}&f107=${p.f107}&az=${p.boresight}&mode=${p.mode}&target=${p.target}&hops=${p.hops}`)).json();
    drawHeat(r, p);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run frequency sweep';
  }
}

function drawHeat(r, p) {
  const cv = $('heat'), g = cv.getContext('2d');
  const L = 62, T = 14, W = cv.width - L - 70, H = cv.height - T - 50;
  const nF = r.freqs.length, nR = r.edges.length - 1;
  const vals = r.snr.flat().filter(v => v !== null);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const fStep = r.freqs[1] - r.freqs[0], f0 = r.freqs[0] - fStep / 2, f1 = r.freqs[nF - 1] + fStep / 2;
  const X = km => L + W * km / r.edges[nR], Y = f => T + H * (1 - (f - f0) / (f1 - f0));
  g.clearRect(0, 0, cv.width, cv.height);
  g.fillStyle = '#0c1522';
  g.fillRect(L, T, W, H);
  for (let i = 0; i < nF; i++)
    for (let j = 0; j < nR; j++) {
      if (r.snr[i][j] === null) continue;
      g.fillStyle = css(TURBO, (r.snr[i][j] - lo) / (hi - lo));
      g.fillRect(X(r.edges[j]), Y(r.freqs[i] + fStep / 2), W / nR + 1, H / nF + 1);
    }
  const curve = (ys, colour, width) => {
    g.strokeStyle = colour; g.lineWidth = width; g.beginPath();
    let pen = false;
    ys.forEach((f, j) => {
      if (f === null) { pen = false; return; }
      const x = X((r.edges[j] + r.edges[j + 1]) / 2), y = Y(f);
      pen ? g.lineTo(x, y) : g.moveTo(x, y);
      pen = true;
    });
    g.stroke();
  };
  curve(r.muf, '#ffffff', 3);
  curve(r.best, '#ff4dd2', 3);
  g.fillStyle = '#d6e2f0'; g.font = '20px Segoe UI'; g.textAlign = 'center';
  for (let km = 0; km <= r.edges[nR]; km += 1000) g.fillText(km, X(km), T + H + 24);
  g.fillText('Ground range (km)', L + W / 2, T + H + 46);
  g.textAlign = 'right';
  for (let f = 5; f <= f1; f += 5) g.fillText(f, L - 8, Y(f) + 7);
  g.save(); g.translate(18, T + H / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center';
  g.fillText('Frequency (MHz)', 0, 0); g.restore();
  for (let k = 0; k < H; k++) { g.fillStyle = css(TURBO, 1 - k / H); g.fillRect(L + W + 14, T + k, 14, 1.5); }
  g.fillStyle = '#d6e2f0'; g.textAlign = 'left';
  g.fillText(hi.toFixed(0), L + W + 32, T + 16);
  g.fillText(lo.toFixed(0), L + W + 32, T + H);
  $('linknote').innerHTML = `Signal / (noise + clutter) in dB for the ${$('target').selectedOptions[0].text}, ` +
    `${p.hops > 1 ? p.hops + ' hops, ' : ''}az ${p.boresight}°, ` +
    `${$('utv').textContent} UT, mode ${p.mode}. ` +
    `<span style="color:#fff">White</span>: MUF. <span style="color:#ff4dd2">Magenta</span>: best frequency.`;
}

// ------------------------------------------------------------------- run
let timer = null;
function changed() {
  labels();
  clearTimeout(timer);
  timer = setTimeout(() => { loadIonosphere(); startScan(); }, 350);
}
for (const id of ['freq', 'ut', 'bore']) $(id).addEventListener('input', changed);
for (const id of ['date', 'f107', 'mode', 'target', 'hops']) $(id).addEventListener('change', changed);
$('colour').addEventListener('change', () => { legend(); drawFootprint(); });
$('showiono').addEventListener('change', e => { ionoMesh.visible = e.target.checked; });
$('showrays').addEventListener('change', e => { rayGroup.visible = e.target.checked; });
$('runlink').addEventListener('click', runLink);

// once a scan is complete the beam keeps sweeping through the stored beams
setInterval(() => {
  if (scanning || !beams.length) return;
  showBeam((shown + 1) % beams.length);
  status();
}, 160);

async function init() {
  const cfg = await (await fetch('/api/config')).json();
  tx = cfg.tx;
  $('version').textContent = `v${cfg.version} · ${cfg.build}`;
  document.title = 'JORNSIM v' + cfg.version;

  const coast = await (await fetch('/api/coastlines')).json(), pts = [];
  for (const line of coast)
    for (let i = 0; i < line.length - 1; i++)
      pts.push(...xyz(line[i][1], line[i][0], 4), ...xyz(line[i + 1][1], line[i + 1][0], 4));
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  scene.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x7fb2e0 })));

  const marker = new THREE.Mesh(new THREE.SphereGeometry(0.006, 16, 12),
                                new THREE.MeshBasicMaterial({ color: 0xffffff }));
  marker.position.set(...xyz(tx.lat, tx.lon, 5));
  scene.add(marker);

  camera.position.set(...xyz(tx.lat + 14, tx.lon - 6).map(v => v * 2.1));
  controls.update();
  labels();
  legend();
  await loadIonosphere();
  startScan();
}

renderer.setAnimationLoop(time => {
  controls.update();
  targetRing.scale.setScalar(1 + 0.15 * Math.sin(time / 300));     // gentle pulse
  renderer.render(scene, camera);
});
init();
