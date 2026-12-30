import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.mjs';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { murkView } from './murk.js';

const H = 336, W = 448, N = H * W;
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const $ = id => document.getElementById(id);
const state = {
  manifest: null, frame: null, clean: null, depth: null, stereo: null, upload: false,
  severity: 4, heldOut: false, seed: 1, input: null, preds: {}, busy: false, queued: false,
};
const sessions = {};
let backend = 'wasm';

// Turbo colormap polynomial (Mikhailov, 2019, Apache-2.0).
function turbo(t) {
  t = Math.min(1, Math.max(0, t));
  const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [r, g, b].map(v => Math.round(255 * Math.min(1, Math.max(0, v))));
}
const LUT = Array.from({ length: 256 }, (_, i) => turbo(i / 255));
$('bar').style.background = `linear-gradient(90deg, ${[0, .25, .5, .75, 1].map(t => `rgb(${turbo(1 - t)})`).join(',')})`;

function drawRGB(canvas, planar) {
  const ctx = canvas.getContext('2d'), im = ctx.createImageData(W, H);
  for (let i = 0; i < N; i++) {
    im.data[4 * i] = planar[i] * 255; im.data[4 * i + 1] = planar[N + i] * 255;
    im.data[4 * i + 2] = planar[2 * N + i] * 255; im.data[4 * i + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}

function drawDepth(canvas, depth, lo, hi) {
  const ctx = canvas.getContext('2d'), im = ctx.createImageData(W, H);
  for (let i = 0; i < N; i++) {
    const d = depth[i];
    const [r, g, b] = d > 0 ? LUT[Math.round(255 * (1 - Math.min(1, Math.max(0, (d - lo) / (hi - lo)))))] : [20, 24, 28];
    im.data.set([r, g, b, 255], 4 * i);
  }
  ctx.putImageData(im, 0, 0);
}

function percentiles(arr, ps) {
  const v = Array.from(arr).filter(x => x > 0 && Number.isFinite(x)).sort((a, b) => a - b);
  return ps.map(p => v[Math.min(v.length - 1, Math.floor(p * v.length))]);
}

function absRel(pred, ref) {
  let s = 0, n = 0;
  for (let i = 0; i < N; i++) if (ref[i] > 0) { s += Math.abs(pred[i] - ref[i]) / ref[i]; n++; }
  return n ? s / n : NaN;
}

async function loadModels() {
  let webgpu = false;
  try { webgpu = 'gpu' in navigator && !!(await navigator.gpu.requestAdapter()); } catch { webgpu = false; }
  for (const name of ['murk-trained', 'no-murk']) {
    const url = `models/${name}.onnx`;
    try {
      sessions[name] = await ort.InferenceSession.create(url, { executionProviders: webgpu ? ['webgpu', 'wasm'] : ['wasm'] });
      backend = webgpu ? 'WebGPU' : 'WASM';
    } catch (e) {
      console.warn('WebGPU session failed, using WASM', e);
      sessions[name] = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
      backend = 'WASM';
    }
  }
}

async function infer(name, input) {
  const t0 = performance.now();
  const out = await sessions[name].run({ rgb: new ort.Tensor('float32', input, [1, 3, H, W]) });
  const depth = await out.depth.getData?.() ?? out.depth.data;
  return { depth: Float32Array.from(depth), ms: performance.now() - t0 };
}

async function loadU16(url) {
  const buf = await (await fetch(url)).arrayBuffer();
  const u = new Uint16Array(buf), f = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) f[i] = u[i] / 1000;
  return f;
}

function imageToPlanar(img) {
  // Center-crop to 4:3 and resize to the network's 448x336 input.
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const ctx = c.getContext('2d');
  const sw = img.width, sh = img.height, target = W / H;
  let cw = sw, ch = sh;
  if (sw / sh > target) cw = sh * target; else ch = sw / target;
  ctx.drawImage(img, (sw - cw) / 2, (sh - ch) / 2, cw, ch, 0, 0, W, H);
  const d = ctx.getImageData(0, 0, W, H).data, p = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) { p[i] = d[4 * i] / 255; p[N + i] = d[4 * i + 1] / 255; p[2 * N + i] = d[4 * i + 2] / 255; }
  return p;
}

async function selectFrame(id) {
  const f = state.manifest.frames.find(x => x.id === id);
  setStatus(`Loading ${id}…`);
  const img = new Image(); img.src = `samples/${id}.jpg`; await img.decode();
  const [depth, stereo] = await Promise.all([loadU16(`samples/${id}.fused.u16`), loadU16(`samples/${id}.stereo.u16`)]);
  Object.assign(state, { frame: f, clean: imageToPlanar(img), depth, stereo, upload: false });
  document.querySelectorAll('.thumbs button').forEach(b => b.setAttribute('aria-selected', b.dataset.id === id));
  $('refFig').hidden = false; $('uploadNote').hidden = true; $('sweepBox').hidden = true;
  $('sweep').disabled = false; $('cloudChoice').options[2].disabled = false;
  await run();
}

async function selectUpload(file) {
  const img = new Image(); img.src = URL.createObjectURL(file); await img.decode();
  Object.assign(state, { frame: { id: file.name }, clean: imageToPlanar(img), depth: null, stereo: null, upload: true });
  URL.revokeObjectURL(img.src);
  document.querySelectorAll('.thumbs button').forEach(b => b.setAttribute('aria-selected', false));
  $('refFig').hidden = true; $('uploadNote').hidden = false; $('sweepBox').hidden = true;
  $('sweep').disabled = true; $('cloudChoice').options[2].disabled = true;
  await run();
}

function setStatus(s) { $('status').textContent = s; }

async function run() {
  if (!state.clean || !sessions['no-murk']) return;
  if (state.busy) { state.queued = true; return; }
  state.busy = true;
  try {
    do {
      state.queued = false;
      const seed = state.seed * 97 + state.severity;
      const t0 = performance.now();
      state.input = murkView(state.clean, H, W, state.depth, state.severity, seed, state.heldOut);
      const murkMs = performance.now() - t0;
      drawRGB($('cInput'), state.input);
      const m = await infer('murk-trained', state.input);
      const n = await infer('no-murk', state.input);
      state.preds = { murk: m.depth, no: n.depth };
      const [lo, hi] = state.stereo ? percentiles(state.stereo, [0.02, 0.98]) : percentiles(m.depth, [0.02, 0.98]);
      drawDepth($('cMurk'), m.depth, lo, hi); drawDepth($('cNo'), n.depth, lo, hi);
      $('range').textContent = `${lo.toFixed(2)} m to ${hi.toFixed(2)} m`;
      $('inCap').textContent = `severity ${state.severity}${state.heldOut ? ', held-out water' : ''}`;
      if (state.stereo) {
        drawDepth($('cRef'), state.stereo, lo, hi);
        $('mCap').textContent = `AbsRel ${absRel(m.depth, state.stereo).toFixed(3)} · ${m.ms.toFixed(0)} ms`;
        $('nCap').textContent = `AbsRel ${absRel(n.depth, state.stereo).toFixed(3)} · ${n.ms.toFixed(0)} ms`;
        $('rCap').textContent = 'SGBM, holes in black';
      } else {
        $('mCap').textContent = `${m.ms.toFixed(0)} ms`;
        $('nCap').textContent = `${n.ms.toFixed(0)} ms`;
      }
      setStatus(`Ran on ${backend}. Murk rendering took ${murkMs.toFixed(0)} ms.`);
      updateCloud();
    } while (state.queued);
  } catch (e) {
    console.error(e); setStatus(`Error: ${e.message}`);
  } finally { state.busy = false; }
}

async function sweep() {
  if (!state.stereo || state.busy) return;
  state.busy = true; $('sweep').disabled = true;
  const rows = [];
  try {
    for (let s = 0; s <= 8; s++) {
      setStatus(`Sweeping severity ${s}/8…`);
      const input = murkView(state.clean, H, W, state.depth, s, state.seed * 97 + s, state.heldOut);
      const m = await infer('murk-trained', input), n = await infer('no-murk', input);
      rows.push([s, absRel(m.depth, state.stereo), absRel(n.depth, state.stereo)]);
      await new Promise(r => setTimeout(r));
    }
    drawSweep(rows);
    setStatus(`Sweep done on ${backend}.`);
  } finally { state.busy = false; $('sweep').disabled = false; }
}

function drawSweep(rows) {
  const svg = $('sweepChart'), L = 56, R = 150, T = 16, B = 40, w = 640 - L - R, h = 260 - T - B;
  const ymax = Math.max(0.1, ...rows.flatMap(r => [r[1], r[2]])) * 1.1;
  const x = s => L + (s / 8) * w, y = v => T + h - (v / ymax) * h;
  let out = '';
  for (let k = 0; k <= 4; k++) {
    const v = ymax * k / 4;
    out += `<line x1="${L}" x2="${L + w}" y1="${y(v)}" y2="${y(v)}" class="grid"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
  }
  for (let s = 0; s <= 8; s++) out += `<text x="${x(s)}" y="${T + h + 18}" text-anchor="middle">${s}</text>`;
  out += `<text x="${L + w / 2}" y="${T + h + 36}" text-anchor="middle">murk severity</text>`;
  for (const [k, cls, label] of [[1, 'murk', 'Trained with murk'], [2, 'no', 'Trained without murk']]) {
    const pts = rows.map(r => `${x(r[0])},${y(r[k])}`).join(' ');
    out += `<polyline points="${pts}" class="line ${cls}"/>`;
    out += rows.map(r => `<circle cx="${x(r[0])}" cy="${y(r[k])}" r="3.5" class="dot ${cls}"><title>${label}, severity ${r[0]}: ${r[k].toFixed(3)}</title></circle>`).join('');
    const last = rows[rows.length - 1];
    out += `<text x="${x(8) + 10}" y="${y(last[k]) + 4}" class="lab ${cls}">${label}</text>`;
  }
  svg.innerHTML = out;
  $('sweepBox').hidden = false;
}

// Point cloud
let three = null;
function initCloud() {
  const el = $('cloudView');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  el.append(renderer.domElement);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0d1820);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
  camera.up.set(0, -1, 0);
  const controls = new OrbitControls(camera, renderer.domElement);
  const geom = new THREE.BufferGeometry();
  const points = new THREE.Points(geom, new THREE.PointsMaterial({ vertexColors: true, size: 2, sizeAttenuation: false }));
  scene.add(points);
  const draw = () => renderer.render(scene, camera);
  controls.addEventListener('change', draw);
  const resize = () => { const w = el.clientWidth, h = el.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); draw(); };
  new ResizeObserver(resize).observe(el);
  three = { scene, camera, controls, geom, draw, resize, framed: null };
  resize();
}

function updateCloud() {
  if (!three) return;
  const which = $('cloudChoice').value;
  const depth = which === 'ref' ? state.stereo : state.preds[which];
  if (!depth) { $('cloudChoice').value = 'murk'; return updateCloud(); }
  const K = state.manifest.intrinsics;
  const colors = $('cloudColor').value === 'clean' ? state.clean : state.input;
  const pos = [], col = [];
  for (let v = 0; v < H; v += 1) for (let u = 0; u < W; u += 1) {
    const i = v * W + u, z = depth[i];
    if (!(z > 0)) continue;
    pos.push((u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z);
    col.push(colors[i], colors[N + i], colors[2 * N + i]);
  }
  three.geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  three.geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  three.geom.computeBoundingSphere();
  if (three.framed !== state.frame.id) {
    const s = three.geom.boundingSphere;
    three.camera.position.copy(s.center).add(new THREE.Vector3(0.45, -0.35, -2.4).multiplyScalar(s.radius));
    three.controls.target.copy(s.center); three.controls.update();
    three.framed = state.frame.id;
  }
  three.draw();
}

async function main() {
  state.manifest = await (await fetch('samples/manifest.json')).json();
  const thumbs = $('thumbs');
  for (const f of state.manifest.frames) {
    const b = document.createElement('button');
    b.type = 'button'; b.dataset.id = f.id; b.setAttribute('role', 'option');
    b.title = `${f.id} (${f.visit.split('_')[1].replace(/(\d{4})(\d{2})(\d{2})/, '$1-$2-$3')} survey)`;
    b.innerHTML = `<img src="samples/${f.id}.jpg" alt="Seafloor frame ${f.id}" loading="lazy">`;
    b.onclick = () => selectFrame(f.id);
    thumbs.append(b);
  }
  $('severity').oninput = e => { state.severity = +e.target.value; $('sevOut').textContent = state.severity; run(); };
  $('heldOut').onchange = e => { state.heldOut = e.target.checked; run(); };
  $('reroll').onclick = () => { state.seed++; run(); };
  $('sweep').onclick = sweep;
  $('upload').onchange = e => e.target.files[0] && selectUpload(e.target.files[0]);
  $('cloudChoice').onchange = updateCloud; $('cloudColor').onchange = updateCloud;
  try { initCloud(); } catch (e) {
    console.warn('3D view unavailable', e);
    $('cloudView').textContent = 'The 3D view needs WebGL, which this browser could not start.';
  }
  try {
    await loadModels();
  } catch (e) { console.error(e); setStatus(`Could not load the models: ${e.message}`); return; }
  await selectFrame(state.manifest.frames[0].id);
}

main();
