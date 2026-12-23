// gradis-decisions, the emulator's computing in a Web Worker (off the page's main thread, where the solver renders):
// the inputs from the solver's state in Python (Pyodide, the package's gradis_decisions/inputs.py, the same file as
// the Python package), the three networks (ONNX Runtime Web), calibration, and per lead the chosen levels, velocity
// factors, and P(wet). index.js wraps these messages; a host can also post them directly.
//   {type: 'init'}                                          load Pyodide, NumPy, SciPy, the Python package (once)
//   {type: 'prepare', id, key, z, W, H, dx, idx, offsets, models: [url]}   a domain's segments (the slow, once-per-
//                                                           domain part) and the networks' sessions, before the hand-off
//   {type: 'forecast', id, key, z, W, H, dx, idx, t0, s0: {h, u, v}, s1h, s2h, sa: {t, h, u, v}, rec, site, meta, models}
//      -> {type: 'done', id, leads, K, dl[], tc[], kk[], fac[], pw[], segs, eta, foot, reach, lab, z, uv, rate, tin}
// Progress goes back as {type: 'log', msg}; failures as {type: 'error', id, msg}.
import { TREND_OFF0, trendDepth } from './field.js';
let py = null, ort = null, booting = null;
const sess = {};
const say = msg => postMessage({ type: 'log', msg });
let log = say;
const now = () => performance.now();
const HERE = f => new URL(f, import.meta.url).href;     // files next to this worker (any folder of any host)
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';

function init() { return (booting ??= boot()); }     // once, even when messages arrive while it loads
async function boot() {
  const t = now();
  const { loadPyodide } = await import(PYODIDE + 'pyodide.mjs');
  const p = await loadPyodide({ indexURL: PYODIDE });
  await p.loadPackage(['numpy', 'scipy']);
  for (const f of await (await fetch(HERE('py/files.json'))).json()) {          // the Python package, as in Python
    p.FS.mkdirTree('/home/pyodide/' + f.split('/').slice(0, -1).join('/'));
    p.FS.writeFile('/home/pyodide/' + f, await (await fetch(HERE('py/' + f))).text());
  }
  p.runPython("import sys; sys.path.insert(0, '/home/pyodide'); from gradis_decisions import inputs");
  // several CPU threads when the page is cross-origin isolated (COOP/COEP headers), else one
  let threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 2)) : 1;
  const forced = Number(new URL(self.location.href).searchParams.get('threads')); if (forced > 0) threads = forced;
  // ONNX Runtime's threads need its files under their own names (.mjs); hosts that send the isolation headers serve
  // .mjs as JavaScript. On one thread the same files as .js, which any server sends as JavaScript.
  ort = await import(HERE(threads > 1 ? 'ort/ort.wasm.min.mjs' : 'ort/ort.wasm.min.js'));
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.wasmPaths = threads > 1 ? HERE('ort/') : { mjs: HERE('ort/ort-wasm-simd-threaded.js'), wasm: HERE('ort/ort-wasm-simd-threaded.wasm') };
  py = p; log(`Python and the networks' runtime ready (${((now() - t) / 1000).toFixed(1)} s; networks on ${ort.env.wasm.numThreads} CPU thread${ort.env.wasm.numThreads > 1 ? 's' : ''})`);
  return py;
}
const session = async key => (sess[key] ??= ort.InferenceSession.create(key, { executionProviders: ['wasm'] }));
const inputs = () => py.globals.get('inputs');

async function prepare(m) {
  await init();
  const t = now();
  inputs().site(m.key, m.z, m.W, m.H, m.dx, JSON.stringify(m.offsets), m.idx);
  const ts = now();
  for (const dir of m.models) for (let s = 0; s < 3; s++) await session(`${dir}emulator_s${s}.onnx`);
  log(`domain prepared: segments in ${((ts - t) / 1000).toFixed(1)} s, ${m.models.length * 3} network sessions in ${((now() - ts) / 1000).toFixed(1)} s`);
  postMessage({ type: 'done', id: m.id });
}
const buf = (r, k, T) => { const p = r.get(k), b = p.getBuffer(); const d = new T(b.data.buffer.slice(b.data.byteOffset, b.data.byteOffset + b.data.byteLength)); b.release(); p.destroy(); return d; };

async function compute(m) {
  await init();
  const t = now();
  const r = inputs().handoff(m.key, m.z, m.W, m.H, m.dx, m.idx, m.t0, m.s0.h, m.s0.u, m.s0.v, m.s1h, m.s2h,
    m.sa.h, m.sa.u, m.sa.v, m.rec, m.site, JSON.stringify(m.meta), m.sa.t ?? null);
  const Xs = r.get('X_shape').toJs(), Ss = r.get('S_shape').toJs(), leads = r.get('leads').toJs(), nseg = r.get('nseg');
  const X = buf(r, 'X', Float32Array), Sx = buf(r, 'S', Float32Array), step = buf(r, 'step', BigInt64Array), mask = buf(r, 'mask', Float32Array);
  const segs = buf(r, 'segs', Int32Array), eta = buf(r, 'eta', Float32Array), foot = buf(r, 'foot', Uint8Array), reach = buf(r, 'reach', Uint8Array);
  const lab = buf(r, 'lab', Int32Array), z = buf(r, 'z', Float32Array), uv = buf(r, 'uv', Float32Array), rate = buf(r, 'rate', Float32Array);
  const span = r.get('span'), ta = r.get('ta'); r.destroy();
  const tin = now() - t;
  log(`inputs from the solver's state in ${(tin / 1000).toFixed(1)} s (segments are built once per domain)`);
  return runModels({ X, Sx, step, mask, Xs, Ss, leads, nseg, segs, eta, foot, reach, lab, z, uv, tin, meta: m.meta, models: m.models, rate, span, ta, t0: m.t0 });
}

// the 3 networks: normalise per seed, average the probabilities, calibrate per lead, choose
async function runModels(I) {
  const { X, Sx, step, mask, Xs, Ss, leads, nseg, segs, eta, foot, reach, lab, z, uv, tin, rate, span, ta, t0 } = I;
  const t = now(), meta = I.meta, [B, NL, K, F] = Xs, KV = meta.vfact.length, P = new Float32Array(B * NL * K), PV = new Float32Array(B * NL * KV);
  const Xn = new Float32Array(X.length);
  for (let s = 0; s < 3; s++) {
    const dv = Float64Array.from(meta[`iqr_s${s}`]), md = Float64Array.from(meta[`med_s${s}`]);
    for (let q0 = 0; q0 < X.length; q0 += F) for (let f = 0; f < F; f++) {
      const zz = (X[q0 + f] - md[f]) / dv[f]; Xn[q0 + f] = zz >= 0 ? Math.log1p(zz) : -Math.log1p(-zz); }
    const feeds = { S: new ort.Tensor('float32', Sx, Ss), X: new ort.Tensor('float32', Xn, Xs),
      pair: new ort.Tensor('int64', new BigInt64Array(B * NL), [B, NL]), step: new ort.Tensor('int64', step, [B, NL]), mask: new ort.Tensor('float32', mask, [B, NL]) };
    const o = await (await session(`${I.models}emulator_s${s}.onnx`)).run(feeds);
    const soft = (lg, out, k) => { for (let g = 0; g < lg.length / k; g++) { let mx = -1e30; for (let q = 0; q < k; q++) mx = Math.max(mx, lg[g * k + q]);
      let sum = 0; for (let q = 0; q < k; q++) sum += Math.exp(lg[g * k + q] - mx); for (let q = 0; q < k; q++) out[g * k + q] += Math.exp(lg[g * k + q] - mx) / sum / 3; } };
    soft(o.depth_logits.data, P, K); if (o.vel_logits) soft(o.vel_logits.data, PV, KV);
  }
  const n1 = nseg + 1, off = meta.offsets, j0 = off.indexOf(0), dl = [], tc = [], kks = [], fac = [], pw = [];
  for (let j = 0; j < leads.length; j++) {                   // the available leads are the first ones (the event's horizon)
    const L = meta.leads[j], T = meta.temperature[Number(L).toFixed(1)] ?? meta.temperature[String(L)] ?? 1;
    const d = new Float32Array(n1), fa = new Float32Array(n1).fill(1), c = new Float32Array(n1);
    const kk = span > 0 ? (t0 + L * 3600 - ta) / span : 0;   // trend options: (t0 + L - tD) / (tD - t0)
    const Ps = new Float32Array(n1 * K); for (let s = 0; s < n1; s++) Ps[s * K + j0] = 1;          // no decision: no change
    for (let b = 0; b < B; b++) { const o = (b * NL + j) * K, sg = segs[b]; let best = 0, bv = -1, sum = 0;
      for (let q = 0; q < K; q++) { const p = Math.pow(P[o + q], 1 / T); Ps[sg * K + q] = p; sum += p; if (p > bv) { bv = p; best = q; } }
      for (let q = 0; q < K; q++) Ps[sg * K + q] /= sum;                                   // calibrated P(option), per segment
      if (off[best] >= TREND_OFF0 / 2) c[sg] = off[best] - TREND_OFF0; else d[sg] = off[best];
      let kv = 0; for (let q = 1; q < KV; q++) if (PV[(b * NL + j) * KV + q] > PV[(b * NL + j) * KV + kv]) kv = q;
      fa[sg] = meta.vfact[kv]; }
    dl.push(d); tc.push(c); kks.push(kk); fac.push(fa); pw.push(pwet(Ps, K, off, lab, foot, reach, eta, z, rate, kk));
  }
  log(`3 networks, calibration, and P(wet) in ${((now() - t) / 1000).toFixed(1)} s`);
  const out = { type: 'done', leads, K, dl, tc, kk: kks, fac, pw, segs, eta, foot, reach, lab, z, uv, rate, tin };
  return [out, [...dl, ...tc, ...fac, ...pw, eta, foot, reach, lab, z, uv, rate].map(a => a.buffer)];
}

// P(wet) per cell: the sum over options of P(option) x [the cell is wet under it]
function pwet(Ps, K, off, lab, foot, reach, eta, z, rate, kk) {
  const N = lab.length, w = new Float32Array(N);
  for (let i = 0; i < N; i++) { const l = lab[i]; if (l <= 0) continue; let p = 0;
    for (let q = 0; q < K; q++) { const dq = off[q];
      if (dq >= TREND_OFF0 / 2) { if (trendDepth(dq - TREND_OFF0, kk, rate[i], eta[i], z[i], foot[i], reach[i]) > .05) p += Ps[l * K + q]; }
      else if ((dq > 0 ? reach[i] : foot[i]) && eta[i] + dq - z[i] > .05) p += Ps[l * K + q]; }
    w[i] = p; }
  return w;
}

let queue = Promise.resolve();                           // one message at a time (a forecast waits for prepare)
onmessage = e => {
  const m = e.data;
  queue = queue.then(async () => {
    try {
      if (m.type === 'init') { await init(); postMessage({ type: 'done', id: m.id }); }
      else if (m.type === 'prepare') await prepare(m);
      else if (m.type === 'forecast') { const [out, tr] = await compute(m); postMessage({ ...out, id: m.id }, tr); }
    } catch (err) { postMessage({ type: 'error', id: m.id, msg: String(err?.stack || err) }); }
  });
};
