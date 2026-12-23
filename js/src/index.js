// gradis-decisions for the browser: flood forecasts 1 to 48 h ahead from a solver's state at the hand-off.
//
//   import { Emulator } from 'gradis-decisions';
//   const emu = await Emulator.load({ handoff: 30 });        // networks for a 5, 10, 15, 20, 25, or 30 min hand-off
//   await emu.prepare(domain);                               // once per domain, while the solver runs
//   const fc = await emu.forecast({ domain, issue, before, handoff, record, event });
//   fc.leads;  fc.at(6)                                      // {h, u, v, pw}: Float32Array(W x H) each
//
// domain: {key, z, W, H, dx, inflowCells}; issue and handoff: {t, h, u, v} (s; m; m/s); before: [h 1 h before the
// issue time, h 2 h before]; record and event: see README. The work runs in a Web Worker (worker.js): Python through
// Pyodide for the inputs, ONNX Runtime Web for the networks. Same steps and results as the Python package.
import { field } from './field.js';

const HERE = f => new URL(f, import.meta.url).href;

export class Emulator {
  constructor(worker, meta, models) {
    this.worker = worker; this.meta = meta; this.models = models; this.onlog = null;
    this.pending = new Map(); this.n = 0;
    worker.onmessage = e => {
      const m = e.data;
      if (m.type === 'log') { this.onlog?.(m.msg); return; }
      const p = this.pending.get(m.id); if (!p) return; this.pending.delete(m.id);
      m.type === 'error' ? p.reject(new Error(m.msg)) : p.resolve(m);
    };
  }

  /** handoff: minutes of solver past the issue time (5, 10, 15, 20, 25, or 30), which picks the package's networks;
   *  models: URL of a folder with other networks (emulator_s{0,1,2}.onnx and meta.json), in place of handoff. */
  static async load({ handoff = 30, models, worker = HERE('worker.js') } = {}) {
    if (!models) {
      if (![5, 10, 15, 20, 25, 30].includes(handoff)) throw new Error('handoff must be 5, 10, 15, 20, 25, or 30 min');
      models = HERE(`../models/emulator_${handoff}min/`);
    }
    const dir = models.endsWith('/') ? models : models + '/';
    const meta = await (await fetch(dir + 'meta.json')).json();
    const emu = new Emulator(new Worker(worker, { type: 'module' }), meta, dir);
    await emu.call({ type: 'init' });
    return emu;
  }

  call(msg, transfer = []) {
    return new Promise((resolve, reject) => { const id = ++this.n; this.pending.set(id, { resolve, reject }); this.worker.postMessage({ ...msg, id }, transfer); });
  }

  /** The domain's segments and the networks' sessions (the once-per-domain part; optional, forecast does it too). */
  prepare(d) {
    return this.call({ type: 'prepare', key: d.key, z: d.z, W: d.W, H: d.H, dx: d.dx, idx: d.inflowCells, offsets: this.meta.offsets, models: [this.models] });
  }

  /** The forecast from the solver's state: issue time, 1 h and 2 h before it, and the hand-off. */
  async forecast({ domain: d, issue, before, handoff, record, event }) {
    const out = await this.call({ type: 'forecast', key: d.key, z: d.z, W: d.W, H: d.H, dx: d.dx, idx: d.inflowCells, t0: issue.t,
      s0: { h: issue.h, u: issue.u, v: issue.v }, s1h: before[0], s2h: before[1], sa: { t: handoff.t, h: handoff.h, u: handoff.u, v: handoff.v },
      rec: typeof record === 'string' ? record : JSON.stringify(record), site: typeof event === 'string' ? event : JSON.stringify(event),
      meta: this.meta, models: this.models });
    return new Forecast({ ...out, t0: issue.t, ta: handoff.t, ha: handoff.h, ua: handoff.u, va: handoff.v });
  }

  terminate() { this.worker.terminate(); }
}

export class Forecast {
  constructor(F) { this.F = F; this.leads = F.leads; }
  /** Depth h, velocity u, v, and P(wet) pw at tl hours after the issue time (up to the last lead). */
  at(tl) { return field(this.F, tl); }
}

export { field, trendDepth, TREND_OFF0 } from './field.js';
