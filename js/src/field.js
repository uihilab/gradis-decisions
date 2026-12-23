// gradis-decisions: the emulator's flood at any time between the hand-off and the last lead, from one forecast
// (worker.js); the same steps as the Python package's Forecast.at (gradis_decisions/emulator.py).
//   F: the worker's result plus t0 (issue time, s), ta (hand-off time, s) and the solver's hand-off state ha, ua, va.
//   tl: hours after the issue time.
// Up to the hand-off: GRADIS's own state. Hand-off -> first lead: a blend from that state to the first lead's forecast.
// Between trained leads: depth, velocity and P(wet) blended linearly in time between the two leads' states (not the
// level: a dry hollow below the water surface would fill at once when the level change turns positive). Cells outside
// the emulator's segments keep the hand-off state. Velocity = factor x the hand-off field (the issue time's for models with
// options at the issue time), extended into new flood; 0 where the forecast is dry.
// Options: a level change d of the segment (depth eta + d - z on the cells it may wet) or, for models with options at the
// hand-off (meta.trend), a trend option c: each cell's own change over the hand-off minutes x c x kk, capped (trendDepth).
export const TREND_OFF0 = 100, TREND_CAP = 4;             // src/gradis_decision/live.py (issue_data.py --trend)
// Depth of trend option c at one cell (live.Site.trend_depth): rate = the cell's change over the hand-off minutes,
// kk = (t0 + L - tD) / (tD - t0)
export function trendDepth(c, kk, rate, eta, z, foot, reach) {
  const dc = Math.max(-TREND_CAP, Math.min(TREND_CAP, c * kk * rate));
  if (!(dc > 0 ? reach : foot)) return 0;
  let h = eta + dc - z; if (!(h > 0)) return 0;
  if (!foot) h = Math.min(h, Math.max(dc, 0));
  return h;
}
export function bracket(F, tl) {
  const Ls = F.leads; let j = 1; while (j < Ls.length - 1 && Ls[j] < tl) j++;
  return [j, Math.min(1, Math.max(0, (tl - Ls[j - 1]) / (Ls[j] - Ls[j - 1])))];
}

function plan(F, tl) {                               // which two states to blend, and how much
  const tA = (F.ta - F.t0) / 3600, L1 = F.leads[0];
  if (tl <= tA + 1e-9) return { hand: true };
  if (tl < L1) return { early: true, b: 0, w: (tl - tA) / (L1 - tA) };
  const [b, w] = bracket(F, tl); return { a: b - 1, b, w };
}

function cell(F, p, i, out) {                        // depth, u, v, P(wet) of cell i -> out[0..3]
  const N = F.lab.length, l = F.lab[i], wa = F.ha[i] > .05 ? 1 : 0;
  if (p.hand || l <= 0) { out[0] = F.ha[i]; out[1] = F.ua[i]; out[2] = F.va[i]; out[3] = wa; return out; }
  const at = k => {
    const c = F.tc ? F.tc[k][l] : 0, d = F.dl[k][l], fc = F.fac[k][l];
    const dep = c > 0 ? trendDepth(c, F.kk[k], F.rate[i], F.eta[i], F.z[i], F.foot[i], F.reach[i])
      : (d > 0 ? F.reach[i] : F.foot[i]) ? F.eta[i] + d - F.z[i] : 0, hf = dep > 0 ? dep : 0;
    return hf > .05 ? [hf, fc * F.uv[i], fc * F.uv[N + i]] : [hf, 0, 0];
  };
  const B = at(p.b), A = p.early ? [F.ha[i], F.ua[i], F.va[i]] : at(p.a), pA = p.early ? wa : F.pw[p.a][i], w = p.w;
  out[0] = A[0] + w * (B[0] - A[0]); out[1] = A[1] + w * (B[1] - A[1]); out[2] = A[2] + w * (B[2] - A[2]);
  out[3] = pA + w * (F.pw[p.b][i] - pA);
  return out;
}

export function field(F, tl) {
  const N = F.lab.length, p = plan(F, tl), o = [0, 0, 0, 0];
  const h = new Float32Array(N), u = new Float32Array(N), v = new Float32Array(N), pw = new Float32Array(N);
  for (let i = 0; i < N; i++) { cell(F, p, i, o); h[i] = o[0]; u[i] = o[1]; v[i] = o[2]; pw[i] = o[3]; }
  return { h, u, v, pw };
}

// one cell through time (the gauge chart): depth and P(wet) at each tl
export function cellSeries(F, i, tls) {
  const o = [0, 0, 0, 0];
  return tls.map(tl => { cell(F, plan(F, tl), i, o); return { tl, h: o[0], pw: o[3] }; });
}
