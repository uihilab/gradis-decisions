"""Live inputs of the decision emulator (experiments/m4a_pilot.py: LSTM in -> chooser -> LSTM out), from quantities
any 2-D flood model has at hand-off, so the emulator can take over from GRADIS (in the browser, through Pyodide), from
Python, or from another engine, at any site:

  once per site    terrain z (H, W), cell size dx, the main inflow's cells (where the river enters), river traits
  at hand-off t0   depth and velocity now (h, u, v), depth 1 h and 2 h before, and (hand-off D = 30) the state 30 min
                   after t0; the inflow hydrographs (observed to t0, forecast after); the domain's history to t0 on a
                   30-min grid (stored volume, outlet discharge, gauge depth and level, upstream depth; NaN if unknown)

Every number is computed exactly as the decision data were (experiments/issue_data.py, experiments/context_features.py,
experiments/m4a_sequences.py, experiments/m4a_pilot.py): experiments/live_parity.py checks it feature by feature.
numpy and scipy only (Pyodide has both).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .basins import build_hierarchy
from .downscale import FEATURES, H_WET, CoarseDownscaler
from .surfaces import SurfaceConfig, build_segments

SCFG = SurfaceConfig(region="all", band_m=0.5, rating_cands=None, smooth_cells=2.0)   # experiments/multisite_eval.py
LEADS_H = (1.0, 3.0, 6.0, 12.0, 24.0, 48.0)
HYDRO = ["lead_h", "q_ratio", "q_trend", "vin_rel", "out_frac", "rating_rise", "rise_minus_rating", "storage_rel"]
SIGMAS = (25, 100)
CNAMES = (["ctx_dsrc_km", "ctx_dfront_km", "ctx_front_km", "ctx_front_kmh", "ctx_ahead_km", "ctx_eta_h",
           "ctx_up_dhdt", "ctx_up_depth", "ctx_up_wet"] + [f"ctx_{v}_s{s}" for s in SIGMAS for v in ("dhdt", "depth", "wet", "speed")])
HNAMES = ["hgt_min", "hgt_p25", "hgt_med", "dry_frac"]
ANAMES = ["ahd_depth", "ahd_rise", "ahd_wet", "ahd_dwet", "ahd_speed", "ahd_rise_rate"]
DT = 1800.0                                   # the LSTM's 30-min grid
TREND_CAP = 4.0                               # m: issue_data.TREND_CAP
TREND_OFF0 = 100.0                            # longlead_models.TREND_OFF0: a trend option's offset is 100 + c


def _kernel(sigma, truncate=4.0):
    """scipy.ndimage's Gaussian kernel (gaussian_filter1d: radius int(truncate * sigma + 0.5))."""
    r = int(truncate * sigma + 0.5); x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2); return k / k.sum(), r


def gaussian_stack(fields, sigma):
    """ndimage.gaussian_filter(f, sigma) (mode 'reflect') of each 2-D field, by FFT along each axis: the same numbers
    to rounding (~1e-12) and ~10x faster at sigma 25-100 cells, where the direct 201-801-tap filter dominated the
    hand-off. Falls back to ndimage when the kernel is wider than the domain (repeated reflection)."""
    from scipy.signal import fftconvolve
    k, r = _kernel(sigma)
    A = np.stack([np.asarray(f, np.float64) for f in fields])
    if r >= min(A.shape[1:]):
        return [ndimage.gaussian_filter(a, sigma) for a in A]
    for ax in (1, 2):                                # 'reflect' = half-sample symmetric = np.pad 'symmetric'
        pad = [(0, 0)] * 3; pad[ax] = (r, r); sh = [1, 1, 1]; sh[ax] = k.size
        A = fftconvolve(np.pad(A, pad, mode="symmetric"), k.reshape(sh), mode="valid", axes=ax)
    return list(A)


def inflow_at(inflows, t):
    """Total inflow (m3/s) at time t (s from the event start): the sum of the hydrographs [(t_sec, q_cms) ...]."""
    return float(sum(np.interp(t, [p[0] for p in s], [p[1] for p in s]) for s in inflows))


def grouped_quantiles(g, v, n, qs):
    o = np.lexsort((v, g)); g, v = g[o], v[o]
    start = np.searchsorted(g, np.arange(n)); cnt = np.searchsorted(g, np.arange(n), side="right") - start
    out = np.zeros((n, len(qs))); has = cnt > 0
    for j, q in enumerate(qs):
        out[has, j] = v[(start + np.floor(q * (cnt - 1)).astype(int))[has]]
    return out


class Site:
    """Per-site geometry, built once from the terrain: segments, the downscaler, distance from the inflow."""

    def __init__(self, z, dx, offsets, inflow_cells, reach=400):
        self.z = np.asarray(z, np.float64); self.dx = float(dx); self.a = self.dx ** 2
        hier = build_hierarchy(self.z, cell_area=self.a, min_depth=0.05)
        segs = build_segments(hier, SCFG)
        self.labels, self.n = segs.labels, segs.n
        self.ds = CoarseDownscaler(self.z, self.z, segs.labels, segs.n, offsets=offsets, reach=reach)
        self.offsets = np.asarray(offsets, np.float64)
        self.lab = segs.labels.ravel().astype(np.intp); self.n1 = segs.n + 1
        self.cnt = np.maximum(np.bincount(self.lab, minlength=self.n1), 1).astype(np.float64)
        km = self.dx / 1000.0
        src = np.zeros(self.z.shape, bool)
        rc = np.asarray(inflow_cells)
        if rc.ndim == 2:
            src[rc[:, 0], rc[:, 1]] = True
        else:
            src.ravel()[rc.astype(int)] = True
        self.dsrc = ndimage.distance_transform_edt(~src) * km
        self.dsrc_seg = self.seg_mean(self.dsrc)
        self.bins = np.minimum((self.dsrc / 0.25).astype(int), 10_000)

    def seg_mean(self, a):
        return np.bincount(self.lab, weights=np.asarray(a, dtype=np.float64).ravel(), minlength=self.n1) / self.cnt

    # ---------------------------------------------------------------- per hand-off
    def features(self, t0, h0, u0, v0, h1h, h2h, inflows, t_end, context=("c", "h"), ha=None, ua=None, va=None, minutes=None,
                 handoff=0, trend=()):
        """Decision features at issue time t0 (s): dict lead -> (segments, X (nseg, K, F)) in the order
        FEATURES + HYDRO (+ phys_min) + the context blocks; h1h, h2h = depth 1 h and 2 h before t0; ha, ua, va = the
        state D minutes after t0 (context a<D>, e.g. a5 or a30; `minutes` = the time actually elapsed when the engine's
        state was read a little after t0 + D, else D); t_end = the last time the inflow forecast covers (s).

        handoff = D > 0 (issue_data.py --handoff D): the options are changes of the hand-off surface (ha), the hydrology is
        measured from the hand-off, and a phys_min column (= D) follows HYDRO; leads still count from t0. trend = the
        factors c of the trend options (issue_data.py --trend), appended after the K level options: the hand-off surface
        plus c x each cell's change over the hand-off minutes x (L - D)/D, capped at +-TREND_CAP (self.trend_state keeps
        the per-cell rate for the decoder, trend_depth). The routing and height contexts stay at the issue time."""
        ds, K = self.ds, self.offsets.size
        h0, h1h = np.asarray(h0, np.float64), np.asarray(h1h, np.float64)
        sp0 = np.hypot(u0, v0).astype(np.float64)
        s0 = ds.surface(h0, h1h, 1.0, sp0)                     # the issue-time surface (height context)
        if handoff:
            ta = t0 + (minutes if minutes else handoff) * 60.0
            hA = np.asarray(ha, np.float64)
            s = ds.surface(hA, h0, max(ta - t0, 1.0) / 3600, np.hypot(ua, va).astype(np.float64))
            vol0, volp = hA.sum() * self.a, h0.sum() * self.a
            q0 = max(inflow_at(inflows, ta), 1e-6); qp = inflow_at(inflows, t0)
            qtr = (q0 - qp) / q0 / max((ta - t0) / 3600, 1e-6); dvdt = (vol0 - volp) / max(ta - t0, 1.0)
        else:
            ta, s = t0, s0
            vol0, volp = h0.sum() * self.a, h1h.sum() * self.a
            q0 = max(inflow_at(inflows, t0), 1e-6); qp = inflow_at(inflows, t0 - 3600)
            qtr = (q0 - qp) / q0; dvdt = (vol0 - volp) / 3600.0
        sg, x = ds.rows(s)
        x = x.reshape(sg.size, K, -1)
        hc = x[:, 0, FEATURES.index("hc_mean")]
        ctx = {"c": lambda: self.ctx_route(h0, h1h, h2h, sp0), "h": lambda: self.ctx_height(s0)}
        CX = [(ctx[c]() if c in ctx else self.ctx_ahead(h0, ha, ua, va, minutes or int(c[1:])))[sg] for c in context]
        trend = tuple(trend) if handoff else ()
        if trend:                       # each cell's change over the hand-off minutes, carried onto the dry ground ahead
            rate = np.where(s.foot, hA - np.where(h0 > H_WET, h0, 0.0), 0.0)
            _, (jy, jx) = ndimage.distance_transform_edt(~s.foot, return_indices=True)
            rate = np.where(s.foot, rate, np.maximum(rate[jy, jx], 0.0))
            span = max(ta - t0, 1.0)
            self.trend_state = dict(rate=rate, span=span, ta=ta, trend=trend, eta=s.eta, foot=s.foot, reach=s.reach)
            j0 = int(np.argmin(np.abs(self.offsets))); xb = x[:, j0, :]
            bc = lambda w: np.bincount(self.lab, weights=np.asarray(w, np.float64).ravel(), minlength=self.n1)
            cntm = np.maximum(ds.cnt, 1)
        out = {}
        for L in LEADS_H:
            t1 = t0 + L * 3600
            if t1 > t_end + 1 or t1 <= ta + 1:
                continue
            ts = np.linspace(ta, t1, 25)
            qin = np.array([inflow_at(inflows, t) for t in ts])
            vin = float(np.sum((qin[1:] + qin[:-1]) / 2 * np.diff(ts)))
            q1 = max(inflow_at(inflows, t1), 1e-6)
            rr = hc * ((q1 / q0) ** 0.6 - 1.0)
            cand = self.offsets[None, :].repeat(sg.size, 0)
            extra = np.stack([np.full((sg.size, K), (t1 - ta) / 3600), np.full((sg.size, K), q1 / q0), np.full((sg.size, K), qtr),
                              np.full((sg.size, K), vin / max(vol0, 1.0)), np.full((sg.size, K), 1 - dvdt / q0),
                              rr[:, None].repeat(K, 1), cand - rr[:, None], np.full((sg.size, K), vol0 / max(q0 * 3600, 1.0))]
                             + ([np.full((sg.size, K), float(handoff))] if handoff else []), -1)
            X = np.concatenate([x, extra], -1)
            if trend:                   # issue_data.build: the trend options' rows from the no-change row
                kk = (t1 - ta) / span; xt, dT = [], []
                for c in trend:
                    hk, dc = self.trend_depth(c, kk, s)
                    wk = (bc(hk > H_WET) / cntm)[sg]; hm = (bc(hk) / cntm)[sg]; dm = (bc(dc) / cntm)[sg]
                    xr = xb.copy(); xr[:, 0] = dm; xr[:, 1] = dm / (hc + 0.1); xr[:, 3] = wk; xr[:, 4] = wk - xb[:, 2]; xr[:, 6] = hm
                    xt.append(xr); dT.append(dm)
                et = extra[:, :1, :].repeat(len(trend), 1).copy(); et[:, :, 6] = np.stack(dT, 1) - rr[:, None]
                X = np.concatenate([X, np.concatenate([np.stack(xt, 1), et], -1)], 1)
            X = np.concatenate([X] + [np.repeat(c[:, None, :], X.shape[1], 1) for c in CX], -1)
            out[L] = (sg, np.nan_to_num(X.astype(np.float32)))
        return out, s

    def trend_depth(self, c, kk, s=None):
        """Depth (H, W) of the trend option c at kk = (t0 + L - t_D) / (t_D - t0), and the per-cell change dc
        (issue_data.build): the change is capped at +-TREND_CAP; a cell dry at the hand-off gains at most the
        projected rise. Needs features(..., handoff, trend) first (self.trend_state)."""
        T, ds = self.trend_state, self.ds
        eta, foot, reach = (T["eta"], T["foot"], T["reach"]) if s is None else (s.eta, s.foot, s.reach)
        dc = np.clip(c * kk * T["rate"], -TREND_CAP, TREND_CAP)
        ok = np.where(dc > 0, reach, foot) & (ds.lab > 0)
        hk = np.maximum(eta + dc - ds.zf, 0.0)
        hk = np.where(foot, hk, np.minimum(hk, np.maximum(dc, 0.0)))
        return np.where(ok, hk, 0.0), dc

    def ctx_route(self, h0, hp, hpp, sp):
        """context_features.build for a river wet from the start (the main inflow's cells)."""
        km = self.dx / 1000.0
        w0, wp = h0 > H_WET, hp > H_WET
        dhdt = h0 - hp
        dhdt_p = hp - np.asarray(hpp, np.float64)
        r0, rp = w0 & (dhdt > 0.02), wp & (dhdt_p > 0.02)
        front = self.dsrc[r0].max() if r0.any() else 0.0
        front_prev = self.dsrc[rp].max() if rp.any() else 0.0
        fspeed = max(front - front_prev, 0.0)
        ahead = self.dsrc_seg - front
        eta = np.clip(ahead / max(fspeed, 0.05), -24, 48)
        bins = self.bins; nb = bins.max() + 1
        s_w = np.bincount(bins.ravel(), weights=w0.ravel(), minlength=nb)
        s_d = np.bincount(bins.ravel(), weights=(dhdt * w0).ravel(), minlength=nb)
        s_h = np.bincount(bins.ravel(), weights=(h0 * w0).ravel(), minlength=nb)
        s_n = np.bincount(bins.ravel(), minlength=nb).astype(np.float64)
        cw, cd, ch, cn = (np.concatenate([[0], np.cumsum(x)]) for x in (s_w, s_d, s_h, s_n))
        b = np.clip((self.dsrc_seg / 0.25).astype(int), 0, nb - 1)
        lo = np.clip(b - 8, 0, nb)
        win = lambda c: c[b + 1] - c[lo]
        nw = np.maximum(win(cw), 1)
        up = [win(cd) / nw, win(ch) / nw, win(cw) / np.maximum(win(cn), 1)]
        dfront = ndimage.distance_transform_edt(~w0) * km if w0.any() else np.full(h0.shape, 99.0)
        cols = [self.dsrc_seg, self.seg_mean(dfront), np.full(self.n1, front), np.full(self.n1, fspeed), ahead, eta] + up
        for sg_ in SIGMAS:
            cols += [self.seg_mean(g) for g in gaussian_stack((dhdt, h0, w0.astype(np.float64), sp), sg_)]
        return np.stack(cols, 1).astype(np.float32)

    def ctx_height(self, s):
        """context_features.build_height: ground above the issue-time surface over each segment's dry cells."""
        ds = self.ds
        above = np.maximum(ds.zf - s.eta, 0.0).ravel()
        ok = ~s.foot.ravel() & (ds.zf.ravel() < 1e5) & (self.lab > 0)
        q = grouped_quantiles(self.lab[ok], above[ok], self.n1, (0.0, 0.25, 0.5))
        dry = np.bincount(self.lab[ok], minlength=self.n1) / self.cnt
        return np.column_stack([q, dry]).astype(np.float32)

    def ctx_ahead(self, h0, ha, ua, va, minutes):
        """context_features.build_ahead: the state `minutes` after t0 (hand-off D)."""
        ha = np.asarray(ha, np.float64)
        w0, wa = self.seg_mean(h0 > H_WET), self.seg_mean(ha > H_WET)
        rise = self.seg_mean(ha) - self.seg_mean(h0)
        return np.stack([self.seg_mean(ha), rise, wa, wa - w0, self.seg_mean(np.hypot(ua, va)), rise / (minutes / 60)],
                        1).astype(np.float32)


# ---------------------------------------------------------------- LSTM in (experiments/m4a_sequences.py + m4a_pilot.py)
def sequence(t_end, inflows, roles, state, traits):
    """The per-step inputs (T, 23) on the 30-min grid from 0 to t_end (s) and the traits (6,).
    inflows: up to 6 hydrographs [(t_sec, q_cms) ...]; roles: 'inflow...' for the main (gauged) inflow;
    state: dict of arrays on the same grid (volume_m3, outlet_q_cms, gauge_depth_m, gauge_wse_m, up_depth_m), known to
    t0 (later values are zeroed by the model input); traits: drain_km2, up_drain_km2, reach_km, n_inflows, cells, dx_m."""
    grid = np.arange(0.0, t_end + 1e-6, DT)
    Q = np.zeros((grid.size, 6)); qmask = np.zeros(6); qmain = np.zeros(6)
    for i, (s, r) in enumerate(zip(inflows, roles)):
        Q[:, i] = np.interp(grid, [p[0] for p in s], [p[1] for p in s]); qmask[i] = 1; qmain[i] = float((r or "").startswith("inflow"))
    tr = dict(traits)
    if not np.isfinite(tr.get("up_drain_km2", np.nan)):
        tr["up_drain_km2"] = tr["drain_km2"]
    if not np.isfinite(tr.get("reach_km", np.nan)):
        tr["reach_km"] = np.sqrt(tr["cells"]) * tr["dx_m"] / 1000
    area = tr["drain_km2"]
    S = np.stack([np.asarray(state[k], np.float64)[:grid.size] for k in      # stored as float32 in training
                  ("volume_m3", "outlet_q_cms", "gauge_depth_m", "gauge_wse_m", "up_depth_m")], 1).astype(np.float32).astype(np.float64)
    Qm = (Q * qmask).astype(np.float32)                       # as stored (float32) and read back by m4a_pilot.seq_run
    qs = np.log1p(1000.0 * np.maximum(Qm, 0) / area)
    vol = np.log1p(10.0 * S[:, 0] / (tr["cells"] * tr["dx_m"] ** 2))
    outq = np.log1p(1000.0 * np.maximum(S[:, 1], 0) / area)
    st = np.nan_to_num(np.stack([vol, outq, S[:, 2], S[:, 3] - S[0, 3], S[:, 4]], 1))
    x = np.concatenate([qs, np.repeat(qmask[None], grid.size, 0), np.repeat(qmain[None], grid.size, 0), st], 1)
    trait = np.array([np.log(tr["drain_km2"]), np.log(tr["up_drain_km2"]), np.log(tr["reach_km"]), tr["n_inflows"],
                      np.log(tr["cells"]), np.log(tr["dx_m"])])
    return x.astype(np.float32), trait.astype(np.float32), (grid / 3600).astype(np.float32)


def step_of(t, h):
    return int(np.clip(np.searchsorted(t, h - 1e-6), 0, t.size - 1))


def model_inputs(feats, seq, t0, med, iqr):
    """The emulator's ONNX inputs for one hand-off: S (1, T, 32), X (B, 6, K, F) normalised, pair, step, mask (B, 6),
    and the segment of each group (B,). feats: Site.features output; seq: sequence() output."""
    x, trait, t = seq
    s0 = step_of(t, t0 / 3600)
    k = np.arange(x.shape[0]); obs = (k <= s0).astype(np.float32)
    S = np.zeros((1, x.shape[0], 32), np.float32)
    S[0, :, :23] = x; S[0, :, 18:23] *= obs[:, None]
    S[0, :, 23] = obs; S[0, :, 24] = (k - s0) / 96.0; S[0, :, 25] = k / 96.0; S[0, :, 26:] = trait[None]
    Ls = [L for L in LEADS_H if L in feats]
    segs = feats[Ls[0]][0]
    B, K, F = segs.size, feats[Ls[0]][1].shape[1], feats[Ls[0]][1].shape[2]
    X = np.zeros((B, 6, K, F), np.float32); mask = np.zeros((B, 6), np.float32); step = np.zeros((B, 6), np.int64)
    for j, L in enumerate(LEADS_H):
        if L in feats:
            sg, XL = feats[L]
            assert np.array_equal(sg, segs)
            if med is None:                   # raw features (normalised later, e.g. per seed in the browser)
                X[:, j] = XL
            else:
                z = (XL - med) / iqr
                X[:, j] = np.sign(z) * np.log1p(np.abs(z))
            mask[:, j] = 1
        step[:, j] = step_of(t, t0 / 3600 + L)
    return dict(S=S, X=X, pair=np.zeros((B, 6), np.int64), step=step, mask=mask), segs
