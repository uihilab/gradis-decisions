"""Solver-derived surface candidates for flowing (through-flow) water.

Cells that drain freely to the open border (label OCEAN in the basin hierarchy)
carry flowing water. Their water surface is not level, so the level-pool
candidates of ``candidates.py`` do not apply. HAND is deliberately not used
here. The *shape* of each candidate surface comes from GRADIS's own spin-up:

    eta_j(x) = eta0(x) + c_j * d_eta(x)

``eta0`` is the solver's water surface at t0, and ``d_eta`` is the solver's
forecast increment. That increment is a per-cell linearisation of the solver's
own stage-discharge response, ``d(eta)/dQ`` regressed over the spin-up, times
the known change in inflow ``dQ``. When the inflow barely changed during
spin-up, it falls back to the time trend of the water surface scaled to the
lead. Both fields are extended from wet cells to their dry neighbours by
nearest-wet-cell continuation, so a rising surface can inundate new ground.
Depth is ``max(0, base + c_j * d_eta)``: wet cells start from their t0 depth, and
dry cells must first close their gap to the extended surface, so c = 0
reproduces t0 exactly. Water is kept only where it connects to water present at t0.

Optionally a second family is offered: the Manning rating rise
``d_eta_r = h0 * ((Q1/Q0)^0.6 - 1)``, which depends only on the inflow ratio. On a
rising limb the spin-up regression of d(eta)/dQ can be inflated by the channel
filling, and multiples of it then overshoot; the rating rise saturates instead.

Through-flow cells are grouped into static *segments*: strips of equal flood
level (cross-river bands, since flood level falls downstream), split into
connected components. The decision model picks one multiplier c_j per segment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .basins import OCEAN, BasinHierarchy
from .run_io import RunData

FOUR = ndimage.generate_binary_structure(2, 1)


@dataclass
class SurfaceConfig:
    K: int = 10
    c_lo: float = -0.5           # candidate multipliers on the forecast increment
    c_hi: float = 2.5            # (used only when ``cands`` is None)
    # Explicit multiplier grid. It must contain 0 (persistence) and 1 (the
    # solver's own linearised forecast) exactly, so both baselines are true
    # members of the candidate set.
    cands: tuple[float, ...] | None = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
    band_m: float = 0.5          # flood-level band height defining segments (m)
    min_segment_cells: int = 25
    h_wet: float = 0.01
    spinup_frames: int = 3
    soft_tau: float = 0.02       # m; temperature of the soft label over candidate RMSE
    region: str = "ocean"        # "ocean": cells draining to the border; "all": every cell
    # Optional second family: Manning rating rise, d_eta = h0 * ((Q1/Q0)^rating_exp - 1),
    # extended to dry cells like the trend family. None keeps the trend family only.
    rating_cands: tuple[float, ...] | None = None
    rating_exp: float = 0.6
    # Decode with the per-segment multipliers blended across segment boundaries (Gaussian
    # width in cells). One scalar c per segment leaves free-surface steps at boundaries even
    # for the best possible choices; blending keeps each segment's c in its interior and
    # makes the surface continuous. 0 = piecewise-constant c (the original decoder).
    smooth_cells: float = 0.0


def candidate_table(cfg: SurfaceConfig) -> tuple[np.ndarray, np.ndarray]:
    """(c, family) for every candidate: family 0 = trend (solver spin-up), 1 = rating rise."""
    c = np.asarray(cfg.cands, dtype=np.float64)
    fam = np.zeros(c.size, dtype=np.int64)
    if cfg.rating_cands:
        r = np.asarray(cfg.rating_cands, dtype=np.float64)
        c, fam = np.concatenate([c, r]), np.concatenate([fam, np.ones(r.size, dtype=np.int64)])
    return c, fam


@dataclass
class FlowSegments:
    labels: np.ndarray           # (H, W) int32, segment id >= 1, 0 = not a through-flow cell
    n: int


def flow_region(h: BasinHierarchy, cfg: SurfaceConfig) -> np.ndarray:
    return h.valid & (h.labels == OCEAN) if cfg.region == "ocean" else h.valid.copy()


def build_segments(h: BasinHierarchy, cfg: SurfaceConfig = SurfaceConfig()) -> FlowSegments:
    region = flow_region(h, cfg)
    f = np.where(region, h.flood_level, np.nan)
    band = np.zeros(h.z.shape, dtype=np.int64)
    band[region] = np.floor((f[region] - np.nanmin(f)) / cfg.band_m).astype(np.int64) + 1
    seg = np.zeros(h.z.shape, dtype=np.int32)
    next_id = 1
    for b in np.unique(band[region]):
        comp, n = ndimage.label(band == b, structure=FOUR)
        if n == 0:
            continue
        sizes = np.bincount(comp.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if sizes[c] >= cfg.min_segment_cells:
                seg[comp == c] = next_id
                next_id += 1
    # Fold tiny fragments into the nearest kept segment.
    orphan = region & (seg == 0)
    if orphan.any() and next_id > 1:
        _, (ri, ci) = ndimage.distance_transform_edt(seg == 0, return_indices=True)
        seg[orphan] = seg[ri[orphan], ci[orphan]]
    return FlowSegments(labels=seg, n=next_id - 1)


@dataclass
class FlowContext:
    """Per (run, t0, lead) fields needed to decode any choice of multipliers."""
    eta0: np.ndarray             # extended water surface at t0
    deta: np.ndarray             # extended forecast increment for this lead
    base: np.ndarray             # h0 on wet cells; -max(z - eta0_ext, 0) on dry cells
    wet0: np.ndarray             # wet mask at t0 (through-flow region)
    region: np.ndarray           # through-flow mask
    z: np.ndarray
    deta_rating: np.ndarray | None = None   # rating-rise increment for this lead (if configured)

    def deta_of(self, family: int) -> np.ndarray:
        return self.deta if family == 0 else self.deta_rating


def _inflow_at(run: RunData, t: float) -> float:
    q = 0.0
    for src in run.meta.get("hydrographs", []):
        hg = src["hydrograph"]
        q += float(np.interp(t, [p["t_sec"] for p in hg], [p["q_cms"] for p in hg]))
    return q


def flow_context(run: RunData, h: BasinHierarchy, t0_index: int, lead: float,
                 cfg: SurfaceConfig = SurfaceConfig()) -> FlowContext:
    region = flow_region(h, cfg)
    z = h.z
    w0 = max(0, t0_index - cfg.spinup_frames + 1)
    idx = np.arange(w0, t0_index + 1)
    if idx.size < 2:
        idx = np.array([max(t0_index - 1, 0), t0_index])
    hs = run.h[idx].astype(np.float64)
    eta_s = z[None] + hs                                   # water surface over the window
    wet0 = region & (run.h[t0_index] > cfg.h_wet)
    t = run.times[idx]
    q = np.array([_inflow_at(run, ti) for ti in t])
    t0 = float(run.times[t0_index])
    dQ = _inflow_at(run, t0 + lead) - q[-1]

    d_eta = np.diff(eta_s, axis=0)                         # (W-1, H, W)
    d_q = np.diff(q)
    if np.sum(d_q ** 2) > (0.01 * max(abs(q).max(), 1.0)) ** 2:
        slope = np.tensordot(d_q, d_eta, axes=(0, 0)) / np.sum(d_q ** 2)   # d(eta)/dQ
        deta = slope * dQ
    else:
        rate = (eta_s[-1] - eta_s[0]) / max(t[-1] - t[0], 1e-9)
        deta = rate * lead
    eta0 = eta_s[-1]

    # Continue both fields from wet cells to dry ones (nearest wet cell).
    if wet0.any():
        _, (ri, ci) = ndimage.distance_transform_edt(~wet0, return_indices=True)
        eta0 = np.where(wet0, eta0, eta0[ri, ci])
        deta = np.where(wet0, deta, deta[ri, ci])
    else:
        eta0 = z.copy()
        deta = np.zeros_like(z)
    # Depth under multiplier c is max(0, base + c * deta). A wet cell starts
    # from its own depth. A dry cell must first make up its gap to the
    # extended surface, and a dry cell already below that surface (dry for a
    # reason the solver resolved) needs a positive rise. So c = 0 reproduces
    # the t0 state exactly.
    h0 = np.where(wet0, np.maximum(eta_s[-1] - z, 0.0), 0.0)
    base = np.where(wet0, h0, -np.maximum(z - eta0, 0.0))
    deta_r = None
    if cfg.rating_cands:
        q0, q1 = _inflow_at(run, t0), _inflow_at(run, t0 + lead)
        rise = (max(q1, 1e-6) / max(q0, 1e-6)) ** cfg.rating_exp - 1.0
        deta_r = h0 * rise
        if wet0.any():
            deta_r = np.where(wet0, deta_r, deta_r[ri, ci])
    return FlowContext(eta0=eta0, deta=deta, base=base, wet0=wet0, region=region, z=z, deta_rating=deta_r)


def blend_multipliers(cmap: np.ndarray, region: np.ndarray, width: float) -> np.ndarray:
    """Gaussian blend of a per-cell multiplier field inside the flow region (normalised by the
    region's own weight, so cells outside it do not pull c toward zero)."""
    if width <= 0:
        return cmap
    reg = region.astype(np.float64)
    return ndimage.gaussian_filter(cmap * reg, width) / np.maximum(ndimage.gaussian_filter(reg, width), 1e-9)


def decode_flow(ctx: FlowContext, segs: FlowSegments, mult: dict[int, float],
                h_wet: float = 0.01, family: dict[int, int] | None = None,
                smooth_cells: float = 0.0) -> np.ndarray:
    """Through-flow depth for a multiplier (and candidate family) per segment, kept
    only where it connects to water present at t0."""
    c = np.zeros(segs.n + 1)
    f = np.zeros(segs.n + 1, dtype=np.int64)
    for s, m in mult.items():
        c[s] = m
    for s, k in (family or {}).items():
        f[s] = k
    cmap = blend_multipliers(c[segs.labels], ctx.region, smooth_cells)
    deta = ctx.deta if not f.any() else np.where(f[segs.labels] == 1, ctx.deta_rating, ctx.deta)
    depth = np.where(ctx.region, np.maximum(0.0, ctx.base + cmap * deta), 0.0)
    comp, n = ndimage.label(depth > h_wet, structure=FOUR)
    if n:
        keep = np.zeros(n + 1, bool)
        keep[np.unique(comp[ctx.wet0 & (comp > 0)])] = True
        depth = np.where(keep[comp], depth, 0.0)
    return depth


@dataclass
class SegmentSample:
    kind: str                    # "flow"
    run_id: str
    seg: int
    t0: float
    lead: float
    features: dict[str, float]
    cands: np.ndarray            # (K,) multipliers c_j
    cand_feats: np.ndarray       # (K, m) candidate-specific features (c, dV, mean rise[, family])
    rmse: np.ndarray             # (K,) depth RMSE of each candidate vs truth on the segment
    label: int
    soft_label: np.ndarray
    covered: bool                # best candidate is interior (truth not beyond the span)
    persist_idx: int             # c = 0 (water surface frozen at t0)
    budget_idx: int              # c = 1 (solver linearisation taken at face value)
    degenerate: bool
    families: np.ndarray | None = None   # (K,) 0 = trend, 1 = rating


def build_flow_samples(run: RunData, h: BasinHierarchy, segs: FlowSegments, t0_index: int,
                       leads: list[float], cfg: SurfaceConfig = SurfaceConfig(),
                       only_segs: set[int] | None = None) -> list[SegmentSample]:
    if cfg.cands is not None:
        cands, fams = candidate_table(cfg)
    else:
        cands = np.linspace(cfg.c_lo, cfg.c_hi, cfg.K); fams = np.zeros(cfg.K, dtype=np.int64)
    two = bool(fams.any())
    K = cands.size
    persist_idx = int(np.argmin(np.abs(cands) + fams))           # trend c = 0 (rating c = 0 is identical)
    budget_idx = int(np.argmin(np.abs(cands - 1.0) + 10 * fams))  # trend c = 1
    t0 = float(run.times[t0_index])
    seg_flat = segs.labels.ravel()
    order = np.argsort(seg_flat, kind="stable")
    bounds = np.searchsorted(seg_flat[order], np.arange(segs.n + 2))
    out: list[SegmentSample] = []
    q0 = _inflow_at(run, t0)
    speed = None
    if run.u is not None and run.v is not None:
        speed = np.hypot(run.u[t0_index], run.v[t0_index]).ravel()
    elif t0_index in run.meta.get("speed_frames", {}):
        speed = run.meta["speed_frames"][t0_index].ravel().astype(np.float64)
    for lead in leads:
        j1 = int(np.argmin(np.abs(run.times - (t0 + lead))))
        if abs(run.times[j1] - (t0 + lead)) > 1e-6:
            continue
        ctx = flow_context(run, h, t0_index, lead, cfg)
        truth = run.h[j1].astype(np.float64).ravel()
        h0 = run.h[t0_index].astype(np.float64).ravel()
        base, deta, z = ctx.base.ravel(), ctx.deta.ravel(), ctx.z.ravel()
        deta_r = ctx.deta_rating.ravel() if two else None
        dq = _inflow_at(run, t0 + lead) - q0
        for s in (sorted(only_segs) if only_segs is not None else range(1, segs.n + 1)):
            cells = order[bounds[s]:bounds[s + 1]]
            if cells.size == 0:
                continue
            dfam = deta[cells][None] if not two else np.where(fams[:, None] == 1, deta_r[cells][None], deta[cells][None])
            cand_depth = np.maximum(0.0, base[cells][None] + cands[:, None] * dfam)
            wet_any = (cand_depth > cfg.h_wet).any(axis=0) | (truth[cells] > cfg.h_wet) | (h0[cells] > cfg.h_wet)
            if not wet_any.any():
                continue
            err = cand_depth[:, wet_any] - truth[cells][wet_any][None]
            rmse = np.sqrt(np.mean(err ** 2, axis=1))
            # Ties (e.g. d_eta ~ 0, where every candidate decodes to the same
            # surface) break toward persistence, then toward the smallest |c|
            # (trend family first), instead of falling on index 0.
            tied = rmse <= rmse.min() + 1e-6
            label = int(np.flatnonzero(tied)[np.argmin(np.abs(cands[tied]) + 1e-3 * fams[tied])])
            soft = np.exp(-(rmse - rmse.min()) / cfg.soft_tau)
            soft /= soft.sum()
            vol_c = cand_depth.sum(axis=1) * run.cell_area
            vol0 = h0[cells].sum() * run.cell_area
            feats = dict(
                lead_s=float(lead), area_m2=float(cells.size * run.cell_area),
                wet_frac0=float(np.mean(h0[cells] > cfg.h_wet)),
                mean_depth0_m=float(h0[cells].mean()), max_depth0_m=float(h0[cells].max()),
                vol0_m3=float(vol0), deta_mean_m=float(deta[cells].mean()),
                deta_absmax_m=float(np.abs(deta[cells]).max()),
                q0_cms=q0, dq_cms=float(dq),
                speed_mean=float(speed[cells].mean()) if speed is not None else 0.0,
                ground_relief_m=float(z[cells].max() - z[cells].min()),
            )
            rise = cands * (deta[cells].mean() if not two else
                            np.where(fams == 1, deta_r[cells].mean(), deta[cells].mean()))
            cols = [cands, (vol_c - vol0) / max(vol0, 1.0), rise] + ([fams.astype(np.float64)] if two else [])
            cfe = np.stack(cols, axis=1)
            out.append(SegmentSample(
                kind="flow", run_id=run.run_id, seg=s, t0=t0, lead=float(lead), features=feats,
                cands=cands, cand_feats=cfe, rmse=rmse, label=label, soft_label=soft,
                covered=bool(0 < label < K - 1), persist_idx=persist_idx,
                budget_idx=budget_idx, degenerate=bool(np.ptp(rmse) < 1e-6),
                families=fams if two else None))
    return out
