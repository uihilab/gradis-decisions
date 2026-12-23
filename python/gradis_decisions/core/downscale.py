"""Coarse GRADIS proposes, a decision model chooses: probabilistic downscaling of a coarse run.

A coarse GRADIS run (simResolutionScale < 1) gives the water surface at every time. On the fine
grid that surface is known only up to the sub-grid terrain the coarse run could not see: banks,
levees and narrow channels are smoothed away, so the coarse flood tends to spread too far over
low banks and to miss narrow channels. The admissible set per flow segment (the fine-terrain
flood-level bands of ``surfaces.build_segments``) is the coarse surface shifted by a fixed
offset, delta in OFFSETS (metres):

    depth = max(0, eta_coarse(x) + delta[seg(x)] - z_fine(x))

delta = 0 is the coarse run itself (water-surface downscaling). Negative offsets stay inside the
coarse flood footprint; positive ones may reach dry cells next to it (up to ``reach`` fine cells,
along the extrapolated surface). A chooser scores every (segment, offset) pair; the per-segment
probabilities over offsets are the probabilistic output (P(wet) per cell follows directly).
Labels for training are the offset whose decoded depth best matches the fine GRADIS run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

OFFSETS = (-1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0)
H_WET = 0.05

FEATURES = ["delta", "delta_rel", "wet0", "wet_c", "dwet", "hmean0", "hmean_c", "seg_cells", "foot_frac",
            "relief", "zstd", "hc_mean", "hc_max", "dhc_dt", "speed_c", "froude", "edge_dist", "below_frac"]


def resample(a, shape, order=1):
    """Cell-centred resampling of a 2-D field onto ``shape`` covering the same extent."""
    H, W = a.shape
    yy = (np.arange(shape[0]) + 0.5) * H / shape[0] - 0.5
    xx = (np.arange(shape[1]) + 0.5) * W / shape[1] - 0.5
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    return ndimage.map_coordinates(a, [Y, X], order=order, mode="nearest")


@dataclass
class Surface:
    eta: np.ndarray        # fine-grid water surface, extrapolated up to ``reach`` cells beyond the footprint
    foot: np.ndarray       # fine cells inside the coarse flood footprint
    reach: np.ndarray      # fine cells where eta is defined (footprint + reach)
    hc: np.ndarray         # coarse depth resampled to the fine grid
    dhc: np.ndarray        # coarse depth rate (m/h) resampled
    speed: np.ndarray      # coarse speed resampled
    edge: np.ndarray       # distance (fine cells) to the footprint edge (0 inside)


class CoarseDownscaler:
    def __init__(self, z_fine: np.ndarray, z_coarse: np.ndarray, labels: np.ndarray, n: int,
                 offsets=OFFSETS, reach: int = 6):
        self.zf = np.nan_to_num(z_fine, nan=1e6)
        self.zc = np.nan_to_num(z_coarse)
        self.lab = labels.astype(np.intp)          # intp: int32 on 32-bit WebAssembly (Pyodide), int64 here
        self.n = n
        self.offsets = np.asarray(offsets, dtype=np.float64)
        self.K = self.offsets.size
        self.r = reach
        self.cnt = np.bincount(self.lab.ravel(), minlength=n + 1).astype(np.float64)
        bc = lambda w: np.bincount(self.lab.ravel(), weights=w.ravel(), minlength=n + 1)
        zc_up = resample(self.zc, self.zf.shape)
        self.relief = bc(np.abs(self.zf - zc_up) * (self.zf < 1e5)) / np.maximum(self.cnt, 1)
        zz = np.where(self.zf < 1e5, self.zf, 0.0)
        m1, m2 = bc(zz) / np.maximum(self.cnt, 1), bc(zz ** 2) / np.maximum(self.cnt, 1)
        self.zstd = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
        self._bc = bc

    def surface(self, h_c: np.ndarray, h_c_prev: np.ndarray | None = None, dt_h: float = 1.0,
                speed_c: np.ndarray | None = None) -> Surface:
        shape = self.zf.shape
        wet = (h_c > H_WET).astype(np.float64)
        w = resample(wet, shape)
        e = resample(np.where(wet > 0, self.zc + h_c, 0.0), shape) / np.maximum(w, 1e-9)
        foot = w > 1e-3
        # extrapolate the surface outward (nearest footprint value) for positive offsets
        dist, (iy, ix) = ndimage.distance_transform_edt(~foot, return_indices=True)
        eta = np.where(foot, e, e[iy, ix])
        reach = dist <= self.r
        hc = resample(h_c, shape)
        dhc = resample((h_c - h_c_prev) / max(dt_h, 1e-6), shape) if h_c_prev is not None else np.zeros(shape)
        sp = resample(speed_c, shape) if speed_c is not None else np.zeros(shape)
        return Surface(eta=eta, foot=foot, reach=reach, hc=hc, dhc=dhc, speed=sp, edge=dist)

    def depth(self, s: Surface, delta_seg: np.ndarray) -> np.ndarray:
        """Decode per-segment offsets (array of length n + 1, index 0 unused) to fine depth."""
        d = delta_seg[self.lab]
        ok = np.where(d > 0, s.reach, s.foot) & (self.lab > 0)
        return np.where(ok, np.maximum(s.eta + d - self.zf, 0.0), 0.0)

    def active(self, s: Surface) -> np.ndarray:
        """Segments the coarse flood can touch (footprint plus reach)."""
        a = np.bincount(self.lab[s.reach], minlength=self.n + 1) > 0
        a[0] = False
        return np.flatnonzero(a)

    def rows(self, s: Surface):
        """Features for every (active segment, offset) pair: (segs, X (nseg*K, F))."""
        segs = self.active(s)
        n1, bc = self.n + 1, self._bc
        cnt = np.maximum(self.cnt, 1)
        foot_frac = bc(s.foot.astype(np.float64)) / cnt
        hc_mean = bc(s.hc) / cnt
        hc_max = np.zeros(n1); np.maximum.at(hc_max, self.lab.ravel(), s.hc.ravel())
        dhc = bc(s.dhc) / cnt
        sp = bc(s.speed) / cnt
        edge = bc(np.minimum(s.edge, 50.0)) / cnt
        below = bc(((s.eta > self.zf) & s.reach).astype(np.float64)) / cnt
        per = []
        hk0 = None
        for k, d in enumerate(self.offsets):
            h = self.depth(s, np.full(n1, d))
            wetk = bc((h > H_WET).astype(np.float64)) / cnt
            hm = bc(h) / cnt
            per.append((wetk, hm))
            if d == 0:
                hk0 = (wetk, hm)
        wet0, hm0 = hk0
        X = np.empty((segs.size, self.K, len(FEATURES)), dtype=np.float32)
        for k, d in enumerate(self.offsets):
            wetk, hm = per[k]
            cols = [np.full(segs.size, d), d / (hc_mean[segs] + 0.1), wet0[segs], wetk[segs], wetk[segs] - wet0[segs],
                    hm0[segs], hm[segs], np.log1p(self.cnt[segs]), foot_frac[segs], self.relief[segs], self.zstd[segs],
                    hc_mean[segs], hc_max[segs], dhc[segs], sp[segs],
                    sp[segs] / np.sqrt(9.81 * np.maximum(hc_mean[segs], 0.05)), edge[segs], below[segs]]
            X[:, k, :] = np.stack(cols, 1)
        return segs, X.reshape(-1, len(FEATURES))

    def errors(self, s: Surface, truth: np.ndarray, segs: np.ndarray) -> np.ndarray:
        """(nseg, K) depth RMSE over each segment's cells for every offset."""
        n1 = self.n + 1
        err = np.empty((segs.size, self.K))
        for k, d in enumerate(self.offsets):
            h = self.depth(s, np.full(n1, d))
            e = np.bincount(self.lab.ravel(), weights=((h - truth) ** 2).ravel(), minlength=n1)
            err[:, k] = e[segs]
        return np.sqrt(err / np.maximum(self.cnt[segs], 1)[:, None])

    def best(self, s: Surface, truth: np.ndarray, segs: np.ndarray) -> np.ndarray:
        """Per active segment, the offset index whose decoded depth has the least squared error."""
        err = self.errors(s, truth, segs) ** 2
        # ties (segment untouched by every offset): prefer delta = 0
        j0 = int(np.argmin(np.abs(self.offsets)))
        err[:, j0] -= 1e-9
        return err.argmin(1)

    def decode(self, s: Surface, segs: np.ndarray, j: np.ndarray) -> np.ndarray:
        d = np.zeros(self.n + 1)
        d[segs] = self.offsets[j]
        return self.depth(s, d)

    def wet_prob(self, s: Surface, segs: np.ndarray, P: np.ndarray) -> np.ndarray:
        """P(wet) per fine cell: sum over offsets of P(offset) * [cell wet under that offset]."""
        n1 = self.n + 1
        Pf = np.zeros((n1, self.K)); Pf[segs] = P
        if segs.size < n1:
            j0 = int(np.argmin(np.abs(self.offsets)))
            inactive = np.ones(n1, bool); inactive[segs] = False
            Pf[inactive, j0] = 1.0
        out = np.zeros(self.zf.shape)
        for k, d in enumerate(self.offsets):
            out += Pf[self.lab, k] * (self.depth(s, np.full(n1, d)) > H_WET)
        return out

    def expected_depth(self, s: Surface, segs: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Expected depth per cell given it is wet: sum_k P_k h_k [h_k wet] / sum_k P_k [h_k wet]."""
        n1 = self.n + 1
        Pf = np.zeros((n1, self.K)); Pf[segs] = P
        j0 = int(np.argmin(np.abs(self.offsets)))
        inactive = np.ones(n1, bool); inactive[segs] = False
        Pf[inactive, j0] = 1.0
        num = np.zeros(self.zf.shape); den = np.zeros(self.zf.shape)
        for k, d in enumerate(self.offsets):
            h = self.depth(s, np.full(n1, d)); w = Pf[self.lab, k] * (h > H_WET)
            num += w * h; den += w
        return num / np.maximum(den, 1e-12)
