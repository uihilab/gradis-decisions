"""Run data: one simulated event as exported by the GRADIS batch runner.

A run is the terrain GRADIS actually simulated, plus frames of the state at a
fixed cadence and the rainfall forcing. Units are SI throughout: metres,
seconds, and rain rate in m/s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class RunData:
    run_id: str
    z: np.ndarray                    # (H, W) ground elevation, NaN outside domain
    dx: float                        # cell size used by the solver (m)
    times: np.ndarray                # (T,) frame times (s)
    h: np.ndarray                    # (T, H, W) water depth (m)
    rain_t: np.ndarray               # (R,) hyetograph breakpoints (s)
    rain_rate: np.ndarray            # (R,) rain rate on [rain_t[i], rain_t[i+1]) (m/s)
    u: np.ndarray | None = None      # (T, H, W) velocity x (m/s)
    v: np.ndarray | None = None      # (T, H, W) velocity y (m/s)
    F: np.ndarray | None = None      # (T, H, W) cumulative infiltration (m)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.z = np.asarray(self.z, dtype=np.float64)
        self.times = np.asarray(self.times, dtype=np.float64)
        self.rain_t = np.asarray(self.rain_t, dtype=np.float64)
        self.rain_rate = np.asarray(self.rain_rate, dtype=np.float64)
        if self.h.shape[1:] != self.z.shape or self.h.shape[0] != self.times.size:
            raise ValueError("h must have shape (T, H, W) matching times and z")
        if self.rain_t.size != self.rain_rate.size:
            raise ValueError("rain_t and rain_rate must have equal length")

    @property
    def cell_area(self) -> float:
        return self.dx * self.dx

    @property
    def valid(self) -> np.ndarray:
        return ~np.isnan(self.z)

    def rain_depth(self, t0: float, t1: float) -> float:
        """Rain depth (m) falling in [t0, t1] under a piecewise-constant hyetograph.

        The last rate holds until the end of the event.
        """
        if t1 <= t0:
            return 0.0
        edges = np.append(self.rain_t, np.inf)
        lo = np.clip(t0, edges[:-1], edges[1:])
        hi = np.clip(t1, edges[:-1], edges[1:])
        return float(np.sum(self.rain_rate * np.maximum(hi - lo, 0.0)))

    def rain_rate_at(self, t: float) -> float:
        i = np.searchsorted(self.rain_t, t, side="right") - 1
        return float(self.rain_rate[i]) if i >= 0 else 0.0

    # ---- persistence ---------------------------------------------------
    def save(self, path: str | Path) -> None:
        arrays = dict(z=self.z, dx=np.array(self.dx), times=self.times, h=self.h,
                      rain_t=self.rain_t, rain_rate=self.rain_rate,
                      run_id=np.array(self.run_id))
        for name in ("u", "v", "F"):
            if getattr(self, name) is not None:
                arrays[name] = getattr(self, name)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "RunData":
        d = np.load(path, allow_pickle=False)
        opt = {k: d[k] for k in ("u", "v", "F") if k in d.files}
        return cls(run_id=str(d["run_id"]), z=d["z"], dx=float(d["dx"]), times=d["times"],
                   h=d["h"], rain_t=d["rain_t"], rain_rate=d["rain_rate"], **opt)
