"""The emulator: three networks (seeds) on the inputs of inputs.handoff, calibrated per lead, decoded into depth,
velocity, and the probability that each cell is wet at any time from the hand-off to the last lead.

The same steps as the JavaScript package (js/src/worker.js, js/src/field.js), with ONNX Runtime for Python.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import inputs

TREND_OFF0, TREND_CAP, WET = 100.0, 4.0, 0.05
MODELS = Path(__file__).resolve().parent / "models"
HANDOFFS = (5, 10, 15, 20, 25, 30)              # minutes of solver past the issue time, one network set each


@dataclass
class State:
    """The solver's state at time t (s from the start of the run): depth h and velocity u, v (m, m/s), H x W."""
    t: float
    h: np.ndarray
    u: np.ndarray | None = None
    v: np.ndarray | None = None


@dataclass
class Domain:
    """Terrain z (m, H x W, row-major) on square cells of dx (m); inflow_cells: flat indices of the main inflow's cells."""
    z: np.ndarray
    dx: float
    inflow_cells: np.ndarray
    key: str = "domain"


class Emulator:
    def __init__(self, handoff: int = 30, models: str | Path | None = None, threads: int | None = None):
        """handoff: minutes of solver past the issue time the networks were trained for (5, 10, 15, 20, 25, or 30);
        models: a folder with other networks (emulator_s{0,1,2}.onnx and meta.json), in place of handoff."""
        import onnxruntime as ort
        if models is None and handoff not in HANDOFFS:
            raise ValueError(f"handoff must be one of {HANDOFFS} minutes")
        self.handoff = handoff
        self.dir = Path(models) if models is not None else MODELS / f"emulator_{handoff}min"
        self.meta = json.loads((self.dir / "meta.json").read_text())
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sessions = [ort.InferenceSession(str(self.dir / f"emulator_s{s}.onnx"), so, providers=["CPUExecutionProvider"])
                         for s in range(3)]

    def prepare(self, domain: Domain):
        """Segments of a domain (built once; later forecasts on the same key reuse them)."""
        H, W = domain.z.shape
        inputs.site(domain.key, domain.z, W, H, domain.dx, json.dumps(self.meta["offsets"]), domain.inflow_cells)

    def forecast(self, domain: Domain, issue: State, before: tuple[np.ndarray, np.ndarray], handoff: State,
                 record: dict, event: dict) -> "Forecast":
        """issue: the state at the issue time; before: depth 1 h and 2 h before it; handoff: the state after the
        solver's minutes past the issue time (the emulator's handoff); record: the series the solver kept
        (volume, gauge and upstream depth, outlet discharge); event: inflow hydrographs, gauge ids, river traits,
        and the end of the event. Formats: README."""
        H, W = domain.z.shape
        r = inputs.handoff(domain.key, domain.z, W, H, domain.dx, domain.inflow_cells, issue.t, issue.h, issue.u, issue.v,
                           before[0], before[1], handoff.h, handoff.u, handoff.v, json.dumps(record), json.dumps(event),
                           json.dumps(self.meta), handoff.t)
        return Forecast(self._decide(r, issue.t), issue.t, handoff)

    def _decide(self, r: dict, t0: float) -> dict:
        m = self.meta
        B, NL, K, F = r["X_shape"]
        X = np.asarray(r["X"], np.float32).reshape(B, NL, K, F)
        S = np.asarray(r["S"], np.float32).reshape(r["S_shape"])
        step = np.asarray(r["step"], np.int64).reshape(B, NL)
        mask = np.asarray(r["mask"], np.float32).reshape(B, NL)
        KV = len(m["vfact"])
        P = np.zeros((B, NL, K)); PV = np.zeros((B, NL, KV))
        soft = lambda x: (e := np.exp(x - x.max(-1, keepdims=True))) / e.sum(-1, keepdims=True)
        for s, sess in enumerate(self.sessions):     # normalise per seed (signed log1p of the robust z), average
            z = (X.astype(np.float64) - np.asarray(m[f"med_s{s}"])) / np.asarray(m[f"iqr_s{s}"])
            Xn = (np.sign(z) * np.log1p(np.abs(z))).astype(np.float32)
            o = sess.run(None, dict(S=S, X=Xn, pair=np.zeros((B, NL), np.int64), step=step, mask=mask))
            names = [x.name for x in sess.get_outputs()]
            P += soft(o[names.index("depth_logits")].astype(np.float64)) / 3
            if "vel_logits" in names:
                PV += soft(o[names.index("vel_logits")].astype(np.float64)) / 3
        off = np.asarray(m["offsets"]); j0 = int(np.where(off == 0)[0][0]); segs = np.asarray(r["segs"])
        n1 = int(r["nseg"]) + 1
        lab, foot, reach = (np.asarray(r[k]) for k in ("lab", "foot", "reach"))
        eta, zc, rate = (np.asarray(r[k], np.float32) for k in ("eta", "z", "rate"))
        span, ta = float(r["span"]), float(r["ta"])
        out = dict(leads=list(r["leads"]), dl=[], tc=[], kk=[], fac=[], pw=[], P=[], lab=lab, foot=foot, reach=reach,
                   eta=eta, z=zc, rate=rate, uv=np.asarray(r["uv"], np.float32), ta=ta)
        for j in range(len(r["leads"])):             # the available leads are the first ones (the event's horizon)
            L = m["leads"][j]
            T = m["temperature"].get(f"{L:.1f}", m["temperature"].get(str(L), 1.0))
            Ps = np.zeros((n1, K)); Ps[:, j0] = 1.0     # segments without a decision: no change
            p = P[:, j] ** (1.0 / T); p /= p.sum(1, keepdims=True)
            Ps[segs] = p                                # calibrated P(option), per segment
            best = p.argmax(1); kv = PV[:, j].argmax(1)
            d = np.zeros(n1, np.float32); c = np.zeros(n1, np.float32); fa = np.ones(n1, np.float32)
            tr = off[best] >= TREND_OFF0 / 2
            c[segs[tr]] = off[best[tr]] - TREND_OFF0; d[segs[~tr]] = off[best[~tr]]
            fa[segs] = np.asarray(m["vfact"])[kv]
            kk = (t0 + L * 3600 - ta) / span if span > 0 else 0.0
            out["dl"].append(d); out["tc"].append(c); out["kk"].append(kk); out["fac"].append(fa); out["P"].append(Ps)
            out["pw"].append(pwet(Ps, off, lab, foot, reach, eta, zc, rate, kk))
        return out


def trend_depth(c, kk, rate, eta, z, foot, reach):
    """Depth of trend option c (a cell's own change over the hand-off minutes x c x kk, capped)."""
    dc = np.clip(c * kk * rate, -TREND_CAP, TREND_CAP)
    h = eta + dc - z
    h = np.where(foot > 0, h, np.minimum(h, np.maximum(dc, 0)))
    return np.where(np.where(dc > 0, reach > 0, foot > 0) & (h > 0), h, 0.0)


def pwet(Ps, off, lab, foot, reach, eta, z, rate, kk):
    """P(wet) per cell: the sum over options of P(option) x [the cell is wet under it]."""
    w = np.zeros(lab.size, np.float32); i = lab > 0; l = lab[i]
    for q, dq in enumerate(off):
        if dq >= TREND_OFF0 / 2:
            wet = trend_depth(dq - TREND_OFF0, kk, rate[i], eta[i], z[i], foot[i], reach[i]) > WET
        else:
            wet = ((reach[i] if dq > 0 else foot[i]) > 0) & (eta[i] + dq - z[i] > WET)
        w[i] += np.where(wet, Ps[l, q], 0.0).astype(np.float32)
    return w


class Forecast:
    """Depth, velocity, and P(wet) at any time tl (hours after the issue time) up to the last lead. Up to the hand-off:
    the solver's own state; then a blend to the first lead; between leads, a linear blend of the two leads' states.
    Cells outside the emulator's segments keep the hand-off state."""

    def __init__(self, out: dict, t0: float, handoff: State):
        self.o, self.t0, self.ta = out, t0, handoff.t
        self.ha, self.ua, self.va = (np.asarray(x, np.float32).ravel() for x in (handoff.h, handoff.u, handoff.v))
        self.leads = out["leads"]

    def _lead(self, k):
        o, lab = self.o, self.o["lab"]; i = lab > 0; l = lab[i]
        c, d, fc = o["tc"][k][l], o["dl"][k][l], o["fac"][k][l]
        lev = np.where(np.where(d > 0, o["reach"][i], o["foot"][i]) > 0, o["eta"][i] + d - o["z"][i], 0.0)
        tdep = trend_depth(c, o["kk"][k], o["rate"][i] if o["rate"].size else 0.0, o["eta"][i], o["z"][i], o["foot"][i], o["reach"][i])
        hf = np.maximum(np.where(c > 0, tdep, lev), 0.0)
        wet = hf > WET; N = lab.size
        h, u, v = self.ha.copy(), self.ua.copy(), self.va.copy()
        h[i] = hf; u[i] = np.where(wet, fc * o["uv"][:N][i], 0.0); v[i] = np.where(wet, fc * o["uv"][N:][i], 0.0)
        return h, u, v, o["pw"][k]

    def at(self, tl: float) -> dict:
        tA, Ls = (self.ta - self.t0) / 3600, self.leads
        wa = (self.ha > WET).astype(np.float32)
        if tl <= tA + 1e-9:
            return dict(h=self.ha.copy(), u=self.ua.copy(), v=self.va.copy(), pw=wa)
        if tl < Ls[0]:
            A, b, w = (self.ha, self.ua, self.va, wa), 0, (tl - tA) / (Ls[0] - tA)
        else:
            b = 1
            while b < len(Ls) - 1 and Ls[b] < tl:
                b += 1
            w = min(1.0, max(0.0, (tl - Ls[b - 1]) / (Ls[b] - Ls[b - 1])))
            A = self._lead(b - 1)
        Bs = self._lead(b)
        i = self.o["lab"] > 0
        out = {}
        for n, a, bb in zip(("h", "u", "v", "pw"), A, Bs):
            x = a + w * (bb - a)
            if n == "pw":
                x = np.where(i, x, wa)
            out[n] = x.astype(np.float32)
        return out

    def depth(self, tl): return self.at(tl)["h"]
    def pwet(self, tl): return self.at(tl)["pw"]
