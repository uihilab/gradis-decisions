"""The emulator's inputs from a solver's state: segments, options, decision features, and the LSTM-in sequence.

The same file runs in Python and in the browser (Pyodide, called by the JavaScript worker); arrays may arrive as
NumPy arrays or as JavaScript typed arrays. core/ is the code that built the training data.
"""
import json

import numpy as np
from scipy import ndimage

from .core import live

_DOMAIN = {}


def _arr(x, dtype=np.float64, shape=None):
    a = np.asarray(x.to_py() if hasattr(x, "to_py") else x, dtype=dtype)
    return a.reshape(shape) if shape is not None else a


def resample(t, v, grid, DT=1800.0):
    """Mean of v over each 30-min cell of the grid (cell k covers (grid[k] - DT, grid[k]]), as in training."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    if t.size == 0:
        return np.full(grid.size, np.nan)
    out = np.interp(grid, t, v)
    for k in range(1, grid.size):
        m = (t > grid[k] - DT) & (t <= grid[k])
        if m.any():
            out[k] = v[m].mean()
    return out


def site(key, z, W, H, dx, offsets, inflow_idx):
    """Segments of a domain and distances from its inflow cells, built once per domain (cached by key).
    offsets: the models' options (JSON); trend options (100 + c) are not levels and are left out."""
    lev = [o for o in json.loads(offsets) if o < live.TREND_OFF0 / 2]
    if key not in _DOMAIN or not np.array_equal(_DOMAIN[key].offsets, lev):
        _DOMAIN.clear()
        _DOMAIN[key] = live.Site(_arr(z, shape=(H, W)), dx, lev, _arr(inflow_idx, np.int64))
    return _DOMAIN[key]


def handoff(key, z, W, H, dx, inflow_idx, t0, h0, u0, v0, h1, h2, ha, ua, va, rec_json, site_json, meta_json, ta=None):
    """Everything the networks read, from the solver's state at the issue time t0 (h0, u0, v0), its depth 1 h and
    2 h before (h1, h2), its state at the hand-off (ha, ua, va, at time ta), the series it recorded (rec), and the
    event (site: inflow hydrographs, gauge, traits). Returns the network inputs and what decoding the forecast needs."""
    meta, st, rec = json.loads(meta_json), json.loads(site_json), json.loads(rec_json)
    S_ = site(key, z, W, H, dx, json.dumps(meta["offsets"]), inflow_idx)
    sh = (H, W)
    h0, u0, v0 = (_arr(x, shape=sh) for x in (h0, u0, v0))
    h1, h2 = _arr(h1, shape=sh), _arr(h2, shape=sh)
    ha, ua, va = (_arr(x, shape=sh) for x in (ha, ua, va))
    inflows = [[(p["t_sec"], p["q_cms"]) for p in i["series"]] for i in st["inflows"]]
    roles = [i.get("role") for i in st["inflows"]]
    t_end = min(float(st["t_end"]), t0 + 48 * 3600)
    D = int(meta.get("handoff_options") or 0)       # models with options at the hand-off (minutes of solver)
    feats, s = S_.features(t0, h0, u0, v0, h1, h2, inflows, t_end, context=tuple(meta["context"]), ha=ha, ua=ua, va=va,
                            minutes=None if ta is None else (float(ta) - t0) / 60, handoff=D, trend=meta.get("trend") or ())
    grid = np.arange(0.0, t_end + 1e-6, live.DT)
    vol = resample([x["t"] for x in rec["volume"]], [x["v"] for x in rec["volume"]], grid); vol[0] = rec["v0"]
    ser = rec["series"]; g, up = st["gauge"], st.get("up")
    pick = lambda pid, k: resample([x["t"] for x in ser.get(pid, [])], [x[k] for x in ser.get(pid, [])], grid)
    out_q = resample([x["t"] for x in rec["flux"].get("outlet", [])], [x["q"] for x in rec["flux"].get("outlet", [])], grid)
    state = dict(volume_m3=vol, outlet_q_cms=out_q, gauge_depth_m=pick(g, "h"), gauge_wse_m=pick(g, "wse"),
                 up_depth_m=pick(up, "h") if up else np.full(grid.size, np.nan))
    tr = dict(st["traits"]); tr["dx_m"] = float(dx)
    tr = {k: (np.nan if v is None else float(v)) for k, v in tr.items()}
    seq = live.sequence(t_end, inflows, roles, state, tr)
    ins, segs = live.model_inputs(feats, seq, t0, None, None)
    if meta.get("no_traits"):                       # models trained without river traits: zeros
        ins["S"][..., 26:] = 0.0
    hs, us, vs = (ha, ua, va) if D else (h0, u0, v0)  # the velocity factor scales the hand-off field
    dist, (jy, jx) = ndimage.distance_transform_edt(~(hs > live.H_WET), return_indices=True)
    near = dist <= 400
    uv = np.stack([np.where(near, us[jy, jx], 0.0), np.where(near, vs[jy, jx], 0.0)]).astype(np.float32)
    T = getattr(S_, "trend_state", None) if (D and meta.get("trend")) else None
    tr = dict(rate=T["rate"].astype(np.float32).ravel(), span=float(T["span"]), ta=float(T["ta"])) if T else \
        dict(rate=np.zeros(0, np.float32), span=0.0, ta=float(t0 + 60 * D) if D else float(t0))
    return dict(**tr, S=ins["S"].ravel(), S_shape=list(ins["S"].shape), X=ins["X"].ravel(), X_shape=list(ins["X"].shape),
                step=ins["step"].ravel(), mask=ins["mask"].ravel(), segs=segs.astype(np.int32),
                eta=s.eta.astype(np.float32).ravel(), foot=s.foot.astype(np.uint8).ravel(), reach=s.reach.astype(np.uint8).ravel(),
                lab=S_.labels.astype(np.int32).ravel(), z=S_.ds.zf.astype(np.float32).ravel(), uv=uv.ravel(),
                nseg=int(S_.n), leads=[L for L in live.LEADS_H if L in feats])
