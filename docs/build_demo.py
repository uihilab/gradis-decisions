"""Data for the interactive example (docs/index.html): one forecast of the included test hand-off, with the GRADIS
depth maps that came with it.

    python docs/build_demo.py          (from the repository root; writes docs/demo/)
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "python" / "tests")]
from gradis_decisions import Emulator  # noqa: E402
from test_parity import FIX, load  # noqa: E402

OUT = Path(__file__).resolve().parent / "demo"
WET = 0.05


def save(name, arrays, dtype):
    (OUT / f"{name}.gz").write_bytes(gzip.compress(np.stack(arrays).astype(dtype).tobytes(), 9))


def main():
    OUT.mkdir(exist_ok=True)
    e = json.loads((FIX / "event.json").read_text())
    dom, issue, before, hand, rec, ev = load()
    H, W = dom.z.shape
    emu = Emulator(handoff=30)
    fc = emu.forecast(dom, issue, before, hand, rec, ev)
    t_hand = (hand.t - issue.t) / 3600
    refs = {k: v["tl"] for k, v in e["ref"].items()}

    # frames (hours after the issue time); the GRADIS maps' own times replace 1, 3, 6, and 12 h
    tl = [0.0, t_hand] + [float(h) for h in range(1, 13)] + [15.0, 18.0, 21.0, 24.0, 30.0, 36.0, 42.0, 48.0]
    for k, t in refs.items():
        tl[tl.index(float(k))] = t
    depth, speed, pw = [], [], []
    for t in tl:
        if t == 0.0:
            h, u, v = issue.h, issue.u, issue.v
        elif t == t_hand:
            h, u, v = hand.h, hand.u, hand.v
        else:
            f = fc.at(t)
            h, u, v = f["h"], f["u"], f["v"]
        h = np.asarray(h, np.float64).ravel(); wet = h > WET
        s = np.hypot(np.asarray(u, np.float64).ravel(), np.asarray(v, np.float64).ravel())
        p = wet.astype(float) if t <= t_hand else np.asarray(fc.at(t)["pw"], np.float64).ravel()
        depth.append(np.where(wet, np.clip(np.round(h * 100), 0, 65535), 0))
        speed.append(np.where(wet, np.clip(np.round(s / 0.04), 0, 255), 0))
        pw.append(np.clip(np.round(p * 255), 0, 255))
    save("depth.u16", depth, "<u2"); save("speed.u8", speed, "u1"); save("pw.u8", pw, "u1")

    # GRADIS depth at its four times, and how well the forecast matches it: the CSI of the whole map, and the CSI of the
    # change since the issue time (the paper's Eq. 11, here over every cell), for the forecast and for holding the
    # hand-off state (persistence)
    ref, csi, csi_change, csi_persist = [], {}, {}, {}
    w0, wD = np.asarray(issue.h).ravel() > WET, np.asarray(hand.h).ravel() > WET

    def change(f, r):
        hit = ((f != w0) & (r != w0)).sum(); fa = ((f != w0) & (r == w0)).sum(); c = (r != w0).sum()
        return round(float(hit / (c + fa)), 3)

    for k, t in refs.items():
        r = np.frombuffer(gzip.decompress((FIX / f"ref_{k}h.f32.gz").read_bytes()), np.float32).astype(np.float64)
        ref.append(np.where(r > WET, np.clip(np.round(r * 100), 0, 65535), 0))
        a, b = r > WET, np.asarray(fc.at(t)["h"]).ravel() > WET
        csi[k] = round(float((a & b).sum() / (a | b).sum()), 3)
        csi_change[k], csi_persist[k] = change(b, a), change(wD, a)
    save("ref.u16", ref, "<u2")

    z = dom.z.astype(np.float64).ravel(); z0 = float(np.floor(z.min()))
    save("z.u16", [np.round((z - z0) * 100)], "<u2")
    o = fc.o
    save("lab.u16", [o["lab"]], "<u2")
    save("prob.u8", [np.round(np.asarray(P) * 255) for P in o["P"]], "u1")   # lead x segment x option

    off = np.asarray(emu.meta["offsets"], float)
    names = [f"trend ×{x - 100:g}" if x >= 50 else (f"{x:+g} m" if x else "no change") for x in off]
    decided = np.zeros(len(o["P"][0]), bool); decided[np.asarray(o["P"][0]).max(1) < 1] = True
    meta = dict(name=e["name"], gauge=e["gauge"], W=W, H=H, dx=e["dx"], z0=z0, tl=[round(t, 4) for t in tl],
                handoff=round(t_hand, 4), refs={k: round(t, 4) for k, t in refs.items()}, csi=csi, csi_change=csi_change,
                csi_persist=csi_persist,
                leads=fc.leads, options=names, nseg=int(len(o["P"][0])), decided=int(decided.sum()),
                cfg=emu.meta["cfg"], wet=WET)
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    kb = sum(p.stat().st_size for p in OUT.iterdir()) / 1024
    print(f"{len(tl)} frames, {meta['nseg']} segments ({meta['decided']} with a decision), CSI {csi}, change CSI {csi_change} (persistence {csi_persist}), {kb:.0f} KB")


if __name__ == "__main__":
    main()
