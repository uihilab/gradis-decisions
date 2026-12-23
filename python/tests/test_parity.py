"""Python and browser give the same forecast: one GRADIS hand-off (Black River below Annapolis, MO; issue time
1 h), decoded by this package and by the JavaScript package inside GRADIS.

The fixture holds the message GRADIS sent to the JavaScript worker (event.json and the *.f32.gz state arrays) and the
depth and P(wet) maps GRADIS's panel decoded at 1, 3, 6, and 12 h (panel_lead_<L>h_{hf,pw}.f32).
The fixture ships in tests/fixture/; GRADIS_DECISIONS_FIXTURE=<folder> points the test at another hand-off.
    python -m pytest tests/test_parity.py -q     (or: python tests/test_parity.py)
"""
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from gradis_decisions import Domain, Emulator, State

FIX = Path(os.environ.get("GRADIS_DECISIONS_FIXTURE", Path(__file__).parent / "fixture" / "mo20241105_07061600"))


def load():
    e = json.loads((FIX / "event.json").read_text())
    a = lambda n, t=np.float32: np.frombuffer(gzip.decompress((FIX / f"{n}.gz").read_bytes()), t)
    sh = (e["H"], e["W"])
    dom = Domain(a("z.f32").reshape(sh), e["dx"], a("idx.i32", np.int32), key=e["event"])
    issue = State(e["t0"], *(a(f"s0_{k}.f32").reshape(sh) for k in "huv"))
    hand = State(e["ta"], *(a(f"sa_{k}.f32").reshape(sh) for k in "huv"))
    before = (a("s1_h.f32").reshape(sh), a("s2_h.f32").reshape(sh))
    return dom, issue, before, hand, json.loads(e["rec"]), json.loads(e["site"])


@pytest.mark.skipif(not (FIX / "event.json").exists(), reason="no fixture (set GRADIS_DECISIONS_FIXTURE)")
def test_same_as_browser():
    dom, issue, before, hand, rec, ev = load()
    fc = Emulator().forecast(dom, issue, before, hand, rec, ev)
    for L in (1, 3, 6, 12):
        f = fc.at(float(L))
        hb = np.fromfile(FIX / f"panel_lead_{L}h_hf.f32", np.float32)
        pb = np.fromfile(FIX / f"panel_lead_{L}h_pw.f32", np.float32)
        wet = ((f["h"] > 0.05) != (hb > 0.05)).sum()
        print(f"{L:>2} h: max |depth diff| {np.abs(f['h'] - hb).max():.2e} m, max |P(wet) diff| {np.abs(f['pw'] - pb).max():.2e}, "
              f"cells wet in one only {wet} of {(hb > 0.05).sum()} wet")
        assert np.abs(f["pw"] - pb).max() < 1e-3
        assert wet <= 1e-4 * hb.size


if __name__ == "__main__":
    test_same_as_browser()
