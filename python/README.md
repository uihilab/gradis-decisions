# gradis-decisions (Python)

A flood emulator that takes over from a two-dimensional shallow-water simulation. Physics builds candidate water
surfaces from the simulated state, and small networks choose among them. One set of networks forecasts depth,
velocity, and a calibrated probability that each cell is wet, at any time up to 48 h, at locations it was never
trained on.

```python
from gradis_decisions import Emulator, Domain, State

emu = Emulator(handoff=30)    # networks for a 5, 10, 15, 20, 25, or 30 min hand-off
fc = emu.forecast(Domain(z, dx, inflow_cells), issue=State(t0, h0, u0, v0), before=(h_1h, h_2h),
                  handoff=State(ta, ha, ua, va), record=record, event=event)
f = fc.at(6.0)          # f["h"], f["u"], f["v"], f["pw"]
```

Requires Python 3.10+.

Inputs, results, limits, and the JavaScript package: https://github.com/uihilab/gradis-decisions

Apache License 2.0.
