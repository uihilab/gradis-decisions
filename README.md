<div align="center">

# gradis-decisions

**Flood forecasts that start from a physics-based simulation.**

A flood emulator that takes over from a 2D shallow-water simulation. Physics builds candidate water surfaces from
the simulated state, and small networks choose among them. One set of networks forecasts depth, velocity, and
calibrated flood probability up to 48 hours ahead, at locations it was never trained on, in seconds on a CPU.
Available in Python and in the browser.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](python)
[![Node.js](https://img.shields.io/badge/node-22%2B-339933.svg)](js)
[![Browser](https://img.shields.io/badge/browser-WebAssembly%20%2B%20Web%20Workers-orange.svg)](js)
[![Live demo](https://img.shields.io/badge/demo-GRADIS%20Decisions-4f46e5.svg)](https://hydroinformatics.tulane.edu/lab/gradis-decisions/)

[Live demo](https://hydroinformatics.tulane.edu/lab/gradis-decisions/) ·
[Interactive example](https://uihilab.github.io/gradis-decisions/) ·
[Install](#installation) ·
[Quick start](#quick-start) ·
[How it works](#how-it-works) ·
[Citation](#citation)

![GRADIS simulates the flood, hands off, and gradis-decisions forecasts to 48 h](docs/how_it_works.gif)

</div>

## What it does

The library forecasts the flood at six lead times (1, 3, 6,
12, 24, and 48 h) from what the simulation already knows:

- **the simulated state** at the issue time and at the hand-off, and the depth 1 and 2 hours before;
- **the trend** of every cell between the two;
- **the history the solver recorded** since the start of the run (domain volume, gauge depths, outlet discharge);
- **the inflow forecast** up to the last lead.

From the simulated state, deterministic hydraulics builds 21 candidate water surfaces for every floodplain segment:
15 level changes from −4 to +4 m and 6 continuations of each cell's own trend. Small networks choose among them for
each segment and lead, and pick a factor that scales the simulated velocities. The physics therefore enters twice:
it supplies the state the forecast starts from, and it constrains every forecast map to a water surface on the
terrain. In GRADIS the forecast is written back into the solver, so the simulation can resume from any lead.

The goal is fast flood forecasting that stays tied to the simulation it starts from.

## Highlights

Measured against GRADIS on 23 held-out flood events, with the observed inflow as the forecast:

- **New locations.** One set of networks serves every domain, with no retraining. At the 9 held-out locations absent
  from training, it caught 0.42 to 0.47 of the change in flooded area from 3 to 48 h, 59 to 70 % of the best of its
  candidate surfaces.
- **Better than persistence.** It caught more of the change in flooded area than holding the simulated state in all
  23 events at 6 h and at 48 h (22 of 23 at 1 h). At 48 h it halved the depth error (0.18 m against 0.35 m).
- **Valid maps by construction.** Every forecast is a water surface on the solver's terrain, so depths are never
  negative and follow the ground.
- **Calibrated flood probability.** Each choice carries a probability, so P(wet) needs no ensemble. Calibrated on the
  training events, the probabilities on the held-out events had an expected calibration error of 0.023 to 0.064
  across leads.
- **Fast and small.** 57,623 parameters. All six leads in about 6 s on a laptop CPU. Counting the simulation before
  the hand-off, a forecast to 6 h was 11× faster than the solver, and to 24 h 34× faster.
- **Same results in Python and the browser.** Both run the code that built the training data.

Try it in **[GRADIS Decisions](https://hydroinformatics.tulane.edu/lab/gradis-decisions/)**: 63 reference floods
at 48 US gauges, running GRADIS and the emulator in your browser (needs WebGPU: a recent Chrome or Edge).

## Installation

**Python**

```bash
pip install "gradis-decisions @ git+https://github.com/uihilab/gradis-decisions#subdirectory=python"
```

Requires Python 3.10+, NumPy, SciPy, and ONNX Runtime. The trained networks for every hand-off time ship with the package.

**JavaScript (browser)**

```bash
git clone https://github.com/uihilab/gradis-decisions.git
cd gradis-decisions/js
npm install
node scripts/assemble.mjs
```

Requires Node.js 22+ to assemble. Then serve the `js/` folder from any static web server; the package runs in any
current browser with WebAssembly and Web Workers (WebGPU is needed only by GRADIS itself).

## Quick start

**Python**

```python
from gradis_decisions import Emulator, Domain, State

emu = Emulator(handoff=30)            # minutes of solver past the issue time
domain = Domain(z, dx, inflow_cells, key="my-reach")

fc = emu.forecast(
    domain,
    issue=State(t0, h0, u0, v0),      # solver state at the issue time
    before=(h_1h, h_2h),              # depth 1 h and 2 h before the issue time
    handoff=State(ta, ha, ua, va),    # solver state at the hand-off
    record=record,                    # series the solver recorded (see Inputs)
    event=event,                      # inflow hydrographs and river traits (see Inputs)
)

f = fc.at(6.0)                        # 6 h after the issue time
f["h"], f["u"], f["v"], f["pw"]       # depth, velocity, P(wet): flat arrays of H x W cells
```

**JavaScript**

```js
import { Emulator } from './gradis-decisions/js/src/index.js';

const emu = await Emulator.load({ handoff: 30 });
const fc = await emu.forecast({ domain, issue, before, handoff, record, event });
const { h, u, v, pw } = fc.at(6);     // Float32Array each
```

`fc.at(t)` accepts any time in hours up to the last lead. Call `emu.prepare(domain)` ahead of time to build the
domain's segments while the solver is still running.

## Architecture

![The hand-off and the emulator](docs/architecture.jpg)

1. **Hand-off (a).** The solver runs to the issue time and a short way past it, then hands off its state.
2. **Options from physics (b).** The floodplain is split into segments from the terrain. Each segment gets 21
   candidate water surfaces per lead: 15 level changes and 6 trend continuations.
3. **Decision (c).** An LSTM encodes the hydrograph and the domain's history. An MLP scores the 21 options of every
   segment and lead, and a bidirectional LSTM makes the six leads (1 to 48 h) consistent. One temperature per lead
   calibrates the probabilities.
4. **Forecast (d).** The chosen options give depth, a velocity network scales the hand-off velocities, and the option
   probabilities give P(wet).

The text and frontier models shown in red were compared in the paper. They added little, and the released emulator
uses the MLP.

## Results

Scored against GRADIS on 23 held-out flood events, 9 of them at locations never seen in training:

| Lead time | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|
| Change CSI, emulator | **0.654** | **0.487** | **0.465** | **0.477** | **0.486** | **0.499** |
| Change CSI, persistence | 0.513 | 0.179 | 0.098 | 0.057 | 0.043 | 0.031 |
| Depth RMSE (m), emulator | **0.019** | **0.052** | **0.078** | **0.118** | **0.142** | **0.181** |
| Depth RMSE (m), persistence | 0.023 | 0.079 | 0.129 | 0.200 | 0.252 | 0.346 |

Change CSI scores only the cells that flood or dry after the issue time (0 = no change caught, 1 = perfect).
Persistence holds the solver's state at the hand-off.

![Accuracy against lead time](docs/results_lead.png)

On a laptop with a 720,650-cell domain, one forecast of all six leads took 6.1 s, after 31 s of one-time preparation.
Counting the GRADIS run before the hand-off, a 6 h forecast was 11× faster than running GRADIS to 6 h, and a 24 h
forecast 34× faster.

## Using it in GRADIS

| Hand-off from GRADIS | Forecast at +12 h with the uncertain area |
|---|---|
| ![Hand-off](docs/app_handoff.jpg) | ![Forecast](docs/app_forecast.jpg) |

## Inputs

Times are in seconds from the start of the solver run. Grids are H x W, row-major, on square cells of `dx` metres.
The hand-off can come 5, 10, 15, 20, 25, or 30 min after the issue time; `handoff` picks the networks trained for
it. The 30 min networks use the final recipe of the paper (21 candidates, built from the hand-off state). The others
use the earlier one (15 level candidates, built from the issue-time state).

| Input | Description |
|---|---|
| `z` | Terrain elevation (m) |
| `inflow_cells` | Flat indices of the cells where the main inflow enters |
| `issue`, `handoff` | Depth `h` (m) and velocity `u`, `v` (m/s) at the issue time and at the hand-off |
| `before` | Depth 1 h and 2 h before the issue time |
| `event` | Inflow hydrographs up to the last lead, end time, gauge ids, and river traits |
| `record` | Series the solver recorded up to the hand-off: domain volume, gauge depths, outlet discharge |

<details>
<summary><code>event</code> and <code>record</code> formats</summary>

```js
event = {
  inflows: [{ role: "inflow", series: [{ t_sec, q_cms }] }],   // main inflow role starts with "inflow"
  t_end,                                                       // end of the event (s)
  gauge, up,                                                   // gauge in the domain, upstream gauge (or null)
  traits: { drain_km2, up_drain_km2, reach_km, n_inflows, cells }
}
record = {
  v0, volume: [{ t, v }],                                      // water volume in the domain (m³)
  series: { [gaugeId]: [{ t, h, wse }] },                      // depth and water-surface elevation at gauges
  flux: { outlet: [{ t, q }] }                                 // outlet discharge (m³/s)
}
```

</details>

## Browser notes

- Inputs are computed by the same Python code as the Python package, running in [Pyodide](https://pyodide.org)
  (loaded from its CDN). The networks run in ONNX Runtime Web on the CPU.
- Cross-origin isolated pages (`Cross-Origin-Opener-Policy: same-origin`,
  `Cross-Origin-Embedder-Policy: credentialless`) use up to 4 threads; other pages use 1.
- All paths resolve from the package's own URL, so it works from a sub-folder of any static server.

## Limitations

- Trained and tested on GRADIS only. Other solvers can use it, but accuracy with them is untested.
- Inflow-driven river floods only: no rainfall on the domain, infiltration, or tides.
- Domains of 0.16 to 1.11 million cells at 5 to 14 m resolution.
- Evaluated with the observed inflow as the forecast; real inflow forecast errors will lower accuracy.
- Channels that fill later from outside their own segment can be missed.

## Testing

```bash
python -m pytest python/tests -q
```

Checks that Python reproduces the browser's maps for one GRADIS hand-off (depth within 1e-5 m, P(wet) within 1e-6).
The hand-off is included in `python/tests/fixture/` (Black River below Annapolis, MO; 8.5 MB). For the browser
version, serve the repository root and open `js/test/parity.html`.

## Project structure

```
python/gradis_decisions/
├── core/                  segments, options, and features (the code that built the training data)
├── inputs.py              network inputs from a solver state (also runs in the browser)
├── emulator.py            networks, calibration, and forecast decoding
└── models/emulator_<N>min/ trained networks (ONNX) and metadata for a hand-off N = 5 to 30 min after the issue time
python/tests/              parity test and one GRADIS hand-off (fixture/)
js/
├── src/                   index.js, worker.js, field.js
├── scripts/assemble.mjs   copies the Python code, ONNX Runtime Web, and networks into js/
└── test/parity.html
```

## Citation

If you use gradis-decisions, please cite:

```
Erazo Ramirez, C., & Demir, I. (2026). Evaluation of Physics-Constrained Decision Models for Rapid Flood Inundation Forecasting Across River Systems. EarthArxiv Preprint: https://doi.org/10.31223/X5HZ60.
```

See also [`CITATION.cff`](CITATION.cff).

## License

[Apache-2.0](LICENSE) for the code and trained networks. Third-party notices are in [`NOTICE`](NOTICE). GRADIS and
its solvers are separate software under their own license and are not included.

Developed at the [Hydroinformatics Lab](https://hydroinformatics.tulane.edu/), Tulane University.
