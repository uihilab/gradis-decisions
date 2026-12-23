# gradis-decisions (JavaScript)

A flood emulator that takes over from a two-dimensional shallow-water simulation, in the browser. Physics builds
candidate water surfaces from the simulated state, and small networks choose among them. One set of networks
forecasts depth, velocity, and a calibrated probability that each cell is wet, at any time up to 48 h, at locations
it was never trained on.

```js
import { Emulator } from 'gradis-decisions';

const emu = await Emulator.load({ handoff: 30 });   // 5 to 30 min; a Web Worker with Pyodide and ONNX Runtime Web
const fc = await emu.forecast({ domain, issue, before, handoff, record, event });
const f = fc.at(6);                     // {h, u, v, pw}: a Float32Array each
```

From a checkout, run `npm install` and `node scripts/assemble.mjs` in this folder first (Node.js 22+). The package
runs in any current browser with WebAssembly and Web Workers; it does not need WebGPU.

Inputs, results, limits, and the Python package: https://github.com/uihilab/gradis-decisions

Apache License 2.0.
