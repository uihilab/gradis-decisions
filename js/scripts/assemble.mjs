// Assemble the JavaScript package's copies (run before packing or serving): the Python package (src/py/, with
// files.json, read by the worker through Pyodide), ONNX Runtime Web's wasm build (src/ort/, written as .js so any web
// server sends it as JavaScript), and the emulator's networks (models/, from the Python package, which holds the only
// copy in the repository).
//   cd js && npm install && node scripts/assemble.mjs        (ORT_DIR=<onnxruntime-web folder> to use another copy)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const JS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), LIB = path.resolve(JS, '..');
const PY = path.join(LIB, 'python', 'gradis_decisions');
const walk = d => fs.readdirSync(d, { withFileTypes: true }).flatMap(e => e.isDirectory() ? (e.name === '__pycache__' || e.name === 'models' ? [] : walk(path.join(d, e.name))) : [path.join(d, e.name)]);

fs.rmSync(path.join(JS, 'src', 'py'), { recursive: true, force: true });
const files = walk(PY).filter(f => f.endsWith('.py') && !f.endsWith('emulator.py')).map(f => path.relative(path.dirname(PY), f).split(path.sep).join('/'));
for (const f of files) { const out = path.join(JS, 'src', 'py', f); fs.mkdirSync(path.dirname(out), { recursive: true }); fs.copyFileSync(path.join(path.dirname(PY), f), out); }
// in the browser only inputs.py runs; the package's __init__ imports the Python emulator (ONNX Runtime for Python)
fs.writeFileSync(path.join(JS, 'src', 'py', 'gradis_decisions', '__init__.py'), '"""gradis-decisions in the browser: inputs only (the networks run in ONNX Runtime Web)."""\n');
fs.writeFileSync(path.join(JS, 'src', 'py', 'files.json'), JSON.stringify(files));

// onnxruntime-web from the nearest node_modules (this package's, else the folders above it)
let ORTDIR = JS; if (!process.env.ORT_DIR) while (!fs.existsSync(path.join(ORTDIR, 'node_modules', 'onnxruntime-web')) && path.dirname(ORTDIR) !== ORTDIR) ORTDIR = path.dirname(ORTDIR);
ORTDIR = process.env.ORT_DIR ?? path.join(ORTDIR, 'node_modules', 'onnxruntime-web');
const dist = path.join(ORTDIR, 'dist'), ortVersion = JSON.parse(fs.readFileSync(path.join(ORTDIR, 'package.json'), 'utf8')).version;
fs.mkdirSync(path.join(JS, 'src', 'ort'), { recursive: true });
// the loader twice: .mjs for several threads (cross-origin isolated pages), .js for one thread (any server); see worker.js
for (const [a, b] of [['ort.wasm.min.mjs', 'ort.wasm.min.js'], ['ort.wasm.min.mjs', 'ort.wasm.min.mjs'], ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.js'],
                      ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.mjs'], ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.wasm']])
  fs.copyFileSync(path.join(dist, a), path.join(JS, 'src', 'ort', b));

fs.rmSync(path.join(JS, 'models'), { recursive: true, force: true });
fs.cpSync(path.join(PY, 'models'), path.join(JS, 'models'), { recursive: true });
console.log(`assembled: ${files.length} Python files, ONNX Runtime Web ${ortVersion}, models`);
