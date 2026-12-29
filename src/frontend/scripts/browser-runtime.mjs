import { copyFile, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

// The inference engine is requested by the browser only when the visitor
// asks to recalculate a trajectory. It is served from the same Pages site.
const root = fileURLToPath(new URL('../', import.meta.url));
const source = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dest = join(root, 'dist', 'experiments', 'pick', 'runtime');
await mkdir(dest, { recursive: true });
for (const name of ['ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  await copyFile(join(source, name), join(dest, name));
}
