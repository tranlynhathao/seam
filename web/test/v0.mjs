// Panorama stitcher, web version.
// Checks the WebAssembly V0 against panoramas the native V0 wrote.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - None.

//   node web/test/v0.mjs <reference_dir> [small|medium|large ...]
//
// <reference_dir> holds <size><a><b>.png from the native program, e.g.
//   build/stitch test-images/small/img5.jpg test-images/small/img6.jpg ref/small56.png --version 0
// Exits with 1 if any panorama differs by a byte.

import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { Stitch, compileStitch, STAGES } from "../src/wasm.js";

const root = new URL("../../", import.meta.url);
const [refDir, ...sizeArgs] = process.argv.slice(2);
if (!refDir) {
  console.error("usage: node web/test/v0.mjs <reference_dir> [small|medium|large ...]");
  process.exit(1);
}
const sizes = sizeArgs.length ? sizeArgs : ["small", "medium", "large"];

const stitch = await Stitch.create(await compileStitch(await readFile(new URL("web/dist/stitch.wasm", root))));
const load = async (path) => stitch.decode(await readFile(new URL(path, root)));

let ok = true;
for (const size of sizes) {
  for (const pair of [1, 3, 5]) {
    const name = `${size}${pair}${pair + 1}`;
    const a = await load(`test-images/${size}/img${pair}.jpg`);
    const b = await load(`test-images/${size}/img${pair + 1}.jpg`);
    stitch.runV0(a, b); // warm-up
    const run = stitch.runV0(a, b);
    const stages = STAGES.map((s, i) => `${s} ${run.ms[i].toFixed(1)}`).join(", ");
    let verdict = "no reference";
    const refPath = `${refDir}/${name}.png`;
    if (existsSync(refPath) && run.panorama) {
      const ref = stitch.decode(await readFile(refPath));
      const { width, height, rgb } = run.panorama;
      if (ref.width !== width || ref.height !== height) {
        verdict = `MISMATCH, ${width}x${height} instead of ${ref.width}x${ref.height}`;
        ok = false;
      } else {
        const got = stitch.u8(rgb, width * height * 3);
        const want = stitch.u8(ref.rgb, width * height * 3);
        let differing = 0;
        let largest = 0;
        for (let i = 0; i < got.length; ++i) {
          const d = Math.abs(got[i] - want[i]);
          if (d) ++differing;
          if (d > largest) largest = d;
        }
        verdict = `${differing === 0 ? "OK" : "MISMATCH"}, ${differing} of ${got.length} bytes differ, largest ${largest}`;
        ok &&= differing === 0;
      }
      stitch.free(ref.rgb);
    }
    const p = run.panorama;
    console.log(
      `${name}: ${p ? `${p.width}x${p.height} ${run.projection}` : "no panorama"}, ${run.total.toFixed(1)} ms (${stages}); vs native: ${verdict}`,
    );
    stitch.releaseV0();
    stitch.free(a.rgb);
    stitch.free(b.rgb);
  }
}
process.exit(ok ? 0 : 1);
