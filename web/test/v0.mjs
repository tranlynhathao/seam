// Panorama stitcher, web version.
// Checks the WebAssembly V0 against panoramas the native V0 wrote, and its
// rectangling (src/rectangle.cpp) against the native one.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - None.

//   node web/test/v0.mjs <reference_dir> [small|medium|large ...]
//
// <reference_dir> holds <size><a><b>.png from the native program, e.g.
//   build/stitch test-images/small/img5.jpg test-images/small/img6.jpg ref/small56.png --version 0
// and <size><a><b>-fill.png from the same with --rectangle (web/test/references.sh).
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

// How two RGB images differ: "OK" or "MISMATCH" with the count and the largest difference.
function compare(got, want) {
  if (got.width !== want.width || got.height !== want.height) return { same: false, text: `MISMATCH, ${got.width}x${got.height} instead of ${want.width}x${want.height}` };
  let differing = 0;
  let largest = 0;
  for (let i = 0; i < got.rgb.length; ++i) {
    const d = Math.abs(got.rgb[i] - want.rgb[i]);
    if (d) ++differing;
    if (d > largest) largest = d;
  }
  return { same: differing === 0, text: `${differing === 0 ? "OK" : "MISMATCH"}, ${differing} of ${got.rgb.length} bytes differ, largest ${largest}` };
}

// A reference PNG as { width, height, rgb } with its bytes copied out.
async function reference(path) {
  const ref = stitch.decode(await readFile(path));
  const rgb = stitch.u8(ref.rgb, ref.width * ref.height * 3).slice();
  stitch.free(ref.rgb);
  return { width: ref.width, height: ref.height, rgb };
}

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
    let fillVerdict = "";
    const refPath = `${refDir}/${name}.png`;
    if (existsSync(refPath) && run.panorama) {
      const { width, height, rgb } = run.panorama;
      const got = { width, height, rgb: stitch.u8(rgb, width * height * 3).slice() };
      const r = compare(got, await reference(refPath));
      verdict = r.text;
      ok &&= r.same;
      const fillPath = `${refDir}/${name}-fill.png`;
      if (existsSync(fillPath)) {
        const t0 = performance.now();
        const fill = stitch.rectangle(got.rgb, width, height);
        const ms = performance.now() - t0;
        const f = fill ? compare(fill, await reference(fillPath)) : { same: false, text: "MISMATCH, no rectangle" };
        fillVerdict = `; fill ${fill ? `${fill.width}x${fill.height}` : "none"} in ${ms.toFixed(1)} ms vs native: ${f.text}`;
        ok &&= f.same;
      }
    }
    const p = run.panorama;
    console.log(
      `${name}: ${p ? `${p.width}x${p.height} ${run.projection}` : "no panorama"}, ${run.total.toFixed(1)} ms (${stages}); vs native: ${verdict}${fillVerdict}`,
    );
    stitch.releaseV0();
    stitch.free(a.rgb);
    stitch.free(b.rgb);
  }
}
process.exit(ok ? 0 : 1);
