// Panorama stitcher, web version.
// Checks the WebGPU versions (the ports of V1 to V4, and V5) against V0
// (WebAssembly), stage by stage, in Node.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - Dawn's Node.js bindings, https://www.npmjs.com/package/webgpu

//   node web/test/gpu.mjs [small|medium|large ...] [--runs N] [--pair 1|3|5] [--images A B]
//                         [--versions v1,v2,v3,v4,v5]
//
// For each pair and version: V0's and the version's keypoints (with scores),
// descriptors, matches, homography and panorama, which must all be equal byte
// for byte; for V5 also the correspondences and every RANSAC hypothesis (its
// homography and inliers). Exits with 1 if any differs.

import { readFile } from "node:fs/promises";
import { create, globals } from "webgpu";
import { Stitch, compileStitch, STAGES } from "../src/wasm.js";
import { GpuStitcher } from "../src/pipeline.js";
import { V5 } from "../src/shaders.js";
import { CudaPorts } from "../src/gpu-versions.js";

Object.assign(globalThis, globals);

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const k = args.indexOf(name);
  if (k < 0) return fallback;
  const v = args[k + 1];
  args.splice(k, 2);
  return v;
};
const runs = Number(option("--runs", "1"));
const onlyPair = option("--pair", null);
const versions = option("--versions", "v1,v2,v3,v4,v5").split(",");
let imagesOption = null;
{
  const k = args.indexOf("--images");
  if (k >= 0) imagesOption = args.splice(k, 3).slice(1);
}
const sizes = args.length ? args : ["small", "medium", "large"];

const root = new URL("../../", import.meta.url);
const stitch = await Stitch.create(await compileStitch(await readFile(new URL("web/dist/stitch.wasm", root))));

const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
if (!adapter) throw new Error("no WebGPU adapter");
const info = adapter.info ?? {};
const features = ["timestamp-query"].filter((f) => adapter.features.has(f));
const device = await adapter.requestDevice({
  requiredFeatures: features,
  requiredLimits: {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
  },
});
device.addEventListener?.("uncapturederror", (e) => console.error("WebGPU error:", e.error.message));
console.log(`adapter: ${info.vendor} ${info.architecture} ${info.description ?? ""}; features: ${features.join(", ") || "none"}`);

const gpuStitcher = await GpuStitcher.create(device, stitch);
const ports = await CudaPorts.create(device, stitch);

const bytesEqual = (p, q) => p.length === q.length && p.every((v, i) => v === q[i]);
const mismatchAt = (p, q, size) => {
  for (let i = 0; i < Math.min(p.length, q.length); ++i) if (p[i] !== q[i]) return Math.floor(i / size);
  return Math.min(p.length, q.length) / size;
};

// Keypoints as x, y, level, score: the struct has 4 bytes of padding before
// score, whose contents are unspecified.
const keypointFields = (list) => {
  const size = stitch.params.keypointSize;
  const view = new DataView(list.bytes.buffer, list.bytes.byteOffset, list.bytes.byteLength);
  const out = [];
  for (let i = 0; i < list.len; ++i)
    out.push(`${view.getInt32(i * size, true)},${view.getInt32(i * size + 4, true)},${view.getInt32(i * size + 8, true)},${view.getBigInt64(i * size + 16, true)}`);
  return out;
};

const bitsToFloat = (bits) => new Float32Array(new Uint32Array([bits]).buffer)[0];
const levelScale = stitch.params.levelScaleBits.map(bitsToFloat);

// V0's correspondences, computed here from V0's keypoints and matches with
// base_position's float operations (each rounded with Math.fround, which gives
// the float result exactly for +, -, *).
const v0Correspondences = () => {
  const f = Math.fround;
  const lists = [0, 1].map((i) => stitch.keypoints("v0", i));
  const pos = (list, k) => {
    const view = new DataView(list.bytes.buffer, list.bytes.byteOffset, list.bytes.byteLength);
    const o = k * stitch.params.keypointSize;
    const s = levelScale[view.getInt32(o + 8, true)];
    return [view.getInt32(o, true), view.getInt32(o + 4, true)].map((v) => f(f(f(v + 0.5) * s) - 0.5));
  };
  const m = stitch.matches("v0");
  const view = new DataView(m.bytes.buffer, m.bytes.byteOffset, m.bytes.byteLength);
  const out = new Float32Array(m.len * 4);
  for (let i = 0; i < m.len; ++i) out.set([...pos(lists[0], view.getUint32(i * 12, true)), ...pos(lists[1], view.getUint32(i * 12 + 4, true))], i * 4);
  return out;
};

// V5's correspondences and RANSAC hypotheses against V0's: a check string, or
// null when all equal. Floats are compared by value (0 and -0 are equal).
const checkRansac = (diag) => {
  const { result, hypotheses } = diag;
  const want = v0Correspondences();
  const n = result[V5.R_COUNT];
  const got = new Float32Array(result.buffer, result.byteOffset + stitch.params.resultHeader * 4, n * 4);
  if (n * 4 !== want.length) return `correspondences DIFFER (${n} vs ${want.length / 4})`;
  for (let i = 0; i < want.length; ++i) if (got[i] !== want[i]) return `correspondences DIFFER (first at ${Math.floor(i / 4)})`;
  const expect = stitch.testHypotheses(result);
  const W = V5.HYPOTHESIS_WORDS;
  let differ = 0;
  let first = -1;
  for (let k = 0; k < expect.length / W; ++k) {
    const e = expect.subarray(k * W, k * W + W);
    const g = hypotheses.subarray(k * W, k * W + W);
    const ef = new Float32Array(e.slice(1, 10).buffer);
    const gf = new Float32Array(g.slice(1, 10).buffer);
    const same = e[0] === g[0] && e[10] === g[10] && ef.every((v, j) => v === gf[j]);
    if (!same) {
      differ += 1;
      if (first < 0) first = k;
    }
  }
  if (differ) {
    const e = expect.subarray(first * W, first * W + W);
    const g = hypotheses.subarray(first * W, first * W + W);
    return `hypotheses DIFFER: ${differ} of ${expect.length / W}, first ${first} (valid ${g[0]} vs ${e[0]}, inliers ${g[10]} vs ${e[10]})`;
  }
  return null;
};

const load = async (path) => {
  const img = stitch.decode(await readFile(path instanceof URL ? path : new URL(path, root)));
  return { ...img, rgba: stitch.toRgba(img) };
};

const pairs = [];
if (imagesOption) {
  pairs.push({ name: "custom", a: imagesOption[0], b: imagesOption[1] });
} else {
  for (const size of sizes)
    for (const pair of onlyPair ? [Number(onlyPair)] : [1, 3, 5])
      pairs.push({ name: `${size}${pair}${pair + 1}`, a: `test-images/${size}/img${pair}.jpg`, b: `test-images/${size}/img${pair + 1}.jpg` });
}

let ok = true;
for (const { name, a: pathA, b: pathB } of pairs) {
  const a = await load(pathA);
  const b = await load(pathB);
  // V0 as often as the others, its best run reported; each run replaces the last.
  let v0 = null;
  const v0Totals = [];
  for (let r = 0; r < Math.max(1, runs); ++r) {
    v0 = stitch.runV0(a, b);
    v0Totals.push(v0.total);
  }
  console.log(
    `${name}: V0 (wasm) ${Math.min(...v0Totals).toFixed(1)} ms best of ${v0Totals.length} (${v0Totals.map((t) => t.toFixed(0)).join(", ")}); last run [${STAGES.map((s, i) => `${s} ${v0.ms[i].toFixed(1)}`).join(", ")}]`,
  );

  for (const version of versions) {
    const inputs = version === "v5" ? [gpuStitcher.placeInput(a), gpuStitcher.placeInput(b)] : [ports.placeInput(version, a), ports.placeInput(version, b)];
    let g = null;
    const totals = [];
    for (let r = 0; r < Math.max(1, runs); ++r) {
      g?.panorama?.release?.();
      g = version === "v5" ? await gpuStitcher.run(inputs[0], inputs[1]) : await ports.run(version, inputs[0], inputs[1], { descriptors: true });
      totals.push(g.total);
    }

    const checks = [];
    let same = true;
    if (version === "v5") {
      const diag = await gpuStitcher.readDiagnostics({ hypotheses: true });
      g.descriptors = diag.descriptors;
      const r = checkRansac(diag);
      if (r) {
        same = false;
        checks.push(r);
      } else {
        checks.push(`correspondences =, ${diag.result[V5.R_COUNT] >= 4 ? stitch.params.ransacIterations : 0} hypotheses =`);
      }
    }
    for (let i = 0; i < 2; ++i) {
      const want = keypointFields(stitch.keypoints("v0", i));
      const got = keypointFields(stitch.keypoints("gpu", i));
      const sameK = bytesEqual(want, got);
      same &&= sameK;
      checks.push(sameK ? `kp${i} ${got.length} =` : `kp${i} DIFFER (${got.length} vs ${want.length}, first at ${mismatchAt(got, want, 1)})`);
      const wantD = stitch.descriptors("v0", i);
      const sameD = bytesEqual(wantD.bytes, g.descriptors[i]);
      same &&= sameD;
      checks.push(sameD ? `desc${i} =` : `desc${i} DIFFER (first at ${mismatchAt(g.descriptors[i], wantD.bytes, stitch.params.descriptorWords * 4)})`);
    }
    const mv0 = stitch.matches("v0");
    const mg = stitch.matches("gpu");
    const sameM = bytesEqual(mv0.bytes, mg.bytes);
    same &&= sameM;
    checks.push(sameM ? `matches ${mg.len} =` : `matches DIFFER (${mg.len} vs ${mv0.len})`);
    const hv0 = stitch.homography("v0");
    const hg = stitch.homography("gpu");
    const sameH = hv0.inliers === hg.inliers && JSON.stringify(hv0.h) === JSON.stringify(hg.h);
    same &&= sameH;
    checks.push(sameH ? `H (${hg.inliers} inliers) =` : `H DIFFER`);

    let pano = "no panorama";
    if (g.panorama && v0.panorama) {
      const { width, height, rgba } = g.panorama;
      if (width !== v0.panorama.width || height !== v0.panorama.height) {
        pano = `SIZE DIFFERS ${width}x${height} vs ${v0.panorama.width}x${v0.panorama.height}`;
        same = false;
      } else {
        const d = stitch.compare(rgba, v0.panorama.rgb, width * height);
        pano = `${width}x${height} ${g.projection}: ${d.bytes === 0 ? "identical" : `${d.bytes} bytes in ${d.pixels} px DIFFER, largest ${d.largest}`}`;
        same &&= d.bytes === 0;
      }
    } else if (g.panorama || v0.panorama) {
      pano = "PANORAMA ONLY IN ONE VERSION";
      same = false;
    }
    g.panorama?.release?.();
    for (const img of inputs) (version === "v5" ? gpuStitcher : ports).releaseInput(img);
    ok &&= same;

    const best = Math.min(...totals);
    const c = g.counters;
    const did = c ? `; ${c.launches} launches, ${c.waits} waits, ${c.allocations} buffers created` : "";
    console.log(`  ${version.toUpperCase()} ${same ? "OK" : "MISMATCH"} ${best.toFixed(1)} ms best of ${totals.length} (${totals.map((t) => t.toFixed(0)).join(", ")})${did}`);
    if (!same) console.log(`    ${checks.join(", ")}; panorama ${pano}`);
  }
  stitch.releaseV0();
  stitch.free(a.rgb);
  stitch.free(b.rgb);
}
ports.destroy();
gpuStitcher.destroy();
// Dawn's instance must outlive the device: a suspended module keeps only the
// variables it reads later, so it is read here.
if (gpu) device.destroy();
process.exit(ok ? 0 : 1);
