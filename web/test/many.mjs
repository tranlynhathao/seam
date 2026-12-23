// Panorama stitcher, web version.
// Checks the stitching of more than two images: the WebAssembly V0 against the
// native V0, and V5 (WebGPU) against V0, in Node.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - Dawn's Node.js bindings, https://www.npmjs.com/package/webgpu

//   node web/test/many.mjs <sets_dir> [set ...] [--runs N] [--no-gpu]
//
// <sets_dir> is what web/test/views.sh wrote: <set>/1.png, 2.png, ... (or
// .jpg) and <set>.png, the native V0's panorama. For each set: the WebAssembly V0's
// panorama against the native one, then V5's correspondences and homography for
// every neighbour pair, its cameras, canvas and gains, and its panorama against
// V0's. All must be equal byte for byte. Exits with 1 if any differs.

import { readFile, readdir } from "node:fs/promises";
import { existsSync } from "node:fs";
import { Stitch, compileStitch } from "../src/wasm.js";

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const k = args.indexOf(name);
  if (k < 0) return fallback;
  const v = args[k + 1];
  args.splice(k, 2);
  return v;
};
const runs = Number(option("--runs", "1"));
const noGpu = args.includes("--no-gpu");
if (noGpu) args.splice(args.indexOf("--no-gpu"), 1);
const [dir, ...only] = args;
if (!dir) {
  console.error("usage: node web/test/many.mjs <sets_dir> [set ...] [--runs N] [--no-gpu]");
  process.exit(1);
}

const root = new URL("../../", import.meta.url);
const stitch = await Stitch.create(await compileStitch(await readFile(new URL("web/dist/stitch.wasm", root))));

// Dawn's instance must live as long as the device: its events are processed
// through it. A suspended module keeps only the variables it reads later, so
// it is read again at the end.
let gpu = null;
let device = null;
let gpuStitcher = null;
if (!noGpu) {
  const { create, globals } = await import("webgpu");
  const { GpuStitcher } = await import("../src/pipeline.js");
  Object.assign(globalThis, globals);
  gpu = create([]);
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter (run outside any sandbox that hides the GPU, or pass --no-gpu)");
  device = await adapter.requestDevice({
    requiredFeatures: ["timestamp-query"].filter((f) => adapter.features.has(f)),
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  device.addEventListener?.("uncapturederror", (e) => console.error("WebGPU error:", e.error.message));
  const info = adapter.info ?? {};
  console.log(`adapter: ${info.vendor} ${info.architecture} ${info.description ?? ""}`);
  gpuStitcher = await GpuStitcher.create(device, stitch);
}

const equal = (p, q) => p.length === q.length && p.every((v, i) => v === q[i]);
// Floats bit for bit: as their encodings, so that -0 differs from 0.
const bits = (f) => new Uint32Array(f.buffer, f.byteOffset, f.length);
const sameBits = (p, q) => equal(bits(p), bits(q));
const best = (times) => Math.min(...times).toFixed(1);

const sets = only.length
  ? only
  : (await readdir(dir, { withFileTypes: true })).filter((e) => e.isDirectory()).map((e) => e.name).sort();
let ok = true;
for (const set of sets) {
  const files = [];
  for (let i = 1; ; ++i) {
    const f = [`${dir}/${set}/${i}.png`, `${dir}/${set}/${i}.jpg`].find((name) => existsSync(name));
    if (!f) break;
    files.push(f);
  }
  const images = [];
  for (const f of files) images.push(stitch.decode(await readFile(f)));

  const v0Times = [];
  let v0 = null;
  for (let r = 0; r <= runs; ++r) {
    v0 = stitch.runManyV0(images); // the first run warms up
    if (r > 0) v0Times.push(v0.total);
  }
  let verdict = "no reference";
  const refPath = `${dir}/${set}.png`;
  if (!v0.panorama) {
    verdict = "NO PANORAMA";
    ok = false;
  } else if (existsSync(refPath)) {
    const ref = stitch.decode(await readFile(refPath));
    const { width, height, rgb } = v0.panorama;
    if (ref.width !== width || ref.height !== height) {
      verdict = `MISMATCH, ${width}x${height} instead of ${ref.width}x${ref.height}`;
      ok = false;
    } else {
      const got = stitch.u8(rgb, width * height * 3);
      const want = stitch.u8(ref.rgb, width * height * 3);
      let differing = 0;
      for (let i = 0; i < got.length; ++i) differing += got[i] !== want[i];
      verdict = `${differing === 0 ? "OK" : "MISMATCH"}, ${differing} of ${got.length} bytes differ`;
      ok &&= differing === 0;
    }
    stitch.free(ref.rgb);
  }
  const size = v0.panorama ? `${v0.panorama.width}x${v0.panorama.height}` : "none";
  console.log(`${set}: ${files.length} images -> ${size}; V0 (wasm) ${best(v0Times)} ms best of ${runs}; vs native: ${verdict}`);

  if (gpuStitcher && v0.panorama) {
    const gpuImages = images.map((img) => ({ width: img.width, height: img.height, rgba: stitch.toRgba(img) }));
    const gpuTimes = [];
    let run = null;
    for (let r = 0; r <= runs; ++r) {
      run?.panorama?.release();
      run = await gpuStitcher.runMany(gpuImages);
      if (r > 0) gpuTimes.push(run.total);
    }
    const problems = [];
    for (let i = 0; i + 1 < files.length; ++i) {
      const a = stitch.pair(0, i);
      const b = stitch.pair(1, i);
      if (a.len !== b.len || !equal(a.bytes, b.bytes)) problems.push(`pair ${i + 1}-${i + 2} correspondences`);
      else if (a.inliers !== b.inliers || !sameBits(new Float32Array(a.h ?? []), new Float32Array(b.h ?? []))) problems.push(`pair ${i + 1}-${i + 2} homography`);
    }
    const m0 = stitch.mosaic(0);
    const m1 = run.mosaic;
    if (!m1) problems.push("no mosaic");
    else {
      if (JSON.stringify(m0.canvas) !== JSON.stringify(m1.canvas)) problems.push("canvas");
      if (!sameBits(m0.views, m1.views)) problems.push("cameras or gains");
      if (!sameBits(m0.sin, m1.sin) || !sameBits(m0.cos, m1.cos)) problems.push("column tables");
    }
    if (run.panorama) {
      const p = run.panorama;
      const cmp = stitch.compare(p.rgba, v0.panorama.rgb, p.width * p.height);
      if (p.width !== v0.panorama.width || p.height !== v0.panorama.height) problems.push("panorama size");
      else if (cmp.bytes) problems.push(`panorama (${cmp.bytes} bytes differ, largest ${cmp.largest})`);
      p.release();
    } else problems.push("no panorama");
    ok &&= problems.length === 0;
    const c = run.counters;
    console.log(
      `  V5 ${problems.length ? `MISMATCH: ${problems.join(", ")}` : "OK"} ${best(gpuTimes)} ms best of ${runs}; ` +
        `${c.launches} launches, ${c.waits} waits; ` +
        run.times.map((t) => `${t.label} ${t.ms.toFixed(1)}`).join(", "),
    );
  }
  for (const img of images) stitch.free(img.rgb);
  stitch.releaseMany(0);
  stitch.releaseMany(1);
}
if (gpu && gpuStitcher) {
  gpuStitcher.destroy();
  device.destroy();
}
process.exit(ok ? 0 : 1);
