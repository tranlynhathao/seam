// Panorama stitcher, web version.
// Runs V0 (WebAssembly) off the main thread and returns every stage's result.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - None.

// Messages in: { id, wasmUrl, a, b } with a and b { width, height, rgba }.
// Messages out: { id, result } or { id, error }. The result holds V0's stage
// times, its keypoints, descriptors, matches and homography, and the panorama
// as RGB, so the page can compare them with the GPU version's.

import { Stitch, compileStitch } from "./wasm.js";

let stitch = null;

async function ready(wasmUrl) {
  if (!stitch) stitch = await Stitch.create(await compileStitch(await fetch(wasmUrl)));
  return stitch;
}

const copy = (list) => ({ len: list.len, bytes: list.bytes });

self.onmessage = async ({ data }) => {
  const { id, wasmUrl, a, b } = data;
  try {
    const s = await ready(wasmUrl);
    const images = [a, b].map((img) => s.fromRgba(img.rgba, img.width, img.height));
    const run = s.runV0(images[0], images[1]);
    const result = {
      projection: run.projection,
      ms: run.ms,
      total: run.total,
      keypoints: [copy(s.keypoints("v0", 0)), copy(s.keypoints("v0", 1))],
      descriptors: [copy(s.descriptors("v0", 0)), copy(s.descriptors("v0", 1))],
      matches: copy(s.matches("v0")),
      homography: s.homography("v0"),
      keypointSize: s.params.keypointSize,
      panorama: null,
    };
    if (run.panorama) {
      const { width, height, rgb } = run.panorama;
      result.panorama = { width, height, rgb: s.u8(rgb, width * height * 3).slice() };
    }
    s.releaseV0();
    for (const img of images) s.free(img.rgb);
    const transfer = [result.panorama?.rgb.buffer].filter(Boolean);
    self.postMessage({ id, result }, transfer);
  } catch (error) {
    self.postMessage({ id, error: String(error?.message ?? error) });
  }
};
