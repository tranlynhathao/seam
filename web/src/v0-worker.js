// Panorama stitcher, web version.
// Runs V0 (WebAssembly) off the main thread and returns every stage's result.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - None.

// Messages in: { id, wasmUrl, a, b } with a and b { width, height, rgba }, or
// { id, wasmUrl, images } with three images or more, left to right, or
// { id, wasmUrl, rectangle: { width, height, rgb } }, a panorama to warp onto
// its bounding rectangle (src/rectangle.cpp), which answers with the warped
// { width, height, rgb, report }, or null.
// Messages out: { id, result } or { id, error }. The result holds V0's stage
// times, its keypoints, descriptors, matches and homography (with more images:
// every neighbour pair's correspondences and homography, and the cameras,
// canvas and gains), and the panorama as RGB, so the page can compare them with
// the GPU version's.

import { Stitch, compileStitch } from "./wasm.js";

let stitch = null;

async function ready(wasmUrl) {
  if (!stitch) stitch = await Stitch.create(await compileStitch(await fetch(wasmUrl)));
  return stitch;
}

const copy = (list) => ({ len: list.len, bytes: list.bytes });

// Three images or more.
function runMany(s, list) {
  const images = list.map((img) => s.fromRgba(img.rgba, img.width, img.height));
  const run = s.runManyV0(images);
  const pairs = [];
  for (let i = 0; i + 1 < images.length; ++i) {
    const p = s.pair(0, i);
    pairs.push(p);
    if (!p.inliers) break; // V0 stops at the first pair without a homography
  }
  const result = { ms: run.ms, total: run.total, pairs, mosaic: s.mosaic(0), panorama: null };
  if (run.panorama) {
    const { width, height, rgb } = run.panorama;
    result.panorama = { width, height, rgb: s.u8(rgb, width * height * 3).slice() };
  }
  s.releaseMany(0);
  for (const img of images) s.free(img.rgb);
  return result;
}

self.onmessage = async ({ data }) => {
  const { id, wasmUrl, a, b } = data;
  try {
    const s = await ready(wasmUrl);
    if (data.rectangle) {
      const { width, height, rgb } = data.rectangle;
      const result = s.rectangle(rgb, width, height);
      self.postMessage({ id, result }, result ? [result.rgb.buffer] : []);
      return;
    }
    if (data.images) {
      const result = runMany(s, data.images);
      const transfer = [result.panorama?.rgb.buffer].filter(Boolean);
      self.postMessage({ id, result }, transfer);
      return;
    }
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
