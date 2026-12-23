// Panorama stitcher, web version.
// Builds a test set for the "AI" edges (web/src/inpaint.js) from real
// panoramas, and paints it with MI-GAN. Each case is the largest rectangle a
// panorama's photos cover, where every pixel is known, with the empty edges of
// another panorama (stretched to its size) hidden; web/test/inpaint_score.py
// then compares what was painted with what was there, against classical fills.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - MI-GAN, github.com/Picsart-AI-Research/MI-GAN (MIT); web/ai.sh fetches its
//     ONNX pipeline.

//   node web/test/inpaint.mjs <out_dir> [small|medium|large ...]
//
// Stitches the demo's five scenes with the WebAssembly V0 at each size (small
// by default). Each panorama gets the edges of the next two scenes at that
// size, so ten cases a size. Writes <case>-gt.ppm (the rectangle),
// <case>-in.ppm (with the hidden pixels black), <case>-mask.pgm (255 where
// painted: the hidden pixels grown as emptyPixels grows them) and
// <case>-migan.ppm, and prints the painting time of each case.

import * as ort from "onnxruntime-web";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { Stitch, compileStitch } from "../src/wasm.js";
import { emptyPixels, paintEdges } from "../src/inpaint.js";

const root = new URL("../../", import.meta.url);
const [out, ...sizeArgs] = process.argv.slice(2);
if (!out) {
  console.error("usage: node web/test/inpaint.mjs <out_dir> [small|medium|large ...]");
  process.exit(1);
}
const sizes = sizeArgs.length ? sizeArgs : ["small"];
const SCENES = [
  { name: "beach", photos: [1, 2] },
  { name: "quebec", photos: [3, 4] },
  { name: "station", photos: [5, 6] },
  { name: "old", photos: [7, 8, 9, 3, 4] },
  { name: "port", photos: [10, 11, 12, 13, 14, 15] },
];

const stitch = await Stitch.create(await compileStitch(await readFile(new URL("web/dist/stitch.wasm", root))));
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(await readFile(new URL("web/dist/ai/migan_pipeline_v2.onnx", root)));
const paint = async (image, mask, w, h) =>
  (await session.run({ image: new ort.Tensor("uint8", image, [1, 3, h, w]), mask: new ort.Tensor("uint8", mask, [1, 1, h, w]) })).result.data;

const ppm = (w, h, rgb) => Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`), Buffer.from(rgb)]);
const pgm = (w, h, g) => Buffer.concat([Buffer.from(`P5\n${w} ${h}\n255\n`), Buffer.from(g)]);

// A scene's panorama: its covered rectangle, and its empty pixels before growing.
async function panorama(size, photos) {
  const images = [];
  for (const n of photos) images.push(stitch.decode(await readFile(new URL(`test-images/${size}/img${n}.jpg`, root))));
  const run = images.length === 2 ? stitch.runV0(images[0], images[1]) : stitch.runManyV0(images);
  const { width, height, rgb: ptr } = run.panorama;
  const rgb = stitch.u8(ptr, width * height * 3).slice();
  if (images.length === 2) stitch.releaseV0();
  else stitch.releaseMany(0);
  for (const img of images) stitch.free(img.rgb);
  const r = stitch.cropRect(rgb, width, height);
  const crop = new Uint8Array(r.width * r.height * 3);
  for (let y = 0; y < r.height; ++y) crop.set(rgb.subarray(3 * ((r.y + y) * width + r.x), 3 * ((r.y + y) * width + r.x + r.width)), 3 * y * r.width);
  const empty = new Uint8Array(width * height);
  for (let x = 0; x < width; ++x) {
    let top = -1;
    let bottom = -1;
    for (let y = 0; y < height; ++y) {
      const k = 3 * (y * width + x);
      if (rgb[k] | rgb[k + 1] | rgb[k + 2]) {
        if (top < 0) top = y;
        bottom = y;
      }
    }
    for (let y = 0; y < height; ++y) empty[y * width + x] = top < 0 || y < top || y > bottom ? 1 : 0;
  }
  return { crop: { width: r.width, height: r.height, rgb: crop }, empty, width, height };
}

await mkdir(out, { recursive: true });
for (const size of sizes) {
  const panos = [];
  for (const scene of SCENES) panos.push({ name: `${size}-${scene.name}`, ...(await panorama(size, scene.photos)) });
  for (let a = 0; a < panos.length; ++a)
    for (const step of [1, 2]) {
      const A = panos[a];
      const B = panos[(a + step) % panos.length];
      const { width: w, height: h } = A.crop;
      const input = { width: w, height: h, rgb: A.crop.rgb.slice() };
      for (let y = 0; y < h; ++y)
        for (let x = 0; x < w; ++x)
          if (B.empty[Math.floor((y * B.height) / h) * B.width + Math.floor((x * B.width) / w)]) input.rgb.fill(0, 3 * (y * w + x), 3 * (y * w + x) + 3);
      const name = `${A.name}-${B.name.slice(size.length + 1)}`;
      const mask = emptyPixels(input);
      let holes = 0;
      for (const m of mask) holes += m;
      const t = performance.now();
      const { rgb, windows } = await paintEdges(input, mask.slice(), paint);
      const ms = performance.now() - t;
      await writeFile(`${out}/${name}-gt.ppm`, ppm(w, h, A.crop.rgb));
      await writeFile(`${out}/${name}-in.ppm`, ppm(w, h, input.rgb));
      await writeFile(`${out}/${name}-mask.pgm`, pgm(w, h, mask.map((m) => 255 * m)));
      await writeFile(`${out}/${name}-migan.ppm`, ppm(w, h, rgb));
      console.log(`${name}: ${w}x${h}, ${holes} pixels painted (${((100 * holes) / (w * h)).toFixed(1)}%), ${windows} windows in ${(ms / 1000).toFixed(1)} s`);
    }
}
