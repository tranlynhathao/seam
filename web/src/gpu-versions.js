// Panorama stitcher, web version.
// The CUDA versions V1 to V4 in WebGPU: each run_pipeline of src/v1.cu to
// src/v4.cu, step for step, on the kernels of gpu-kernels.js.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - The pipelines and their references are V1's to V4's (src/v1.cu, src/v2.cu, src/v3.cu,
//     src/v4.cu).

// What each version changes, as in the CUDA project:
//   V1: preprocessing, detection and warping on the GPU, one kernel per step;
//       description, matching and RANSAC on the CPU, after downloading the
//       blurred pyramids.
//   V2: V1 with description and matching on the GPU too.
//   V3: V2 reusing its memory between runs, and with its input images and the
//       panorama in memory both sides use directly.
//   V4: V3 with one sort for every level of both images, and one wait for the
//       GPU in detection instead of one per level.
//
// What has no WebGPU counterpart:
// - Page-locked memory. V3's images are placed, before the run, in buffers the
//   page writes and the GPU reads (MAP_WRITE), and its panorama comes back in a
//   mappable buffer the page reads in place; both are reused, as cudaMallocHost
//   memory is. V1 and V2 upload from the page's memory and copy the panorama out.
// - Streams. A page has one queue, where copies and kernels run in the order
//   submitted, so V4's second change, uploading image B while the GPU works on
//   A, can't be made. V4 here is V3 with V4's detection.
//
// The parameter tables V1 uploads for its kernels are constants in WGSL; the
// ORB tables (32 KiB) are uploaded on each run, as V2 does.

import { kernelSources, ORB_PATTERNS } from "./gpu-kernels.js";
import { warpShader, PIXEL_GROUP } from "./shaders.js";
import { Runtime, MemoryPool, compileKernels } from "./gpu-runtime.js";
import {
  uploadRgb,
  preprocess,
  detect,
  detectBoth,
  downloadFeatures,
  downloadKeypoints,
  downloadMatches,
  describe,
  match,
  warpBlend,
} from "./gpu-stages.js";


/** What the page says about each version. */
export const VERSIONS = {
  v1: { name: "V1", pool: false, placed: false },
  v2: { name: "V2", pool: false, placed: false },
  v3: { name: "V3", pool: true, placed: true },
  v4: { name: "V4", pool: true, placed: true },
};

export class CudaPorts {
  /**
   * @param {GPUDevice} device
   * @param {import("./wasm.js").Stitch} stitch
   */
  static async create(device, stitch) {
    const self = new CudaPorts();
    self.device = device;
    self.stitch = stitch;
    self.P = stitch.params;
    const sources = kernelSources(self.P);
    sources.warp_blend = [warpShader(self.P), PIXEL_GROUP];
    self.kernels = await compileKernels(device, sources);

    // The ORB tables: angle boundaries, then the BRIEF patterns, four bytes to a word.
    const { angleBoundaries, briefPatterns } = stitch.tables;
    const tables = new Uint32Array(ORB_PATTERNS + briefPatterns.length / 4);
    tables.set(new Uint32Array(angleBoundaries.buffer, angleBoundaries.byteOffset, angleBoundaries.length));
    tables.set(new Uint32Array(briefPatterns.slice().buffer), ORB_PATTERNS);
    self.orbTables = tables;

    // One runtime per version, so that V3's and V4's pools are their own.
    self.runtimes = Object.fromEntries(
      Object.entries(VERSIONS).map(([id, v]) => [id, new Runtime(device, self.kernels, v.pool ? new MemoryPool() : null)]),
    );
    return self;
  }

  /**
   * The image where `version` wants its input, as place_inputs does: V3 and V4
   * get a copy in a buffer the GPU reads directly. Not part of a run's time.
   * Release with releaseInput.
   */
  placeInput(version, img) {
    if (!VERSIONS[version].placed) return img;
    const bytes = img.width * img.height * 4;
    const placed = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    new Uint8Array(placed.getMappedRange()).set(img.rgba.subarray(0, bytes));
    placed.unmap();
    return { ...img, placed };
  }

  releaseInput(img) {
    img.placed?.destroy();
  }

  /** Frees what V3's or V4's pool keeps, as before photos of another size. */
  trim(version) {
    this.runtimes[version].pool?.destroy();
  }

  /**
   * Runs `version` on a and b ({width, height, rgba}, or what placeInput gave).
   * Drop the previous run's panorama (result.panorama.release()) before the next
   * run of V3 or V4, or that run makes another one.
   * @param {{descriptors?: boolean}} options descriptors: also read them back (tests)
   */
  async run(version, a, b, options = {}) {
    const rt = this.runtimes[version];
    rt.counters = Object.fromEntries(Object.keys(rt.counters).map((k) => [k, 0]));
    const start = performance.now();
    const out = await (version === "v1" ? this.#v1(rt, a, b, options) : this.#v2to4(rt, version, a, b, options));
    rt.finish();
    out.total = performance.now() - start;
    out.counters = { ...rt.counters };
    out.version = version;
    return out;
  }

  // ---- V1 ----------------------------------------------------------------------------

  async #v1(rt, a, b) {
    const { P, stitch } = this;
    const rgb = [uploadRgb(rt, a), uploadRgb(rt, b)];
    const pre = [preprocess(rt, P, rgb[0], a.width, a.height), preprocess(rt, P, rgb[1], b.width, b.height)];
    const keypoints = [await detect(rt, P, pre[0]), await detect(rt, P, pre[1])];
    const features = [await downloadFeatures(rt, pre[0], keypoints[0]), await downloadFeatures(rt, pre[1], keypoints[1])];

    // Stages 3 and 4 on the CPU: V0's own functions.
    const cpu = {};
    let t = performance.now();
    stitch.setKeypoints(0, features[0].keypoints, keypoints[0].len);
    stitch.setKeypoints(1, features[1].keypoints, keypoints[1].len);
    stitch.describe(0, features[0].levels, a.width, a.height);
    stitch.describe(1, features[1].levels, b.width, b.height);
    cpu.describe = performance.now() - t;
    t = performance.now();
    stitch.match();
    cpu.match = performance.now() - t;

    const result = this.#result([features[0].keypoints, features[1].keypoints], cpu);
    result.descriptors = [0, 1].map((i) => stitch.descriptors("gpu", i).bytes);
    await this.#finish(rt, a, b, rgb, result, false);
    // Freed when run_pipeline returns.
    for (const k of keypoints) k.data.release();
    for (const p of pre) p.release();
    for (const r of rgb) r.release();
    return result;
  }

  // ---- V2, V3, V4 --------------------------------------------------------------------

  async #v2to4(rt, version, a, b, options) {
    const { P, stitch } = this;
    const pinned = VERSIONS[version].pool;
    const rgb = [uploadRgb(rt, a), uploadRgb(rt, b)];
    const tables = rt.buffer(this.orbTables.byteLength);
    rt.upload(tables, this.orbTables);

    const pre = [preprocess(rt, P, rgb[0], a.width, a.height), preprocess(rt, P, rgb[1], b.width, b.height)];
    const keypoints = version === "v4" ? await detectBoth(rt, P, pre) : [await detect(rt, P, pre[0]), await detect(rt, P, pre[1])];
    const descriptors = [describe(rt, P, pre[0], keypoints[0], tables), describe(rt, P, pre[1], keypoints[1], tables)];
    const matches = match(rt, descriptors[0], keypoints[0].len, descriptors[1], keypoints[1].len);

    const kpBytes = [await downloadKeypoints(rt, keypoints[0]), await downloadKeypoints(rt, keypoints[1])];
    const found = await downloadMatches(rt, matches);
    let descriptorBytes = null;
    if (options.descriptors) {
      // For the tests only: V2 never reads them back, so they aren't counted.
      const counted = { ...rt.counters };
      const size = P.descriptorWords * 4;
      descriptorBytes = [
        (await rt.download(descriptors[0], keypoints[0].len * size)).bytes,
        (await rt.download(descriptors[1], keypoints[1].len * size)).bytes,
      ];
      rt.counters = counted;
    }

    stitch.setKeypoints(0, kpBytes[0], keypoints[0].len);
    stitch.setKeypoints(1, kpBytes[1], keypoints[1].len);
    stitch.setMatches(found.bytes, found.len);
    const result = this.#result(kpBytes, {});
    if (descriptorBytes) result.descriptors = descriptorBytes;
    await this.#finish(rt, a, b, rgb, result, pinned);
    // Freed, or put back in the pool, when run_pipeline returns.
    matches.release();
    for (const d of descriptors) d.release();
    for (const k of keypoints) k.data.release();
    for (const p of pre) p.release();
    tables.release();
    for (const r of rgb) r.release();
    return result;
  }

  // ---- Shared -----------------------------------------------------------------------

  #result(keypoints, cpu) {
    return { keypoints, cpu, matches: null, homography: null, projection: "none", panorama: null };
  }

  // Stages 5 and 6a on the CPU, 6b on the GPU.
  async #finish(rt, a, b, rgb, result, pinned) {
    const { stitch } = this;
    const finish = stitch.ransac(a, b);
    [result.cpu.ransac, result.cpu.setup] = finish.ms;
    result.matches = stitch.matches("gpu").bytes;
    result.homography = stitch.homography("gpu");
    result.projection = finish.projection;
    if (finish.mapping) result.panorama = await warpBlend(rt, finish, a, b, rgb, pinned);
  }

  destroy() {
    for (const rt of Object.values(this.runtimes)) {
      rt.destroy();
      rt.pool?.destroy();
    }
  }
}
