// Panorama stitcher, web version.
// V5: the WebGPU version built for the browser. Stages 1 to 5 run on the GPU
// in one submission; the CPU refits the best homography and sets up the
// projection; the GPU warps.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - W3C. WebGPU, https://www.w3.org/TR/webgpu/ (buffers, compute passes, timestamp queries)

// A run waits for the GPU twice:
//   1. preprocessing, detection, selection, description, matching and RANSAC's
//      hypotheses for both images, in one command buffer -> the
//      correspondences and the best hypothesis (32 KB). WebAssembly refits it on
//      its inliers (V0's finish_ransac) and sets up the projection;
//   2. warping and blending -> the panorama.
// The CUDA ports of V1 to V4 wait 4 to 6 times (gpu-versions.js).

import { shaderSources, PIXEL_GROUP, INDIRECT_ROW, TABLE_PATTERNS, V5 } from "./shaders.js";
import { newCounters } from "./gpu-runtime.js";

const MAX_GROUPS = 65535;
const UNIFORM_SLOT = 256; // minUniformBufferOffsetAlignment's default
const WARP_UNIFORM_SIZE = 96;

const align4 = (n) => Math.max(16, Math.ceil(n / 4) * 4);
const SEG_WORDS = 12; // struct Seg
const FRAME_TAIL = 8; // struct Frame after its segments, padded to 16 bytes

/** Workgroup counts for n items, in two dimensions when one is not enough. */
export function groupsFor(n, size) {
  const groups = Math.max(1, Math.ceil(n / size));
  if (groups <= MAX_GROUPS) return [groups, 1];
  return [INDIRECT_ROW, Math.ceil(groups / INDIRECT_ROW)];
}

/**
 * Where the pyramid levels of the two images lie in V5's buffers: a segment per
 * level, A's then B's (struct Seg in shaders.js).
 */
export function frameLayout(P, a, b) {
  const segs = [];
  let off = 0;
  let records = 0;
  let tiles = 0;
  let mask = 0;
  let fasts = 0;
  for (const img of [a, b]) {
    let w = img.width;
    let h = img.height;
    for (let l = 0; l < P.pyramidLevels; ++l) {
      const stride = Math.ceil(w / 4);
      // Candidates lie in the interior, kBorder from every edge, more than
      // kNmsRadius apart: at most one per (kNmsRadius + 1)-square.
      const iw = Math.max(0, w - 2 * P.border);
      const ih = Math.max(0, h - 2 * P.border);
      const cell = P.nmsRadius + 1;
      const cap = Math.ceil(iw / cell) * Math.ceil(ih / cell);
      const tilesX = Math.ceil(iw / V5.TILE);
      const tilesY = Math.ceil(ih / V5.TILE);
      // FAST's mask: a bit per pixel. A thread per 32 pixels of each interior
      // row, from the word holding x = kBorder.
      const mw = Math.ceil(w / 32);
      const fastW = iw > 0 && ih > 0 ? Math.ceil((w - P.border) / 32) - Math.floor(P.border / 32) : 0;
      segs.push({ off, stride, w, h, cand: records, cap, tile0: tiles, tilesX, mask, mw, fast0: fasts, fastW });
      off += stride * h;
      records += cap;
      tiles += tilesX * tilesY;
      mask += mw * h;
      fasts += fastW * ih;
      w = Math.floor((w * P.pyramidOut) / P.pyramidIn);
      h = Math.floor((h * P.pyramidOut) / P.pyramidIn);
    }
  }
  const words0 = (i) => segs[i * P.pyramidLevels].stride * segs[i * P.pyramidLevels].h;
  return { segs, words: off, records, tiles, mask, fasts, wordsA: words0(0), words0: words0(0) + words0(1) };
}

/** V5's largest buffer for these images in bytes, the canvas aside. */
export function largestBuffer(P, a, b) {
  const f = frameLayout(P, a, b);
  return Math.max(f.words * 4, f.mask * 4, f.records * V5.RECORD_WORDS * 4, ...[a, b].map((img) => img.width * img.height * 4));
}

/** The warp shader's uniform (struct Warp) for a mapping from WebAssembly. */
export function warpArgs(finish, a, b) {
  const m = finish.mapping;
  const warp = new ArrayBuffer(WARP_UNIFORM_SIZE);
  const wu = new Uint32Array(warp);
  const wi = new Int32Array(warp);
  const wf = new Float32Array(warp);
  wu.set([finish.projection === "cylindrical" ? 1 : 2, m.width, m.height]);
  wi.set([m.x0, m.y0], 3);
  wu.set([a.width, a.height, b.width, b.height], 5);
  wf[9] = m.f;
  wf.set([m.centerX, m.centerY], 10);
  wf.set(m.m.subarray(0, 3), 12);
  wf.set(m.m.subarray(3, 6), 16);
  wf.set(m.m.subarray(6, 9), 20);
  wf[23] = Infinity; // see k() in the warp shader
  return wu;
}

export class GpuStitcher {
  /**
   * @param {GPUDevice} device
   * @param {import("./wasm.js").Stitch} stitch the WebAssembly module, for the CPU steps
   * @param {{ transform?: (name: string, code: string) => string }} options
   *   transform: rewrites a shader before it is compiled (tests use it to read
   *   intermediate values)
   */
  static async create(device, stitch, options = {}) {
    const self = new GpuStitcher();
    self.device = device;
    self.stitch = stitch;
    self.P = stitch.params;
    self.timestamps = device.features.has("timestamp-query");
    self.counters = newCounters();

    const sources = shaderSources(self.P);
    const entries = Object.entries(sources).map(([name, code]) => [name, options.transform ? options.transform(name, code) : code]);
    const modules = entries.map(([name, code]) => device.createShaderModule({ label: name, code }));
    const pipelines = await Promise.all(
      modules.map((module, i) =>
        device.createComputePipelineAsync({ label: entries[i][0], layout: "auto", compute: { module, entryPoint: "main" } }),
      ),
    );
    self.pipelines = Object.fromEntries(entries.map(([name], i) => [name, pipelines[i]]));

    // Constant for every run, so uploaded here: the tables description reads
    // (angle boundaries, then the BRIEF patterns), the downscaling's level per
    // uniform slot, and RANSAC's random numbers.
    const { angleBoundaries, briefPatterns } = stitch.tables;
    const tables = new Uint32Array(TABLE_PATTERNS + briefPatterns.length / 4);
    tables.set(new Uint32Array(angleBoundaries.buffer, angleBoundaries.byteOffset, angleBoundaries.length));
    tables.set(new Uint32Array(briefPatterns.slice().buffer), TABLE_PATTERNS);
    const u = GPUBufferUsage;
    self.tables = device.createBuffer({ label: "tables", size: tables.byteLength, usage: u.STORAGE | u.COPY_DST });
    device.queue.writeBuffer(self.tables, 0, tables);
    self.levelJobs = device.createBuffer({ label: "level jobs", size: UNIFORM_SLOT * self.P.pyramidLevels, usage: u.UNIFORM | u.COPY_DST });
    for (let l = 1; l < self.P.pyramidLevels; ++l) device.queue.writeBuffer(self.levelJobs, l * UNIFORM_SLOT, new Uint32Array([l]));
    const stream = stitch.ransacStream(V5.STREAM);
    self.stream = device.createBuffer({ label: "RANSAC stream", size: stream.byteLength, usage: u.STORAGE | u.COPY_DST });
    device.queue.writeBuffer(self.stream, 0, stream);

    self.kept = {};
    self.timers = {};
    self.panoramaMapped = false;
    self.last = null;
    return self;
  }

  /**
   * The image in a buffer the GPU copies from, as V3's and V4's placed inputs:
   * not part of a run's time. Release with releaseInput.
   */
  placeInput(img) {
    const bytes = img.width * img.height * 4;
    const placed = this.device.createBuffer({ label: "placed input", size: align4(bytes), usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    new Uint8Array(placed.getMappedRange(), 0, bytes).set(img.rgba.subarray(0, bytes));
    placed.unmap();
    return { ...img, placed };
  }

  releaseInput(img) {
    img.placed?.destroy();
  }

  // A buffer kept between runs, made again only when a run needs a larger one.
  // Counted as the CUDA ports count theirs (gpu-runtime.js): the buffers
  // kernels work in. Uniforms, readback and timestamp buffers aren't.
  #keep(label, size, usage) {
    const k = this.kept[label];
    if (k && k.size >= align4(size)) return k.buffer;
    k?.buffer.destroy();
    if (usage & GPUBufferUsage.STORAGE) {
      this.counters.allocations += 1;
      this.counters.allocatedBytes += align4(size);
    }
    const buffer = this.device.createBuffer({ label, size: align4(size), usage });
    this.kept[label] = { buffer, size: align4(size) };
    return buffer;
  }

  #dispatch(pass, x, y = 1) {
    this.counters.launches += 1;
    pass.dispatchWorkgroups(x, y);
  }

  #bind(pipeline, label, buffers) {
    return this.device.createBindGroup({
      label,
      layout: this.pipelines[pipeline].getBindGroupLayout(0),
      entries: buffers.map((b, binding) => ({ binding, resource: b.buffer ? b : { buffer: b } })),
    });
  }

  // A compute pass, timed when the device has timestamp queries.
  #pass(encoder, timer, label) {
    const desc = { label };
    if (timer) {
      const k = timer.labels.length;
      timer.labels.push(label);
      desc.timestampWrites = { querySet: timer.set, beginningOfPassWriteIndex: 2 * k, endOfPassWriteIndex: 2 * k + 1 };
    }
    return encoder.beginComputePass(desc);
  }

  #timer(passes) {
    if (!this.timestamps) return null;
    this.timers[passes] ??= {
      set: this.device.createQuerySet({ type: "timestamp", count: passes * 2 }),
      resolve: this.device.createBuffer({ label: "timestamps", size: passes * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
    };
    return { ...this.timers[passes], labels: [] };
  }

  static #gpuTimes(timer, bytes) {
    const t = new BigUint64Array(bytes.slice().buffer);
    return timer.labels.map((label, k) => ({ label, ms: Number(t[2 * k + 1] - t[2 * k]) / 1e6 }));
  }

  // Copies each { src, size, offset? } to one mappable buffer kept between
  // reads, submits, and returns copies of their bytes.
  async #submitAndRead(encoder, reads, label = "readback") {
    const total = Math.max(4, reads.reduce((s, r) => s + align4(r.size), 0));
    const staging = this.#keep(label, total, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    let at = 0;
    for (const r of reads) {
      r.at = at;
      if (r.size > 0) encoder.copyBufferToBuffer(r.src, r.offset ?? 0, staging, at, align4(r.size));
      at += align4(r.size);
    }
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ, 0, total);
    const bytes = new Uint8Array(staging.getMappedRange(0, total).slice(0));
    staging.unmap();
    return reads.map((r) => bytes.subarray(r.at, r.at + r.size));
  }

  // The panorama stays in the mapped buffer until the caller releases it, as
  // V3's and V4's does: no copy. That buffer is kept for the next run; while an
  // earlier panorama still holds it, a new one is made and destroyed on release.
  async #readPanorama(encoder, canvas, bytes, timer) {
    const usage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    const size = align4(bytes);
    const times = timer ? timer.labels.length * 16 : 0;
    const total = size + times;
    const spare = this.panoramaMapped;
    const staging = spare ? this.device.createBuffer({ label: "panorama readback", size: total, usage }) : this.#keep("panorama readback", total, usage);
    encoder.copyBufferToBuffer(canvas, 0, staging, 0, size);
    if (timer) {
      encoder.resolveQuerySet(timer.set, 0, timer.labels.length * 2, timer.resolve, 0);
      encoder.copyBufferToBuffer(timer.resolve, 0, staging, size, times);
    }
    this.device.queue.submit([encoder.finish()]);
    this.counters.waits += 1;
    this.counters.downloadedBytes += bytes;
    await staging.mapAsync(GPUMapMode.READ, 0, total);
    const range = staging.getMappedRange(0, total);
    const timerBytes = timer ? new Uint8Array(range.slice(size, total)) : null;
    if (!spare) this.panoramaMapped = true;
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      staging.unmap();
      if (spare) staging.destroy();
      else this.panoramaMapped = false;
    };
    return { rgba: new Uint8Array(range, 0, bytes), release, timerBytes };
  }

  // The buffers of a run of this size; those that don't depend on it are
  // made by the first run.
  // Without inputs, the caller binds the images itself (runMany).
  #buffers(frame, a, b, { inputs = true } = {}) {
    const { P } = this;
    const u = GPUBufferUsage;
    const S = u.STORAGE;
    const segments = 2 * P.pyramidLevels;
    const resultWords = P.resultHeader + 4 * P.maxKeypoints;
    return {
      frame: this.#keep("frame", (segments * SEG_WORDS + FRAME_TAIL) * 4, u.UNIFORM | u.COPY_DST),
      rgbaA: inputs ? this.#keep("rgba A", a.width * a.height * 4, S | u.COPY_DST) : null,
      rgbaB: inputs ? this.#keep("rgba B", b.width * b.height * 4, S | u.COPY_DST) : null,
      gray: this.#keep("gray", frame.words * 4, S),
      mask: this.#keep("FAST mask", frame.mask * 4, S),
      claimed: this.#keep("claimed tiles", frame.tiles * 4, S | u.COPY_DST),
      tiles: this.#keep("tile list", frame.tiles * 4, S),
      tileArgs: this.#keep("tile dispatch", 16, S | u.INDIRECT),
      cand: this.#keep("candidates", frame.records * V5.RECORD_WORDS * 4, S),
      state: this.#keep("state", V5.STATE_WORDS * 4, S | u.COPY_DST | u.COPY_SRC),
      hist: this.#keep("histograms", segments * V5.DIGIT0_BINS * 4, S | u.COPY_DST),
      scratch: this.#keep("kept keys", segments * P.maxKeypoints * 3 * 4, S),
      kps: this.#keep("keypoints", 2 * P.maxKeypoints * V5.KEYPOINT_WORDS * 4, S | u.COPY_SRC),
      desc: this.#keep("descriptors", 2 * P.maxKeypoints * P.descriptorWords * 4, S | u.COPY_SRC),
      near: this.#keep("nearest", 2 * P.maxKeypoints * 3 * 4, S),
      matches: this.#keep("matches", P.maxKeypoints * 3 * 4, S | u.COPY_SRC),
      result: this.#keep("result", resultWords * 4, S | u.COPY_SRC),
      samples: this.#keep("samples", P.ransacIterations * 16, S | u.COPY_SRC),
      hyps: this.#keep("hypotheses", P.ransacIterations * V5.HYPOTHESIS_WORDS * 4, S | u.COPY_SRC),
    };
  }

  #writeFrame(buffer, frame) {
    const data = new ArrayBuffer((frame.segs.length * SEG_WORDS + FRAME_TAIL) * 4);
    const w = new Uint32Array(data);
    frame.segs.forEach((s, k) => w.set([s.off, s.stride, s.w, s.h, s.cand, s.cap, s.tile0, s.tilesX, s.mask, s.mw, s.fast0, s.fastW], k * SEG_WORDS));
    const at = frame.segs.length * SEG_WORDS;
    w.set([frame.tiles, frame.wordsA, frame.words0, 0, frame.fasts], at);
    new Float32Array(data)[at + 3] = Infinity; // see k()
    this.device.queue.writeBuffer(buffer, 0, w);
  }

  // Stages 1 to 5 (RANSAC's hypotheses) into encoder, in timed passes.
  #encodeFeatures(encoder, timer, bufs, frame) {
    const { P, pipelines: p } = this;
    const levels = P.pyramidLevels;
    const segments = 2 * levels;
    const { segs } = frame;

    let pass = this.#pass(encoder, timer, "1 grayscale + pyramid");
    pass.setPipeline(p.gray);
    pass.setBindGroup(0, this.#bind("gray", "gray", [bufs.frame, bufs.rgbaA, bufs.rgbaB, bufs.gray]));
    this.#dispatch(pass, ...groupsFor(frame.words0, PIXEL_GROUP));
    pass.setPipeline(p.downscale);
    for (let l = 1; l < levels; ++l) {
      const words = segs[l].stride * segs[l].h + segs[levels + l].stride * segs[levels + l].h;
      if (words === 0) break;
      pass.setBindGroup(0, this.#bind("downscale", `downscale ${l}`, [bufs.frame, { buffer: this.levelJobs, offset: l * UNIFORM_SLOT, size: 16 }, bufs.gray]));
      this.#dispatch(pass, ...groupsFor(words, PIXEL_GROUP));
    }
    pass.end();

    pass = this.#pass(encoder, timer, "2 FAST + Harris + NMS");
    if (frame.tiles > 0) {
      pass.setPipeline(p.fast);
      pass.setBindGroup(0, this.#bind("fast", "fast", [bufs.frame, bufs.gray, bufs.mask, bufs.claimed, bufs.tiles, bufs.state]));
      this.#dispatch(pass, ...groupsFor(frame.fasts, PIXEL_GROUP));
      pass.setPipeline(p.tiles);
      pass.setBindGroup(0, this.#bind("tiles", "tiles", [bufs.state, bufs.tileArgs]));
      this.#dispatch(pass, 1);
      pass.setPipeline(p.detect);
      pass.setBindGroup(0, this.#bind("detect", "detect", [bufs.frame, bufs.gray, bufs.mask, bufs.tiles, bufs.cand, bufs.state, bufs.hist]));
      this.counters.launches += 1;
      pass.dispatchWorkgroupsIndirect(bufs.tileArgs, 0);
    }
    pass.end();

    pass = this.#pass(encoder, timer, "2 keep strongest");
    pass.setPipeline(p.select);
    pass.setBindGroup(0, this.#bind("select", "select", [bufs.frame, bufs.cand, bufs.state, bufs.hist, bufs.scratch, bufs.kps]));
    this.#dispatch(pass, segments);
    pass.end();

    pass = this.#pass(encoder, timer, "3 blur + describe");
    pass.setPipeline(p.describe);
    pass.setBindGroup(0, this.#bind("describe", "describe", [bufs.frame, bufs.gray, bufs.kps, bufs.state, this.tables, bufs.desc]));
    this.#dispatch(pass, 2 * P.maxKeypoints);
    pass.end();

    pass = this.#pass(encoder, timer, "4 match");
    pass.setPipeline(p.nearest);
    pass.setBindGroup(0, this.#bind("nearest", "nearest", [bufs.desc, bufs.state, bufs.near]));
    this.#dispatch(pass, 2 * Math.ceil(P.maxKeypoints / V5.NEAREST_GROUP));
    pass.setPipeline(p.match);
    pass.setBindGroup(0, this.#bind("match", "match", [bufs.frame, bufs.near, bufs.state, bufs.kps, this.stream, bufs.matches, bufs.result, bufs.samples]));
    this.#dispatch(pass, 1);
    pass.end();

    pass = this.#pass(encoder, timer, "5 RANSAC hypotheses");
    pass.setPipeline(p.fit);
    pass.setBindGroup(0, this.#bind("fit", "fit", [bufs.frame, bufs.result, bufs.samples, bufs.hyps]));
    this.#dispatch(pass, Math.ceil(P.ransacIterations / V5.HYPOTHESIS_GROUP));
    pass.setPipeline(p.count);
    pass.setBindGroup(0, this.#bind("count", "count", [bufs.frame, bufs.result, bufs.hyps, bufs.state]));
    this.#dispatch(pass, P.ransacIterations);
    pass.setPipeline(p.best);
    pass.setBindGroup(0, this.#bind("best", "best", [bufs.state, bufs.hyps, bufs.result]));
    this.#dispatch(pass, 1);
    pass.end();
  }

  /**
   * Stitches two images. a and b are { width, height, rgba } with rgba a
   * Uint8Array of 4 bytes per pixel, or placed inputs (placeInput).
   * Afterwards, readDiagnostics() reads what the run left on the GPU.
   */
  async run(a, b) {
    const { device, P, stitch } = this;
    this.counters = newCounters();
    const start = performance.now();
    const times = [];
    times.gpu = [];
    const frame = frameLayout(P, a, b);
    const bufs = this.#buffers(frame, a, b);
    this.#writeFrame(bufs.frame, frame);

    const encoder = device.createCommandEncoder({ label: "features" });
    [
      [a, bufs.rgbaA],
      [b, bufs.rgbaB],
    ].forEach(([img, dst]) => {
      const bytes = img.width * img.height * 4;
      this.counters.uploadedBytes += bytes;
      if (img.placed) encoder.copyBufferToBuffer(img.placed, 0, dst, 0, align4(bytes));
      else device.queue.writeBuffer(dst, 0, img.rgba.subarray(0, bytes));
    });
    encoder.clearBuffer(bufs.state);
    encoder.clearBuffer(bufs.hist);
    encoder.clearBuffer(bufs.claimed);
    const timer = this.#timer(7);
    this.#encodeFeatures(encoder, timer, bufs, frame);
    const resultBytes = (P.resultHeader + 4 * P.maxKeypoints) * 4;
    const reads = [{ src: bufs.result, size: resultBytes }];
    if (timer) {
      encoder.resolveQuerySet(timer.set, 0, timer.labels.length * 2, timer.resolve, 0);
      reads.push({ src: timer.resolve, size: timer.labels.length * 16 });
    }
    let t = performance.now();
    const out = await this.#submitAndRead(encoder, reads);
    this.counters.waits += 1;
    this.counters.downloadedBytes += resultBytes;
    times.push({ label: "GPU: stages 1 to 5 (+ readback)", ms: performance.now() - t });
    if (timer) times.gpu.push(...GpuStitcher.#gpuTimes(timer, out[1]));
    const result = new Uint32Array(out[0].slice().buffer);
    if (result[V5.R_FLAGS] & 1) throw new Error("RANSAC drew more random numbers than were uploaded");

    t = performance.now();
    const finish = stitch.refine(result, a, b);
    times.push({ label: "CPU: refit + projection", ms: performance.now() - t });
    this.last = { bufs, result };
    const run = {
      projection: finish.projection,
      // The steps V5 runs in WebAssembly, in ms.
      cpu: { refine: finish.ms[0], setup: finish.ms[1] },
      // Wall-clock phases, and the GPU's own time per pass when the device has
      // timestamp queries (times.gpu, labels start with the stage number).
      times,
      panorama: null,
    };
    if (!finish.mapping) {
      run.total = performance.now() - start;
      run.counters = { ...this.counters };
      return run;
    }

    const m = finish.mapping;
    const warpUniform = this.#keep("warp", WARP_UNIFORM_SIZE, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(warpUniform, 0, warpArgs(finish, a, b));
    // The (sin, cos) tables of the canvas's columns, for a cylinder: the first
    // half sin, the second cos. Bound at their size, as when made for this run.
    const trigBytes = m.width * 8;
    const trig = this.#keep("trig", trigBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    if (m.sin) {
      this.counters.uploadedBytes += trigBytes;
      device.queue.writeBuffer(trig, 0, m.sin);
      device.queue.writeBuffer(trig, m.width * 4, m.cos);
    }
    const pixels = m.width * m.height;
    // The shader writes every pixel of the canvas, so a kept one needs no clearing.
    const canvas = this.#keep("canvas", pixels * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const timer2 = this.#timer(1);
    const encoder2 = device.createCommandEncoder({ label: "warp" });
    const pass = this.#pass(encoder2, timer2, "6 warp + blend");
    pass.setPipeline(this.pipelines.warp);
    pass.setBindGroup(
      0,
      this.#bind("warp", "warp", [warpUniform, bufs.rgbaA, bufs.rgbaB, { buffer: trig, offset: 0, size: trigBytes }, { buffer: canvas, offset: 0, size: pixels * 4 }]),
    );
    this.#dispatch(pass, ...groupsFor(pixels, PIXEL_GROUP));
    pass.end();
    t = performance.now();
    const out2 = await this.#readPanorama(encoder2, canvas, pixels * 4, timer2);
    times.push({ label: "GPU: warp + blend (+ readback)", ms: performance.now() - t });
    if (timer2) times.gpu.push(...GpuStitcher.#gpuTimes(timer2, out2.timerBytes));

    run.panorama = { width: m.width, height: m.height, rgba: out2.rgba, release: out2.release };
    run.total = performance.now() - start;
    run.counters = { ...this.counters };
    return run;
  }

  /**
   * Stitches three or more images of one size, left to right, as V0's
   * stitch_v0_many: stages 1 to 5 on every neighbour pair, the refits, cameras,
   * canvas and gains in WebAssembly, then one warp of all images. Two waits,
   * as run(): every pair's stages are in the first command buffer. An image
   * between two others goes through stages 1 to 3 once per pair.
   */
  async runMany(images) {
    const { device, P, stitch } = this;
    const n = images.length;
    const { width, height } = images[0];
    if (n < 3) throw new Error("runMany needs three images or more");
    if (images.some((img) => img.width !== width || img.height !== height)) throw new Error("the images must have one size");
    this.counters = newCounters();
    const start = performance.now();
    const times = [];
    times.gpu = [];
    const u = GPUBufferUsage;

    // The images one after the other, each slot aligned for binding at an offset.
    const bytes = width * height * 4;
    const slotBytes = Math.ceil(bytes / 256) * 256;
    const limit = device.limits.maxStorageBufferBindingSize;
    if (slotBytes * n > limit) throw new Error(`${n} images of ${width} x ${height} need ${slotBytes * n} bytes; this GPU binds at most ${limit}`);
    const all = this.#keep("images", slotBytes * n, u.STORAGE | u.COPY_DST);
    const slot = (k) => ({ buffer: all, offset: k * slotBytes, size: bytes });

    const frame = frameLayout(P, images[0], images[1]);
    const bufs = this.#buffers(frame, images[0], images[1], { inputs: false });
    this.#writeFrame(bufs.frame, frame);
    const encoder = device.createCommandEncoder({ label: "features" });
    images.forEach((img, k) => {
      this.counters.uploadedBytes += bytes;
      if (img.placed) encoder.copyBufferToBuffer(img.placed, 0, all, k * slotBytes, align4(bytes));
      else device.queue.writeBuffer(all, k * slotBytes, img.rgba.subarray(0, bytes));
    });

    // Each pair's result goes to its place in one buffer before the next
    // pair's passes overwrite it.
    const resultBytes = (P.resultHeader + 4 * P.maxKeypoints) * 4;
    const results = this.#keep("pair results", resultBytes * (n - 1), u.STORAGE | u.COPY_DST | u.COPY_SRC);
    const timer = this.#timer(7 * (n - 1));
    for (let i = 0; i + 1 < n; ++i) {
      encoder.clearBuffer(bufs.state);
      encoder.clearBuffer(bufs.hist);
      encoder.clearBuffer(bufs.claimed);
      this.#encodeFeatures(encoder, timer, { ...bufs, rgbaA: slot(i), rgbaB: slot(i + 1) }, frame);
      encoder.copyBufferToBuffer(bufs.result, 0, results, i * resultBytes, resultBytes);
    }
    const reads = [{ src: results, size: resultBytes * (n - 1) }];
    if (timer) {
      encoder.resolveQuerySet(timer.set, 0, timer.labels.length * 2, timer.resolve, 0);
      reads.push({ src: timer.resolve, size: timer.labels.length * 16 });
    }
    let t = performance.now();
    const out = await this.#submitAndRead(encoder, reads);
    this.counters.waits += 1;
    this.counters.downloadedBytes += resultBytes * (n - 1);
    times.push({ label: "GPU: stages 1 to 5, every pair (+ readback)", ms: performance.now() - t });
    if (timer) times.gpu.push(...GpuStitcher.#gpuTimes(timer, out[1]));

    t = performance.now();
    const words = new Uint32Array(out[0].slice().buffer);
    const pairs = [];
    let refine = 0;
    for (let i = 0; i + 1 < n; ++i) {
      const result = words.subarray((i * resultBytes) / 4, ((i + 1) * resultBytes) / 4);
      if (result[V5.R_FLAGS] & 1) throw new Error("RANSAC drew more random numbers than were uploaded");
      const pair = stitch.refinePair(i, result);
      refine += pair.ms;
      pairs.push(pair.inliers);
    }
    const solved = pairs.every((inliers) => inliers > 0) ? stitch.solveMany(images) : { ms: 0, mosaic: null };
    times.push({ label: "CPU: refits + cameras + gains", ms: performance.now() - t });
    this.last = { bufs, many: true };
    // cpu: the steps run in WebAssembly, in ms, as run()'s: setup is the cameras, canvas and gains.
    const run = { pairs, mosaic: solved.mosaic, cpu: { refine, setup: solved.ms }, times, panorama: null };
    if (!solved.mosaic) {
      run.total = performance.now() - start;
      run.counters = { ...this.counters };
      return run;
    }

    const { canvas: c, views: v, sin, cos } = solved.mosaic;
    const job = new ArrayBuffer(48);
    new Uint32Array(job).set([c.width, c.height]);
    new Int32Array(job).set([c.x0, c.y0], 2);
    new Uint32Array(job).set([n, width, height, slotBytes / 4], 4);
    new Float32Array(job).set([c.f, Infinity], 8);
    const jobBuffer = this.#keep("warp many", 48, u.UNIFORM | u.COPY_DST);
    device.queue.writeBuffer(jobBuffer, 0, job);
    // View: the matrix's three rows, padded to 4 floats; the gain in the first row's.
    const viewData = new Float32Array(n * 12);
    for (let k = 0; k < n; ++k) {
      for (let r = 0; r < 3; ++r) viewData.set(v.subarray(k * 10 + r * 3, k * 10 + r * 3 + 3), k * 12 + r * 4);
      viewData[k * 12 + 3] = v[k * 10 + 9];
    }
    const viewBuffer = this.#keep("views", viewData.byteLength, u.STORAGE | u.COPY_DST);
    device.queue.writeBuffer(viewBuffer, 0, viewData);
    const trigBytes = c.width * 8;
    const trig = this.#keep("trig", trigBytes, u.STORAGE | u.COPY_DST);
    device.queue.writeBuffer(trig, 0, sin);
    device.queue.writeBuffer(trig, c.width * 4, cos);
    this.counters.uploadedBytes += trigBytes + viewData.byteLength;

    const pixels = c.width * c.height;
    const canvas = this.#keep("canvas", pixels * 4, u.STORAGE | u.COPY_SRC);
    const timer2 = this.#timer(1);
    const encoder2 = device.createCommandEncoder({ label: "warp" });
    const pass = this.#pass(encoder2, timer2, "6 warp + blend");
    pass.setPipeline(this.pipelines.warpMany);
    pass.setBindGroup(
      0,
      this.#bind("warpMany", "warp many", [
        jobBuffer,
        { buffer: all, offset: 0, size: slotBytes * n },
        { buffer: viewBuffer, offset: 0, size: viewData.byteLength },
        { buffer: trig, offset: 0, size: trigBytes },
        { buffer: canvas, offset: 0, size: pixels * 4 },
      ]),
    );
    this.#dispatch(pass, ...groupsFor(pixels, PIXEL_GROUP));
    pass.end();
    t = performance.now();
    const out2 = await this.#readPanorama(encoder2, canvas, pixels * 4, timer2);
    times.push({ label: "GPU: warp + blend (+ readback)", ms: performance.now() - t });
    if (timer2) times.gpu.push(...GpuStitcher.#gpuTimes(timer2, out2.timerBytes));

    run.panorama = { width: c.width, height: c.height, rgba: out2.rgba, release: out2.release };
    run.total = performance.now() - start;
    run.counters = { ...this.counters };
    return run;
  }

  /**
   * What the last run left on the GPU, for the page and the tests (not part of
   * a run): its keypoints and matches go to the WebAssembly module, where V0's
   * are compared; the descriptors are returned. With hypotheses, also RANSAC's
   * samples and hypotheses.
   */
  async readDiagnostics({ hypotheses = false } = {}) {
    const { P, last } = this;
    if (!last) throw new Error("no run to read");
    if (last.many) throw new Error("the last run stitched more than two images: compare its pairs with stitch.pair()");
    const { bufs, result } = last;
    const lens = [result[V5.R_KEYPOINTS], result[V5.R_KEYPOINTS + 1]];
    const n = result[V5.R_COUNT];
    const kpBytes = V5.KEYPOINT_WORDS * 4;
    const descBytes = P.descriptorWords * 4;
    const reads = [
      { src: bufs.kps, size: lens[0] * kpBytes },
      { src: bufs.kps, offset: P.maxKeypoints * kpBytes, size: lens[1] * kpBytes },
      { src: bufs.desc, size: lens[0] * descBytes },
      { src: bufs.desc, offset: P.maxKeypoints * descBytes, size: lens[1] * descBytes },
      { src: bufs.matches, size: n * 12 },
    ];
    if (hypotheses) reads.push({ src: bufs.samples, size: P.ransacIterations * 16 }, { src: bufs.hyps, size: P.ransacIterations * V5.HYPOTHESIS_WORDS * 4 });
    const out = await this.#submitAndRead(this.device.createCommandEncoder({ label: "diagnostics" }), reads, "diagnostics readback");
    for (let i = 0; i < 2; ++i) this.stitch.setKeypoints(i, out[i], lens[i]);
    this.stitch.setMatches(out[4], n);
    const d = { descriptors: [out[2].slice(), out[3].slice()], result };
    if (hypotheses) {
      d.samples = new Uint32Array(out[5].slice().buffer);
      d.hypotheses = new Uint32Array(out[6].slice().buffer);
    }
    return d;
  }

  destroy() {
    for (const k of Object.values(this.kept)) k.buffer.destroy();
    for (const t of Object.values(this.timers)) {
      t.set.destroy();
      t.resolve.destroy();
    }
    this.kept = {};
    this.timers = {};
    this.tables.destroy();
    this.levelJobs.destroy();
    this.stream.destroy();
  }
}
