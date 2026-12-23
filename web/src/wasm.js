// Panorama stitcher, web version.
// Loads stitch.wasm and wraps its functions (web/wasm/api.cpp).
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - WebAssembly JavaScript Interface, https://webassembly.github.io/spec/js-api/
//   - WASI preview 1, https://github.com/WebAssembly/WASI/blob/main/legacy/preview1/docs.md (the
//     four functions the module imports)

// The module is standalone: it imports a clock, a way to print, and a note that
// its memory grew. Nothing here depends on a browser, so the tests run it in Node.

export const STAGES = ["preprocess", "detect", "describe", "match", "ransac", "setup", "warp"];
export const PROJECTIONS = ["none", "cylindrical", "planar"];

/** Compiles the module once; instances are cheap to make from it. */
export async function compileStitch(source) {
  if (source instanceof WebAssembly.Module) return source;
  if (typeof Response !== "undefined" && source instanceof Response) {
    // compileStreaming needs the application/wasm type; fall back to the bytes.
    const copy = source.clone();
    try {
      return await WebAssembly.compileStreaming(source);
    } catch {
      return WebAssembly.compile(await copy.arrayBuffer());
    }
  }
  return WebAssembly.compile(source);
}

export class Stitch {
  /** @param {WebAssembly.Module} module */
  static async create(module) {
    const self = new Stitch();
    const text = new TextDecoder();
    let line = "";
    const imports = {
      env: { emscripten_notify_memory_growth() {} },
      wasi_snapshot_preview1: {
        clock_time_get(_id, _precision, out) {
          new DataView(self.memory.buffer).setBigUint64(out, BigInt(Math.round(performance.now() * 1e6)), true);
          return 0;
        },
        fd_write(_fd, iov, count, written) {
          const view = new DataView(self.memory.buffer);
          let total = 0;
          for (let i = 0; i < count; ++i) {
            const ptr = view.getUint32(iov + i * 8, true);
            const len = view.getUint32(iov + i * 8 + 4, true);
            line += text.decode(new Uint8Array(self.memory.buffer, ptr, len).slice());
            total += len;
          }
          const end = line.lastIndexOf("\n");
          if (end >= 0) {
            console.warn(line.slice(0, end));
            line = line.slice(end + 1);
          }
          view.setUint32(written, total, true);
          return 0;
        },
        fd_close: () => 0,
        fd_seek: () => 70, // ESPIPE
      },
    };
    const instance = await WebAssembly.instantiate(module, imports);
    self.x = instance.exports;
    self.memory = self.x.memory;
    self.x._initialize();
    self.scratch = self.x.st_alloc(64);
    self.params = JSON.parse(self.string(self.x.st_params_json()));
    self.tables = {
      angleBoundaries: new Int32Array(self.table(0).slice().buffer),
      briefPatterns: new Int8Array(self.table(1).slice().buffer),
    };
    return self;
  }

  // Views are made on demand: growing the memory replaces its buffer.
  u8(ptr, len) {
    return new Uint8Array(this.memory.buffer, ptr, len);
  }
  u32(ptr, len) {
    return new Uint32Array(this.memory.buffer, ptr, len);
  }
  f32(ptr, len) {
    return new Float32Array(this.memory.buffer, ptr, len);
  }
  f64(ptr, len) {
    return new Float64Array(this.memory.buffer, ptr, len);
  }

  string(ptr) {
    const bytes = new Uint8Array(this.memory.buffer);
    let end = ptr;
    while (bytes[end]) ++end;
    return new TextDecoder().decode(bytes.slice(ptr, end));
  }

  table(id) {
    const ptr = this.x.st_table(id, this.scratch);
    return this.u8(ptr, this.u32(this.scratch, 1)[0]);
  }

  alloc(size) {
    const ptr = this.x.st_alloc(size);
    if (!ptr) throw new Error(`out of memory (${size} bytes)`);
    return ptr;
  }

  free(ptr) {
    this.x.st_free(ptr);
  }

  /** Copies bytes into the module's memory. Release with free(). */
  put(bytes) {
    const ptr = this.alloc(bytes.byteLength);
    this.u8(ptr, bytes.byteLength).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    return ptr;
  }

  /**
   * Decodes a JPEG or PNG as the native program does (stb_image).
   * @returns {{width: number, height: number, rgb: number}} rgb is a pointer; release with free().
   */
  decode(bytes) {
    const data = this.put(bytes);
    const rgb = this.x.st_decode(data, bytes.byteLength, this.scratch);
    this.free(data);
    if (!rgb) throw new Error("the image can't be decoded");
    const [width, height] = this.u32(this.scratch, 2);
    return { width, height, rgb };
  }

  /** An image from RGBA pixels (a canvas's ImageData). Release rgb with free(). */
  fromRgba(rgba, width, height) {
    const pixels = width * height;
    const src = this.put(rgba);
    const rgb = this.alloc(pixels * 3);
    this.x.st_rgba_to_rgb(src, pixels, rgb);
    this.free(src);
    return { width, height, rgb };
  }

  /** The image as one RGBA word per pixel, copied out of the module's memory. */
  toRgba(image) {
    const pixels = image.width * image.height;
    const dst = this.alloc(pixels * 4);
    this.x.st_rgb_to_rgba(image.rgb, pixels, dst);
    const out = this.u8(dst, pixels * 4).slice();
    this.free(dst);
    return out;
  }

  /**
   * V0 on a pair: every stage on the CPU. The results stay in the module until
   * the next run or releaseV0().
   */
  runV0(a, b) {
    const projection = this.x.st_v0_run(a.rgb, a.width, a.height, b.rgb, b.width, b.height);
    const ms = Array.from(this.f64(this.x.st_v0_ms(), STAGES.length));
    const out = { projection: PROJECTIONS[projection], ms, total: ms.reduce((s, t) => s + t, 0), panorama: null };
    if (projection) {
      const rgb = this.x.st_v0_panorama(this.scratch);
      const [width, height] = this.u32(this.scratch, 2);
      out.panorama = { width, height, rgb };
    }
    return out;
  }

  releaseV0() {
    this.x.st_v0_release();
  }

  // One list of a stage's results, as a copy. `which` is "v0" or "gpu".
  #list(fn, size, ...args) {
    const ptr = fn(...args, this.scratch);
    const len = this.u32(this.scratch, 1)[0];
    return { len, bytes: ptr ? this.u8(ptr, len * size).slice() : new Uint8Array(0) };
  }

  keypoints(which, image) {
    return this.#list(this.x[`st_${which}_keypoints`], this.params.keypointSize, image);
  }

  descriptors(which, image) {
    return this.#list(this.x[`st_${which}_descriptors`], this.params.descriptorWords * 4, image);
  }

  matches(which) {
    return this.#list(this.x[`st_${which}_matches`], this.params.matchSize);
  }

  homography(which) {
    const ptr = this.x[`st_${which}_homography`](this.scratch);
    const inliers = this.u32(this.scratch, 1)[0];
    return { inliers, h: ptr ? Array.from(this.f32(ptr, 9)) : null };
  }

  /**
   * RANSAC's random numbers: the first `count` outputs of the generator V0 draws
   * its samples from, as (low, high) 32-bit words.
   */
  ransacStream(count) {
    return this.u32(this.x.st_ransac_stream(count), count * 2).slice();
  }

  /**
   * Stage 5's end and stage 6a for V5: the refit of the best hypothesis the GPU
   * found, then the projection. `result` is V5's result buffer (Uint32Array).
   */
  refine(result, a, b) {
    const ptr = this.put(result);
    const msPtr = this.alloc(16);
    const projection = this.x.st_gpu_refine(ptr, a.width, a.height, b.width, b.height, msPtr);
    const ms = Array.from(this.f64(msPtr, 2));
    this.free(ptr);
    this.free(msPtr);
    return this.#mapping(projection, ms);
  }

  /**
   * For the tests: V0's RANSAC hypotheses on the correspondences of V5's result
   * buffer, 11 words each (valid, 9 floats, inliers); empty with fewer than 4.
   */
  testHypotheses(result) {
    const ptr = this.put(result);
    const out = this.alloc(this.params.ransacIterations * 11 * 4);
    const n = this.x.st_test_hypotheses(ptr, out);
    const words = this.u32(out, n * 11).slice();
    this.free(ptr);
    this.free(out);
    return words;
  }

  // ---- The CPU parts of V1 to V4 ----

  /** Keypoints a GPU version found: `bytes` holds `len` Keypoint records. */
  setKeypoints(image, bytes, len) {
    const ptr = this.put(bytes.subarray(0, len * this.params.keypointSize));
    this.x.st_gpu_set_keypoints(image, ptr, len);
    this.free(ptr);
  }

  /**
   * V1's stage 3 on the CPU: V0's describe on the blurred levels (Uint8Arrays,
   * level 0 first) of an image of width x height.
   */
  describe(image, levels, width, height) {
    const total = levels.reduce((s, l) => s + l.byteLength, 0);
    const ptr = this.alloc(Math.max(1, total));
    let at = ptr;
    for (const l of levels) {
      this.u8(at, l.byteLength).set(l);
      at += l.byteLength;
    }
    const n = this.x.st_gpu_describe(image, ptr, width, height);
    this.free(ptr);
    return n;
  }

  /** V1's stage 4 on the CPU: V0's match on those descriptors. */
  match() {
    return this.x.st_gpu_match();
  }

  /** Matches a GPU version found: `bytes` holds `len` Match records. */
  setMatches(bytes, len) {
    const ptr = this.put(bytes.subarray(0, len * this.params.matchSize));
    this.x.st_gpu_set_matches(ptr, len);
    this.free(ptr);
  }

  /** Stages 5 and 6a on the keypoints and matches set: V0's RANSAC, then the projection. */
  ransac(a, b) {
    const msPtr = this.alloc(16);
    const projection = this.x.st_gpu_ransac(a.width, a.height, b.width, b.height, msPtr);
    const ms = Array.from(this.f64(msPtr, 2));
    this.free(msPtr);
    return this.#mapping(projection, ms);
  }

  #mapping(projection, ms) {
    const out = { projection: PROJECTIONS[projection], ms, mapping: null };
    if (!projection) return out;
    const m = this.x.st_gpu_mapping();
    const view = new DataView(this.memory.buffer, m, 68);
    const mapping = {
      x0: view.getInt32(0, true),
      y0: view.getInt32(4, true),
      width: view.getUint32(8, true),
      height: view.getUint32(12, true),
      f: view.getFloat32(16, true),
      centerX: view.getFloat32(20, true),
      centerY: view.getFloat32(24, true),
      m: new Float32Array(this.memory.buffer.slice(m + 32, m + 68)),
      sin: null,
      cos: null,
    };
    if (projection === 1) {
      mapping.sin = this.f32(this.x.st_gpu_sin(), mapping.width).slice();
      mapping.cos = this.f32(this.x.st_gpu_cos(), mapping.width).slice();
    }
    out.mapping = mapping;
    return out;
  }

  // ---- More than two images ----

  /**
   * V0 on three or more images ({ width, height, rgb }) of one size, left to
   * right. The results stay in the module until the next run or releaseMany(0).
   */
  runManyV0(images) {
    const ptrs = this.put(new Uint32Array(images.map((img) => img.rgb)));
    const ok = this.x.st_many_v0_run(ptrs, images.length, images[0].width, images[0].height) === 1;
    this.free(ptrs);
    const ms = Array.from(this.f64(this.x.st_many_ms(), STAGES.length));
    const out = { ok, ms, total: ms.reduce((s, t) => s + t, 0), panorama: null };
    if (ok) {
      const rgb = this.x.st_many_panorama(this.scratch);
      const [width, height] = this.u32(this.scratch, 2);
      out.panorama = { width, height, rgb };
    }
    return out;
  }

  /**
   * V5's end of stage 5 for neighbour pair i: the refit of the best hypothesis
   * in its result buffer (Uint32Array). Pair 0 starts a new run.
   */
  refinePair(i, result) {
    const ptr = this.put(result);
    const msPtr = this.alloc(8);
    const inliers = this.x.st_many_gpu_pair(i, ptr, msPtr);
    const ms = this.f64(msPtr, 1)[0];
    this.free(ptr);
    this.free(msPtr);
    return { inliers, ms };
  }

  /**
   * V5's cameras, canvas and gains from the pairs refitted above, on its RGBA
   * images ({ width, height, rgba }). Returns the mosaic, or null.
   */
  solveMany(images) {
    const ptrs = images.map((img) => this.put(img.rgba.subarray(0, img.width * img.height * 4)));
    const list = this.put(new Uint32Array(ptrs));
    const msPtr = this.alloc(8);
    const ok = this.x.st_many_gpu_solve(list, images.length, images[0].width, images[0].height, msPtr) === 1;
    const ms = this.f64(msPtr, 1)[0];
    for (const p of [...ptrs, list, msPtr]) this.free(p);
    return { ms, mosaic: ok ? this.mosaic(1) : null };
  }

  /**
   * Neighbour pair i of the last many-image run: its correspondences (16-byte
   * records: a's x, y, b's x, y), and its homography's inliers and 9 floats.
   * `which` is 0 for V0, 1 for V5.
   */
  pair(which, i) {
    const info = this.alloc(40);
    const ptr = this.x.st_many_pair(which, i, this.scratch, info);
    const len = this.u32(this.scratch, 1)[0];
    const words = this.u32(info, 10).slice();
    this.free(info);
    return {
      len,
      bytes: ptr ? this.u8(ptr, len * 16).slice() : new Uint8Array(0),
      inliers: words[0],
      h: words[0] ? Array.from(new Float32Array(words.buffer, 4, 9)) : null,
    };
  }

  /**
   * The canvas, cameras and gains of the last many-image run, or null:
   * canvas { x0, y0, width, height, f, images }, views (10 floats per image:
   * MosaicMapping's matrix, then the gain), rotations (9 floats per image) and
   * the columns' sin and cos.
   */
  mosaic(which) {
    const c = this.x.st_many_canvas(which);
    if (!c) return null;
    const view = new DataView(this.memory.buffer, c, 24);
    const canvas = {
      x0: view.getInt32(0, true),
      y0: view.getInt32(4, true),
      width: view.getUint32(8, true),
      height: view.getUint32(12, true),
      f: view.getFloat32(16, true),
      images: view.getUint32(20, true),
    };
    return {
      canvas,
      views: this.f32(this.x.st_many_views(which), canvas.images * 10).slice(),
      rotations: this.f32(this.x.st_many_rotations(which), canvas.images * 9).slice(),
      sin: this.f32(this.x.st_many_sin(which), canvas.width).slice(),
      cos: this.f32(this.x.st_many_cos(which), canvas.width).slice(),
    };
  }

  releaseMany(which) {
    this.x.st_many_release(which);
  }

  /**
   * The largest rectangle the photos cover in a panorama (src/frame.h), from
   * its RGB or RGBA bytes.
   * @returns {{x: number, y: number, width: number, height: number}} empty if no pixel is covered.
   */
  cropRect(pixels, width, height) {
    const stride = pixels.length / (width * height);
    const ptr = this.put(pixels);
    this.x.st_crop_rect(ptr, width, height, stride, this.scratch);
    this.free(ptr);
    const [x, y, w, h] = this.u32(this.scratch, 4);
    return { x, y, width: w, height: h };
  }

  /**
   * A panorama warped onto its bounding rectangle (src/rectangle.cpp), from its
   * RGB bytes. Null when it can't be done.
   * @returns {{width: number, height: number, rgb: Uint8Array, report: object} | null}
   */
  rectangle(rgb, width, height) {
    const ptr = this.put(rgb);
    const out = this.alloc(48);
    const result = this.x.st_rectangle(ptr, width, height, out);
    this.free(ptr);
    const f = this.u32(out, 12).slice();
    this.free(out);
    if (!result) return null;
    const [w, h, scale, workWidth, workHeight, seams, lines, linePieces, meshColumns, meshRows, unfilled, clamped] = f;
    const pixels = this.u8(result, w * h * 3).slice();
    this.free(result);
    return { width: w, height: h, rgb: pixels, report: { scale, workWidth, workHeight, seams, lines, linePieces, meshColumns, meshRows, unfilled, clamped } };
  }

  /** How the GPU's panorama (RGBA bytes) differs from V0's (a pointer to RGB). */
  compare(rgba, rgb, pixels) {
    const ptr = this.put(rgba);
    this.x.st_compare(ptr, rgb, pixels, this.scratch);
    this.free(ptr);
    const [bytes, largest, differingPixels] = this.u32(this.scratch, 3);
    return { bytes, largest, pixels: differingPixels };
  }
}
