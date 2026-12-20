// Panorama stitcher, web version.
// What src/cuda_util.h gives the CUDA versions, for their WebGPU ports (V1 to V4):
// device buffers, the memory pool, copies and kernel launches, each counted so
// the page can show what a version does.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - W3C. WebGPU, https://www.w3.org/TR/webgpu/ (queue ordering, writeBuffer, mapAsync,
//     buffer zero-initialization)
//   - NVIDIA. CUDA C++ Programming Guide; CUDA Runtime API reference. (the semantics copied here)

// CUDA queues launches and copies on the default stream and runs them in order;
// cudaMemcpy back to the host waits for everything before it. Here launches and
// copies are recorded in order and submitted together, and a download submits
// what is recorded, then waits for the GPU (mapAsync): the same order and the
// same waits. A launch's arguments go to a uniform slot of their own.

const SLOT = 512; // bytes of arguments per launch (minUniformBufferOffsetAlignment is at most 256)
const MAX_GROUPS = 65535;
const ROW = 32768; // workgroups per row of a two-dimensional dispatch

const align4 = (n) => Math.max(4, Math.ceil(n / 4) * 4);

/** Blocks kept for the next request of exactly the same size, as BlockCache. */
export class BlockCache {
  #free = new Map();

  take(bytes) {
    return this.#free.get(bytes)?.pop() ?? null;
  }

  putBack(block, bytes) {
    if (!this.#free.has(bytes)) this.#free.set(bytes, []);
    this.#free.get(bytes).push(block);
  }

  destroy() {
    for (const blocks of this.#free.values()) for (const b of blocks) b.destroy();
    this.#free.clear();
  }
}

/**
 * Memory reused between runs (V3, V4). `pinned` holds the buffers the GPU
 * writes and the page reads directly, mappable ones, as page-locked host memory
 * does in CUDA.
 */
export class MemoryPool {
  device = new BlockCache();
  pinned = new BlockCache();

  destroy() {
    this.device.destroy();
    this.pinned.destroy();
  }
}

/** What one run did: what the page shows next to its time. */
export function newCounters() {
  return { launches: 0, waits: 0, allocations: 0, allocatedBytes: 0, uploadedBytes: 0, downloadedBytes: 0 };
}

/** An uninitialized device array, as DeviceBuffer. Release it, or it leaks. */
export class DeviceBuffer {
  constructor(rt, bytes) {
    this.rt = rt;
    this.bytes = align4(bytes);
    this.gpu = rt.pool?.device.take(this.bytes) ?? rt.createBuffer(this.bytes, STORAGE());
  }

  release() {
    if (!this.gpu) return;
    if (this.rt.pool) this.rt.pool.device.putBack(this.gpu, this.bytes);
    else this.rt.destroyLater(this.gpu);
    this.gpu = null;
  }
}

// Every use a device array has in CUDA. (A function: GPUBufferUsage only exists
// once WebGPU does.)
const STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

export class Runtime {
  /**
   * @param {GPUDevice} device
   * @param {Record<string, {pipeline: GPUComputePipeline, threads: number}>} kernels
   * @param {MemoryPool | null} pool where buffers come from; without one, each is created and destroyed
   */
  constructor(device, kernels, pool = null) {
    this.device = device;
    this.kernels = kernels;
    this.pool = pool;
    this.counters = newCounters();
    this.ops = [];
    this.args = [];
    this.params = null;
    this.paramsSize = 0;
    this.doomed = [];
  }

  // Counted as cudaMalloc and cudaMallocHost are: device arrays and pinned
  // memory. The buffers a download to the page's memory goes through are the
  // driver's business in CUDA, and aren't counted.
  createBuffer(bytes, usage, counted = true) {
    if (counted) {
      this.counters.allocations += 1;
      this.counters.allocatedBytes += bytes;
    }
    return this.device.createBuffer({ size: bytes, usage });
  }

  /** A device array of `bytes` bytes. */
  buffer(bytes) {
    return new DeviceBuffer(this, bytes);
  }

  // Destroyed after the next submit: recorded work may still use it.
  destroyLater(buffer) {
    this.doomed.push(buffer);
    if (this.ops.length === 0) this.#destroyDoomed();
  }

  #destroyDoomed() {
    for (const b of this.doomed) b.destroy();
    this.doomed = [];
  }

  /**
   * Launches kernel(args) on `blocks` workgroups, as launch(). `bindings` are
   * the kernel's buffers from binding 1 on: DeviceBuffers, or
   * {buffer: DeviceBuffer, offset, size} for part of one.
   * @param {ArrayLike<number> | Uint32Array} args the kernel's Args, as 32-bit words
   */
  launch(kernel, blocks, args, bindings) {
    if (blocks === 0) return;
    const words = new Uint32Array(SLOT / 4);
    words.set(args instanceof Uint32Array ? args : Uint32Array.from(args, (v) => v >>> 0));
    const groups = blocks <= MAX_GROUPS ? [blocks, 1] : [ROW, Math.ceil(blocks / ROW)];
    // The GPU buffers now: a DeviceBuffer may be released before the submit.
    const resources = bindings.map((b) => (b instanceof DeviceBuffer ? { buffer: b.gpu } : { buffer: b.buffer.gpu, offset: b.offset, size: b.size }));
    this.ops.push({ kind: "launch", kernel, slot: this.args.length, groups, resources });
    this.args.push(words);
    this.counters.launches += 1;
  }

  /** One thread per item, as launch_per_item: kernel(n, ...) on enough workgroups for n. */
  launchPerItem(kernel, n, args, bindings) {
    if (n === 0) return;
    this.launch(kernel, Math.ceil(n / this.kernels[kernel].threads), args, bindings);
  }

  /** One thread per word of n bytes: the kernels that write a grayscale image. */
  launchPerWord(kernel, n, args, bindings) {
    this.launchPerItem(kernel, Math.ceil(n / 4), args, bindings);
  }

  /** cudaMemset of `words` words to 0, as clear(): a launch. */
  clear(buffer, words) {
    this.launchPerItem("clear", words, [words], [buffer]);
  }

  /** cudaMemcpy to the device from memory the page owns; a multiple of 4 bytes. */
  upload(buffer, data, offset = 0) {
    this.flush(); // so that nothing recorded before sees the new data
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    this.device.queue.writeBuffer(buffer.gpu, offset, bytes);
    this.counters.uploadedBytes += bytes.byteLength;
  }

  /** A copy on the GPU: from a placed input (V3's page-locked images) to a device array. */
  copy(src, dst, bytes) {
    this.ops.push({ kind: "copy", src, dst: dst.gpu, bytes: align4(bytes) });
    this.counters.uploadedBytes += bytes;
  }

  /**
   * cudaMemcpy back to the page: submits everything recorded, waits for it, and
   * returns the bytes. With `pinned` and a pool, the bytes stay in a mapped
   * buffer from the pool, which goes back there on release(): no copy, as
   * page-locked memory. Otherwise they are copied out of a new mapped buffer,
   * which is destroyed, as a copy to pageable memory goes through the driver's.
   * @returns {Promise<{bytes: Uint8Array, release: () => void}>}
   */
  async download(buffer, bytes, offset = 0, pinned = false) {
    const size = align4(bytes);
    const pool = pinned ? this.pool : null;
    const staging = pool?.pinned.take(size) ?? this.createBuffer(size, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, Boolean(pool));
    this.ops.push({ kind: "copy", src: buffer.gpu, srcOffset: offset, dst: staging, bytes: size });
    this.flush();
    await staging.mapAsync(GPUMapMode.READ, 0, size);
    this.counters.waits += 1;
    this.counters.downloadedBytes += bytes;
    if (pool) {
      const view = new Uint8Array(staging.getMappedRange(0, size), 0, bytes);
      let released = false;
      return {
        bytes: view,
        release: () => {
          if (released) return;
          released = true;
          staging.unmap();
          pool.pinned.putBack(staging, size);
        },
      };
    }
    const out = new Uint8Array(staging.getMappedRange(0, size).slice(0, bytes));
    staging.unmap();
    staging.destroy();
    return { bytes: out, release: () => {} };
  }

  /** Submits everything recorded. */
  flush() {
    if (this.ops.length === 0) return;
    const { device } = this;
    const need = this.args.length * SLOT;
    if (need > this.paramsSize) {
      if (this.params) this.params.destroy();
      this.paramsSize = Math.max(need, 2 * this.paramsSize, 64 * SLOT);
      this.params = device.createBuffer({ label: "kernel arguments", size: this.paramsSize, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    if (this.args.length > 0) {
      const all = new Uint32Array((this.args.length * SLOT) / 4);
      this.args.forEach((w, k) => all.set(w, (k * SLOT) / 4));
      device.queue.writeBuffer(this.params, 0, all);
    }

    const encoder = device.createCommandEncoder();
    let pass = null;
    for (const op of this.ops) {
      if (op.kind === "copy") {
        if (pass) {
          pass.end();
          pass = null;
        }
        encoder.copyBufferToBuffer(op.src, op.srcOffset ?? 0, op.dst, 0, op.bytes);
        continue;
      }
      const k = this.kernels[op.kernel];
      pass ??= encoder.beginComputePass();
      pass.setPipeline(k.pipeline);
      const entries = [{ binding: 0, resource: { buffer: this.params, offset: op.slot * SLOT, size: SLOT } }];
      op.resources.forEach((resource, j) => entries.push({ binding: j + 1, resource }));
      pass.setBindGroup(0, device.createBindGroup({ layout: k.layout, entries }));
      pass.dispatchWorkgroups(op.groups[0], op.groups[1]);
    }
    if (pass) pass.end();
    device.queue.submit([encoder.finish()]);
    this.ops = [];
    this.args = [];
    this.#destroyDoomed();
  }

  /** Ends a run: submits what is left and drops the argument buffer. */
  finish() {
    this.flush();
    this.#destroyDoomed();
  }

  destroy() {
    this.finish();
    if (this.params) this.params.destroy();
    this.params = null;
    this.paramsSize = 0;
  }
}

/** Compiles every kernel of `sources` ({name: [code, threads]}). */
export async function compileKernels(device, sources) {
  const entries = Object.entries(sources);
  const pipelines = await Promise.all(
    entries.map(([name, [code]]) =>
      device.createComputePipelineAsync({ label: name, layout: "auto", compute: { module: device.createShaderModule({ label: name, code }), entryPoint: "main" } }),
    ),
  );
  return Object.fromEntries(entries.map(([name, [, threads]], k) => [name, { pipeline: pipelines[k], layout: pipelines[k].getBindGroupLayout(0), threads }]));
}
