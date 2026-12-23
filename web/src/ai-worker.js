// Panorama stitcher, web version.
// Paints a panorama's empty edges with MI-GAN (web/src/inpaint.js), off the
// main thread, through ONNX Runtime Web: on the GPU (WebGPU) when the browser
// has one, else on the CPU (WebAssembly).
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - A. Sargsyan, S. Navasardyan, X. Xu and H. Shi, "MI-GAN: A Simple Baseline
//     for Image Inpainting on Mobile Devices", ICCV 2023, pp. 7335-7345;
//     github.com/Picsart-AI-Research/MI-GAN (MIT, code and weights), whose
//     migan_pipeline_v2.onnx this loads.
//   - ONNX Runtime Web, github.com/microsoft/onnxruntime (MIT).

// Messages in: { id, ortUrl, modelUrl, panorama: { width, height, rgb } }, where
// ortUrl is the folder holding ONNX Runtime Web's files.
// Messages out: { id, progress: { done, total } } while it paints, then
// { id, result: { width, height, rgb, painted, windows, ms, backend } } or
// { id, error }. painted is one byte per pixel, 1 where the model painted.

import { emptyPixels, paintEdges } from "./inpaint.js";

let model = null;

// The model, loaded once: the WebGPU build of ONNX Runtime when an adapter is
// there, else its smaller WebAssembly-only build.
async function ready(ortUrl, modelUrl) {
  if (model) return model;
  model = (async () => {
    const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
    const base = new URL(ortUrl, self.location.href);
    const ort = await import(new URL(adapter ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs", base).href);
    ort.env.wasm.wasmPaths = base.href;
    // Pages is served without cross-origin isolation, so one thread.
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const response = await fetch(modelUrl);
    if (!response.ok) throw new Error(`the model could not be downloaded (${response.status})`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    let error = null;
    for (const backend of adapter ? ["webgpu", "wasm"] : ["wasm"]) {
      try {
        // Errors only: its warning that some small ops stay on the CPU would show as a console error.
        const session = await ort.InferenceSession.create(bytes, { executionProviders: [backend], logSeverityLevel: 3 });
        return { ort, session, backend };
      } catch (e) {
        error = e;
      }
    }
    throw error;
  })();
  return model.catch((e) => {
    model = null;
    throw e;
  });
}

self.onmessage = async ({ data }) => {
  const { id, ortUrl, modelUrl, panorama } = data;
  try {
    const { ort, session, backend } = await ready(ortUrl, modelUrl);
    const paint = async (image, mask, w, h) => {
      const out = await session.run({
        image: new ort.Tensor("uint8", image, [1, 3, h, w]),
        mask: new ort.Tensor("uint8", mask, [1, 1, h, w]),
      });
      return out.result.data;
    };
    const t = performance.now();
    const painted = emptyPixels(panorama);
    const { rgb, windows } = await paintEdges(panorama, painted.slice(), paint, (done, total) =>
      self.postMessage({ id, progress: { done, total } }),
    );
    const result = { width: panorama.width, height: panorama.height, rgb, painted, windows, ms: performance.now() - t, backend };
    self.postMessage({ id, result }, [rgb.buffer, painted.buffer]);
  } catch (e) {
    self.postMessage({ id, error: e?.message ?? String(e) });
  }
};
