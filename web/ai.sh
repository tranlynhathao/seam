#!/bin/sh -e

# Panorama stitcher, web version.
# Puts the inpainting model and ONNX Runtime Web in web/dist/ai/, where the demo's
# "AI" edges load them from: MI-GAN's ONNX pipeline, downloaded and checked
# against its SHA-256, and ONNX Runtime Web's files from web/node_modules (npm ci).
#
# Authors: Tran Ly Nhat Hao
# Sources and references:
#   - MI-GAN, github.com/Picsart-AI-Research/MI-GAN (MIT, code and weights); the
#     ONNX pipeline is published at huggingface.co/andraniksargsyan/migan.
#   - ONNX Runtime Web, npmjs.com/package/onnxruntime-web (MIT).

# Run from anywhere: paths are from the repository root.

cd "$(dirname "$0")/.."
out=web/dist/ai
model=migan_pipeline_v2.onnx
url=https://huggingface.co/andraniksargsyan/migan/resolve/main/$model
sha256=6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b
ort=web/node_modules/onnxruntime-web/dist

test -d "$ort" || {
  echo "$ort is missing: run npm ci in web/ first" >&2
  exit 1
}
mkdir -p "$out"

check() {
  if command -v sha256sum >/dev/null; then sum=$(sha256sum "$1"); else sum=$(shasum -a 256 "$1"); fi
  test "${sum%% *}" = "$sha256"
}

if ! test -f "$out/$model" || ! check "$out/$model"; then
  curl -fsSL --retry 3 -o "$out/$model.part" "$url"
  check "$out/$model.part" || {
    echo "$model does not have the expected SHA-256" >&2
    rm -f "$out/$model.part"
    exit 1
  }
  mv "$out/$model.part" "$out/$model"
fi

# The WebGPU build (with its WebAssembly fallback) and the WebAssembly-only one.
for f in ort.webgpu.min.mjs ort-wasm-simd-threaded.asyncify.mjs ort-wasm-simd-threaded.asyncify.wasm \
  ort.wasm.min.mjs ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  cp "$ort/$f" "$out/"
done
cp web/ai/MI-GAN-LICENSE.txt web/ai/onnxruntime-LICENSE.txt "$out/"

du -sh "$out"
