#!/bin/sh -e

# Panorama stitcher, web version.
# Assembles the static site in build/site: the demo page, its modules, the
# WebAssembly module, the inpainting model and ONNX Runtime Web, the font and the
# sample photos. Serve that folder as it is.
#
# Authors: Tran Ly Nhat Hao

# Run web/build.sh and web/ai.sh first. Run from anywhere: paths are from the repository root.

cd "$(dirname "$0")/.."
out=build/site

test -f web/dist/stitch.wasm || {
  echo "web/dist/stitch.wasm is missing: run web/build.sh first" >&2
  exit 1
}

test -f web/dist/ai/migan_pipeline_v2.onnx || {
  echo "web/dist/ai is missing: run web/ai.sh first" >&2
  exit 1
}

rm -rf "$out"
mkdir -p "$out/src" "$out/dist" "$out/thumbs" "$out/samples" "$out/fonts"

# The page reads the photos from samples/ here instead of the repository's test-images/.
sed 's|data-samples="../test-images/"|data-samples="samples/"|' web/index.html >"$out/index.html"
grep -q 'data-samples="samples/"' "$out/index.html" || {
  echo "web/index.html no longer has data-samples=\"../test-images/\"" >&2
  exit 1
}

cp web/src/*.js web/src/*.css "$out/src/"
cp web/dist/stitch.wasm "$out/dist/"
cp -R web/dist/ai "$out/dist/"
cp web/thumbs/*.jpg "$out/thumbs/"
cp web/fonts/archivo.woff2 web/fonts/OFL.txt "$out/fonts/"
for size in small medium large; do
  mkdir -p "$out/samples/$size"
  cp test-images/$size/img*.jpg "$out/samples/$size/"
done
cp test-images/SOURCES.md "$out/samples/"
touch "$out/.nojekyll"

du -sh "$out"
