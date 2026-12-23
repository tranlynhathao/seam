#!/bin/sh -e

# Panorama stitcher, web version.
# Stitches every sample pair with the native V0, whole and warped to fill its
# rectangle (--rectangle): the references web/test/v0.mjs compares with.
#
# Authors: Tran Ly Nhat Hao
# Sources and references:
#   - None.

#   web/test/references.sh <out_dir> [small|medium|large ...]

cd "$(dirname "$0")/../.."
out="$1"
shift
[ -n "$out" ] || { echo "usage: web/test/references.sh <out_dir> [sizes...]" >&2; exit 1; }
mkdir -p "$out"
for size in ${@:-small medium large}; do
  for a in 1 3 5; do
    b=$((a + 1))
    build/stitch_v0 "test-images/$size/img$a.jpg" "test-images/$size/img$b.jpg" "$out/$size$a$b.png" --version 0
    build/stitch_v0 "test-images/$size/img$a.jpg" "test-images/$size/img$b.jpg" "$out/$size$a$b-fill.png" --version 0 --runs 1 --rectangle
  done
done
