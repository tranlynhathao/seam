#!/bin/sh -e

# Panorama stitcher, web version.
# Makes the test sequences of web/test/many.mjs from the test photos, and the
# panoramas the native V0 makes of them.
#
# Authors: Tran Ly Nhat Hao
# Sources and references:
#   - None.

#   web/test/views.sh <out_dir>
#
# Needs build/make_views and build/stitch_v0 (web/test/build_native.sh). Each
# set is a camera turning about its centre in front of one photo
# (tools/make_views.cpp); <out_dir> gets <set>/1.png, 2.png, ... and <set>.png,
# the native V0's panorama.

cd "$(dirname "$0")/../.."
out="$1"
[ -n "$out" ] || { echo "usage: web/test/views.sh <out_dir>" >&2; exit 1; }

# set photo width height f f_photo views...
make_set() {
  name="$1" photo="$2" w="$3" h="$4" f="$5" fp="$6"
  shift 6
  mkdir -p "$out/$name"
  build/make_views "$photo" "$out/$name/" "$w" "$h" "$f" "$fp" "$@"
  i=1
  files=""
  for _ in "$@"; do
    files="$files $out/$name/$i.png"
    i=$((i + 1))
  done
  # shellcheck disable=SC2086 # one argument per file
  build/stitch_v0 $files "$out/$name.png" --version 0 --runs 1
}

# Four views panning right, slightly tilted and rolled.
make_set pan4 test-images/large/img1.jpg 1280 720 1100 1400 -21:2:1 -7:1:0 7:2:-1 21:1:1
# Five views with different exposures.
make_set exposure5 test-images/large/img5.jpg 1280 720 1000 1200 -24:0:0:1.15 -12:0:0:0.9 0:0:0 12:0:0:1.2 24:0:0:0.85
# Three portrait views.
make_set portrait3 test-images/large/img3.jpg 720 1280 1000 1100 -16:-2:0 0:0:1 16:2:0
