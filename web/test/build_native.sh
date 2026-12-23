#!/bin/sh -e

# Panorama stitcher, web version.
# Builds the native V0 that writes the reference panoramas for web/test/v0.mjs,
# and the tool that makes the test sequences of web/test/many.mjs.
#
# Authors: Tran Ly Nhat Hao
# Sources and references:
#   - None.

# Unlike build.sh it needs no CUDA, so it runs on any machine with a C++20
# compiler. -ffp-contract=off keeps arm64 from fusing multiply-adds, which V0's
# float stages must not do. Run from the repository root:
#   web/test/build_native.sh && web/test/references.sh build/ref

cd "$(dirname "$0")/../.."
CXX="${CXX:-c++}"
FLAGS="-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -pedantic"
mkdir -p build generated
$CXX $FLAGS -Isrc -o build/gen_brief_pattern tools/gen_brief_pattern.cpp
build/gen_brief_pattern generated/brief_pattern.h
$CXX $FLAGS -Isrc -Igenerated -isystem vendor -o build/stitch_v0 src/main.cpp src/v0.cpp src/rectangle.cpp
$CXX $FLAGS -Isrc -Igenerated -isystem vendor -o build/make_views tools/make_views.cpp
