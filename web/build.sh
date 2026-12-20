#!/bin/sh -e

# Panorama stitcher, web version.
# Builds web/dist/stitch.wasm: V0 and the CPU parts of the WebGPU version.
#
# Authors: Tran Ly Nhat Hao
# Sources and references:
#   - Emscripten documentation, https://emscripten.org/docs/tools_reference/settings_reference.html

# Needs Emscripten (em++) and a C++20 host compiler for the BRIEF pattern
# generator. Run from the repository root: web/build.sh

cd "$(dirname "$0")/.."

CXX="${CXX:-c++}"
EMXX="${EMXX:-em++}"
# Emscripten builds its system libraries on first use and needs a place to keep them.
export EM_CACHE="${EM_CACHE:-$PWD/build/emcache}"

mkdir -p build generated web/dist

# The same generated header as build.sh makes: it depends only on kBriefSeed.
$CXX -std=c++20 -O2 -Isrc -o build/gen_brief_pattern tools/gen_brief_pattern.cpp
build/gen_brief_pattern generated/brief_pattern.h

# Standalone: a .wasm with no JavaScript glue; web/src/wasm.js supplies its few
# imports. WebAssembly has no fused multiply-add, so the floating-point stages
# round as V0 does on x86-64 without any flag. -msimd128 only lets the compiler
# use 128-bit vectors where the result is the same.
$EMXX -std=c++20 -O3 -msimd128 -fno-exceptions \
  -Wall -Wextra -pedantic -Wvla -Wdouble-promotion \
  -Isrc -Igenerated -isystem vendor \
  -sSTANDALONE_WASM=1 --no-entry \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=33554432 -sMAXIMUM_MEMORY=2147483648 \
  -sSTACK_SIZE=1048576 \
  -o web/dist/stitch.wasm web/wasm/api.cpp

ls -l web/dist/stitch.wasm
