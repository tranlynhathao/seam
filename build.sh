#!/bin/sh -xe

# Panorama stitcher, CSC14120 Parallel Programming final project.
# Build script.
#
# Authors: Bui Huy Giap
# Sources and references:
#   - None.

# Any C++20 compiler; c++ is g++ on Ubuntu/Colab.
CXX="${CXX:-c++}"

# -mpopcnt: std::popcount becomes one POPCNT instruction (every x86-64 CPU
# since ~2008) instead of a slow libgcc call under GCC.
CXXFLAGS="-std=c++20 -O3 -mpopcnt -Wall -Wextra -pedantic -Wvla -Wdouble-promotion"
# Vendored headers are included as system headers so their warnings stay quiet.
INCLUDES="-Isrc -Igenerated -isystem vendor"

mkdir -p build generated

# Build and run the BRIEF pattern generator. Its output depends only on
# kBriefSeed, so regenerating on every build is safe.
$CXX $CXXFLAGS -Isrc -o build/gen_brief_pattern tools/gen_brief_pattern.cpp
build/gen_brief_pattern generated/brief_pattern.h

# GPU versions (src/*.cu), only where nvcc is available; without it the programs
# have V0 alone. -fmad=false: fused multiply-add rounds once instead of twice, so
# results would differ from V0's. --expt-relaxed-constexpr: lets kernels call
# constexpr functions such as std::array's operator[].
LINK="$CXX"
CUDA_OBJS=""
if command -v "${NVCC:=nvcc}" >/dev/null; then
  NVCCFLAGS="-std=c++20 -O3 -arch=sm_75 -fmad=false --expt-relaxed-constexpr -Xcompiler=-mpopcnt,-Wall,-Wextra"
  for f in src/*.cu; do
    o="build/$(basename "$f" .cu).o"
    $NVCC $NVCCFLAGS $INCLUDES -c -o "$o" "$f"
    CUDA_OBJS="$CUDA_OBJS $o"
  done
  CXXFLAGS="$CXXFLAGS -DSTITCH_CUDA"
  LINK="$NVCC"
else
  echo "nvcc not found: building V0 only"
fi

$CXX $CXXFLAGS $INCLUDES -c -o build/main.o src/main.cpp
$CXX $CXXFLAGS $INCLUDES -c -o build/v0.o src/v0.cpp
$CXX $CXXFLAGS $INCLUDES -c -o build/rectangle.o src/rectangle.cpp
$LINK -o build/stitch build/main.o build/v0.o build/rectangle.o $CUDA_OBJS

# Compare every version with V0: build/verify <image_a> <image_b>
$CXX $CXXFLAGS $INCLUDES -c -o build/verify.o tools/verify.cpp
$LINK -o build/verify build/verify.o build/v0.o $CUDA_OBJS

# Stage illustrations for the report: build/render_stages <image_a> <image_b> <output_dir>
$CXX $CXXFLAGS $INCLUDES -o build/render_stages tools/render_stages.cpp

# Per-stage V0 timing: build/profile_v0 <image_a> <image_b> [--runs N] [--plan 1,2,3,4,5,6b]
$CXX $CXXFLAGS $INCLUDES -o build/profile_v0 tools/profile_v0.cpp

# Test sequences with a known answer: build/make_views <photo> <out_prefix> <width> <height> <f> <f_photo> <yaw:pitch:roll[:gain]> ...
$CXX $CXXFLAGS $INCLUDES -o build/make_views tools/make_views.cpp

# Framing (src/frame.h) against brute force: build/test_frame [cases]
$CXX $CXXFLAGS $INCLUDES -o build/test_frame tools/test_frame.cpp

# Per-stage and per-kernel timing of the GPU versions:
# build/profile_gpu <image_a> <image_b> --version N [--runs N] [--csv PREFIX] [--nsys]
if [ -n "$CUDA_OBJS" ]; then
  $NVCC $NVCCFLAGS -DSTITCH_CUDA $INCLUDES -c -o build/profile_gpu.o tools/profile_gpu.cu
  $LINK -o build/profile_gpu build/profile_gpu.o build/v0.o $CUDA_OBJS
fi
