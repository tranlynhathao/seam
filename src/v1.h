// Panorama stitcher, CSC14120 Parallel Programming final project.
// V1: basic CUDA.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v1.cu.

#pragma once

#include "common.h"

struct Probe;  // cuda_util.h

// V1: one straightforward kernel per step of stages 1, 2 and 6b. Stages 3 to 5
// still run V0's CPU code.
auto stitch_v1(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v1(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;
