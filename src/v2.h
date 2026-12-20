// Panorama stitcher, CSC14120 Parallel Programming final project.
// V2: V1 with description and matching on the GPU.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v2.cu.

#pragma once

#include "common.h"

struct Probe;  // cuda_util.h

// V2: V1 plus description and matching on the GPU. Only RANSAC and the warp
// setup still run on the CPU.
auto stitch_v2(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v2(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;
