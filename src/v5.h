// Panorama stitcher, CSC14120 Parallel Programming final project.
// V5: stages 1 to 5 on the GPU, with two waits for it.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - See src/v5.cu.

#pragma once

#include "common.h"

struct Probe;  // cuda_util.h

// V5: V0's results with the GPU waited for twice per run, once for the
// homography and once for the panorama. Pass it pinned_copy's images (or they
// are not uploaded in the background) and drop a panorama before the next call.
auto stitch_v5(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v5(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;
