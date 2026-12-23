// Panorama stitcher, CSC14120 Parallel Programming final project.
// V5: stages 1 to 5 on the GPU, with two waits for it.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - See src/v5.cu.

#pragma once

#include <span>

#include "common.h"

struct Probe;  // cuda_util.h

// V5: V0's results with the GPU waited for twice per run, once for the
// homography and once for the panorama. Pass it pinned_copy's images (or they
// are not uploaded in the background) and drop a panorama before the next call.
auto stitch_v5(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v5(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;

// More than two images of one size, left to right, as stitch_v0_many: the same
// panorama, still with two waits for the GPU. Two images go to stitch_v5.
auto stitch_v5_many(std::span<const ImageView> images) -> std::optional<OwnedImage>;
auto stitch_v5_many(std::span<const ImageView> images, Probe& probe) -> std::optional<OwnedImage>;
