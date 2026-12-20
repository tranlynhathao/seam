// Panorama stitcher, CSC14120 Parallel Programming final project.
// V4: V3 with one sort for every level of both images, and overlapped uploads.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v4.cu.

#pragma once

#include "common.h"

struct Probe;  // cuda_util.h

// V4: V3 with far fewer launches, and image B uploaded while the GPU works on
// image A. Same use of memory as V3: pass it pinned_copy's images (or they are
// not uploaded in the background) and drop a panorama before the next call.
auto stitch_v4(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v4(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;
