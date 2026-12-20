// Panorama stitcher, CSC14120 Parallel Programming final project.
// V3: V2 with its memory reused between runs, and page-locked input images.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v3.cu.

#pragma once

#include "common.h"

struct Probe;  // cuda_util.h

// V3: V2, but device buffers and the panorama's host memory come from a pool
// that outlives the call. The first call for an image size fills the pool.
// Drop a panorama before the next call, or that call allocates another.
// Accepts images in any host memory, but uploads pinned_copy's faster.
auto stitch_v3(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v3(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;

// A copy of a loaded image in page-locked memory, which the GPU reads directly.
// Part of loading, not of stitching: it costs more than one upload saves.
auto pinned_copy(const ImageView& image) -> OwnedImage;
