// Panorama stitcher, CSC14120 Parallel Programming final project.
// V0: the sequential reference implementation.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v0.cpp.

#pragma once

#include <span>

#include "common.h"

// V0: sequential single-threaded reference implementation.
auto stitch_v0(ImageView images[2]) -> std::optional<OwnedImage>;
// V0 on two or more images of one size, in order from left to right. Two go
// through stitch_v0; more are joined as described in src/mosaic.h.
auto stitch_v0_many(std::span<const ImageView> images) -> std::optional<OwnedImage>;
