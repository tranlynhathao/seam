// Panorama stitcher, CSC14120 Parallel Programming final project.
// V0: the sequential reference implementation.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v0.cpp.

#pragma once

#include "common.h"

// V0: sequential single-threaded reference implementation.
auto stitch_v0(ImageView images[2]) -> std::optional<OwnedImage>;
