// Panorama stitcher.
// Rectangling a panorama: its content warped to fill the whole bounding
// rectangle, with nothing cut off and nothing invented.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - K. He, H. Chang, J. Sun. Rectangling panoramic images via warping. ACM
//     Transactions on Graphics 32(4), SIGGRAPH 2013.

#pragma once

#include <cstdint>
#include <optional>

#include "common.h"

// What rectangling did, for reports.
struct RectangleReport {
  uint32_t scale;        // the seams and the mesh were found at 1/scale
  uint32_t work_width;   // the shrunk copy's size
  uint32_t work_height;
  uint32_t seams;        // seams inserted to fill the empty edges
  uint32_t lines;        // straight lines found
  uint32_t line_pieces;  // their pieces, one per mesh triangle they cross
  uint32_t mesh_columns;
  uint32_t mesh_rows;
  uint64_t unfilled;     // output pixels no triangle covers, left black
  uint64_t clamped;      // output pixels read from the nearest covered pixel
};

// The panorama warped onto its bounding rectangle, from a panorama whose empty
// pixels are pure black. Every platform gets the same bytes. Empty when no
// pixel is covered or the mesh can't be solved.
auto rectangled(const ImageView& panorama, RectangleReport* report = nullptr) -> std::optional<OwnedImage>;
