// Panorama stitcher, CSC14120 Parallel Programming final project.
// Every pipeline version, indexed by its number.
//
// Authors: Bui Huy Giap
// Sources and references:
//   - None.

#pragma once

#include <array>
#include <cstdint>
#include <iterator>

#include "common.h"
#include "v0.h"
#ifdef STITCH_CUDA  // set by build.sh when nvcc is available
#include "v1.h"
#include "v2.h"
#include "v3.h"
#include "v4.h"
#include "v5.h"
#endif

struct Version {
  StitchFn stitch;
  // Copies a loaded image to the memory the version uploads from. Null: use it
  // where it was loaded.
  auto (*place_input)(const ImageView&) -> OwnedImage = nullptr;
};

inline constexpr Version kVersions[] = {
    {.stitch = stitch_v0},
#ifdef STITCH_CUDA
    {.stitch = stitch_v1},
    {.stitch = stitch_v2},
    {.stitch = stitch_v3, .place_input = pinned_copy},
    {.stitch = stitch_v4, .place_input = pinned_copy},
    {.stitch = stitch_v5, .place_input = pinned_copy},
#endif
};
inline constexpr auto kVersionCount = (int32_t)std::size(kVersions);

// A loaded pair where a version wants it. `views` go to its stitch function.
struct Inputs {
  std::array<OwnedImage, 2> copies;  // empty if the version needs none
  std::array<ImageView, 2> views;
};

// The last step of loading, so never timed as part of a version.
inline auto place_inputs(const Version& version, const std::array<ImageView, 2>& loaded) -> Inputs {
  auto inputs = Inputs{.copies = {}, .views = loaded};
  if (!version.place_input) return inputs;
  for (auto i = uint32_t{0}; i < 2; ++i) {
    inputs.copies[i] = version.place_input(loaded[i]);
    inputs.views[i].buffer = inputs.copies[i].buffer.get();
  }
  return inputs;
}
