// Panorama stitcher, CSC14120 Parallel Programming final project.
// Checks every version's panorama against V0's.
//
// Authors: Bui Huy Giap
// Sources and references:
//   - None.

//   build/verify <image_a> <image_b> [<image_c> ...]
//
// Versions are meant to match V0 byte for byte. Prints one line per version and
// exits with 1 if any differs. With more than two images (left to right), only
// the versions that stitch more than two are compared.

#define STB_IMAGE_IMPLEMENTATION
#include "image_io.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "print.h"
#include "versions.h"

namespace {

// Prints how `result` compares with `expected`; whether they are identical.
auto compare(int32_t version, const std::optional<OwnedImage>& expected, const std::optional<OwnedImage>& result)
    -> bool {
  if (!expected || !result) {
    const auto same = !expected && !result;
    println(stdout, "version {}: {} (V0: {}, this: {})", version, same ? "OK" : "MISMATCH",
            expected ? "panorama" : "no panorama", result ? "panorama" : "no panorama");
    return same;
  }
  if (result->width != expected->width || result->height != expected->height) {
    println(stdout, "version {}: MISMATCH, {}x{} instead of {}x{}", version, result->width, result->height,
            expected->width, expected->height);
    return false;
  }
  const auto size = (uint64_t)expected->width * expected->height * kChannels;
  auto differing = uint64_t{0};
  auto largest = int32_t{0};
  for (auto i = uint64_t{0}; i < size; ++i) {
    const auto d = std::abs((int32_t)result->buffer[i] - (int32_t)expected->buffer[i]);
    differing += d != 0;
    largest = std::max(largest, d);
  }
  println(stdout, "version {}: {}, {}x{}, {} of {} bytes differ, largest difference {}", version,
          differing == 0 ? "OK" : "MISMATCH", result->width, result->height, differing, size, largest);
  return differing == 0;
}

}  // namespace

auto main(int argc, char** argv) -> int {
  if (argc < 3) {
    println(stderr, "usage: {} <image_a> <image_b> [<image_c> ...]", argv[0]);
    return 1;
  }
  auto images = std::vector<ImageView>{};
  for (auto i = int32_t{1}; i < argc; ++i) images.push_back(load_image(argv[i]));
  const auto many = images.size() > 2;
  const auto expected = many ? kVersions[0].stitch_many(images) : kVersions[0].stitch(images.data());
  auto ok = true;
  auto compared = uint32_t{0};
  for (auto v = int32_t{1}; v < kVersionCount; ++v) {
    if (many && !kVersions[v].stitch_many) continue;
    auto inputs = place_inputs(kVersions[v], images);
    ok &= compare(v, expected, many ? kVersions[v].stitch_many(inputs.views) : kVersions[v].stitch(inputs.views.data()));
    ++compared;
  }
  if (compared == 0) println(stdout, "no version but V0 was built for these images; nothing to compare");
  for (auto& image : images) stbi_image_free(image.buffer);
  return ok ? 0 : 1;
}
