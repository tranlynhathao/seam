// Panorama stitcher, CSC14120 Parallel Programming final project.
// Image loading shared by the programs.
//
// Authors: Bui Huy Giap
// Sources and references:
//   - S. Barrett. stb_image / stb_image_write, https://github.com/nothings/stb (public domain).

#pragma once

// Image loading shared by the programs. stb_image's implementation is compiled
// once per program: in exactly one translation unit, define
// STB_IMAGE_IMPLEMENTATION right before including this header, and don't
// include <stb_image.h> separately (its implementation has no include guard).

#include <stb_image.h>

#include <cstdint>
#include <cstdlib>

#include "common.h"
#include "print.h"

// Loads an image as interleaved RGB, or exits with stb's reason. Release the
// buffer with stbi_image_free.
inline auto load_image(const char* path) -> ImageView {
  auto w = int{0}, h = int{0}, n = int{0};  // int: required by stbi_load
  auto* data = stbi_load(path, &w, &h, &n, kChannels);
  if (!data) {
    println(stderr, "failed to load {}: {}", path, stbi_failure_reason());
    std::exit(1);
  }
  return ImageView{.width = (uint32_t)w, .height = (uint32_t)h, .buffer = data};
}
