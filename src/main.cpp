// Panorama stitcher, CSC14120 Parallel Programming final project.
// Command line, image I/O, version dispatch and end-to-end timing.
//
// Authors: Bui Huy Giap
// Sources and references:
//   - S. Barrett. stb_image / stb_image_write, https://github.com/nothings/stb (public domain).
//   - CSC14120 final project brief (requirements.pdf): command line, timing rules.

#define STB_IMAGE_IMPLEMENTATION
#include "image_io.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

#include "common.h"
#include "print.h"
#include "versions.h"

[[noreturn]] static auto usage(std::string_view prog) -> void {
  println(stderr,
          "usage: {} <left_image> <right_image> <output_image> "
          "--version <0..{}> [--runs N]",
          prog, kVersionCount - 1);
  std::exit(1);
}

static auto save(const char* path, const OwnedImage& img) -> bool {
  const auto p = std::string_view{path};
  // int: required by stbi_write_*
  const auto w = (int)img.width, h = (int)img.height, c = (int)kChannels;
  const auto* data = img.buffer.get();
  if (p.ends_with(".png")) return stbi_write_png(path, w, h, c, data, w * c);
  if (p.ends_with(".jpg") || p.ends_with(".jpeg")) return stbi_write_jpg(path, w, h, c, data, 95);
  if (p.ends_with(".bmp")) return stbi_write_bmp(path, w, h, c, data);
  println(stderr, "unsupported output format: {} (use .png, .jpg or .bmp)", path);
  return false;
}

auto main(int argc, char** argv) -> int {
  auto positional = std::array<const char*, 3>{};
  auto npos = int32_t{0};
  auto version = int32_t{-1};
  auto runs = int32_t{5};

  for (auto i = int{1}; i < argc; ++i) {
    const auto arg = std::string_view{argv[i]};
    if (arg == "--version" && i + 1 < argc) {
      version = std::atoi(argv[++i]);
    } else if (arg == "--runs" && i + 1 < argc) {
      runs = std::atoi(argv[++i]);
    } else if (!arg.starts_with('-') && npos < (int32_t)positional.size()) {
      positional[npos++] = argv[i];
    } else {
      usage(argv[0]);
    }
  }
  if (npos != (int32_t)positional.size() || version < 0 || version >= kVersionCount || runs < 1) usage(argv[0]);

  auto images = std::array{load_image(positional[0]), load_image(positional[1])};
  auto inputs = place_inputs(kVersions[version], images);
  const auto stitch = kVersions[version].stitch;

  // Warm-up run, excluded from timing.
  auto result = stitch(inputs.views.data());
  if (!result) {
    println(stderr, "version {}: no panorama (too few matches or inliers, or no usable projection)", version);
    stbi_image_free(images[0].buffer);
    stbi_image_free(images[1].buffer);
    return 1;
  }

  using clock = std::chrono::high_resolution_clock;
  auto total_ms = 0.0;
  auto min_ms = std::numeric_limits<double>::infinity();
  for (auto r = int32_t{0}; r < runs; ++r) {
    result.reset();  // not timed, and lets a version reuse the memory
    const auto t0 = clock::now();
    result = stitch(inputs.views.data());
    const auto t1 = clock::now();
    const auto ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;
    min_ms = std::min(min_ms, ms);
  }
  println(stdout, "version {}: {}x{} + {}x{} -> {}x{}, avg {:.3f} ms, min {:.3f} ms over {} runs",
          version, images[0].width, images[0].height, images[1].width, images[1].height,
          result->width, result->height, total_ms / runs, min_ms, runs);

  const auto ok = save(positional[2], *result);
  stbi_image_free(images[0].buffer);
  stbi_image_free(images[1].buffer);
  if (!ok) {
    println(stderr, "failed to write {}", positional[2]);
    return 1;
  }
  return 0;
}
