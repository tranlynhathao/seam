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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "common.h"
#include "frame.h"
#include "print.h"
#include "rectangle.h"
#include "versions.h"

[[noreturn]] static auto usage(std::string_view prog) -> void {
  println(stderr,
          "usage: {} <image_1> <image_2> [<image_3> ...] <output_image> "
          "--version <0..{}> [--runs N] [--crop | --rectangle]\n"
          "Images go from left to right. More than two need a version that stitches them (V0, V5).\n"
          "--crop: write the largest rectangle that the photos cover, not the whole canvas.\n"
          "--rectangle: warp the panorama to fill its bounding rectangle (He, Chang and Sun 2013).",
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
  auto positional = std::vector<const char*>{};
  auto version = int32_t{-1};
  auto runs = int32_t{5};
  auto crop = false;
  auto rectangle = false;

  for (auto i = int{1}; i < argc; ++i) {
    const auto arg = std::string_view{argv[i]};
    if (arg == "--version" && i + 1 < argc) {
      version = std::atoi(argv[++i]);
    } else if (arg == "--runs" && i + 1 < argc) {
      runs = std::atoi(argv[++i]);
    } else if (arg == "--crop") {
      crop = true;
    } else if (arg == "--rectangle") {
      rectangle = true;
    } else if (!arg.starts_with('-')) {
      positional.push_back(argv[i]);
    } else {
      usage(argv[0]);
    }
  }
  if (positional.size() < 3 || version < 0 || version >= kVersionCount || runs < 1) usage(argv[0]);
  if (crop && rectangle) usage(argv[0]);
  const auto output = positional.back();
  const auto count = (uint32_t)positional.size() - 1;
  if (count > 2 && !kVersions[version].stitch_many) {
    println(stderr, "version {} stitches two images only", version);
    return 1;
  }

  auto images = std::vector<ImageView>{};
  for (auto i = uint32_t{0}; i < count; ++i) images.push_back(load_image(positional[i]));
  auto inputs = place_inputs(kVersions[version], images);
  const auto stitch = [&] {
    return count == 2 ? kVersions[version].stitch(inputs.views.data()) : kVersions[version].stitch_many(inputs.views);
  };
  const auto free_images = [&] {
    for (auto& img : images) stbi_image_free(img.buffer);
  };

  // Warm-up run, excluded from timing.
  auto result = stitch();
  if (!result) {
    println(stderr, "version {}: no panorama (too few matches or inliers, or no usable projection)", version);
    free_images();
    return 1;
  }

  using clock = std::chrono::high_resolution_clock;
  auto total_ms = 0.0;
  auto min_ms = std::numeric_limits<double>::infinity();
  for (auto r = int32_t{0}; r < runs; ++r) {
    result.reset();  // not timed, and lets a version reuse the memory
    const auto t0 = clock::now();
    result = stitch();
    const auto t1 = clock::now();
    const auto ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;
    min_ms = std::min(min_ms, ms);
  }
  auto sizes = std::string{};
  for (const auto& img : images) sizes += std::format("{}{}x{}", sizes.empty() ? "" : " + ", img.width, img.height);
  println(stdout, "version {}: {} -> {}x{}, avg {:.3f} ms, min {:.3f} ms over {} runs", version, sizes, result->width,
          result->height, total_ms / runs, min_ms, runs);

  if (crop) {
    const auto t0 = clock::now();
    const auto spans = covered_spans(result->buffer.get(), result->width, result->height);
    const auto rect = largest_rectangle(spans);
    const auto ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (rect.width == 0 || rect.height == 0) {
      println(stderr, "nothing to crop to: no pixel is covered");
      free_images();
      return 1;
    }
    println(stdout, "crop: {}x{} at ({}, {}), found in {:.3f} ms", rect.width, rect.height, rect.x, rect.y, ms);
    const auto view = ImageView{.width = result->width, .height = result->height, .buffer = result->buffer.get()};
    result = cropped(view, rect);
  }
  if (rectangle) {
    const auto view = ImageView{.width = result->width, .height = result->height, .buffer = result->buffer.get()};
    auto report = RectangleReport{};
    const auto t0 = clock::now();
    auto filled = rectangled(view, &report);
    const auto ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (!filled) {
      println(stderr, "no rectangle: nothing is covered, or the mesh has no solution");
      free_images();
      return 1;
    }
    println(stdout,
            "rectangle: {}x{} in {:.1f} ms; at 1/{} ({}x{}): {} seams, {} lines in {} pieces, {}x{} quads; "
            "{} pixels unfilled, {} clamped",
            filled->width, filled->height, ms, report.scale, report.work_width, report.work_height, report.seams,
            report.lines, report.line_pieces, report.mesh_columns, report.mesh_rows, report.unfilled, report.clamped);
    result = std::move(filled);
  }
  const auto ok = save(output, *result);
  free_images();
  if (!ok) {
    println(stderr, "failed to write {}", output);
    return 1;
  }
  return 0;
}
