// Panorama stitcher.
// Framing a panorama: the largest rectangle that every photo covers, and the
// panorama cut to it. Integer arithmetic only, so every platform and version
// gets the same rectangle from the same panorama.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - None. The largest rectangle under a histogram is found with the usual
//     stack of rising bars.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "common.h"

// A rectangle of canvas pixels; empty when width or height is 0.
struct Rect {
  uint32_t x;
  uint32_t y;
  uint32_t width;
  uint32_t height;
};

// The rows of one column that the photos cover: [top, bottom); top == bottom
// if none.
struct Span {
  uint32_t top;
  uint32_t bottom;
};

// Each column's covered rows. A pixel is covered unless it is pure black, which
// is what the warp leaves where no photo reaches; covered rows are assumed to
// be one run per column, as they are for photos taken in one row. Only the
// rows above and below that run are read. Pixels are `stride` bytes apart, R,
// G and B first: kChannels, or 4 for RGBA.
inline auto covered_spans(const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t stride = kChannels)
    -> std::vector<Span> {
  auto spans = std::vector<Span>(width, Span{.top = height, .bottom = height});
  const auto covered = [&](uint32_t x, uint32_t y) {
    const auto* px = &pixels[((uint64_t)y * width + x) * stride];
    return (px[0] | px[1] | px[2]) != 0;
  };
  // From the top, row by row (in memory order), until every column has its top.
  auto open = width;
  for (auto y = uint32_t{0}; y < height && open > 0; ++y) {
    for (auto x = uint32_t{0}; x < width; ++x) {
      if (spans[x].top != height || !covered(x, y)) continue;
      spans[x].top = y;
      --open;
    }
  }
  // From the bottom, the same, for the columns that have a top.
  open = 0;
  for (const auto& s : spans) open += s.top != height;
  auto found = std::vector<bool>(width, false);
  for (auto y = height; y-- > 0 && open > 0;) {
    for (auto x = uint32_t{0}; x < width; ++x) {
      if (found[x] || spans[x].top == height || !covered(x, y)) continue;
      spans[x].bottom = y + 1;
      found[x] = true;
      --open;
    }
  }
  for (auto& s : spans)
    if (s.top == height) s = Span{.top = 0, .bottom = 0};
  return spans;
}

// The largest rectangle inside the spans; the first one found on a tie, trying
// tops from the smallest and, for one top, columns from the left.
inline auto largest_rectangle(std::span<const Span> spans) -> Rect {
  // The best rectangle's top is the largest top among its columns, so only the
  // columns' tops need trying. For each, its columns' heights below it form a
  // histogram, and the largest rectangle under that is found with a stack.
  const auto width = (uint32_t)spans.size();
  auto tops = std::vector<uint32_t>{};
  auto deepest = uint32_t{0};
  for (const auto& s : spans) {
    if (s.bottom <= s.top) continue;
    tops.push_back(s.top);
    deepest = std::max(deepest, s.bottom);
  }
  std::sort(tops.begin(), tops.end());
  tops.erase(std::unique(tops.begin(), tops.end()), tops.end());

  auto best = Rect{.x = 0, .y = 0, .width = 0, .height = 0};
  auto best_area = uint64_t{0};
  auto heights = std::vector<uint32_t>(width + 1, 0);  // the last is 0, to empty the stack
  auto stack = std::vector<uint32_t>{};
  for (const auto top : tops) {
    auto columns = uint32_t{0};
    for (auto x = uint32_t{0}; x < width; ++x) {
      const auto& s = spans[x];
      heights[x] = s.top <= top && s.bottom > top ? s.bottom - top : 0;
      columns += heights[x] != 0;
    }
    if ((uint64_t)columns * (deepest - top) <= best_area) continue;  // can't do better
    stack.clear();
    for (auto x = uint32_t{0}; x <= width; ++x) {
      // Bars taller than this one end here: each gives the widest rectangle of its height.
      while (!stack.empty() && heights[stack.back()] >= heights[x]) {
        const auto h = heights[stack.back()];
        stack.pop_back();
        const auto left = stack.empty() ? 0 : stack.back() + 1;
        const auto area = (uint64_t)h * (x - left);
        if (area > best_area) {
          best_area = area;
          best = Rect{.x = left, .y = top, .width = x - left, .height = h};
        }
      }
      stack.push_back(x);
    }
  }
  return best;
}

// The pixels of `image` inside r.
inline auto cropped(const ImageView& image, Rect r) -> OwnedImage {
  const auto row_bytes = (uint64_t)r.width * kChannels;
  auto out = OwnedImage{
      .width = r.width,
      .height = r.height,
      .buffer = std::make_unique_for_overwrite<uint8_t[]>(row_bytes * r.height),
  };
  for (auto y = uint32_t{0}; y < r.height; ++y)
    std::copy_n(&image.buffer[((uint64_t)(r.y + y) * image.width + r.x) * kChannels], row_bytes,
                &out.buffer[y * row_bytes]);
  return out;
}
