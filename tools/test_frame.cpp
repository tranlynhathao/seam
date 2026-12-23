// Panorama stitcher.
// Checks src/frame.h: largest_rectangle against every column range, and
// covered_spans against a pixel-by-pixel scan, on random panoramas.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - None.

//   build/test_frame [cases]
//
// Exits with 1 at the first case that differs.

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "frame.h"
#include "print.h"
#include "rng.h"

namespace {

// The largest area over every column range [x0, x1): its height is the
// smallest bottom minus the largest top.
auto brute_force_area(const std::vector<Span>& spans) -> uint64_t {
  auto best = uint64_t{0};
  for (auto x0 = uint32_t{0}; x0 < spans.size(); ++x0) {
    auto top = uint32_t{0}, bottom = ~uint32_t{0};
    for (auto x1 = x0; x1 < spans.size(); ++x1) {
      top = std::max(top, spans[x1].top);
      bottom = std::min(bottom, spans[x1].bottom);
      if (bottom <= top) break;
      best = std::max(best, (uint64_t)(x1 - x0 + 1) * (bottom - top));
    }
  }
  return best;
}

// Whether every column of r covers r's rows.
auto inside(const std::vector<Span>& spans, Rect r) -> bool {
  for (auto x = r.x; x < r.x + r.width; ++x)
    if (spans[x].top > r.y || spans[x].bottom < r.y + r.height) return false;
  return true;
}

}  // namespace

auto main(int argc, char** argv) -> int {
  const auto cases = argc > 1 ? (uint32_t)std::atoi(argv[1]) : uint32_t{2000};
  auto rng = Generator::from_seed(kRansacSeed);
  const auto below = [&](uint32_t n) { return (uint32_t)(rng.next() % n); };
  for (auto c = uint32_t{0}; c < cases; ++c) {
    const auto width = 1 + below(60), height = 1 + below(40);
    // A run of covered rows per column, some empty, the rest black.
    auto pixels = std::vector<uint8_t>((uint64_t)width * height * kChannels, 0);
    auto expected = std::vector<Span>(width);
    for (auto x = uint32_t{0}; x < width; ++x) {
      auto top = below(height + 1), bottom = below(height + 1);
      if (top > bottom) std::swap(top, bottom);
      if (below(8) == 0) bottom = top;
      expected[x] = top < bottom ? Span{.top = top, .bottom = bottom} : Span{.top = 0, .bottom = 0};
      for (auto y = top; y < bottom; ++y) pixels[((uint64_t)y * width + x) * kChannels + below(3)] = 1 + below(255);
    }
    const auto spans = covered_spans(pixels.data(), width, height);
    for (auto x = uint32_t{0}; x < width; ++x) {
      if (spans[x].top != expected[x].top || spans[x].bottom != expected[x].bottom) {
        println(stderr, "case {}: column {} spans [{}, {}), expected [{}, {})", c, x, spans[x].top, spans[x].bottom,
                expected[x].top, expected[x].bottom);
        return 1;
      }
    }
    const auto r = largest_rectangle(spans);
    const auto area = (uint64_t)r.width * r.height, want = brute_force_area(spans);
    if (area != want || !inside(spans, r)) {
      println(stderr, "case {}: {}x{} at ({}, {}), area {}; largest area {}", c, r.width, r.height, r.x, r.y, area,
              want);
      return 1;
    }
  }
  println(stdout, "frame: {} random panoramas OK", cases);
  return 0;
}
