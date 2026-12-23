// Panorama stitcher.
// Rectangling, after He, Chang and Sun: seams inserted into the empty edges
// give a first warp to the rectangle; a mesh placed on the result and carried
// back to the panorama is then optimised so that every quad keeps its shape,
// straight lines stay straight and the boundary lands on the rectangle; the
// panorama is warped with that mesh, one triangle at a time.
//
// The arithmetic is integer, or double with + - * / and sqrt, plus the *_f
// helpers of geometry.h for angles, in a fixed order: every platform gets the
// same bytes.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - K. He, H. Chang, J. Sun. Rectangling panoramic images via warping. ACM
//     Transactions on Graphics 32(4), SIGGRAPH 2013: the method, its energy and
//     its weights.
//   - S. Avidan, A. Shamir. Seam carving for content-aware image resizing. ACM
//     Transactions on Graphics 26(3), SIGGRAPH 2007: seams by dynamic programming.
//   - R. Grompone von Gioi, J. Jakubowicz, J.-M. Morel, G. Randall. LSD: a fast
//     line segment detector with a false detection control. IEEE TPAMI 32(4),
//     2010: the 2x2 gradient, region growing and the rectangle fit, without the
//     a-contrario test.

#include "rectangle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <vector>

#include "frame.h"
#include "geometry.h"

namespace {

struct Vec2 {
  double x;
  double y;
};

auto operator-(Vec2 a, Vec2 b) -> Vec2 { return Vec2{.x = a.x - b.x, .y = a.y - b.y}; }
auto cross(Vec2 a, Vec2 b) -> double { return a.x * b.y - a.y * b.x; }
auto dot(Vec2 a, Vec2 b) -> double { return a.x * b.x + a.y * b.y; }

auto luma_of(const uint8_t* px) -> uint32_t { return (kGrayR * px[0] + kGrayG * px[1] + kGrayB * px[2]) >> kGrayShift; }

// ---- The shrunk copy ------------------------------------------------------------

// The panorama's bounding box of covered pixels, shrunk by `scale`: a work
// pixel's luma is the mean of its scale x scale block, and it is covered when
// its whole block is.
struct Work {
  uint32_t x0;  // bounding box origin in the panorama
  uint32_t y0;
  uint32_t scale;
  uint32_t width;
  uint32_t height;
  std::vector<uint8_t> luma;
  std::vector<uint8_t> covered;
};

auto shrunk(const ImageView& pano, const std::vector<Span>& spans) -> std::optional<Work> {
  auto x0 = pano.width, x1 = uint32_t{0}, y0 = pano.height, y1 = uint32_t{0};
  for (auto x = uint32_t{0}; x < pano.width; ++x) {
    if (spans[x].bottom <= spans[x].top) continue;
    x0 = std::min(x0, x);
    x1 = x + 1;
    y0 = std::min(y0, spans[x].top);
    y1 = std::max(y1, spans[x].bottom);
  }
  if (x1 <= x0 || y1 <= y0) return std::nullopt;
  const auto bw = x1 - x0, bh = y1 - y0;
  auto scale = uint32_t{1};
  while ((uint64_t)(bw / scale) * (bh / scale) > kRectWorkPixels) ++scale;
  auto w = Work{.x0 = x0, .y0 = y0, .scale = scale, .width = bw / scale, .height = bh / scale, .luma = {}, .covered = {}};
  if (w.width < 2 || w.height < 2) return std::nullopt;
  w.luma.resize((uint64_t)w.width * w.height);
  w.covered.resize((uint64_t)w.width * w.height);
  const auto block = scale * scale;
  for (auto y = uint32_t{0}; y < w.height; ++y) {
    const auto top = y0 + y * scale;
    for (auto x = uint32_t{0}; x < w.width; ++x) {
      const auto left = x0 + x * scale;
      auto sum = uint32_t{0};
      auto all = true;
      for (auto dx = uint32_t{0}; dx < scale; ++dx) {
        const auto& s = spans[left + dx];
        all = all && s.top <= top && s.bottom >= top + scale;
        for (auto dy = uint32_t{0}; dy < scale; ++dy)
          sum += luma_of(&pano.buffer[((uint64_t)(top + dy) * pano.width + left + dx) * kChannels]);
      }
      w.luma[(uint64_t)y * w.width + x] = (uint8_t)((sum + block / 2) / block);
      w.covered[(uint64_t)y * w.width + x] = all;
    }
  }
  return w;
}

// ---- Local warp: seams into the empty edges ---------------------------------------

enum class Side : uint8_t { kTop, kBottom, kLeft, kRight };

// A run of empty pixels along one side of the image: [begin, end).
struct Segment {
  Side side;
  uint32_t begin;
  uint32_t end;
};

// The longest run of empty pixels on any side; the first found on a tie, in
// the order top, bottom, left, right.
auto longest_segment(const std::vector<uint8_t>& covered, uint32_t w, uint32_t h) -> std::optional<Segment> {
  auto best = std::optional<Segment>{};
  const auto runs = [&](Side side, uint32_t n, auto empty_at) {
    for (auto i = uint32_t{0}; i < n;) {
      if (!empty_at(i)) {
        ++i;
        continue;
      }
      auto j = i;
      while (j < n && empty_at(j)) ++j;
      if (!best || j - i > best->end - best->begin) best = Segment{.side = side, .begin = i, .end = j};
      i = j;
    }
  };
  runs(Side::kTop, w, [&](uint32_t x) { return !covered[x]; });
  runs(Side::kBottom, w, [&](uint32_t x) { return !covered[(uint64_t)(h - 1) * w + x]; });
  runs(Side::kLeft, h, [&](uint32_t y) { return !covered[(uint64_t)y * w]; });
  runs(Side::kRight, h, [&](uint32_t y) { return !covered[(uint64_t)y * w + w - 1]; });
  return best;
}

// The warped copy: luma, coverage, seam penalty and, for every pixel, the work
// pixel of the panorama it shows.
struct Warped {
  std::vector<uint8_t> luma;
  std::vector<uint8_t> covered;
  std::vector<uint32_t> penalty;
  std::vector<int32_t> from_x;
  std::vector<int32_t> from_y;

  auto copy(uint64_t to, uint64_t from) -> void {
    luma[to] = luma[from];
    covered[to] = covered[from];
    penalty[to] = penalty[from];
    from_x[to] = from_x[from];
    from_y[to] = from_y[from];
  }
};

// Inserts seams until no side has an empty pixel: each seam crosses the
// longest empty segment's rows or columns, and everything between it and that
// side moves one pixel toward the side. Returns the seams inserted.
auto local_warp(const Work& work, Warped& m) -> uint32_t {
  const auto w = work.width, h = work.height;
  const auto n = (uint64_t)w * h;
  m.luma = work.luma;
  m.covered = work.covered;
  m.penalty.assign(n, 0);
  m.from_x.resize(n);
  m.from_y.resize(n);
  auto empty = uint64_t{0};
  for (auto y = uint32_t{0}; y < h; ++y) {
    for (auto x = uint32_t{0}; x < w; ++x) {
      m.from_x[(uint64_t)y * w + x] = (int32_t)x;
      m.from_y[(uint64_t)y * w + x] = (int32_t)y;
      empty += !work.covered[(uint64_t)y * w + x];
    }
  }

  auto cost = std::vector<int64_t>{};
  auto step = std::vector<int8_t>{};
  auto seam = std::vector<uint32_t>{};
  auto seams = uint32_t{0};
  const auto energy = [&](int64_t x, int64_t y) -> int64_t {
    const auto i = (uint64_t)y * w + (uint64_t)x;
    if (!m.covered[i]) return kRectEmptyEnergy;
    const auto at = [&](int64_t px, int64_t py) {
      return (int32_t)m.luma[(uint64_t)std::clamp<int64_t>(py, 0, h - 1) * w + (uint64_t)std::clamp<int64_t>(px, 0, w - 1)];
    };
    const auto gx = std::abs(at(x + 1, y) - at(x - 1, y)), gy = std::abs(at(x, y + 1) - at(x, y - 1));
    return gx + gy + m.penalty[i];
  };

  // Every seam leaves at least one fewer empty pixel, or the warp stops.
  while (empty > 0) {
    const auto segment = longest_segment(m.covered, w, h);
    if (!segment) break;
    const auto horizontal = segment->side == Side::kTop || segment->side == Side::kBottom;
    const auto toward_start = segment->side == Side::kTop || segment->side == Side::kLeft;
    // t runs along the seam, over the segment; u across it, over the whole image.
    const auto along = segment->end - segment->begin;
    const auto across = horizontal ? h : w;
    const auto index = [&](uint32_t t, uint32_t u) {
      const auto a = (uint64_t)segment->begin + t;
      return horizontal ? (uint64_t)u * w + a : a * w + u;
    };
    const auto pixel_energy = [&](uint32_t t, uint32_t u) {
      const auto a = (int64_t)segment->begin + t;
      return horizontal ? energy(a, u) : energy(u, a);
    };
    cost.resize((uint64_t)along * across);
    step.resize((uint64_t)along * across);
    for (auto u = uint32_t{0}; u < across; ++u) cost[u] = pixel_energy(0, u);
    for (auto t = uint32_t{1}; t < along; ++t) {
      const auto* prev = &cost[(uint64_t)(t - 1) * across];
      auto* here = &cost[(uint64_t)t * across];
      auto* moves = &step[(uint64_t)t * across];
      for (auto u = uint32_t{0}; u < across; ++u) {
        auto best = prev[u];
        auto move = int8_t{0};
        if (u > 0 && prev[u - 1] < best) best = prev[u - 1], move = -1;
        if (u + 1 < across && prev[u + 1] < best) best = prev[u + 1], move = 1;
        here[u] = best + pixel_energy(t, u);
        moves[u] = move;
      }
    }
    seam.resize(along);
    const auto* last = &cost[(uint64_t)(along - 1) * across];
    seam[along - 1] = (uint32_t)(std::min_element(last, last + across) - last);
    for (auto t = along - 1; t > 0; --t) seam[t - 1] = (uint32_t)((int32_t)seam[t] + step[(uint64_t)t * across + seam[t]]);

    const auto before = empty;
    for (auto t = uint32_t{0}; t < along; ++t) {
      const auto s = seam[t];
      if (toward_start) {
        if (s == 0) continue;
        empty -= !m.covered[index(t, 0)];
        for (auto u = uint32_t{0}; u < s; ++u) m.copy(index(t, u), index(t, u + 1));
        empty += !m.covered[index(t, s)];
        m.penalty[index(t, s - 1)] += kRectSeamPenalty;
      } else {
        if (s + 1 == across) continue;
        empty -= !m.covered[index(t, across - 1)];
        for (auto u = across - 1; u > s; --u) m.copy(index(t, u), index(t, u - 1));
        empty += !m.covered[index(t, s)];
        m.penalty[index(t, s + 1)] += kRectSeamPenalty;
      }
      m.penalty[index(t, s)] += kRectSeamPenalty;
    }
    ++seams;
    if (empty >= before) break;
  }
  return seams;
}

// ---- Lines ---------------------------------------------------------------------------

struct Line {
  Vec2 a;
  Vec2 b;
};

// Straight lines of the shrunk copy, in its coordinates (a pixel spans one unit
// from its top-left corner). Gradients are taken over 2x2 blocks whose
// neighbourhood is covered, so the edge of the photos is never a line.
auto detect_lines(const Work& work) -> std::vector<Line> {
  const auto w = work.width, h = work.height;
  if (w < 4 || h < 4) return {};
  const auto gw = w - 1, gh = h - 1;  // gradient at the corner shared by (x, y) and (x + 1, y + 1)
  auto gx = std::vector<int32_t>((uint64_t)gw * gh, 0), gy = gx, mag2 = gx;
  const auto covered = [&](int64_t x, int64_t y) {
    return x >= 0 && y >= 0 && x < w && y < h && work.covered[(uint64_t)y * w + (uint64_t)x];
  };
  for (auto y = uint32_t{0}; y < gh; ++y) {
    for (auto x = uint32_t{0}; x < gw; ++x) {
      auto inside = true;
      for (auto dy = -1; dy <= 2 && inside; ++dy)
        for (auto dx = -1; dx <= 2 && inside; ++dx) inside = covered((int64_t)x + dx, (int64_t)y + dy);
      if (!inside) continue;
      const auto at = [&](uint32_t px, uint32_t py) { return (int32_t)work.luma[(uint64_t)py * w + px]; };
      const auto a = at(x, y), b = at(x + 1, y), c = at(x, y + 1), d = at(x + 1, y + 1);
      const auto i = (uint64_t)y * gw + x;
      gx[i] = b + d - a - c;
      gy[i] = c + d - a - b;
      mag2[i] = gx[i] * gx[i] + gy[i] * gy[i];
    }
  }
  // Seeds from the strongest gradient down: a counting sort on |gx| + |gy|,
  // in scan order within one value.
  constexpr auto kLevels = uint32_t{1021};
  auto count = std::vector<uint32_t>(kLevels + 1, 0);
  for (auto i = uint64_t{0}; i < gx.size(); ++i)
    if (mag2[i] > kLineGradient2) ++count[kLevels - (uint32_t)(std::abs(gx[i]) + std::abs(gy[i]))];
  for (auto k = uint32_t{1}; k <= kLevels; ++k) count[k] += count[k - 1];
  auto order = std::vector<uint32_t>(count[kLevels]);
  for (auto k = kLevels; k > 0; --k) count[k] = count[k - 1];
  count[0] = 0;
  for (auto i = uint64_t{0}; i < gx.size(); ++i)
    if (mag2[i] > kLineGradient2) order[count[kLevels - (uint32_t)(std::abs(gx[i]) + std::abs(gy[i]))]++] = (uint32_t)i;

  // The level line's unit direction at a gradient point.
  const auto direction = [&](uint64_t i) {
    const auto len = std::sqrt((double)mag2[i]);
    return Vec2{.x = -gy[i] / len, .y = gx[i] / len};
  };
  auto used = std::vector<uint8_t>(gx.size(), 0);
  auto region = std::vector<uint32_t>{};
  auto lines = std::vector<Line>{};
  for (const auto seed : order) {
    if (used[seed]) continue;
    region.assign(1, seed);
    used[seed] = 1;
    auto sum = direction(seed);
    auto dir = sum;
    for (auto k = uint64_t{0}; k < region.size(); ++k) {
      const auto px = region[k] % gw, py = region[k] / gw;
      for (auto dy = -1; dy <= 1; ++dy) {
        for (auto dx = -1; dx <= 1; ++dx) {
          const auto qx = (int64_t)px + dx, qy = (int64_t)py + dy;
          if (qx < 0 || qy < 0 || qx >= gw || qy >= gh) continue;
          const auto q = (uint64_t)qy * gw + (uint64_t)qx;
          if (used[q] || mag2[q] <= kLineGradient2) continue;
          const auto d = direction(q);
          if (dot(d, dir) < kLineAngleCos) continue;
          used[q] = 1;
          region.push_back((uint32_t)q);
          sum = Vec2{.x = sum.x + d.x, .y = sum.y + d.y};
          const auto len = std::sqrt(dot(sum, sum));
          dir = Vec2{.x = sum.x / len, .y = sum.y / len};
        }
      }
    }
    // The rectangle around the region, along its principal axis, weighted by
    // gradient magnitude.
    auto total = 0.0, cx = 0.0, cy = 0.0;
    for (const auto i : region) {
      const auto m = std::sqrt((double)mag2[i]);
      total += m;
      cx += m * (i % gw + 1.0);
      cy += m * (i / gw + 1.0);
    }
    cx /= total;
    cy /= total;
    auto sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (const auto i : region) {
      const auto m = std::sqrt((double)mag2[i]);
      const auto dx = i % gw + 1.0 - cx, dy = i / gw + 1.0 - cy;
      sxx += m * dx * dx;
      syy += m * dy * dy;
      sxy += m * dx * dy;
    }
    const auto half = (sxx - syy) / 2;
    const auto lambda = (sxx + syy) / 2 + std::sqrt(half * half + sxy * sxy);
    auto axis = std::abs(lambda - syy) >= std::abs(lambda - sxx) ? Vec2{.x = lambda - syy, .y = sxy}
                                                                  : Vec2{.x = sxy, .y = lambda - sxx};
    const auto norm = std::sqrt(dot(axis, axis));
    if (!(norm > 0)) axis = dir;
    else axis = Vec2{.x = axis.x / norm, .y = axis.y / norm};
    const auto normal = Vec2{.x = -axis.y, .y = axis.x};
    auto lo = 0.0, hi = 0.0, wlo = 0.0, whi = 0.0;
    for (const auto i : region) {
      const auto p = Vec2{.x = i % gw + 1.0 - cx, .y = i / gw + 1.0 - cy};
      lo = std::min(lo, dot(p, axis));
      hi = std::max(hi, dot(p, axis));
      wlo = std::min(wlo, dot(p, normal));
      whi = std::max(whi, dot(p, normal));
    }
    const auto length = hi - lo, width = whi - wlo + 1;
    if (length < kLineMinLength || (double)region.size() < kLineMinDensity * (length + 1) * width) continue;
    lines.push_back(Line{.a = Vec2{.x = cx + lo * axis.x, .y = cy + lo * axis.y},
                         .b = Vec2{.x = cx + hi * axis.x, .y = cy + hi * axis.y}});
  }
  return lines;
}

// ---- Mesh -----------------------------------------------------------------------------

// A quad's corners, clockwise from top left, and its two triangles.
constexpr auto kCorners = std::array<std::array<uint32_t, 2>, 4>{{{0, 0}, {0, 1}, {1, 1}, {1, 0}}};  // (row, column) offsets
constexpr auto kTriangles = std::array<std::array<uint32_t, 3>, 2>{{{0, 1, 2}, {0, 2, 3}}};

struct Mesh {
  uint32_t columns;
  uint32_t rows;
  bool column_major;  // vertices numbered down each column, when there are more columns than rows
  std::vector<Vec2> input;   // on the work copy of the panorama
  std::vector<Vec2> output;  // on the rectangle

  auto vertex(uint32_t row, uint32_t column) const -> uint32_t {
    return column_major ? column * (rows + 1) + row : row * (columns + 1) + column;
  }
  auto corner(uint32_t row, uint32_t column, uint32_t k) const -> uint32_t {
    return vertex(row + kCorners[k][0], column + kCorners[k][1]);
  }
};

// A piece of a line inside one mesh triangle: its ends as barycentric weights
// of the quad's corners (zero for the corner outside the triangle).
struct Piece {
  uint32_t row;
  uint32_t column;
  std::array<double, 4> weight;  // end minus start, per corner
  Vec2 direction;                // on the panorama
  uint32_t bin;
};

auto cut_lines(const Mesh& mesh, const std::vector<Line>& lines) -> std::vector<Piece> {
  auto pieces = std::vector<Piece>{};
  for (auto r = uint32_t{0}; r < mesh.rows; ++r) {
    for (auto c = uint32_t{0}; c < mesh.columns; ++c) {
      for (const auto& tri : kTriangles) {
        const auto p = std::array<Vec2, 3>{mesh.input[mesh.corner(r, c, tri[0])], mesh.input[mesh.corner(r, c, tri[1])],
                                           mesh.input[mesh.corner(r, c, tri[2])]};
        const auto area = cross(p[1] - p[0], p[2] - p[0]);
        if (!(area > 0)) continue;  // folded or flat: no line constraint here
        const auto lo_x = std::min({p[0].x, p[1].x, p[2].x}), hi_x = std::max({p[0].x, p[1].x, p[2].x});
        const auto lo_y = std::min({p[0].y, p[1].y, p[2].y}), hi_y = std::max({p[0].y, p[1].y, p[2].y});
        for (const auto& line : lines) {
          if (std::max(line.a.x, line.b.x) < lo_x || std::min(line.a.x, line.b.x) > hi_x ||
              std::max(line.a.y, line.b.y) < lo_y || std::min(line.a.y, line.b.y) > hi_y)
            continue;
          // Clip a + t (b - a) to the triangle's three half-planes.
          auto t0 = 0.0, t1 = 1.0;
          for (auto e = uint32_t{0}; e < 3 && t0 < t1; ++e) {
            const auto& u = p[e];
            const auto edge = p[(e + 1) % 3] - u;
            const auto f0 = cross(edge, line.a - u), f1 = cross(edge, line.b - u);
            if (f0 < 0 && f1 < 0) t1 = -1;
            else if (f0 < 0) t0 = std::max(t0, f0 / (f0 - f1));
            else if (f1 < 0) t1 = std::min(t1, f0 / (f0 - f1));
          }
          const auto d = line.b - line.a;
          if (!(t1 > t0) || (t1 - t0) * (t1 - t0) * dot(d, d) < 1) continue;  // under a pixel long
          const auto at = [&](double t) { return Vec2{.x = line.a.x + t * d.x, .y = line.a.y + t * d.y}; };
          const auto bary = [&](Vec2 q) {
            const auto b1 = cross(q - p[0], p[2] - p[0]) / area, b2 = cross(p[1] - p[0], q - p[0]) / area;
            return std::array<double, 3>{1 - b1 - b2, b1, b2};
          };
          const auto w0 = bary(at(t0)), w1 = bary(at(t1));
          auto piece = Piece{.row = r, .column = c, .weight = {0, 0, 0, 0}, .direction = at(t1) - at(t0), .bin = 0};
          for (auto k = uint32_t{0}; k < 3; ++k) piece.weight[tri[k]] = w1[k] - w0[k];
          auto angle = (double)atan2_f((float)d.y, (float)d.x);
          if (angle < 0) angle += std::numbers::pi;
          piece.bin = std::min(kRectLineBins - 1, (uint32_t)(angle / std::numbers::pi * kRectLineBins));
          pieces.push_back(piece);
        }
      }
    }
  }
  return pieces;
}

// ---- The banded system -----------------------------------------------------------------

// A symmetric positive definite matrix stored as its lower band of width `band`.
struct Band {
  uint32_t n;
  uint32_t band;
  std::vector<double> v;

  auto at(uint32_t i, uint32_t j) -> double& { return v[(uint64_t)i * (band + 1) + (i - j)]; }  // j <= i <= j + band
  // Adds weight * g g^T over the variables `vars`.
  auto add_outer(const std::array<uint32_t, 8>& vars, const std::array<double, 8>& g, double weight) -> void {
    for (auto a = uint32_t{0}; a < 8; ++a)
      for (auto b = uint32_t{0}; b < 8; ++b)
        if (vars[b] <= vars[a]) at(vars[a], vars[b]) += weight * g[a] * g[b];
  }
};

// Solves m x = rhs in place of rhs by Cholesky, in a fixed order; false when m
// isn't positive definite.
auto solve_band(Band m, std::vector<double>& rhs) -> bool {
  const auto n = m.n, b = m.band;
  for (auto j = uint32_t{0}; j < n; ++j) {
    const auto first = j > b ? j - b : 0;
    auto d = m.at(j, j);
    for (auto k = first; k < j; ++k) d -= m.at(j, k) * m.at(j, k);
    if (!(d > 0)) return false;
    const auto l = std::sqrt(d);
    m.at(j, j) = l;
    for (auto i = j + 1; i < n && i <= j + b; ++i) {
      auto s = m.at(i, j);
      for (auto k = i > b ? i - b : 0; k < j; ++k) s -= m.at(i, k) * m.at(j, k);
      m.at(i, j) = s / l;
    }
  }
  for (auto i = uint32_t{0}; i < n; ++i) {
    auto s = rhs[i];
    for (auto k = i > b ? i - b : 0; k < i; ++k) s -= m.at(i, k) * rhs[k];
    rhs[i] = s / m.at(i, i);
  }
  for (auto i = n; i-- > 0;) {
    auto s = rhs[i];
    for (auto k = i + 1; k < n && k <= i + b; ++k) s -= m.at(k, i) * rhs[k];
    rhs[i] = s / m.at(i, i);
  }
  return true;
}

// The quad's 8 unknowns: x and y of its corners, clockwise from top left.
auto quad_vars(const Mesh& mesh, uint32_t r, uint32_t c) -> std::array<uint32_t, 8> {
  auto vars = std::array<uint32_t, 8>{};
  for (auto k = uint32_t{0}; k < 4; ++k) {
    vars[2 * k] = 2 * mesh.corner(r, c, k);
    vars[2 * k + 1] = vars[2 * k] + 1;
  }
  return vars;
}

// Shape preservation: each quad's distance from a similarity transform of its
// input, ||(A (A^T A)^-1 A^T - I) V||^2, summed with weight `weight`.
auto add_shape(Band& m, const Mesh& mesh, double weight) -> void {
  for (auto r = uint32_t{0}; r < mesh.rows; ++r) {
    for (auto c = uint32_t{0}; c < mesh.columns; ++c) {
      auto p = std::array<Vec2, 4>{};
      auto mx = 0.0, my = 0.0;
      for (auto k = uint32_t{0}; k < 4; ++k) {
        p[k] = mesh.input[mesh.corner(r, c, k)];
        mx += p[k].x / 4;
        my += p[k].y / 4;
      }
      // A: rows (x, -y, 1, 0) and (y, x, 0, 1) per corner, centred.
      auto a = std::array<std::array<double, 4>, 8>{};
      for (auto k = uint32_t{0}; k < 4; ++k) {
        const auto x = p[k].x - mx, y = p[k].y - my;
        a[2 * k] = {x, -y, 1, 0};
        a[2 * k + 1] = {y, x, 0, 1};
      }
      // A^T A, factored by Cholesky.
      auto ata = std::array<std::array<double, 4>, 4>{};
      for (auto i = uint32_t{0}; i < 4; ++i)
        for (auto j = uint32_t{0}; j < 4; ++j)
          for (auto k = uint32_t{0}; k < 8; ++k) ata[i][j] += a[k][i] * a[k][j];
      auto ok = true;
      for (auto j = uint32_t{0}; j < 4 && ok; ++j) {
        auto d = ata[j][j];
        for (auto k = uint32_t{0}; k < j; ++k) d -= ata[j][k] * ata[j][k];
        ok = d > 0;
        if (!ok) break;
        ata[j][j] = std::sqrt(d);
        for (auto i = j + 1; i < 4; ++i) {
          auto s = ata[i][j];
          for (auto k = uint32_t{0}; k < j; ++k) s -= ata[i][k] * ata[j][k];
          ata[i][j] = s / ata[j][j];
        }
      }
      if (!ok) continue;
      // G = (A^T A)^-1 A^T, column by column; then I - A G.
      auto g = std::array<std::array<double, 8>, 4>{};
      for (auto col = uint32_t{0}; col < 8; ++col) {
        auto z = std::array<double, 4>{};
        for (auto i = uint32_t{0}; i < 4; ++i) {
          auto s = a[col][i];
          for (auto k = uint32_t{0}; k < i; ++k) s -= ata[i][k] * z[k];
          z[i] = s / ata[i][i];
        }
        for (auto i = uint32_t{4}; i-- > 0;) {
          auto s = z[i];
          for (auto k = i + 1; k < 4; ++k) s -= ata[k][i] * z[k];
          z[i] = s / ata[i][i];
        }
        for (auto i = uint32_t{0}; i < 4; ++i) g[i][col] = z[i];
      }
      const auto vars = quad_vars(mesh, r, c);
      for (auto i = uint32_t{0}; i < 8; ++i) {
        for (auto j = uint32_t{0}; j < 8; ++j) {
          if (vars[j] > vars[i]) continue;
          auto h = 0.0;
          for (auto k = uint32_t{0}; k < 4; ++k) h += a[i][k] * g[k][j];
          m.at(vars[i], vars[j]) += weight * ((i == j ? 1.0 : 0.0) - h);
        }
      }
    }
  }
}

// ---- Warping -------------------------------------------------------------------------

// The panorama at (x, y), bilinear in 8-bit fixed point over the covered pixels
// among the four; the nearest covered pixel of its column when none is.
// Returns false when it had to fall back.
auto sample(const ImageView& pano, const std::vector<Span>& spans, double x, double y, uint8_t* out) -> bool {
  const auto u = x - 0.5, v = y - 0.5;
  const auto fu = std::floor(u), fv = std::floor(v);
  const auto x0 = (int64_t)fu, y0 = (int64_t)fv;
  const auto ax = (uint32_t)((u - fu) * 256), ay = (uint32_t)((v - fv) * 256);
  const auto weights = std::array<uint32_t, 4>{(256 - ax) * (256 - ay), ax * (256 - ay), (256 - ax) * ay, ax * ay};
  auto sum = std::array<uint32_t, kChannels>{};
  auto total = uint32_t{0};
  for (auto k = uint32_t{0}; k < 4; ++k) {
    const auto px = x0 + (k & 1), py = y0 + (k >> 1);
    if (weights[k] == 0 || px < 0 || px >= pano.width || py < spans[(uint64_t)px].top || py >= spans[(uint64_t)px].bottom)
      continue;
    const auto* p = &pano.buffer[((uint64_t)py * pano.width + (uint64_t)px) * kChannels];
    for (auto ch = uint32_t{0}; ch < kChannels; ++ch) sum[ch] += weights[k] * p[ch];
    total += weights[k];
  }
  if (total > 0) {
    for (auto ch = uint32_t{0}; ch < kChannels; ++ch) out[ch] = (uint8_t)((sum[ch] + total / 2) / total);
    return true;
  }
  const auto px = (uint32_t)std::clamp<int64_t>((int64_t)std::floor(x), 0, pano.width - 1);
  const auto& s = spans[px];
  if (s.bottom > s.top) {
    const auto py = (uint32_t)std::clamp<int64_t>((int64_t)std::floor(y), s.top, s.bottom - 1);
    std::copy_n(&pano.buffer[((uint64_t)py * pano.width + px) * kChannels], kChannels, out);
  }
  return false;
}

}  // namespace

auto rectangled(const ImageView& panorama, RectangleReport* report) -> std::optional<OwnedImage> {
  const auto spans = covered_spans(panorama.buffer, panorama.width, panorama.height);
  const auto work = shrunk(panorama, spans);
  if (!work) return std::nullopt;
  const auto ww = work->width, wh = work->height;

  auto warped = Warped{};
  const auto seams = local_warp(*work, warped);

  // The mesh on the rectangle, carried back to the panorama by the local warp.
  const auto columns = std::max(uint32_t{1}, (uint32_t)std::lround(std::sqrt(kRectQuads * ww / wh)));
  const auto rows = std::max(uint32_t{1}, (uint32_t)std::lround(kRectQuads / columns));
  auto mesh = Mesh{.columns = columns, .rows = rows, .column_major = columns >= rows, .input = {}, .output = {}};
  const auto vertices = (columns + 1) * (rows + 1);
  mesh.input.resize(vertices);
  mesh.output.resize(vertices);
  for (auto r = uint32_t{0}; r <= rows; ++r) {
    for (auto c = uint32_t{0}; c <= columns; ++c) {
      const auto x = (double)c * ww / columns, y = (double)r * wh / rows;
      const auto px = std::min((uint32_t)x, ww - 1), py = std::min((uint32_t)y, wh - 1);
      const auto i = (uint64_t)py * ww + px;
      mesh.input[mesh.vertex(r, c)] = Vec2{.x = x + (warped.from_x[i] - (int32_t)px), .y = y + (warped.from_y[i] - (int32_t)py)};
    }
  }

  const auto lines = detect_lines(*work);
  const auto pieces = cut_lines(mesh, lines);

  // E = E_shape / quads + kRectLineWeight E_line / pieces + kRectBoundaryWeight E_boundary.
  const auto n = 2 * vertices;
  const auto stride = mesh.column_major ? rows + 1 : columns + 1;
  auto base = Band{.n = n, .band = 2 * (stride + 1) + 1, .v = {}};
  base.v.assign((uint64_t)n * (base.band + 1), 0.0);
  add_shape(base, mesh, 1.0 / (columns * rows));
  auto boundary = std::vector<double>(n, 0.0);
  for (auto r = uint32_t{0}; r <= rows; ++r) {
    for (auto c = uint32_t{0}; c <= columns; ++c) {
      const auto v = mesh.vertex(r, c);
      if (c == 0 || c == columns) {
        base.at(2 * v, 2 * v) += kRectBoundaryWeight;
        boundary[2 * v] = c == 0 ? 0.0 : kRectBoundaryWeight * ww;
      }
      if (r == 0 || r == rows) {
        base.at(2 * v + 1, 2 * v + 1) += kRectBoundaryWeight;
        boundary[2 * v + 1] = r == 0 ? 0.0 : kRectBoundaryWeight * wh;
      }
    }
  }

  auto theta = std::array<float, kRectLineBins>{};
  auto solution = std::vector<double>{};
  const auto line_weight = pieces.empty() ? 0.0 : kRectLineWeight / (double)pieces.size();
  for (auto iteration = uint32_t{0}; iteration < kRectIterations; ++iteration) {
    auto system = base;
    for (const auto& piece : pieces) {
      // (n . e)^2: e's part across the line's direction rotated by its bin's theta.
      const auto s = (double)sin_f(theta[piece.bin]), co = (double)cos_f(theta[piece.bin]);
      const auto d = piece.direction;
      const auto u = Vec2{.x = co * d.x - s * d.y, .y = s * d.x + co * d.y};
      const auto len = std::sqrt(dot(u, u));
      const auto normal = Vec2{.x = -u.y / len, .y = u.x / len};
      auto g = std::array<double, 8>{};
      for (auto k = uint32_t{0}; k < 4; ++k) {
        g[2 * k] = piece.weight[k] * normal.x;
        g[2 * k + 1] = piece.weight[k] * normal.y;
      }
      system.add_outer(quad_vars(mesh, piece.row, piece.column), g, line_weight);
    }
    solution = boundary;
    if (!solve_band(std::move(system), solution)) return std::nullopt;
    if (iteration + 1 == kRectIterations) break;
    // Each bin's rotation: the mean angle from its pieces' input to output direction.
    auto sum = std::array<double, kRectLineBins>{};
    auto count = std::array<uint32_t, kRectLineBins>{};
    for (const auto& piece : pieces) {
      auto e = Vec2{.x = 0, .y = 0};
      const auto vars = quad_vars(mesh, piece.row, piece.column);
      for (auto k = uint32_t{0}; k < 4; ++k) {
        e.x += piece.weight[k] * solution[vars[2 * k]];
        e.y += piece.weight[k] * solution[vars[2 * k + 1]];
      }
      sum[piece.bin] += (double)atan2_f((float)cross(piece.direction, e), (float)dot(piece.direction, e));
      ++count[piece.bin];
    }
    for (auto b = uint32_t{0}; b < kRectLineBins; ++b) theta[b] = count[b] ? (float)(sum[b] / count[b]) : 0.0f;
  }
  for (auto r = uint32_t{0}; r <= rows; ++r) {
    for (auto c = uint32_t{0}; c <= columns; ++c) {
      const auto v = mesh.vertex(r, c);
      auto p = Vec2{.x = solution[2 * v], .y = solution[2 * v + 1]};
      if (c == 0) p.x = 0;
      if (c == columns) p.x = ww;
      if (r == 0) p.y = 0;
      if (r == rows) p.y = wh;
      mesh.output[v] = p;
    }
  }

  // Warp at full size, triangle by triangle: each output pixel takes the first
  // triangle (quads in row order) that contains its centre.
  const auto f = (double)work->scale;
  const auto out_w = ww * work->scale, out_h = wh * work->scale;
  auto out = OwnedImage{
      .width = out_w,
      .height = out_h,
      .buffer = std::make_unique<uint8_t[]>((uint64_t)out_w * out_h * kChannels),
  };
  auto done = std::vector<uint8_t>((uint64_t)out_w * out_h, 0);
  auto clamped = uint64_t{0};
  for (auto r = uint32_t{0}; r < rows; ++r) {
    for (auto c = uint32_t{0}; c < columns; ++c) {
      for (const auto& tri : kTriangles) {
        auto o = std::array<Vec2, 3>{}, in = std::array<Vec2, 3>{};
        for (auto k = uint32_t{0}; k < 3; ++k) {
          const auto v = mesh.corner(r, c, tri[k]);
          o[k] = Vec2{.x = mesh.output[v].x * f, .y = mesh.output[v].y * f};
          in[k] = Vec2{.x = mesh.input[v].x * f + work->x0, .y = mesh.input[v].y * f + work->y0};
        }
        const auto e1 = o[1] - o[0], e2 = o[2] - o[0];
        const auto area = cross(e1, e2);
        if (!(area != 0)) continue;
        const auto lo_x = std::min({o[0].x, o[1].x, o[2].x}), hi_x = std::max({o[0].x, o[1].x, o[2].x});
        const auto lo_y = std::min({o[0].y, o[1].y, o[2].y}), hi_y = std::max({o[0].y, o[1].y, o[2].y});
        const auto x_first = (uint32_t)std::clamp<int64_t>((int64_t)std::ceil(lo_x - 0.5), 0, out_w);
        const auto x_end = (uint32_t)std::clamp<int64_t>((int64_t)std::floor(hi_x - 0.5) + 1, 0, out_w);
        const auto y_first = (uint32_t)std::clamp<int64_t>((int64_t)std::ceil(lo_y - 0.5), 0, out_h);
        const auto y_end = (uint32_t)std::clamp<int64_t>((int64_t)std::floor(hi_y - 0.5) + 1, 0, out_h);
        constexpr auto kSlack = 1e-9;  // a centre on a shared edge belongs to both: the first one takes it
        for (auto y = y_first; y < y_end; ++y) {
          for (auto x = x_first; x < x_end; ++x) {
            const auto i = (uint64_t)y * out_w + x;
            if (done[i]) continue;
            const auto q = Vec2{.x = x + 0.5, .y = y + 0.5} - o[0];
            const auto b1 = cross(q, e2) / area, b2 = cross(e1, q) / area;
            if (b1 < -kSlack || b2 < -kSlack || b1 + b2 > 1 + kSlack) continue;
            const auto sx = in[0].x + b1 * (in[1].x - in[0].x) + b2 * (in[2].x - in[0].x);
            const auto sy = in[0].y + b1 * (in[1].y - in[0].y) + b2 * (in[2].y - in[0].y);
            clamped += !sample(panorama, spans, sx, sy, &out.buffer[i * kChannels]);
            done[i] = 1;
          }
        }
      }
    }
  }
  if (report) {
    auto unfilled = uint64_t{0};
    for (const auto d : done) unfilled += !d;
    *report = RectangleReport{
        .scale = work->scale,
        .work_width = ww,
        .work_height = wh,
        .seams = seams,
        .lines = (uint32_t)lines.size(),
        .line_pieces = (uint32_t)pieces.size(),
        .mesh_columns = columns,
        .mesh_rows = rows,
        .unfilled = unfilled,
        .clamped = clamped,
    };
  }
  return out;
}
