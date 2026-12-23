// Panorama stitcher, CSC14120 Parallel Programming final project.
// Geometry of stages 5 and 6, shared by every version: homography fitting,
// camera recovery, the panorama's canvas and mapping, and one blended pixel.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - M. Fischler, R. Bolles. Random sample consensus. CACM 1981.
//   - R. Hartley. In defense of the eight-point algorithm. PAMI 1997. (coordinate normalization)
//   - G. Golub, C. Van Loan. Matrix Computations, 4th ed., sec. 5.3 (Householder QR); same scheme
//     as mpmath's linalg.householder.
//   - D. Lemire. Fast random integer generation in an interval. ACM TOMACS 2019. (multiply-shift
//     range reduction)
//   - H.-Y. Shum, R. Szeliski. Construction of panoramic image mosaics with global and local
//     alignment. IJCV 2000; OpenCV cv::detail::focalsFromHomography. (focal length from a
//     homography)
//   - R. Szeliski. Computer Vision: Algorithms and Applications, 2nd ed., 2022. (cylindrical
//     warping, inverse mapping, feathering)

#pragma once

// This is the pipeline's floating-point part. Every version runs this one copy
// of each expression, in the same order, so that GPU results equal V0's bit for
// bit: STITCH_HD functions use only + - * / and sqrt, which IEEE 754 rounds the
// same way everywhere (with -fmad=false). Functions that need sin, cos, atan2
// or acos run on the host in every version.
//
// Those four are not correctly rounded, and math libraries differ in the last
// bit of a float result: macOS's cos and the WebAssembly build's (musl) give
// different tables for one of the sample pairs. They are therefore evaluated in
// double and rounded to float once. A double result is off by at most an ulp of
// a double, so its rounding to float agrees across libraries unless the exact
// value lies within that distance of a float rounding boundary.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <utility>

#include "common.h"
#include "rng.h"

// Callable from CUDA kernels when compiled by nvcc.
#ifdef __CUDACC__
#define STITCH_HD __host__ __device__
#else
#define STITCH_HD
#endif

struct Point2 {
  float x;
  float y;
};

// ---- Keypoint positions ------------------------------------------------------

// A level-l pixel's position in level 0 (pixel centers aligned).
// `s` is its level's kLevelScale entry.
STITCH_HD inline auto base_position(const Keypoint& k, float s) -> Point2 {
  return Point2{.x = ((float)k.x + 0.5f) * s - 0.5f, .y = ((float)k.y + 0.5f) * s - 0.5f};
}

inline auto base_position(const Keypoint& k) -> Point2 {
  return base_position(k, kLevelScale[k.level]);
}

// ---- Homography estimation (stage 5) -----------------------------------------

// One match as a point pair: `b` in image B maps to `a` in image A.
struct Correspondence {
  Point2 a;
  Point2 b;
};

using CorrespondenceList = BoundedList<Correspondence, kMaxKeypoints>;
using Sample = std::array<uint32_t, 4>;
using SampleList = BoundedList<Sample, kRansacIterations>;

// Uniform integer in [0, n) (Lemire's multiply-shift; bias < n / 2^64).
inline auto uniform_below(Generator& rng, uint32_t n) -> uint32_t {
  return ((__uint128_t)rng.next() * n) >> 64;
}

// kRansacIterations groups of 4 distinct indices in [0, n), drawn in order.
inline auto draw_samples(uint32_t n) -> std::unique_ptr<SampleList> {
  auto rng = Generator::from_seed(kRansacSeed);
  auto out = make_list<SampleList>();
  for (auto k = uint32_t{0}; k < kRansacIterations; ++k) {
    auto s = Sample{};
    for (auto i = uint32_t{0}; i < 4; ++i) {
      do {
        s[i] = uniform_below(rng, n);
      } while (std::find(s.begin(), s.begin() + i, s[i]) != s.begin() + i);
    }
    out->push(s);
  }
  return out;
}

// Applies H to p. Returns false when the point maps behind the camera
// (w <= 0), which can't be a valid correspondence.
STITCH_HD inline auto project(const Homography& h, Point2 p, Point2& out) -> bool {
  const auto* m = h.m;
  const auto w = m[6] * p.x + m[7] * p.y + m[8];
  if (w <= kMinDepth) return false;
  out = Point2{.x = (m[0] * p.x + m[1] * p.y + m[2]) / w, .y = (m[3] * p.x + m[4] * p.y + m[5]) / w};
  return true;
}

STITCH_HD inline auto is_inlier(const Homography& h, const Correspondence& c) -> bool {
  auto p = Point2{};
  if (!project(h, c.b, p)) return false;
  const auto dx = p.x - c.a.x, dy = p.y - c.a.y;
  return dx * dx + dy * dy <= kInlierThreshold * kInlierThreshold;
}

// Similarity (scale s, then translate) that moves the points' centroid to the
// origin and their mean distance from it to sqrt(2) (Hartley normalization).
struct Normalization {
  float s;
  float tx;
  float ty;

  STITCH_HD auto apply(Point2 p) const -> Point2 { return {.x = s * p.x + tx, .y = s * p.y + ty}; }
};

// Of one side (a or b) of the n correspondences.
STITCH_HD inline auto normalization(const Correspondence* cs, uint32_t n, Point2 Correspondence::*side) -> Normalization {
  auto cx = 0.0f, cy = 0.0f;
  for (auto i = uint32_t{0}; i < n; ++i) {
    cx += (cs[i].*side).x;
    cy += (cs[i].*side).y;
  }
  cx /= n;
  cy /= n;
  auto mean = 0.0f;
  for (auto i = uint32_t{0}; i < n; ++i) {
    const auto dx = (cs[i].*side).x - cx, dy = (cs[i].*side).y - cy;
    mean += std::sqrt(dx * dx + dy * dy);  // not hypot: CUDA rounds that differently
  }
  mean /= n;
  const auto s = mean > kSingularTolerance ? std::numbers::sqrt2_v<float> / mean : 1.0f;
  return Normalization{.s = s, .tx = -s * cx, .ty = -s * cy};
}

// Row-major 3x3 matrix.
using Mat3 = std::array<float, 9>;

STITCH_HD inline auto mul3(const Mat3& p, const Mat3& q) -> Mat3 {
  auto r = Mat3{};
  for (auto i = int32_t{0}; i < 3; ++i)
    for (auto j = int32_t{0}; j < 3; ++j)
      for (auto k = int32_t{0}; k < 3; ++k) r[i * 3 + j] += p[i * 3 + k] * q[k * 3 + j];
  return r;
}

// One DLT equation: 8 coefficients of (h0..h7) and the right-hand side.
using EquationRow = std::array<float, 9>;
// Two equations per correspondence, for the refit on up to every match.
using EquationList = BoundedList<EquationRow, 2 * kMaxKeypoints>;

// Least-squares solution of the m >= 8 equations rows * x = rhs by Householder
// QR (Golub & Van Loan, Matrix Computations, 4th ed., sec. 5.3; same scheme as
// mpmath's linalg.householder). For m == 8 it is the exact solution. Works on
// rows in place. Empty if the system is (near) rank-deficient.
STITCH_HD inline auto solve_least_squares(EquationRow* rows, uint32_t m) -> std::optional<std::array<float, 8>> {
  for (auto k = uint32_t{0}; k < 8; ++k) {
    // Reflect column k (rows k..m) onto e_k: v = column - alpha * e_k.
    auto s = 0.0f;
    for (auto i = k; i < m; ++i) s += rows[i][k] * rows[i][k];
    const auto norm = std::sqrt(s);
    if (norm < kSingularTolerance) return {};
    const auto alpha = rows[k][k] > 0 ? -norm : norm;  // sign avoids cancellation
    const auto kappa = 1 / (s - alpha * rows[k][k]);    // 2 / (v^T v)
    rows[k][k] -= alpha;                                // column k now holds v
    // Apply I - 2 v v^T / (v^T v) to the later columns, right-hand side included.
    for (auto c = k + 1; c < 9; ++c) {
      auto dot = 0.0f;
      for (auto i = k; i < m; ++i) dot += rows[i][k] * rows[i][c];
      const auto f = dot * kappa;
      for (auto i = k; i < m; ++i) rows[i][c] -= f * rows[i][k];
    }
    rows[k][k] = alpha;  // R's diagonal entry
  }
  // Back-substitute R x = (Q^T rhs)[0..8).
  auto x = std::array<float, 8>{};
  for (auto r = int32_t{7}; r >= 0; --r) {
    auto v = rows[r][8];
    for (auto c = r + 1; c < 8; ++c) v -= rows[r][c] * x[c];
    x[r] = v / rows[r][r];
  }
  return x;
}

// DLT with h33 = 1 in Hartley-normalized coordinates on n >= 4
// correspondences, solved by least squares (exact for n == 4). `rows` must
// hold 2n equations. Empty if the correspondences are degenerate.
STITCH_HD inline auto fit_homography(const Correspondence* cs, uint32_t n, EquationRow* rows) -> std::optional<Homography> {
  const auto na = normalization(cs, n, &Correspondence::a);
  const auto nb = normalization(cs, n, &Correspondence::b);

  for (auto i = uint32_t{0}; i < n; ++i) {
    const auto a = na.apply(cs[i].a), b = nb.apply(cs[i].b);
    rows[2 * i] = EquationRow{b.x, b.y, 1, 0, 0, 0, -a.x * b.x, -a.x * b.y, a.x};
    rows[2 * i + 1] = EquationRow{0, 0, 0, b.x, b.y, 1, -a.y * b.x, -a.y * b.y, a.y};
  }
  const auto solution = solve_least_squares(rows, 2 * n);
  if (!solution) return {};
  const auto& h = *solution;

  // Undo the normalizations: H = Na^-1 * Hn * Nb.
  const auto hn = Mat3{h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1};
  const auto nb_m = Mat3{nb.s, 0, nb.tx, 0, nb.s, nb.ty, 0, 0, 1};
  const auto na_inv = Mat3{1 / na.s, 0, -na.tx / na.s, 0, 1 / na.s, -na.ty / na.s, 0, 0, 1};
  const auto full = mul3(na_inv, mul3(hn, nb_m));
  if (std::abs(full[8]) < kSingularTolerance) return {};
  auto out = Homography{};
  for (auto i = int32_t{0}; i < 9; ++i) out.m[i] = full[i] / full[8];
  return out;
}

STITCH_HD inline auto count_inliers(const Homography& h, const Correspondence* cs, uint32_t n) -> uint32_t {
  auto count = uint32_t{0};
  for (auto i = uint32_t{0}; i < n; ++i) count += is_inlier(h, cs[i]);
  return count;
}

// ---- Projection, canvas and blending (stage 6) -------------------------------

// Exact inverse (adjugate / determinant). Not rescaled, so w keeps its sign.
inline auto invert(const Homography& h) -> std::optional<Homography> {
  const auto* m = h.m;
  const auto c0 = m[4] * m[8] - m[5] * m[7];
  const auto c1 = m[5] * m[6] - m[3] * m[8];
  const auto c2 = m[3] * m[7] - m[4] * m[6];
  const auto det = m[0] * c0 + m[1] * c1 + m[2] * c2;
  if (std::abs(det) < kMinDeterminant) return std::nullopt;
  const auto adj = std::array<float, 9>{
      c0, m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
      c1, m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
      c2, m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3],
  };
  auto out = Homography{};
  for (auto i = int32_t{0}; i < 9; ++i) out.m[i] = adj[i] / det;
  return out;
}

inline auto center_of(const ImageView& img) -> Point2 {
  return {.x = (float)(img.width - 1) / 2, .y = (float)(img.height - 1) / 2};
}

// Pixel centers of the four corners: top left, top right, bottom left, bottom right.
inline auto corners_of(const ImageView& img) -> std::array<Point2, 4> {
  const auto w = (float)(img.width - 1), h = (float)(img.height - 1);
  return {Point2{0, 0}, Point2{w, 0}, Point2{0, h}, Point2{w, h}};
}

struct Ray {
  float x;
  float y;
  float z;
};

// M * d for a row-major 3x3 matrix. With a rotation, d in another camera's
// frame; with a homography, d = (x, y, 1) to a homogeneous point.
STITCH_HD inline auto transform(const float* m, Ray d) -> Ray {
  return {
      .x = m[0] * d.x + m[1] * d.y + m[2] * d.z,
      .y = m[3] * d.x + m[4] * d.y + m[5] * d.z,
      .z = m[6] * d.x + m[7] * d.y + m[8] * d.z,
  };
}

// H' = T_A^-1 * H * T_B, normalized to H'[8] == 1: H with both origins moved
// to the image centers.
inline auto centered(const Homography& h, Point2 ca, Point2 cb) -> std::optional<Mat3> {
  const auto ta_inv = Mat3{1, 0, -ca.x, 0, 1, -ca.y, 0, 0, 1};
  const auto tb = Mat3{1, 0, cb.x, 0, 1, cb.y, 0, 0, 1};
  auto hc = mul3(ta_inv, mul3(Mat3{h.m[0], h.m[1], h.m[2], h.m[3], h.m[4], h.m[5], h.m[6], h.m[7], h.m[8]}, tb));
  if (std::abs(hc[8]) < kSingularTolerance) return std::nullopt;
  for (auto& v : hc) v /= hc[8];
  return hc;
}

// Focal length from the centered H'. M = K^-1 H' K must be a scaled rotation:
// its first two columns, and its first two rows, are orthogonal and of equal
// length. Each pair of constraints gives f^2; keep the better-conditioned one
// (larger denominator) if positive. Returns 0 when there is no estimate.
inline auto focal_from_centered(const Mat3& m) -> float {
  const auto pick = [](float num1, float den1, float num2, float den2) -> float {
    const auto v1 = std::abs(den1) > kMinFocalDenominator ? num1 / den1 : -1.0f;
    const auto v2 = std::abs(den2) > kMinFocalDenominator ? num2 / den2 : -1.0f;
    const auto first = std::abs(den1) >= std::abs(den2);
    const auto best = first ? v1 : v2, other = first ? v2 : v1;
    return best > 0 ? best : other;  // <= 0 means no estimate
  };
  const auto f2_cols = pick(-(m[0] * m[1] + m[3] * m[4]), m[6] * m[7],
                            m[0] * m[0] + m[3] * m[3] - m[1] * m[1] - m[4] * m[4], m[7] * m[7] - m[6] * m[6]);
  // The row constraints are linear in 1/f^2: num / den = 1/f^2.
  const auto inv_f2_rows = pick(-(m[0] * m[3] + m[1] * m[4]), m[2] * m[5],
                                m[0] * m[0] + m[1] * m[1] - m[3] * m[3] - m[4] * m[4], m[5] * m[5] - m[2] * m[2]);
  if (f2_cols > 0 && inv_f2_rows > 0) return std::sqrt(std::sqrt(f2_cols / inv_f2_rows));  // geometric mean
  if (f2_cols > 0) return std::sqrt(f2_cols);
  if (inv_f2_rows > 0) return 1 / std::sqrt(inv_f2_rows);
  return 0;
}

// R = K^-1 H' K, scaled to det 1, then made orthonormal by Gram-Schmidt on its
// rows (r2 = r0 x r1 keeps it a proper rotation). Empty if det <= 0.
inline auto rotation_from_centered(const Mat3& m, float f) -> std::optional<Mat3> {
  auto r = Mat3{m[0], m[1], m[2] / f, m[3], m[4], m[5] / f, f * m[6], f * m[7], m[8]};
  const auto det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) +
                   r[2] * (r[3] * r[7] - r[4] * r[6]);
  if (det <= 0) return std::nullopt;
  const auto scale = std::cbrt(det);
  for (auto& v : r) v /= scale;
  const auto dot = [&](int32_t i, int32_t j) { return r[i * 3] * r[j * 3] + r[i * 3 + 1] * r[j * 3 + 1] + r[i * 3 + 2] * r[j * 3 + 2]; };
  const auto normalize = [&](int32_t i) {
    const auto n = std::sqrt(dot(i, i));
    for (auto k = int32_t{0}; k < 3; ++k) r[i * 3 + k] /= n;
  };
  normalize(0);
  const auto d01 = dot(0, 1);
  for (auto k = int32_t{0}; k < 3; ++k) r[3 + k] -= d01 * r[k];
  normalize(1);
  r[6] = r[1] * r[5] - r[2] * r[4];
  r[7] = r[2] * r[3] - r[0] * r[5];
  r[8] = r[0] * r[4] - r[1] * r[3];
  return r;
}

// Ray through pixel p of an image centered at c, in that camera's frame.
inline auto ray_through(Point2 p, Point2 c, float f) -> Ray {
  return {.x = (p.x - c.x) / f, .y = (p.y - c.y) / f, .z = 1};
}

// sin, cos, atan2, hypot and acos for float arguments, evaluated in double (see
// the note at the top).
inline auto sin_f(float t) -> float { return (float)std::sin((double)t); }
inline auto cos_f(float t) -> float { return (float)std::cos((double)t); }
inline auto atan2_f(float y, float x) -> float { return (float)std::atan2((double)y, (double)x); }
inline auto hypot_f(float x, float y) -> float { return (float)std::hypot((double)x, (double)y); }
inline auto acos_f(float x) -> float { return (float)std::acos((double)x); }

inline auto angle_between(Ray d, Ray e) -> float {
  const auto dot = d.x * e.x + d.y * e.y + d.z * e.z;
  const auto norms = std::sqrt((d.x * d.x + d.y * d.y + d.z * d.z) * (e.x * e.x + e.y * e.y + e.z * e.z));
  return acos_f(std::min(1.0f, dot / norms));
}

// Whether the camera reproduces h: for each of B's corners, the ray h implies
// in A's frame and the ray the camera implies (R times B's ray) differ by at
// most max_error px, measured as f times their angle. An angle, unlike a
// distance in A's image plane, isn't inflated by perspective for corners far
// off A's axis.
inline auto reproduces(const Homography& h, const Camera& camera, const ImageView& a, const ImageView& b, float max_error)
    -> bool {
  const auto ca = center_of(a), cb = center_of(b);
  for (const auto corner : corners_of(b)) {
    auto p = Point2{};
    if (!project(h, corner, p)) return false;
    const auto by_h = ray_through(p, ca, camera.f);
    const auto by_camera = transform(camera.r, ray_through(corner, cb, camera.f));
    if (!(camera.f * angle_between(by_h, by_camera) <= max_error)) return false;
  }
  return true;
}

// Focal length and rotation from H, assuming a camera that only rotates
// (see common.h). Empty if no plausible camera reproduces H.
inline auto camera_from_homography(const Homography& h, const ImageView& a, const ImageView& b) -> std::optional<Camera> {
  const auto ca = center_of(a), cb = center_of(b);
  const auto m = centered(h, ca, cb);
  if (!m) return std::nullopt;
  const auto f = focal_from_centered(*m);
  const auto width = (float)a.width;
  if (!(f >= kMinFocalScale * width && f <= kMaxFocalScale * width)) return std::nullopt;
  const auto r = rotation_from_centered(*m, f);
  if (!r) return std::nullopt;

  auto camera = Camera{.f = f, .r = {}};
  std::copy(r->begin(), r->end(), camera.r);
  if (!reproduces(h, camera, a, b, kMaxCameraModelError * width)) return std::nullopt;
  return camera;
}

// Pixel where the ray hits an image centered at c with focal length f. False
// if the ray points away from the image plane.
STITCH_HD inline auto project_ray(Ray d, float f, Point2 c, Point2& out) -> bool {
  if (d.z <= kMinDepth) return false;
  out = Point2{.x = f * d.x / d.z + c.x, .y = f * d.y / d.z + c.y};
  return true;
}

// Canvas pixel (0, 0) sits at (x0, y0) in panorama coordinates.
struct Canvas {
  int32_t x0;
  int32_t y0;
  uint32_t width;
  uint32_t height;

  // Panorama coordinates of canvas column cx, row cy, and pixel (cx, cy).
  STITCH_HD auto x(uint32_t cx) const -> float { return (float)((int32_t)cx + x0); }
  STITCH_HD auto y(uint32_t cy) const -> float { return (float)((int32_t)cy + y0); }
  STITCH_HD auto point(uint32_t cx, uint32_t cy) const -> Point2 { return {.x = x(cx), .y = y(cy)}; }
};

// Bounding box of panorama-coordinate points, in whole pixels.
struct Bounds {
  float min_x = std::numeric_limits<float>::max();
  float min_y = std::numeric_limits<float>::max();
  float max_x = std::numeric_limits<float>::lowest();
  float max_y = std::numeric_limits<float>::lowest();

  auto add(Point2 p) -> void {
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
  }

  // Empty if the canvas would exceed kMaxCanvasScale times A's area.
  auto canvas(const ImageView& a) const -> std::optional<Canvas> {
    return canvas_within(kMaxCanvasScale * (float)a.width * (float)a.height);
  }

  // Empty if the canvas would exceed max_area pixels. Checked in float first,
  // so wild coordinates can't overflow the integer sizes.
  auto canvas_within(float max_area) const -> std::optional<Canvas> {
    const auto area = (max_x - min_x + 1) * (max_y - min_y + 1);
    if (!(area <= max_area)) return std::nullopt;
    const auto x0 = (int32_t)std::floor(min_x), y0 = (int32_t)std::floor(min_y);
    return Canvas{
        .x0 = x0,
        .y0 = y0,
        .width = (uint32_t)((int32_t)std::ceil(max_x) - x0 + 1),
        .height = (uint32_t)((int32_t)std::ceil(max_y) - y0 + 1),
    };
  }
};

// Calls visit(x, y) for points along the image border, every
// kBorderSampleStep px, corners included.
template <class Visit>
inline auto for_each_border_point(const ImageView& img, Visit visit) -> void {
  const auto w = img.width - 1, h = img.height - 1;
  for (auto x = uint32_t{0};; x = std::min(x + kBorderSampleStep, w)) {
    visit((float)x, 0.0f);
    visit((float)x, (float)h);
    if (x == w) break;
  }
  for (auto y = uint32_t{0};; y = std::min(y + kBorderSampleStep, h)) {
    visit(0.0f, (float)y);
    visit((float)w, (float)y);
    if (y == h) break;
  }
}

// Planar panorama: A's frame, extended. A's pixels map to themselves.
struct PlanarMapping {
  static constexpr auto kExactA = true;  // to_a always lands on a whole pixel

  Homography h_inv;  // panorama (A's frame) -> B
  Canvas canvas;

  STITCH_HD auto to_a(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    p = canvas.point(cx, cy);
    return true;
  }
  STITCH_HD auto to_b(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    return project(h_inv, canvas.point(cx, cy), p);
  }
};

inline auto planar_mapping(const ImageView& a, const ImageView& b, const Homography& h) -> std::optional<PlanarMapping> {
  const auto h_inv = invert(h);
  if (!h_inv) return std::nullopt;
  auto bounds = Bounds{};
  bounds.add({0, 0});
  bounds.add({(float)(a.width - 1), (float)(a.height - 1)});
  for (const auto corner : corners_of(b)) {
    auto p = Point2{};
    if (!project(h, corner, p)) return std::nullopt;
    bounds.add(p);
  }
  const auto canvas = bounds.canvas(a);
  if (!canvas) return std::nullopt;
  return PlanarMapping{.h_inv = *h_inv, .canvas = *canvas};
}

// Cylindrical panorama around A's vertical axis: canvas pixel (u, v) is the
// ray (sin t, v / f, cos t) with t = u / f, in A's camera frame. The camera only
// shapes the canvas: B is reached through H itself, so the overlap is aligned as
// well as H aligns it, not as well as the camera model approximates H.
struct CylindricalMapping {
  static constexpr auto kExactA = false;

  float f;
  Point2 center_a;
  Mat3 ray_to_b;  // ray in A's frame -> homogeneous pixel of B: H^-1 * K_A
  Canvas canvas;
  const float* sin_t;  // per canvas column, see Cylinder
  const float* cos_t;

  STITCH_HD auto ray(uint32_t cx, uint32_t cy) const -> Ray {
    return {.x = sin_t[cx], .y = canvas.y(cy) / f, .z = cos_t[cx]};
  }
  STITCH_HD auto to_a(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    return project_ray(ray(cx, cy), f, center_a, p);
  }
  STITCH_HD auto to_b(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    const auto q = transform(ray_to_b.data(), ray(cx, cy));
    if (q.z <= kMinDepth) return false;
    p = Point2{.x = q.x / q.z, .y = q.y / q.z};
    return true;
  }
};

// A cylindrical mapping and the host tables it points to.
struct Cylinder {
  std::unique_ptr<float[]> sin_t;
  std::unique_ptr<float[]> cos_t;
  CylindricalMapping mapping;
};

// Cylinder of radius f (the camera's focal length) showing A and B mapped by h.
inline auto cylindrical_mapping(const ImageView& a, const ImageView& b, const Homography& h, float f)
    -> std::optional<Cylinder> {
  const auto h_inv = invert(h);
  if (!h_inv) return std::nullopt;
  const auto ca = center_of(a);
  // Border points of each image, as rays in A's frame, onto the cylinder.
  auto bounds = Bounds{};
  const auto add_ray = [&](Ray d) {
    bounds.add({.x = f * atan2_f(d.x, d.z), .y = f * d.y / hypot_f(d.x, d.z)});
  };
  for_each_border_point(a, [&](float x, float y) { add_ray({.x = (x - ca.x) / f, .y = (y - ca.y) / f, .z = 1}); });
  for_each_border_point(b, [&](float x, float y) {
    const auto q = transform(h.m, {.x = x, .y = y, .z = 1});  // homogeneous pixel of A
    add_ray({.x = (q.x - ca.x * q.z) / f, .y = (q.y - ca.y * q.z) / f, .z = q.z});
  });
  const auto canvas = bounds.canvas(a);
  if (!canvas) return std::nullopt;

  auto sin_t = std::make_unique_for_overwrite<float[]>(canvas->width);
  auto cos_t = std::make_unique_for_overwrite<float[]>(canvas->width);
  for (auto cx = uint32_t{0}; cx < canvas->width; ++cx) {
    const auto t = canvas->x(cx) / f;
    sin_t[cx] = sin_f(t);
    cos_t[cx] = cos_f(t);
  }
  const auto k_a = Mat3{f, 0, ca.x, 0, f, ca.y, 0, 0, 1};
  const auto mapping = CylindricalMapping{
      .f = f,
      .center_a = ca,
      .ray_to_b = mul3(std::to_array(h_inv->m), k_a),
      .canvas = *canvas,
      .sin_t = sin_t.get(),
      .cos_t = cos_t.get(),
  };
  return Cylinder{.sin_t = std::move(sin_t), .cos_t = std::move(cos_t), .mapping = mapping};
}

STITCH_HD inline auto smoothstep(float t) -> float {
  return t * t * (3 - 2 * t);
}

// Distance (+1) from p to the border of img.
STITCH_HD inline auto edge_distance(const ImageView& img, Point2 p) -> float {
  return std::min(std::min(p.x, p.y), std::min((float)(img.width - 1) - p.x, (float)(img.height - 1) - p.y)) + 1;
}

// Feathering weight of B where A (at qa) and B (at qb) both cover a pixel:
// each image fades out toward its own border (see common.h).
STITCH_HD inline auto overlap_weight_b(const ImageView& a, Point2 qa, const ImageView& b, Point2 qb) -> float {
  const auto da = edge_distance(a, qa), db = edge_distance(b, qb);
  return smoothstep(db / (da + db));
}

STITCH_HD inline auto inside(const ImageView& img, Point2 p) -> bool {
  return p.x >= 0 && p.y >= 0 && p.x <= (float)(img.width - 1) && p.y <= (float)(img.height - 1);
}

// Bilinear sample of all channels at q, which must lie inside the image.
STITCH_HD inline auto sample_bilinear(const ImageView& img, Point2 q, std::array<float, kChannels>& out) -> void {
  const auto x0 = (uint32_t)q.x, y0 = (uint32_t)q.y;  // q >= 0, so truncation is floor
  const auto x1 = std::min(x0 + 1, img.width - 1), y1 = std::min(y0 + 1, img.height - 1);
  const auto fx = q.x - (float)x0, fy = q.y - (float)y0;
  const auto* p00 = &img.buffer[((uint64_t)y0 * img.width + x0) * kChannels];
  const auto* p10 = &img.buffer[((uint64_t)y0 * img.width + x1) * kChannels];
  const auto* p01 = &img.buffer[((uint64_t)y1 * img.width + x0) * kChannels];
  const auto* p11 = &img.buffer[((uint64_t)y1 * img.width + x1) * kChannels];
  for (auto c = uint32_t{0}; c < kChannels; ++c) {
    const auto top = p00[c] + fx * (p10[c] - p00[c]);
    const auto bottom = p01[c] + fx * (p11[c] - p01[c]);
    out[c] = top + fy * (bottom - top);
  }
}

// Canvas pixel (cx, cy): pulled from A and B through `mapping`, feathered where
// both cover it. Leaves dst alone when neither does.
template <class Mapping>
[[gnu::always_inline]] STITCH_HD inline auto blend_pixel(const ImageView& a, const ImageView& b, const Mapping& mapping, uint32_t cx,
                                  uint32_t cy, uint8_t* dst) -> void {
  auto qa = Point2{}, qb = Point2{};
  const auto in_a = mapping.to_a(cx, cy, qa) && inside(a, qa);
  const auto in_b = mapping.to_b(cx, cy, qb) && inside(b, qb);
  if (!in_a && !in_b) return;

  auto pa = std::array<float, kChannels>{}, pb = std::array<float, kChannels>{};
  if (in_a) {
    if constexpr (Mapping::kExactA) {
      const auto* src = &a.buffer[((uint64_t)qa.y * a.width + (uint64_t)qa.x) * kChannels];
      for (auto c = uint32_t{0}; c < kChannels; ++c) pa[c] = src[c];
    } else {
      sample_bilinear(a, qa, pa);
    }
  }
  if (in_b) sample_bilinear(b, qb, pb);
  const auto weight_b = !in_a ? 1.0f : !in_b ? 0.0f : overlap_weight_b(a, qa, b, qb);

  for (auto c = uint32_t{0}; c < kChannels; ++c) {
    const auto v = pa[c] + weight_b * (pb[c] - pa[c]);
    dst[c] = std::clamp(v + 0.5f, 0.0f, 255.0f);
  }
}
