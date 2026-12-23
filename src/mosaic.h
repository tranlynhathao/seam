// Panorama stitcher, CSC14120 Parallel Programming final project.
// More than two images, shared by every version that stitches them: the
// cameras of all shots from their neighbours' homographies, refined together
// (bundle adjustment), the panorama levelled, the cylindrical canvas and every
// image's mapping onto it, exposure gains, and one blended pixel.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - M. Brown, D. Lowe. Automatic panoramic image stitching using invariant features. IJCV 2007.
//     (bundle adjustment of one focal length and the rotations, automatic straightening, gain
//     compensation)
//   - H.-Y. Shum, R. Szeliski. Construction of panoramic image mosaics with global and local
//     alignment. IJCV 2000. (global alignment of rotations)
//   - J. Nocedal, S. Wright. Numerical Optimization, 2nd ed., 2006, sec. 10.3. (Levenberg-Marquardt)
//   - G. Golub, C. Van Loan. Matrix Computations, 4th ed., sec. 4.2 (Cholesky) and sec. 8.5
//     (Jacobi's method for the symmetric eigenproblem).

#pragma once

// The cameras, levelling and gains are solved in double on the host, in every
// version, with + - * / and sqrt only: IEEE 754 rounds those the same way
// everywhere, so every platform gets the same bits (rotations are updated by
// the Cayley transform, which is rational, rather than by sin and cos). The
// results are rounded to float once. Mapping and blending are float, as in
// geometry.h, and STITCH_HD ones also run in kernels.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "common.h"
#include "geometry.h"

// One pair of neighbours: image i + 1's points (b) and where they lie in
// image i (a), with their homography (b into a) and the matches it fits.
struct PairAlignment {
  Homography h;
  std::span<const Correspondence> inliers;
};

// h's inliers among cs.
inline auto inliers_of(const Homography& h, const CorrespondenceList& cs) -> std::unique_ptr<CorrespondenceList> {
  auto out = make_list<CorrespondenceList>();
  for (auto i = uint32_t{0}; i < cs.len; ++i)
    if (is_inlier(h, cs.data[i])) out->push(cs.data[i]);
  return out;
}

// Every shot's camera in the panorama's frame: x right, y down (the cylinder's
// axis), z forward. Rays are relative to each image's center, as in Camera.
struct Rig {
  float f;              // shared focal length in pixels
  std::vector<Mat3> r;  // r[k]: image k's camera frame -> panorama frame
};

// ---- Double-precision helpers --------------------------------------------------

using Vec3d = std::array<double, 3>;
using Mat3d = std::array<double, 9>;  // row-major

inline auto mul3d(const Mat3d& p, const Mat3d& q) -> Mat3d {
  auto r = Mat3d{};
  for (auto i = int32_t{0}; i < 3; ++i)
    for (auto j = int32_t{0}; j < 3; ++j)
      for (auto k = int32_t{0}; k < 3; ++k) r[i * 3 + j] += p[i * 3 + k] * q[k * 3 + j];
  return r;
}

inline auto transposed(const Mat3d& m) -> Mat3d {
  return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]};
}

inline auto apply3d(const Mat3d& m, const Vec3d& v) -> Vec3d {
  return {
      m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
      m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
      m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  };
}

inline auto dot3d(const Vec3d& a, const Vec3d& b) -> double {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline auto cross3d(const Vec3d& a, const Vec3d& b) -> Vec3d {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

inline auto column(const Mat3d& m, int32_t j) -> Vec3d {
  return {m[j], m[3 + j], m[6 + j]};
}

constexpr auto kIdentity3d = Mat3d{1, 0, 0, 0, 1, 0, 0, 0, 1};

// The Cayley transform of w: the rotation (I - W)^-1 (I + W) with W = [w]x,
// in closed form I + 2 (W + W^2) / (1 + |w|^2). Near w = 0 it is I + 2W.
inline auto cayley(const Vec3d& w) -> Mat3d {
  const auto s = 2 / (1 + dot3d(w, w));
  const auto x = w[0], y = w[1], z = w[2];
  // W^2 = w w^T - |w|^2 I
  const auto ww = dot3d(w, w);
  return {
      1 + s * (x * x - ww), s * (-z + x * y), s * (y + x * z),
      s * (z + y * x), 1 + s * (y * y - ww), s * (-x + y * z),
      s * (-y + z * x), s * (x + z * y), 1 + s * (z * z - ww),
  };
}

// Nearest rotation by Gram-Schmidt on the rows (r2 = r0 x r1).
inline auto orthonormalized(const Mat3d& m) -> Mat3d {
  auto r0 = Vec3d{m[0], m[1], m[2]}, r1 = Vec3d{m[3], m[4], m[5]};
  const auto n0 = std::sqrt(dot3d(r0, r0));
  for (auto& v : r0) v /= n0;
  const auto d = dot3d(r0, r1);
  for (auto k = int32_t{0}; k < 3; ++k) r1[k] -= d * r0[k];
  const auto n1 = std::sqrt(dot3d(r1, r1));
  for (auto& v : r1) v /= n1;
  const auto r2 = cross3d(r0, r1);
  return {r0[0], r0[1], r0[2], r1[0], r1[1], r1[2], r2[0], r2[1], r2[2]};
}

// Solves the symmetric positive definite n x n system a x = b in place by
// Cholesky (a's lower triangle becomes L). False if a isn't positive definite.
STITCH_HD inline auto solve_cholesky(double* a, double* b, uint32_t n) -> bool {
  for (auto j = uint32_t{0}; j < n; ++j) {
    auto d = a[j * n + j];
    for (auto k = uint32_t{0}; k < j; ++k) d -= a[j * n + k] * a[j * n + k];
    if (!(d > 0)) return false;
    const auto l = std::sqrt(d);
    a[j * n + j] = l;
    for (auto i = j + 1; i < n; ++i) {
      auto v = a[i * n + j];
      for (auto k = uint32_t{0}; k < j; ++k) v -= a[i * n + k] * a[j * n + k];
      a[i * n + j] = v / l;
    }
  }
  for (auto i = uint32_t{0}; i < n; ++i) {  // L y = b
    auto v = b[i];
    for (auto k = uint32_t{0}; k < i; ++k) v -= a[i * n + k] * b[k];
    b[i] = v / a[i * n + i];
  }
  for (auto i = n; i-- > 0;) {  // L^T x = y
    auto v = b[i];
    for (auto k = i + 1; k < n; ++k) v -= a[k * n + i] * b[k];
    b[i] = v / a[i * n + i];
  }
  return true;
}

// Eigenvalues (ascending) and unit eigenvectors (columns, in the same order) of
// a symmetric 3x3 matrix, by cyclic Jacobi rotations.
struct Eigen3 {
  Vec3d values;
  Mat3d vectors;
};

inline auto symmetric_eigen(const Mat3d& m) -> Eigen3 {
  auto a = m;
  auto v = kIdentity3d;
  for (auto sweep = int32_t{0}; sweep < 50; ++sweep) {
    const auto off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
    const auto diag = a[0] * a[0] + a[4] * a[4] + a[8] * a[8];
    if (!(off > 1e-30 * diag)) break;
    for (const auto [p, q] : {std::array{0, 1}, std::array{0, 2}, std::array{1, 2}}) {
      const auto apq = a[p * 3 + q];
      if (apq == 0) continue;
      const auto theta = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq);
      const auto t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1));
      const auto c = 1 / std::sqrt(t * t + 1), s = t * c;
      for (auto k = int32_t{0}; k < 3; ++k) {  // columns p and q
        const auto kp = a[k * 3 + p], kq = a[k * 3 + q];
        a[k * 3 + p] = c * kp - s * kq;
        a[k * 3 + q] = s * kp + c * kq;
      }
      for (auto k = int32_t{0}; k < 3; ++k) {  // rows p and q
        const auto pk = a[p * 3 + k], qk = a[q * 3 + k];
        a[p * 3 + k] = c * pk - s * qk;
        a[q * 3 + k] = s * pk + c * qk;
      }
      for (auto k = int32_t{0}; k < 3; ++k) {
        const auto kp = v[k * 3 + p], kq = v[k * 3 + q];
        v[k * 3 + p] = c * kp - s * kq;
        v[k * 3 + q] = s * kp + c * kq;
      }
    }
  }
  auto order = std::array{0, 1, 2};
  std::sort(order.begin(), order.end(), [&](int32_t i, int32_t j) {
    return a[i * 4] < a[j * 4] || (a[i * 4] == a[j * 4] && i < j);
  });
  auto out = Eigen3{};
  for (auto i = int32_t{0}; i < 3; ++i) {
    out.values[i] = a[order[i] * 4];
    for (auto k = int32_t{0}; k < 3; ++k) out.vectors[k * 3 + i] = v[k * 3 + order[i]];
  }
  return out;
}

// ---- Cameras -----------------------------------------------------------------

struct RigD {
  double f;
  std::vector<Mat3d> r;
};

inline auto to_double(const Mat3& m) -> Mat3d {
  auto out = Mat3d{};
  for (auto i = int32_t{0}; i < 9; ++i) out[i] = (double)m[i];
  return out;
}

// First guess: the median of the focal lengths the pairs' homographies give,
// each pair's rotation (from its own camera, or recovered with that median f),
// chained from the first image and re-expressed in the middle image's frame.
// Empty if no pair gives a focal length or a pair gives no rotation.
inline auto initial_rig(std::span<const ImageView> images, std::span<const PairAlignment> pairs) -> std::optional<RigD> {
  const auto n = (uint32_t)images.size();
  auto cameras = std::vector<std::optional<Camera>>{};
  auto focals = std::vector<float>{};
  for (auto i = uint32_t{0}; i + 1 < n; ++i) {
    cameras.push_back(camera_from_homography(pairs[i].h, images[i], images[i + 1]));
    if (cameras.back()) focals.push_back(cameras.back()->f);
  }
  if (focals.empty()) return std::nullopt;
  std::sort(focals.begin(), focals.end());
  const auto f = focals[(focals.size() - 1) / 2];

  auto rig = RigD{.f = (double)f, .r = {kIdentity3d}};
  for (auto i = uint32_t{0}; i + 1 < n; ++i) {
    auto relative = Mat3{};  // image i + 1's camera frame -> image i's
    if (cameras[i]) {
      std::copy(cameras[i]->r, cameras[i]->r + 9, relative.begin());
    } else {
      const auto m = centered(pairs[i].h, center_of(images[i]), center_of(images[i + 1]));
      if (!m) return std::nullopt;
      const auto r = rotation_from_centered(*m, f);
      if (!r) return std::nullopt;
      relative = *r;
    }
    rig.r.push_back(mul3d(rig.r[i], to_double(relative)));
  }
  const auto to_middle = transposed(rig.r[(n - 1) / 2]);
  for (auto& r : rig.r) r = mul3d(to_middle, r);
  return rig;
}

// One inlier as two rays' pixel offsets from their images' centers.
struct Observation {
  uint32_t i;  // image of a; b is in image i + 1
  double ax, ay;
  double bx, by;
};

// Unit ray through offset (x, y) at focal length f, and its derivative in f.
struct UnitRay {
  Vec3d n;
  Vec3d dn_df;
};

inline auto unit_ray(double x, double y, double f) -> UnitRay {
  const auto len = std::sqrt(x * x + y * y + f * f);
  const auto n = Vec3d{x / len, y / len, f / len};
  return {.n = n, .dn_df = {-n[0] * n[2] / len, -n[1] * n[2] / len, (1 - n[2] * n[2]) / len}};
}

// Residual of one observation: f times the difference of the two rays in the
// panorama's frame (about the distance in pixels between where they point).
inline auto residual(const RigD& rig, const Observation& o) -> Vec3d {
  const auto ua = apply3d(rig.r[o.i], unit_ray(o.ax, o.ay, rig.f).n);
  const auto ub = apply3d(rig.r[o.i + 1], unit_ray(o.bx, o.by, rig.f).n);
  return {rig.f * (ua[0] - ub[0]), rig.f * (ua[1] - ub[1]), rig.f * (ua[2] - ub[2])};
}

inline auto total_error(const RigD& rig, const std::vector<Observation>& obs) -> double {
  auto sum = 0.0;
  for (const auto& o : obs) {
    const auto e = residual(rig, o);
    sum += dot3d(e, e);
  }
  return sum;
}

// Refines f and every rotation but the middle image's together, minimising
// the sum of squared residuals over every pair's inliers by Levenberg-Marquardt.
// Rotations are updated as r <- cayley(w) r. Parameters: f, then w for each
// image but the middle one.
inline auto bundle_adjust(RigD rig, const std::vector<Observation>& obs) -> RigD {
  const auto n = (uint32_t)rig.r.size();
  const auto fixed = (n - 1) / 2;
  const auto params = 1 + 3 * (n - 1);
  const auto offset = [&](uint32_t k) -> int32_t {  // first parameter of image k's w, -1 if fixed
    if (k == fixed) return -1;
    return (int32_t)(1 + 3 * (k < fixed ? k : k - 1));
  };
  // -2 [u]x: d(r u) / dw at w = 0, for the update r <- cayley(w) r.
  const auto skew2 = [](const Vec3d& u) -> Mat3d {
    return {0, 2 * u[2], -2 * u[1], -2 * u[2], 0, 2 * u[0], 2 * u[1], -2 * u[0], 0};
  };

  auto error = total_error(rig, obs);
  auto damping = kBundleDamping;
  for (auto iter = uint32_t{0}; iter < kBundleIterations; ++iter) {
    auto jtj = std::vector<double>(params * params, 0.0);
    auto jte = std::vector<double>(params, 0.0);
    for (const auto& o : obs) {
      const auto ra = unit_ray(o.ax, o.ay, rig.f), rb = unit_ray(o.bx, o.by, rig.f);
      const auto ua = apply3d(rig.r[o.i], ra.n), ub = apply3d(rig.r[o.i + 1], rb.n);
      const auto dua = apply3d(rig.r[o.i], ra.dn_df), dub = apply3d(rig.r[o.i + 1], rb.dn_df);
      // Up to 7 non-zero columns: f, a's w, b's w.
      auto cols = std::array<int32_t, 7>{};
      auto jac = std::array<std::array<double, 7>, 3>{};  // jac[row][column slot]
      auto used = uint32_t{0};
      cols[used] = 0;
      for (auto r = int32_t{0}; r < 3; ++r) jac[r][used] = (ua[r] - ub[r]) + rig.f * (dua[r] - dub[r]);
      ++used;
      const auto add_rotation = [&](uint32_t image, const Vec3d& u, double sign) {
        const auto first = offset(image);
        if (first < 0) return;
        const auto d = skew2(u);
        for (auto c = int32_t{0}; c < 3; ++c) {
          cols[used] = first + c;
          for (auto r = int32_t{0}; r < 3; ++r) jac[r][used] = sign * rig.f * d[r * 3 + c];
          ++used;
        }
      };
      add_rotation(o.i, ua, 1);
      add_rotation(o.i + 1, ub, -1);
      const auto e = Vec3d{rig.f * (ua[0] - ub[0]), rig.f * (ua[1] - ub[1]), rig.f * (ua[2] - ub[2])};
      for (auto p = uint32_t{0}; p < used; ++p) {
        for (auto q = uint32_t{0}; q < used; ++q) {
          auto v = 0.0;
          for (auto r = int32_t{0}; r < 3; ++r) v += jac[r][p] * jac[r][q];
          jtj[(uint32_t)cols[p] * params + (uint32_t)cols[q]] += v;
        }
        auto g = 0.0;
        for (auto r = int32_t{0}; r < 3; ++r) g += jac[r][p] * e[r];
        jte[(uint32_t)cols[p]] += g;
      }
    }

    // Try steps with growing damping until one lowers the error.
    auto accepted = false;
    auto new_error = error;
    while (!accepted && damping <= kBundleMaxDamping) {
      auto a = jtj;
      auto step = std::vector<double>(params);
      for (auto p = uint32_t{0}; p < params; ++p) {
        a[p * params + p] += damping * jtj[p * params + p];
        step[p] = -jte[p];
      }
      if (solve_cholesky(a.data(), step.data(), params)) {
        auto candidate = rig;
        candidate.f += step[0];
        for (auto k = uint32_t{0}; k < n; ++k) {
          const auto first = offset(k);
          if (first < 0) continue;
          const auto w = Vec3d{step[(uint32_t)first], step[(uint32_t)first + 1], step[(uint32_t)first + 2]};
          candidate.r[k] = mul3d(cayley(w), candidate.r[k]);
        }
        if (candidate.f > 0) {
          new_error = total_error(candidate, obs);
          if (new_error < error) {
            rig = std::move(candidate);
            accepted = true;
          }
        }
      }
      if (accepted) {
        damping /= kBundleDampingStep;
      } else {
        damping *= kBundleDampingStep;
      }
    }
    if (!accepted) break;
    const auto gain = error - new_error;
    error = new_error;
    if (gain <= kBundleTolerance * error) break;
  }
  for (auto& r : rig.r) r = orthonormalized(r);
  return rig;
}

// Turns the panorama so that its y axis is vertical: the direction most
// perpendicular to every shot's x axis (Brown & Lowe's straightening), or the
// shots' mean down vector when that is ill-defined, with z along their mean
// viewing direction. Empty if those directions are degenerate.
inline auto levelled(RigD rig) -> std::optional<RigD> {
  auto moments = Mat3d{};
  auto down = Vec3d{}, forward = Vec3d{};
  for (const auto& r : rig.r) {
    const auto x = column(r, 0), y = column(r, 1), z = column(r, 2);
    for (auto i = int32_t{0}; i < 3; ++i)
      for (auto j = int32_t{0}; j < 3; ++j) moments[i * 3 + j] += x[i] * x[j];
    for (auto i = int32_t{0}; i < 3; ++i) {
      down[i] += y[i];
      forward[i] += z[i];
    }
  }
  const auto eigen = symmetric_eigen(moments);
  auto up = down;
  if (eigen.values[1] > kLevelSeparation * eigen.values[0]) up = column(eigen.vectors, 0);
  if (dot3d(up, down) < 0)
    for (auto& v : up) v = -v;
  const auto up_len = std::sqrt(dot3d(up, up));
  if (!(up_len > 0)) return std::nullopt;
  for (auto& v : up) v /= up_len;
  const auto along = dot3d(forward, up);
  for (auto i = int32_t{0}; i < 3; ++i) forward[i] -= along * up[i];
  const auto forward_len = std::sqrt(dot3d(forward, forward));
  if (!(forward_len > 0)) return std::nullopt;
  for (auto& v : forward) v /= forward_len;
  const auto right = cross3d(up, forward);  // x = y cross z
  const auto g = Mat3d{right[0], right[1], right[2], up[0], up[1], up[2], forward[0], forward[1], forward[2]};
  for (auto& r : rig.r) r = mul3d(g, r);
  return rig;
}

// The rig of n >= 3 images of one size from their n - 1 neighbour pairs, or
// empty if they don't make one.
inline auto solve_rig(std::span<const ImageView> images, std::span<const PairAlignment> pairs) -> std::optional<Rig> {
  const auto first = initial_rig(images, pairs);
  if (!first) return std::nullopt;
  auto obs = std::vector<Observation>{};
  for (auto i = uint32_t{0}; i < pairs.size(); ++i) {
    const auto ca = center_of(images[i]), cb = center_of(images[i + 1]);
    for (const auto& c : pairs[i].inliers) {
      obs.push_back(Observation{
          .i = i,
          .ax = (double)c.a.x - (double)ca.x,
          .ay = (double)c.a.y - (double)ca.y,
          .bx = (double)c.b.x - (double)cb.x,
          .by = (double)c.b.y - (double)cb.y,
      });
    }
  }
  const auto rig = levelled(bundle_adjust(*first, obs));
  if (!rig) return std::nullopt;
  auto out = Rig{.f = (float)rig->f, .r = {}};
  if (!(out.f >= kMinFocalScale * (float)images[0].width && out.f <= kMaxFocalScale * (float)images[0].width))
    return std::nullopt;
  for (const auto& r : rig->r) {
    auto m = Mat3{};
    for (auto i = int32_t{0}; i < 9; ++i) m[i] = (float)r[i];
    out.r.push_back(m);
  }
  return out;
}

// ---- Canvas, mapping and blending ------------------------------------------------

// Cylindrical panorama around the rig's y axis: canvas pixel (u, v) is the ray
// (sin t, v / f, cos t) with t = u / f, as in CylindricalMapping, and image k
// sees it at K_k R_k^T times that ray.
struct MosaicMapping {
  float f;
  Canvas canvas;
  const float* sin_t;     // per canvas column
  const float* cos_t;
  const Mat3* to_pixel;   // per image: panorama ray -> homogeneous pixel

  STITCH_HD auto ray(uint32_t cx, uint32_t cy) const -> Ray {
    return {.x = sin_t[cx], .y = canvas.y(cy) / f, .z = cos_t[cx]};
  }
  STITCH_HD auto to_image(uint32_t k, uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    const auto q = transform(to_pixel[k].data(), ray(cx, cy));
    if (q.z <= kMinDepth) return false;
    p = Point2{.x = q.x / q.z, .y = q.y / q.z};
    return true;
  }
};

// A mapping, the host tables it points to, and each image's exposure gain.
struct Mosaic {
  std::unique_ptr<float[]> sin_t;
  std::unique_ptr<float[]> cos_t;
  std::vector<Mat3> to_pixel;
  std::vector<float> gains;
  MosaicMapping mapping;
};

// The cylinder showing every image of the rig. Empty if the canvas would be
// too large (as when the images reach round the back of the cylinder).
inline auto mosaic_mapping(std::span<const ImageView> images, const Rig& rig) -> std::optional<Mosaic> {
  const auto f = rig.f;
  auto bounds = Bounds{};
  auto total_area = 0.0f;
  auto to_pixel = std::vector<Mat3>{};
  for (auto k = uint32_t{0}; k < images.size(); ++k) {
    const auto& r = rig.r[k];
    const auto c = center_of(images[k]);
    for_each_border_point(images[k], [&](float x, float y) {
      const auto d = transform(r.data(), {.x = (x - c.x) / f, .y = (y - c.y) / f, .z = 1});
      bounds.add({.x = f * atan2_f(d.x, d.z), .y = f * d.y / hypot_f(d.x, d.z)});
    });
    total_area += (float)images[k].width * (float)images[k].height;
    const auto k_mat = Mat3{f, 0, c.x, 0, f, c.y, 0, 0, 1};
    const auto r_t = Mat3{r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]};
    to_pixel.push_back(mul3(k_mat, r_t));
  }
  const auto canvas = bounds.canvas_within(kMaxMosaicScale * total_area);
  if (!canvas) return std::nullopt;

  auto sin_t = std::make_unique_for_overwrite<float[]>(canvas->width);
  auto cos_t = std::make_unique_for_overwrite<float[]>(canvas->width);
  for (auto cx = uint32_t{0}; cx < canvas->width; ++cx) {
    const auto t = canvas->x(cx) / f;
    sin_t[cx] = sin_f(t);
    cos_t[cx] = cos_f(t);
  }
  auto out = Mosaic{
      .sin_t = std::move(sin_t),
      .cos_t = std::move(cos_t),
      .to_pixel = std::move(to_pixel),
      .gains = std::vector<float>(images.size(), 1.0f),
      .mapping = {},
  };
  out.mapping = MosaicMapping{
      .f = f,
      .canvas = *canvas,
      .sin_t = out.sin_t.get(),
      .cos_t = out.cos_t.get(),
      .to_pixel = out.to_pixel.data(),
  };
  return out;
}

// Luma (as in stage 1) of the pixel nearest to q, which must lie inside img.
// Pixels are `stride` bytes apart, R, G and B first.
STITCH_HD inline auto nearest_luma(const ImageView& img, Point2 q, uint32_t stride) -> uint32_t {
  const auto x = (uint32_t)(q.x + 0.5f), y = (uint32_t)(q.y + 0.5f);
  const auto* px = &img.buffer[((uint64_t)y * img.width + x) * stride];
  return (kGrayR * px[0] + kGrayG * px[1] + kGrayB * px[2] + (uint32_t{1} << (kGrayShift - 1))) >> kGrayShift;
}

// Exposure gains (Brown & Lowe): the gains minimising
//   sum over pairs i, j of N_ij ((g_i I_ij - g_j I_ji)^2 / kGainNoise^2 + (1 - g_i)^2 / kGainPrior^2),
// with N_ij = count[i * n + j] samples where images i and j overlap and I_ij
// image i's mean luma there, sum[i * n + j] / N_ij. a (n * n) and b (n) are
// scratch. Gains of 1 if the system can't be solved.
STITCH_HD inline auto solve_gains(uint32_t n, const uint64_t* count, const uint64_t* sum, double* a, double* b,
                                  float* gains) -> void {
  for (auto i = uint32_t{0}; i < n * n; ++i) a[i] = 0.0;
  for (auto i = uint32_t{0}; i < n; ++i) b[i] = 0.0;
  const auto noise = 1 / (kGainNoise * kGainNoise), prior = 1 / (kGainPrior * kGainPrior);
  for (auto i = uint32_t{0}; i < n; ++i) {
    for (auto j = uint32_t{0}; j < n; ++j) {
      const auto c = count[i * n + j];
      if (c == 0) continue;
      const auto nij = (double)c;
      const auto iij = (double)sum[i * n + j] / nij, iji = (double)sum[j * n + i] / nij;
      a[i * n + i] += nij * (2 * iij * iij * noise + prior);
      a[i * n + j] -= nij * 2 * iij * iji * noise;
      b[i] += nij * prior;
    }
  }
  // An image that overlaps none keeps gain 1.
  for (auto i = uint32_t{0}; i < n; ++i) {
    if (a[i * n + i] == 0) {
      a[i * n + i] = 1;
      b[i] = 1;
    }
  }
  const auto solved = solve_cholesky(a, b, n);
  for (auto i = uint32_t{0}; i < n; ++i) gains[i] = solved ? (float)b[i] : 1.0f;
}

// The exposure gains, from the mean luma of every overlapping pair over canvas
// pixels every kGainSampleStep px (see solve_gains). Pixels are `stride` bytes
// apart: kChannels, or 4 for RGBA.
inline auto exposure_gains(std::span<const ImageView> images, const MosaicMapping& m, uint32_t stride = kChannels)
    -> std::vector<float> {
  const auto n = (uint32_t)images.size();
  auto count = std::vector<uint64_t>(n * n, 0);
  auto sum = std::vector<uint64_t>(n * n, 0);  // sum[i * n + j]: image i's luma where it overlaps j
  auto luma = std::vector<uint32_t>(n);
  auto covers = std::vector<bool>(n);
  for (auto cy = uint32_t{0}; cy < m.canvas.height; cy += kGainSampleStep) {
    for (auto cx = uint32_t{0}; cx < m.canvas.width; cx += kGainSampleStep) {
      for (auto k = uint32_t{0}; k < n; ++k) {
        auto q = Point2{};
        covers[k] = m.to_image(k, cx, cy, q) && inside(images[k], q);
        if (covers[k]) luma[k] = nearest_luma(images[k], q, stride);
      }
      for (auto i = uint32_t{0}; i < n; ++i) {
        if (!covers[i]) continue;
        for (auto j = uint32_t{0}; j < n; ++j) {
          if (j == i || !covers[j]) continue;
          ++count[i * n + j];
          sum[i * n + j] += luma[i];
        }
      }
    }
  }
  auto a = std::vector<double>(n * n);
  auto b = std::vector<double>(n);
  auto gains = std::vector<float>(n);
  solve_gains(n, count.data(), sum.data(), a.data(), b.data(), gains.data());
  return gains;
}

// Canvas pixel (cx, cy): every image that covers it, sampled bilinearly, scaled
// by its gain and weighted by its distance (+1) to its own border, so each
// fades out toward its edges. Leaves dst alone when none covers it.
template <class Mapping>
[[gnu::always_inline]] STITCH_HD inline auto blend_pixel_many(const ImageView* images, uint32_t n, const float* gains,
                                                              const Mapping& mapping, uint32_t cx, uint32_t cy,
                                                              uint8_t* dst) -> void {
  auto acc = std::array<float, kChannels>{};
  auto weights = 0.0f;
  for (auto k = uint32_t{0}; k < n; ++k) {
    auto q = Point2{};
    if (!mapping.to_image(k, cx, cy, q) || !inside(images[k], q)) continue;
    auto p = std::array<float, kChannels>{};
    sample_bilinear(images[k], q, p);
    const auto w = edge_distance(images[k], q);
    const auto wg = w * gains[k];
    for (auto c = uint32_t{0}; c < kChannels; ++c) acc[c] += wg * p[c];
    weights += w;
  }
  if (weights == 0) return;
  for (auto c = uint32_t{0}; c < kChannels; ++c) dst[c] = std::clamp(acc[c] / weights + 0.5f, 0.0f, 255.0f);
}
