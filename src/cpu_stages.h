// Panorama stitcher, CSC14120 Parallel Programming final project.
// CPU implementation of stages 3 to 5 (description, matching, RANSAC), used by
// V0 and by every version that has not moved them to the GPU.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - M. Calonder, V. Lepetit, C. Strecha, P. Fua. BRIEF: Binary Robust Independent Elementary
//     Features. ECCV 2010.
//   - E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: An efficient alternative to SIFT or SURF.
//     ICCV 2011.
//   - D. Lowe. Distinctive image features from scale-invariant keypoints. IJCV 2004. (ratio test)
//   - M. Fischler, R. Bolles. Random sample consensus. CACM 1981.
//   - Homography fitting: see src/geometry.h.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include "common.h"
#include "geometry.h"

struct Level {
  GrayImage gray;     // unblurred, for keypoint detection and the next level
  GrayImage blurred;  // for descriptors
};

// Level 0 is the full-size image; see kPyramidLevels.
using Pyramid = std::array<Level, kPyramidLevels>;

inline auto make_gray(uint32_t width, uint32_t height) -> GrayImage {
  return GrayImage{
      .width = width,
      .height = height,
      .buffer = std::make_unique_for_overwrite<uint8_t[]>((uint64_t)width * height),
  };
}

inline auto at(const GrayImage& img, int32_t x, int32_t y) -> int32_t {
  return img.buffer[(uint64_t)y * img.width + x];
}

// ---- Stage 3: description (ORB) -----------------------------------------------

// Sector of the intensity centroid direction, in [0, kAngleBins). Bin k holds
// directions from boundary k (inclusive) to boundary k+1 (exclusive). A flat
// patch has no direction and gets bin 0.
inline auto orientation_bin(const GrayImage& img, int32_t x, int32_t y) -> int32_t {
  auto m10 = int64_t{0}, m01 = int64_t{0};
  for (auto dy = -kPatchRadius; dy <= kPatchRadius; ++dy) {
    for (auto dx = -kPatchRadius; dx <= kPatchRadius; ++dx) {
      if (dx * dx + dy * dy > kPatchRadius * kPatchRadius) continue;
      const auto v = at(img, x + dx, y + dy);
      m10 += dx * v;
      m01 += dy * v;
    }
  }

  // Sign of the cross product boundary x m: >= 0 means m is at or past it.
  const auto past = [&](int32_t k) {
    const auto* b = kAngleBoundaries[k % kAngleBins];
    return b[0] * m01 - b[1] * m10 >= 0;
  };
  for (auto k = int32_t{0}; k < kAngleBins; ++k)
    if (past(k) && !past(k + 1)) return k;
  return 0;
}

inline auto describe_one(const Pyramid& pyramid, const Keypoint& kp) -> Descriptor {
  const auto& img = pyramid[kp.level].blurred;
  const auto& pattern = kBriefPatterns[orientation_bin(img, kp.x, kp.y)];
  auto d = Descriptor{};
  for (auto i = int32_t{0}; i < kDescriptorBits; ++i) {
    const auto* t = pattern[i];
    if (at(img, kp.x + t[0], kp.y + t[1]) < at(img, kp.x + t[2], kp.y + t[3]))
      d.bits[i / 32] |= uint32_t{1} << (i % 32);
  }
  return d;
}

// One descriptor per keypoint, in the same order, each on its level's blurred
// image.
inline auto describe(const Pyramid& pyramid, const KeypointList& keypoints) -> std::unique_ptr<DescriptorList> {
  auto out = make_list<DescriptorList>();
  for (auto i = uint32_t{0}; i < keypoints.len; ++i) out->push(describe_one(pyramid, keypoints.data[i]));
  return out;
}

// ---- Stage 4: matching ------------------------------------------------------

struct Nearest {
  uint32_t index;   // nearest descriptor, lowest index on ties
  uint32_t best;    // its Hamming distance
  uint32_t second;  // second smallest distance (equals best on a tie)
};

using NearestList = BoundedList<Nearest, kMaxKeypoints>;

inline auto hamming(const Descriptor& p, const Descriptor& q) -> uint32_t {
  auto distance = uint32_t{0};
  for (auto w = int32_t{0}; w < kDescriptorWords; ++w) distance += std::popcount(p.bits[w] ^ q.bits[w]);
  return distance;
}

// For every descriptor in `from`, its nearest and second-nearest in `to`.
inline auto nearest_neighbors(const DescriptorList& from, const DescriptorList& to) -> std::unique_ptr<NearestList> {
  constexpr auto kNone = std::numeric_limits<uint32_t>::max();
  auto out = make_list<NearestList>();
  for (auto i = uint32_t{0}; i < from.len; ++i) {
    auto n = Nearest{.index = kNone, .best = kNone, .second = kNone};
    for (auto j = uint32_t{0}; j < to.len; ++j) {
      const auto d = hamming(from.data[i], to.data[j]);
      if (d < n.best) {
        n = Nearest{.index = j, .best = d, .second = n.best};
      } else if (d < n.second) {
        n.second = d;
      }
    }
    out->push(n);
  }
  return out;
}

// The matches among A's nearest neighbors in B (`forward`), given B's in A
// (`backward`): the three tests of common.h. Apart from the search, this is all
// of stage 4, so a version that searches elsewhere applies the same tests.
inline auto select_matches(const NearestList& forward, const NearestList& backward) -> std::unique_ptr<MatchList> {
  auto out = make_list<MatchList>();
  for (auto i = uint32_t{0}; i < forward.len; ++i) {
    const auto& n = forward.data[i];
    // With fewer than two candidates, second stays kNone and the ratio test
    // passes; kMaxMatchDistance and the cross-check still apply.
    const auto unambiguous = (uint64_t)n.best * kRatioDen < (uint64_t)n.second * kRatioNum;
    if (n.best <= kMaxMatchDistance && unambiguous && backward.data[n.index].index == i)
      out->push(Match{.a = i, .b = n.index, .distance = n.best});
  }
  return out;
}

inline auto match(const DescriptorList& a, const DescriptorList& b) -> std::unique_ptr<MatchList> {
  return select_matches(*nearest_neighbors(a, b), *nearest_neighbors(b, a));
}

// ---- Stage 5: homography (RANSAC) -------------------------------------------
// Single precision throughout: it is what GPU versions can afford, and with
// normalized coordinates and Householder QR it matches double to well under a
// pixel on the test pairs.

inline auto correspondences(const KeypointList& kps_a, const KeypointList& kps_b, const MatchList& matches)
    -> std::unique_ptr<CorrespondenceList> {
  auto cs = make_list<CorrespondenceList>();
  for (auto i = uint32_t{0}; i < matches.len; ++i) {
    const auto& ka = kps_a.data[matches.data[i].a];
    const auto& kb = kps_b.data[matches.data[i].b];
    cs->push(Correspondence{.a = base_position(ka), .b = base_position(kb)});
  }
  return cs;
}

// The 4-point hypothesis with the most inliers, earliest on a tie. Needs at
// least 4 correspondences.
inline auto best_hypothesis(const CorrespondenceList& cs) -> RansacResult {
  const auto samples = draw_samples(cs.len);
  auto sample_rows = std::array<EquationRow, 8>{};
  auto best = RansacResult{.h = Homography{}, .inliers = 0};
  for (auto k = uint32_t{0}; k < samples->len; ++k) {
    const auto& s = samples->data[k];
    const auto sample = std::array{cs.data[s[0]], cs.data[s[1]], cs.data[s[2]], cs.data[s[3]]};
    const auto h = fit_homography(sample.data(), 4, sample_rows.data());
    if (!h) continue;
    const auto inliers = count_inliers(*h, cs.data, cs.len);
    if (inliers > best.inliers) best = RansacResult{.h = *h, .inliers = inliers};
  }
  return best;
}

// Least-squares refit of h on all its inliers; h itself if that degenerates.
inline auto refine(const Homography& h, const CorrespondenceList& cs) -> Homography {
  auto inlier_set = make_list<CorrespondenceList>();
  for (auto i = uint32_t{0}; i < cs.len; ++i)
    if (is_inlier(h, cs.data[i])) inlier_set->push(cs.data[i]);
  auto rows = make_list<EquationList>();
  return fit_homography(inlier_set->data, inlier_set->len, rows->data).value_or(h);
}

// The rest of RANSAC once the best hypothesis is known: its refit on all its
// inliers. Empty when there are too few inliers for a reliable homography.
// Versions that search the hypotheses elsewhere finish with this.
inline auto finish_ransac(const RansacResult& best, const CorrespondenceList& cs) -> std::optional<RansacResult> {
  if (best.inliers < kMinInliers) return std::nullopt;
  const auto refined = refine(best.h, cs);
  // The refit can lose inliers.
  const auto inliers = count_inliers(refined, cs.data, cs.len);
  if (inliers < kMinInliers) return std::nullopt;
  return RansacResult{.h = refined, .inliers = inliers};
}

// Best of kRansacIterations 4-point hypotheses, refit on all its inliers.
// Empty when there are too few matches or inliers for a reliable homography.
inline auto ransac(const CorrespondenceList& cs) -> std::optional<RansacResult> {
  // draw_samples needs 4 distinct indices.
  if (cs.len < 4) return std::nullopt;
  return finish_ransac(best_hypothesis(cs), cs);
}
