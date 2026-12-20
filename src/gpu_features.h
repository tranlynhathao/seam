// Panorama stitcher, CSC14120 Parallel Programming final project.
// Description and matching in CUDA. V2's kernels, reused by later versions until
// one replaces them.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - The methods and their references are V0's (src/cpu_stages.h).

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "common.h"
#include "cpu_stages.h"
#include "cuda_util.h"
#include "gpu_stages.h"

namespace {  // in a header for the same reason as gpu_stages.h

// There are at most kMaxKeypoints keypoints. Small blocks spread them over more
// of the GPU's processors than kThreadsPerBlock would.
constexpr auto kKeypointThreadsPerBlock = uint32_t{64};

// ---- Stage 3: description (ORB) -------------------------------------------------

// The generated tables, copied to global memory.
struct OrbTables {
  int32_t angle_boundaries[kAngleBins][2];
  int8_t brief_patterns[kAngleBins][kDescriptorBits][4];
};

auto make_orb_tables() -> std::unique_ptr<OrbTables> {
  auto t = std::make_unique_for_overwrite<OrbTables>();
  static_assert(sizeof(t->angle_boundaries) == sizeof(kAngleBoundaries));
  static_assert(sizeof(t->brief_patterns) == sizeof(kBriefPatterns));
  std::copy_n(&kAngleBoundaries[0][0], kAngleBins * 2, &t->angle_boundaries[0][0]);
  std::copy_n(&kBriefPatterns[0][0][0], kAngleBins * kDescriptorBits * 4, &t->brief_patterns[0][0][0]);
  return t;
}

// Every level's blurred image, small enough to pass to a kernel by value.
struct BlurredLevels {
  GrayView level[kPyramidLevels];
};

auto blurred_levels(const DevicePyramid& pyramid) -> BlurredLevels {
  auto out = BlurredLevels{};
  for (auto l = int32_t{0}; l < kPyramidLevels; ++l) out.level[l] = pyramid[l].blurred.view();
  return out;
}

// Sector of each keypoint's intensity centroid, as V0's orientation_bin.
__global__ void orientation_bins_kernel(uint32_t n, const Keypoint* keypoints, BlurredLevels levels,
                                        const OrbTables* tables, int32_t* bins) {
  const auto i = item_index();
  if (i >= n) return;
  const auto kp = keypoints[i];
  const auto& img = levels.level[kp.level];
  // At most 709 pixels * 15 * 255, so the moments fit in 32 bits.
  auto m10 = int32_t{0}, m01 = int32_t{0};
  for (auto dy = -kPatchRadius; dy <= kPatchRadius; ++dy) {
    for (auto dx = -kPatchRadius; dx <= kPatchRadius; ++dx) {
      if (dx * dx + dy * dy > kPatchRadius * kPatchRadius) continue;
      const auto v = at(img, kp.x + dx, kp.y + dy);
      m10 += dx * v;
      m01 += dy * v;
    }
  }

  bins[i] = 0;  // a flat patch has no direction
  for (auto k = int32_t{0}; k < kAngleBins; ++k) {
    const auto* from = tables->angle_boundaries[k];
    const auto* to = tables->angle_boundaries[(k + 1) % kAngleBins];
    const auto past_from = (int64_t)from[0] * m01 - (int64_t)from[1] * m10 >= 0;
    const auto past_to = (int64_t)to[0] * m01 - (int64_t)to[1] * m10 >= 0;
    if (past_from && !past_to) {
      bins[i] = k;
      return;
    }
  }
}

// The BRIEF tests of each keypoint, with the pattern of its orientation.
__global__ void describe_kernel(uint32_t n, const Keypoint* keypoints, BlurredLevels levels, const OrbTables* tables,
                                const int32_t* bins, Descriptor* descriptors) {
  const auto i = item_index();
  if (i >= n) return;
  const auto kp = keypoints[i];
  const auto& img = levels.level[kp.level];
  const auto* pattern = tables->brief_patterns[bins[i]];
  for (auto w = int32_t{0}; w < kDescriptorWords; ++w) {
    auto bits = uint32_t{0};
    for (auto b = int32_t{0}; b < 32; ++b) {
      const auto* t = pattern[w * 32 + b];
      bits |= (uint32_t)(at(img, kp.x + t[0], kp.y + t[1]) < at(img, kp.x + t[2], kp.y + t[3])) << b;
    }
    descriptors[i].bits[w] = bits;
  }
}

// One descriptor per keypoint, in the same order.
auto describe(Probe& probe, const DevicePyramid& pyramid, const DeviceKeypoints& keypoints, const OrbTables* tables)
    -> DeviceBuffer<Descriptor> {
  const auto n = keypoints.len;
  const auto levels = blurred_levels(pyramid);
  const auto bins = DeviceBuffer<int32_t>(probe, n);
  auto descriptors = DeviceBuffer<Descriptor>(probe, n);
  launch_per_item(probe, "orientation_bins", kKeypointThreadsPerBlock, orientation_bins_kernel, n,
                  keypoints.data.get(), levels, tables, bins.get());
  launch_per_item(probe, "describe", kKeypointThreadsPerBlock, describe_kernel, n, keypoints.data.get(), levels, tables,
                  bins.get(), descriptors.get());
  return descriptors;
}

// ---- Stage 4: matching --------------------------------------------------------------

// For every descriptor in `from`, its nearest and second-nearest in `to`; the
// lowest index wins a tie.
__global__ void nearest_neighbors_kernel(uint32_t n, const Descriptor* from, const Descriptor* to, uint32_t to_len,
                                         Nearest* nearest) {
  const auto i = item_index();
  if (i >= n) return;
  constexpr auto kNone = std::numeric_limits<uint32_t>::max();
  const auto query = from[i];
  auto best = Nearest{.index = kNone, .best = kNone, .second = kNone};
  for (auto j = uint32_t{0}; j < to_len; ++j) {
    auto d = uint32_t{0};
    for (auto w = int32_t{0}; w < kDescriptorWords; ++w) d += __popc(query.bits[w] ^ to[j].bits[w]);
    if (d < best.best) {
      best = Nearest{.index = j, .best = d, .second = best.best};
    } else if (d < best.second) {
      best.second = d;
    }
  }
  nearest[i] = best;
}

// Flags the A descriptors whose nearest neighbor passes V0's three tests: the
// distance limit, the ratio test and the cross-check.
__global__ void match_flags_kernel(uint32_t n, const Nearest* forward, const Nearest* backward, uint32_t* is_match) {
  const auto i = item_index();
  if (i >= n) return;
  const auto m = forward[i];
  const auto unambiguous = (uint64_t)m.best * kRatioDen < (uint64_t)m.second * kRatioNum;
  is_match[i] = m.best <= kMaxMatchDistance && unambiguous && backward[m.index].index == i;
}

__global__ void gather_matches_kernel(uint32_t n, const Nearest* forward, const uint32_t* is_match,
                                      const uint32_t* offsets, Match* matches) {
  const auto i = item_index();
  if (i >= n || !is_match[i]) return;
  matches[offsets[i]] = Match{.a = i, .b = forward[i].index, .distance = forward[i].best};
}

struct DeviceMatches {
  DeviceBuffer<Match> data;
  DeviceBuffer<uint32_t> offsets;  // the prefix sum of the match flags
  uint32_t candidates;             // offsets[candidates] is the number of matches
};

// Matches sorted by their index in A: the prefix sum keeps the order.
auto match(Probe& probe, const DeviceBuffer<Descriptor>& a, uint32_t len_a, const DeviceBuffer<Descriptor>& b,
           uint32_t len_b) -> DeviceMatches {
  const auto forward = DeviceBuffer<Nearest>(probe, len_a), backward = DeviceBuffer<Nearest>(probe, len_b);
  const auto is_match = DeviceBuffer<uint32_t>(probe, len_a);
  const auto scratch = DeviceBuffer<uint32_t>(probe, scan_scratch_size(len_a));
  auto out = DeviceMatches{.data = DeviceBuffer<Match>(probe, len_a),
                           .offsets = DeviceBuffer<uint32_t>(probe, (uint64_t)len_a + 1),
                           .candidates = len_a};
  launch_per_item(probe, "nearest_neighbors", kKeypointThreadsPerBlock, nearest_neighbors_kernel, len_a, a.get(),
                  b.get(), len_b, forward.get());
  launch_per_item(probe, "nearest_neighbors", kKeypointThreadsPerBlock, nearest_neighbors_kernel, len_b, b.get(),
                  a.get(), len_a, backward.get());
  launch_per_item(probe, "match_flags", kKeypointThreadsPerBlock, match_flags_kernel, len_a, forward.get(),
                  backward.get(), is_match.get());
  exclusive_scan(probe, "match_scan", len_a, is_match.get(), out.offsets.get(), scratch.get());
  launch_per_item(probe, "gather_matches", kKeypointThreadsPerBlock, gather_matches_kernel, len_a, forward.get(),
                  is_match.get(), out.offsets.get(), out.data.get());
  return out;
}

// ---- Pipeline -------------------------------------------------------------------------

auto download_keypoints(Probe& probe, const DeviceKeypoints& keypoints) -> std::unique_ptr<KeypointList> {
  auto out = make_list<KeypointList>();
  download(probe, "keypoints", out->data, keypoints.data.get(), keypoints.len);
  out->len = keypoints.len;
  return out;
}

auto download_matches(Probe& probe, const DeviceMatches& matches) -> std::unique_ptr<MatchList> {
  auto out = make_list<MatchList>();
  download(probe, "match_count", &out->len, matches.offsets.get() + matches.candidates, 1);
  download(probe, "matches", out->data, matches.data.get(), out->len);
  return out;
}

}  // namespace
