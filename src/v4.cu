// Panorama stitcher, CSC14120 Parallel Programming final project.
// V4: V3 with one sort for every level of both images, and overlapped uploads.
// V3 sorted each of the 16 levels by itself, with 4 launches per bit: 3,600
// launches of a few microseconds each, mostly spent starting them, and a wait
// for the GPU at every level.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - The prefix sum inside the sort, stages 1 and 6b: V1's (src/gpu_stages.h). Stages 3 and 4:
//     V2's (src/gpu_features.h).
//   - A. Adinets, D. Merrill. Onesweep: A faster least significant digit radix sort for GPUs.
//     arXiv:2206.01784, 2022. (counting every digit up front, one launch per pass)
//   - NVIDIA. CUDA C++ Programming Guide, streams and events.

#include "v4.h"

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <utility>

#include "cpu_stages.h"
#include "cuda_util.h"
#include "gpu_features.h"
#include "gpu_stages.h"

namespace {

// ---- Stage 2: keypoint detection, both images together ---------------------------

// One segment per level: image A's levels, then B's.
constexpr auto kSegments = uint32_t{2 * kPyramidLevels};
constexpr auto kSegmentBits = (uint32_t)std::bit_width(kSegments - 1);
constexpr auto kKeyBits = uint32_t{64};
static_assert(kScoreBits + kSegmentBits <= kKeyBits);

// Where each segment's items are in an array that holds one after the other.
struct Segments {
  uint32_t start[kSegments + 1];  // the last one is the total

  __device__ auto find(uint32_t i) const -> uint32_t {
    auto s = uint32_t{0};
    while (i >= start[s + 1]) ++s;
    return s;
  }
};

struct SegmentStats {
  uint64_t max_score;  // of the candidates kept
  uint32_t found;      // including those dropped
};

// Packs the flagged pixels and their scores, in raster order, dropping those
// past `capacity`.
__global__ void gather_segment_kernel(uint32_t n, const uint32_t* is_max, const uint32_t* offsets,
                                      const int64_t* scores, uint32_t capacity, uint64_t* out_scores,
                                      uint32_t* out_pixels, SegmentStats* stats) {
  const auto i = item_index();
  if (i >= n) return;
  if (i == n - 1) stats->found = offsets[n];
  if (!is_max[i] || offsets[i] >= capacity) return;
  const auto k = offsets[i];
  out_scores[k] = (uint64_t)scores[i];
  out_pixels[k] = i;
  atomicMax((unsigned long long*)&stats->max_score, (unsigned long long)scores[i]);
}

// Closes the gaps between segments and makes the sort keys: the segment above
// the score, counted down because larger keys go first. Also counts, for every
// bit, the keys that have it set; `ones` must be zeroed.
__global__ void sort_pack_kernel(uint32_t n, Segments packed, Segments slots, uint32_t score_bits,
                                 const uint64_t* scores, const uint32_t* pixels, uint64_t* keys, uint32_t* values,
                                 uint32_t* ones) {
  __shared__ uint32_t block_ones[kKeyBits];
  const auto t = threadIdx.x;
  if (t < kKeyBits) block_ones[t] = 0;
  __syncthreads();

  const auto i = item_index();
  if (i < n) {
    const auto s = packed.find(i);
    const auto from = slots.start[s] + (i - packed.start[s]);
    const auto key = (uint64_t)(kSegments - 1 - s) << score_bits | scores[from];
    keys[i] = key;
    values[i] = pixels[from];
    for (auto bit = uint32_t{0}; bit < score_bits + kSegmentBits; ++bit)
      if (key >> bit & 1) atomicAdd(&block_ones[bit], 1u);
  }
  __syncthreads();
  if (t < kKeyBits && block_ones[t] > 0) atomicAdd(&ones[t], block_ones[t]);
}

// One pass of the sort in one launch: keys with the bit set go first, in order,
// then the others, in order. The prefix sum of the bits gives the positions as
// in V1, but each block writes its keys as soon as it knows its own part of it.
// `ones` is the number of keys with each bit set. `scratch` must be zeroed.
__global__ void sort_pass_kernel(uint32_t n, const uint64_t* keys, const uint32_t* values, uint32_t bit,
                                 const uint32_t* ones, uint64_t* out_keys, uint32_t* out_values, uint32_t* scratch) {
  const auto chunk = take_chunk(scratch);
  const auto first = chunk * kScanChunk + threadIdx.x * kScanPerThread;
  auto sum = uint32_t{0};
  for (auto i = first; i < first + kScanPerThread && i < n; ++i) sum += (uint32_t)(keys[i] >> bit) & 1;

  auto ones_before = sum_before(chunk, sum, scratch);
  for (auto i = first; i < first + kScanPerThread && i < n; ++i) {
    const auto key = keys[i];
    const auto is_one = (uint32_t)(key >> bit) & 1;
    const auto to = is_one ? ones_before : ones[bit] + (i - ones_before);
    out_keys[to] = key;
    out_values[to] = values[i];
    ones_before += is_one;
  }
}

// The candidates each segment keeps: `kept` places them in the output, A's
// keypoints before B's, `sorted` in the sorted array.
struct Selection {
  Segments kept, sorted;
  uint32_t width[kSegments];  // of the segment's image
};

__global__ void take_strongest_both_kernel(uint32_t n, Selection selection, uint32_t score_bits, const uint64_t* keys,
                                           const uint32_t* values, Keypoint* out_a, Keypoint* out_b) {
  const auto i = item_index();
  if (i >= n) return;
  const auto s = selection.kept.find(i);
  const auto from = selection.sorted.start[s] + (i - selection.kept.start[s]);
  const auto pixel = values[from], width = selection.width[s];
  const auto in_a = s < (uint32_t)kPyramidLevels;
  auto& out = in_a ? out_a[i] : out_b[i - selection.kept.start[kPyramidLevels]];
  out = Keypoint{.x = (int32_t)(pixel % width),
                 .y = (int32_t)(pixel / width),
                 .level = (int32_t)(s % kPyramidLevels),
                 .score = (int64_t)(keys[from] & ((uint64_t{1} << score_bits) - 1))};
}

// The same keypoints as V1's detect on each image.
auto detect_both(Probe& probe, const std::array<DevicePyramid, 2>& pyramids, const Tables* tables)
    -> std::array<DeviceKeypoints, 2> {
  const auto gray = [&](uint32_t s) -> const DeviceGray& { return pyramids[s / kPyramidLevels][s % kPyramidLevels].gray; };
  auto max_pixels = uint32_t{0};
  auto slots = Segments{};  // every segment gets room for the most it can keep
  for (auto s = uint32_t{0}; s < kSegments; ++s) {
    max_pixels = std::max(max_pixels, gray(s).pixels());
    slots.start[s + 1] = slots.start[s] + std::min(gray(s).pixels(), +kMaxCandidates);
  }
  const auto slot_count = slots.start[kSegments];
  const auto scores = DeviceBuffer<uint64_t>(probe, slot_count);
  const auto pixels = DeviceBuffer<uint32_t>(probe, slot_count);
  const auto stats = DeviceBuffer<SegmentStats>(probe, kSegments);
  clear(probe, "stats_clear", stats.get(), kSegments);
  {
    const auto is_corner = DeviceBuffer<uint8_t>(probe, max_pixels);
    const auto score_map = DeviceBuffer<int64_t>(probe, max_pixels);
    const auto is_max = DeviceBuffer<uint32_t>(probe, max_pixels);
    const auto offsets = DeviceBuffer<uint32_t>(probe, (uint64_t)max_pixels + 1);
    const auto scratch = DeviceBuffer<uint32_t>(probe, scan_scratch_size(max_pixels));
    for (auto s = uint32_t{0}; s < kSegments; ++s) {
      const auto img = gray(s).view();
      const auto n = gray(s).pixels();
      launch_per_item(probe, "fast_corners", fast_corners_kernel, n, img, tables, is_corner.get());
      launch_per_item(probe, "harris_scores", harris_scores_kernel, n, img, is_corner.get(), score_map.get());
      launch_per_item(probe, "local_maxima", local_maxima_kernel, n, img.width, score_map.get(), is_max.get());
      exclusive_scan(probe, "candidate_scan", n, is_max.get(), offsets.get(), scratch.get());
      launch_per_item(probe, "gather_candidates", gather_segment_kernel, n, is_max.get(), offsets.get(),
                      score_map.get(), slots.start[s + 1] - slots.start[s], scores.get() + slots.start[s],
                      pixels.get() + slots.start[s], stats.get() + s);
    }
  }

  // The only wait for the GPU in this stage.
  auto found = std::array<SegmentStats, kSegments>{};
  download(probe, "candidate_count", found.data(), stats.get(), kSegments);

  auto selection = Selection{};
  auto& packed = selection.sorted;
  auto& kept = selection.kept;
  auto max_score = uint64_t{1};
  auto budget = uint32_t{0};
  for (auto s = uint32_t{0}; s < kSegments; ++s) {
    const auto candidates = std::min(found[s].found, slots.start[s + 1] - slots.start[s]);
    packed.start[s + 1] = packed.start[s] + candidates;
    max_score = std::max(max_score, found[s].max_score);
    // Share a level leaves unused goes to the next one of its image.
    const auto level = s % kPyramidLevels;
    budget = (level == 0 ? 0 : budget) + kLevelKeypoints[level];
    const auto taken = std::min(candidates, budget);
    kept.start[s + 1] = kept.start[s] + taken;
    budget -= taken;
    selection.width[s] = gray(s).width;
  }

  const auto len_a = kept.start[kPyramidLevels];
  auto out = std::array{DeviceKeypoints{.len = len_a, .data = DeviceBuffer<Keypoint>(probe, kMaxKeypoints)},
                        DeviceKeypoints{.len = kept.start[kSegments] - len_a,
                                        .data = DeviceBuffer<Keypoint>(probe, kMaxKeypoints)}};
  const auto n = packed.start[kSegments];
  if (n == 0) return out;

  // No score has a bit above the largest one's, so those need no pass.
  const auto score_bits = (uint32_t)std::bit_width(max_score);
  const auto key_bits = score_bits + kSegmentBits;
  // Powers of two, so that the pool sees few different sizes.
  const auto capacity = std::bit_ceil(n);
  const auto scratch_size = scan_scratch_size(n);
  auto keys = DeviceBuffer<uint64_t>(probe, capacity), other_keys = DeviceBuffer<uint64_t>(probe, capacity);
  auto values = DeviceBuffer<uint32_t>(probe, capacity), other_values = DeviceBuffer<uint32_t>(probe, capacity);
  const auto ones = DeviceBuffer<uint32_t>(probe, kKeyBits);
  const auto scratch = DeviceBuffer<uint32_t>(probe, (uint64_t)kKeyBits * scan_scratch_size(capacity));
  clear(probe, "sort_clear", ones.get(), kKeyBits);
  clear(probe, "sort_clear", scratch.get(), (uint64_t)key_bits * scratch_size);  // every pass's at once
  launch_per_item(probe, "sort_pack", sort_pack_kernel, n, packed, slots, score_bits, scores.get(), pixels.get(),
                  keys.get(), values.get(), ones.get());
  for (auto bit = uint32_t{0}; bit < key_bits; ++bit) {
    launch(probe, "sort_pass", sort_pass_kernel, scan_chunks(n), kScanThreads, n, keys.get(), values.get(), bit,
           ones.get(), other_keys.get(), other_values.get(), scratch.get() + (uint64_t)bit * scratch_size);
    std::swap(keys, other_keys);
    std::swap(values, other_values);
  }
  launch_per_item(probe, "take_strongest", kKeypointThreadsPerBlock, take_strongest_both_kernel, kept.start[kSegments],
                  selection, score_bits, keys.get(), values.get(), out[0].data.get(), out[1].data.get());
  return out;
}

// ---- Overlapped uploads --------------------------------------------------------------

// A stream for copies that run beside the kernels, and an event for the end of
// each image's. Non-blocking: the default stream waits for it only when told to.
struct Uploader {
  cudaStream_t stream;
  std::array<cudaEvent_t, 2> done;
};

// Created once, as creating them takes longer than they save. Never destroyed,
// like memory_pool.
auto uploader() -> const Uploader& {
  static const auto instance = [] {
    auto u = Uploader{};
    check(cudaStreamCreateWithFlags(&u.stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    for (auto& e : u.done) check(cudaEventCreate(&e), "cudaEventCreate");
    return u;
  }();
  return instance;
}

// Only at the start of a run, when no queued kernel can still use the buffer.
auto start_upload(Probe& probe, const ImageView& host, cudaEvent_t done) -> DeviceRgb {
  const auto size = (uint64_t)host.width * host.height * kChannels;
  auto buffer = DeviceBuffer<uint8_t>(probe, size);
  upload_async(probe, "input_image", buffer.get(), host.buffer, size, uploader().stream);
  check(cudaEventRecord(done, uploader().stream), "cudaEventRecord");
  const auto view = ImageView{.width = host.width, .height = host.height, .buffer = buffer.get()};
  return DeviceRgb{.buffer = std::move(buffer), .view = view};
}

// Makes later kernels wait for the upload; the CPU goes on.
auto wait_for_upload(cudaEvent_t done) -> void { check(cudaStreamWaitEvent(nullptr, done, 0), "cudaStreamWaitEvent"); }

// ---- Pipeline -------------------------------------------------------------------------

auto run_pipeline(const ImageView& a, const ImageView& b, Probe& probe) -> std::optional<OwnedImage> {
  probe.begin_stage(Stage::kUpload);
  const auto& done = uploader().done;
  const auto rgb = std::array{start_upload(probe, a, done[0]), start_upload(probe, b, done[1])};
  const auto host_tables = make_tables();
  const auto tables = DeviceBuffer<Tables>(probe, 1);
  upload(probe, "tables", tables.get(), &host_tables, 1);
  const auto host_orb_tables = make_orb_tables();
  const auto orb_tables = DeviceBuffer<OrbTables>(probe, 1);
  upload(probe, "tables", orb_tables.get(), host_orb_tables.get(), 1);

  probe.begin_stage(Stage::kPreprocess);
  wait_for_upload(done[0]);
  auto pre_a = preprocess(probe, rgb[0].view, tables.get());  // while B is still being uploaded
  wait_for_upload(done[1]);
  const auto pre = std::array{std::move(pre_a), preprocess(probe, rgb[1].view, tables.get())};

  probe.begin_stage(Stage::kDetect);
  const auto device_keypoints = detect_both(probe, pre, tables.get());

  probe.begin_stage(Stage::kDescribe);
  const auto descriptors = std::array{describe(probe, pre[0], device_keypoints[0], orb_tables.get()),
                                      describe(probe, pre[1], device_keypoints[1], orb_tables.get())};

  probe.begin_stage(Stage::kMatch);
  const auto device_matches =
      match(probe, descriptors[0], device_keypoints[0].len, descriptors[1], device_keypoints[1].len);

  probe.begin_stage(Stage::kDownloadFeatures);
  const auto keypoints =
      std::array{download_keypoints(probe, device_keypoints[0]), download_keypoints(probe, device_keypoints[1])};
  const auto matches = download_matches(probe, device_matches);

  probe.begin_stage(Stage::kRansac);
  const auto homography = ransac(*correspondences(*keypoints[0], *keypoints[1], *matches));
  if (!homography) return std::nullopt;

  return warp_stage(probe, a, b, rgb, homography->h);
}

}  // namespace

auto stitch_v4(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  probe.pool = &memory_pool();
  auto panorama = run_pipeline(images[0], images[1], probe);
  probe.end_stages();
  probe.pool = nullptr;
  return panorama;
}

auto stitch_v4(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v4(images, probe);
}
