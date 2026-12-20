// Panorama stitcher, CSC14120 Parallel Programming final project.
// Basic CUDA implementation of stages 1, 2 and 6b, and the prefix sum and radix
// sort they use. V1's kernels, reused by later versions until one replaces them.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - The methods and their references are V0's (src/v0.cpp, src/geometry.h).
//   - D. Merrill, M. Garland. Single-pass parallel prefix scan with decoupled look-back. NVIDIA
//     Technical Report NVR-2016-002, 2016. (exclusive_scan)
//   - W. D. Hillis, G. L. Steele. Data parallel algorithms. CACM 1986. (scan within a block)
//   - G. Blelloch. Prefix sums and their applications. CMU-CS-90-190, 1990. (compaction and the
//     split step of the radix sort)

#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "common.h"
#include "cuda_util.h"
#include "geometry.h"

// In an anonymous namespace although this is a header: nvcc compiles each .cu
// file as its own device program, so every version gets its own copy of the kernels.
namespace {

using GrayView = Image<const uint8_t*>;

// The parameter tables kernels index at run time, copied to global memory.
// (constexpr arrays of common.h only exist on the host.)
struct Tables {
  uint32_t blur_kernel[2 * kBlurRadius + 1];
  uint32_t pyramid_weights[kPyramidOut][2];
  int32_t fast_circle[16][2];
};

auto make_tables() -> Tables {
  auto t = Tables{};
  std::copy_n(kBlurKernel, 2 * kBlurRadius + 1, t.blur_kernel);
  for (auto i = uint32_t{0}; i < kPyramidOut; ++i) std::copy_n(kPyramidWeights[i], 2, t.pyramid_weights[i]);
  for (auto i = int32_t{0}; i < 16; ++i) std::copy_n(kFastCircle[i], 2, t.fast_circle[i]);
  return t;
}

// ---- Prefix sum -------------------------------------------------------------

// Each block scans one chunk of kScanThreads * kScanPerThread elements.
constexpr auto kScanThreads = uint32_t{256};
constexpr auto kScanPerThread = uint32_t{8};
constexpr auto kScanChunk = kScanThreads * kScanPerThread;

// A chunk's status word: what its value means in the top 2 bits (0: nothing
// published yet), the value in the other 30. One 32-bit word, so readers never
// see a state without its value.
constexpr auto kScanLocal = uint32_t{1} << 30;  // value: sum of this chunk
constexpr auto kScanDone = uint32_t{2} << 30;   // value: sum of chunks 0 to this one
constexpr auto kScanValue = kScanLocal - 1;

constexpr auto scan_chunks(uint32_t n) -> uint32_t { return (n + kScanChunk - 1) / kScanChunk; }
// Words of scratch memory for a scan of n elements: the ticket, then one
// status per chunk.
constexpr auto scan_scratch_size(uint32_t n) -> uint32_t { return 1 + scan_chunks(n); }

// The chunk this block scans. Chunks are handed out in the order blocks start,
// not by blockIdx. Every earlier chunk then belongs to a running or finished
// block, so waiting for one in sum_before always ends.
__device__ auto take_chunk(uint32_t* scratch) -> uint32_t {
  __shared__ uint32_t chunk_shared;
  if (threadIdx.x == 0) chunk_shared = atomicAdd(&scratch[0], 1u);
  __syncthreads();
  return chunk_shared;
}

// The sum of everything before this thread's elements, which add up to `sum`:
// in earlier chunks, and in this one.
__device__ auto sum_before(uint32_t chunk, uint32_t sum, uint32_t* scratch) -> uint32_t {
  __shared__ uint32_t sums[2][kScanThreads];
  __shared__ uint32_t before_shared;
  const auto t = threadIdx.x;
  sums[0][t] = sum;
  __syncthreads();

  // Inclusive scan of the threads' sums: after the step with distance d,
  // sums[cur][t] covers threads t - 2d + 1 to t.
  auto cur = uint32_t{0};
  for (auto d = uint32_t{1}; d < kScanThreads; d *= 2) {
    sums[1 - cur][t] = sums[cur][t] + (t >= d ? sums[cur][t - d] : 0);
    __syncthreads();
    cur = 1 - cur;
  }

  // Look back for the sum of all earlier chunks. Publishing this chunk's own
  // sum first lets later chunks step over it instead of waiting.
  if (t == 0) {
    volatile auto* status = scratch + 1;
    const auto chunk_sum = sums[cur][kScanThreads - 1];
    if (chunk > 0) status[chunk] = kScanLocal | chunk_sum;
    auto before = uint32_t{0};
    for (auto c = chunk; c > 0; --c) {
      auto s = uint32_t{0};
      do {
        s = status[c - 1];
      } while (s < kScanLocal);
      before += s & kScanValue;
      if (s >= kScanDone) break;
    }
    status[chunk] = kScanDone | (before + chunk_sum);
    before_shared = before;
  }
  __syncthreads();

  return before_shared + (t > 0 ? sums[cur][t - 1] : 0);
}

// offsets[i] = values[0] + ... + values[i - 1] for i <= n, in one launch:
// offsets[n] is the total, which must be below 2^30. `scratch` must be zeroed.
__global__ void exclusive_scan_kernel(uint32_t n, const uint32_t* values, uint32_t* offsets, uint32_t* scratch) {
  const auto chunk = take_chunk(scratch);
  const auto first = chunk * kScanChunk + threadIdx.x * kScanPerThread;
  auto sum = uint32_t{0};
  for (auto i = first; i < first + kScanPerThread && i < n; ++i) sum += values[i];

  auto offset = sum_before(chunk, sum, scratch);
  for (auto i = first; i < first + kScanPerThread && i < n; ++i) {
    offsets[i] = offset;
    offset += values[i];
    if (i == n - 1) offsets[n] = offset;
  }
}

// `name` tells profilers which step the scan belongs to.
auto exclusive_scan(Probe& probe, const char* name, uint32_t n, const uint32_t* values, uint32_t* offsets,
                    uint32_t* scratch) -> void {
  if (n == 0) {
    clear(probe, "scan_clear", offsets, 1);  // the total
    return;
  }
  clear(probe, "scan_clear", scratch, scan_scratch_size(n));
  launch(probe, name, exclusive_scan_kernel, scan_chunks(n), kScanThreads, n, values, offsets, scratch);
}

// ---- Radix sort ---------------------------------------------------------------

// Buffers for sorting up to `capacity` (key, index) pairs.
struct Sorter {
  DeviceBuffer<uint64_t> keys, other_keys;
  DeviceBuffer<uint32_t> indices, other_indices;
  DeviceBuffer<uint32_t> flags, offsets, scratch;

  Sorter(Probe& probe, uint32_t capacity)
      : keys(probe, capacity), other_keys(probe, capacity), indices(probe, capacity), other_indices(probe, capacity),
        flags(probe, capacity), offsets(probe, (uint64_t)capacity + 1), scratch(probe, scan_scratch_size(capacity)) {}
};

__global__ void sort_bit_flags(uint32_t n, const uint64_t* keys, uint32_t bit, uint32_t* flags) {
  const auto i = item_index();
  if (i < n) flags[i] = (uint32_t)(keys[i] >> bit) & 1;
}

// Keys with the bit set go first, in order, then the others, in order.
__global__ void sort_scatter(uint32_t n, const uint64_t* keys, const uint32_t* indices, const uint32_t* flags,
                             const uint32_t* offsets, uint64_t* out_keys, uint32_t* out_indices) {
  const auto i = item_index();
  if (i >= n) return;
  const auto ones_before = offsets[i], ones = offsets[n];
  const auto to = flags[i] ? ones_before : ones + (i - ones_before);
  out_keys[to] = keys[i];
  out_indices[to] = indices[i];
}

// Sorts the first n pairs by key, largest first, keeping the order of equal
// keys: one stable split per bit, lowest bit first.
auto sort_descending(Probe& probe, Sorter& s, uint32_t n, uint32_t key_bits) -> void {
  if (n < 2) return;
  for (auto bit = uint32_t{0}; bit < key_bits; ++bit) {
    launch_per_item(probe, "sort_bit_flags", sort_bit_flags, n, s.keys.get(), bit, s.flags.get());
    exclusive_scan(probe, "sort_scan", n, s.flags.get(), s.offsets.get(), s.scratch.get());
    launch_per_item(probe, "sort_scatter", sort_scatter, n, s.keys.get(), s.indices.get(), s.flags.get(),
                    s.offsets.get(), s.other_keys.get(), s.other_indices.get());
    std::swap(s.keys, s.other_keys);
    std::swap(s.indices, s.other_indices);
  }
}

// ---- Stage 1: preprocessing ---------------------------------------------------

struct DeviceGray {
  uint32_t width;
  uint32_t height;
  DeviceBuffer<uint8_t> buffer;

  DeviceGray(Probe& probe, uint32_t w, uint32_t h) : width(w), height(h), buffer(probe, (uint64_t)w * h) {}
  auto view() const -> GrayView { return {.width = width, .height = height, .buffer = buffer.get()}; }
  auto pixels() const -> uint32_t { return width * height; }
};

struct DeviceLevel {
  DeviceGray gray;
  DeviceGray blurred;
};

using DevicePyramid = std::vector<DeviceLevel>;

__global__ void to_gray_kernel(uint32_t n, const uint8_t* rgb, uint8_t* gray) {
  const auto i = item_index();
  if (i >= n) return;
  const auto* px = &rgb[(uint64_t)i * kChannels];
  const auto y = kGrayR * px[0] + kGrayG * px[1] + kGrayB * px[2];
  gray[i] = (y + (uint32_t{1} << (kGrayShift - 1))) >> kGrayShift;
}

__global__ void downscale_kernel(uint32_t n, GrayView src, uint32_t width, const Tables* tables, uint8_t* dst) {
  const auto i = item_index();
  if (i >= n) return;
  const auto x = i % width, y = i / width;
  const auto sx = x / kPyramidOut * kPyramidIn + x % kPyramidOut;
  const auto sy = y / kPyramidOut * kPyramidIn + y % kPyramidOut;
  const auto* wx = tables->pyramid_weights[x % kPyramidOut];
  const auto* wy = tables->pyramid_weights[y % kPyramidOut];
  const auto* row0 = &src.buffer[(uint64_t)sy * src.width + sx];
  const auto* row1 = row0 + src.width;
  const auto top = wx[0] * row0[0] + wx[1] * row0[1];
  const auto bottom = wx[0] * row1[0] + wx[1] * row1[1];
  dst[i] = (wy[0] * top + wy[1] * bottom + (uint32_t{1} << (kPyramidShift - 1))) >> kPyramidShift;
}

__device__ auto clamp_index(int32_t i, uint32_t size) -> uint32_t {
  return i < 0 ? 0 : i >= (int32_t)size ? size - 1 : (uint32_t)i;
}

__device__ auto round_blur(uint32_t sum) -> uint8_t {
  return (sum + (uint32_t{1} << (kBlurShift - 1))) >> kBlurShift;
}

__global__ void blur_horizontal_kernel(uint32_t n, GrayView src, const Tables* tables, uint8_t* dst) {
  const auto i = item_index();
  if (i >= n) return;
  const auto x = (int32_t)(i % src.width);
  const auto* row = &src.buffer[i - x];
  auto sum = uint32_t{0};
  for (auto k = -kBlurRadius; k <= kBlurRadius; ++k)
    sum += tables->blur_kernel[k + kBlurRadius] * row[clamp_index(x + k, src.width)];
  dst[i] = round_blur(sum);
}

__global__ void blur_vertical_kernel(uint32_t n, GrayView src, const Tables* tables, uint8_t* dst) {
  const auto i = item_index();
  if (i >= n) return;
  const auto x = i % src.width;
  const auto y = (int32_t)(i / src.width);
  auto sum = uint32_t{0};
  for (auto k = -kBlurRadius; k <= kBlurRadius; ++k)
    sum += tables->blur_kernel[k + kBlurRadius] * src.buffer[clamp_index(y + k, src.height) * src.width + x];
  dst[i] = round_blur(sum);
}

// Grayscale, the pyramid of shrunk grayscale levels, and each level blurred.
auto preprocess(Probe& probe, const ImageView& rgb, const Tables* tables) -> DevicePyramid {
  auto pyramid = DevicePyramid{};
  pyramid.reserve(kPyramidLevels);
  auto w = rgb.width, h = rgb.height;
  for (auto l = int32_t{0}; l < kPyramidLevels; ++l) {
    pyramid.push_back({.gray = DeviceGray(probe, w, h), .blurred = DeviceGray(probe, w, h)});
    w = w * kPyramidOut / kPyramidIn;
    h = h * kPyramidOut / kPyramidIn;
  }

  const auto& base = pyramid[0].gray;
  launch_per_item(probe, "to_gray", to_gray_kernel, base.pixels(), rgb.buffer, base.buffer.get());
  for (auto l = int32_t{1}; l < kPyramidLevels; ++l) {
    const auto& dst = pyramid[l].gray;
    launch_per_item(probe, "downscale", downscale_kernel, dst.pixels(), pyramid[l - 1].gray.view(), dst.width, tables,
                    dst.buffer.get());
  }

  const auto temp = DeviceBuffer<uint8_t>(probe, base.pixels());
  for (const auto& level : pyramid) {
    const auto n = level.gray.pixels();
    const auto half = GrayView{.width = level.gray.width, .height = level.gray.height, .buffer = temp.get()};
    launch_per_item(probe, "blur_horizontal", blur_horizontal_kernel, n, level.gray.view(), tables, temp.get());
    launch_per_item(probe, "blur_vertical", blur_vertical_kernel, n, half, tables, level.blurred.buffer.get());
  }
  return pyramid;
}

// ---- Stage 2: keypoint detection ------------------------------------------------

// Marks pixels that are not FAST corners in the score map.
constexpr auto kNoScore = std::numeric_limits<int64_t>::min();

__device__ auto in_detection_area(const GrayView& img, int32_t x, int32_t y) -> bool {
  return x >= kBorder && y >= kBorder && x < (int32_t)img.width - kBorder && y < (int32_t)img.height - kBorder;
}

__device__ auto at(const GrayView& img, int32_t x, int32_t y) -> int32_t {
  return img.buffer[(uint64_t)y * img.width + x];
}

// Whether kFastArc contiguous bits of the 16-bit circle are set, wrapping around.
__device__ auto has_arc(uint32_t circle) -> bool {
  const auto twice = circle | circle << 16;
  auto run = twice;  // bit i: the bits i to i + k are all set
  for (auto k = int32_t{1}; k < kFastArc; ++k) run &= twice >> k;
  return (run & 0xffff) != 0;
}

__global__ void fast_corners_kernel(uint32_t n, GrayView img, const Tables* tables, uint8_t* is_corner) {
  const auto i = item_index();
  if (i >= n) return;
  const auto x = (int32_t)(i % img.width), y = (int32_t)(i / img.width);
  is_corner[i] = 0;
  if (!in_detection_area(img, x, y)) return;
  const auto center = at(img, x, y);
  auto brighter = uint32_t{0}, darker = uint32_t{0};
  for (auto k = int32_t{0}; k < 16; ++k) {
    const auto v = at(img, x + tables->fast_circle[k][0], y + tables->fast_circle[k][1]);
    brighter |= (uint32_t)(v > center + kFastThreshold) << k;
    darker |= (uint32_t)(v < center - kFastThreshold) << k;
  }
  is_corner[i] = has_arc(brighter) || has_arc(darker);
}

// The Harris score of each FAST corner, kNoScore everywhere else.
__global__ void harris_scores_kernel(uint32_t n, GrayView img, const uint8_t* is_corner, int64_t* scores) {
  const auto i = item_index();
  if (i >= n) return;
  scores[i] = kNoScore;
  if (!is_corner[i]) return;
  const auto x = (int32_t)(i % img.width), y = (int32_t)(i / img.width);
  auto a = int64_t{0}, b = int64_t{0}, c = int64_t{0};
  for (auto wy = y - kHarrisRadius; wy <= y + kHarrisRadius; ++wy) {
    for (auto wx = x - kHarrisRadius; wx <= x + kHarrisRadius; ++wx) {
      // Sobel 3x3.
      const auto ix = (at(img, wx + 1, wy - 1) + 2 * at(img, wx + 1, wy) + at(img, wx + 1, wy + 1)) -
                      (at(img, wx - 1, wy - 1) + 2 * at(img, wx - 1, wy) + at(img, wx - 1, wy + 1));
      const auto iy = (at(img, wx - 1, wy + 1) + 2 * at(img, wx, wy + 1) + at(img, wx + 1, wy + 1)) -
                      (at(img, wx - 1, wy - 1) + 2 * at(img, wx, wy - 1) + at(img, wx + 1, wy - 1));
      a += ix * ix;
      b += iy * iy;
      c += ix * iy;
    }
  }
  scores[i] = kHarrisKInv * (a * b - c * c) - (a + b) * (a + b);
}

// Flags positive scores that beat every neighbor within kNmsRadius; the earlier
// pixel in raster order wins a tie.
__global__ void local_maxima_kernel(uint32_t n, uint32_t width, const int64_t* scores, uint32_t* is_max) {
  const auto i = item_index();
  if (i >= n) return;
  is_max[i] = 0;
  const auto s = scores[i];
  if (s <= 0) return;  // also every pixel outside the detection area
  for (auto dy = -kNmsRadius; dy <= kNmsRadius; ++dy) {
    for (auto dx = -kNmsRadius; dx <= kNmsRadius; ++dx) {
      const auto neighbor = scores[(int64_t)i + (int64_t)dy * width + dx];
      const auto before = dy < 0 || (dy == 0 && dx < 0);
      const auto after = dy > 0 || (dy == 0 && dx > 0);
      if ((before && neighbor >= s) || (after && neighbor > s)) return;
    }
  }
  is_max[i] = 1;
}

// Packs the flagged pixels, in raster order: candidate k gets its score as sort
// key, k as index, and its position in `pixels`. Drops those past `capacity`.
__global__ void gather_candidates_kernel(uint32_t n, const uint32_t* is_max, const uint32_t* offsets,
                                         const int64_t* scores, uint32_t capacity, uint64_t* keys, uint32_t* indices,
                                         uint32_t* pixels) {
  const auto i = item_index();
  if (i >= n || !is_max[i] || offsets[i] >= capacity) return;
  const auto k = offsets[i];
  keys[k] = (uint64_t)scores[i];
  indices[k] = k;
  pixels[k] = i;
}

__global__ void take_strongest_kernel(uint32_t n, uint32_t width, int32_t level, const uint64_t* keys,
                                      const uint32_t* indices, const uint32_t* pixels, Keypoint* out) {
  const auto i = item_index();
  if (i >= n) return;
  const auto pixel = pixels[indices[i]];
  out[i] = Keypoint{
      .x = (int32_t)(pixel % width), .y = (int32_t)(pixel / width), .level = level, .score = (int64_t)keys[i]};
}

struct DeviceKeypoints {
  uint32_t len;
  DeviceBuffer<Keypoint> data;
};

// Up to kMaxKeypoints keypoints, level by level (see kLevelKeypoints), each
// level by (score desc, y asc, x asc). Candidates are packed in raster order
// and the sort is stable, so sorting by score alone gives that order.
auto detect(Probe& probe, const DevicePyramid& pyramid, const Tables* tables) -> DeviceKeypoints {
  // Sized for level 0 and reused by the smaller levels.
  const auto max_pixels = pyramid[0].gray.pixels();
  const auto capacity = std::min(max_pixels, +kMaxCandidates);
  const auto is_corner = DeviceBuffer<uint8_t>(probe, max_pixels);
  const auto scores = DeviceBuffer<int64_t>(probe, max_pixels);
  const auto is_max = DeviceBuffer<uint32_t>(probe, max_pixels);
  const auto offsets = DeviceBuffer<uint32_t>(probe, (uint64_t)max_pixels + 1);
  const auto scratch = DeviceBuffer<uint32_t>(probe, scan_scratch_size(max_pixels));
  const auto pixels = DeviceBuffer<uint32_t>(probe, capacity);
  auto sorter = Sorter(probe, capacity);

  auto out = DeviceKeypoints{.len = 0, .data = DeviceBuffer<Keypoint>(probe, kMaxKeypoints)};
  auto budget = uint32_t{0};
  for (auto l = int32_t{0}; l < kPyramidLevels; ++l) {
    const auto img = pyramid[l].gray.view();
    const auto n = pyramid[l].gray.pixels();
    launch_per_item(probe, "fast_corners", fast_corners_kernel, n, img, tables, is_corner.get());
    launch_per_item(probe, "harris_scores", harris_scores_kernel, n, img, is_corner.get(), scores.get());
    launch_per_item(probe, "local_maxima", local_maxima_kernel, n, img.width, scores.get(), is_max.get());
    exclusive_scan(probe, "candidate_scan", n, is_max.get(), offsets.get(), scratch.get());
    launch_per_item(probe, "gather_candidates", gather_candidates_kernel, n, is_max.get(), offsets.get(), scores.get(),
                    capacity, sorter.keys.get(), sorter.indices.get(), pixels.get());

    auto found = uint32_t{0};
    download(probe, "candidate_count", &found, offsets.get() + n, 1);
    const auto candidates = std::min(found, capacity);
    sort_descending(probe, sorter, candidates, kScoreBits);

    // Share this level leaves unused goes to the next one.
    budget += kLevelKeypoints[l];
    const auto taken = std::min(candidates, budget);
    launch_per_item(probe, "take_strongest", take_strongest_kernel, taken, img.width, l, sorter.keys.get(),
                    sorter.indices.get(), pixels.get(), out.data.get() + out.len);
    out.len += taken;
    budget -= taken;
  }
  return out;
}

// ---- Input images -----------------------------------------------------------

struct DeviceRgb {
  DeviceBuffer<uint8_t> buffer;
  ImageView view;
};

auto upload_rgb(Probe& probe, const ImageView& host) -> DeviceRgb {
  const auto size = (uint64_t)host.width * host.height * kChannels;
  auto buffer = DeviceBuffer<uint8_t>(probe, size);
  upload(probe, "input_image", buffer.get(), host.buffer, size);
  const auto view = ImageView{.width = host.width, .height = host.height, .buffer = buffer.get()};
  return DeviceRgb{.buffer = std::move(buffer), .view = view};
}

// ---- Stage 6: warping and blending --------------------------------------------------

template <class Mapping>
__global__ void warp_blend_kernel(uint32_t n, ImageView a, ImageView b, Mapping mapping, uint8_t* out) {
  const auto i = item_index();
  if (i >= n) return;
  const auto width = mapping.canvas.width;
  blend_pixel(a, b, mapping, i % width, i / width, &out[(uint64_t)i * kChannels]);
}

// `a`, `b` and the mapping's tables are in device memory.
template <class Mapping>
auto warp_blend(Probe& probe, const ImageView& a, const ImageView& b, const Mapping& mapping) -> OwnedImage {
  const auto width = mapping.canvas.width, height = mapping.canvas.height;
  const auto size = (uint64_t)width * height * kChannels;
  const auto canvas = DeviceBuffer<uint8_t>(probe, size);
  clear(probe, "canvas_clear", canvas.get(), size);  // black where neither image reaches
  launch_per_item(probe, "warp_blend", warp_blend_kernel<Mapping>, width * height, a, b, mapping, canvas.get());

  probe.begin_stage(Stage::kDownloadPanorama);
  auto out = OwnedImage{.width = width, .height = height, .buffer = make_panorama_buffer(probe, size)};
  download(probe, "panorama", out.buffer.get(), canvas.get(), size);
  probe.begin_stage(Stage::kRelease);
  return out;
}

auto warp_blend_cylindrical(Probe& probe, const ImageView& a, const ImageView& b, const CylindricalMapping& host)
    -> OwnedImage {
  const auto width = host.canvas.width;
  const auto sin_t = DeviceBuffer<float>(probe, width), cos_t = DeviceBuffer<float>(probe, width);
  upload(probe, "sin_table", sin_t.get(), host.sin_t, width);
  upload(probe, "cos_table", cos_t.get(), host.cos_t, width);
  auto mapping = host;
  mapping.sin_t = sin_t.get();
  mapping.cos_t = cos_t.get();
  return warp_blend(probe, a, b, mapping);
}

// Stages 6a (on the host) and 6b: cylindrical when the camera can be recovered
// from h, planar otherwise. `a` and `b` are the host images, `rgb` their copies.
auto warp_stage(Probe& probe, const ImageView& a, const ImageView& b, const std::array<DeviceRgb, 2>& rgb,
                const Homography& h) -> std::optional<OwnedImage> {
  probe.begin_stage(Stage::kWarpSetup);
  auto cylinder = std::optional<Cylinder>{};
  auto planar = std::optional<PlanarMapping>{};
  if (const auto camera = camera_from_homography(h, a, b)) cylinder = cylindrical_mapping(a, b, h, camera->f);
  if (!cylinder) planar = planar_mapping(a, b, h);

  probe.begin_stage(Stage::kWarp);
  if (cylinder) return warp_blend_cylindrical(probe, rgb[0].view, rgb[1].view, cylinder->mapping);
  if (planar) return warp_blend(probe, rgb[0].view, rgb[1].view, *planar);
  return std::nullopt;
}

}  // namespace
