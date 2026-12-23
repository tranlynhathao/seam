// Panorama stitcher, started as the CSC14120 Parallel Programming final project.
// V5, written after the course: stages 1 to 5 on the GPU, with two waits for it
// per run. Written for the web version first (web/src/pipeline.js) and brought
// back to CUDA.
//
// V4 still waits for the GPU six times: to count each level's candidates, to
// download keypoints and matches for RANSAC on the CPU, and for the panorama.
// It sorts every candidate of every level to keep at most 2,000, with a launch
// per bit, and fills dense maps of scores and flags for every pixel. V5:
//   - finds FAST corners 32 pixels per thread, into one bit per pixel, and
//     lists the 32x32 tiles that have one;
//   - scores and suppresses only those tiles, in shared memory, four blocks
//     to a multiprocessor: a corner is first compared with its 8 nearest, and
//     a warp checks the rest of the window of each that remains;
//   - selects each level's strongest candidates with a radix select instead
//     of a sort;
//   - blurs only the patch around each keypoint;
//   - matches, draws RANSAC's samples and tests its hypotheses on the GPU, so
//     the CPU only refits the best one. The samples are found in the random
//     stream by pointer doubling instead of one thread walking it;
//   - works on image A while image B is uploaded, and downloads the panorama
//     band by band while the next band is warped.
// Every result is V0's, byte for byte.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - The methods are V0's (src/v0.cpp, src/cpu_stages.h, src/geometry.h).
//   - E. Rosten, T. Drummond. Machine learning for high-speed corner detection. ECCV 2006. (FAST)
//   - T. Alabi, J. D. Blanchard, B. Gordon, R. Steinbach. Fast k-selection algorithms for graphics
//     processing units. ACM Journal of Experimental Algorithmics 17, 2012. (radix select)
//   - K. E. Batcher. Sorting networks and their applications. AFIPS Spring Joint Computer
//     Conference, 1968. (bitonic sort)
//   - J. C. Wyllie. The complexity of parallel computations. PhD thesis, Cornell University,
//     1979. (pointer doubling)
//   - NVIDIA. CUDA C++ Programming Guide: warp vote and shuffle functions, streams and events,
//     constexpr variables in device code.

#include "v5.h"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cpu_stages.h"
#include "cuda_util.h"
#include "geometry.h"
#include "mosaic.h"

namespace {

constexpr auto kLevels = (uint32_t)kPyramidLevels;
constexpr auto kSegments = 2 * kLevels;  // image A's levels, then B's
constexpr auto kArea = (uint32_t)kBorder;  // where the detection area starts
constexpr auto kNone = std::numeric_limits<uint32_t>::max();

// Detection works on tiles of the detection area, kTile pixels square: a mask
// word wide. A tile's corners are compared with those up to kRing pixels away,
// so the Harris scores of a region kRegion square are computed.
constexpr auto kTile = uint32_t{32};
constexpr auto kRing = (uint32_t)kNmsRadius;
constexpr auto kRegion = kTile + 2 * kRing;
constexpr auto kGradSide = kRegion + 2 * (uint32_t)kHarrisRadius;  // gradients the scores use
constexpr auto kPixSide = kGradSide + 2;                            // pixels the gradients use
constexpr auto kPixMargin = kRing + (uint32_t)kHarrisRadius + 1;    // from the tile to its pixels
static_assert(kRegion <= 64, "a region row is one 64-bit mask");
static_assert(kArea % 4 == 0 && kArea >= kPixMargin, "rows are read a word at a time from the area's edge on");
static_assert(kPixSide % 4 == 0);
static_assert(kBorder >= kPatchRadius + kBlurRadius, "the blur around a keypoint never reaches the edge");
static_assert(kScoreBits <= 56, "see score_key");

// ---- Layout ---------------------------------------------------------------------

// One pyramid level of one image, and where its data is.
struct Segment {
  uint32_t width;
  uint32_t height;
  uint32_t stride;     // bytes from one gray row to the next, a multiple of 4
  uint32_t gray;       // offset of the level in the gray buffer, in bytes
  uint32_t words;      // mask words per detection-area row, and tiles per row
  uint32_t rows;       // detection-area rows
  uint32_t mask;       // offset of the level's mask, in words
  uint32_t fast0;      // its first mask word among its image's
  uint32_t tile0;      // its first tile among both images'
  uint32_t tile_rows;  // tiles per column
  uint32_t cand;       // its first candidate slot
  uint32_t cap;        // its candidate slots: more than it can have
};

// Small enough to pass to a kernel by value.
struct Frame {
  Segment seg[kSegments];
  uint32_t words[2];  // mask words of each image
  uint32_t tiles[2];  // tiles of each image; A's come first
};

struct Layout {
  Frame frame;
  uint64_t gray_bytes;
  uint32_t mask_words;
  uint32_t tiles;
  uint32_t candidates;
};

auto make_layout(const ImageView& a, const ImageView& b) -> Layout {
  auto out = Layout{};
  auto gray = uint64_t{0};
  const auto images = std::array{&a, &b};
  // Local maxima are more than kNmsRadius apart in x or y (one of two closer
  // ones beats the other), so a square of kNmsRadius + 1 holds at most one.
  constexpr auto kSpacing = (uint32_t)kNmsRadius + 1;
  for (auto i = uint32_t{0}; i < 2; ++i) {
    auto w = images[i]->width, h = images[i]->height;
    auto words = uint32_t{0};
    const auto first_tile = out.tiles;
    for (auto l = uint32_t{0}; l < kLevels; ++l) {
      const auto inside = w > 2 * kArea && h > 2 * kArea;
      const auto area_w = inside ? w - 2 * kArea : 0, area_h = inside ? h - 2 * kArea : 0;
      auto& s = out.frame.seg[i * kLevels + l];
      s = Segment{
          .width = w,
          .height = h,
          .stride = (w + 3) / 4 * 4,
          .gray = (uint32_t)gray,
          .words = (area_w + 31) / 32,
          .rows = area_h,
          .mask = out.mask_words,
          .fast0 = words,
          .tile0 = out.tiles,
          .tile_rows = (area_h + kTile - 1) / kTile,
          .cand = out.candidates,
          .cap = (area_w + kSpacing - 1) / kSpacing * ((area_h + kSpacing - 1) / kSpacing),
      };
      gray += ((uint64_t)s.stride * h + 15) / 16 * 16;
      out.mask_words += s.words * s.rows;
      words += s.words * s.rows;
      out.tiles += s.words * s.tile_rows;
      out.candidates += s.cap;
      w = w * kPyramidOut / kPyramidIn;
      h = h * kPyramidOut / kPyramidIn;
    }
    out.frame.words[i] = words;
    out.frame.tiles[i] = out.tiles - first_tile;
  }
  out.gray_bytes = gray + 64;  // the FAST window may read a few bytes past a level's last row
  return out;
}

// The parameter tables kernels index at run time, passed by value.
struct Params {
  uint32_t pyramid_weights[kPyramidOut][2];
  uint32_t blur_kernel[2 * kBlurRadius + 1];
  int32_t angle_boundaries[kAngleBins][2];
  float level_scale[kPyramidLevels];
  uint32_t level_keypoints[kPyramidLevels];
};

auto make_params() -> Params {
  auto p = Params{};
  for (auto i = uint32_t{0}; i < kPyramidOut; ++i) std::copy_n(kPyramidWeights[i], 2, p.pyramid_weights[i]);
  std::copy_n(kBlurKernel, 2 * kBlurRadius + 1, p.blur_kernel);
  for (auto k = int32_t{0}; k < kAngleBins; ++k) std::copy_n(kAngleBoundaries[k], 2, p.angle_boundaries[k]);
  std::copy_n(kLevelScale.begin(), kPyramidLevels, p.level_scale);
  std::copy_n(kLevelKeypoints.begin(), kPyramidLevels, p.level_keypoints);
  return p;
}

// Counters and histograms, zeroed at the start of each run.
constexpr auto kKeyBits = uint32_t{61};  // see score_key
constexpr auto kDigit0Bits = uint32_t{12};
constexpr auto kDigit0Bins = uint32_t{1} << kDigit0Bits;

struct State {
  uint32_t found[kSegments];  // local maxima of each level
  uint32_t listed[2];         // tiles in each image's list
  uint32_t keypoints[2];      // of each image
  uint32_t best;              // RANSAC: (inliers << 16) | (0xffff - hypothesis); 0: none
  uint32_t finished;          // RANSAC: blocks done
  uint32_t hist[kSegments][kDigit0Bins];  // first digit of the local maxima's keys
};
static_assert(sizeof(State) % sizeof(uint32_t) == 0);
static_assert(kRansacIterations <= 0xffff && kMaxKeypoints < 0xffff, "see State::best");

// What the CPU needs from stages 4 and 5.
enum Status : uint32_t {
  kTooFewMatches,    // fewer than kMinInliers: V0 makes no panorama
  kSampled,          // samples drawn and tested
  kStreamTooShort,   // the samples needed more draws than were generated
};

struct Result {
  uint32_t status;
  uint32_t inliers;  // of the best hypothesis; 0 if none has any
  Homography h;      // the best hypothesis
  CorrespondenceList cs;
};

// The generator's outputs draw_samples uses, generated once. More than any
// number of matches needs (about 8,000 for many matches, 17,000 for 4); a run
// that needs more falls back to the CPU.
constexpr auto kStream = uint32_t{32768};
static_assert(kStream <= 65536, "sample starts are 16-bit");

// ---- Device-wide resources, made once -------------------------------------------------

constexpr auto kBands = uint32_t{4};  // the panorama is warped and downloaded in this many parts

struct Streams {
  cudaStream_t upload;    // input images, beside the kernels
  cudaStream_t download;  // the panorama, beside the warp
  std::array<cudaEvent_t, 2> uploaded;
  std::array<cudaEvent_t, kBands> warped;
};

// One event per input image of a run of more than two, made as more are
// needed and kept, like streams().
auto upload_events(uint32_t n) -> const std::vector<cudaEvent_t>& {
  static auto events = std::vector<cudaEvent_t>{};
  while (events.size() < n) {
    auto e = cudaEvent_t{};
    check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    events.push_back(e);
  }
  return events;
}

// Created once, as creating them takes longer than they save. Never destroyed,
// like memory_pool.
auto streams() -> const Streams& {
  static const auto instance = [] {
    auto s = Streams{};
    check(cudaStreamCreateWithFlags(&s.upload, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    check(cudaStreamCreateWithFlags(&s.download, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    for (auto& e : s.uploaded) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    for (auto& e : s.warped) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    return s;
  }();
  return instance;
}

// Tables that never change, uploaded on the first run and kept. Never freed,
// like memory_pool.
struct Constants {
  const int8_t* brief_patterns;  // [kAngleBins][kDescriptorBits][4]
  const uint64_t* stream;        // [kStream]
};

auto constants(Probe& probe) -> const Constants& {
  static const auto instance = [&] {
    constexpr auto kPatternBytes = (uint64_t)kAngleBins * kDescriptorBits * 4;
    static_assert(sizeof(kBriefPatterns) == kPatternBytes);
    auto* patterns = new DeviceBuffer<int8_t>(probe, kPatternBytes);
    upload(probe, "brief_patterns", patterns->get(), &kBriefPatterns[0][0][0], kPatternBytes);

    auto host = std::make_unique_for_overwrite<uint64_t[]>(kStream);
    auto rng = Generator::from_seed(kRansacSeed);
    for (auto i = uint32_t{0}; i < kStream; ++i) host[i] = rng.next();
    auto* stream = new DeviceBuffer<uint64_t>(probe, kStream);
    upload(probe, "ransac_stream", stream->get(), host.get(), kStream);
    return Constants{.brief_patterns = patterns->get(), .stream = stream->get()};
  }();
  return instance;
}

// ---- Block-wide helpers ------------------------------------------------------------

constexpr auto kFullMask = ~uint32_t{0};

__device__ auto warp_inclusive_sum(uint32_t v) -> uint32_t {
  const auto lane = threadIdx.x % 32;
  for (auto o = uint32_t{1}; o < 32; o *= 2) {
    const auto other = __shfl_up_sync(kFullMask, v, o);
    if (lane >= o) v += other;
  }
  return v;
}

// Inclusive prefix sum of v over the block's threads, in thread order. Every
// thread must call it; `sums` holds one word per warp.
__device__ auto block_inclusive_sum(uint32_t v, uint32_t* sums) -> uint32_t {
  const auto lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
  v = warp_inclusive_sum(v);
  if (lane == 31) sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    const auto total = warp_inclusive_sum(lane < warps ? sums[lane] : 0);
    if (lane < warps) sums[lane] = total;
  }
  __syncthreads();
  if (warp > 0) v += sums[warp - 1];
  __syncthreads();
  return v;
}

// ---- Stage 1: preprocessing ---------------------------------------------------

// One thread per word of level 0 of one image: four pixels of grayscale. Bytes
// past the row's end are 0.
__global__ void gray_kernel(uint32_t n, const uint8_t* rgb, Segment s, uint8_t* gray) {
  const auto i = item_index();
  if (i >= n) return;
  const auto words = s.stride / 4;
  const auto y = i / words, x0 = i % words * 4;
  auto word = uint32_t{0};
  for (auto j = uint32_t{0}; j < 4 && x0 + j < s.width; ++j) {
    const auto* px = &rgb[((uint64_t)y * s.width + x0 + j) * kChannels];
    const auto luma = kGrayR * px[0] + kGrayG * px[1] + kGrayB * px[2];
    word |= ((luma + (uint32_t{1} << (kGrayShift - 1))) >> kGrayShift) << (8 * j);
  }
  ((uint32_t*)(gray + s.gray))[i] = word;
}

// One thread per word of one level, from the level above.
__global__ void downscale_kernel(uint32_t n, Segment src, Segment dst, Params p, uint8_t* gray) {
  const auto i = item_index();
  if (i >= n) return;
  const auto words = dst.stride / 4;
  const auto y = i / words, x0 = i % words * 4;
  const auto sy = y / kPyramidOut * kPyramidIn + y % kPyramidOut;
  const auto wy0 = p.pyramid_weights[y % kPyramidOut][0], wy1 = p.pyramid_weights[y % kPyramidOut][1];
  const auto* row0 = gray + src.gray + (uint64_t)sy * src.stride;
  const auto* row1 = row0 + src.stride;
  auto word = uint32_t{0};
  for (auto j = uint32_t{0}; j < 4 && x0 + j < dst.width; ++j) {
    const auto x = x0 + j;
    const auto sx = x / kPyramidOut * kPyramidIn + x % kPyramidOut;
    const auto wx0 = p.pyramid_weights[x % kPyramidOut][0], wx1 = p.pyramid_weights[x % kPyramidOut][1];
    const auto top = wx0 * row0[sx] + wx1 * row0[sx + 1];
    const auto bottom = wx0 * row1[sx] + wx1 * row1[sx + 1];
    word |= ((wy0 * top + wy1 * bottom + (uint32_t{1} << (kPyramidShift - 1))) >> kPyramidShift) << (8 * j);
  }
  ((uint32_t*)(gray + dst.gray))[i] = word;
}

// ---- Stage 2: keypoint detection --------------------------------------------------

// The 7 rows around 32 pixels of a row, starting at x0: word j of row r holds
// pixels x0 - 4 + 4j to x0 - 1 + 4j of row y - 3 + r.
constexpr auto kWindowWords = uint32_t{10};
using Window = uint32_t[7][kWindowWords];
static_assert([] {
  for (const auto& p : kFastCircle)
    if (p[0] < -3 || p[0] > 3 || p[1] < -3 || p[1] > 3) return false;
  return true;
}(), "the circle fits the window");

// Host constants read in device code: allowed when the call is a constant
// expression, which template arguments are.
__host__ __device__ constexpr auto circle_dx(int32_t k) -> int32_t { return kFastCircle[k][0]; }
__host__ __device__ constexpr auto circle_dy(int32_t k) -> int32_t { return kFastCircle[k][1]; }

template <int32_t Row, int32_t Byte>
__device__ inline auto window_pixel(const Window& w) -> int32_t {
  return (int32_t)((w[Row][Byte / 4] >> (Byte % 4 * 8)) & 0xff);
}

// Pixel P of the 32: bit P of brighter[k] (darker[k]) is whether circle point
// k is brighter (darker) than the center by more than the threshold.
template <int32_t P, int32_t... K>
__device__ inline auto test_pixel(const Window& w, uint32_t (&brighter)[16], uint32_t (&darker)[16],
                                  std::integer_sequence<int32_t, K...>) -> void {
  const auto c = window_pixel<3, 4 + P>(w);
  ((brighter[K] |= (uint32_t)(window_pixel<3 + circle_dy(K), 4 + P + circle_dx(K)>(w) > c + kFastThreshold) << P),
   ...);
  ((darker[K] |= (uint32_t)(window_pixel<3 + circle_dy(K), 4 + P + circle_dx(K)>(w) < c - kFastThreshold) << P),
   ...);
}

template <int32_t... P>
__device__ inline auto test_pixels(const Window& w, uint32_t (&brighter)[16], uint32_t (&darker)[16],
                                   std::integer_sequence<int32_t, P...>) -> void {
  (test_pixel<P>(w, brighter, darker, std::make_integer_sequence<int32_t, 16>{}), ...);
}

// Bit p: whether pixel p has kFastArc contiguous circle points, wrapping
// around, set in `points` (point k's bits in points[k]). Runs are doubled up to
// the largest power of two in kFastArc and joined.
__device__ inline auto arcs(const uint32_t (&points)[16]) -> uint32_t {
  uint32_t run[16], arc[16];  // run[k]: points k to k + len - 1; arc[k]: k to k + have - 1
#pragma unroll
  for (auto k = 0; k < 16; ++k) {
    run[k] = points[k];
    arc[k] = kFullMask;
  }
  auto have = int32_t{0};
#pragma unroll
  for (auto bit = int32_t{0}; bit < 5; ++bit) {
    const auto len = int32_t{1} << bit;
    if (len > kFastArc) break;
    if (kFastArc & len) {
#pragma unroll
      for (auto k = 0; k < 16; ++k) arc[k] &= run[(k + have) % 16];
      have += len;
    }
    uint32_t longer[16];
#pragma unroll
    for (auto k = 0; k < 16; ++k) longer[k] = run[k] & run[(k + len) % 16];
#pragma unroll
    for (auto k = 0; k < 16; ++k) run[k] = longer[k];
  }
  auto any = uint32_t{0};
#pragma unroll
  for (auto k = 0; k < 16; ++k) any |= arc[k];
  return any;
}

// One thread per mask word of one image: V0's FAST test of 32 pixels of a
// detection-area row, one bit each. Lists the tile the word is in if any passes.
__global__ void fast_kernel(uint32_t n, Frame frame, uint32_t image, const uint8_t* gray, uint32_t* mask,
                            uint32_t* claimed, uint32_t* tiles, State* state) {
  const auto i = item_index();
  if (i >= n) return;
  auto s = image * kLevels;
  while (s + 1 < (image + 1) * kLevels && i >= frame.seg[s + 1].fast0) ++s;
  const auto sg = frame.seg[s];
  const auto local = i - sg.fast0;
  const auto row = local / sg.words, word = local % sg.words;
  const auto y = kArea + row, x0 = kArea + 32 * word;

  Window w;
  const auto* first = (const uint32_t*)(gray + sg.gray + (uint64_t)(y - 3) * sg.stride) + (x0 - 4) / 4;
#pragma unroll
  for (auto r = 0; r < 7; ++r)
#pragma unroll
    for (auto j = 0; j < (int32_t)kWindowWords; ++j) w[r][j] = __ldg(first + r * (sg.stride / 4) + j);

  uint32_t brighter[16] = {}, darker[16] = {};
  test_pixels(w, brighter, darker, std::make_integer_sequence<int32_t, 32>{});
  auto corners = arcs(brighter) | arcs(darker);
  const auto left = sg.width - 2 * kArea - 32 * word;  // pixels of this word inside the area
  if (left < 32) corners &= (uint32_t{1} << left) - 1;
  mask[sg.mask + local] = corners;
  if (corners == 0) return;

  const auto tile = sg.tile0 + row / kTile * sg.words + word;
  const auto bit = uint32_t{1} << (tile % 32);
  if ((claimed[tile / 32] & bit) == 0 && (atomicOr(&claimed[tile / 32], bit) & bit) == 0) {
    const auto list = image == 0 ? 0 : frame.tiles[0];
    tiles[list + atomicAdd(&state->listed[image], 1u)] = tile;
  }
}

// A key that orders positive scores as they compare: the score's bit length
// (6 bits), then the 55 bits below its leading 1. Its first kDigit0Bits bits
// split each power of two into 64 bins.
__device__ auto score_key(int64_t score) -> uint64_t {
  const auto s = (uint64_t)score;
  const auto len = (uint32_t)(64 - __clzll((long long)s));
  return (uint64_t)len << 55 | (s ^ uint64_t{1} << (len - 1)) << (56 - len);
}

constexpr auto kDetectThreads = uint32_t{256};
constexpr auto kDetectBlocksPerSm = uint32_t{4};  // 16 KB of shared memory each
constexpr auto kQuads = kPixSide / 4;              // pixel words per row, and gradients per row / 4
constexpr auto kGradStride = 4 * kQuads;           // gradients per row, padded
constexpr auto kRegionArea = kRegion * kRegion;
constexpr auto kPerThread = (kRegionArea + kDetectThreads - 1) / kDetectThreads;  // corners, at most
constexpr auto kNoCorner = uint32_t{0xffff};
constexpr auto kPixWords = (kPixSide * kQuads + kDetectThreads - 1) / kDetectThreads;  // per thread
constexpr auto kWindow = (uint32_t)(2 * kNmsRadius + 1);
static_assert(kRegionArea < kNoCorner && kWindow * kWindow <= 3 * 32);

struct ScoresLow {
  uint32_t lo[kRegionArea];             // bits 0 to 31 of the positive Harris scores
  uint16_t survivors[kTile * kTile];    // tile corners that beat their 8 nearest
};

// A tile's working memory. The pixels are only needed until the gradients are
// made, and the gradients until the scores are, so the scores take their place.
struct alignas(16) DetectShared {
  union {
    uint32_t pix[kPixSide][kQuads];  // from (ox - kPixMargin, oy - kPixMargin)
    int32_t score_hi[kRegionArea];   // bits 32 and up
  };
  union {
    int32_t grad[kGradSide * kGradStride];  // (ix << 16) | (iy & 0xffff)
    ScoresLow scores;
  };
  uint64_t corner_rows[kRegion];   // bit x of row y: a corner at region (x, y)
  uint32_t positive[kRegion][2];   // the same, for positive scores: bits 0-31, 32-63
  uint32_t row_start[kRegion + 1]; // corners in the rows before
  uint32_t n_survivors;
};
static_assert(sizeof(DetectShared) * kDetectBlocksPerSm <= 64 * 1024);

// Position of the k-th set bit (from 0) of `bits`, which has more than k.
__device__ auto select_bit(uint64_t bits, uint32_t k) -> uint32_t {
  auto base = uint32_t{0};
  auto w = (uint32_t)bits;
  if (const auto n = (uint32_t)__popc(w); k >= n) {
    k -= n;
    w = (uint32_t)(bits >> 32);
    base = 32;
  }
  for (auto half = uint32_t{16}; half > 0; half /= 2) {
    const auto n = (uint32_t)__popc(w & ((1u << half) - 1));
    if (k >= n) {
      k -= n;
      w >>= half;
      base += half;
    }
  }
  return base;
}

// Persistent blocks over the tiles one image listed. For each tile: the Harris
// score of every FAST corner of its region (the tile and kRing pixels around
// it), then V0's non-maximum suppression for the tile's own corners. The local
// maxima are appended to their level's candidates. Every phase spreads its work
// over the whole block: the corners are found by their rank, row by row, and a
// warp checks a corner's whole window at once. The next tile's pixels are read
// while this one's corners are suppressed.
__global__ void __launch_bounds__(kDetectThreads, kDetectBlocksPerSm)
    detect_kernel(Frame frame, uint32_t image, const uint8_t* gray, const uint32_t* mask, const uint32_t* tiles,
                  State* state, uint32_t* cand_raster, int64_t* cand_score) {
  __shared__ DetectShared sh;
  const auto t = threadIdx.x, lane = t % 32, warp = t / 32;
  const auto list = image == 0 ? 0 : frame.tiles[0];
  const auto count = state->listed[image];

  // Where a tile is: its segment, and its column and row of tiles there.
  auto s = uint32_t{0}, tx = uint32_t{0}, ty = uint32_t{0};
  const auto locate = [&](uint32_t tile) {
    s = image * kLevels;
    while (s + 1 < (image + 1) * kLevels && tile >= frame.seg[s + 1].tile0) ++s;
    tx = (tile - frame.seg[s].tile0) % frame.seg[s].words;
    ty = (tile - frame.seg[s].tile0) / frame.seg[s].words;
  };
  // Its pixels and the mask words of its corners, read into registers ahead of
  // their use.
  uint32_t pix[kPixWords], words[3];
  const auto fetch = [&] {
    const auto sg = frame.seg[s];
    const auto ox = kArea + kTile * tx, oy = kArea + kTile * ty;
#pragma unroll
    for (auto i = uint32_t{0}; i < kPixWords; ++i) {
      const auto k = t + i * kDetectThreads, r = k / kQuads, j = k % kQuads;
      const auto y = oy - kPixMargin + r, x = ox - kPixMargin + 4 * j;
      pix[i] = k < kPixSide * kQuads && y < sg.height && x < sg.stride
                   ? *(const uint32_t*)(gray + sg.gray + (uint64_t)y * sg.stride + x)
                   : 0;
    }
    // Region row r is area row kTile * ty - kRing + r; bit x is area column
    // kTile * tx - kRing + x.
    words[0] = words[1] = words[2] = 0;
    const auto ay = (int32_t)(kTile * ty) - (int32_t)kRing + (int32_t)t;
    if (t < kRegion && ay >= 0 && ay < (int32_t)sg.rows) {
      const auto* row = &mask[sg.mask + (uint64_t)ay * sg.words];
      if (tx > 0) words[0] = row[tx - 1];
      words[1] = row[tx];
      if (tx + 1 < sg.words) words[2] = row[tx + 1];
    }
  };
  // A local maximum waiting for its slot (first lane of each warp), so that
  // the atomic's round trip overlaps later work.
  auto pending = false;
  auto pending_slot = uint32_t{0}, pending_segment = uint32_t{0}, pending_raster = uint32_t{0};
  auto pending_score = int64_t{0};
  const auto flush = [&] {
    if (pending && pending_slot < frame.seg[pending_segment].cap) {
      const auto i = frame.seg[pending_segment].cand + pending_slot;
      cand_raster[i] = pending_raster;
      cand_score[i] = pending_score;
    }
    pending = false;
  };

  auto at = blockIdx.x;
  if (at < count) {
    locate(tiles[list + at]);
    fetch();
  }
  auto following = at + gridDim.x < count ? tiles[list + at + gridDim.x] : 0u;
  for (; at < count; at += gridDim.x) {
    const auto here = s;
    const auto ox = kArea + kTile * tx, oy = kArea + kTile * ty;  // the tile's first pixel
#pragma unroll
    for (auto i = uint32_t{0}; i < kPixWords; ++i)
      if (const auto k = t + i * kDetectThreads; k < kPixSide * kQuads) sh.pix[k / kQuads][k % kQuads] = pix[i];
    if (t < kRegion) {
      const auto bits = (uint64_t)(words[0] >> (32 - kRing)) | (uint64_t)words[1] << kRing |
                        (uint64_t)words[2] << (32 + kRing);
      sh.corner_rows[t] = bits & ((uint64_t{1} << kRegion) - 1);
      sh.positive[t][0] = 0;
      sh.positive[t][1] = 0;
    }
    if (t == 0) sh.n_survivors = 0;
    __syncthreads();

    // The first warp ranks the corners by row; everyone makes V0's Sobel
    // gradients, four at a time: gradient (gx, gy) is at pixel (gx + 1, gy + 1).
    if (t < 32) {
      constexpr auto kExtra = kRegion - 32;
      const auto c0 = (uint32_t)__popcll(sh.corner_rows[lane]);
      const auto c1 = lane < kExtra ? (uint32_t)__popcll(sh.corner_rows[32 + lane]) : 0u;
      const auto i0 = warp_inclusive_sum(c0);
      const auto i1 = warp_inclusive_sum(c1) + __shfl_sync(kFullMask, i0, 31);
      sh.row_start[lane] = i0 - c0;
      if (lane < kExtra) sh.row_start[32 + lane] = i1 - c1;
      if (lane == 31) sh.row_start[kRegion] = i1;
    }
    for (auto k = t; k < kGradSide * kQuads; k += blockDim.x) {
      const auto gy = k / kQuads, q = k % kQuads;
      uint64_t rows[3];
#pragma unroll
      for (auto r = 0; r < 3; ++r)
        rows[r] = sh.pix[gy + r][q] | (uint64_t)(q + 1 < kQuads ? sh.pix[gy + r][q + 1] : 0u) << 32;
      const auto p = [&](int32_t r, int32_t x) { return (int32_t)((rows[r] >> (8 * x)) & 0xff); };
      int32_t g[4];
#pragma unroll
      for (auto i = 0; i < 4; ++i) {
        const auto ix = (p(0, i + 2) + 2 * p(1, i + 2) + p(2, i + 2)) - (p(0, i) + 2 * p(1, i) + p(2, i));
        const auto iy = (p(2, i) + 2 * p(2, i + 1) + p(2, i + 2)) - (p(0, i) + 2 * p(0, i + 1) + p(0, i + 2));
        g[i] = ix << 16 | (iy & 0xffff);
      }
      *(int4*)&sh.grad[gy * kGradStride + 4 * q] = int4{g[0], g[1], g[2], g[3]};
    }
    __syncthreads();

    // V0's Harris score of each corner. The sums fit in 32 bits: 49 * 1020^2 < 2^31.
    const auto n_corners = sh.row_start[kRegion];
    uint32_t lo[kPerThread], pos[kPerThread];
#pragma unroll
    for (auto j = uint32_t{0}; j < kPerThread; ++j) {
      pos[j] = kNoCorner;
      lo[j] = 0;
      const auto c = t + j * kDetectThreads;
      if (c >= n_corners) continue;
      auto ry = uint32_t{0};
      for (auto step = uint32_t{32}; step > 0; step /= 2)
        if (ry + step < kRegion && sh.row_start[ry + step] <= c) ry += step;
      const auto rx = select_bit(sh.corner_rows[ry], c - sh.row_start[ry]);
      auto a = int32_t{0}, b = int32_t{0}, ab = int32_t{0};
      for (auto dy = uint32_t{0}; dy <= 2 * kHarrisRadius; ++dy) {
        const auto* gr = &sh.grad[(ry + dy) * kGradStride + rx];
#pragma unroll
        for (auto dx = 0; dx <= 2 * kHarrisRadius; ++dx) {
          const auto ix = gr[dx] >> 16, iy = (int32_t)(int16_t)(gr[dx] & 0xffff);
          a += ix * ix;
          b += iy * iy;
          ab += ix * iy;
        }
      }
      const auto sc = kHarrisKInv * ((int64_t)a * b - (int64_t)ab * ab) - (int64_t)(a + b) * (a + b);
      if (sc > 0) {
        pos[j] = ry * kRegion + rx;
        lo[j] = (uint32_t)sc;
        sh.score_hi[pos[j]] = (int32_t)(sc >> 32);  // the pixels are no longer needed
        atomicOr(&sh.positive[ry][rx / 32], 1u << (rx % 32));
      }
    }
    __syncthreads();
#pragma unroll
    for (auto j = uint32_t{0}; j < kPerThread; ++j)
      if (pos[j] != kNoCorner) sh.scores.lo[pos[j]] = lo[j];  // nor are the gradients
    if (at + gridDim.x < count) {
      locate(following);
      fetch();
      following = at + 2 * gridDim.x < count ? tiles[list + at + 2 * gridDim.x] : 0u;
    }
    __syncthreads();

    // V0's suppression: a positive score survives if it beats every positive
    // score within kNmsRadius, strictly those before it in raster order. Other
    // pixels have lower scores, so they never matter. Most corners lose to one
    // of their 8 nearest.
    const auto score_at = [&](uint32_t p) { return (int64_t)sh.score_hi[p] << 32 | sh.scores.lo[p]; };
    const auto beaten = [&](uint32_t x, uint32_t y, int32_t dx, int32_t dy, int64_t own) {
      const auto u = x + dx, v = y + dy;
      if ((sh.positive[v][u / 32] >> (u % 32) & 1) == 0) return false;
      const auto other = score_at(v * kRegion + u);
      return dy < 0 || (dy == 0 && dx < 0) ? other >= own : other > own;
    };
#pragma unroll
    for (auto j = uint32_t{0}; j < kPerThread; ++j) {
      const auto rx = pos[j] % kRegion, ry = pos[j] / kRegion;
      if (pos[j] == kNoCorner || rx < kRing || ry < kRing || rx >= kRing + kTile || ry >= kRing + kTile) continue;
      const auto own = (int64_t)sh.score_hi[pos[j]] << 32 | lo[j];
      auto lost = false;
#pragma unroll
      for (auto dy = -1; dy <= 1; ++dy)
#pragma unroll
        for (auto dx = -1; dx <= 1; ++dx)
          if (dx != 0 || dy != 0) lost |= beaten(rx, ry, dx, dy, own);
      if (!lost) sh.scores.survivors[atomicAdd(&sh.n_survivors, 1u)] = (uint16_t)pos[j];
    }
    __syncthreads();

    // A warp per survivor, a lane per position of the rest of its window.
    const auto n_survivors = sh.n_survivors;
    for (auto i = warp; i < n_survivors; i += kDetectThreads / 32) {
      const auto p = (uint32_t)sh.scores.survivors[i];
      const auto rx = p % kRegion, ry = p / kRegion;
      const auto own = score_at(p);
      auto lost = false;
#pragma unroll
      for (auto k = lane; k < 3 * 32; k += 32) {
        const auto dx = (int32_t)(k % kWindow) - kNmsRadius, dy = (int32_t)(k / kWindow) - kNmsRadius;
        if (k < kWindow * kWindow && (dx < -1 || dx > 1 || dy < -1 || dy > 1)) lost |= beaten(rx, ry, dx, dy, own);
      }
      if (__any_sync(kFullMask, lost) || lane != 0) continue;
      flush();
      pending = true;
      pending_segment = here;
      pending_raster = (oy - kRing + ry) * frame.seg[here].width + (ox - kRing + rx);
      pending_score = own;
      pending_slot = atomicAdd(&state->found[here], 1u);
      atomicAdd(&state->hist[here][score_key(own) >> (kKeyBits - kDigit0Bits)], 1u);
    }
    __syncthreads();  // before the next tile reuses shared memory
  }
  flush();
}

// The candidates whose key starts with `key`'s key_bits bits and, once those
// are all of it, whose complemented raster index starts with `rank`'s
// rank_bits bits: the bucket the k-th strongest candidate is in. Values are
// right-aligned.
struct Prefix {
  uint64_t key = 0;
  uint32_t key_bits = 0;
  uint32_t rank = 0;
  uint32_t rank_bits = 0;

  // 1 above the bucket, 0 in it, -1 below.
  __device__ auto place(uint64_t k, uint32_t raster) const -> int32_t {
    const auto kk = key_bits == 0 ? 0 : k >> (kKeyBits - key_bits);
    if (kk != key) return kk > key ? 1 : -1;
    if (rank_bits == 0) return 0;
    const auto rr = ~raster >> (32 - rank_bits);
    if (rr != rank) return rr > rank ? 1 : -1;
    return 0;
  }
  __device__ auto complete() const -> bool { return key_bits == kKeyBits && rank_bits == 32; }
  // The next digit's width, at most 8 bits.
  __device__ auto width() const -> uint32_t {
    return key_bits < kKeyBits ? std::min(8u, kKeyBits - key_bits) : std::min(8u, 32 - rank_bits);
  }
  __device__ auto digit(uint64_t k, uint32_t raster, uint32_t w) const -> uint32_t {
    if (key_bits < kKeyBits) return (uint32_t)(k >> (kKeyBits - key_bits - w)) & ((1u << w) - 1);
    return (~raster >> (32 - rank_bits - w)) & ((1u << w) - 1);
  }
  __device__ auto extend(uint32_t d, uint32_t w) -> void {
    if (key_bits < kKeyBits) {
      key = key << w | d;
      key_bits += w;
    } else {
      rank = rank << w | d;
      rank_bits += w;
    }
  }
};

struct Pick {
  uint32_t digit;
  uint32_t above;  // items in the digits above it
  uint32_t count;  // items in it
};

constexpr auto kSelectThreads = uint32_t{1024};
constexpr auto kHeld = uint32_t{1024};      // bucket items ranked in shared memory
constexpr auto kSortSize = uint32_t{2048};  // sorted in shared memory
static_assert(kSortSize >= kMaxKeypoints && kSortSize == 2 * kSelectThreads);

// Thread t < 256 holds the count of digit 255 - t. Finds the digit at which
// the running count from the top reaches need.
__device__ auto pick(uint32_t count, uint32_t need, uint32_t* sums, Pick& out) -> void {
  const auto t = threadIdx.x;
  const auto incl = block_inclusive_sum(t < 256 ? count : 0, sums);
  if (t < 256 && incl - count < need && need <= incl) out = Pick{.digit = 255 - t, .above = incl - count, .count = count};
  __syncthreads();
}

// Whether candidate (sa, ra) comes before (sb, rb): V0's order.
__device__ auto stronger(int64_t sa, uint32_t ra, int64_t sb, uint32_t rb) -> bool {
  return sa > sb || (sa == sb && ra < rb);
}

// One block per level of one image: V0's append_strongest with its carried
// budget. It keeps k candidates, those with the strongest keys (score, then
// raster order), at the level's place in the image's keypoints. A radix select
// finds the bucket of keys that holds the k-th: the first digit from the
// histogram detection made, 8-bit digits after it, until the bucket fits in
// shared memory; a rank inside the bucket finishes it. A level with more than
// kMaxCandidates candidates first keeps the first kMaxCandidates in raster
// order, as V0's bounded list does.
__global__ void __launch_bounds__(kSelectThreads)
    select_kernel(Frame frame, uint32_t image, Params p, State* state, const uint32_t* cand_raster,
                  const int64_t* cand_score, Keypoint* keypoints) {
  __shared__ int64_t kept_score[kSortSize];
  __shared__ uint32_t kept_raster[kSortSize];
  __shared__ int64_t held_score[kHeld];
  __shared__ uint32_t held_raster[kHeld];
  __shared__ uint32_t bins[256];
  __shared__ uint32_t sums[kSelectThreads / 32];
  __shared__ Pick picked;
  __shared__ uint32_t n_kept, n_held;

  const auto t = threadIdx.x, level = blockIdx.x, s = image * kLevels + level;
  const auto sg = frame.seg[s];
  auto budget = uint32_t{0}, off = uint32_t{0}, k = uint32_t{0}, total = uint32_t{0};
  for (auto l = uint32_t{0}; l < kLevels; ++l) {
    budget += p.level_keypoints[l];
    const auto take = std::min(budget, std::min(state->found[image * kLevels + l], (uint32_t)kMaxCandidates));
    if (l < level) off += take;
    if (l == level) k = take;
    budget -= take;
    total += take;
  }
  if (level == 0 && t == 0) state->keypoints[image] = total;
  if (k == 0) return;
  const auto found = std::min(state->found[s], sg.cap);
  const auto* raster = cand_raster + sg.cand;
  const auto* score = cand_score + sg.cand;

  // V0's list holds the first kMaxCandidates in raster order: the last one's
  // raster index, by the digits of ~raster from the top.
  auto last = kNone;
  if (found > kMaxCandidates) {
    auto prefix = uint32_t{0}, need = kMaxCandidates;
    for (auto shift = int32_t{24}; shift >= 0; shift -= 8) {
      if (t < 256) bins[t] = 0;
      __syncthreads();
      for (auto i = t; i < found; i += blockDim.x) {
        const auto r = ~raster[i];
        if (shift == 24 || r >> (shift + 8) == prefix) atomicAdd(&bins[(r >> shift) & 0xff], 1u);
      }
      __syncthreads();
      pick(t < 256 ? bins[255 - t] : 0, need, sums, picked);
      prefix = prefix << 8 | picked.digit;
      need -= picked.above;
      __syncthreads();
    }
    last = ~prefix;
  }

  // The bucket of the k-th strongest key, narrowed until it fits in held.
  const auto keep_all = found <= kMaxCandidates && k == found;
  auto prefix = Prefix{};
  auto need = k;
  if (!keep_all) {
    auto bucket = found;
    if (found <= kMaxCandidates) {
      // Thread t sums the 16 bins of group t from the top, then looks inside
      // the group the running count crosses.
      const auto* hist = state->hist[s];
      auto group = uint32_t{0};
      if (t < 256)
        for (auto j = uint32_t{0}; j < 16; ++j) group += hist[kDigit0Bins - 1 - 16 * t - j];
      const auto incl = block_inclusive_sum(group, sums);
      if (t < 256 && incl - group < need && need <= incl) {
        auto acc = incl - group;
        for (auto j = uint32_t{0}; j < 16; ++j) {
          const auto bin = kDigit0Bins - 1 - 16 * t - j;
          const auto c = hist[bin];
          if (acc + c >= need) {
            picked = Pick{.digit = bin, .above = acc, .count = c};
            break;
          }
          acc += c;
        }
      }
      __syncthreads();
      prefix.extend(picked.digit, kDigit0Bits);
      need -= picked.above;
      bucket = picked.count;
      __syncthreads();
    }
    while (bucket > kHeld && !prefix.complete()) {
      const auto w = prefix.width();
      if (t < 256) bins[t] = 0;
      __syncthreads();
      for (auto i = t; i < found; i += blockDim.x) {
        const auto r = raster[i];
        if (r > last) continue;
        const auto key = score_key(score[i]);
        if (prefix.place(key, r) == 0) atomicAdd(&bins[prefix.digit(key, r, w)], 1u);
      }
      __syncthreads();
      pick(t < 256 ? bins[255 - t] : 0, need, sums, picked);
      prefix.extend(picked.digit, w);
      need -= picked.above;
      bucket = picked.count;
      __syncthreads();
    }
  }

  // Keys above the bucket are kept; the bucket's go to shared memory, where
  // the `need` strongest of them are kept too.
  if (t == 0) {
    n_kept = 0;
    n_held = 0;
  }
  __syncthreads();
  for (auto i = t; i < found; i += blockDim.x) {
    const auto r = raster[i];
    if (r > last) continue;
    const auto sc = score[i];
    const auto place = keep_all ? 1 : prefix.place(score_key(sc), r);
    if (place > 0) {
      const auto at = atomicAdd(&n_kept, 1u);
      kept_score[at] = sc;
      kept_raster[at] = r;
    } else if (place == 0) {
      const auto at = atomicAdd(&n_held, 1u);
      held_score[at] = sc;
      held_raster[at] = r;
    }
  }
  __syncthreads();
  const auto nh = n_held;
  for (auto h = t; h < nh; h += blockDim.x) {
    auto rank = uint32_t{0};
    for (auto o = uint32_t{0}; o < nh; ++o) rank += stronger(held_score[o], held_raster[o], held_score[h], held_raster[h]);
    if (rank < need) {
      const auto at = atomicAdd(&n_kept, 1u);
      kept_score[at] = held_score[h];
      kept_raster[at] = held_raster[h];
    }
  }
  __syncthreads();

  // Bitonic sort of the k kept, padded with entries weaker than any.
  for (auto i = k + t; i < kSortSize; i += blockDim.x) {
    kept_score[i] = -1;
    kept_raster[i] = kNone;
  }
  __syncthreads();
  for (auto size = uint32_t{2}; size <= kSortSize; size *= 2) {
    for (auto stride = size / 2; stride > 0; stride /= 2) {
      const auto i = 2 * t - (t & (stride - 1)), j = i + stride;
      const auto j_first = stronger(kept_score[j], kept_raster[j], kept_score[i], kept_raster[i]);
      if (j_first == ((i & size) == 0)) {
        std::swap(kept_score[i], kept_score[j]);
        std::swap(kept_raster[i], kept_raster[j]);
      }
      __syncthreads();
    }
  }
  for (auto i = t; i < k; i += blockDim.x) {
    const auto r = kept_raster[i];
    keypoints[image * kMaxKeypoints + off + i] = Keypoint{
        .x = (int32_t)(r % sg.width), .y = (int32_t)(r / sg.width), .level = (int32_t)level, .score = kept_score[i]};
  }
}

// ---- Stage 3: description (ORB) ---------------------------------------------------

constexpr auto kDescribeThreads = uint32_t{256};
constexpr auto kReach = (uint32_t)(kPatchRadius + kBlurRadius);
constexpr auto kPatchSide = 2 * kReach + 1;            // gray pixels read
constexpr auto kOutSide = 2 * (uint32_t)kPatchRadius + 1;  // blurred pixels used
static_assert(kDescribeThreads == kDescriptorBits);

__device__ auto round_blur(uint32_t sum) -> uint32_t {
  return (sum + (uint32_t{1} << (kBlurShift - 1))) >> kBlurShift;
}

// One block per keypoint of one image: the patch around it, blurred as V0
// blurs the whole level (across, rounded, then down, rounded; no clamping this
// far from the edge), then the orientation bin of its intensity centroid and
// the 256 BRIEF tests of that bin's pattern.
__global__ void __launch_bounds__(kDescribeThreads)
    describe_kernel(Frame frame, uint32_t image, Params p, const uint8_t* gray, const State* state,
                    const Keypoint* keypoints, const int8_t* patterns, Descriptor* descriptors) {
  __shared__ uint8_t patch[kPatchSide][kPatchSide];
  __shared__ uint8_t across[kPatchSide][kOutSide];
  __shared__ uint8_t blurred[kOutSide][kOutSide];
  __shared__ int32_t sums[2][kDescribeThreads / 32];
  __shared__ int32_t bin;

  const auto i = blockIdx.x, t = threadIdx.x;
  if (i >= state->keypoints[image]) return;
  const auto kp = keypoints[image * kMaxKeypoints + i];
  const auto sg = frame.seg[image * kLevels + kp.level];
  const auto* origin = gray + sg.gray + (uint64_t)(kp.y - kReach) * sg.stride + (kp.x - kReach);
  for (auto k = t; k < kPatchSide * kPatchSide; k += blockDim.x)
    patch[k / kPatchSide][k % kPatchSide] = origin[(uint64_t)(k / kPatchSide) * sg.stride + k % kPatchSide];
  __syncthreads();
  for (auto k = t; k < kPatchSide * kOutSide; k += blockDim.x) {
    const auto r = k / kOutSide, c = k % kOutSide;
    auto sum = uint32_t{0};
#pragma unroll
    for (auto j = 0; j <= 2 * kBlurRadius; ++j) sum += p.blur_kernel[j] * patch[r][c + j];
    across[r][c] = (uint8_t)round_blur(sum);
  }
  __syncthreads();
  for (auto k = t; k < kOutSide * kOutSide; k += blockDim.x) {
    const auto r = k / kOutSide, c = k % kOutSide;
    auto sum = uint32_t{0};
#pragma unroll
    for (auto j = 0; j <= 2 * kBlurRadius; ++j) sum += p.blur_kernel[j] * across[r + j][c];
    blurred[r][c] = (uint8_t)round_blur(sum);
  }
  __syncthreads();

  // At most 709 pixels * 15 * 255, so the moments fit in 32 bits.
  auto m10 = int32_t{0}, m01 = int32_t{0};
  for (auto k = t; k < kOutSide * kOutSide; k += blockDim.x) {
    const auto dy = (int32_t)(k / kOutSide) - kPatchRadius, dx = (int32_t)(k % kOutSide) - kPatchRadius;
    if (dx * dx + dy * dy > kPatchRadius * kPatchRadius) continue;
    const auto v = (int32_t)blurred[k / kOutSide][k % kOutSide];
    m10 += dx * v;
    m01 += dy * v;
  }
  for (auto o = 16; o > 0; o /= 2) {
    m10 += __shfl_down_sync(kFullMask, m10, o);
    m01 += __shfl_down_sync(kFullMask, m01, o);
  }
  if (t % 32 == 0) {
    sums[0][t / 32] = m10;
    sums[1][t / 32] = m01;
  }
  __syncthreads();
  if (t == 0) {
    m10 = 0;
    m01 = 0;
    for (auto w = uint32_t{0}; w < kDescribeThreads / 32; ++w) {
      m10 += sums[0][w];
      m01 += sums[1][w];
    }
    const auto past = [&](int32_t k) {
      return (int64_t)p.angle_boundaries[k % kAngleBins][0] * m01 - (int64_t)p.angle_boundaries[k % kAngleBins][1] * m10 >=
             0;
    };
    bin = 0;  // a flat patch has no direction
    for (auto k = int32_t{0}; k < kAngleBins; ++k) {
      if (past(k) && !past(k + 1)) {
        bin = k;
        break;
      }
    }
  }
  __syncthreads();

  const auto* test = &patterns[((uint64_t)bin * kDescriptorBits + t) * 4];
  const auto r = kPatchRadius;
  const auto set = blurred[r + test[1]][r + test[0]] < blurred[r + test[3]][r + test[2]];
  const auto word = __ballot_sync(kFullMask, set);
  if (t % 32 == 0) descriptors[image * kMaxKeypoints + i].bits[t / 32] = word;
}

// ---- Stage 4: matching --------------------------------------------------------------

// Each image's descriptors are compared with the other's in kNearestSplits
// parts, in blocks of kNearestThreads queries; the match kernel merges the parts.
constexpr auto kNearestThreads = uint32_t{128};
constexpr auto kNearestGroups = (kMaxKeypoints + kNearestThreads - 1) / kNearestThreads;
constexpr auto kNearestSplits = uint32_t{8};
constexpr auto kSplitSize = (kMaxKeypoints + kNearestSplits - 1) / kNearestSplits;

// V0's nearest_neighbors of each descriptor of one image, among one part of
// the other image's descriptors.
__global__ void __launch_bounds__(kNearestThreads)
    nearest_kernel(const State* state, const Descriptor* descriptors, Nearest* partial) {
  __shared__ Descriptor others[kNearestThreads];
  const auto side = blockIdx.x / (kNearestGroups * kNearestSplits);
  const auto group = blockIdx.x / kNearestSplits % kNearestGroups, split = blockIdx.x % kNearestSplits;
  const auto len = state->keypoints[side], len_other = state->keypoints[1 - side];
  const auto q = group * kNearestThreads + threadIdx.x;
  if (group * kNearestThreads >= len) return;
  const auto query = q < len ? descriptors[side * kMaxKeypoints + q] : Descriptor{};
  auto n = Nearest{.index = kNone, .best = kNone, .second = kNone};
  const auto begin = split * kSplitSize, end = std::min(begin + kSplitSize, len_other);
  for (auto start = begin; start < end; start += kNearestThreads) {
    __syncthreads();
    if (start + threadIdx.x < end) others[threadIdx.x] = descriptors[(1 - side) * kMaxKeypoints + start + threadIdx.x];
    __syncthreads();
    const auto count = std::min((uint32_t)kNearestThreads, end - start);
    for (auto o = uint32_t{0}; o < count; ++o) {
      auto d = uint32_t{0};
#pragma unroll
      for (auto w = 0; w < kDescriptorWords; ++w) d += __popc(query.bits[w] ^ others[o].bits[w]);
      if (d < n.best) {
        n = Nearest{.index = start + o, .best = d, .second = n.best};
      } else if (d < n.second) {
        n.second = d;
      }
    }
  }
  if (q < len) partial[((uint64_t)side * kMaxKeypoints + q) * kNearestSplits + split] = n;
}

// The parts' results as one search over all of them in order.
__device__ auto merged(const Nearest* parts) -> Nearest {
  auto m = parts[0];
  for (auto s = uint32_t{1}; s < kNearestSplits; ++s) {
    const auto& x = parts[s];
    if (x.best < m.best) {
      m = Nearest{.index = x.index, .best = x.best, .second = std::min(m.best, x.second)};
    } else {
      m.second = std::min(m.second, x.best);
    }
  }
  return m;
}

// uniform_below: floor(r n / 2^64).
__device__ auto below(uint64_t r, uint32_t n) -> uint32_t { return (uint32_t)__umul64hi(r, n); }

// The draws from position j of the stream that make a sample (4 distinct
// indices below n, a repeat drawn again), as draw_samples makes one. Writes the
// sample if `out` isn't null. 0 if that takes more than `limit` draws or more
// than the stream has.
__device__ auto sample_length(const uint64_t* stream, uint32_t j, uint32_t n, uint32_t limit, Sample* out) -> uint32_t {
  auto s = Sample{};
  auto have = uint32_t{0};
  for (auto at = j; at < kStream && at - j < limit; ++at) {
    const auto v = below(stream[at], n);
    auto repeat = false;
    for (auto i = uint32_t{0}; i < have; ++i) repeat |= s[i] == v;
    if (repeat) continue;
    s[have++] = v;
    if (have == 4) {
      if (out) *out = s;
      return at - j + 1;
    }
  }
  return 0;
}

constexpr auto kMatchThreads = uint32_t{1024};
constexpr auto kMatchesPerThread = (kMaxKeypoints + kMatchThreads - 1) / kMatchThreads;

constexpr auto kChunk = uint32_t{8192};  // stream positions measured at once
constexpr auto kChunkPerThread = kChunk / kMatchThreads;
static_assert(kChunk % kMatchThreads == 0 && kChunk < 0xffff);

// One block: V0's match tests on A's nearest neighbors, the correspondences in
// A's order, then RANSAC's samples, as draw_samples draws them from the
// generator's outputs. Each position of a chunk of the stream gets the length
// of a sample started there, so the position of the next; pointer doubling
// then finds the samples that follow from the chunk's first, all at once.
__global__ void __launch_bounds__(kMatchThreads)
    match_kernel(Params p, const State* state, const Keypoint* keypoints, const Nearest* partial,
                 const uint64_t* stream, Result* result, Sample* samples) {
  __shared__ uint32_t back[kMaxKeypoints];  // B's nearest in A; then the samples' starts
  __shared__ uint8_t length[kChunk];        // from position head on
  __shared__ uint16_t next[kChunk + 1];     // position kChunk stands for any beyond the chunk
  __shared__ uint8_t sampled[kChunk + 1];   // a sample starts there
  __shared__ uint32_t sums[kMatchThreads / 32];
  __shared__ uint32_t n_matches, status, head, placed, last;

  const auto t = threadIdx.x;
  const auto len_a = state->keypoints[0], len_b = state->keypoints[1];
  for (auto i = t; i < len_b; i += blockDim.x) back[i] = merged(&partial[(kMaxKeypoints + i) * kNearestSplits]).index;
  __syncthreads();

  auto flags = uint32_t{0}, count = uint32_t{0};
  Nearest found[kMatchesPerThread];
  for (auto q = uint32_t{0}; q < kMatchesPerThread; ++q) {
    const auto i = t * kMatchesPerThread + q;
    if (i >= len_a) continue;
    const auto n = merged(&partial[(uint64_t)i * kNearestSplits]);
    found[q] = n;
    // With fewer than two candidates, second stays kNone and the ratio test
    // passes, as in V0.
    const auto unambiguous = (uint64_t)n.best * kRatioDen < (uint64_t)n.second * kRatioNum;
    if (n.best <= kMaxMatchDistance && unambiguous && back[n.index] == i) {
      flags |= 1u << q;
      ++count;
    }
  }
  const auto incl = block_inclusive_sum(count, sums);
  auto pos = incl - count;
  for (auto q = uint32_t{0}; q < kMatchesPerThread; ++q) {
    if ((flags >> q & 1) == 0) continue;
    const auto& ka = keypoints[t * kMatchesPerThread + q];
    const auto& kb = keypoints[kMaxKeypoints + found[q].index];
    result->cs.data[pos++] = Correspondence{.a = base_position(ka, p.level_scale[ka.level]),
                                            .b = base_position(kb, p.level_scale[kb.level])};
  }
  if (t == blockDim.x - 1) {
    n_matches = incl;
    result->cs.len = incl;
  }
  __syncthreads();
  const auto n = n_matches;
  if (n < kMinInliers) {  // no hypothesis can have enough inliers
    if (t == 0) result->status = kTooFewMatches;
    return;
  }

  auto* starts = (uint16_t*)back;
  if (t == 0) {
    head = 0;
    placed = 0;
    status = kSampled;
  }
  __syncthreads();
  while (true) {
    const auto base = head, have = placed;
    for (auto j = t; j < kChunk; j += blockDim.x) {
      const auto d = base + j < kStream ? sample_length(stream, base + j, n, 255, nullptr) : 0u;
      length[j] = (uint8_t)d;
      next[j] = (uint16_t)(d != 0 && j + d < kChunk ? j + d : kChunk);
      sampled[j] = j == 0;
    }
    if (t == 0) {
      next[kChunk] = kChunk;
      sampled[kChunk] = 0;
    }
    __syncthreads();
    // After round r, next[j] is 2^(r+1) samples after j and the chunk's first
    // 2^(r+1) samples are marked. A sample takes at least 4 draws.
    for (auto r = uint32_t{0}; (1u << r) < kChunk / 4; ++r) {
      uint16_t jump[kChunkPerThread];
#pragma unroll
      for (auto q = uint32_t{0}; q < kChunkPerThread; ++q) {
        const auto j = t + q * kMatchThreads, to = (uint32_t)next[j];
        if (sampled[j]) sampled[to] = 1;
        jump[q] = next[to];
      }
      __syncthreads();
#pragma unroll
      for (auto q = uint32_t{0}; q < kChunkPerThread; ++q) next[t + q * kMatchThreads] = jump[q];
      __syncthreads();
    }
    auto count = uint32_t{0};
#pragma unroll
    for (auto q = uint32_t{0}; q < kChunkPerThread; ++q) count += sampled[kChunkPerThread * t + q];
    const auto incl = block_inclusive_sum(count, sums);
    const auto total = sums[kMatchThreads / 32 - 1];
    auto rank = have + incl - count;
    for (auto q = uint32_t{0}; q < kChunkPerThread; ++q) {
      const auto j = kChunkPerThread * t + q;
      if (!sampled[j]) continue;
      if (rank < kRansacIterations) starts[rank] = (uint16_t)(base + j);
      if (rank == have + total - 1) last = j;
      ++rank;
    }
    __syncthreads();
    if (t == 0) {
      if (have + total >= kRansacIterations) {
        placed = kRansacIterations;
      } else {
        // The chunk's last sample: the next starts beyond the chunk, or it is
        // longer than 255 draws, or the stream ends.
        const auto at = base + last;
        auto d = (uint32_t)length[last];
        if (d == 0 && at < kStream) d = sample_length(stream, at, n, kStream, nullptr);
        if (d == 0) status = kStreamTooShort;
        head = at + d;
        placed = have + total;
      }
      if (status != kSampled || placed == kRansacIterations) result->status = status;
    }
    __syncthreads();
    if (status != kSampled || placed == kRansacIterations) break;
  }
  if (status != kSampled) return;
  for (auto i = t; i < kRansacIterations; i += blockDim.x) sample_length(stream, starts[i], n, kStream, &samples[i]);
}

// ---- Stage 5: homography (RANSAC) -------------------------------------------------

constexpr auto kRansacThreads = uint32_t{256};
constexpr auto kHypothesesPerBlock = uint32_t{64};
constexpr auto kRansacBlocks = (kRansacIterations + kHypothesesPerBlock - 1) / kHypothesesPerBlock;

// Blocks of kHypothesesPerBlock hypotheses: a thread each fits them to their
// samples, then each warp counts the inliers of some of them among the
// correspondences, copied to shared memory (geometry.h's code, rounded as on
// the CPU). An atomic max keeps the most inliers and, on a tie, the earliest,
// as best_hypothesis does. The last block to finish copies the best into the
// result.
__global__ void __launch_bounds__(kRansacThreads)
    ransac_kernel(const Sample* samples, Result* result, Homography* hypotheses, State* state) {
  __shared__ Correspondence cs[kMaxKeypoints];
  __shared__ Homography fitted[kHypothesesPerBlock];
  __shared__ bool valid[kHypothesesPerBlock];
  __shared__ bool last;
  const auto t = threadIdx.x, lane = t % 32, warp = t / 32;
  const auto sampled = result->status == kSampled;
  const auto n = sampled ? result->cs.len : 0u;
  for (auto i = t; i < n; i += blockDim.x) cs[i] = result->cs.data[i];
  if (sampled && t < kHypothesesPerBlock) {
    const auto k = blockIdx.x * kHypothesesPerBlock + t;
    valid[t] = false;
    if (k < kRansacIterations) {
      const auto& s = samples[k];
      const auto* all = result->cs.data;
      const auto sample = std::array{all[s[0]], all[s[1]], all[s[2]], all[s[3]]};
      auto rows = std::array<EquationRow, 8>{};
      if (const auto h = fit_homography(sample.data(), 4, rows.data())) {
        fitted[t] = *h;
        valid[t] = true;
      }
    }
  }
  __syncthreads();
  for (auto j = warp; sampled && j < kHypothesesPerBlock; j += kRansacThreads / 32) {
    if (!valid[j]) continue;
    const auto h = fitted[j];
    auto inliers = uint32_t{0};
    for (auto i = lane; i < n; i += 32) inliers += is_inlier(h, cs[i]);
    for (auto o = 16; o > 0; o /= 2) inliers += __shfl_down_sync(kFullMask, inliers, o);
    if (lane == 0) {
      const auto k = blockIdx.x * kHypothesesPerBlock + j;
      hypotheses[k] = h;
      if (inliers > 0) atomicMax(&state->best, inliers << 16 | (0xffff - k));
    }
  }
  __syncthreads();
  if (t == 0) {
    __threadfence();
    last = atomicAdd(&state->finished, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last || t != 0) return;
  __threadfence();
  const auto best = atomicAdd(&state->best, 0u);
  result->inliers = best >> 16;
  if (best == 0) return;
  const auto& h = hypotheses[0xffff - (best & 0xffff)];
  for (auto j = 0; j < 9; ++j) result->h.m[j] = __ldcg(&h.m[j]);
}

// ---- Stage 6b: warping and blending -------------------------------------------------

// One thread per pixel of rows first_row and on: blend_pixel, black where
// neither image reaches.
template <class Mapping>
__global__ void warp_kernel(uint32_t n, ImageView a, ImageView b, Mapping mapping, uint32_t first_row, uint8_t* out) {
  const auto i = item_index();
  if (i >= n) return;
  const auto width = mapping.canvas.width;
  const auto cx = i % width, cy = first_row + i / width;
  uint8_t px[kChannels] = {};
  blend_pixel(a, b, mapping, cx, cy, px);
  auto* dst = &out[((uint64_t)cy * width + cx) * kChannels];
  for (auto c = uint32_t{0}; c < kChannels; ++c) dst[c] = px[c];
}

// The same for any number of images: blend_pixel_many over images[0..n).
template <class Mapping>
__global__ void warp_many_kernel(uint32_t n, const ImageView* images, uint32_t count, const float* gains,
                                 Mapping mapping, uint32_t first_row, uint8_t* out) {
  const auto i = item_index();
  if (i >= n) return;
  const auto width = mapping.canvas.width;
  const auto cx = i % width, cy = first_row + i / width;
  uint8_t px[kChannels] = {};
  blend_pixel_many(images, count, gains, mapping, cx, cy, px);
  auto* dst = &out[((uint64_t)cy * width + cx) * kChannels];
  for (auto c = uint32_t{0}; c < kChannels; ++c) dst[c] = px[c];
}

// ---- Stage 6a with more than two images: exposure gains --------------------------------

// Images whose gains are found on the GPU; with more, run_many finds them on
// the CPU. Their statistics fit in a block's shared memory.
constexpr auto kMaxGainImages = uint32_t{16};

// One thread per canvas sample of exposure_gains, a row of `columns` samples
// every kGainSampleStep px: for every ordered pair i != j of images covering
// it, one more sample (counts) and image i's luma (sums). Summed per block in
// shared memory, then added to stats: n * n counts, then n * n sums. Integers,
// so the order of the additions doesn't change them.
__global__ void gain_sum_kernel(uint32_t samples, const ImageView* images, uint32_t n, MosaicMapping m,
                                uint32_t columns, unsigned long long* stats) {
  __shared__ uint32_t block_stats[2 * kMaxGainImages * kMaxGainImages];
  const auto entries = 2 * n * n;
  for (auto e = threadIdx.x; e < entries; e += blockDim.x) block_stats[e] = 0;
  __syncthreads();
  const auto s = item_index();
  if (s < samples) {
    const auto cx = s % columns * kGainSampleStep, cy = s / columns * kGainSampleStep;
    auto covered = uint32_t{0};
    for (auto k = uint32_t{0}; k < n; ++k) {
      auto q = Point2{};
      if (m.to_image(k, cx, cy, q) && inside(images[k], q)) covered |= uint32_t{1} << k;
    }
    if (__popc(covered) > 1) {
      for (auto i = uint32_t{0}; i < n; ++i) {
        if (!(covered >> i & 1)) continue;
        auto q = Point2{};
        m.to_image(i, cx, cy, q);
        const auto luma = nearest_luma(images[i], q, kChannels);
        for (auto j = uint32_t{0}; j < n; ++j) {
          if (j == i || !(covered >> j & 1)) continue;
          atomicAdd(&block_stats[i * n + j], 1u);
          atomicAdd(&block_stats[n * n + i * n + j], luma);
        }
      }
    }
  }
  __syncthreads();
  for (auto e = threadIdx.x; e < entries; e += blockDim.x)
    if (block_stats[e] != 0) atomicAdd(&stats[e], (unsigned long long)block_stats[e]);
}

// One thread: V0's solve of the gains, into the table the warp reads.
__global__ void gain_solve_kernel(uint32_t n, const unsigned long long* stats, double* scratch, float* gains) {
  const auto* count = (const uint64_t*)stats;
  solve_gains(n, count, count + n * n, scratch, scratch + n * n, gains);
}

// The panorama in kBands bands: each is downloaded while the next is warped.
// The second wait for the GPU. warp_band(rows, first_row, canvas) queues the
// kernel for those rows.
template <class WarpBand>
auto warp_bands(Probe& probe, const Canvas& canvas_size, WarpBand warp_band) -> OwnedImage {
  const auto& st = streams();
  const auto width = canvas_size.width, height = canvas_size.height;
  const auto row_bytes = (uint64_t)width * kChannels;
  const auto canvas = DeviceBuffer<uint8_t>(probe, row_bytes * height);
  auto out = OwnedImage{.width = width, .height = height, .buffer = make_panorama_buffer(probe, row_bytes * height)};
  const auto band = (height + kBands - 1) / kBands;
  for (auto first = uint32_t{0}, k = uint32_t{0}; first < height; first += band, ++k) {
    const auto rows = std::min(band, height - first);
    warp_band(rows, first, canvas.get());
    check(cudaEventRecord(st.warped[k], nullptr), "cudaEventRecord");
    check(cudaStreamWaitEvent(st.download, st.warped[k], 0), "cudaStreamWaitEvent");
    download_async(probe, "panorama", out.buffer.get() + first * row_bytes, canvas.get() + first * row_bytes,
                   rows * row_bytes, st.download);
  }
  probe.begin_stage(Stage::kDownloadPanorama);
  check(cudaStreamSynchronize(st.download), "cudaStreamSynchronize");
  probe.begin_stage(Stage::kRelease);
  return out;
}

template <class Mapping>
auto warp_pair(Probe& probe, const ImageView& a, const ImageView& b, const Mapping& mapping) -> OwnedImage {
  return warp_bands(probe, mapping.canvas, [&](uint32_t rows, uint32_t first, uint8_t* canvas) {
    launch_per_item(probe, "warp_blend", warp_kernel<Mapping>, mapping.canvas.width * rows, a, b, mapping, first,
                    canvas);
  });
}

// Stages 6a (on the host) and 6b: cylindrical when the camera can be recovered
// from h, planar otherwise. `a` and `b` are the host images, `device` their copies.
auto warp_stage(Probe& probe, const ImageView& a, const ImageView& b, const std::array<ImageView, 2>& device,
                const Homography& h) -> std::optional<OwnedImage> {
  probe.begin_stage(Stage::kWarpSetup);
  auto cylinder = std::optional<Cylinder>{};
  auto planar = std::optional<PlanarMapping>{};
  if (const auto camera = camera_from_homography(h, a, b)) cylinder = cylindrical_mapping(a, b, h, camera->f);
  if (!cylinder) planar = planar_mapping(a, b, h);
  if (planar) {
    probe.begin_stage(Stage::kWarp);
    return warp_pair(probe, device[0], device[1], *planar);
  }
  if (!cylinder) return std::nullopt;

  // The column tables, through page-locked memory so the upload doesn't wait.
  auto mapping = cylinder->mapping;
  const auto width = mapping.canvas.width;
  const auto staging = make_host_buffer(probe, 2 * (uint64_t)width * sizeof(float));
  auto* host = (float*)staging.get();
  std::copy_n(cylinder->sin_t.get(), width, host);
  std::copy_n(cylinder->cos_t.get(), width, host + width);
  const auto tables = DeviceBuffer<float>(probe, 2 * (uint64_t)width);
  upload_async(probe, "warp_tables", tables.get(), (const float*)host, 2 * (uint64_t)width, nullptr);
  mapping.sin_t = tables.get();
  mapping.cos_t = tables.get() + width;
  probe.begin_stage(Stage::kWarp);
  return warp_pair(probe, device[0], device[1], mapping);
}

// ---- Pipeline -------------------------------------------------------------------------

// Resident blocks of detect_kernel on the whole GPU.
auto detect_blocks() -> uint32_t {
  static const auto blocks = [] {
    auto device = 0, sms = 0, per_sm = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaFuncSetAttribute(detect_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               (int)cudaSharedmemCarveoutMaxShared),
          "cudaFuncSetAttribute");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, detect_kernel, kDetectThreads, 0),
          "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    return (uint32_t)std::max(sms * per_sm, 1);
  }();
  return blocks;
}

// Stages 1 to 5 of one pair, queued on the default stream: image A (rgb[0])
// once ready[0] has happened, then B. Leaves what the CPU needs in *result.
// Its buffers go back to the pool on return, which is safe for the next
// pair's kernels: they are queued after these.
auto queue_features(Probe& probe, const Layout& layout, const Params& params, const Constants& consts,
                    const std::array<const uint8_t*, 2>& rgb, const std::array<cudaEvent_t, 2>& ready, Result* result)
    -> void {
  const auto& frame = layout.frame;
  const auto gray = DeviceBuffer<uint8_t>(probe, layout.gray_bytes);
  const auto mask = DeviceBuffer<uint32_t>(probe, layout.mask_words);
  const auto tiles = DeviceBuffer<uint32_t>(probe, layout.tiles);
  constexpr auto kStateWords = (uint64_t)(sizeof(State) / sizeof(uint32_t));
  const auto state_words = kStateWords + (layout.tiles + 31) / 32;
  const auto state_buffer = DeviceBuffer<uint32_t>(probe, state_words);
  clear(probe, "state_clear", state_buffer.get(), state_words);
  auto* state = (State*)state_buffer.get();
  auto* claimed = state_buffer.get() + kStateWords;  // a bit per tile
  const auto cand_raster = DeviceBuffer<uint32_t>(probe, layout.candidates);
  const auto cand_score = DeviceBuffer<int64_t>(probe, layout.candidates);
  const auto keypoints = DeviceBuffer<Keypoint>(probe, 2 * kMaxKeypoints);
  const auto descriptors = DeviceBuffer<Descriptor>(probe, 2 * kMaxKeypoints);

  // Image A while B may still be uploading, then B.
  for (auto i = uint32_t{0}; i < 2; ++i) {
    probe.begin_stage(Stage::kPreprocess);
    check(cudaStreamWaitEvent(nullptr, ready[i], 0), "cudaStreamWaitEvent");
    const auto& base = frame.seg[i * kLevels];
    launch_per_item(probe, "to_gray", gray_kernel, base.stride / 4 * base.height, rgb[i], base, gray.get());
    for (auto l = uint32_t{1}; l < kLevels; ++l) {
      const auto& dst = frame.seg[i * kLevels + l];
      launch_per_item(probe, "downscale", downscale_kernel, dst.stride / 4 * dst.height, frame.seg[i * kLevels + l - 1],
                      dst, params, gray.get());
    }

    probe.begin_stage(Stage::kDetect);
    launch_per_item(probe, "fast_corners", fast_kernel, frame.words[i], frame, i, gray.get(), mask.get(), claimed,
                    tiles.get(), state);
    launch(probe, "harris_nms", detect_kernel, std::max(std::min(detect_blocks(), frame.tiles[i]), 1u),
           kDetectThreads, frame, i, gray.get(), mask.get(), tiles.get(), state, cand_raster.get(), cand_score.get());
    launch(probe, "select", select_kernel, kLevels, kSelectThreads, frame, i, params, state, cand_raster.get(),
           cand_score.get(), keypoints.get());

    probe.begin_stage(Stage::kDescribe);
    launch(probe, "describe", describe_kernel, kMaxKeypoints, kDescribeThreads, frame, i, params, gray.get(), state,
           keypoints.get(), consts.brief_patterns, descriptors.get());
  }

  probe.begin_stage(Stage::kMatch);
  const auto partial = DeviceBuffer<Nearest>(probe, 2 * kMaxKeypoints * kNearestSplits);
  const auto samples = DeviceBuffer<Sample>(probe, kRansacIterations);
  launch(probe, "nearest", nearest_kernel, 2 * kNearestGroups * kNearestSplits, kNearestThreads, state,
         descriptors.get(), partial.get());
  launch(probe, "match", match_kernel, 1, kMatchThreads, params, state, keypoints.get(), partial.get(), consts.stream,
         result, samples.get());

  probe.begin_stage(Stage::kRansac);
  const auto hypotheses = DeviceBuffer<Homography>(probe, kRansacIterations);
  launch(probe, "ransac", ransac_kernel, kRansacBlocks, kRansacThreads, samples.get(), result, hypotheses.get(), state);
}

// Stage 5's end on the CPU, from what queue_features left: V0's homography, or
// empty if there is none.
auto finish_homography(const Result& r) -> std::optional<RansacResult> {
  if (r.status == kSampled) return finish_ransac(RansacResult{.h = r.h, .inliers = r.inliers}, r.cs);
  if (r.status == kStreamTooShort) return ransac(r.cs);
  return std::nullopt;
}

auto run_pipeline(const ImageView& a, const ImageView& b, Probe& probe) -> std::optional<OwnedImage> {
  probe.begin_stage(Stage::kUpload);
  const auto& st = streams();
  const auto& consts = constants(probe);
  const auto params = make_params();
  const auto layout = make_layout(a, b);
  const auto images = std::array{&a, &b};
  auto rgb = std::array{DeviceBuffer<uint8_t>(probe, (uint64_t)a.width * a.height * kChannels),
                        DeviceBuffer<uint8_t>(probe, (uint64_t)b.width * b.height * kChannels)};
  // Only at the start of a run, when no queued kernel can still use the buffers.
  for (auto i = uint32_t{0}; i < 2; ++i) {
    upload_async(probe, "input_image", rgb[i].get(), images[i]->buffer,
                 (uint64_t)images[i]->width * images[i]->height * kChannels, st.upload);
    check(cudaEventRecord(st.uploaded[i], st.upload), "cudaEventRecord");
  }
  const auto device = std::array{ImageView{.width = a.width, .height = a.height, .buffer = rgb[0].get()},
                                 ImageView{.width = b.width, .height = b.height, .buffer = rgb[1].get()}};

  const auto result = DeviceBuffer<Result>(probe, 1);
  queue_features(probe, layout, params, consts, {rgb[0].get(), rgb[1].get()}, {st.uploaded[0], st.uploaded[1]},
                 result.get());

  // The first wait for the GPU.
  probe.begin_stage(Stage::kDownloadFeatures);
  const auto staging = make_host_buffer(probe, sizeof(Result));
  auto* host = (Result*)staging.get();
  download(probe, "ransac_result", host, result.get(), 1);

  probe.begin_stage(Stage::kRansac);
  const auto homography = finish_homography(*host);
  if (!homography) return std::nullopt;
  return warp_stage(probe, a, b, device, homography->h);
}

// More than two images, as stitch_v0_many: stages 1 to 5 of every neighbour
// pair queued at once (an inner image goes through stages 1 to 3 twice, once
// per pair, which keeps queue_features one pair's work), one wait for all
// their results, the cameras and gains on the CPU, then one warp of every
// image. Still two waits for the GPU.
auto run_many(std::span<const ImageView> images, Probe& probe) -> std::optional<OwnedImage> {
  const auto n = (uint32_t)images.size();
  probe.begin_stage(Stage::kUpload);
  const auto& st = streams();
  const auto& events = upload_events(n);
  const auto& consts = constants(probe);
  const auto params = make_params();
  const auto layout = make_layout(images[0], images[1]);  // every image has one size
  const auto bytes = (uint64_t)images[0].width * images[0].height * kChannels;
  auto rgb = std::vector<DeviceBuffer<uint8_t>>{};
  auto device = std::vector<ImageView>{};
  for (auto i = uint32_t{0}; i < n; ++i) {
    rgb.emplace_back(probe, bytes);
    upload_async(probe, "input_image", rgb[i].get(), images[i].buffer, bytes, st.upload);
    check(cudaEventRecord(events[i], st.upload), "cudaEventRecord");
    device.push_back(ImageView{.width = images[i].width, .height = images[i].height, .buffer = rgb[i].get()});
  }

  const auto results = DeviceBuffer<Result>(probe, n - 1);
  for (auto i = uint32_t{0}; i + 1 < n; ++i)
    queue_features(probe, layout, params, consts, {rgb[i].get(), rgb[i + 1].get()}, {events[i], events[i + 1]},
                   results.get() + i);

  // The first wait for the GPU.
  probe.begin_stage(Stage::kDownloadFeatures);
  const auto staging = make_host_buffer(probe, (n - 1) * sizeof(Result));
  auto* host = (const Result*)staging.get();
  download(probe, "ransac_result", (Result*)staging.get(), results.get(), n - 1);

  probe.begin_stage(Stage::kRansac);
  auto inliers = std::vector<std::unique_ptr<CorrespondenceList>>{};
  auto pairs = std::vector<PairAlignment>{};
  for (auto i = uint32_t{0}; i + 1 < n; ++i) {
    const auto homography = finish_homography(host[i]);
    if (!homography) return std::nullopt;
    inliers.push_back(inliers_of(homography->h, host[i].cs));
    pairs.push_back(PairAlignment{.h = homography->h, .inliers = {inliers.back()->data, inliers.back()->len}});
  }

  probe.begin_stage(Stage::kWarpSetup);
  const auto rig = solve_rig(images, pairs);
  if (!rig) return std::nullopt;
  auto mosaic = mosaic_mapping(images, *rig);
  if (!mosaic) return std::nullopt;
  const auto gains_on_gpu = n <= kMaxGainImages;
  if (!gains_on_gpu) mosaic->gains = exposure_gains(images, mosaic->mapping);

  // Every table the warp reads, in one upload through page-locked memory:
  // sin and cos per column, to_pixel and the gain per image (written on the
  // GPU below, unless found here), and the images.
  const auto width = mosaic->mapping.canvas.width;
  const auto floats = 2 * (uint64_t)width + 9 * (uint64_t)n + n;
  const auto views_at = (floats * sizeof(float) + 15) / 16 * 16;
  const auto table_bytes = views_at + n * sizeof(ImageView);
  const auto table_host = make_host_buffer(probe, table_bytes);
  auto* f = (float*)table_host.get();
  std::copy_n(mosaic->sin_t.get(), width, f);
  std::copy_n(mosaic->cos_t.get(), width, f + width);
  for (auto k = uint32_t{0}; k < n; ++k) std::copy_n(mosaic->to_pixel[k].data(), 9, f + 2 * width + 9 * k);
  std::copy_n(mosaic->gains.data(), n, f + 2 * width + 9 * n);
  std::copy_n(device.data(), n, (ImageView*)(table_host.get() + views_at));
  const auto tables = DeviceBuffer<uint8_t>(probe, table_bytes);
  upload_async(probe, "warp_tables", tables.get(), (const uint8_t*)table_host.get(), table_bytes, nullptr);
  auto* d = (float*)tables.get();
  auto mapping = mosaic->mapping;
  mapping.sin_t = d;
  mapping.cos_t = d + width;
  mapping.to_pixel = (const Mat3*)(d + 2 * width);
  auto* gains = d + 2 * width + 9 * n;
  const auto* views = (const ImageView*)(tables.get() + views_at);
  static_assert(sizeof(Mat3) == 9 * sizeof(float), "to_pixel is packed as 9 floats per image");

  if (gains_on_gpu) {
    const auto columns = (width + kGainSampleStep - 1) / kGainSampleStep;
    const auto rows = (mapping.canvas.height + kGainSampleStep - 1) / kGainSampleStep;
    const auto stats = DeviceBuffer<unsigned long long>(probe, 2 * (uint64_t)n * n);
    const auto scratch = DeviceBuffer<double>(probe, (uint64_t)n * n + n);
    clear(probe, "gain_clear", stats.get(), 2 * (uint64_t)n * n);
    launch_per_item(probe, "gain_sums", gain_sum_kernel, columns * rows, views, n, mapping, columns, stats.get());
    launch(probe, "gain_solve", gain_solve_kernel, 1, 1, n, (const unsigned long long*)stats.get(), scratch.get(),
           gains);
  }

  probe.begin_stage(Stage::kWarp);
  return warp_bands(probe, mapping.canvas, [&](uint32_t rows, uint32_t first, uint8_t* canvas) {
    launch_per_item(probe, "warp_blend", warp_many_kernel<MosaicMapping>, width * rows, views, n, gains, mapping,
                    first, canvas);
  });
}

}  // namespace

auto stitch_v5_many(std::span<const ImageView> images, Probe& probe) -> std::optional<OwnedImage> {
  if (images.size() < 2) return std::nullopt;
  if (images.size() == 2) {
    auto pair = std::array{images[0], images[1]};
    return stitch_v5(pair.data(), probe);
  }
  for (const auto& img : images)
    if (img.width != images[0].width || img.height != images[0].height) return std::nullopt;
  probe.pool = &memory_pool();
  auto panorama = run_many(images, probe);
  probe.end_stages();
  probe.pool = nullptr;
  return panorama;
}

auto stitch_v5_many(std::span<const ImageView> images) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v5_many(images, probe);
}

auto stitch_v5(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  probe.pool = &memory_pool();
  auto panorama = run_pipeline(images[0], images[1], probe);
  probe.end_stages();
  probe.pool = nullptr;
  return panorama;
}

auto stitch_v5(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v5(images, probe);
}
