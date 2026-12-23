// Panorama stitcher, CSC14120 Parallel Programming final project.
// Shared types and every algorithm parameter of the pipeline.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - ITU-R BT.601 luma weights. (grayscale)
//   - E. Rosten, T. Drummond. Machine learning for high-speed corner detection. ECCV 2006. (FAST)
//   - C. Harris, M. Stephens. A combined corner and edge detector. Alvey Vision Conference 1988.
//   - M. Calonder, V. Lepetit, C. Strecha, P. Fua. BRIEF: Binary Robust Independent Elementary
//     Features. ECCV 2010.
//   - E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: An efficient alternative to SIFT or SURF.
//     ICCV 2011.
//   - D. Lowe. Distinctive image features from scale-invariant keypoints. IJCV 2004. (ratio test)
//   - M. Fischler, R. Bolles. Random sample consensus. CACM 1981.
//   - H.-Y. Shum, R. Szeliski. Construction of panoramic image mosaics with global and local
//     alignment. IJCV 2000; OpenCV cv::detail::focalsFromHomography. (focal length from a
//     homography)
//   - R. Szeliski. Computer Vision: Algorithms and Applications, 2nd ed., 2022. (cylindrical
//     warping, inverse mapping, feathering)

#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

// All images are interleaved RGB, 8 bits per channel.
inline constexpr auto kChannels = uint32_t{3};

template <class Storage>
struct Image {
  uint32_t width;
  uint32_t height;
  Storage buffer;
};

using ImageView = Image<uint8_t*>;
// The deleter lets a version return memory that isn't from new[], such as
// page-locked memory it wants back. std::make_unique results convert to it.
using OwnedImage = Image<std::unique_ptr<uint8_t[], std::function<void(uint8_t*)>>>;
// Single-channel 8-bit image, one byte per pixel.
using GrayImage = Image<std::unique_ptr<uint8_t[]>>;

// ---- Stage 1: preprocessing parameters, shared by every version ----------
// All arithmetic is integer, so CPU and GPU versions produce identical bytes.

// Grayscale: BT.601 luma in 8-bit fixed point. Weights sum to 256.
inline constexpr auto kGrayR = uint32_t{77}, kGrayG = uint32_t{150}, kGrayB = uint32_t{29};
inline constexpr auto kGrayShift = uint32_t{8};
static_assert(kGrayR + kGrayG + kGrayB == uint32_t{1} << kGrayShift);

// Blur: 11-tap binomial (row 10 of Pascal's triangle), sigma = sqrt(10)/2 ~ 1.58.
// Applied separably (horizontal pass, then vertical), each pass rounded back to
// 8 bits. Pixels outside the image take the value of the nearest edge pixel.
inline constexpr auto kBlurRadius = int32_t{5};
inline constexpr uint32_t kBlurKernel[2 * kBlurRadius + 1] = {1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1};
inline constexpr auto kBlurShift = uint32_t{10};
static_assert([] {
  auto sum = uint32_t{0};
  for (const auto k : kBlurKernel) sum += k;
  return sum == uint32_t{1} << kBlurShift;
}());

// Scale pyramid: level 0 is the grayscale image, and each further level is
// the previous one (unblurred) shrunk by 5/4, so every kPyramidIn x kPyramidIn
// block becomes kPyramidOut x kPyramidOut, sizes rounded down. Keypoints are
// detected on every level's grayscale image and described on its blurred one,
// so the same fixed windows cover a 1.25^l times larger area at level l.
//
// Pixel centers stay aligned: output pixel i samples the source at
// 1.25 i + 0.125, which for i = 4k + j lies between source pixels 5k + j and
// 5k + j + 1 at fraction (2j + 1) / 8. Bilinear weights are therefore in
// eighths, kPyramidWeights[j], and the 2x2 product sums to 64: one integer
// rounding per pixel, kPyramidShift.
inline constexpr auto kPyramidLevels = int32_t{8};
inline constexpr auto kPyramidIn = uint32_t{5};
inline constexpr auto kPyramidOut = uint32_t{4};
inline constexpr uint32_t kPyramidWeights[kPyramidOut][2] = {{7, 1}, {5, 3}, {3, 5}, {1, 7}};
inline constexpr auto kPyramidShift = uint32_t{6};
static_assert([] {
  for (const auto& w : kPyramidWeights)
    if (w[0] + w[1] != uint32_t{1} << (kPyramidShift / 2)) return false;
  return true;
}());

// Level l's pixel (x, y) is level 0's ((x + 0.5) s - 0.5, (y + 0.5) s - 0.5)
// with s = kLevelScale[l] = 1.25^l (exact in float).
inline constexpr auto kLevelScale = [] {
  auto s = std::array<float, kPyramidLevels>{};
  s[0] = 1.0f;
  for (auto l = int32_t{1}; l < kPyramidLevels; ++l) s[l] = s[l - 1] * (float)kPyramidIn / (float)kPyramidOut;
  return s;
}();

// ---- Stage 2: keypoint detection parameters --------------------------------

// FAST-9: a pixel is a corner candidate if at least kFastArc contiguous pixels
// on the radius-3 circle are all brighter than center + kFastThreshold, or all
// darker than center - kFastThreshold.
inline constexpr auto kFastThreshold = int32_t{12};
inline constexpr auto kFastArc = int32_t{9};
// Circle offsets {dx, dy}, clockwise from the top. Indices 0, 4, 8, 12 are the
// compass points used for early rejection.
inline constexpr int32_t kFastCircle[16][2] = {
    {0, -3}, {1, -3}, {2, -2}, {3, -1}, {3, 0}, {3, 1}, {2, 2}, {1, 3},
    {0, 3}, {-1, 3}, {-2, 2}, {-3, 1}, {-3, 0}, {-3, -1}, {-2, -2}, {-1, -3},
};

// Harris score on Sobel gradients summed over a (2r+1)^2 window, with
// k = 1/kHarrisKInv = 0.04. Ranked by the integer
//   kHarrisKInv * (A*B - C^2) - (A + B)^2,
// which orders corners exactly like det - k * trace^2. Only positive scores
// (corners, not edges or flat regions) become keypoints.
inline constexpr auto kHarrisRadius = int32_t{3};
inline constexpr auto kHarrisKInv = int64_t{25};
// Bits in the largest score: a Sobel gradient is at most 4 * 255, so A and B are
// at most (2r+1)^2 (4 * 255)^2 each, and the score at most kHarrisKInv * A * B.
// A radix sort of positive scores needs no more passes than this.
inline constexpr auto kScoreBits = [] {
  const auto side = uint64_t{2 * kHarrisRadius + 1};
  const auto max_sum = side * side * (4 * 255) * (4 * 255);
  return (uint32_t)std::bit_width((uint64_t)kHarrisKInv * max_sum * max_sum);
}();
static_assert(kScoreBits == 56);

// No keypoint closer than this to the image edge, so every later window
// (Harris, orientation circle, rotated BRIEF pattern) stays inside the image.
inline constexpr auto kBorder = int32_t{32};

// Non-maximum suppression keeps a corner only if it beats every other corner
// within this radius on its level (a 9x9 window). Wider than 3x3 so dense
// clusters (foliage, lit windows) don't take a level's whole share, which
// spreads the matches and keeps H accurate far from the overlap. The same on
// every level and image size: the pyramid already covers scale.
inline constexpr auto kNmsRadius = int32_t{4};
static_assert(kNmsRadius <= kBorder, "suppression window must stay inside the image");

// Capacity for corners surviving non-maximum suppression on one level, and
// the number kept over all levels.
inline constexpr auto kMaxCandidates = uint32_t{1} << 19;
inline constexpr auto kMaxKeypoints = uint32_t{2000};

// Each level keeps its kLevelKeypoints[l] best candidates by (score desc,
// y asc, x asc), plus whatever the finer levels left unused. Shares follow
// level area (ratio 16/25 per level, as in ORB), so features spread over
// scales instead of the finest level taking all of them. Integer weights
// 16^l * 25^(L-1-l); the last level takes the rounding remainder, so the
// shares sum to kMaxKeypoints.
inline constexpr auto kLevelKeypoints = [] {
  auto weights = std::array<uint64_t, kPyramidLevels>{};
  auto total = uint64_t{0};
  for (auto l = int32_t{0}; l < kPyramidLevels; ++l) {
    weights[l] = 1;
    for (auto i = int32_t{0}; i < l; ++i) weights[l] *= kPyramidOut * kPyramidOut;
    for (auto i = l + 1; i < kPyramidLevels; ++i) weights[l] *= kPyramidIn * kPyramidIn;
    total += weights[l];
  }
  auto shares = std::array<uint32_t, kPyramidLevels>{};
  auto assigned = uint32_t{0};
  for (auto l = int32_t{0}; l < kPyramidLevels - 1; ++l) {
    shares[l] = (uint32_t)(kMaxKeypoints * weights[l] / total);
    assigned += shares[l];
  }
  shares[kPyramidLevels - 1] = kMaxKeypoints - assigned;
  return shares;
}();

// ---- Stage 3: description parameters (ORB) ---------------------------------
// Both orientation and BRIEF tests run on the blurred image.

// Orientation: intensity centroid (m10, m01) over the disc of this radius,
// quantized to kAngleBins sectors of 12 degrees by integer cross products
// against kAngleBoundaries (no atan2, so every version picks the same bin).
inline constexpr auto kPatchRadius = int32_t{15};
inline constexpr auto kAngleBins = int32_t{30};

// Rotated BRIEF: bit i is set when I(p_i) < I(q_i), with the pair taken from
// kBriefPatterns[bin]. Points lie within kPatchRadius of the keypoint.
inline constexpr auto kDescriptorBits = int32_t{256};
inline constexpr auto kDescriptorWords = kDescriptorBits / 32;

// Seed for the BRIEF point pairs. build.sh runs tools/gen_brief_pattern.cpp
// with it to produce generated/brief_pattern.h (kBriefPatterns and
// kAngleBoundaries). Changing it changes every descriptor.
inline constexpr uint64_t kBriefSeed[4] = {
    0xadcb38503b2b8d12, 0x631a3907b784974b, 0x5bb76dbb5e5cd456, 0x5760363a8f38a396,
};

// The generator includes this file to read the parameters above, before the
// header it produces exists.
#ifndef GEN_BRIEF_PATTERN
#include "brief_pattern.h"
#endif

static_assert(kPatchRadius + 1 < kBorder, "rotated pattern must stay inside the image");

// ---- Stage 4: matching parameters -------------------------------------------

// Brute-force nearest neighbor by Hamming distance, A -> B and B -> A. Ties go
// to the lowest index. A pair (a, b) is a match when:
//   - lowe's ratio test: best < (kRatioNum / kRatioDen) * second best,
//     checked as best * kRatioDen < second * kRatioNum (0.8, in integers);
//   - best <= kMaxMatchDistance (of kDescriptorBits);
//   - cross-check: b's nearest neighbor in A is a.
inline constexpr auto kRatioNum = uint32_t{4};
inline constexpr auto kRatioDen = uint32_t{5};
inline constexpr auto kMaxMatchDistance = uint32_t{64};

// ---- Stage 5: homography (RANSAC) parameters -------------------------------

// Fixed iteration count, no early termination, so every version tests the
// same hypotheses. All samples are drawn up front from Generator seeded with
// kRansacSeed: sample k is the k-th group of 4 distinct match indices.
inline constexpr auto kRansacIterations = uint32_t{2000};
inline constexpr uint64_t kRansacSeed[4] = {
    0xd472101461391588, 0xd2b793eb7b42b2bf, 0x7403f99e72f55d79, 0xe6ebebfe2ab82b79,
};
// A match is an inlier when H maps B's point within this many pixels of A's.
inline constexpr auto kInlierThreshold = 3.0f;
// Fewer inliers than this means no reliable homography.
inline constexpr auto kMinInliers = uint32_t{12};

// ---- Stage 6: warping and blending parameters ------------------------------

// Projection. For a camera that only rotates, H = T_A K R K^-1 T_B^-1, with
// T_X moving the origin to image X's center and K = diag(f, f, 1). The focal
// length f and rotation R are recovered from H in closed form (Shum &
// Szeliski, 2000; as in OpenCV's focalsFromHomography). With a plausible f,
// the panorama is cylindrical: canvas pixel (u, v) is the direction at angle
// u / f around A's vertical axis and height v / f, so vertical lines stay
// straight and B's far side is not stretched. The camera only shapes the
// canvas; B is still sampled through H, which fits the matches better than the
// camera model does. Otherwise the panorama is planar: A's frame extended to
// contain B mapped by H.
//
// f is plausible within [kMinFocalScale, kMaxFocalScale] times the image
// width (horizontal field of view about 120 down to 11 degrees). Cylindrical
// canvas bounds come from image borders sampled every kBorderSampleStep px,
// since straight edges map to curves.
inline constexpr auto kMinFocalScale = 0.3f;
inline constexpr auto kMaxFocalScale = 5.0f;
// The camera model must reproduce H: for each of B's corners, the ray H
// implies and the ray the camera implies (R times B's ray) may differ by at
// most this fraction of A's width, measured as f times their angle (so the
// check doesn't tighten with the rotation the way a distance in A's image
// plane would). Otherwise (e.g. the two shots used different zoom) the
// panorama falls back to planar.
inline constexpr auto kMaxCameraModelError = 0.05f;
inline constexpr auto kBorderSampleStep = uint32_t{16};

// Each canvas pixel is pulled back into A and B and sampled bilinearly. Where
// both cover it, B's weight is smoothstep(dB / (dA + dB)), with dX the
// distance (+1) from the sample to image X's own border: each image fades out
// toward its edges, with zero slope at both ends of the overlap.
//
// A canvas larger than kMaxCanvasScale times A's area is treated as failed
// (a wrong or extreme H).
inline constexpr auto kMaxCanvasScale = 4.0f;

// ---- More than two images (src/mosaic.h) ------------------------------------
// Two images are stitched as above. With more, every pair of neighbours (in the
// order given, left to right) is matched as a pair, and their homographies give
// a first guess of one focal length and each shot's rotation. Bundle adjustment
// then refines all of them together on every pair's inliers, the panorama is
// levelled, and each image is mapped onto one cylinder through its own camera.

// Levenberg-Marquardt: at most this many accepted steps; the damping starts at
// kBundleDamping times the diagonal and is divided or multiplied by
// kBundleDampingStep after a step that lowers or doesn't lower the error. It
// stops early once a step lowers the error by less than kBundleTolerance of it,
// or the damping exceeds kBundleMaxDamping.
inline constexpr auto kBundleIterations = uint32_t{100};
inline constexpr auto kBundleDamping = 1e-3;
inline constexpr auto kBundleDampingStep = 10.0;
inline constexpr auto kBundleMaxDamping = 1e10;
inline constexpr auto kBundleTolerance = 1e-10;

// Levelling: the panorama's vertical axis is the direction the shots' x axes
// are most perpendicular to (they sweep a horizontal plane). When the two
// smallest spreads of those axes differ by less than this factor (shots too
// few or too close together to tell), the shots' mean down vector is used.
inline constexpr auto kLevelSeparation = 4.0;

// Exposure: gains g_i minimise, over every overlapping pair, the difference of
// their mean intensities (noise kGainNoise, in 8-bit levels) plus a pull of
// each gain toward 1 (spread kGainPrior). Means are taken over canvas pixels
// every kGainSampleStep px, each image read at its nearest pixel.
inline constexpr auto kGainNoise = 10.0;
inline constexpr auto kGainPrior = 0.1;
inline constexpr auto kGainSampleStep = uint32_t{8};

// A canvas larger than this times the images' total area is treated as failed.
inline constexpr auto kMaxMosaicScale = 2.0f;

// ---- Rectangling (src/rectangle.cpp), after He, Chang and Sun 2013 ----------
// The seams and the mesh are found on a copy shrunk by a whole factor to at most
// kRectWorkPixels; the panorama is then warped at full size.
inline constexpr auto kRectWorkPixels = uint64_t{1} << 20;
// Seam energy: the sum of luma differences across the pixel, horizontally and
// vertically; a pixel the photos don't cover costs kRectEmptyEnergy, and each
// pixel a seam duplicates kRectSeamPenalty more, so seams spread out.
inline constexpr auto kRectEmptyEnergy = int64_t{1} << 40;
inline constexpr auto kRectSeamPenalty = uint32_t{1024};
// Mesh: about kRectQuads quads, close to square.
inline constexpr auto kRectQuads = 400.0;
// Energy weights of line preservation and of the boundary, against shape
// preservation (weight 1); kRectIterations alternations of mesh and rotations.
inline constexpr auto kRectLineWeight = 100.0;
inline constexpr auto kRectBoundaryWeight = 1e8;
inline constexpr auto kRectIterations = uint32_t{10};
// Lines share one rotation per kRectLineBins orientations.
inline constexpr auto kRectLineBins = uint32_t{50};
// Line detection on the shrunk copy: pixels whose squared 2x2 gradient (luma
// differences summed over two pixels) exceeds kLineGradient2 and whose level
// line is within the angle whose cosine is kLineAngleCos of the region's. A
// region becomes a line when it is at least kLineMinLength px long and fills at
// least kLineMinDensity of its rectangle.
inline constexpr auto kLineGradient2 = int32_t{110};
inline constexpr auto kLineAngleCos = 0.92387953251128674;  // cos(22.5 degrees)
inline constexpr auto kLineMinLength = 16.0;
inline constexpr auto kLineMinDensity = 0.7;

// ---- Numerical tolerances (stages 5 and 6, single precision) ---------------

// A projected point with w (or a ray with z) at or below this is behind the
// camera, or at infinity.
inline constexpr auto kMinDepth = 1e-6f;
// Below this, a quantity that must be divided by (a mean distance, a column
// norm, the homogeneous scale H[8]) means the input is degenerate.
inline constexpr auto kSingularTolerance = 1e-6f;
// Below this, a homography's determinant means it can't be inverted.
inline constexpr auto kMinDeterminant = 1e-8f;
// Below this, a denominator in the focal-length constraints gives no estimate.
inline constexpr auto kMinFocalDenominator = 1e-12f;

// ---- Shared containers ------------------------------------------------------

// Fixed-capacity list. Large instances live on the heap behind a unique_ptr.
template <class T, uint32_t N>
struct BoundedList {
  uint32_t len;
  T data[N];

  // Appends x. Returns false and drops x when the list is full.
  auto push(const T& x) -> bool {
    if (len == N) return false;
    data[len++] = x;
    return true;
  }
};

// Heap-allocates an empty list without zeroing its storage.
template <class List>
auto make_list() -> std::unique_ptr<List> {
  auto list = std::make_unique_for_overwrite<List>();
  list->len = 0;
  return list;
}

struct Keypoint {
  int32_t x;      // pixel on its pyramid level
  int32_t y;
  int32_t level;  // pyramid level, see kLevelScale for level-0 coordinates
  int64_t score;  // Harris score, see kHarrisKInv
};

using KeypointList = BoundedList<Keypoint, kMaxKeypoints>;

struct Descriptor {
  uint32_t bits[kDescriptorWords];  // bit i lives in bits[i / 32], position i % 32
};

// descriptors->data[i] describes keypoints->data[i].
using DescriptorList = BoundedList<Descriptor, kMaxKeypoints>;

struct Match {
  uint32_t a;         // index into image A's keypoints/descriptors
  uint32_t b;         // index into image B's keypoints/descriptors
  uint32_t distance;  // Hamming distance between the two descriptors
};

// Sorted by a ascending; each a and each b appears at most once.
using MatchList = BoundedList<Match, kMaxKeypoints>;

// Row-major 3x3 projective transform mapping image B into image A's frame:
// [xa, ya, w] = H [xb, yb, 1], then divide by w. Normalized to m[8] == 1.
struct Homography {
  float m[9];
};

struct RansacResult {
  Homography h;     // refined on all inliers of the best hypothesis
  uint32_t inliers; // matches within kInlierThreshold under h
};

// Shared intrinsics of both shots and their relative rotation. Rays are in
// camera coordinates (x right, y down, z forward) relative to the image
// center: d_A is proportional to R d_B.
struct Camera {
  float f;     // focal length in pixels
  float r[9];  // row-major rotation, B's camera frame to A's
};

// images[0] is the left image (A), images[1] is the right image (B),
// which gets warped onto A's frame.
// Empty when no panorama can be made: too few matches or inliers, or no usable
// projection for the homography.
using StitchFn = auto (*)(ImageView images[2]) -> std::optional<OwnedImage>;

// Two or more images of one size, in order from left to right; two go through
// the version's StitchFn. Empty when no panorama can be made.
using MosaicFn = auto (*)(std::span<const ImageView> images) -> std::optional<OwnedImage>;
