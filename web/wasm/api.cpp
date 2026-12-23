// Panorama stitcher, web version.
// The WebAssembly module: V0 as the browser's CPU version, and the CPU parts of
// the WebGPU versions: V1's description and matching, RANSAC for V1 to V4, the
// end of it for V5 (the refit of the best hypothesis), and the projection.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - The methods and their references are V0's (src/v0.cpp, src/cpu_stages.h, src/geometry.h).
//   - S. Barrett. stb_image, https://github.com/nothings/stb (public domain).

// Built by web/build.sh with Emscripten as a standalone module: no JavaScript
// glue, only the functions marked WEB_EXPORT. It includes v0.cpp, as the tools
// do, to call V0's own stage functions: the browser's CPU version is V0, and the
// WebGPU versions take what they leave to the CPU from the same code.
//
// Every parameter the shaders need comes from st_params_json and st_table, so
// common.h stays the only place where a parameter is written.

#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <emscripten.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../../src/v0.cpp"
#include "../../src/frame.h"
#include "../../src/rectangle.cpp"

#define WEB_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE

namespace {

// Stage order of every timing array, the same as tools/profile_v0.cpp.
enum Stage : int32_t { kPreprocess, kDetect, kDescribe, kMatch, kRansac, kSetup, kWarp, kStageCount };

// Words before the correspondences in V5's result buffer (see st_gpu_refine).
constexpr auto kResultHeader = uint32_t{ 16 };

// The projection a pair gets.
enum Projection : int32_t { kNone = 0, kCylindrical = 1, kPlanar = 2 };

// What the page needs to draw a panorama on the GPU: the canvas, and the
// numbers of CylindricalMapping or PlanarMapping in a fixed layout.
struct MappingParams {
  int32_t x0;
  int32_t y0;
  uint32_t width;
  uint32_t height;
  float f;        // cylindrical only
  float center_x; // of image A, cylindrical only
  float center_y;
  float pad;
  float m[9]; // cylindrical: ray_to_b; planar: h_inv
};

struct V0State {
  std::array<std::unique_ptr<KeypointList>, 2> keypoints;
  std::array<std::unique_ptr<DescriptorList>, 2> descriptors;
  std::unique_ptr<MatchList> matches;
  std::optional<RansacResult> homography;
  std::optional<OwnedImage> panorama;
  double ms[kStageCount];
};

struct GpuState {
  std::array<std::unique_ptr<KeypointList>, 2> keypoints;
  std::array<std::unique_ptr<DescriptorList>, 2> descriptors; // V1's, made on the CPU
  std::unique_ptr<MatchList> matches;
  std::optional<RansacResult> homography;
  std::optional<Cylinder> cylinder;
  std::optional<PlanarMapping> planar;
  MappingParams mapping;
};

auto g_v0 = V0State{};
auto g_gpu = GpuState{};
auto g_params = std::string{};

auto view_of(uint8_t *rgb, uint32_t width, uint32_t height) -> ImageView {
  return ImageView{ .width = width, .height = height, .buffer = rgb };
}

// Calls f() and adds its duration to ms[stage]. Returns f's result.
template <class F> auto timed(double *ms, Stage stage, F f) {
  const auto t0 = emscripten_get_now();
  auto result = f();
  ms[stage] += emscripten_get_now() - t0;
  return result;
}

// The projection for h, as stitch_v0 chooses it: cylindrical when the camera
// can be recovered, planar otherwise.
auto choose_projection(
    const Homography &h, const ImageView &a, const ImageView &b, std::optional<Cylinder> &cylinder,
    std::optional<PlanarMapping> &planar
) -> Projection {
  cylinder.reset();
  planar.reset();
  if (const auto camera = camera_from_homography(h, a, b)) cylinder = cylindrical_mapping(a, b, h, camera->f);
  if (cylinder) return kCylindrical;
  planar = planar_mapping(a, b, h);
  return planar ? kPlanar : kNone;
}

auto append(std::string &s, const char *name, int64_t v) -> void {
  s += '"';
  s += name;
  s += "\":";
  s += std::to_string(v);
  s += ',';
}

template <class T, class Get> auto append_array(std::string &s, const char *name, uint32_t n, Get get) -> void {
  s += '"';
  s += name;
  s += "\":[";
  for (auto i = uint32_t{ 0 }; i < n; ++i) {
    if (i > 0) s += ',';
    s += std::to_string((T)get(i));
  }
  s += "],";
}

// Stages 5 and 6a of a GPU version, below: RANSAC on the keypoints and matches
// in g_gpu, then the projection and its MappingParams. ms gets each stage's time.
auto ransac_and_setup(uint32_t wa, uint32_t ha, uint32_t wb, uint32_t hb, double *ms) -> int32_t;
// Stage 6a for g_gpu.homography: the projection and its MappingParams; ms[0]
// gets its time.
auto setup_projection(uint32_t wa, uint32_t ha, uint32_t wb, uint32_t hb, double *ms) -> int32_t;
// The correspondences in V5's result buffer (see st_gpu_refine).
auto gpu_correspondences(const uint32_t *result) -> std::unique_ptr<CorrespondenceList>;

} // namespace

// ---- Memory and input ---------------------------------------------------------

WEB_EXPORT auto st_alloc(uint32_t size) -> uint8_t * { return (uint8_t *)std::malloc(size); }

WEB_EXPORT auto st_free(void *p) -> void { std::free(p); }

// Decodes a JPEG or PNG the way the native program does. Writes the size to
// wh[0], wh[1]. Null if the data can't be decoded. Release with st_free.
WEB_EXPORT auto st_decode(const uint8_t *data, uint32_t size, uint32_t *wh) -> uint8_t * {
  auto w = int{ 0 }, h = int{ 0 }, n = int{ 0 }; // int: required by stbi
  auto *rgb = stbi_load_from_memory(data, (int)size, &w, &h, &n, kChannels);
  if (!rgb) return nullptr;
  wh[0] = (uint32_t)w;
  wh[1] = (uint32_t)h;
  return rgb;
}

// A canvas gives RGBA; the pipeline takes RGB.
WEB_EXPORT auto st_rgba_to_rgb(const uint8_t *rgba, uint32_t pixels, uint8_t *rgb) -> void {
  for (auto i = uint64_t{ 0 }; i < pixels; ++i) std::copy_n(&rgba[i * 4], kChannels, &rgb[i * kChannels]);
}

// The GPU version takes one 32-bit word per pixel: R in the low byte, opaque.
WEB_EXPORT auto st_rgb_to_rgba(const uint8_t *rgb, uint32_t pixels, uint8_t *rgba) -> void {
  for (auto i = uint64_t{ 0 }; i < pixels; ++i) {
    std::copy_n(&rgb[i * kChannels], kChannels, &rgba[i * 4]);
    rgba[i * 4 + 3] = 255;
  }
}

// ---- Parameters -----------------------------------------------------------------

// Every parameter the shaders use, as JSON.
WEB_EXPORT auto st_params_json() -> const char * {
  if (!g_params.empty()) return g_params.c_str();
  auto &s = g_params;
  s = "{";
  append(s, "grayR", kGrayR);
  append(s, "grayG", kGrayG);
  append(s, "grayB", kGrayB);
  append(s, "grayShift", kGrayShift);
  append(s, "blurRadius", kBlurRadius);
  append(s, "blurShift", kBlurShift);
  append_array<uint32_t>(s, "blurKernel", 2 * kBlurRadius + 1, [](uint32_t i) { return kBlurKernel[i]; });
  append(s, "pyramidLevels", kPyramidLevels);
  append(s, "pyramidIn", kPyramidIn);
  append(s, "pyramidOut", kPyramidOut);
  append(s, "pyramidShift", kPyramidShift);
  append_array<uint32_t>(s, "pyramidWeights", kPyramidOut * 2, [](uint32_t i) {
    return kPyramidWeights[i / 2][i % 2];
  });
  append_array<float>(s, "levelScale", kPyramidLevels, [](uint32_t i) { return kLevelScale[i]; });
  // Floats the shaders must use bit for bit: their IEEE 754 encodings.
  append_array<uint32_t>(s, "levelScaleBits", kPyramidLevels, [](uint32_t i) {
    return std::bit_cast<uint32_t>(kLevelScale[i]);
  });
  append(s, "inlierThresholdBits", std::bit_cast<uint32_t>(kInlierThreshold));
  append(s, "minDepthBits", std::bit_cast<uint32_t>(kMinDepth));
  append(s, "singularToleranceBits", std::bit_cast<uint32_t>(kSingularTolerance));
  append(s, "resultHeader", kResultHeader);
  append(s, "fastThreshold", kFastThreshold);
  append(s, "fastArc", kFastArc);
  append_array<int32_t>(s, "fastCircle", 32, [](uint32_t i) { return kFastCircle[i / 2][i % 2]; });
  append(s, "harrisRadius", kHarrisRadius);
  append(s, "harrisKInv", kHarrisKInv);
  append(s, "scoreBits", kScoreBits);
  append(s, "border", kBorder);
  append(s, "nmsRadius", kNmsRadius);
  append(s, "maxCandidates", kMaxCandidates);
  append(s, "maxKeypoints", kMaxKeypoints);
  append_array<uint32_t>(s, "levelKeypoints", kPyramidLevels, [](uint32_t i) { return kLevelKeypoints[i]; });
  append(s, "patchRadius", kPatchRadius);
  append(s, "angleBins", kAngleBins);
  append(s, "descriptorBits", kDescriptorBits);
  append(s, "descriptorWords", kDescriptorWords);
  append(s, "ratioNum", kRatioNum);
  append(s, "ratioDen", kRatioDen);
  append(s, "maxMatchDistance", kMaxMatchDistance);
  append(s, "ransacIterations", kRansacIterations);
  append(s, "minInliers", kMinInliers);
  append(s, "channels", kChannels);
  append(s, "keypointSize", sizeof(Keypoint));
  append(s, "matchSize", sizeof(Match));
  s += "\"inlierThreshold\":" + std::to_string(kInlierThreshold) + ",";
  s += "\"minDepth\":" + std::to_string((double)kMinDepth) + ",";
  s += "\"maxCanvasScale\":" + std::to_string(kMaxCanvasScale) + "}";
  return s.c_str();
}

// The generated tables. 0: kAngleBoundaries, int32[kAngleBins][2].
// 1: kBriefPatterns, int8[kAngleBins][kDescriptorBits][4]. Writes the size in
// bytes to *size.
WEB_EXPORT auto st_table(int32_t id, uint32_t *size) -> const void * {
  if (id == 0) {
    *size = sizeof(kAngleBoundaries);
    return kAngleBoundaries;
  }
  if (id == 1) {
    *size = sizeof(kBriefPatterns);
    return kBriefPatterns;
  }
  *size = 0;
  return nullptr;
}

// ---- V0, stage by stage ---------------------------------------------------------

// The same stage sequence as stitch_v0, timed like tools/profile_v0.cpp, and
// keeping every stage's result for the page to show and compare. Returns the
// projection used, kNone when there is no panorama.
WEB_EXPORT auto st_v0_run(uint8_t *rgb_a, uint32_t wa, uint32_t ha, uint8_t *rgb_b, uint32_t wb, uint32_t hb)
    -> int32_t {
  auto &v = g_v0;
  v = V0State{};
  const auto a = view_of(rgb_a, wa, ha), b = view_of(rgb_b, wb, hb);
  auto *ms = v.ms;

  const auto pre = timed(ms, kPreprocess, [&] { return std::array{ preprocess(a), preprocess(b) }; });
  v.keypoints = timed(ms, kDetect, [&] { return std::array{ detect(pre[0]), detect(pre[1]) }; });
  v.descriptors = timed(ms, kDescribe, [&] {
    return std::array{ describe(pre[0], *v.keypoints[0]), describe(pre[1], *v.keypoints[1]) };
  });
  v.matches = timed(ms, kMatch, [&] { return match(*v.descriptors[0], *v.descriptors[1]); });
  v.homography =
      timed(ms, kRansac, [&] { return ransac(*correspondences(*v.keypoints[0], *v.keypoints[1], *v.matches)); });
  if (!v.homography) return kNone;

  auto cylinder = std::optional<Cylinder>{};
  auto planar = std::optional<PlanarMapping>{};
  const auto projection = timed(ms, kSetup, [&] { return choose_projection(v.homography->h, a, b, cylinder, planar); });
  if (projection == kNone) return kNone;

  v.panorama = timed(ms, kWarp, [&] {
    return projection == kCylindrical ? warp_blend(a, b, cylinder->mapping) : warp_blend(a, b, *planar);
  });
  return projection;
}

// Milliseconds per stage of the last st_v0_run, kStageCount doubles.
WEB_EXPORT auto st_v0_ms() -> const double * { return g_v0.ms; }

WEB_EXPORT auto st_v0_keypoints(uint32_t image, uint32_t *len) -> const Keypoint * {
  *len = g_v0.keypoints[image] ? g_v0.keypoints[image]->len : 0;
  return g_v0.keypoints[image] ? g_v0.keypoints[image]->data : nullptr;
}

WEB_EXPORT auto st_v0_descriptors(uint32_t image, uint32_t *len) -> const Descriptor * {
  *len = g_v0.descriptors[image] ? g_v0.descriptors[image]->len : 0;
  return g_v0.descriptors[image] ? g_v0.descriptors[image]->data : nullptr;
}

WEB_EXPORT auto st_v0_matches(uint32_t *len) -> const Match * {
  *len = g_v0.matches ? g_v0.matches->len : 0;
  return g_v0.matches ? g_v0.matches->data : nullptr;
}

// The homography's 9 floats; *inliers is 0 when there is none.
WEB_EXPORT auto st_v0_homography(uint32_t *inliers) -> const float * {
  *inliers = g_v0.homography ? g_v0.homography->inliers : 0;
  return g_v0.homography ? g_v0.homography->h.m : nullptr;
}

// The panorama as RGB; its size goes to wh[0], wh[1].
WEB_EXPORT auto st_v0_panorama(uint32_t *wh) -> const uint8_t * {
  if (!g_v0.panorama) return nullptr;
  wh[0] = g_v0.panorama->width;
  wh[1] = g_v0.panorama->height;
  return g_v0.panorama->buffer.get();
}

// Drops what the last st_v0_run kept.
WEB_EXPORT auto st_v0_release() -> void { g_v0 = V0State{}; }

// ---- The CPU parts of the WebGPU version -------------------------------------------

// The first `count` outputs of the generator RANSAC draws its samples from
// (draw_samples), seeded with kRansacSeed. They don't depend on the matches, so
// V5 uploads them once and turns them into indices on the GPU.
WEB_EXPORT auto st_ransac_stream(uint32_t count) -> const uint64_t * {
  static auto stream = std::unique_ptr<uint64_t[]>{};
  stream = std::make_unique_for_overwrite<uint64_t[]>(count);
  auto rng = Generator::from_seed(kRansacSeed);
  for (auto i = uint32_t{ 0 }; i < count; ++i) stream[i] = rng.next();
  return stream.get();
}

// Stage 5's end and stage 6a for V5. The GPU found the correspondences, in
// match order, and the best 4-point hypothesis; this is the rest of V0's
// ransac (finish_ransac: the refit on that hypothesis's inliers), then the
// projection. `result` is V5's result buffer: kResultHeader words (number of
// correspondences, the best hypothesis's inliers, its index, flags, its 9
// floats), then the correspondences. Returns the projection, kNone when there is
// no panorama; ms gets the time of the refit and of the projection.
WEB_EXPORT auto st_gpu_refine(const uint32_t *result, uint32_t wa, uint32_t ha, uint32_t wb, uint32_t hb, double *ms)
    -> int32_t {
  auto &g = g_gpu;
  g.homography.reset();
  g.cylinder.reset();
  g.planar.reset();
  ms[0] = ms[1] = 0;
  const auto t = emscripten_get_now();
  const auto cs = gpu_correspondences(result);
  // ransac() needs 4 correspondences to draw a sample.
  if (cs->len >= 4) {
    auto best = RansacResult{ .h = Homography{}, .inliers = result[1] };
    std::memcpy(best.h.m, result + 4, sizeof best.h.m);
    g.homography = finish_ransac(best, *cs);
  }
  ms[0] = emscripten_get_now() - t;
  if (!g.homography) return kNone;
  return setup_projection(wa, ha, wb, hb, ms + 1);
}

// For the tests: what V0's best_hypothesis computes on the correspondences in
// V5's result buffer, hypothesis by hypothesis. Writes 11 words per sample to
// out: 1 if fit_homography gave a homography with finite entries (V5 counts no
// inliers for any other, as V0 finds none for it), its 9 floats, its inliers.
// Returns the number of samples, 0 with fewer than 4 correspondences.
WEB_EXPORT auto st_test_hypotheses(const uint32_t *result, uint32_t *out) -> uint32_t {
  const auto cs = gpu_correspondences(result);
  if (cs->len < 4) return 0;
  const auto samples = draw_samples(cs->len);
  auto rows = std::array<EquationRow, 8>{};
  for (auto k = uint32_t{ 0 }; k < samples->len; ++k) {
    const auto &s = samples->data[k];
    const auto sample = std::array{ cs->data[s[0]], cs->data[s[1]], cs->data[s[2]], cs->data[s[3]] };
    const auto h = fit_homography(sample.data(), 4, rows.data());
    auto *o = out + (uint64_t)k * 11;
    std::fill_n(o, 11, 0u);
    if (!h || !std::all_of(h->m, h->m + 9, [](float v) { return std::isfinite(v); })) continue;
    o[0] = 1;
    std::memcpy(o + 1, h->m, sizeof h->m);
    o[10] = count_inliers(*h, cs->data, cs->len);
  }
  return samples->len;
}

// ---- The CPU parts of the WebGPU ports of V1 to V4 ------------------------------------

// The keypoints a GPU version found, as KeypointList records.
WEB_EXPORT auto st_gpu_set_keypoints(uint32_t image, const Keypoint *data, uint32_t len) -> void {
  auto list = make_list<KeypointList>();
  list->len = std::min(len, kMaxKeypoints);
  std::copy_n(data, list->len, list->data);
  g_gpu.keypoints[image] = std::move(list);
  g_gpu.descriptors[image].reset();
}

WEB_EXPORT auto st_gpu_keypoints(uint32_t image, uint32_t *len) -> const Keypoint * {
  *len = g_gpu.keypoints[image] ? g_gpu.keypoints[image]->len : 0;
  return g_gpu.keypoints[image] ? g_gpu.keypoints[image]->data : nullptr;
}

// V1's stage 3, on the CPU: V0's describe on the blurred levels the GPU made.
// `levels` holds them one after the other from level 0, each width x height
// bytes. Returns the number of descriptors.
WEB_EXPORT auto st_gpu_describe(uint32_t image, const uint8_t *levels, uint32_t width, uint32_t height) -> uint32_t {
  auto &g = g_gpu;
  if (!g.keypoints[image]) return 0;
  auto pyramid = Pyramid{}; // only the blurred images, as V1's download_features
  auto w = width, h = height;
  auto at = uint64_t{ 0 };
  for (auto l = int32_t{ 0 }; l < kPyramidLevels; ++l) {
    pyramid[l].blurred = make_gray(w, h);
    std::copy_n(levels + at, (uint64_t)w * h, pyramid[l].blurred.buffer.get());
    at += (uint64_t)w * h;
    w = w * kPyramidOut / kPyramidIn;
    h = h * kPyramidOut / kPyramidIn;
  }
  g.descriptors[image] = describe(pyramid, *g.keypoints[image]);
  return g.descriptors[image]->len;
}

WEB_EXPORT auto st_gpu_descriptors(uint32_t image, uint32_t *len) -> const Descriptor * {
  *len = g_gpu.descriptors[image] ? g_gpu.descriptors[image]->len : 0;
  return g_gpu.descriptors[image] ? g_gpu.descriptors[image]->data : nullptr;
}

// V1's stage 4, on the CPU: V0's match. Returns the number of matches.
WEB_EXPORT auto st_gpu_match() -> uint32_t {
  auto &g = g_gpu;
  if (!g.descriptors[0] || !g.descriptors[1]) return 0;
  g.matches = match(*g.descriptors[0], *g.descriptors[1]);
  return g.matches->len;
}

// The matches a GPU version found (V2 to V4), as MatchList records.
WEB_EXPORT auto st_gpu_set_matches(const Match *data, uint32_t len) -> void {
  auto list = make_list<MatchList>();
  list->len = std::min(len, kMaxKeypoints);
  std::copy_n(data, list->len, list->data);
  g_gpu.matches = std::move(list);
}

// Stages 5 and 6a on the keypoints and matches set above: V0's RANSAC, and the
// projection. Returns it, kNone when there is no panorama; ms gets the time of
// each stage.
WEB_EXPORT auto st_gpu_ransac(uint32_t wa, uint32_t ha, uint32_t wb, uint32_t hb, double *ms) -> int32_t {
  return ransac_and_setup(wa, ha, wb, hb, ms);
}

namespace {

auto ransac_and_setup(uint32_t wa, uint32_t ha, uint32_t wb, uint32_t hb, double *ms) -> int32_t {
  auto &g = g_gpu;
  g.homography.reset();
  g.cylinder.reset();
  g.planar.reset();
  ms[0] = ms[1] = 0;
  if (!g.keypoints[0] || !g.keypoints[1] || !g.matches) return kNone;
  const auto t = emscripten_get_now();
  g.homography = ransac(*correspondences(*g.keypoints[0], *g.keypoints[1], *g.matches));
  ms[0] = emscripten_get_now() - t;
  if (!g.homography) return kNone;
  return setup_projection(wa, ha, wb, hb, ms + 1);
}

auto setup_projection(uint32_t wa, uint32_t ha, uint32_t wb, uint32_t hb, double *ms) -> int32_t {
  auto &g = g_gpu;
  const auto t = emscripten_get_now();
  // Only the sizes are read here; the pixels stay on the GPU.
  const auto a = view_of(nullptr, wa, ha), b = view_of(nullptr, wb, hb);
  const auto projection = choose_projection(g.homography->h, a, b, g.cylinder, g.planar);
  auto &m = g.mapping;
  m = MappingParams{};
  if (projection == kCylindrical) {
    const auto &c = g.cylinder->mapping;
    m.x0 = c.canvas.x0;
    m.y0 = c.canvas.y0;
    m.width = c.canvas.width;
    m.height = c.canvas.height;
    m.f = c.f;
    m.center_x = c.center_a.x;
    m.center_y = c.center_a.y;
    std::copy(c.ray_to_b.begin(), c.ray_to_b.end(), m.m);
  } else if (projection == kPlanar) {
    const auto &p = *g.planar;
    m.x0 = p.canvas.x0;
    m.y0 = p.canvas.y0;
    m.width = p.canvas.width;
    m.height = p.canvas.height;
    std::copy_n(p.h_inv.m, 9, m.m);
  }
  ms[0] = emscripten_get_now() - t;
  return projection;
}

auto gpu_correspondences(const uint32_t *result) -> std::unique_ptr<CorrespondenceList> {
  auto cs = make_list<CorrespondenceList>();
  cs->len = std::min(result[0], kMaxKeypoints);
  std::memcpy(cs->data, result + kResultHeader, cs->len * sizeof(Correspondence));
  return cs;
}
} // namespace

WEB_EXPORT auto st_gpu_mapping() -> const MappingParams * { return &g_gpu.mapping; }

// Per canvas column, cylindrical only.
WEB_EXPORT auto st_gpu_sin() -> const float * { return g_gpu.cylinder ? g_gpu.cylinder->sin_t.get() : nullptr; }
WEB_EXPORT auto st_gpu_cos() -> const float * { return g_gpu.cylinder ? g_gpu.cylinder->cos_t.get() : nullptr; }

WEB_EXPORT auto st_gpu_matches(uint32_t *len) -> const Match * {
  *len = g_gpu.matches ? g_gpu.matches->len : 0;
  return g_gpu.matches ? g_gpu.matches->data : nullptr;
}

WEB_EXPORT auto st_gpu_homography(uint32_t *inliers) -> const float * {
  *inliers = g_gpu.homography ? g_gpu.homography->inliers : 0;
  return g_gpu.homography ? g_gpu.homography->h.m : nullptr;
}

// ---- Comparing the two versions ----------------------------------------------------

// Compares the GPU's panorama (one RGBA word per pixel) with V0's (RGB).
// out[0]: bytes that differ, out[1]: the largest difference, out[2]: pixels
// that differ.
WEB_EXPORT auto st_compare(const uint8_t *rgba, const uint8_t *rgb, uint32_t pixels, uint32_t *out) -> void {
  auto bytes = uint32_t{ 0 }, largest = uint32_t{ 0 }, differing_pixels = uint32_t{ 0 };
  for (auto i = uint64_t{ 0 }; i < pixels; ++i) {
    auto any = false;
    for (auto c = uint32_t{ 0 }; c < kChannels; ++c) {
      const auto d = (uint32_t)std::abs((int32_t)rgba[i * 4 + c] - (int32_t)rgb[i * kChannels + c]);
      bytes += d != 0;
      largest = std::max(largest, d);
      any |= d != 0;
    }
    differing_pixels += any;
  }
  out[0] = bytes;
  out[1] = largest;
  out[2] = differing_pixels;
}

// The largest rectangle the photos cover in a panorama (src/frame.h): out gets
// x, y, width and height. Pixels are `stride` bytes apart: 3 for RGB, 4 for RGBA.
WEB_EXPORT auto st_crop_rect(const uint8_t *pixels, uint32_t width, uint32_t height, uint32_t stride, uint32_t *out)
    -> void {
  const auto r = largest_rectangle(covered_spans(pixels, width, height, stride));
  out[0] = r.x;
  out[1] = r.y;
  out[2] = r.width;
  out[3] = r.height;
}

// A panorama (RGB) warped onto its bounding rectangle (src/rectangle.cpp). out
// gets the width, the height, then RectangleReport's fields from scale to
// clamped (the 64-bit counts as their low 32 bits). Null when it can't be done.
// Release with st_free.
WEB_EXPORT auto st_rectangle(uint8_t *rgb, uint32_t width, uint32_t height, uint32_t *out) -> uint8_t * {
  auto report = RectangleReport{};
  const auto result = rectangled(ImageView{ .width = width, .height = height, .buffer = rgb }, &report);
  if (!result) return nullptr;
  const auto bytes = (uint64_t)result->width * result->height * kChannels;
  auto *copy = (uint8_t *)std::malloc(bytes);
  if (!copy) return nullptr;
  std::copy_n(result->buffer.get(), bytes, copy);
  const auto fields = std::array<uint32_t, 12>{ result->width,       result->height,      report.scale,
                                                report.work_width,   report.work_height,  report.seams,
                                                report.lines,        report.line_pieces,  report.mesh_columns,
                                                report.mesh_rows,    (uint32_t)report.unfilled, (uint32_t)report.clamped };
  std::copy(fields.begin(), fields.end(), out);
  return copy;
}

// ---- More than two images ------------------------------------------------------------
//
// V0 on n >= 3 images (st_many_v0_run), and the CPU steps of V5 on them: the
// refit of each neighbour pair's best hypothesis (st_many_gpu_pair), then the
// cameras, the canvas and the gains (st_many_gpu_solve). Both keep what the page
// compares, read with the st_many_* accessors: `which` is 0 for V0, 1 for V5.

namespace {

// A neighbour pair: its correspondences in match order, the homography and
// its inliers.
struct ManyPair {
  std::unique_ptr<CorrespondenceList> correspondences;
  std::optional<RansacResult> homography;
  std::unique_ptr<CorrespondenceList> inliers;
};

// What the GPU needs to draw the panorama: the canvas, and per image its
// MosaicMapping matrix (panorama ray -> homogeneous pixel) and gain.
struct ManyCanvas {
  int32_t x0;
  int32_t y0;
  uint32_t width;
  uint32_t height;
  float f;
  uint32_t images;
};

struct ManyView {
  float m[9];
  float gain;
};

struct ManyState {
  std::vector<ManyPair> pairs;
  std::optional<Rig> rig;
  std::optional<Mosaic> mosaic;
  std::optional<OwnedImage> panorama;  // V0 only
  ManyCanvas canvas;
  std::vector<ManyView> views;
  double ms[kStageCount];
};

auto g_many = std::array<ManyState, 2>{};

// The cameras, canvas and gains of the pairs in s; true if they make a panorama.
auto solve_many(ManyState &s, std::span<const ImageView> images, uint32_t stride) -> bool {
  auto pairs = std::vector<PairAlignment>{};
  for (const auto &p : s.pairs) {
    if (!p.homography) return false;
    pairs.push_back(PairAlignment{ .h = p.homography->h, .inliers = { p.inliers->data, p.inliers->len } });
  }
  s.rig = solve_rig(images, pairs);
  if (!s.rig) return false;
  s.mosaic = mosaic_mapping(images, *s.rig);
  if (!s.mosaic) return false;
  s.mosaic->gains = exposure_gains(images, s.mosaic->mapping, stride);
  const auto &c = s.mosaic->mapping.canvas;
  s.canvas = ManyCanvas{ .x0 = c.x0, .y0 = c.y0, .width = c.width, .height = c.height, .f = s.rig->f, .images = (uint32_t)images.size() };
  s.views.clear();
  for (auto k = uint32_t{ 0 }; k < images.size(); ++k) {
    auto v = ManyView{};
    std::copy(s.mosaic->to_pixel[k].begin(), s.mosaic->to_pixel[k].end(), v.m);
    v.gain = s.mosaic->gains[k];
    s.views.push_back(v);
  }
  return true;
}

auto views_of(const uint8_t *const *pixels, uint32_t n, uint32_t width, uint32_t height) -> std::vector<ImageView> {
  auto images = std::vector<ImageView>{};
  for (auto k = uint32_t{ 0 }; k < n; ++k) images.push_back(view_of((uint8_t *)pixels[k], width, height));
  return images;
}

} // namespace

// V0 on n >= 3 RGB images of one size, in order from left to right, as
// stitch_v0_many, timed by stage (the stage's time summed over images or
// pairs) and keeping what the page compares. Returns 1 when it made a
// panorama, 0 otherwise.
WEB_EXPORT auto st_many_v0_run(const uint8_t *const *rgb, uint32_t n, uint32_t width, uint32_t height) -> int32_t {
  auto &s = g_many[0];
  s = ManyState{};
  auto *ms = s.ms;
  const auto images = views_of(rgb, n, width, height);
  auto keypoints = std::vector<std::unique_ptr<KeypointList>>{};
  auto descriptors = std::vector<std::unique_ptr<DescriptorList>>{};
  for (const auto &img : images) {
    const auto pre = timed(ms, kPreprocess, [&] { return preprocess(img); });
    keypoints.push_back(timed(ms, kDetect, [&] { return detect(pre); }));
    descriptors.push_back(timed(ms, kDescribe, [&] { return describe(pre, *keypoints.back()); }));
  }
  for (auto i = uint32_t{ 0 }; i + 1 < n; ++i) {
    auto pair = ManyPair{};
    const auto matches = timed(ms, kMatch, [&] { return match(*descriptors[i], *descriptors[i + 1]); });
    timed(ms, kRansac, [&] {
      pair.correspondences = correspondences(*keypoints[i], *keypoints[i + 1], *matches);
      pair.homography = ransac(*pair.correspondences);
      if (pair.homography) pair.inliers = inliers_of(pair.homography->h, *pair.correspondences);
      return 0;
    });
    s.pairs.push_back(std::move(pair));
    if (!s.pairs.back().homography) return 0;
  }
  if (!timed(ms, kSetup, [&] { return solve_many(s, images, kChannels); })) return 0;
  s.panorama = timed(ms, kWarp, [&] {
    auto out = OwnedImage{
        .width = s.canvas.width,
        .height = s.canvas.height,
        .buffer = std::make_unique<uint8_t[]>((uint64_t)s.canvas.width * s.canvas.height * kChannels),
    };
    for (auto cy = uint32_t{ 0 }; cy < s.canvas.height; ++cy)
      for (auto cx = uint32_t{ 0 }; cx < s.canvas.width; ++cx)
        blend_pixel_many(images.data(), n, s.mosaic->gains.data(), s.mosaic->mapping, cx, cy,
                         &out.buffer[((uint64_t)cy * out.width + cx) * kChannels]);
    return out;
  });
  return 1;
}

// V5's stage 5 end for neighbour pair i: finish_ransac on the result buffer
// (as st_gpu_refine). Starts a new run when i is 0. Returns the inliers, 0
// when the pair has no homography; *ms gets the time.
WEB_EXPORT auto st_many_gpu_pair(uint32_t i, const uint32_t *result, double *ms) -> uint32_t {
  auto &s = g_many[1];
  if (i == 0) s = ManyState{};
  const auto t = emscripten_get_now();
  auto pair = ManyPair{ .correspondences = gpu_correspondences(result), .homography = {}, .inliers = {} };
  if (pair.correspondences->len >= 4) {
    auto best = RansacResult{ .h = Homography{}, .inliers = result[1] };
    std::memcpy(best.h.m, result + 4, sizeof best.h.m);
    pair.homography = finish_ransac(best, *pair.correspondences);
    if (pair.homography) pair.inliers = inliers_of(pair.homography->h, *pair.correspondences);
  }
  const auto inliers = pair.homography ? pair.homography->inliers : 0;
  if (s.pairs.size() <= i) s.pairs.resize(i + 1);
  s.pairs[i] = std::move(pair);
  *ms = emscripten_get_now() - t;
  return inliers;
}

// V5's cameras, canvas and gains from the pairs above, on the n RGBA images.
// Returns 1 when they make a panorama; *ms gets the time.
WEB_EXPORT auto st_many_gpu_solve(const uint8_t *const *rgba, uint32_t n, uint32_t width, uint32_t height, double *ms)
    -> int32_t {
  auto &s = g_many[1];
  const auto t = emscripten_get_now();
  const auto ok = s.pairs.size() + 1 == n && solve_many(s, views_of(rgba, n, width, height), 4);
  *ms = emscripten_get_now() - t;
  return ok ? 1 : 0;
}

WEB_EXPORT auto st_many_ms() -> const double * { return g_many[0].ms; }

// Neighbour pair i: its correspondences (*len of them), and in info the
// homography's inliers (0 if none) then its 9 floats.
WEB_EXPORT auto st_many_pair(uint32_t which, uint32_t i, uint32_t *len, uint32_t *info) -> const Correspondence * {
  const auto &s = g_many[which];
  *len = 0;
  std::fill_n(info, 10, 0u);
  if (i >= s.pairs.size() || !s.pairs[i].correspondences) return nullptr;
  const auto &p = s.pairs[i];
  *len = p.correspondences->len;
  if (p.homography) {
    info[0] = p.homography->inliers;
    std::memcpy(info + 1, p.homography->h.m, sizeof p.homography->h.m);
  }
  return p.correspondences->data;
}

// The canvas (null if there is no panorama) and the views of its images.
WEB_EXPORT auto st_many_canvas(uint32_t which) -> const ManyCanvas * {
  return g_many[which].mosaic ? &g_many[which].canvas : nullptr;
}

WEB_EXPORT auto st_many_views(uint32_t which) -> const ManyView * { return g_many[which].views.data(); }

// The rig: per image its rotation's 9 floats.
WEB_EXPORT auto st_many_rotations(uint32_t which) -> const Mat3 * {
  return g_many[which].rig ? g_many[which].rig->r.data() : nullptr;
}

// Per canvas column.
WEB_EXPORT auto st_many_sin(uint32_t which) -> const float * {
  return g_many[which].mosaic ? g_many[which].mosaic->sin_t.get() : nullptr;
}
WEB_EXPORT auto st_many_cos(uint32_t which) -> const float * {
  return g_many[which].mosaic ? g_many[which].mosaic->cos_t.get() : nullptr;
}

// V0's panorama as RGB; its size goes to wh[0], wh[1].
WEB_EXPORT auto st_many_panorama(uint32_t *wh) -> const uint8_t * {
  const auto &p = g_many[0].panorama;
  if (!p) return nullptr;
  wh[0] = p->width;
  wh[1] = p->height;
  return p->buffer.get();
}

WEB_EXPORT auto st_many_release(uint32_t which) -> void { g_many[which] = ManyState{}; }
