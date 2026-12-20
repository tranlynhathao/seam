// Panorama stitcher, CSC14120 Parallel Programming final project.
// Per-stage V0 profiler.
//
// Authors: Bui Huy Giap
// Sources and references:
//   - G. Amdahl. Validity of the single processor approach to achieving large scale computing
//     capabilities. AFIPS 1967.
//   - CSC14120 final project brief (requirements.pdf): command line, timing rules.

// Per-stage timing of V0 on one image pair, with an Amdahl estimate.
//   build/profile_v0 <image_a> <image_b> [--runs N] [--plan 1,2,3,4,5,6b]
//
// Runs the same stage sequence as stitch_v0 (it includes v0.cpp to reach the
// stage functions), once untimed as a warm-up and then N timed runs (default
// 5). Image loading is excluded. Prints a Markdown table of the average and
// minimum time per stage and each stage's share of the total, then the
// Amdahl limit 1 / (1 - p) for the stages listed in --plan.
//
// Stage 6 is split: 6a is the host-side setup (camera estimate, canvas
// bounds, sin/cos tables), 6b the per-pixel warp and blend. The default plan
// accelerates every stage except 6a.

#define STB_IMAGE_IMPLEMENTATION
#include "image_io.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

#include "print.h"
#include "v0.cpp"

namespace {

enum Stage : int32_t { kPreprocess, kDetect, kDescribe, kMatch, kRansac, kSetup, kWarp, kStageCount };

struct StageInfo {
  std::string_view id;
  std::string_view name;
};

constexpr auto kStages = std::array<StageInfo, kStageCount>{
    StageInfo{.id = "1", .name = "Preprocess (gray + pyramid + blur, both images)"},
    StageInfo{.id = "2", .name = "Detect (FAST + Harris + NMS + top-K, all levels)"},
    StageInfo{.id = "3", .name = "Describe (orientation + rotated BRIEF)"},
    StageInfo{.id = "4", .name = "Match (Hamming, ratio test, cross-check)"},
    StageInfo{.id = "5", .name = "RANSAC homography"},
    StageInfo{.id = "6a", .name = "Warp setup (camera, canvas, tables)"},
    StageInfo{.id = "6b", .name = "Warp + blend"},
};

using StageTimes = std::array<double, kStageCount>;

struct Run {
  StageTimes ms;
  uint32_t width;   // panorama size, 0 if stitching failed
  uint32_t height;
  std::string_view projection;
};

using clock = std::chrono::high_resolution_clock;

// Calls f() and adds its duration to ms[stage]. Returns f's result.
template <class F>
auto timed(StageTimes& ms, Stage stage, F f) {
  const auto t0 = clock::now();
  auto result = f();
  ms[stage] += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  return result;
}

// One pass through the same stages as stitch_v0, timed stage by stage.
auto run_stages(ImageView images[2]) -> Run {
  auto run = Run{.ms = {}, .width = 0, .height = 0, .projection = "none"};
  auto& ms = run.ms;
  const auto& a = images[0];
  const auto& b = images[1];

  const auto pre = timed(ms, kPreprocess, [&] { return std::array{preprocess(a), preprocess(b)}; });
  const auto keypoints = timed(ms, kDetect, [&] { return std::array{detect(pre[0]), detect(pre[1])}; });
  const auto descriptors =
      timed(ms, kDescribe, [&] { return std::array{describe(pre[0], *keypoints[0]), describe(pre[1], *keypoints[1])}; });
  const auto matches = timed(ms, kMatch, [&] { return match(*descriptors[0], *descriptors[1]); });
  const auto homography =
      timed(ms, kRansac, [&] { return ransac(*correspondences(*keypoints[0], *keypoints[1], *matches)); });
  if (!homography) return run;

  // Same choice as stitch_v0: cylindrical when the camera is recovered,
  // planar otherwise.
  auto cylindrical = std::optional<Cylinder>{};
  auto planar = std::optional<PlanarMapping>{};
  timed(ms, kSetup, [&] {
    if (const auto camera = camera_from_homography(homography->h, a, b)) cylindrical = cylindrical_mapping(a, b, homography->h, camera->f);
    if (!cylindrical) planar = planar_mapping(a, b, homography->h);
    return 0;
  });
  if (!cylindrical && !planar) return run;

  const auto panorama = timed(ms, kWarp, [&] {
    return cylindrical ? warp_blend(a, b, cylindrical->mapping) : warp_blend(a, b, *planar);
  });
  run.width = panorama.width;
  run.height = panorama.height;
  run.projection = cylindrical ? "cylindrical" : "planar";
  return run;
}

// Parses "1,2,3,4,5,6b" into a per-stage flag. Exits on an unknown id.
auto parse_plan(std::string_view list) -> std::array<bool, kStageCount> {
  auto plan = std::array<bool, kStageCount>{};
  while (!list.empty()) {
    const auto comma = list.find(',');
    const auto id = list.substr(0, comma);
    auto found = false;
    for (auto s = int32_t{0}; s < kStageCount; ++s)
      if (kStages[s].id == id) found = plan[s] = true;
    if (!found) {
      println(stderr, "unknown stage '{}' in --plan (use 1, 2, 3, 4, 5, 6a, 6b)", id);
      std::exit(1);
    }
    list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
  }
  return plan;
}

[[noreturn]] auto usage(std::string_view prog) -> void {
  println(stderr, "usage: {} <image_a> <image_b> [--runs N] [--plan 1,2,3,4,5,6b]", prog);
  std::exit(1);
}

}  // namespace

auto main(int argc, char** argv) -> int {
  auto paths = std::array<const char*, 2>{};
  auto npaths = int32_t{0};
  auto runs = int32_t{5};
  auto plan_list = std::string_view{"1,2,3,4,5,6b"};
  for (auto i = int{1}; i < argc; ++i) {
    const auto arg = std::string_view{argv[i]};
    if (arg == "--runs" && i + 1 < argc) {
      runs = std::atoi(argv[++i]);
    } else if (arg == "--plan" && i + 1 < argc) {
      plan_list = argv[++i];
    } else if (!arg.starts_with('-') && npaths < 2) {
      paths[npaths++] = argv[i];
    } else {
      usage(argv[0]);
    }
  }
  if (npaths != 2 || runs < 1) usage(argv[0]);
  const auto plan = parse_plan(plan_list);

  auto images = std::array{load_image(paths[0]), load_image(paths[1])};

  // Warm-up, excluded from timing.
  const auto first = run_stages(images.data());
  if (first.width == 0) {
    println(stderr, "no panorama for this pair; nothing to profile");
    return 1;
  }

  auto total = StageTimes{};
  auto best = StageTimes{};
  best.fill(std::numeric_limits<double>::infinity());
  auto best_sum = std::numeric_limits<double>::infinity();
  for (auto r = int32_t{0}; r < runs; ++r) {
    const auto run = run_stages(images.data());
    auto sum = 0.0;
    for (auto s = int32_t{0}; s < kStageCount; ++s) {
      total[s] += run.ms[s];
      best[s] = std::min(best[s], run.ms[s]);
      sum += run.ms[s];
    }
    best_sum = std::min(best_sum, sum);
  }

  // stitch_v0 itself, end to end, as a check that the stages above cover it.
  auto stitch_total = 0.0;
  for (auto r = int32_t{0}; r < runs; ++r) {
    const auto t0 = clock::now();
    const auto panorama = stitch_v0(images.data());
    stitch_total += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  }

  auto avg_sum = 0.0;
  for (const auto t : total) avg_sum += t / runs;

  println(stdout, "V0 profile: {}x{} + {}x{} -> {}x{} ({}), average of {} runs after 1 warm-up", images[0].width,
          images[0].height, images[1].width, images[1].height, first.width, first.height, first.projection, runs);
  println(stdout, "");
  println(stdout, "| Stage | Avg (ms) | Min (ms) | Share |");
  println(stdout, "|---|---:|---:|---:|");
  auto p = 0.0;
  for (auto s = int32_t{0}; s < kStageCount; ++s) {
    const auto avg = total[s] / runs;
    const auto share = avg / avg_sum;
    if (plan[s]) p += share;
    println(stdout, "| {} {}{} | {:.2f} | {:.2f} | {:.1f}% |", kStages[s].id, kStages[s].name, plan[s] ? " *" : "", avg,
            best[s], 100 * share);
  }
  println(stdout, "| **Total** | **{:.2f}** | **{:.2f}** | 100% |", avg_sum, best_sum);
  println(stdout, "");
  println(stdout, "stitch_v0 end to end: {:.2f} ms average (sum of stages above: {:.2f} ms)", stitch_total / runs, avg_sum);
  println(stdout, "Amdahl: stages marked * (--plan {}) take p = {:.4f} of V0's time;", plan_list, p);
  if (p < 1) {
    println(stdout, "end-to-end speedup can never exceed 1 / (1 - p) = {:.1f}x", 1 / (1 - p));
  } else {
    println(stdout, "every stage is in the plan, so Amdahl gives no bound");
  }

  stbi_image_free(images[0].buffer);
  stbi_image_free(images[1].buffer);
  return 0;
}
