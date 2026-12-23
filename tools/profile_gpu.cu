// Panorama stitcher, CSC14120 Parallel Programming final project.
// Profiler for the GPU versions: where their time goes, inside and outside the kernels.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - NVIDIA. CUDA Runtime API reference, event management; NVTX 3.
//   - CSC14120 final project brief (requirements.pdf): timing rules.

//   build/profile_gpu <image_a> <image_b> [<image_c> ...] --version N [--runs N] [--csv PREFIX]
//   nsys profile --trace=cuda,nvtx build/profile_gpu <image_a> <image_b> --version N --nsys
//
// Timers disturb what they measure, so each question gets its own N runs
// (default 5):
//   A. End to end: no probe; the CPU clock with the device idle at both ends.
//   B. Stages: the device is synchronized at every stage boundary, so the CPU
//      clock there is valid and no stage pays for another's queued work. A
//      cudaEvent pair also gives the time between the same points on the GPU.
//      Work a version overlaps across stages (V4's uploads) is forced apart, so
//      the stages then add up to more than A.
//   C. Operations: a cudaEvent pair around each launch and copy, read back only
//      after the run. Allocation and release are host calls, timed by the CPU
//      clock; cudaFree waits for queued kernels, so this pass synchronizes
//      first to keep that wait out of its time.
// An event pair also measures part of the launch itself. "Event overhead" is
// what it reports for an empty kernel; it matters for the sort's thousands of
// kernels of a few microseconds. Raw times are printed and written; subtract
// calls * overhead for an estimate of the kernels alone.
// "Other" is B's wall time minus C's raw operation times: launch overhead,
// waiting, and for stages on the CPU the stage itself. It can be negative where
// event overhead exceeds it.
//
// More than two images (left to right) only for the versions that stitch them.
// --nsys makes one warm-up and one run with nothing but NVTX ranges: "run", and
// one per stage inside it.
// --csv writes PREFIX_summary.csv, PREFIX_stages.csv and PREFIX_ops.csv.

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "cuda_util.h"
#include "image_io.h"
#include "print.h"
#include "versions.h"

namespace {

using clock = std::chrono::high_resolution_clock;

constexpr auto kStageCount = (int32_t)Stage::kCount;

// Every version that reports to a probe, by its number. V0 has profile_v0.
using ProbedStitchFn = auto (*)(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;
constexpr ProbedStitchFn kProbedVersions[] = {nullptr, stitch_v1, stitch_v2, stitch_v3, stitch_v4, stitch_v5};
// More than two images: only the versions that stitch them.
using ProbedMosaicFn = auto (*)(std::span<const ImageView> images, Probe& probe) -> std::optional<OwnedImage>;
constexpr ProbedMosaicFn kProbedMosaicVersions[] = {nullptr, nullptr, nullptr, nullptr, nullptr, stitch_v5_many};

// One run of `version` on `images`, reporting to `probe` if there is one.
auto stitch_once(int32_t version, std::span<ImageView> images, Probe* probe) -> std::optional<OwnedImage> {
  if (images.size() == 2) return probe ? kProbedVersions[version](images.data(), *probe) : kVersions[version].stitch(images.data());
  return probe ? kProbedMosaicVersions[version](images, *probe) : kVersions[version].stitch_many(images);
}
static_assert(std::size(kProbedVersions) == kVersionCount, "add the new version here");

struct StageInfo {
  std::string_view id;
  std::string_view name;
};

// In Stage's order. Numbered as in profile_v0.
constexpr auto kStages = std::array<StageInfo, kStageCount>{
    StageInfo{"U", "Upload images"},
    StageInfo{"1", "Preprocess (gray + pyramid + blur, both images)"},
    StageInfo{"2", "Detect (FAST + Harris + NMS + top-K, all levels)"},
    StageInfo{"D", "Download data for the CPU stages"},
    StageInfo{"3", "Describe (orientation + rotated BRIEF)"},
    StageInfo{"4", "Match (Hamming, ratio test, cross-check)"},
    StageInfo{"5", "RANSAC homography"},
    StageInfo{"6a", "Warp setup (camera, canvas, tables)"},
    StageInfo{"6b", "Warp + blend"},
    StageInfo{"P", "Download panorama"},
    StageInfo{"F", "Free device memory"},
};

constexpr auto kKindNames = std::array<std::string_view, 4>{"kernel", "copy", "alloc", "free"};

auto ms_since(clock::time_point start) -> double {
  return std::chrono::duration<double, std::milli>(clock::now() - start).count();
}

auto synchronize() -> void { check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

auto elapsed_ms(cudaEvent_t start, cudaEvent_t end) -> double {
  auto ms = 0.0f;
  check(cudaEventElapsedTime(&ms, start, end), "cudaEventElapsedTime");
  return (double)ms;
}

auto record(cudaEvent_t event, cudaStream_t stream = nullptr) -> void {
  check(cudaEventRecord(event, stream), "cudaEventRecord");
}

// Events created up front, so creating them isn't timed.
class EventPool {
 public:
  explicit EventPool(uint64_t count) : events_(count) {
    for (auto& e : events_) check(cudaEventCreate(&e), "cudaEventCreate");
  }
  EventPool(const EventPool&) = delete;
  auto operator=(const EventPool&) -> EventPool& = delete;
  ~EventPool() {
    for (auto e : events_) cudaEventDestroy(e);
  }

  auto next() -> cudaEvent_t {
    if (used_ == events_.size()) {
      println(stderr, "event pool of {} is too small", events_.size());
      std::exit(1);
    }
    return events_[used_++];
  }
  auto reset() -> void { used_ = 0; }

 private:
  std::vector<cudaEvent_t> events_;
  uint64_t used_ = 0;
};

// ---- Pass B -------------------------------------------------------------------

struct StageTimes {
  std::array<double, kStageCount> wall{};
  std::array<double, kStageCount> gpu{};
};

class StageProbe final : public Probe {
 public:
  auto begin_stage(Stage stage) -> void override {
    end_stages();
    current_ = (int32_t)stage;
    start_ = events_.next();
    end_ = events_.next();
    start_time_ = clock::now();  // the device is idle: end_stages or run_stages synchronized
    record(start_);
  }
  auto end_stages() -> void override {
    if (current_ < 0) return;
    record(end_);
    synchronize();
    times_.wall[current_] += ms_since(start_time_);
    times_.gpu[current_] += elapsed_ms(start_, end_);
    current_ = -1;
  }
  auto take() -> StageTimes {
    events_.reset();
    return std::exchange(times_, {});
  }

 private:
  EventPool events_{64 * kStageCount};  // a stage is entered once per pair of images, up to 11 pairs
  StageTimes times_;
  int32_t current_ = -1;
  cudaEvent_t start_, end_;
  clock::time_point start_time_;
};

// ---- Pass C -------------------------------------------------------------------

struct OpKey {
  int32_t stage;
  OpKind kind;
  std::string name;
  auto operator<=>(const OpKey&) const = default;
};

struct OpTotal {
  uint64_t count = 0;
  uint64_t bytes = 0;
  double ms = 0;
};

// Counts timed operations, to size the event pool.
struct CountingProbe final : Probe {
  uint64_t events = 0;
  auto begin_op(OpKind, const char*, uint64_t, cudaStream_t) -> void override { events += 2; }
};

class OpProbe final : public Probe {
 public:
  explicit OpProbe(uint64_t events) : events_(events) { ops_.reserve(events / 2); }

  auto begin_stage(Stage stage) -> void override { stage_ = (int32_t)stage; }
  auto begin_op(OpKind kind, const char* name, uint64_t bytes, cudaStream_t stream) -> void override {
    ops_.push_back(Op{.stage = stage_, .kind = kind, .name = name, .bytes = bytes, .stream = stream});
    auto& op = ops_.back();
    if (kind == OpKind::kAlloc) peak_ = std::max(peak_, allocated_ += bytes);
    if (kind == OpKind::kFree) allocated_ -= bytes;
    if (on_host(kind)) {
      if (kind == OpKind::kFree) synchronize();
      start_time_ = clock::now();
    } else {
      op.start = events_.next();
      op.end = events_.next();
      record(op.start, stream);
    }
  }
  auto end_op() -> void override {
    auto& op = ops_.back();
    if (on_host(op.kind)) {
      op.ms = ms_since(start_time_);
    } else {
      record(op.end, op.stream);
    }
  }

  // Reads the events of one finished run and adds it to the totals.
  auto finish_run() -> void {
    synchronize();
    for (const auto& op : ops_) {
      auto& total = totals_[OpKey{.stage = op.stage, .kind = op.kind, .name = op.name}];
      ++total.count;
      total.bytes += op.bytes;
      total.ms += on_host(op.kind) ? op.ms : elapsed_ms(op.start, op.end);
    }
    ops_.clear();
    events_.reset();
  }
  auto totals() const -> const std::map<OpKey, OpTotal>& { return totals_; }
  auto peak_bytes() const -> uint64_t { return peak_; }

 private:
  struct Op {
    int32_t stage;
    OpKind kind;
    const char* name;
    uint64_t bytes;
    cudaStream_t stream;  // its events go there too
    cudaEvent_t start{}, end{};
    double ms = 0;
  };
  static auto on_host(OpKind kind) -> bool { return kind == OpKind::kAlloc || kind == OpKind::kFree; }

  EventPool events_;
  std::vector<Op> ops_;
  std::map<OpKey, OpTotal> totals_;
  int32_t stage_ = 0;
  uint64_t allocated_ = 0, peak_ = 0;
  clock::time_point start_time_;
};

// ---- nsys ---------------------------------------------------------------------

class NvtxProbe final : public Probe {
 public:
  auto begin_stage(Stage stage) -> void override {
    end_stages();
    const auto& info = kStages[(int32_t)stage];
    nvtxRangePushA((std::string("stage ") + std::string(info.id) + " " + std::string(info.name)).c_str());
    open_ = true;
  }
  auto end_stages() -> void override {
    if (open_) nvtxRangePop();
    open_ = false;
  }

 private:
  bool open_ = false;
};

// ---- Report -------------------------------------------------------------------

struct Report {
  std::string gpu;
  int32_t version;
  uint32_t count;          // images
  uint32_t width, height;  // of image A
  uint32_t out_width, out_height;
  int32_t runs;
  double end_to_end_avg, end_to_end_min;
  std::array<double, kStageCount> wall_avg, wall_min, gpu_avg;
  std::map<OpKey, OpTotal> ops;  // totals over all runs
  uint64_t peak_bytes;
  double event_overhead_us;

  // Whether the stage used the GPU at all.
  auto on_gpu(int32_t stage) const -> bool {
    return std::any_of(ops.begin(), ops.end(), [&](const auto& entry) { return entry.first.stage == stage; });
  }
  // Average per run over one stage (or all, for stage < 0) and kind.
  auto op_ms(int32_t stage, OpKind kind) const -> double {
    auto ms = 0.0;
    for (const auto& [key, total] : ops)
      if ((stage < 0 || key.stage == stage) && key.kind == kind) ms += total.ms;
    return ms / runs;
  }
  auto op_count(OpKind kind) const -> uint64_t {
    auto count = uint64_t{0};
    for (const auto& [key, total] : ops) count += key.kind == kind ? total.count : 0;
    return count / runs;
  }
  auto copied_bytes() const -> uint64_t {
    auto bytes = uint64_t{0};
    for (const auto& [key, total] : ops) bytes += key.kind == OpKind::kCopy ? total.bytes : 0;
    return bytes / runs;
  }
  auto wall_total() const -> double {
    auto ms = 0.0;
    for (const auto w : wall_avg) ms += w;
    return ms;
  }
};

constexpr auto kMB = 1e6;

auto print_report(const Report& r) -> void {
  if (r.count == 2) {
    println(stdout, "V{} profile on {}: {}x{} pair -> {}x{}, average of {} runs per pass after 1 warm-up", r.version, r.gpu,
            r.width, r.height, r.out_width, r.out_height, r.runs);
  } else {
    println(stdout, "V{} profile on {}: {} images of {}x{} -> {}x{}, average of {} runs per pass after 1 warm-up", r.version,
            r.gpu, r.count, r.width, r.height, r.out_width, r.out_height, r.runs);
  }
  println(stdout, "");
  // Same row format as profile_v0.
  println(stdout, "| Stage | Avg (ms) | Min (ms) | Share |");
  println(stdout, "|---|---:|---:|---:|");
  const auto total = r.wall_total();
  for (auto s = int32_t{0}; s < kStageCount; ++s)
    println(stdout, "| {} {}{} | {:.2f} | {:.2f} | {:.1f}% |", kStages[s].id, kStages[s].name,
            r.on_gpu(s) ? " *" : "", r.wall_avg[s], r.wall_min[s], 100 * r.wall_avg[s] / total);
  println(stdout, "* uses the GPU; wall time, device synchronized at both ends");
  println(stdout, "");
  println(stdout, "| Stage | Wall (ms) | GPU events (ms) | Kernels (ms) | Copies (ms) | Alloc + free (ms) | Other (ms) |");
  println(stdout, "|---|---:|---:|---:|---:|---:|---:|");
  for (auto s = int32_t{0}; s < kStageCount; ++s) {
    const auto kernels = r.op_ms(s, OpKind::kKernel), copies = r.op_ms(s, OpKind::kCopy);
    const auto memory = r.op_ms(s, OpKind::kAlloc) + r.op_ms(s, OpKind::kFree);
    println(stdout, "| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |", kStages[s].id, r.wall_avg[s],
            r.gpu_avg[s], kernels, copies, memory, r.wall_avg[s] - kernels - copies - memory);
  }
  println(stdout, "");
  println(stdout, "End to end, no probes: avg {:.2f} ms, min {:.2f} ms (stages above add up to {:.2f} ms)", r.end_to_end_avg,
          r.end_to_end_min, total);
  println(stdout, "Kernels {:.2f} ms in {} launches; copies {:.2f} ms, {:.1f} MB in {}; alloc + free {:.2f} ms, {} buffers",
          r.op_ms(-1, OpKind::kKernel), r.op_count(OpKind::kKernel), r.op_ms(-1, OpKind::kCopy),
          (double)r.copied_bytes() / kMB, r.op_count(OpKind::kCopy),
          r.op_ms(-1, OpKind::kAlloc) + r.op_ms(-1, OpKind::kFree), r.op_count(OpKind::kAlloc));
  println(stdout, "Event overhead: {:.2f} us per launch, {:.2f} ms of the kernel time above", r.event_overhead_us,
          r.event_overhead_us * (double)r.op_count(OpKind::kKernel) / 1000);
  println(stdout, "Peak device memory in use: {:.1f} MB", (double)r.peak_bytes / kMB);
  println(stdout, "");

  auto sorted = std::vector<std::pair<OpKey, OpTotal>>(r.ops.begin(), r.ops.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto& p, const auto& q) { return p.second.ms > q.second.ms; });
  println(stdout, "| Operation | Kind | Stage | Calls | Total (ms) | Each (us) |");
  println(stdout, "|---|---|---|---:|---:|---:|");
  for (const auto& [key, op] : sorted)
    println(stdout, "| {} | {} | {} | {} | {:.3f} | {:.1f} |", key.name, kKindNames[(int32_t)key.kind],
            kStages[key.stage].id, op.count / r.runs, op.ms / r.runs, 1000 * op.ms / (double)op.count);
}

auto open_csv(const std::string& path) -> std::FILE* {
  auto* f = std::fopen(path.c_str(), "w");
  if (!f) {
    println(stderr, "cannot write {}", path);
    std::exit(1);
  }
  return f;
}

auto write_csv(const Report& r, const std::string& prefix) -> void {
  auto* f = open_csv(prefix + "_summary.csv");
  println(f, "version,gpu,width,height,out_width,out_height,runs,end_to_end_avg_ms,end_to_end_min_ms,stages_ms,kernel_ms,copy_ms,"
             "alloc_ms,free_ms,launches,copies,copied_bytes,allocations,peak_bytes,event_overhead_us");
  println(f, "{},\"{}\",{},{},{},{},{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{},{},{},{},{},{:.4f}", r.version, r.gpu, r.width, r.height,
          r.out_width, r.out_height, r.runs, r.end_to_end_avg, r.end_to_end_min, r.wall_total(),
          r.op_ms(-1, OpKind::kKernel), r.op_ms(-1, OpKind::kCopy), r.op_ms(-1, OpKind::kAlloc), r.op_ms(-1, OpKind::kFree),
          r.op_count(OpKind::kKernel), r.op_count(OpKind::kCopy), r.copied_bytes(), r.op_count(OpKind::kAlloc), r.peak_bytes,
          r.event_overhead_us);
  std::fclose(f);

  f = open_csv(prefix + "_stages.csv");
  println(f, "stage,name,on_gpu,wall_avg_ms,wall_min_ms,gpu_event_ms,kernel_ms,copy_ms,alloc_ms,free_ms");
  for (auto s = int32_t{0}; s < kStageCount; ++s)
    println(f, "{},\"{}\",{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}", kStages[s].id, kStages[s].name,
            r.on_gpu(s) ? 1 : 0, r.wall_avg[s], r.wall_min[s], r.gpu_avg[s], r.op_ms(s, OpKind::kKernel),
            r.op_ms(s, OpKind::kCopy), r.op_ms(s, OpKind::kAlloc), r.op_ms(s, OpKind::kFree));
  std::fclose(f);

  f = open_csv(prefix + "_ops.csv");
  println(f, "stage,kind,name,calls,total_ms,bytes");
  for (const auto& [key, op] : r.ops)
    println(f, "{},{},{},{},{:.4f},{}", kStages[key.stage].id, kKindNames[(int32_t)key.kind], key.name, op.count / r.runs,
            op.ms / r.runs, op.bytes / r.runs);
  std::fclose(f);
}

auto gpu_name() -> std::string {
  auto props = cudaDeviceProp{};
  check(cudaGetDeviceProperties(&props, 0), "cudaGetDeviceProperties");
  return props.name;
}

__global__ void empty_kernel() {}

// What an event pair reports for a kernel that does nothing: the median of many.
auto measure_event_overhead_us() -> double {
  constexpr auto kSamples = uint64_t{501};
  auto events = EventPool(2 * kSamples);
  auto pairs = std::vector<std::pair<cudaEvent_t, cudaEvent_t>>(kSamples);
  auto probe = Probe{};
  for (auto& [start, end] : pairs) {
    start = events.next();
    end = events.next();
    record(start);
    launch(probe, "empty", empty_kernel, 1, 1);
    record(end);
  }
  synchronize();
  auto us = std::vector<double>{};
  for (const auto& [start, end] : pairs) us.push_back(1000 * elapsed_ms(start, end));
  std::nth_element(us.begin(), us.begin() + kSamples / 2, us.end());
  return us[kSamples / 2];
}

auto measure(int32_t version, std::span<ImageView> images, uint32_t out_width, uint32_t out_height, int32_t runs)
    -> Report {
  auto r = Report{.gpu = gpu_name(), .version = version, .count = (uint32_t)images.size(), .width = images[0].width, .height = images[0].height, .out_width = out_width,
                  .out_height = out_height, .runs = runs, .end_to_end_avg = 0,
                  .end_to_end_min = std::numeric_limits<double>::infinity(), .wall_avg = {}, .wall_min = {}, .gpu_avg = {},
                  .ops = {}, .peak_bytes = 0, .event_overhead_us = measure_event_overhead_us()};
  // Pass A.
  for (auto i = int32_t{0}; i < runs; ++i) {
    synchronize();
    const auto start = clock::now();
    const auto result = stitch_once(version, images, nullptr);
    synchronize();
    const auto ms = ms_since(start);
    r.end_to_end_avg += ms / runs;
    r.end_to_end_min = std::min(r.end_to_end_min, ms);
  }
  // Pass B.
  r.wall_min.fill(std::numeric_limits<double>::infinity());
  auto stage_probe = StageProbe{};
  for (auto i = int32_t{0}; i < runs; ++i) {
    synchronize();
    const auto result = stitch_once(version, images, &stage_probe);
    const auto times = stage_probe.take();
    for (auto s = int32_t{0}; s < kStageCount; ++s) {
      r.wall_avg[s] += times.wall[s] / runs;
      r.wall_min[s] = std::min(r.wall_min[s], times.wall[s]);
      r.gpu_avg[s] += times.gpu[s] / runs;
    }
  }
  // Pass C.
  auto counter = CountingProbe{};
  stitch_once(version, images, &counter);
  auto op_probe = OpProbe(counter.events);
  for (auto i = int32_t{0}; i < runs; ++i) {
    synchronize();
    const auto result = stitch_once(version, images, &op_probe);
    op_probe.finish_run();
  }
  r.ops = op_probe.totals();
  r.peak_bytes = op_probe.peak_bytes();
  return r;
}

[[noreturn]] auto usage(std::string_view prog) -> void {
  println(stderr, "usage: {} <image_a> <image_b> [<image_c> ...] --version <1..{}> [--runs N] [--csv PREFIX] [--nsys]", prog,
          kVersionCount - 1);
  std::exit(1);
}

}  // namespace

auto main(int argc, char** argv) -> int {
  auto paths = std::vector<const char*>{};
  auto version = int32_t{0};
  auto runs = int32_t{5};
  auto csv = std::string{};
  auto nsys = false;
  for (auto i = int{1}; i < argc; ++i) {
    const auto arg = std::string_view{argv[i]};
    if (arg == "--version" && i + 1 < argc) {
      version = std::atoi(argv[++i]);
    } else if (arg == "--runs" && i + 1 < argc) {
      runs = std::atoi(argv[++i]);
    } else if (arg == "--csv" && i + 1 < argc) {
      csv = argv[++i];
    } else if (arg == "--nsys") {
      nsys = true;
    } else if (!arg.starts_with('-')) {
      paths.push_back(argv[i]);
    } else {
      usage(argv[0]);
    }
  }
  if (paths.size() < 2 || runs < 1 || version < 1 || version >= kVersionCount) usage(argv[0]);
  if (paths.size() > 2 && !kProbedMosaicVersions[version]) {
    println(stderr, "V{} stitches two images only", version);
    return 1;
  }
  auto images = std::vector<ImageView>{};
  for (const auto* path : paths) images.push_back(load_image(path));

  synchronize();  // creates the CUDA context, so it isn't timed below
  const auto placing = clock::now();
  auto inputs = place_inputs(kVersions[version], images);
  const auto placing_ms = ms_since(placing);

  // Warm-up, excluded from timing: loads the kernels.
  auto panorama = stitch_once(version, inputs.views, nullptr);
  if (!panorama) {
    println(stderr, "no panorama for these images; nothing to profile");
    return 1;
  }
  const auto out_width = panorama->width, out_height = panorama->height;
  panorama.reset();  // lets the version reuse the memory

  if (nsys) {
    synchronize();
    nvtxRangePushA("run");
    auto probe = NvtxProbe{};
    const auto result = stitch_once(version, inputs.views, &probe);
    synchronize();
    nvtxRangePop();
  } else {
    const auto report = measure(version, inputs.views, out_width, out_height, runs);
    print_report(report);
    if (kVersions[version].place_input)
      println(stdout, "\nCopying the loaded images to page-locked memory: {:.2f} ms, once, not in any time above", placing_ms);
    if (!csv.empty()) write_csv(report, csv);
  }
  for (auto& image : images) stbi_image_free(image.buffer);
  return 0;
}
