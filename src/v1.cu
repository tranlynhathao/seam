// Panorama stitcher, CSC14120 Parallel Programming final project.
// V1: basic CUDA. One kernel per step, one thread per pixel (or candidate),
// everything in global memory. Preprocessing, detection and warping run on the
// GPU (src/gpu_stages.h); description, matching and RANSAC still run on the CPU.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/gpu_stages.h and src/cpu_stages.h.

#include "v1.h"

#include <array>
#include <memory>
#include <optional>

#include "cpu_stages.h"
#include "cuda_util.h"
#include "gpu_stages.h"

namespace {

struct HostFeatures {
  Pyramid pyramid;  // only the blurred images are filled in
  std::unique_ptr<KeypointList> keypoints;
};

auto download_features(Probe& probe, const DevicePyramid& pyramid, const DeviceKeypoints& keypoints) -> HostFeatures {
  auto out = HostFeatures{.pyramid = {}, .keypoints = make_list<KeypointList>()};
  for (auto l = int32_t{0}; l < kPyramidLevels; ++l) {
    const auto& src = pyramid[l].blurred;
    out.pyramid[l].blurred = make_gray(src.width, src.height);
    download(probe, "blurred_level", out.pyramid[l].blurred.buffer.get(), src.buffer.get(), src.pixels());
  }
  download(probe, "keypoints", out.keypoints->data, keypoints.data.get(), keypoints.len);
  out.keypoints->len = keypoints.len;
  return out;
}

auto run_pipeline(const ImageView& a, const ImageView& b, Probe& probe) -> std::optional<OwnedImage> {
  probe.begin_stage(Stage::kUpload);
  const auto rgb = std::array{upload_rgb(probe, a), upload_rgb(probe, b)};
  const auto host_tables = make_tables();
  const auto tables = DeviceBuffer<Tables>(probe, 1);
  upload(probe, "tables", tables.get(), &host_tables, 1);

  probe.begin_stage(Stage::kPreprocess);
  const auto pre =
      std::array{preprocess(probe, rgb[0].view, tables.get()), preprocess(probe, rgb[1].view, tables.get())};

  probe.begin_stage(Stage::kDetect);
  const auto device_keypoints = std::array{detect(probe, pre[0], tables.get()), detect(probe, pre[1], tables.get())};

  probe.begin_stage(Stage::kDownloadFeatures);
  const auto features = std::array{download_features(probe, pre[0], device_keypoints[0]),
                                   download_features(probe, pre[1], device_keypoints[1])};

  probe.begin_stage(Stage::kDescribe);
  const auto descriptors = std::array{describe(features[0].pyramid, *features[0].keypoints),
                                      describe(features[1].pyramid, *features[1].keypoints)};

  probe.begin_stage(Stage::kMatch);
  const auto matches = match(*descriptors[0], *descriptors[1]);

  probe.begin_stage(Stage::kRansac);
  const auto homography = ransac(*correspondences(*features[0].keypoints, *features[1].keypoints, *matches));
  if (!homography) return std::nullopt;

  return warp_stage(probe, a, b, rgb, homography->h);
}

}  // namespace

auto stitch_v1(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  // Every device buffer is freed by the time run_pipeline returns.
  auto panorama = run_pipeline(images[0], images[1], probe);
  probe.end_stages();
  return panorama;
}

auto stitch_v1(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v1(images, probe);
}
