// Panorama stitcher, CSC14120 Parallel Programming final project.
// V2: V1 with description and matching on the GPU. In V1 those two CPU stages,
// and copying the blurred pyramids to the host for them, took most of the time.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - The methods and their references are V0's (src/cpu_stages.h).
//   - Stages 1, 2 and 6b and the prefix sum are V1's (src/gpu_stages.h). Stages 3 and 4 are in
//     src/gpu_features.h.

#include "v2.h"

#include <array>
#include <optional>

#include "cpu_stages.h"
#include "cuda_util.h"
#include "gpu_features.h"
#include "gpu_stages.h"

namespace {

auto run_pipeline(const ImageView& a, const ImageView& b, Probe& probe) -> std::optional<OwnedImage> {
  probe.begin_stage(Stage::kUpload);
  const auto rgb = std::array{upload_rgb(probe, a), upload_rgb(probe, b)};
  const auto host_tables = make_tables();
  const auto tables = DeviceBuffer<Tables>(probe, 1);
  upload(probe, "tables", tables.get(), &host_tables, 1);
  const auto host_orb_tables = make_orb_tables();
  const auto orb_tables = DeviceBuffer<OrbTables>(probe, 1);
  upload(probe, "tables", orb_tables.get(), host_orb_tables.get(), 1);

  probe.begin_stage(Stage::kPreprocess);
  const auto pre =
      std::array{preprocess(probe, rgb[0].view, tables.get()), preprocess(probe, rgb[1].view, tables.get())};

  probe.begin_stage(Stage::kDetect);
  const auto device_keypoints = std::array{detect(probe, pre[0], tables.get()), detect(probe, pre[1], tables.get())};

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

auto stitch_v2(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  // Every device buffer is freed by the time run_pipeline returns.
  auto panorama = run_pipeline(images[0], images[1], probe);
  probe.end_stages();
  return panorama;
}

auto stitch_v2(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v2(images, probe);
}
