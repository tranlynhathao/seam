// Panorama stitcher.
// Test sequences with a known answer: what a camera turning about its centre
// sees of a photo hung as a flat scene in front of it.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - R. Szeliski. Image Alignment and Stitching: A Tutorial, Foundations and Trends in
//     Computer Graphics and Vision 2(1), 2006, sec. 2.1 (rotational camera model).
//   - S. Barrett. stb_image / stb_image_write, https://github.com/nothings/stb (public domain).

//   build/make_views <photo> <out_prefix> <width> <height> <f> <f_photo> <yaw:pitch:roll[:gain]> ...
//
// Writes <out_prefix>1.png, <out_prefix>2.png, ...: one width x height view per
// rotation, in degrees, with focal length f, in pixels. The photo lies on the
// plane z = 1 of the scene, f_photo pixels per unit, centred on the optical axis
// at rest. gain (default 1) scales the view's brightness, as a different
// exposure would. The views are left to right when the yaws grow. Prints how
// many pixels of each view miss the photo (they are black); a test set should
// have none.

#define STB_IMAGE_IMPLEMENTATION
#include "image_io.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>

#include "print.h"

namespace {

using Mat = std::array<double, 9>;

auto mul(const Mat& p, const Mat& q) -> Mat {
  auto out = Mat{};
  for (auto i = 0; i < 3; ++i)
    for (auto j = 0; j < 3; ++j)
      for (auto k = 0; k < 3; ++k) out[i * 3 + j] += p[i * 3 + k] * q[k * 3 + j];
  return out;
}

// Camera to scene: yaw about y, then pitch about x, then roll about z (x right,
// y down, z forward).
auto rotation(double yaw, double pitch, double roll) -> Mat {
  const auto d = std::numbers::pi / 180;
  const auto cy = std::cos(yaw * d), sy = std::sin(yaw * d);
  const auto cp = std::cos(pitch * d), sp = std::sin(pitch * d);
  const auto cr = std::cos(roll * d), sr = std::sin(roll * d);
  const auto ry = Mat{cy, 0, sy, 0, 1, 0, -sy, 0, cy};
  const auto rx = Mat{1, 0, 0, 0, cp, -sp, 0, sp, cp};
  const auto rz = Mat{cr, -sr, 0, sr, cr, 0, 0, 0, 1};
  return mul(mul(ry, rx), rz);
}

auto number(std::string_view s) -> double {
  auto v = 0.0;
  const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (error != std::errc{} || end != s.data() + s.size()) {
    println(stderr, "not a number: {}", s);
    std::exit(1);
  }
  return v;
}

struct Pose {
  double yaw;
  double pitch;
  double roll;
  double gain;
};

// yaw:pitch:roll or yaw:pitch:roll:gain.
auto pose(std::string_view s) -> Pose {
  auto fields = std::array<double, 4>{0, 0, 0, 1};
  auto count = uint32_t{0};
  while (count < 4) {
    const auto colon = s.find(':');
    fields[count++] = number(s.substr(0, colon));
    if (colon == std::string_view::npos) break;
    s.remove_prefix(colon + 1);
  }
  if (count < 3) {
    println(stderr, "a view is yaw:pitch:roll[:gain]");
    std::exit(1);
  }
  return Pose{.yaw = fields[0], .pitch = fields[1], .roll = fields[2], .gain = fields[3]};
}

}  // namespace

auto main(int argc, char** argv) -> int {
  if (argc < 8) {
    println(stderr, "usage: {} <photo> <out_prefix> <width> <height> <f> <f_photo> <yaw:pitch:roll[:gain]> ...",
            argv[0]);
    return 1;
  }
  const auto photo = load_image(argv[1]);
  const auto prefix = std::string{argv[2]};
  const auto w = (uint32_t)number(argv[3]), h = (uint32_t)number(argv[4]);
  const auto f = number(argv[5]), f_photo = number(argv[6]);
  const auto cx = (w - 1) / 2.0, cy = (h - 1) / 2.0;
  const auto px = (photo.width - 1) / 2.0, py = (photo.height - 1) / 2.0;
  const auto max_x = (double)(photo.width - 1), max_y = (double)(photo.height - 1);

  for (auto v = 7; v < argc; ++v) {
    const auto p = pose(argv[v]);
    const auto r = rotation(p.yaw, p.pitch, p.roll);
    auto out = std::make_unique<uint8_t[]>((uint64_t)w * h * kChannels);
    auto missed = uint64_t{0};
    for (auto y = uint32_t{0}; y < h; ++y) {
      for (auto x = uint32_t{0}; x < w; ++x) {
        const auto d = std::array{x - cx, y - cy, f};
        const auto sx = r[0] * d[0] + r[1] * d[1] + r[2] * d[2];
        const auto sy = r[3] * d[0] + r[4] * d[1] + r[5] * d[2];
        const auto sz = r[6] * d[0] + r[7] * d[1] + r[8] * d[2];
        const auto qx = f_photo * sx / sz + px, qy = f_photo * sy / sz + py;
        if (sz <= 0 || !(qx >= 0 && qy >= 0 && qx <= max_x && qy <= max_y)) {
          ++missed;
          continue;
        }
        const auto x0 = (uint32_t)qx, y0 = (uint32_t)qy;
        const auto x1 = std::min(x0 + 1, photo.width - 1), y1 = std::min(y0 + 1, photo.height - 1);
        const auto fx = qx - x0, fy = qy - y0;
        const auto at = [&](uint32_t xx, uint32_t yy, uint32_t c) -> double {
          return photo.buffer[((uint64_t)yy * photo.width + xx) * kChannels + c];
        };
        for (auto c = uint32_t{0}; c < kChannels; ++c) {
          const auto top = at(x0, y0, c) * (1 - fx) + at(x1, y0, c) * fx;
          const auto bottom = at(x0, y1, c) * (1 - fx) + at(x1, y1, c) * fx;
          const auto value = p.gain * (top * (1 - fy) + bottom * fy) + 0.5;
          out[((uint64_t)y * w + x) * kChannels + c] = (uint8_t)std::clamp(value, 0.0, 255.0);
        }
      }
    }
    const auto path = prefix + std::to_string(v - 6) + ".png";
    if (!stbi_write_png(path.c_str(), (int)w, (int)h, kChannels, out.get(), (int)(w * kChannels))) {
      println(stderr, "failed to write {}", path);
      return 1;
    }
    println(stdout, "{}: yaw {}, pitch {}, roll {}, gain {}; {} pixels miss the photo", path, p.yaw, p.pitch, p.roll,
            p.gain, missed);
  }
  stbi_image_free(photo.buffer);
  return 0;
}
