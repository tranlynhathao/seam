// Panorama stitcher, CSC14120 Parallel Programming final project.
// V3: V2 with its memory reused between runs, and page-locked input images. With
// 4K images, V2 spent more time on memory than on kernels: allocating and freeing
// device buffers, and copying the panorama into newly allocated host memory, whose
// pages the system has to map during the copy. Copies between the GPU and ordinary
// memory also go through a page-locked buffer of the driver's. The kernels are V2's.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - NVIDIA. CUDA C++ Programming Guide, page-locked host memory.

#include "v3.h"

#include <algorithm>

#include "cuda_util.h"
#include "v2.h"

auto stitch_v3(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  probe.pool = &memory_pool();
  auto panorama = stitch_v2(images, probe);
  probe.pool = nullptr;
  return panorama;
}

auto stitch_v3(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v3(images, probe);
}

auto pinned_copy(const ImageView& image) -> OwnedImage {
  const auto size = (uint64_t)image.width * image.height * kChannels;
  auto* data = (void*)nullptr;
  check(cudaMallocHost(&data, size), "cudaMallocHost");
  auto out = OwnedImage{.width = image.width,
                        .height = image.height,
                        .buffer = {(uint8_t*)data, [](uint8_t* p) { check(cudaFreeHost(p), "cudaFreeHost"); }}};
  std::copy_n(image.buffer, size, out.buffer.get());
  return out;
}
