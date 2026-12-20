// Panorama stitcher, CSC14120 Parallel Programming final project.
// CUDA helpers shared by the GPU versions: error checks, device buffers, copies
// and kernel launches, all reported to a Probe so a profiler can time them.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - NVIDIA. CUDA C++ Programming Guide; CUDA Runtime API reference.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "common.h"

// Exits with CUDA's message if a runtime call failed.
inline auto check(cudaError_t status, const char* what) -> void {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(status));
  std::exit(1);
}

// Parts of the pipeline a profiler reports separately.
enum class Stage : int32_t {
  kUpload,            // input images to the GPU
  kPreprocess,        // 1
  kDetect,            // 2
  kDownloadFeatures,  // whatever the stages still on the CPU need
  kDescribe,          // 3
  kMatch,             // 4
  kRansac,            // 5
  kWarpSetup,         // 6a
  kWarp,              // 6b
  kDownloadPanorama,
  kRelease,  // freeing device memory
  kCount,
};

enum class OpKind : int32_t { kKernel, kCopy, kAlloc, kFree };

// Memory blocks kept for the next request of exactly the same size. A run that
// repeats an earlier one's requests therefore finds a block for each of them.
// Blocks are never given back to CUDA: meant for a few image sizes, not many.
class BlockCache {
 public:
  // nullptr if there is none of this size.
  auto take(uint64_t bytes) -> void* {
    auto& blocks = free_[bytes];
    if (blocks.empty()) return nullptr;
    auto* block = blocks.back();
    blocks.pop_back();
    return block;
  }
  auto put_back(void* block, uint64_t bytes) -> void { free_[bytes].push_back(block); }

 private:
  std::map<uint64_t, std::vector<void*>> free_;
};

// Memory reused between runs. Not thread-safe.
struct MemoryPool {
  BlockCache device;
  BlockCache pinned;  // page-locked host memory
};

// The one pool of the versions that reuse memory. Never destroyed: CUDA may
// already be shut down when static objects are, and the process is about to
// release the memory anyway.
inline auto memory_pool() -> MemoryPool& {
  static auto& pool = *new MemoryPool;
  return pool;
}

// Told about every stage and every CUDA operation. This one ignores them, so
// an unprofiled run pays only for the empty calls.
struct Probe {
  // Where the run's buffers come from; without one, each is allocated and freed.
  MemoryPool* pool = nullptr;

  virtual ~Probe() = default;
  virtual auto begin_stage(Stage) -> void {}  // ends the previous stage
  virtual auto end_stages() -> void {}
  virtual auto begin_op(OpKind, const char* /*name*/, uint64_t /*bytes*/, cudaStream_t = nullptr) -> void {}
  virtual auto end_op() -> void {}
};

// Uninitialized device array. Frees itself, or goes back to the pool it came
// from; move-only. The pool may hand out a block that queued kernels still use:
// later work runs after them, as kernels are all launched on the default stream.
// Copies on other streams need a buffer no queued kernel uses.
template <class T>
class DeviceBuffer {
 public:
  // Holds at least one element, so get() is never null.
  DeviceBuffer(Probe& probe, uint64_t count)
      : probe_(&probe), pool_(probe.pool), bytes_((count ? count : 1) * sizeof(T)) {
    probe.begin_op(OpKind::kAlloc, pool_ ? "pool_take" : "cudaMalloc", bytes_);
    if (pool_) data_ = (T*)pool_->device.take(bytes_);
    if (!data_) check(cudaMalloc(&data_, bytes_), "cudaMalloc");
    probe.end_op();
  }
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : probe_(other.probe_), pool_(other.pool_), bytes_(other.bytes_), data_(std::exchange(other.data_, nullptr)) {}
  auto operator=(DeviceBuffer&& other) noexcept -> DeviceBuffer& {
    std::swap(probe_, other.probe_);
    std::swap(pool_, other.pool_);
    std::swap(bytes_, other.bytes_);
    std::swap(data_, other.data_);
    return *this;
  }
  ~DeviceBuffer() {
    if (!data_) return;
    probe_->begin_op(OpKind::kFree, pool_ ? "pool_put_back" : "cudaFree", bytes_);
    if (pool_) {
      pool_->device.put_back(data_, bytes_);
    } else {
      check(cudaFree(data_), "cudaFree");
    }
    probe_->end_op();
  }

  auto get() const -> T* { return data_; }

 private:
  Probe* probe_;
  MemoryPool* pool_;
  uint64_t bytes_;
  T* data_ = nullptr;
};

// Uninitialized host memory of `bytes` bytes, for a panorama or for data to
// upload. From a pool it is page-locked, so copies to and from it can be
// asynchronous, and goes back there when the caller drops it.
inline auto make_host_buffer(Probe& probe, uint64_t bytes) -> decltype(OwnedImage::buffer) {
  auto* pool = probe.pool;
  if (!pool) return std::make_unique_for_overwrite<uint8_t[]>(bytes);
  auto* data = pool->pinned.take(bytes);
  if (!data) {
    probe.begin_op(OpKind::kAlloc, "cudaMallocHost", 0);  // 0: no device memory
    check(cudaMallocHost(&data, bytes), "cudaMallocHost");
    probe.end_op();
  }
  return {(uint8_t*)data, [pool, bytes](uint8_t* block) { pool->pinned.put_back(block, bytes); }};
}

inline auto make_panorama_buffer(Probe& probe, uint64_t bytes) -> decltype(OwnedImage::buffer) {
  return make_host_buffer(probe, bytes);
}

template <class T>
auto upload(Probe& probe, const char* name, T* device, const T* host, uint64_t count) -> void {
  probe.begin_op(OpKind::kCopy, name, count * sizeof(T));
  check(cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice), name);
  probe.end_op();
}

// Returns before the copy is done, if `host` is page-locked. `host` must live
// and stay unchanged until then.
template <class T>
auto upload_async(Probe& probe, const char* name, T* device, const T* host, uint64_t count, cudaStream_t stream)
    -> void {
  probe.begin_op(OpKind::kCopy, name, count * sizeof(T), stream);
  check(cudaMemcpyAsync(device, host, count * sizeof(T), cudaMemcpyHostToDevice, stream), name);
  probe.end_op();
}

// Waits for the launches before it, so the data is complete.
template <class T>
auto download(Probe& probe, const char* name, T* host, const T* device, uint64_t count) -> void {
  probe.begin_op(OpKind::kCopy, name, count * sizeof(T));
  check(cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost), name);
  probe.end_op();
}

// Returns before the copy is done. `host` must be page-locked and must live
// until then.
template <class T>
auto download_async(Probe& probe, const char* name, T* host, const T* device, uint64_t count, cudaStream_t stream)
    -> void {
  probe.begin_op(OpKind::kCopy, name, count * sizeof(T), stream);
  check(cudaMemcpyAsync(host, device, count * sizeof(T), cudaMemcpyDeviceToHost, stream), name);
  probe.end_op();
}

template <class T>
auto clear(Probe& probe, const char* name, T* device, uint64_t count) -> void {
  probe.begin_op(OpKind::kKernel, name, count * sizeof(T));
  check(cudaMemset(device, 0, count * sizeof(T)), name);
  probe.end_op();
}

// Launches kernel(args...) on `blocks` blocks of `threads` threads.
template <class... Params, class... Args>
auto launch(Probe& probe, const char* name, void (*kernel)(Params...), uint32_t blocks, uint32_t threads, Args... args)
    -> void {
  probe.begin_op(OpKind::kKernel, name, 0);
  kernel<<<blocks, threads>>>(args...);
  check(cudaGetLastError(), name);
  probe.end_op();
}

// One thread per item: launches kernel(n, args...) on enough blocks of `threads`
// threads for n of them. Each thread handles item item_index() if that is below n.
template <class... Params, class... Args>
auto launch_per_item(Probe& probe, const char* name, uint32_t threads, void (*kernel)(uint32_t, Params...), uint32_t n,
                     Args... args) -> void {
  if (n == 0) return;
  launch(probe, name, kernel, (n + threads - 1) / threads, threads, n, args...);
}

// Block size for pixels, where there are always enough to fill the GPU.
inline constexpr auto kThreadsPerBlock = uint32_t{256};

template <class... Params, class... Args>
auto launch_per_item(Probe& probe, const char* name, void (*kernel)(uint32_t, Params...), uint32_t n, Args... args)
    -> void {
  launch_per_item(probe, name, kThreadsPerBlock, kernel, n, args...);
}

__device__ inline auto item_index() -> uint32_t {
  return blockIdx.x * blockDim.x + threadIdx.x;
}
