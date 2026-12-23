# AGENTS.md

Panorama stitcher on the GPU: a web version (WebGPU and WebAssembly, `web/`) and the CUDA versions of the CSC14120 course project it started from. Build the CUDA programs with `./build.sh` (binary `build/stitch`), the web version with `web/build.sh`.

## C++ style

- C++20. No C++23 features (Colab's GCC 13 lacks `<print>`); print with the local `println(FILE*, fmt, ...)` helper built on `std::format`.
- Use `auto` whenever possible, including trailing return types: `auto f(int32_t x) -> uint8_t`, `auto main(int argc, char** argv) -> int`, `using Fn = auto (*)(T) -> R;`.
- Initialize structs with designated initializers: `auto img = GrayImage{.width = w, .height = h, .buffer = ...};`
- Non-owning string parameters are `std::string_view`. Use `const char*` only when the value is passed to a C API that needs a null-terminated string (stb, `fopen`).
- Use `std::string_view` members (`starts_with`, `ends_with`, `==`) instead of `strcmp`/`strlen`.
- Owning buffers are `std::unique_ptr<T[]>`; allocate with `std::make_unique_for_overwrite` when every element is written next, `std::make_unique` when zeroing is needed.
- Use explicitly sized integers (`uint8_t`, `uint32_t`, `uint64_t`, `int32_t`, ...) instead of `size_t`, `unsigned`, `int`, `long`, except where an external signature requires them (`main`, stb).
- Compute buffer offsets in `uint64_t` to avoid 32-bit overflow on 4K images.
- Cast primitives C-style, `(T)x`, not `T(x)` or `T{x}`. Typed literals stay `T{0}`.
- Cast only when an implicit conversion isn't enough: to set an `auto` variable's type, to widen before arithmetic that could overflow, in braced initializers (narrowing is an error), or to avoid a warning such as signed/unsigned comparison.
- Internal helpers go in an anonymous namespace; headers expose only the public entry point (`geometry.h` is the exception: shared `inline` functions).
- Code must compile without warnings under `build.sh` flags with both `clang++` and `g++`.

## Project structure

- `src/common.h`: shared types (`Image<Storage>`, `ImageView`, `OwnedImage`, `GrayImage`, `StitchFn`) and every algorithm parameter.
- `src/geometry.h`: the floating-point part of stages 5 and 6, shared by every version so their results match bit for bit. `STITCH_HD` functions also run in CUDA kernels: only `+ - * /` and `sqrt` there, never `hypot`, `sin`, `pow`... Stages 1-4 are integer and each version has its own.
- Each version `vN` lives in `src/vN.{h,cpp}` (or `.cu`) and exposes exactly `auto stitch_vN(ImageView images[2]) -> std::optional<OwnedImage>` (empty when no panorama can be made). Register it in `kVersions` in `src/versions.h`.
- `src/mosaic.h`: more than two images (`stitch_v0_many`, `stitch_v5_many` in CUDA, V5's `runMany` on the web): cameras from the neighbour pairs' homographies, bundle adjustment and levelling in double (only `+ - * /` and `sqrt`, so every platform gets the same bits), exposure gains, and `blend_pixel_many`. `solve_gains`, `nearest_luma` and `solve_cholesky` are `STITCH_HD`: CUDA V5 runs them on the GPU. V1 to V4 stay two-image.
- `src/frame.h`: the crop to the largest rectangle the photos cover, in integers, run on the finished panorama by `stitch --crop` and by the demo (`st_crop_rect`). `tools/test_frame.cpp` checks it against brute force; run `build/test_frame` after changing it.
- `src/rectangle.cpp`: rectangling (He, Chang and Sun 2013) on the finished panorama, on the CPU, by `stitch --rectangle` and the demo's "Fill" (`st_rectangle`, run in the V0 worker). Its arithmetic is integer or double with `+ - * /` and `sqrt`, plus the `*_f` helpers, so every build gives the same bytes: after changing it, compare `stitch --rectangle` from clang++ and g++ and the WebAssembly `Stitch.rectangle` on the same panoramas.
- `src/cpu_stages.h`: stages 3 to 5 on the CPU, used by V0 and by any version that hasn't moved them to the GPU.
- `src/cuda_util.h`: every CUDA allocation, copy and launch goes through its helpers, which report to a `Probe`; otherwise profilers miss it. Kernels run on the default stream; a copy on another stream goes through `upload_async` so its events are recorded there. Setting `probe.pool` makes a run take its buffers from a `MemoryPool` (V3, V4). Kernels are declared `__global__ void` (no trailing return type).
- `tools/verify.cpp` compares every version with V0; given more than two images, every version that has `stitch_many`. Run it on every pair and on the sequences (`img7 img8 img9 img3 img4`, `img10` to `img15`, the `views.sh` sets) after changing any version.
- `src/gpu_stages.h`: V1's kernels for stages 1, 2 and 6b, the prefix sum and the radix sort. `src/gpu_features.h`: V2's for stages 3 and 4. A version that replaces one of them defines its own; don't change what these do, or earlier versions change too.
- V3 has no kernels: it runs `stitch_v2` with a memory pool. Timing loops must drop the previous panorama before the next run, outside the timer, so its page-locked memory can be reused.
- Programs call `place_inputs` (`versions.h`) after loading, untimed, and pass its `views` to the version. A version that wants its inputs in other memory sets `place_input` in `kVersions`.
- GPU versions also expose `stitch_vN(images, probe)` for `tools/profile_gpu.cu`; add new ones to its `kProbedVersions`, and those that stitch more than two images to `kProbedMosaicVersions`. `notebooks/profile.ipynb` clones and builds ziap/image-stitching, so its `VERSIONS` lists only the versions that repository has (V1 to V4).
- `src/v5.cu` is V5, written after the course: stages 1 to 5 on the GPU, two waits per run. `docs/cuda-v5.md` explains it; its numbers come from a log in `docs/measurements/`, measured on an NVIDIA GPU with `tools/verify` passing on every pair.
- `tools/analyze_profile.py` parses the output of `profile_v0` and `profile_gpu` and groups kernels by the names given to `launch`, so change them together.
- The course report (V0 and CUDA V1 to V4) is `notebooks/report.ipynb` in ziap/image-stitching. This repository keeps no copy of it; the README links to it.
- `vendor/` holds stb headers, pinned to commit `c16853e` (newer master breaks `stbi_write_*`). Don't update them from master. They are included with `-isystem`, so don't fix their warnings.
- `generated/brief_pattern.h` (gitignored) is written on every build by `tools/gen_brief_pattern.cpp`, which `build.sh` compiles and runs. Its output depends only on `kBriefSeed` in `common.h`; never edit it by hand.
- `src/rng.h` (`Generator`) is the one seeded RNG for the app and tools. Anything random (pattern, RANSAC sampling) draws from it with a seed in `common.h`, never from `rand()` or `<random>`.
- `tools/render_stages.cpp` includes `src/v0.cpp` to draw the per-stage illustrations in `test-images/demo-stages/`, the ones the course report shows. When a V0 stage changes, check that it still builds and draws the right thing. `test-images/demo-stages/projection.svg` is drawn by hand.
- `README.md` covers what the project is and how to build, run and test it. Explanations and results belong in `docs/web.md` (web version) and `docs/cuda-v5.md` (CUDA V5); CUDA V1 to V4 are explained in the course report.
- The repository is `tranlynhathao/seam`; `.github/workflows/pages.yml` publishes `build/site/` to <https://tranlynhathao.github.io/seam/> on every push to `main`.
- `tools/profile_v0.cpp` also includes `src/v0.cpp` and repeats `stitch_v0`'s stage sequence with a timer per stage. When `stitch_v0` changes, update it to match; its end-to-end check shows any drift.
- Keep `.clangd` flags in sync with `build.sh`.

## Algorithm rules

- Every version uses the same methods and parameters. Parameters live in `common.h` only, never as literals in a version.
- Prefer integer / fixed-point arithmetic so GPU versions match V0 byte for byte; verify new stages against V0 (or an independent reference) by exact comparison.
- Images are interleaved 8-bit RGB (`kChannels = 3`); grayscale images are one byte per pixel.
- Test data is in `test-images/{small,medium,large}/imgN.jpg`; pairs are (1,2), (3,4), (5,6), odd = left/A. Keep `test-images/SOURCES.md` (license attribution).

## Web version

- `web/wasm/api.cpp` includes `src/v0.cpp` and exports V0 and the CPU steps of the GPU versions (`st_*` functions) to `web/src/wasm.js`. `web/build.sh` compiles it with Emscripten to `web/dist/stitch.wasm` (gitignored). When V0 or `cpu_stages.h` changes, rebuild it.
- The web version runs V0 (WebAssembly, `web/src/v0-worker.js` in a worker), V1 to V4 ported from CUDA, and V5, built for the browser. `web/src/app.js` and `app.css` are the demo.
- V1 to V4: `web/src/gpu-kernels.js` has one WGSL shader per CUDA kernel, with its name and block size; `gpu-stages.js` the host functions of `gpu_stages.h`, `gpu_features.h` and V4's `detect_both`; `gpu-versions.js` each version's `run_pipeline` (`CudaPorts`); `gpu-runtime.js` what `cuda_util.h` does, counters included. Keep each port's launches, waits and buffers those of its CUDA version: when a CUDA version changes, change its port, and record in `docs/web.md` anything that can't be ported.
- V5: `web/src/shaders.js` holds its WGSL (and the warp shader every GPU version uses), `web/src/pipeline.js` its pipeline (`GpuStitcher`).
- Every GPU version must match V0 byte for byte at every stage, panorama included. With more than two images, V5 must match V0's correspondences and homography for every neighbour pair, its cameras, canvas and gains (as float bits) and its panorama: run `web/test/many.mjs` on the sets `web/test/views.sh` makes with `tools/make_views.cpp` (synthetic views of the test photos, with a known answer). After changing a shader, a pipeline or V0, run `web/test/gpu.mjs` on every size (Node with Dawn, outside any sandbox that hides the GPU) and `web/test/v0.mjs` against native references (`web/test/build_native.sh`, `web/test/references.sh`).
- The demo's "AI" edges: `web/src/inpaint.js` paints a panorama's empty edges window by window with MI-GAN's ONNX pipeline, which `web/src/ai-worker.js` runs through onnxruntime-web (WebGPU, else WebAssembly). Neither the model nor the runtime is committed: `web/ai.sh` downloads the model, checks its SHA-256, and copies the runtime from `web/node_modules` (`npm ci --prefix web`) into `web/dist/ai/`; CI does the same. Its output depends on the device's floating point, so it is the one result exempt from matching V0 byte for byte. Judge a change to it with `web/test/inpaint.mjs` and `web/test/inpaint_score.py` (LPIPS and PSNR against OpenCV's fills) and record the numbers in `docs/measurements/`.
- Check new WGSL identifiers against WGSL's reserved words: `from` is one.
- Numbers in `docs/web.md` come from a log in `docs/measurements/`; measure again and replace both together.
- WGSL float arithmetic is not IEEE-exact: `/` may be off, and the compiler may fuse or reorder. In the warp shader, divide only with `div()` and pass every intermediate result through `k()` (`min(x, job.inf)`) in V0's order of operations. Don't use `sqrt` or transcendental functions in shaders.
- In `geometry.h`, call `sin`, `cos`, `atan2`, `hypot` and `acos` only through the `*_f` helpers (double, rounded once): libraries round the float versions differently.
- A keypoint's 4 padding bytes are unspecified: compare keypoints by field, not as bytes.
- Order-dependent results (corner lists filled by atomics) are put back in V0's order on the CPU before anything depends on it.
- `app.css` takes colours, sizes and motion only from tokens, through its `--pano-*` variables: each is `var(--seam-X, var(--global-Y, light fallback))`. `web/index.html` defines the standalone page's own identity (`--seam-*`, light and dark, and the Archivo `@font-face`); the portfolio defines only its `--global-*`, `--fs-*` and `--motion-*` tokens, so the demo follows the portfolio there. `DESIGN.md` records the standalone identity; change it with the tokens.
- `web/fonts/archivo.woff2` is a subset of Archivo (OFL); `web/fonts/README.md` has its source and the commands that made it. `web/site.sh` copies it.
- The demo finds the sample photos through `data-samples` on its root element; `web/site.sh` rewrites it for `build/site/`. `web/thumbs/` (from `web/thumbs.sh`) holds the 320 px previews.
- Diagrams in `README.md` and `docs/` are drawn in draw.io (`docs/diagrams/`, rebuild commands in its README), never as text.
