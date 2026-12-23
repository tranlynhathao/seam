# Panorama stitching on the GPU

Stitches overlapping photos taken from the same spot into one panorama: features, matching, a homography by RANSAC, then warping and blending. Two photos run on every version; three or more, left to right, on V0 and V5, which also find each photo's camera by bundle adjustment and evens out their exposure. It runs in the browser, every version from the sequential V0 to the CUDA versions V1 to V4 ported to WebGPU and a V5 built for the browser, and as CUDA programs, V5 included.

**Try it:** [tranlynhathao.github.io/seam](https://tranlynhathao.github.io/seam/). Pick a sample scene, or two photos or more of your own. They stay on your device; nothing is uploaded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/web-pipeline.dark.svg">
  <img src="docs/diagrams/web-pipeline.light.svg" width="880" alt="Three lanes: GPU, the page on the CPU, and a worker on the CPU. The page decodes the two photos and sends them to the GPU and to the worker. The GPU detects corners and keeps the strongest 2000, describes and matches them and tests the RANSAC hypotheses, then sends the best homography to the page. The page refits it and sets up the projection, and sends the mapping to the GPU, which warps and blends the panorama. Before the GPU versions run, the worker runs V0, one stage at a time; the page compares every version's results with V0's, byte for byte.">
</picture>

The diagram is V5's pipeline: stages 1 to 5 run on the GPU in one submission, and the CPU, in WebAssembly, only refits the homography and sets up the projection before the GPU warps. A worker runs the sequential version (V0) on the same photos, and the page checks that every version gives the same keypoints, descriptors, matches, homography and panorama, byte for byte. What each version changes, how the CUDA code was ported, and the measured times: [`docs/web.md`](docs/web.md); V5 in CUDA against V4 on a Tesla T4: [`docs/cuda-v5.md`](docs/cuda-v5.md).

This repository started from our CSC14120 Parallel Programming final project (see [Credits](#credits)), whose CUDA versions are kept here.

## Repository

| Folder | Contents |
| --- | --- |
| `web/` | the web version: page, V1 to V4 in WebGPU, V5, WebAssembly entry points, tests |
| `src/` | the stitcher in C++ and CUDA: V0 to V5, shared by the web version |
| `tools/` | verification, profiling and illustration programs for the CUDA versions |
| `notebooks/` | the profiling notebook (Google Colab) |
| `test-images/` | three sample pairs and two longer sequences at 1280, 1920 and 3840 px; credits in `SOURCES.md` |
| `docs/` | how the web version and the CUDA V5 work, the diagram, and the measurements behind their numbers |

## The web version

### Build

Needs [Emscripten](https://emscripten.org) (tested with 6.0.6) and a C++20 compiler for the build-time generator.

```sh
web/build.sh             # writes web/dist/stitch.wasm
npm ci --prefix web      # ONNX Runtime Web, for the "AI" edges
web/ai.sh                # downloads the inpainting model, checks it and puts both in web/dist/ai/
python3 -m http.server   # or any static file server, from the repository root
```

Then open <http://localhost:8000/web/>. The page needs a server: browsers don't load modules and WebAssembly from `file://`. Without `web/ai.sh`, everything but the "AI" edges works.

`web/site.sh` puts the page, its modules, the WebAssembly module, the model and the sample photos in `build/site/`, ready to serve as it is. The [Pages workflow](.github/workflows/pages.yml) runs both scripts and publishes that folder on every push to `main`.

### Test

```sh
web/test/build_native.sh && web/test/references.sh build/ref   # native V0 and its panoramas, whole and filled
cd web && npm install && npm run test:v0                         # WebAssembly V0 against them
npm run test:gpu -- small medium large --runs 3                  # V1 to V5 against V0, needs a GPU
```

`test:gpu` runs V1 to V5 in Node through Dawn (npm package `webgpu`) and compares each stage of each with V0; `--versions v2,v4` picks some. Each version's line should say `OK`; the command exits with 1 otherwise.

For more than two photos, after `build_native.sh`:

```sh
web/test/views.sh build/many-sets                 # synthetic sequences and the native V0's panoramas
node web/test/many.mjs build/many-sets --runs 3   # WebAssembly V0 and V5 against them, needs a GPU
```

`views.sh` makes three sequences of views of one photo through a camera turned about its centre, so their answer is known. `many.mjs` also takes a folder of your own, `<set>/1.jpg, 2.jpg, ...` with the native V0's panorama as `<set>.png`.

For the "AI" edges, after `web/ai.sh`:

```sh
node web/test/inpaint.mjs build/inpaint small medium   # hides edges of real panoramas and paints them back
uv run --no-project --python 3.12 --with opencv-python-headless==4.11.0.86 --with lpips==0.1.4 \
  --with torch==2.5.1 --with torchvision==0.20.1 --with 'numpy<2' python web/test/inpaint_score.py build/inpaint
```

The second command scores what was painted against what was hidden, for MI-GAN and for OpenCV's classical fills ([`docs/web.md`](docs/web.md#ai)).

## The CUDA versions

### Requirements

- **OS:** Linux.
- **Compiler:** `g++` 13+ or `clang++` 16+ (C++20 with `<format>`).
- **CUDA:** `nvcc` from CUDA 12 or newer, and an NVIDIA GPU of the Turing generation or newer. Tested on a Tesla T4 with CUDA 13.0. 4K images need about 400 MB of GPU memory.
- **Libraries:** none to install. stb_image and stb_image_write are in `vendor/`.

Without `nvcc`, only V0 is built. A Google Colab T4 runtime has everything.

### Build

```sh
git clone https://github.com/tranlynhathao/seam
cd seam
./build.sh
```

To choose the compilers: `CXX=clang++ NVCC=/path/to/nvcc ./build.sh`.

The programs are written to `build/`:

| Program         | Purpose                                                              |
| --------------- | -------------------------------------------------------------------- |
| `stitch`        | stitches a pair                                                      |
| `verify`        | compares every version's panorama with V0's                          |
| `profile_v0`    | times V0's stages                                                    |
| `profile_gpu`   | times a CUDA version's stages, kernels and copies (only with `nvcc`) |
| `render_stages` | draws what each stage does                                           |
| `test_frame`    | checks the crop to the covered rectangle against brute force         |

### Run

```sh
./build/stitch <left_image> <right_image> [<image> ...] <output_image> --version <0|1|2|3|4|5> [--runs N] [--crop | --rectangle]
```

- **Images:** the right image is warped onto the left one's frame. Three or more images, of one size and left to right, are stitched onto a cylinder by V0 and V5 only. The output can be `.png`, `.jpg` or `.bmp`.
- **`--runs N`:** repeats the stitching N times and reports the average and minimum (default 5), after one untimed warm-up. Loading and saving are excluded.
- **`--crop`:** writes the largest rectangle that the photos cover instead of the whole canvas, with no black edge. It is found on the CPU from the panorama (`src/frame.h`), so every version gives the same crop; the demo's "Crop" runs the same code in WebAssembly.
- **`--rectangle`:** warps the panorama to fill its bounding rectangle instead, after He, Chang and Sun (2013), and reports what it did; the demo's "Fill". [`docs/web.md`](docs/web.md#whole-crop-fill-or-ai) explains it.

| Version |                                         |
| ------- | --------------------------------------- |
| 0       | sequential C++                          |
| 1       | basic CUDA                              |
| 2       | description and matching on the GPU too |
| 3       | reused, page-locked memory              |
| 4       | fewer launches, overlapped uploads      |
| 5       | stages 1 to 5 on the GPU, two waits (written after the course) |

For example:

```sh
./build/stitch test-images/small/img5.jpg test-images/small/img6.jpg pano.jpg --version 4
```

writes `pano.jpg`, 1667×742, the same for every version, and prints one line with the times, which depend on the machine:

```
version 4: 1280x720 + 1280x720 -> 1667x742, avg ... ms, min ... ms over 5 runs
```

If the photos don't overlap enough, it prints `no panorama` and exits with 1. With more photos:

```sh
./build/stitch test-images/large/img{10,11,12,13,14,15}.jpg port.jpg --version 5
```

writes the port of Québec, 10572×2235, from six 4K photos.

`test-images/` has three pairs (`img1`+`img2`, `img3`+`img4`, `img5`+`img6`; the odd one is the left image) in `small`, `medium` and `large`. It also has two sequences for more than two photos: `img7 img8 img9 img3 img4` and `img10` to `img15`, left to right. `test-images/SOURCES.md` lists where every photo comes from.

### Verify and profile

```sh
./build/verify <left_image> <right_image> [<image> ...]
./build/profile_v0 <left_image> <right_image> [--runs N]
./build/profile_gpu <left_image> <right_image> [<image> ...] --version N [--runs N] [--csv PREFIX]
nsys profile --trace=cuda,nvtx -o trace ./build/profile_gpu <left_image> <right_image> --version N --nsys
```

Every line of `verify` should say `OK` with 0 bytes different. It exits with 1 otherwise. `./build/test_frame` checks the crop on random panoramas.

### Notebooks

The course report, which explains V0 and the CUDA versions V1 to V4, is in the course project's repository: [`notebooks/report.ipynb` in ziap/image-stitching](https://github.com/ziap/image-stitching/blob/master/notebooks/report.ipynb).

[`notebooks/profile.ipynb`](notebooks/profile.ipynb) measures the CUDA versions V1 to V4. Open it in Google Colab, choose a T4 GPU runtime, then _Runtime → Run all_. It clones and builds the course project's repository, [ziap/image-stitching](https://github.com/ziap/image-stitching), which its results come from; V5 is not in it, so measure V5 with `build/profile_gpu --version 5` from this repository.

## Credits

- The algorithm, V0 and the CUDA versions V1 to V4 come from the CSC14120 Parallel Programming final project at the University of Science, VNU-HCM, by Bùi Huy Giáp and Trần Lý Nhật Hào: [ziap/image-stitching](https://github.com/ziap/image-stitching).
- Photos: see [`test-images/SOURCES.md`](test-images/SOURCES.md) (CC BY-SA 3.0 and CC0).
- [stb_image and stb_image_write](https://github.com/nothings/stb) by Sean Barrett, public domain or MIT.
- Icons in the demo and the diagram: [Lucide](https://lucide.dev), ISC licence.
- The "AI" edges: [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) by Picsart AI Research, code and weights under the MIT licence, run by [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT licence. Neither is in this repository: `web/ai.sh` fetches them, and `web/ai/` has their licences.
