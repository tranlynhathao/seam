# The web version

The demo runs every version of the course project in a browser, on the visitor's own device, and checks each one against V0 byte for byte.

- **V0** is the sequential C++ compiled to WebAssembly. It runs in a worker thread, on one CPU core.
- **V1 to V4** are the CUDA versions ported to WebGPU kernel for kernel: the same kernels, launched in the same order, with the same waits for the GPU and the same buffers. The CPU stages they keep run V0's own code in WebAssembly.
- **V5** is a new version built for the browser. It uses what WebGPU does well, where a port has to copy what CUDA does.

## The versions

| Version | What it changes | Kernel launches | Waits for the GPU | Buffers created |
| --- | --- | ---: | ---: | ---: |
| V0 | Sequential, one CPU core | none | none | none |
| V1 | Stages 1, 2 and 6b on the GPU, one thread per pixel. Detection waits for each level's candidate count, sorts with a 56-pass radix sort, and the blurred pyramids go back to the CPU for stages 3 to 5 | 3746 | 35 | 52 |
| V2 | Description and matching on the GPU too, so only keypoints and matches come back | 3756 | 21 | 63 |
| V3 | V2 that keeps its buffers between runs, with its inputs placed before the run and the panorama read in place | 3756 | 21 | 0 |
| V4 | V3 with one sort for every level of both photos, only on the bits the scores use, and one wait in detection instead of sixteen | 213 to 215 | 6 | 0 |
| V5 | Built for the browser: see below | 19 | 2 | 0 |

The counts are per run, from `web/test/gpu.mjs` (the same on every pair, except V4's launches, which follow the number of score bits). A launch is a kernel, or a dispatch in WebGPU; a wait is a read from the GPU that the CPU has to wait for. V3 and V4 create their buffers in the first run and take them from their pool after that. V5 keeps its buffers between runs and makes a new one only when a larger photo needs it.

## Porting CUDA to WebGPU

`web/src/gpu-runtime.js` does what `src/cuda_util.h` does: buffers from a pool or created, launches, uploads and downloads, and a count of each. `web/src/gpu-kernels.js` has one WGSL shader per `__global__` function of `src/gpu_stages.h`, `src/gpu_features.h` and `src/v4.cu`, with the same name, block size and work per thread. `web/src/gpu-stages.js` has their host functions, and `web/src/gpu-versions.js` each version's `run_pipeline`. Where WGSL has no equivalent:

- **No 8-bit integers.** A grayscale image is its bytes packed four to a 32-bit word, in the same order as CUDA's `uint8_t` array; a thread computes the four pixels of a word, so two threads never write one word.
- **No 64-bit integers.** A score is two 32-bit words, and the 64-bit products are built from 16-bit pieces. V4's `atomicMax` on the largest score becomes an `atomicOr` of every score: V4 uses only its highest bit, which is the same.
- **No pointers.** Offsets that CUDA adds to a pointer go in the kernel's arguments. A pyramid's blurred levels share one buffer, each starting at a multiple of 256 bytes, where V1 passes an array of pointers.
- **No forward-progress guarantee.** The prefix sum of V1 to V4 is a decoupled look-back scan (Merrill and Garland, NVR-2016-002): a workgroup waits for the sum of the chunks before its own. CUDA runs every block to the end; WebGPU doesn't promise that, and some Apple GPUs don't give it ([Smith, Levien and Owens, SPAA 2025](https://doi.org/10.1145/3694906.3743326)). As in their decoupled fallback, a workgroup that has read an earlier chunk's status 4096 times without an answer computes that chunk's sum itself. The sum is the same either way.
- **No page-locked memory.** V3 and V4 place their inputs, before the run and outside its time, in buffers the page writes and the GPU reads, and read the panorama from a mapped buffer without a copy. Both come from the pool, as V3's `cudaMallocHost` memory does. V1 and V2 upload from the page's memory and copy the panorama out.
- **No streams.** A page has one queue, where copies and kernels run in the order they were submitted. V4 overlaps the upload of photo B with the work on photo A on a second CUDA stream, which can't be done here, so the port of V4 has its detection change only.

## V5: built for the browser

V5 is organised around what a browser costs: each wait for the GPU is a round trip through the page's event loop, and each dispatch has a fixed price. Stages 1 to 5 go to the GPU in one submission, and the page waits twice: for the best RANSAC hypothesis with its correspondences (32 KB), and for the panorama.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/web-pipeline.dark.svg">
  <img src="diagrams/web-pipeline.light.svg" width="880" alt="Three lanes: GPU, the page on the CPU, and a worker on the CPU. The page decodes the two photos and sends them to the GPU and to the worker. The GPU detects corners and keeps the strongest 2000, describes and matches them and tests the RANSAC hypotheses, then sends the best homography to the page. The page refits it and sets up the projection, and sends the mapping to the GPU, which warps and blends the panorama. Meanwhile the worker runs V0, one stage at a time; the page compares its results with V5's, byte for byte.">
</picture>

| Stage | V5 | How |
| --- | --- | --- |
| 1 Preprocess | GPU | grayscale, then the 8-level pyramid, one dispatch per level |
| 2 Detect | GPU | FAST-9 into one bit per pixel, then Harris and 9×9 suppression for the 16×16 tiles that have a corner |
| 2 Select | GPU | the 2000 strongest, as V0 keeps them, by radix select |
| 3 Describe | GPU | one workgroup per keypoint: the blur of its patch, orientation by intensity centroid, 256-bit BRIEF |
| 4 Match | GPU | nearest neighbours in both directions, the ratio test and the cross-check |
| 5 RANSAC | GPU, then CPU | V0's 2000 samples, a thread per hypothesis to fit it, a workgroup per hypothesis to count its inliers; the CPU refits the best one with V0's code |
| 6a Set up | CPU | V0's code: projection, canvas, mapping |
| 6b Warp and blend | GPU | bilinear sampling and feathering, one thread per pixel |

What it does differently from the ports:

- **No prefix sum.** Each corner takes a slot with an atomic counter, so their order varies from run to run. The selection's keys hold the raster position after the score, which puts them back in V0's order.
- **No sort.** While corners are found, each level counts them by the first 12 bits of their key. The selection refines only the bin where the limit falls, 8 bits at a time, until the undecided keys fit in workgroup memory. V4 needs a radix sort of more than 50 passes, one per bit of its keys.
- **Every level at once.** The pyramid is one buffer of packed words holding every level of both photos, and each detection dispatch covers them all.
- **Indirect dispatch.** The tile pass reads its workgroup count from a buffer the GPU wrote, so the CPU doesn't wait to read it.
- **Kept buffers.** Every buffer stays for the next run; a run makes one only when a larger photo needs it.

The CUDA version of V5, `src/v5.cu`, follows the same plan: [`cuda-v5.md`](cuda-v5.md).

## Getting the same bytes as V0

Every stage up to the homography is integer arithmetic, and the GPU versions give the same keypoints, scores, descriptors and matches as V0 by construction. The warp is floating point, where that is harder:

- On an Apple M1 (Metal, through Dawn), 31% of 1,048,576 random single-precision divisions were not correctly rounded, and the shader compiler fused or reordered sums in larger shaders. WGSL allows both: see its sections on [floating-point accuracy](https://www.w3.org/TR/WGSL/#concrete-float-accuracy) and [reassociation and fusion](https://www.w3.org/TR/WGSL/#reassociation-and-fusion).
- The warp shader divides with its own `div()`, built from integer operations and correctly rounded: no error on the same 1,048,576 pairs nor on the edge cases tested.
- Every intermediate result passes through `min(x, inf)`, with `inf` read from a uniform buffer. The compiler can't see that this changes nothing, so it can't fuse or reorder across it.
- RANSAC's fit takes square roots. WGSL's `sqrt` may be off by several ulp, so the shader corrects it to the correctly rounded result (`csqrt()`). The trigonometry of the setup runs on the CPU.

The C++ standard library doesn't promise the same results everywhere either: single-precision `cos` gave a different bit on macOS than in Emscripten's library, which changed 5 bytes of one 4K panorama. `src/geometry.h` now evaluates `sin`, `cos`, `atan2`, `hypot` and `acos` in double precision and rounds once. These run on the CPU only; the CUDA versions use the same tables.

With these, the WebAssembly V0 writes the same panoramas as the native V0 (`web/test/v0.mjs`), and V1 to V5 the same as V0 at every stage (`web/test/gpu.mjs`), on all nine sample pairs. V1 to V4 use V5's warp shader, which is their `warp_blend_kernel` with these two changes.

## Results

`node web/test/gpu.mjs small medium large --runs 3` on an Apple M1, macOS, through Dawn (npm package `webgpu` 0.6.2), on 2026-12-20; the full output is in [`measurements/2026-12-20_m1_versions.txt`](measurements/2026-12-20_m1_versions.txt). Every version is the fastest of three runs; the first run of each includes creating its buffers. Times run from pixels in memory to the panorama in memory, in milliseconds. Every version gave V0's keypoints, descriptors, matches, homography and panorama on every pair.

| Pair | Size | V0 | V1 | V2 | V3 | V4 | V5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, 2 | 1280×720 | 293.8 | 286.9 | 241.2 | 233.7 | 77.2 | 15.2 |
| 3, 4 | 1280×720 | 173.1 | 201.8 | 166.3 | 162.8 | 70.8 | 15.4 |
| 5, 6 | 1280×720 | 160.7 | 156.8 | 126.8 | 139.5 | 87.4 | 15.4 |
| 1, 2 | 1920×1080 | 630.2 | 440.2 | 423.6 | 398.3 | 105.7 | 24.5 |
| 3, 4 | 1920×1080 | 351.7 | 358.1 | 329.9 | 303.1 | 88.9 | 22.8 |
| 5, 6 | 1920×1080 | 286.3 | 194.6 | 155.7 | 120.7 | 96.0 | 19.2 |
| 1, 2 | 3840×2160 | 2163.0 | 955.6 | 820.2 | 751.6 | 243.9 | 78.8 |
| 3, 4 | 3840×2160 | 1243.1 | 652.8 | 601.9 | 568.4 | 215.3 | 71.7 |
| 5, 6 | 3840×2160 | 1250.9 | 505.6 | 398.1 | 286.6 | 161.9 | 53.8 |

- **V1** is slower than V0 on two of the small and medium pairs and within 2% of it on two more: 3746 launches and 35 waits cost about what the GPU saves on few pixels. At 4K it is 1.9 to 2.5 times as fast.
- **V2** is 4 to 21% faster than V1: it stops sending the blurred pyramids back.
- **V3** is faster than V2 on eight of the nine pairs, by up to 28%, and 10% slower on the third small pair.
- **V4** is 1.3 to 3.8 times as fast as V3. Its launches fall from 3756 to about 214, and its waits from 21 to 6.
- **V5** is 3.0 to 5.7 times as fast as V4, and 10 to 27 times as fast as V0.

Detection is most of V0's time, and it grows with the number of corners: pair 1, 2 has the most, 2.8 and 1.6 million at 4K against about 90,000 per photo for pair 5, 6.

These are the WebGPU versions on an M1. The CUDA versions run on an NVIDIA GPU, where launches and waits cost less, so their ratios differ: V5 against V4 in CUDA is in [`cuda-v5.md`](cuda-v5.md).

## More than two photos

V0 and V5 also stitch three or more photos of one size, taken left to right (the demo takes up to twelve). V1 to V4 stay two-photo ports of the course project. In the demo, the sample scenes "Old Québec" (5 photos) and "Port of Québec" (6) use this path, and so do three or more photos of your own.

V0 runs `stitch_v0_many` from `src/mosaic.h`: stages 1 to 5 for every neighbour pair, then one focal length and a rotation per photo from the homographies, refined by bundle adjustment and levelled, a cylindrical canvas, Brown and Lowe's exposure gains, and a blend weighted by each photo's distance to its edge. V5's `runMany` follows CUDA V5's plan ([`cuda-v5.md`](cuda-v5.md#more-than-two-images)), still with two waits:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/many-pipeline.dark.svg">
  <img src="diagrams/many-pipeline.light.svg" width="880" alt="Two lanes, GPU and CPU. The CPU sends the photos, left to right, to the GPU, which runs stages 1 to 5 for every neighbour pair at once and returns one homography per pair. The CPU refits each pair with V0's code, then finds the cameras by bundle adjustment and sets up the cylinder. It sends the mapping to the GPU, which warps and blends every photo, each scaled by its exposure gain, into the panorama, checked byte for byte against V0.">
</picture>

The diagram holds for both builds. It leaves out where the exposure gains are found: here in WebAssembly with the cameras, and on the GPU in CUDA V5.

- **One buffer of photos.** Every photo goes in one storage buffer, each at an offset aligned to 256 bytes. The passes of each pair bind their two photos there.
- **Every pair in one command buffer.** Stages 1 to 5 of each pair are encoded one pair after another, and each pair's result is copied to its own slot before the next pair reuses the buffers. A photo inside the sequence goes through stages 1 to 3 twice, once in each of its pairs.
- **Cameras and gains in WebAssembly.** The page refits each pair and runs V0's cameras, canvas and gains. CUDA V5 finds the gains on the GPU. Here, WGSL has no double precision to solve for them with V0's bits, and reading the sums back would add a third wait.
- **One warp for every photo.** The `warpMany` shader blends every photo that covers a pixel, with the same `div()` and `k()` as the two-photo warp.

`web/test/many.mjs` checks, for each sequence, that the WebAssembly V0 writes the native V0's panorama. It also checks that V5 gives V0's correspondences and homography for every pair, its cameras, canvas and gains (as float bits), and its panorama.

`node web/test/many.mjs build/many-sets --runs 3` on the same M1, on 2026-12-23: [`measurements/2026-12-23_m1_v5_many.txt`](measurements/2026-12-23_m1_v5_many.txt). Fastest of three runs, in milliseconds. Every sequence matched byte for byte.

| Photos | Size | Panorama | V0 | V5 | V0 / V5 |
| --- | --- | --- | ---: | ---: | ---: |
| Old Québec, 5 | 1280×720 | 3313×742 | 482.7 | 58.1 | 8.3 |
| Port of Québec, 6 | 1280×720 | 3525×746 | 530.4 | 68.6 | 7.7 |
| Old Québec, 5 | 1920×1080 | 4968×1112 | 979.0 | 100.6 | 9.7 |
| Port of Québec, 6 | 1920×1080 | 5287×1118 | 1047.0 | 112.0 | 9.3 |
| Old Québec, 5 | 3840×2160 | 9934×2225 | 3578.2 | 327.2 | 10.9 |
| Port of Québec, 6 | 3840×2160 | 10572×2235 | 3520.7 | 416.5 | 8.5 |
| `pan4`, 4 | 1280×720 | 1980×745 | 577.0 | 49.1 | 11.8 |
| `exposure5`, 5 | 1280×720 | 1977×721 | 266.8 | 39.2 | 6.8 |
| `portrait3`, 3 | 720×1280 | 1259×1387 | 266.1 | 35.6 | 7.5 |

`pan4`, `exposure5` and `portrait3` are views of one photo through a camera turned about its centre (`web/test/views.sh`, `tools/make_views.cpp`); `exposure5` also changes each view's brightness. The page's steps in WebAssembly take 2.7 to 50.6 ms of each run and grow with the canvas, mostly in sampling the gains.

## Whole, crop, fill or AI

A panorama's canvas has empty black edges where no photo reaches. Under the panorama, the demo offers four choices for them, which also apply to the download:

- **Whole:** the whole canvas, edges included.
- **Crop:** the largest rectangle that the photos cover (`src/frame.h`), found in integers from each column's covered rows. `tools/test_frame.cpp` checks it against brute force.
- **Fill:** the panorama warped to fill its bounding rectangle, after He, Chang and Sun, [Rectangling panoramic images via warping](https://doi.org/10.1145/2461912.2462004) (SIGGRAPH 2013). Nothing is cut off and nothing is invented: what the corners lacked is made up by stretching the photos near them.
- **AI:** the empty edges painted by an inpainting model, MI-GAN. The panorama keeps its size and its photos' pixels, and the painted pixels are invented. "Mark painted" tints them.

![The beach pair before and after Fill. Above, the stitched canvas: the left photo is a rectangle and the right one a taller, slanted quadrilateral, with black around both. Below, the same scene warped to fill the rectangle: the shoreline, horizon and trees keep their shapes, and no black remains.](images/fill-beach.jpg)

Fill is `src/rectangle.cpp`, written for this project from the paper:

1. **Seams.** On a copy shrunk by a whole factor to at most 2²⁰ pixels, seams are inserted one at a time across the longest empty run on any side, moving everything between the seam and that side one pixel outward, until no side has an empty pixel. This gives a first warp to the rectangle, as a displacement for every pixel.
2. **Mesh.** About 400 nearly square quads are laid on the rectangle and carried back to the panorama by that displacement.
3. **Lines.** Straight lines are found in the shrunk panorama with a simplified LSD (region growing on the 2×2 gradient and a rectangle fit, without its a-contrario test). They are cut where they cross the mesh's triangles.
4. **Optimisation.** The rectangle's mesh minimises the paper's energy: each quad stays close to a similarity transform of its panorama quad, each line piece keeps its direction up to one rotation shared by lines of similar orientation (50 bins), and the boundary lands on the rectangle. The paper's weights apply: 100 for lines and 10⁸ for the boundary. Ten rounds alternate between solving for the mesh, a banded linear system solved by Cholesky, and updating the rotations.
5. **Warp.** The panorama is warped at full size, one triangle at a time, with bilinear sampling of covered pixels only.

Every step is integer arithmetic, or double precision with `+ − × ÷` and `sqrt` in a fixed order, plus the `*_f` helpers of `geometry.h` for angles. The page runs it in WebAssembly in the V0 worker, and `stitch --rectangle` runs it natively. On the M1, the two give the same bytes, as do builds with clang++ and g++: [`measurements/2026-12-23_m1_rectangle.txt`](measurements/2026-12-23_m1_rectangle.txt). `web/test/v0.mjs` compares the page's Fill with `--rectangle` on every sample pair, at every size.

Fill took 60 ms to 1.4 s natively and 0.1 to 2.6 s in WebAssembly, depending on the panorama's size and on how much of the edge is empty. The M1 was running other work at the time, so these times are only an order of magnitude. Fill runs on the CPU in every version; no GPU version does it. Where a triangle near a corner reaches past the photos, the nearest covered pixel of the column is used. The log counts those pixels: 1,857 of 1.6 million on the beach pair, where the right photo's lower corner is far from the rectangle.

### AI

The model is MI-GAN: Sargsyan, Navasardyan, Xu and Shi, [MI-GAN: A Simple Baseline for Image Inpainting on Mobile Devices](https://github.com/Picsart-AI-Research/MI-GAN) (ICCV 2023). Its code and weights are under the MIT licence. The demo loads its ONNX pipeline, 28 MB, which takes a 512 px image and a mask. It runs through [ONNX Runtime Web](https://onnxruntime.ai) (MIT): on the GPU through WebGPU when the browser has it, else on the CPU in WebAssembly. The model and the runtime are downloaded only when "AI" is first chosen: 57 MB with WebGPU, 43 MB without. A worker of their own runs them (`web/src/ai-worker.js`), so the page stays responsive.

![The beach pair before and after AI. Above, the stitched canvas, with black around the two photos. Below, the same panorama with the black painted: sky and clouds continue above the trees, and the water and shore continue below the right photo.](images/ai-beach.jpg)

The model paints at 512 px, and a panorama is several times larger, so `web/src/inpaint.js` paints it one window at a time:

1. **Empty pixels.** A pixel is empty above its column's first covered pixel or below its last, as for Crop. The empty area is grown by 4 px, to cover the dark rim the warp's interpolation leaves along each photo's border.
2. **Windows.** The panorama is extended by 128 px of its mirror image on each side. 512 px windows of the extended panorama, every 448 px, are painted in rows, each one that holds an empty pixel. Without the mirror, an edge band has photo on one side only; on the port of Québec, the model then painted the sky above the photos dark.
3. **Keep and cross-fade.** Each window keeps what it painted of the panorama itself, except within 32 px of a side where another window follows. Where two windows painted the same pixels, the later one fades in over 32 px, so no seam is visible between them.

To measure it, the test set uses real panoramas. A case is the largest rectangle that one scene's panorama covers, where every pixel is a photo's, with the empty edges of another scene's panorama hidden. The model then paints them back, and so do OpenCV's two classical fills, Telea's and its Navier-Stokes based one. The painting is then compared with the hidden pixels (`web/test/inpaint.mjs` and `inpaint_score.py`). On 20 cases at 1280 and 1920 px, where 2 to 13 % of the picture was hidden, the scores were ([`measurements/2026-12-23_m1_inpaint.txt`](measurements/2026-12-23_m1_inpaint.txt)):

| Fill | PSNR of the painted pixels | LPIPS of the painted pixels | Lowest LPIPS |
| --- | --- | --- | --- |
| OpenCV Telea | 23.9 dB | 0.193 | 1 case of 20 |
| OpenCV Navier-Stokes | 23.9 dB | 0.203 | none |
| MI-GAN | 23.8 dB | 0.114 | 19 cases of 20 |

PSNR, the average error of each pixel, is about the same for the three: none of them knows what was hidden. LPIPS measures how different two images look, with a lower score meaning closer, and MI-GAN's is 41 % lower than Telea's. The classical fills smear the border's colours across the empty area, while the model paints texture: clouds, water, foliage. The one case MI-GAN lost has one of the two largest empty areas, a band along the top of a 1920 px panorama. Mirrored, that band is twice as tall, and the model drew bright streaks into it. The same test chose the settings: 512 px windows on the mirrored panorama did better than 1024 px windows the model sees at half size, with or without the mirror, in all 14 cases compared.

In headless Chrome on the M1, one 512 px window takes 0.48 s on the GPU and 3.6 s on the CPU in WebAssembly, the median of 10 runs; the two results differ by at most 1 in 0.9 % of the bytes. In the demo, with the windows' own work and their way to and from the worker, a window took 0.6 to 0.9 s on the GPU: 8 s for the beach pair at 1280 px (9 windows, the GPU code compiled on the way), 20 s for the six-photo port of Québec at 1280 px (27 windows), and 41 s for the port at 3840 px (63 windows).

Unlike every other step of the demo, AI is not deterministic across devices: the GPU and the CPU round differently. So it is not compared with V0, and none of the byte-for-byte checks apply to it.

## Browser support

V1 to V5 need WebGPU: recent Chrome, Edge and Safari have it, and Firefox on Windows. Elsewhere the page runs V0 only and says so. V5's GPU times per stage need the `timestamp-query` feature; without it the page shows its CPU steps and total only.
