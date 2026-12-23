# V5 in CUDA

V5 was written after the course, for the web version first, then brought back to CUDA in `src/v5.cu`. It is not part of the course project. It keeps V0's methods and parameters, and its keypoints, matches, homography and panorama are V0's, byte for byte: `build/verify` reports 0 bytes different on all nine sample pairs, and on the nine sequences of three to six photos below.

## What it changes from V4

V4 waits for the GPU six times per run: for the candidate counts, the keypoints of each photo, the number of matches, the matches and the panorama. To keep at most 2,000 candidates, it sorts every candidate of every level, with one launch per bit of the keys. V5 keeps stages 1 to 5 on the GPU and waits twice: for RANSAC's best hypothesis, and for the panorama.

| Stage | V5 | How |
| --- | --- | --- |
| U Upload | second stream | photo B is uploaded while the GPU works on photo A, as in V4 |
| 1 Preprocess | GPU | grayscale four pixels per thread, then one launch per pyramid level |
| 2 Detect | GPU | FAST-9 for 32 pixels per thread, one bit each; only the 32×32 tiles that have a corner are scored and suppressed |
| 2 Select | GPU | the strongest candidates of each level by radix select, then a bitonic sort of at most 2,048 |
| 3 Describe | GPU | one block per keypoint, blurring only the patch around it |
| 4 Match | GPU | nearest neighbours in both directions, the ratio test and the cross-check |
| 5 RANSAC | GPU, then CPU | V0's 2,000 samples and hypotheses on the GPU; the CPU refits the best one, as V0 does |
| 6a Set up | CPU | V0's code: projection, canvas, mapping |
| 6b Warp and blend | GPU | four bands; each band is downloaded while the next is warped |

The detection and selection steps:

- **FAST, 32 pixels per thread.** A thread loads the 7 rows around 32 pixels of a row and keeps, for each of the 16 circle points, one 32-bit word: bit p says whether point k is brighter (or darker) than pixel p by more than the threshold. An arc of 9 is found for all 32 pixels at once by doubling runs with AND and shifts. A word with a corner marks its tile in a list.
- **Harris and suppression per tile, in 16 KB of shared memory.** Four blocks fit on a multiprocessor. A block computes the gradients of a tile and its 4-pixel ring, the Harris score of each corner (found by its rank, so every thread has work), and then V0's 9×9 suppression. Each corner is first compared with its 8 nearest, and most lose there. For each one that passes, a warp checks the remaining 72 positions of the window, at most three per lane. The next tile's pixels are loaded during the suppression.
- **Radix select instead of a sort.** While corners are found, each level counts them by the first 12 bits of their key. The select kernel then knows how many candidates are surely kept. It refines only the bin where the limit falls, 8 bits per pass, until at most 1,024 candidates remain undecided, and sorts the kept ones with a bitonic sort.

The matching and RANSAC steps:

- **RANSAC's samples without a serial walk.** V0 draws each sample's 4 distinct indices from a seeded generator, so where a sample starts depends on how many draws the samples before it took. The stream is read in chunks of 8,192 positions. Every position of a chunk gets the length of a sample started there, in parallel, and eleven rounds of pointer doubling mark the starts that follow from the chunk's first one. A prefix sum gives each start its sample number. The chunk's last sample says where the next chunk starts.
- **Hypotheses in parallel.** A block fits 64 hypotheses, one per thread. Its warps count their inliers among the correspondences, copied to shared memory. An atomic maximum keeps the most inliers, and the earliest hypothesis on a tie, as V0 does.

## Results on a Tesla T4

From [`measurements/2026-12-20_t4_cuda_v4_v5.txt`](measurements/2026-12-20_t4_cuda_v4_v5.txt): CUDA 12.8, driver 620.70, g++ 13.3, with V4 and V5 measured in the same session.

`build/stitch --runs 20`, average per run in ms:

| Pair | V4 | V5 | V4 / V5 |
| --- | ---: | ---: | ---: |
| small 1+2 (1280×720) | 12.39 | 3.00 | 4.1 |
| small 3+4 | 13.66 | 2.77 | 4.9 |
| small 5+6 | 13.39 | 2.92 | 4.6 |
| medium 1+2 (1920×1080) | 16.43 | 4.62 | 3.6 |
| medium 3+4 | 14.44 | 4.35 | 3.3 |
| medium 5+6 | 13.63 | 4.17 | 3.3 |
| large 1+2 (3840×2160) | 43.85 | 20.52 | 2.1 |
| large 3+4 | 40.90 | 16.59 | 2.5 |
| large 5+6 | 36.01 | 16.14 | 2.2 |

`build/profile_gpu --runs 10` on pair 1+2:

| | small V4 | small V5 | medium V4 | medium V5 | large V4 | large V5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| End to end, no probes (ms) | 12.84 | 2.35 | 13.77 | 4.61 | 39.86 | 17.18 |
| Kernel time (ms) | 5.96 | 1.33 | 7.74 | 2.10 | 24.46 | 5.94 |
| Kernel launches | 215 | 32 | 215 | 32 | 215 | 32 |
| Copies | 10 | 7 | 10 | 7 | 10 | 7 |
| Copied (MB) | 10.4 | 10.3 | 23.2 | 23.1 | 93.7 | 93.6 |
| Buffers | 65 | 15 | 65 | 15 | 65 | 15 |
| Peak device memory (MB) | 79.7 | 18.7 | 139.6 | 41.2 | 377.1 | 164.8 |

V5 also waits for the GPU 2 times per run, where V4 waits 6 times. These are the blocking calls in the code (`download` in `src/v4.cu`, `src/gpu_features.h` and `src/gpu_stages.h`; `download` and `cudaStreamSynchronize` in `src/v5.cu`). `profile_gpu` doesn't count them.

On the 4K pair, V5 spends 7.98 ms uploading the two photos and 6.66 ms downloading the panorama, against 5.94 ms of kernels. The panorama download overlaps the warp, and photo B's upload overlaps the work on photo A, but every byte still crosses PCIe: on this machine about 6.4 GB/s. The upload, the detection of photo B and the download of the panorama make up most of the 17 ms. Of the kernels, Harris and suppression (1.40 ms per photo) and FAST (0.57 ms per photo) take the most.

Registers, stack and shared memory of each kernel are at the end of the log (`cuobjdump -res-usage`).

## More than two images

`stitch_v5_many` stitches three or more photos of one size, taken left to right, into V0's panorama (`stitch_v0_many`, in `src/mosaic.h`). It still waits for the GPU twice.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/many-pipeline.dark.svg">
  <img src="diagrams/many-pipeline.light.svg" width="880" alt="Two lanes, GPU and CPU. The CPU sends the photos, left to right, to the GPU, which runs stages 1 to 5 for every neighbour pair at once and returns one homography per pair. The CPU refits each pair with V0's code, then finds the cameras by bundle adjustment and sets up the cylinder. It sends the mapping to the GPU, which warps and blends every photo, each scaled by its exposure gain, into the panorama, checked byte for byte against V0.">
</picture>

- **Every pair queued at once.** All photos are uploaded on the second stream, each with its own event. Stages 1 to 5 of each neighbour pair are queued on the default stream after them, and each pair writes its RANSAC result to its own slot. The CPU waits once for all of them. A photo inside the sequence goes through stages 1 to 3 twice, once in each of its pairs.
- **Cameras on the CPU.** The CPU refits each pair's best hypothesis, as V0 does, then runs V0's code: one focal length and a rotation per photo from the homographies, bundle adjustment, levelling and the cylindrical canvas.
- **Exposure gains on the GPU.** V0 samples the canvas every 8 pixels and, for each pair of photos, counts the samples where both cover it and sums their luma. One thread per sample does this, adding to shared memory first and then to 64-bit counters. The sums are integers, so their order doesn't matter. A single thread then solves the small system with V0's code (`solve_gains`), in double precision. CUDA rounds `+ - * /` and `sqrt` correctly and `-fmad=false` keeps them unfused, so the gains have V0's bits. With more than 16 photos, the CPU finds the gains instead.
- **One warp for every photo.** Each thread blends one pixel from every photo that covers it (`blend_pixel_many`), in the same four bands as with two photos.

For six 4K photos, an earlier build that found the gains on the CPU spent 42.3 ms in stage 6a and 69.2 ms end to end (`build/profile_gpu`, at the end of the log). With the gains on the GPU, stage 6a takes 3.7 ms and the run 30.3 ms.

From [`measurements/2026-12-23_t4_cuda_v5_many.txt`](measurements/2026-12-23_t4_cuda_v5_many.txt): CUDA 13.0, driver 580.82, g++ 13.3. `build/stitch --runs 20` for V5 and `--runs 3` for V0, average per run in ms:

| Photos | Size | Panorama | V0 | V5 | V0 / V5 |
| --- | --- | --- | ---: | ---: | ---: |
| Old Québec, 5 | 1280×720 | 3313×742 | 1232.5 | 9.01 | 137 |
| Port of Québec, 6 | 1280×720 | 3525×746 | 1072.6 | 10.76 | 100 |
| Old Québec, 5 | 1920×1080 | 4968×1112 | 2131.6 | 14.23 | 150 |
| Port of Québec, 6 | 1920×1080 | 5287×1118 | 2584.5 | 12.20 | 212 |
| Old Québec, 5 | 3840×2160 | 9934×2225 | 9040.5 | 30.09 | 300 |
| Port of Québec, 6 | 3840×2160 | 10572×2235 | 9092.6 | 33.29 | 273 |

The photos are listed in `test-images/SOURCES.md`. `build/verify` also passes on the three synthetic sequences of `web/test/views.sh`, and V1 to V5 still give V0's panorama on the nine pairs.

`build/profile_gpu` takes more than two images too. For the six 4K photos, uploading them takes 12.2 ms and detection 11.0 ms. The warp and the download of the 71 MB panorama overlap and take 6.3 ms.

## Caveats

- The T4 was a cloud machine. Its copy speed and clocks vary between machines, so compare V4 and V5 within one log, not across logs.
- Each log comes from one Colab session; the two-image V4 and V5 numbers above (2026-12-20) and the sequences (2026-12-23) were measured on different machines.
- `notebooks/profile.ipynb` builds the course project's repository, which has no V5. These numbers come from `build/stitch` and `build/profile_gpu` built from this repository.
