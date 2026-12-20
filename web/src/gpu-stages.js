// Panorama stitcher, web version.
// The host side of V1's and V2's stages, for their WebGPU ports: what
// src/gpu_stages.h and src/gpu_features.h do around their kernels, function for
// function, plus V4's detect_both (src/v4.cu).
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - The functions and their references are V1's, V2's and V4's (src/gpu_stages.h,
//     src/gpu_features.h, src/v4.cu).

// Where a port differs from the CUDA function: a pyramid keeps its blurred
// levels in one buffer, because a kernel can't take an array of buffers the way
// a CUDA kernel takes BlurredLevels, an array of pointers. Each level starts at
// a multiple of 256 bytes, the alignment WebGPU requires to bind part of a buffer.

import { KEYPOINT_WORDS, MATCH_WORDS, SCAN_CHUNK, SEGMENTS, SEGMENT_BITS } from "./gpu-kernels.js";
import { warpArgs } from "./pipeline.js";

export const KEYPOINT_BYTES = KEYPOINT_WORDS * 4;
export const MATCH_BYTES = MATCH_WORDS * 4;
const KEY_BITS = 64;

const align = (n, to) => Math.ceil(n / to) * to;
const u32At = (bytes, k = 0) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(k * 4, true);
const bitWidth = (x) => 32 - Math.clz32(x);
const bitCeil = (n) => (n <= 1 ? 1 : 2 ** Math.ceil(Math.log2(n)));

// ---- Prefix sum and radix sort -------------------------------------------------------

export const scanChunks = (n) => Math.ceil(n / SCAN_CHUNK);
export const scanScratchSize = (n) => 1 + scanChunks(n);

/** offsets[i] = values[0] + ... + values[i - 1] for i <= n, in one launch. */
export function exclusiveScan(rt, n, values, offsets, scratch) {
  if (n === 0) {
    rt.clear(offsets, 1); // the total
    return;
  }
  rt.clear(scratch, scanScratchSize(n));
  rt.launch("exclusive_scan", scanChunks(n), [n, 0], [values, offsets, scratch]);
}

/** Buffers for sorting up to `capacity` (key, index) pairs. */
class Sorter {
  constructor(rt, capacity) {
    this.keys = rt.buffer(capacity * 8);
    this.otherKeys = rt.buffer(capacity * 8);
    this.indices = rt.buffer(capacity * 4);
    this.otherIndices = rt.buffer(capacity * 4);
    this.flags = rt.buffer(capacity * 4);
    this.offsets = rt.buffer((capacity + 1) * 4);
    this.scratch = rt.buffer(scanScratchSize(capacity) * 4);
  }

  release() {
    for (const b of [this.keys, this.otherKeys, this.indices, this.otherIndices, this.flags, this.offsets, this.scratch]) b.release();
  }
}

// Sorts the first n pairs by key, largest first, keeping the order of equal
// keys: one stable split per bit, lowest bit first.
function sortDescending(rt, s, n, keyBits) {
  if (n < 2) return;
  for (let bit = 0; bit < keyBits; ++bit) {
    rt.launchPerItem("sort_bit_flags", n, [n, bit], [s.keys, s.flags]);
    exclusiveScan(rt, n, s.flags, s.offsets, s.scratch);
    rt.launchPerItem("sort_scatter", n, [n], [s.keys, s.indices, s.flags, s.offsets, s.otherKeys, s.otherIndices]);
    [s.keys, s.otherKeys] = [s.otherKeys, s.keys];
    [s.indices, s.otherIndices] = [s.otherIndices, s.indices];
  }
}

// ---- Input images ------------------------------------------------------------

/**
 * The image on the GPU: one RGBA word per pixel. An image with `placed` (V3's
 * page-locked copy) is copied on the GPU; any other is uploaded from the page.
 */
export function uploadRgb(rt, img) {
  const bytes = img.width * img.height * 4;
  const buffer = rt.buffer(bytes);
  if (img.placed) rt.copy(img.placed, buffer, bytes);
  else rt.upload(buffer, img.rgba.subarray(0, bytes));
  return buffer;
}

// ---- Stage 1: preprocessing ------------------------------------------------------

export function levelSizes(P, width, height) {
  const sizes = [];
  let w = width;
  let h = height;
  for (let l = 0; l < P.pyramidLevels; ++l) {
    sizes.push({ w, h });
    w = Math.floor((w * P.pyramidOut) / P.pyramidIn);
    h = Math.floor((h * P.pyramidOut) / P.pyramidIn);
  }
  return sizes;
}

/** Grayscale, the pyramid of shrunk grayscale levels, and each level blurred. */
export function preprocess(rt, P, rgb, width, height) {
  let offset = 0;
  const levels = levelSizes(P, width, height).map(({ w, h }) => {
    const level = { w, h, gray: rt.buffer(w * h), blurredOffset: offset };
    offset += align(Math.max(4, w * h), 256);
    return level;
  });
  const blurred = rt.buffer(offset);

  const base = levels[0];
  rt.launchPerWord("to_gray", base.w * base.h, [base.w * base.h], [rgb, base.gray]);
  for (let l = 1; l < levels.length; ++l) {
    const dst = levels[l];
    const n = dst.w * dst.h;
    rt.launchPerWord("downscale", n, [n, dst.w, levels[l - 1].w], [levels[l - 1].gray, dst.gray]);
  }

  const temp = rt.buffer(base.w * base.h);
  for (const level of levels) {
    const n = level.w * level.h;
    const half = [n, level.w, level.h];
    rt.launchPerWord("blur_horizontal", n, half, [level.gray, temp]);
    rt.launchPerWord("blur_vertical", n, half, [temp, { buffer: blurred, offset: level.blurredOffset, size: align(Math.max(4, n), 4) }]);
  }
  temp.release();
  return {
    levels,
    blurred,
    release() {
      for (const level of levels) level.gray.release();
      blurred.release();
    },
  };
}

// ---- Stage 2: keypoint detection ----------------------------------------------------

/**
 * Up to kMaxKeypoints keypoints, level by level (see kLevelKeypoints), each
 * level by (score desc, y asc, x asc). Waits for the GPU once per level, for the
 * number of candidates.
 * @returns {Promise<{len: number, data: import("./gpu-runtime.js").DeviceBuffer}>}
 */
export async function detect(rt, P, pyramid) {
  // Sized for level 0 and reused by the smaller levels.
  const base = pyramid.levels[0];
  const maxPixels = base.w * base.h;
  const capacity = Math.min(maxPixels, P.maxCandidates);
  const isCorner = rt.buffer(maxPixels * 4);
  const scores = rt.buffer(maxPixels * 8);
  const isMax = rt.buffer(maxPixels * 4);
  const offsets = rt.buffer((maxPixels + 1) * 4);
  const scratch = rt.buffer(scanScratchSize(maxPixels) * 4);
  const pixels = rt.buffer(capacity * 4);
  const sorter = new Sorter(rt, capacity);

  const out = { len: 0, data: rt.buffer(P.maxKeypoints * KEYPOINT_BYTES) };
  let budget = 0;
  for (let l = 0; l < P.pyramidLevels; ++l) {
    const { w, h, gray } = pyramid.levels[l];
    const n = w * h;
    rt.launchPerItem("fast_corners", n, [n, w, h], [gray, isCorner]);
    rt.launchPerItem("harris_scores", n, [n, w, h], [gray, isCorner, scores]);
    rt.launchPerItem("local_maxima", n, [n, w], [scores, isMax]);
    exclusiveScan(rt, n, isMax, offsets, scratch);
    rt.launchPerItem("gather_candidates", n, [n, capacity], [isMax, offsets, scores, sorter.keys, sorter.indices, pixels]);

    const found = u32At((await rt.download(offsets, 4, n * 4)).bytes);
    const candidates = Math.min(found, capacity);
    sortDescending(rt, sorter, candidates, P.scoreBits);

    // Share this level leaves unused goes to the next one.
    budget += P.levelKeypoints[l];
    const taken = Math.min(candidates, budget);
    rt.launchPerItem("take_strongest", taken, [taken, w, l, out.len], [sorter.keys, sorter.indices, pixels, out.data]);
    out.len += taken;
    budget -= taken;
  }
  for (const b of [isCorner, scores, isMax, offsets, scratch, pixels]) b.release();
  sorter.release();
  return out;
}

/**
 * V4's detect_both: the same keypoints as detect on each image, with one sort
 * for every level of both and one wait for the GPU.
 */
export async function detectBoth(rt, P, pyramids) {
  const L = P.pyramidLevels;
  const S = SEGMENTS(P);
  const level = (s) => pyramids[Math.floor(s / L)].levels[s % L];
  let maxPixels = 0;
  const slots = [0]; // every segment gets room for the most it can keep
  for (let s = 0; s < S; ++s) {
    const n = level(s).w * level(s).h;
    maxPixels = Math.max(maxPixels, n);
    slots.push(slots[s] + Math.min(n, P.maxCandidates));
  }
  const slotCount = slots[S];
  const scores = rt.buffer(slotCount * 8);
  const pixels = rt.buffer(slotCount * 4);
  const stats = rt.buffer(S * 16);
  rt.clear(stats, S * 4);
  {
    const isCorner = rt.buffer(maxPixels * 4);
    const scoreMap = rt.buffer(maxPixels * 8);
    const isMax = rt.buffer(maxPixels * 4);
    const offsets = rt.buffer((maxPixels + 1) * 4);
    const scratch = rt.buffer(scanScratchSize(maxPixels) * 4);
    for (let s = 0; s < S; ++s) {
      const { w, h, gray } = level(s);
      const n = w * h;
      rt.launchPerItem("fast_corners", n, [n, w, h], [gray, isCorner]);
      rt.launchPerItem("harris_scores", n, [n, w, h], [gray, isCorner, scoreMap]);
      rt.launchPerItem("local_maxima", n, [n, w], [scoreMap, isMax]);
      exclusiveScan(rt, n, isMax, offsets, scratch);
      rt.launchPerItem("gather_segment", n, [n, slots[s + 1] - slots[s], slots[s], s], [isMax, offsets, scoreMap, scores, pixels, stats]);
    }
    for (const b of [isCorner, scoreMap, isMax, offsets, scratch]) b.release();
  }

  // The only wait for the GPU in this stage.
  const found = (await rt.download(stats, S * 16)).bytes;

  const packed = [0];
  const kept = [0];
  const widths = [];
  let high = 0;
  let low = 1; // max_score starts at 1
  let budget = 0;
  for (let s = 0; s < S; ++s) {
    const candidates = Math.min(u32At(found, 4 * s), slots[s + 1] - slots[s]);
    packed.push(packed[s] + candidates);
    high |= u32At(found, 4 * s + 1);
    low |= u32At(found, 4 * s + 2);
    // Share a level leaves unused goes to the next one of its image.
    const l = s % L;
    budget = (l === 0 ? 0 : budget) + P.levelKeypoints[l];
    const taken = Math.min(candidates, budget);
    kept.push(kept[s] + taken);
    budget -= taken;
    widths.push(level(s).w);
  }

  const lenA = kept[L];
  const out = [
    { len: lenA, data: rt.buffer(P.maxKeypoints * KEYPOINT_BYTES) },
    { len: kept[S] - lenA, data: rt.buffer(P.maxKeypoints * KEYPOINT_BYTES) },
  ];
  const n = packed[S];
  if (n > 0) {
    // No score has a bit above the largest one's, so those need no pass.
    const scoreBits = high !== 0 ? 32 + bitWidth(high) : bitWidth(low);
    const keyBits = scoreBits + SEGMENT_BITS(P);
    // Powers of two, so that the pool sees few different sizes.
    const capacity = bitCeil(n);
    const scratchSize = scanScratchSize(n);
    let keys = rt.buffer(capacity * 8);
    let otherKeys = rt.buffer(capacity * 8);
    let values = rt.buffer(capacity * 4);
    let otherValues = rt.buffer(capacity * 4);
    const ones = rt.buffer(KEY_BITS * 4);
    const scratch = rt.buffer(KEY_BITS * scanScratchSize(capacity) * 4);
    rt.clear(ones, KEY_BITS);
    rt.clear(scratch, keyBits * scratchSize); // every pass's at once
    rt.launchPerItem("sort_pack", n, segmentArgs([n, scoreBits], P, [packed, slots]), [scores, pixels, keys, values, ones]);
    for (let bit = 0; bit < keyBits; ++bit) {
      rt.launch("sort_pass", scanChunks(n), [n, bit * scratchSize, bit], [keys, values, ones, otherKeys, otherValues, scratch]);
      [keys, otherKeys] = [otherKeys, keys];
      [values, otherValues] = [otherValues, values];
    }
    rt.launchPerItem("take_strongest_both", kept[S], segmentArgs([kept[S], scoreBits], P, [kept, packed, widths]), [keys, values, out[0].data, out[1].data]);
    for (const b of [keys, otherKeys, values, otherValues, ones, scratch]) b.release();
  }
  for (const b of [scores, pixels, stats]) b.release();
  return out;
}

// Args with two words, then arrays of segment values, each padded to whole
// vec4u as a uniform array of them is.
function segmentArgs(head, P, arrays) {
  const words = [...head, 0, 0];
  for (const a of arrays) {
    const padded = align(a.length, 4);
    for (let k = 0; k < padded; ++k) words.push(a[k] ?? 0);
  }
  return Uint32Array.from(words);
}

// ---- Downloads ------------------------------------------------------------------

/** V1's download_features: every blurred level of the image, and its keypoints. */
export async function downloadFeatures(rt, pyramid, keypoints) {
  const levels = [];
  for (const level of pyramid.levels) {
    const n = level.w * level.h;
    levels.push((await rt.download(pyramid.blurred, n, level.blurredOffset)).bytes);
  }
  return { levels, keypoints: await downloadKeypoints(rt, keypoints) };
}

export async function downloadKeypoints(rt, keypoints) {
  return (await rt.download(keypoints.data, keypoints.len * KEYPOINT_BYTES)).bytes;
}

/** The number of matches, then the matches: two waits, as download_matches. */
export async function downloadMatches(rt, matches) {
  const len = u32At((await rt.download(matches.offsets, 4, matches.candidates * 4)).bytes);
  return { len, bytes: (await rt.download(matches.data, len * MATCH_BYTES)).bytes };
}

// ---- Stage 3: description (V2) ------------------------------------------------------

// The kernels' Args: n, then each level's (byte offset, width, height, 0).
function levelArgs(n, pyramid) {
  const words = [n, 0, 0, 0];
  for (const level of pyramid.levels) words.push(level.blurredOffset, level.w, level.h, 0);
  return Uint32Array.from(words);
}

/** One descriptor per keypoint, in the same order. */
export function describe(rt, P, pyramid, keypoints, tables) {
  const n = keypoints.len;
  const bins = rt.buffer(n * 4);
  const descriptors = rt.buffer(n * P.descriptorWords * 4);
  const args = levelArgs(n, pyramid);
  rt.launchPerItem("orientation_bins", n, args, [keypoints.data, pyramid.blurred, tables, bins]);
  rt.launchPerItem("describe", n, args, [keypoints.data, pyramid.blurred, tables, bins, descriptors]);
  bins.release();
  return descriptors;
}

// ---- Stage 4: matching (V2) ---------------------------------------------------------

/** Matches sorted by their index in A: the prefix sum keeps the order. */
export function match(rt, a, lenA, b, lenB) {
  const forward = rt.buffer(lenA * MATCH_BYTES);
  const backward = rt.buffer(lenB * MATCH_BYTES);
  const isMatch = rt.buffer(lenA * 4);
  const scratch = rt.buffer(scanScratchSize(lenA) * 4);
  const out = { data: rt.buffer(lenA * MATCH_BYTES), offsets: rt.buffer((lenA + 1) * 4), candidates: lenA };
  rt.launchPerItem("nearest_neighbors", lenA, [lenA, lenB], [a, b, forward]);
  rt.launchPerItem("nearest_neighbors", lenB, [lenB, lenA], [b, a, backward]);
  rt.launchPerItem("match_flags", lenA, [lenA], [forward, backward, isMatch]);
  exclusiveScan(rt, lenA, isMatch, out.offsets, scratch);
  rt.launchPerItem("gather_matches", lenA, [lenA], [forward, isMatch, out.offsets, out.data]);
  for (const buf of [forward, backward, isMatch, scratch]) buf.release();
  out.release = () => {
    out.data.release();
    out.offsets.release();
  };
  return out;
}

// ---- Stage 6b: warping and blending ---------------------------------------------------

/**
 * Draws the panorama for the mapping WebAssembly chose (finish: what
 * Stitch.ransac returns) and downloads it; `pinned` takes the download's memory
 * from the pool, as make_panorama_buffer does.
 */
export async function warpBlend(rt, finish, a, b, rgb, pinned) {
  const m = finish.mapping;
  const pixels = m.width * m.height;
  const trig = rt.buffer(Math.max(1, m.width) * 8);
  if (m.sin) {
    rt.upload(trig, m.sin);
    rt.upload(trig, m.cos, m.width * 4);
  }
  const canvas = rt.buffer(pixels * 4);
  rt.clear(canvas, pixels); // black where neither image reaches
  rt.launchPerItem("warp_blend", pixels, warpArgs(finish, a, b), [rgb[0], rgb[1], trig, canvas]);
  const out = await rt.download(canvas, pixels * 4, 0, pinned);
  canvas.release();
  trig.release();
  return { width: m.width, height: m.height, rgba: out.bytes, release: out.release };
}
