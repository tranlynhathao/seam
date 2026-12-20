// Panorama stitcher, web version.
// The kernels of the CUDA versions V1 to V4 in WGSL: one shader for each
// __global__ function of src/gpu_stages.h, src/gpu_features.h and src/v4.cu, with
// its name, its threads per block and its work per thread.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - The kernels and their references are V1's, V2's and V4's (src/gpu_stages.h,
//     src/gpu_features.h, src/v4.cu); the methods are V0's.
//   - W3C. WebGPU Shading Language, https://www.w3.org/TR/WGSL/ (atomics, uniformity,
//     workgroupUniformLoad)
//   - D. Merrill, M. Garland. Single-pass parallel prefix scan with decoupled look-back. NVIDIA
//     Technical Report NVR-2016-002, 2016. (exclusive_scan, sort_pass)
//   - T. Smith, R. Levien, J. D. Owens. Decoupled Fallback: A Portable Single-Pass GPU Scan.
//     SPAA 2025, doi:10.1145/3694906.3743326. (a workgroup that waits too long for an
//     earlier chunk computes that chunk's sum itself)

// What WGSL changes, and how each kernel keeps the CUDA one's result:
//
// - No 8-bit integers. A grayscale image is its bytes packed into 32-bit words,
//   four pixels to a word, in the order of CUDA's uint8_t array, so the bytes
//   are the same. A kernel that writes one computes the four pixels of a word per
//   thread, so that two threads never write the same word.
// - No 64-bit integers. An int64 is a vec2u (high, low); products are built from
//   16-bit pieces, and keys are compared, shifted and masked in halves. V4's
//   atomicMax on the largest score becomes an atomicOr of every score: V4 only
//   uses its highest bit, which is the same.
// - No pointers. Buffers are bound whole, and the offsets CUDA adds to a pointer
//   travel in the arguments. A kernel's arguments are the uniform `a`, at binding 0.
// - No forward-progress guarantee. V1's prefix sum has a workgroup wait for the
//   sum of an earlier one, which CUDA runs to completion. WebGPU doesn't promise
//   that (Apple's GPUs don't give it), so after SPINS reads without an answer
//   the waiting workgroup sums the earlier chunk itself. Either way the sum is
//   the same.
// - Pixels are one RGBA word: the input images, and the panorama.
//
// Every parameter comes from common.h through the WebAssembly module (P).

export const THREADS = 256; // kThreadsPerBlock
export const KEYPOINT_THREADS = 64; // kKeypointThreadsPerBlock
export const SCAN_THREADS = 256; // kScanThreads
export const SCAN_PER_THREAD = 8; // kScanPerThread
export const SCAN_CHUNK = SCAN_THREADS * SCAN_PER_THREAD;
export const KEYPOINT_WORDS = 6; // a Keypoint: x, y, level, padding, score low, score high
export const MATCH_WORDS = 3; // a Match or a Nearest
export const ORB_PATTERNS = 64; // word offset of the BRIEF patterns in the ORB tables

const SPINS = 4096;
const u = (v) => `${v >>> 0}u`;

const item = /* wgsl */ `
// item_index(): dispatches are two-dimensional when one dimension can't hold
// enough workgroups.
fn item(gid: vec3u, groups: vec3u, size: u32) -> u32 {
  return gid.y * (groups.x * size) + gid.x;
}
`;

const main = (size) => /* wgsl */ `
@compute @workgroup_size(${size})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = item(gid, groups, ${u(size)});`;

// Byte i of a packed grayscale buffer bound as `name`.
const bytes = (name) => /* wgsl */ `
fn ${name}_at(i: u32) -> u32 { return (${name}[i >> 2u] >> ((i & 3u) << 3u)) & 0xffu; }
`;

// int64 as vec2u(high, low).
const wide = /* wgsl */ `
fn mul64(a: u32, b: u32) -> vec2u {
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0;
  let mid = a0 * b1 + (p00 >> 16u);
  let mid2 = a1 * b0 + (mid & 0xffffu);
  return vec2u(a1 * b1 + (mid >> 16u) + (mid2 >> 16u), (mid2 << 16u) | (p00 & 0xffffu));
}
fn sub64(x: vec2u, y: vec2u) -> vec2u { return vec2u(x.x - y.x - u32(x.y < y.y), x.y - y.y); }
fn lt64(x: vec2u, y: vec2u) -> bool { return x.x < y.x || (x.x == y.x && x.y < y.y); }
// Signed: flipping the sign bit orders two's complement like unsigned.
fn lt_signed(x: vec2u, y: vec2u) -> bool { return lt64(x ^ vec2u(0x80000000u, 0u), y ^ vec2u(0x80000000u, 0u)); }
fn bit64(k: vec2u, b: u32) -> u32 {
  if (b >= 32u) { return (k.x >> (b - 32u)) & 1u; }
  return (k.y >> b) & 1u;
}
`;

// Array k of n entries packed four to a vec4u: uniform arrays have 16-byte elements.
const packed = (name, n) => /* wgsl */ `
fn ${name}(k: u32) -> u32 { return a.${name}[k >> 2u][k & 3u]; }
`;

// ---- The prefix sum (gpu_stages.h) and its look-back ------------------------------

// take_chunk and sum_before. `total(c)` sums chunk c's items, for the fallback.
const lookBack = /* wgsl */ `
const SCAN_THREADS = ${u(SCAN_THREADS)};
const PER_THREAD = ${u(SCAN_PER_THREAD)};
const CHUNK = ${u(SCAN_CHUNK)};
// A chunk's status word: what its value means in the top 2 bits (0: nothing
// published yet), the value in the other 30.
const LOCAL = 0x40000000u;  // value: sum of this chunk
const DONE = 0x80000000u;   // value: sum of chunks 0 to this one
const VALUE = LOCAL - 1u;

var<workgroup> chunk_shared: u32;
var<workgroup> sums: array<u32, ${2 * SCAN_THREADS}>;
var<workgroup> before_shared: u32;

// The chunk this workgroup scans, in the order workgroups start.
fn take_chunk(t: u32) -> u32 {
  if (t == 0u) { chunk_shared = atomicAdd(&scratch[a.scratch_base], 1u); }
  return workgroupUniformLoad(&chunk_shared);
}

fn sum_before(chunk: u32, sum: u32, t: u32) -> u32 {
  sums[t] = sum;
  workgroupBarrier();
  // Inclusive scan of the threads' sums (Hillis and Steele).
  var cur = 0u;
  for (var d = 1u; d < SCAN_THREADS; d *= 2u) {
    var v = sums[cur * SCAN_THREADS + t];
    if (t >= d) { v += sums[cur * SCAN_THREADS + t - d]; }
    sums[(1u - cur) * SCAN_THREADS + t] = v;
    workgroupBarrier();
    cur = 1u - cur;
  }

  // Look back for the sum of all earlier chunks. Publishing this chunk's own
  // sum first lets later chunks step over it instead of waiting.
  if (t == 0u) {
    let status = a.scratch_base + 1u;
    let chunk_sum = sums[cur * SCAN_THREADS + SCAN_THREADS - 1u];
    if (chunk > 0u) { atomicStore(&scratch[status + chunk], LOCAL | chunk_sum); }
    var before = 0u;
    var c = chunk;
    while (c > 0u) {
      var s = atomicLoad(&scratch[status + c - 1u]);
      for (var spin = 0u; s < LOCAL && spin < ${u(SPINS)}; spin++) { s = atomicLoad(&scratch[status + c - 1u]); }
      if (s < LOCAL) { s = LOCAL | total(c - 1u); }  // the fallback
      before += s & VALUE;
      if (s >= DONE) { break; }
      c--;
    }
    atomicStore(&scratch[status + chunk], DONE | (before + chunk_sum));
    before_shared = before;
  }
  let before = workgroupUniformLoad(&before_shared);
  var own = 0u;
  if (t > 0u) { own = sums[cur * SCAN_THREADS + t - 1u]; }
  return before + own;
}
`;

// offsets[i] = values[0] + ... + values[i - 1] for i <= n, in one launch:
// offsets[n] is the total, which must be below 2^30. The status words must be zeroed.
const exclusiveScan = () => /* wgsl */ `
struct Args { n: u32, scratch_base: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> values: array<u32>;
@group(0) @binding(2) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<atomic<u32>>;
fn total(c: u32) -> u32 {
  var s = 0u;
  for (var i = c * CHUNK; i < min((c + 1u) * CHUNK, a.n); i++) { s += values[i]; }
  return s;
}
${lookBack}
@compute @workgroup_size(${SCAN_THREADS})
fn main(@builtin(local_invocation_index) t: u32) {
  let chunk = take_chunk(t);
  let first = chunk * CHUNK + t * PER_THREAD;
  var sum = 0u;
  for (var i = first; i < first + PER_THREAD && i < a.n; i++) { sum += values[i]; }
  var offset = sum_before(chunk, sum, t);
  for (var i = first; i < first + PER_THREAD && i < a.n; i++) {
    offsets[i] = offset;
    offset += values[i];
    if (i == a.n - 1u) { offsets[a.n] = offset; }
  }
}
`;

// cudaMemset to 0 of n words.
const clear = () => /* wgsl */ `
struct Args { n: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;
${item}
${main(THREADS)}
  if (i < a.n) { data[i] = 0u; }
}
`;

// ---- Stage 1: preprocessing (gpu_stages.h) ------------------------------------------

// The four pixels of word w that are below n, each computed by pixel(i).
const perWord = (pixel) => /* wgsl */ `
  if (i * 4u >= a.n) { return; }
  var word = 0u;
  for (var j = 0u; j < 4u; j++) {
    let p = i * 4u + j;
    if (p < a.n) { word |= (${pixel}) << (j << 3u); }
  }`;

const toGray = (P) => /* wgsl */ `
struct Args { n: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
@group(0) @binding(2) var<storage, read_write> gray: array<u32>;
fn luma(p: u32) -> u32 {
  let px = rgb[p];
  let y = ${u(P.grayR)} * (px & 0xffu) + ${u(P.grayG)} * ((px >> 8u) & 0xffu) + ${u(P.grayB)} * ((px >> 16u) & 0xffu);
  return (y + ${u(1 << (P.grayShift - 1))}) >> ${u(P.grayShift)};
}
${item}
${main(THREADS)}
${perWord("luma(p)")}
  gray[i] = word;
}
`;

const downscale = (P) => /* wgsl */ `
struct Args { n: u32, width: u32, src_width: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
${bytes("src")}
const WEIGHTS = array<vec2u, ${P.pyramidOut}>(${Array.from({ length: P.pyramidOut }, (_, j) => `vec2u(${u(P.pyramidWeights[2 * j])}, ${u(P.pyramidWeights[2 * j + 1])})`).join(", ")});
fn shrunk(p: u32) -> u32 {
  let x = p % a.width;
  let y = p / a.width;
  let sx = x / ${u(P.pyramidOut)} * ${u(P.pyramidIn)} + x % ${u(P.pyramidOut)};
  let sy = y / ${u(P.pyramidOut)} * ${u(P.pyramidIn)} + y % ${u(P.pyramidOut)};
  let wx = WEIGHTS[x % ${u(P.pyramidOut)}];
  let wy = WEIGHTS[y % ${u(P.pyramidOut)}];
  let row0 = sy * a.src_width + sx;
  let row1 = row0 + a.src_width;
  let top = wx.x * src_at(row0) + wx.y * src_at(row0 + 1u);
  let bottom = wx.x * src_at(row1) + wx.y * src_at(row1 + 1u);
  return (wy.x * top + wy.y * bottom + ${u(1 << (P.pyramidShift - 1))}) >> ${u(P.pyramidShift)};
}
${item}
${main(THREADS)}
${perWord("shrunk(p)")}
  dst[i] = word;
}
`;

const blur = (P, vertical) => /* wgsl */ `
struct Args { n: u32, width: u32, height: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
${bytes("src")}
const KERNEL = array<u32, ${2 * P.blurRadius + 1}>(${P.blurKernel.map(u).join(", ")});
fn clamp_index(i: i32, size: u32) -> u32 { return u32(clamp(i, 0, i32(size) - 1)); }
fn blurred(p: u32) -> u32 {
  let x = p % a.width;
  var sum = 0u;
  for (var k = ${-P.blurRadius}; k <= ${P.blurRadius}; k++) {
    ${
      vertical
        ? `sum += KERNEL[k + ${P.blurRadius}] * src_at(clamp_index(i32(p / a.width) + k, a.height) * a.width + x);`
        : `sum += KERNEL[k + ${P.blurRadius}] * src_at(p - x + clamp_index(i32(x) + k, a.width));`
    }
  }
  return (sum + ${u(1 << (P.blurShift - 1))}) >> ${u(P.blurShift)};
}
${item}
${main(THREADS)}
${perWord("blurred(p)")}
  dst[i] = word;
}
`;

// ---- Stage 2: keypoint detection (gpu_stages.h) ------------------------------------

const image = (P) => /* wgsl */ `
${bytes("img")}
fn at(x: i32, y: i32) -> i32 { return i32(img_at(u32(y) * a.width + u32(x))); }
fn in_detection_area(x: i32, y: i32) -> bool {
  return x >= ${P.border} && y >= ${P.border} && x < i32(a.width) - ${P.border} && y < i32(a.height) - ${P.border};
}
`;

const fastCorners = (P) => /* wgsl */ `
struct Args { n: u32, width: u32, height: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> img: array<u32>;
@group(0) @binding(2) var<storage, read_write> is_corner: array<u32>;
${image(P)}
const CIRCLE = array<vec2i, 16>(${Array.from({ length: 16 }, (_, k) => `vec2i(${P.fastCircle[2 * k]}, ${P.fastCircle[2 * k + 1]})`).join(", ")});
// Whether kFastArc contiguous bits of the 16-bit circle are set, wrapping around.
fn has_arc(circle: u32) -> bool {
  let twice = circle | (circle << 16u);
  var run = twice;
  for (var k = 1u; k < ${u(P.fastArc)}; k++) { run &= twice >> k; }
  return (run & 0xffffu) != 0u;
}
${item}
${main(THREADS)}
  if (i >= a.n) { return; }
  let x = i32(i % a.width);
  let y = i32(i / a.width);
  is_corner[i] = 0u;
  if (!in_detection_area(x, y)) { return; }
  let center = at(x, y);
  var brighter = 0u;
  var darker = 0u;
  for (var k = 0u; k < 16u; k++) {
    let v = at(x + CIRCLE[k].x, y + CIRCLE[k].y);
    brighter |= u32(v > center + ${P.fastThreshold}) << k;
    darker |= u32(v < center - ${P.fastThreshold}) << k;
  }
  is_corner[i] = u32(has_arc(brighter) || has_arc(darker));
}
`;

// kNoScore = INT64_MIN.
const NO_SCORE = "vec2u(0x80000000u, 0u)";

const harrisScores = (P) => /* wgsl */ `
struct Args { n: u32, width: u32, height: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> img: array<u32>;
@group(0) @binding(2) var<storage, read> is_corner: array<u32>;
@group(0) @binding(3) var<storage, read_write> scores: array<vec2u>;
${image(P)}
${wide}
${item}
${main(THREADS)}
  if (i >= a.n) { return; }
  scores[i] = ${NO_SCORE};
  if (is_corner[i] == 0u) { return; }
  let x = i32(i % a.width);
  let y = i32(i / a.width);
  // a, b and |c| stay below 2^32: 49 products of at most 1020^2.
  var sa = 0u;
  var sb = 0u;
  var sc = 0i;
  for (var wy = y - ${P.harrisRadius}; wy <= y + ${P.harrisRadius}; wy++) {
    for (var wx = x - ${P.harrisRadius}; wx <= x + ${P.harrisRadius}; wx++) {
      // Sobel 3x3.
      let ix = (at(wx + 1, wy - 1) + 2 * at(wx + 1, wy) + at(wx + 1, wy + 1)) -
               (at(wx - 1, wy - 1) + 2 * at(wx - 1, wy) + at(wx - 1, wy + 1));
      let iy = (at(wx - 1, wy + 1) + 2 * at(wx, wy + 1) + at(wx + 1, wy + 1)) -
               (at(wx - 1, wy - 1) + 2 * at(wx, wy - 1) + at(wx + 1, wy - 1));
      sa += u32(ix * ix);
      sb += u32(iy * iy);
      sc += ix * iy;
    }
  }
  // kHarrisKInv * (a b - c^2) - (a + b)^2, in 64 bits; a b >= c^2.
  let cu = u32(abs(sc));
  let det = sub64(mul64(sa, sb), mul64(cu, cu));
  let low = mul64(det.y, ${u(P.harrisKInv)});
  let scaled = vec2u(det.x * ${u(P.harrisKInv)} + low.x, low.y);
  scores[i] = sub64(scaled, mul64(sa + sb, sa + sb));
}
`;

const localMaxima = (P) => /* wgsl */ `
struct Args { n: u32, width: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> scores: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> is_max: array<u32>;
${wide}
${item}
${main(THREADS)}
  if (i >= a.n) { return; }
  is_max[i] = 0u;
  let s = scores[i];
  if (!lt_signed(vec2u(0u), s)) { return; }  // also every pixel outside the detection area
  for (var dy = ${-P.nmsRadius}; dy <= ${P.nmsRadius}; dy++) {
    for (var dx = ${-P.nmsRadius}; dx <= ${P.nmsRadius}; dx++) {
      let neighbor = scores[u32(i32(i) + dy * i32(a.width) + dx)];
      let before = dy < 0 || (dy == 0 && dx < 0);
      let after = dy > 0 || (dy == 0 && dx > 0);
      if ((before && !lt_signed(neighbor, s)) || (after && lt_signed(s, neighbor))) { return; }
    }
  }
  is_max[i] = 1u;
}
`;

const gatherCandidates = () => /* wgsl */ `
struct Args { n: u32, capacity: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> is_max: array<u32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> scores: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> keys: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> indices: array<u32>;
@group(0) @binding(6) var<storage, read_write> pixels: array<u32>;
${item}
${main(THREADS)}
  if (i >= a.n || is_max[i] == 0u || offsets[i] >= a.capacity) { return; }
  let k = offsets[i];
  keys[k] = scores[i];
  indices[k] = k;
  pixels[k] = i;
}
`;

const sortBitFlags = () => /* wgsl */ `
struct Args { n: u32, bit: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> keys: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> flags: array<u32>;
${wide}
${item}
${main(THREADS)}
  if (i < a.n) { flags[i] = bit64(keys[i], a.bit); }
}
`;

const sortScatter = () => /* wgsl */ `
struct Args { n: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> keys: array<vec2u>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read> offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_keys: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> out_indices: array<u32>;
${item}
${main(THREADS)}
  if (i >= a.n) { return; }
  let ones_before = offsets[i];
  var to = offsets[a.n] + (i - ones_before);
  if (flags[i] != 0u) { to = ones_before; }
  out_keys[to] = keys[i];
  out_indices[to] = indices[i];
}
`;

// A Keypoint record: x, y, level, padding (0), score low, score high.
const writeKeypoint = (out) => /* wgsl */ `
fn put_keypoint(at: u32, x: u32, y: u32, level: u32, score: vec2u) {
  let o = at * ${u(KEYPOINT_WORDS)};
  ${out}[o] = x;
  ${out}[o + 1u] = y;
  ${out}[o + 2u] = level;
  ${out}[o + 3u] = 0u;
  ${out}[o + 4u] = score.y;
  ${out}[o + 5u] = score.x;
}
`;

const takeStrongest = () => /* wgsl */ `
struct Args { n: u32, width: u32, level: u32, first: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> keys: array<vec2u>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> pixels: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;
${writeKeypoint("out")}
${item}
${main(THREADS)}
  if (i >= a.n) { return; }
  let pixel = pixels[indices[i]];
  put_keypoint(a.first + i, pixel % a.width, pixel / a.width, a.level, keys[i]);
}
`;

// ---- Stage 3: description, and stage 4: matching (gpu_features.h) --------------------

// Every level's blurred image, in one buffer: (byte offset, width, height, 0).
const keypointImage = (P) => /* wgsl */ `
struct Args { n: u32, levels: array<vec4u, ${P.pyramidLevels}> }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> keypoints: array<u32>;
@group(0) @binding(2) var<storage, read> blurred: array<u32>;
@group(0) @binding(3) var<storage, read> tables: array<u32>;
${bytes("blurred")}
fn at(lv: vec4u, x: i32, y: i32) -> i32 { return i32(blurred_at(lv.x + u32(y) * lv.y + u32(x))); }
`;

const orientationBins = (P) => /* wgsl */ `
${keypointImage(P)}
@group(0) @binding(4) var<storage, read_write> bins: array<i32>;

// Whether direction (m10, m01) is at or past boundary k: the sign of the 64-bit
// cross product from[0] * m01 - from[1] * m10. With m = 4096 mh + ml it is
// 4096 P + Q, which has the sign of P + floor(Q / 4096).
fn past(k: u32, m10: i32, m01: i32) -> bool {
  let bx = bitcast<i32>(tables[k * 2u]);
  let by = bitcast<i32>(tables[k * 2u + 1u]);
  let p = bx * (m01 >> 12u) - by * (m10 >> 12u);
  let q = bx * (m01 & 4095) - by * (m10 & 4095);
  return p + (q >> 12u) >= 0;
}
${item}
${main(KEYPOINT_THREADS)}
  if (i >= a.n) { return; }
  let kx = bitcast<i32>(keypoints[i * ${u(KEYPOINT_WORDS)}]);
  let ky = bitcast<i32>(keypoints[i * ${u(KEYPOINT_WORDS)} + 1u]);
  let lv = a.levels[keypoints[i * ${u(KEYPOINT_WORDS)} + 2u]];
  var m10 = 0;
  var m01 = 0;
  for (var dy = ${-P.patchRadius}; dy <= ${P.patchRadius}; dy++) {
    for (var dx = ${-P.patchRadius}; dx <= ${P.patchRadius}; dx++) {
      if (dx * dx + dy * dy > ${P.patchRadius * P.patchRadius}) { continue; }
      let v = at(lv, kx + dx, ky + dy);
      m10 += dx * v;
      m01 += dy * v;
    }
  }
  bins[i] = 0;  // a flat patch has no direction
  for (var k = 0u; k < ${u(P.angleBins)}; k++) {
    if (past(k, m10, m01) && !past((k + 1u) % ${u(P.angleBins)}, m10, m01)) {
      bins[i] = i32(k);
      return;
    }
  }
}
`;

const describe = (P) => /* wgsl */ `
${keypointImage(P)}
@group(0) @binding(4) var<storage, read> bins: array<i32>;
@group(0) @binding(5) var<storage, read_write> descriptors: array<u32>;
${item}
${main(KEYPOINT_THREADS)}
  if (i >= a.n) { return; }
  let kx = bitcast<i32>(keypoints[i * ${u(KEYPOINT_WORDS)}]);
  let ky = bitcast<i32>(keypoints[i * ${u(KEYPOINT_WORDS)} + 1u]);
  let lv = a.levels[keypoints[i * ${u(KEYPOINT_WORDS)} + 2u]];
  let pattern = ${u(ORB_PATTERNS)} + u32(bins[i]) * ${u(P.descriptorBits)};
  for (var w = 0u; w < ${u(P.descriptorWords)}; w++) {
    var bits = 0u;
    for (var b = 0u; b < 32u; b++) {
      let t = bitcast<i32>(tables[pattern + w * 32u + b]);
      let first = at(lv, kx + extractBits(t, 0u, 8u), ky + extractBits(t, 8u, 8u));
      let second = at(lv, kx + extractBits(t, 16u, 8u), ky + extractBits(t, 24u, 8u));
      bits |= u32(first < second) << b;
    }
    descriptors[i * ${u(P.descriptorWords)} + w] = bits;
  }
}
`;

const nearestNeighbors = (P) => /* wgsl */ `
struct Args { n: u32, to_len: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> queries: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> nearest: array<u32>;
${item}
${main(KEYPOINT_THREADS)}
  if (i >= a.n) { return; }
  var query: array<u32, ${P.descriptorWords}>;
  for (var w = 0u; w < ${u(P.descriptorWords)}; w++) { query[w] = queries[i * ${u(P.descriptorWords)} + w]; }
  var index = 0xffffffffu;
  var best = 0xffffffffu;
  var second = 0xffffffffu;
  for (var j = 0u; j < a.to_len; j++) {
    var d = 0u;
    for (var w = 0u; w < ${u(P.descriptorWords)}; w++) { d += countOneBits(query[w] ^ targets[j * ${u(P.descriptorWords)} + w]); }
    if (d < best) {
      second = best;
      best = d;
      index = j;
    } else if (d < second) {
      second = d;
    }
  }
  nearest[i * 3u] = index;
  nearest[i * 3u + 1u] = best;
  nearest[i * 3u + 2u] = second;
}
`;

const matchFlags = (P) => /* wgsl */ `
struct Args { n: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> forward: array<u32>;
@group(0) @binding(2) var<storage, read> backward: array<u32>;
@group(0) @binding(3) var<storage, read_write> is_match: array<u32>;
${wide}
${item}
${main(KEYPOINT_THREADS)}
  if (i >= a.n) { return; }
  let index = forward[i * 3u];
  let best = forward[i * 3u + 1u];
  let unambiguous = lt64(mul64(best, ${u(P.ratioDen)}), mul64(forward[i * 3u + 2u], ${u(P.ratioNum)}));
  is_match[i] = u32(best <= ${u(P.maxMatchDistance)} && unambiguous && backward[index * 3u] == i);
}
`;

const gatherMatches = () => /* wgsl */ `
struct Args { n: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> forward: array<u32>;
@group(0) @binding(2) var<storage, read> is_match: array<u32>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> matches: array<u32>;
${item}
${main(KEYPOINT_THREADS)}
  if (i >= a.n || is_match[i] == 0u) { return; }
  let o = offsets[i] * 3u;
  matches[o] = i;
  matches[o + 1u] = forward[i * 3u];
  matches[o + 2u] = forward[i * 3u + 1u];
}
`;

// ---- Stage 2 of V4: one sort for every level of both images (v4.cu) ---------------------

const segments = (P) => 2 * P.pyramidLevels; // kSegments
const segmentBits = (P) => Math.ceil(Math.log2(segments(P))); // bit_width(kSegments - 1)
const segmentWords = (P) => Math.ceil((segments(P) + 1) / 4);

// Segments::find over array `name`.
const find = (name) => /* wgsl */ `
fn find_${name}(i: u32) -> u32 {
  var s = 0u;
  while (i >= ${name}(s + 1u)) { s++; }
  return s;
}
`;

// stats: per segment, found, then every kept score OR'd (high, low), then 0.
const gatherSegment = () => /* wgsl */ `
struct Args { n: u32, capacity: u32, base: u32, segment: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> is_max: array<u32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> scores: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> out_scores: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> out_pixels: array<u32>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;
${item}
${main(THREADS)}
  if (i >= a.n) { return; }
  if (i == a.n - 1u) { atomicStore(&stats[a.segment * 4u], offsets[a.n]); }
  if (is_max[i] == 0u || offsets[i] >= a.capacity) { return; }
  let k = a.base + offsets[i];
  let s = scores[i];
  out_scores[k] = s;
  out_pixels[k] = i;
  atomicOr(&stats[a.segment * 4u + 1u], s.x);
  atomicOr(&stats[a.segment * 4u + 2u], s.y);
}
`;

const sortPack = (P) => /* wgsl */ `
const SEGMENTS = ${u(segments(P))};
const KEY_BITS = 64u;
struct Args { n: u32, score_bits: u32, packed: array<vec4u, ${segmentWords(P)}>, slots: array<vec4u, ${segmentWords(P)}> }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> scores: array<vec2u>;
@group(0) @binding(2) var<storage, read> pixels: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> values: array<u32>;
@group(0) @binding(5) var<storage, read_write> ones: array<atomic<u32>>;
${packed("packed")}
${packed("slots")}
${find("packed")}
${wide}
var<workgroup> block_ones: array<atomic<u32>, 64>;
${item}
@compute @workgroup_size(${THREADS})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u,
        @builtin(local_invocation_index) t: u32) {
  if (t < KEY_BITS) { atomicStore(&block_ones[t], 0u); }
  workgroupBarrier();
  let i = item(gid, groups, ${u(THREADS)});
  if (i < a.n) {
    let s = find_packed(i);
    let src = slots(s) + (i - packed(s));
    // The segment above the score, counted down because larger keys go first.
    let segment = SEGMENTS - 1u - s;
    var key = scores[src];
    if (a.score_bits >= 32u) {
      key.x |= segment << (a.score_bits - 32u);
    } else {
      key.y |= segment << a.score_bits;
      key.x |= segment >> (32u - a.score_bits);
    }
    keys[i] = key;
    values[i] = pixels[src];
    for (var bit = 0u; bit < a.score_bits + ${u(segmentBits(P))}; bit++) {
      if (bit64(key, bit) != 0u) { atomicAdd(&block_ones[bit], 1u); }
    }
  }
  workgroupBarrier();
  if (t < KEY_BITS) {
    let count = atomicLoad(&block_ones[t]);
    if (count > 0u) { atomicAdd(&ones[t], count); }
  }
}
`;

// One pass of the sort in one launch: keys with the bit set go first, in order,
// then the others, in order.
const sortPass = () => /* wgsl */ `
struct Args { n: u32, scratch_base: u32, bit: u32 }
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> keys: array<vec2u>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read> ones: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_keys: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> out_values: array<u32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<atomic<u32>>;
${wide}
fn total(c: u32) -> u32 {
  var s = 0u;
  for (var i = c * CHUNK; i < min((c + 1u) * CHUNK, a.n); i++) { s += bit64(keys[i], a.bit); }
  return s;
}
${lookBack}
@compute @workgroup_size(${SCAN_THREADS})
fn main(@builtin(local_invocation_index) t: u32) {
  let chunk = take_chunk(t);
  let first = chunk * CHUNK + t * PER_THREAD;
  var sum = 0u;
  for (var i = first; i < first + PER_THREAD && i < a.n; i++) { sum += bit64(keys[i], a.bit); }
  var ones_before = sum_before(chunk, sum, t);
  for (var i = first; i < first + PER_THREAD && i < a.n; i++) {
    let key = keys[i];
    let is_one = bit64(key, a.bit);
    var to = ones[a.bit] + (i - ones_before);
    if (is_one != 0u) { to = ones_before; }
    out_keys[to] = key;
    out_values[to] = values[i];
    ones_before += is_one;
  }
}
`;

const takeStrongestBoth = (P) => /* wgsl */ `
const LEVELS = ${u(P.pyramidLevels)};
struct Args {
  n: u32,
  score_bits: u32,
  kept: array<vec4u, ${segmentWords(P)}>,
  sorted: array<vec4u, ${segmentWords(P)}>,
  width: array<vec4u, ${segments(P) / 4}>,
}
@group(0) @binding(0) var<uniform> a: Args;
@group(0) @binding(1) var<storage, read> keys: array<vec2u>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_a: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_b: array<u32>;
${packed("kept")}
${packed("sorted")}
${packed("width")}
${find("kept")}
${writeKeypoint("out_a").replace("put_keypoint", "put_a")}
${writeKeypoint("out_b").replace("put_keypoint", "put_b")}
${item}
${main(KEYPOINT_THREADS)}
  if (i >= a.n) { return; }
  let s = find_kept(i);
  let src = sorted(s) + (i - kept(s));
  let pixel = values[src];
  let w = width(s);
  // The score: the key without its segment bits.
  var score = keys[src];
  if (a.score_bits >= 32u) {
    score.x &= (1u << (a.score_bits - 32u)) - 1u;
  } else {
    score = vec2u(0u, score.y & ((1u << a.score_bits) - 1u));
  }
  if (s < LEVELS) {
    put_a(i, pixel % w, pixel / w, s, score);
  } else {
    put_b(i - kept(LEVELS), pixel % w, pixel / w, s - LEVELS, score);
  }
}
`;

/**
 * Every kernel's source for the parameters P, by the name of its CUDA kernel,
 * and its threads per workgroup.
 */
export function kernelSources(P) {
  return {
    clear: [clear(), THREADS],
    exclusive_scan: [exclusiveScan(), SCAN_THREADS],
    to_gray: [toGray(P), THREADS],
    downscale: [downscale(P), THREADS],
    blur_horizontal: [blur(P, false), THREADS],
    blur_vertical: [blur(P, true), THREADS],
    fast_corners: [fastCorners(P), THREADS],
    harris_scores: [harrisScores(P), THREADS],
    local_maxima: [localMaxima(P), THREADS],
    gather_candidates: [gatherCandidates(), THREADS],
    sort_bit_flags: [sortBitFlags(), THREADS],
    sort_scatter: [sortScatter(), THREADS],
    take_strongest: [takeStrongest(), THREADS],
    orientation_bins: [orientationBins(P), KEYPOINT_THREADS],
    describe: [describe(P), KEYPOINT_THREADS],
    nearest_neighbors: [nearestNeighbors(P), KEYPOINT_THREADS],
    match_flags: [matchFlags(P), KEYPOINT_THREADS],
    gather_matches: [gatherMatches(), KEYPOINT_THREADS],
    gather_segment: [gatherSegment(), THREADS],
    sort_pack: [sortPack(P), THREADS],
    sort_pass: [sortPass(), SCAN_THREADS],
    take_strongest_both: [takeStrongestBoth(P), KEYPOINT_THREADS],
  };
}

export const SEGMENTS = segments;
export const SEGMENT_BITS = segmentBits;
