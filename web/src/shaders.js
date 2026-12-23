// Panorama stitcher, web version.
// V5's WebGPU compute shaders, stages 1 to 5 in WGSL, and the warping shader
// every GPU version uses (stage 6b).
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - The methods and their references are V0's (src/v0.cpp, src/cpu_stages.h, src/geometry.h).
//   - W3C. WebGPU Shading Language, https://www.w3.org/TR/WGSL/ (atomics, workgroup memory,
//     uniformity, integer and floating-point evaluation).
//   - T. Alabi, J. Blanchard, B. Gordon, R. Steinbach. Fast k-selection algorithms for graphics
//     processing units. ACM JEA 17, 2012. (radix select: keep only the bucket that holds the
//     k-th key, digit by digit)
//   - Y. Zhang et al. Parallel top-k algorithms on GPU: a comprehensive study and new methods
//     (AIR Top-K). SC 2023. (one histogram pass fused into the producer, then radix passes on
//     what remains)
//   - D. Lemire. Fast random integer generation in an interval. ACM TOMACS 29(1), 2019.

// What V5 does differently from V0 (same results, byte for byte) and from the
// CUDA versions:
//
// - Detection is one dispatch for every level of both images. A workgroup
//   takes a 16x16 tile of a level's interior and loads a 32x32 block of pixels
//   into workgroup memory once; FAST, the Sobel gradients, Harris (on FAST
//   corners only) and the 9x9 non-maximum suppression all read it there. No
//   score or index map is written to memory.
// - Survivors go to their level's region of the candidate list, whose size is
//   exact: two survivors are more than kNmsRadius apart, so a 5x5 block of a
//   level's interior holds at most one. Nothing overflows and nothing is run
//   twice. The first histogram of the selection below is counted here too.
// - Selection (V0's append_strongest with the carried budget) is a radix
//   select per level on a 96-bit key ordered like V0's (score desc, y asc, x
//   asc), then a rank sort of the k kept. Nothing goes back to the CPU.
// - The blurred pyramid is never made. Description blurs the 31x31 patch it
//   reads, in workgroup memory, with V0's separable kernel and rounding;
//   keypoints are kBorder from the edge, so no clamping is needed.
// - The nearest-neighbor search reads the other image's descriptors in tiles of
//   workgroup memory; the match tests and the correspondences run on the GPU,
//   in V0's order (a workgroup prefix sum).
// - RANSAC's 2000 hypotheses are drawn, fitted and scored on the GPU: one
//   thread fits a hypothesis, one workgroup counts its inliers, an atomic max
//   keeps the most inliers and the earliest on a tie. Only the refit of the
//   best one runs on the CPU (WebAssembly, V0's finish_ransac): it is a long
//   sequential sum, which a parallel sum would round differently.
// - WGSL has no 8-bit or 64-bit integers. A grayscale image is packed four
//   pixels to a 32-bit word; Harris scores are two 32-bit halves, with the
//   64-bit products built from 16-bit pieces: the same integers as V0.
// - WGSL's floating point is looser than V0's (see the warping shader below):
//   every rounding V0 does goes through k(), division through div() and square
//   root through csqrt(), which round exactly as IEEE 754 does.
//
// Every parameter comes from common.h through the WebAssembly module: P is
// Stitch.params.

export const PIXEL_GROUP = 256; // threads per workgroup, one item per thread
// Workgroups in one row of a two-dimensional dispatch (a dimension holds at most 65535).
export const INDIRECT_ROW = 32768;
export const TABLE_PATTERNS = 64; // word offset of the BRIEF patterns in the tables buffer

// Layout of V5's buffers, shared with pipeline.js.
export const V5 = {
  TILE: 16, // detection output tile side
  KEYPOINT_WORDS: 6, // a Keypoint record: x, y, level, padding, score low, score high
  RECORD_WORDS: 3, // a candidate: raster index on its level, score high, score low
  HYPOTHESIS_WORDS: 11, // valid, 9 floats, inliers
  STREAM: 32768, // RANSAC random numbers uploaded (n = 4 needs 16792 for kRansacSeed)
  STATE_WORDS: 32,
  DIGIT0_BINS: 4096, // the first radix digit: 12 bits
  DESCRIBE_GROUP: 64,
  NEAREST_GROUP: 64,
  HYPOTHESIS_GROUP: 64,
  // Words of the result buffer's header (P.resultHeader): number of
  // correspondences, best inliers, best index, flags, the best hypothesis's 9
  // floats, keypoints of A and of B.
  R_COUNT: 0,
  R_INLIERS: 1,
  R_BEST: 2,
  R_FLAGS: 3,
  R_H: 4,
  R_KEYPOINTS: 13,
};

const u = (v) => `${v}u`;
// A float literal for the exact value of the float32 with these bits.
const f32 = (bits) => {
  const v = new Float32Array(new Uint32Array([bits]).buffer)[0];
  const s = String(v);
  return /[.e]/.test(s) ? s : `${s}.0`;
};

// The bits of the float32 x * x, for the float32 with bits b.
const squareBits = (b) => {
  const v = new Float32Array(new Uint32Array([b]).buffer)[0];
  return new Uint32Array(new Float32Array([Math.fround(v * v)]).buffer)[0];
};

function check(P) {
  // The fused detection's tile layout and the description's patch assume these.
  const fastReach = 3;
  const reach = Math.max(P.harrisRadius + 1, fastReach);
  const halo = P.nmsRadius + reach;
  const side = V5.TILE + 2 * halo;
  const ok =
    P.border >= halo &&
    (P.border - halo) % 4 === 0 &&
    P.border % 32 === 0 &&
    32 % V5.TILE === 0 &&
    side % 4 === 0 &&
    (side * side) / 4 <= PIXEL_GROUP &&
    P.descriptorBits === V5.DESCRIBE_GROUP * 4 &&
    P.descriptorWords === 8 &&
    P.maxKeypoints <= 8 * PIXEL_GROUP &&
    P.ransacIterations <= 0xffff &&
    P.patchRadius + P.blurRadius < P.border &&
    P.scoreBits <= 56;
  if (!ok) throw new Error("V5's shaders don't support these parameters");
  return { reach, halo, side };
}

const common = (P) => /* wgsl */ `
const LEVELS = ${u(P.pyramidLevels)};
const SEGMENTS = ${u(2 * P.pyramidLevels)};
const MAXK = ${u(P.maxKeypoints)};
const BORDER = ${u(P.border)};
const HEADER = ${u(P.resultHeader)};
// The state buffer: candidates found per segment, then keypoints kept per
// image, then the best hypothesis (inliers << 16 | 0xffff - index).
const ST_KEYPOINTS = SEGMENTS;
const ST_BEST = SEGMENTS + 2u;
const ST_TILES = SEGMENTS + 3u;  // detection tiles with a FAST corner

// One pyramid level of one image, a segment: A's levels, then B's.
struct Seg {
  off: u32,      // first word in the packed grayscale buffer
  stride: u32,   // words per row: ceil(w / 4)
  w: u32,
  h: u32,
  cand: u32,     // first record of its region of the candidate list
  cap: u32,      // records the region holds
  tile0: u32,    // its first detection tile
  tiles_x: u32,  // detection tiles per row
  mask: u32,     // first word of its FAST mask: a bit per pixel, rows of mw words
  mw: u32,       // mask words per row: ceil(w / 32)
  fast0: u32,    // its first FAST thread
  fast_w: u32,   // FAST threads per interior row
}

struct Frame {
  seg: array<Seg, ${2 * P.pyramidLevels}>,
  tiles: u32,    // detection tiles of both images
  words_a: u32,  // words of A's level 0
  words0: u32,   // words of A's and B's level 0
  inf: f32,      // +infinity, see k()
  fasts: u32,    // FAST threads of both images
}

// The item this thread works on. Dispatches are two-dimensional because one
// dimension can't hold enough workgroups for a 4K pyramid.
fn item(gid: vec3u, groups: vec3u, group_size: u32) -> u32 {
  return gid.y * (groups.x * group_size) + gid.x;
}
`;

// 64-bit unsigned integers as (high, low).
const wide = /* wgsl */ `
fn mul64(a: u32, b: u32) -> vec2u {
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0;
  let mid = a0 * b1 + (p00 >> 16u);
  let mid2 = a1 * b0 + (mid & 0xffffu);
  return vec2u(a1 * b1 + (mid >> 16u) + (mid2 >> 16u), (mid2 << 16u) | (p00 & 0xffffu));
}
fn add64(x: vec2u, y: vec2u) -> vec2u {
  let low = x.y + y.y;
  return vec2u(x.x + y.x + u32(low < x.y), low);
}
fn sub64(x: vec2u, y: vec2u) -> vec2u {
  return vec2u(x.x - y.x - u32(x.y < y.y), x.y - y.y);
}
fn gt64(x: vec2u, y: vec2u) -> bool { return x.x > y.x || (x.x == y.x && x.y > y.y); }
fn ge64(x: vec2u, y: vec2u) -> bool { return x.x > y.x || (x.x == y.x && x.y >= y.y); }
fn shl64(v: vec2u, n: u32) -> vec2u {
  if (n == 0u) { return v; }
  if (n >= 32u) { return vec2u(v.y << (n - 32u), 0u); }
  return vec2u((v.x << n) | (v.y >> (32u - n)), v.y << n);
}
fn shr64(v: vec2u, n: u32) -> vec2u {
  if (n == 0u) { return v; }
  if (n >= 32u) { return vec2u(0u, v.x >> (n - 32u)); }
  return vec2u(v.x >> n, (v.y >> n) | (v.x << (32u - n)));
}
`;

// The selection's sort key: three words compared from the first, larger is
// stronger, in V0's order (score desc, y asc, x asc). A score s (0 < s <
// 2^kScoreBits <= 2^56) becomes its bit length L (6 bits) and the 55 bits below
// its leading 1, which order like s but spread scores over the first digit;
// then the complemented raster index, so the earlier pixel wins a tie; then 3
// zero bits. The key holds the whole record, so it decodes back to one.
const keys = /* wgsl */ `
fn score_key(s: vec2u, raster: u32) -> vec3u {
  var len = 32u - countLeadingZeros(s.y);
  var m = s;
  if (s.x != 0u) {
    len = 64u - countLeadingZeros(s.x);
    m.x ^= 1u << (len - 33u);
  } else {
    m.y ^= 1u << (len - 1u);
  }
  m = shl64(m, 56u - len);  // its top bit is now bit 54
  let r = ~raster;
  return vec3u((len << 26u) | (m.x << 3u) | (m.y >> 29u), ((m.y & 0x1fffffffu) << 3u) | (r >> 29u), r << 3u);
}
fn key_score(key: vec3u) -> vec2u {
  let len = key.x >> 26u;
  var s = shr64(vec2u((key.x & 0x3ffffffu) >> 3u, ((key.x & 7u) << 29u) | (key.y >> 3u)), 56u - len);
  if (len > 32u) { s.x |= 1u << (len - 33u); } else { s.y |= 1u << (len - 1u); }
  return s;
}
fn key_raster(key: vec3u) -> u32 { return ~(((key.y & 7u) << 29u) | (key.z >> 3u)); }
`;

// Workgroup prefix sum over 256 threads, in workgroup memory \`sums\`.
const scan256 = /* wgsl */ `
var<workgroup> sums: array<u32, 256>;
// Inclusive prefix sum of v over the workgroup's 256 threads, in thread order.
fn scan256(t: u32, v: u32) -> u32 {
  sums[t] = v;
  workgroupBarrier();
  for (var o = 1u; o < 256u; o <<= 1u) {
    var add = 0u;
    if (t >= o) { add = sums[t - o]; }
    workgroupBarrier();
    sums[t] += add;
    workgroupBarrier();
  }
  let out = sums[t];
  workgroupBarrier();
  return out;
}
`;

// ---- Stage 1: preprocessing ---------------------------------------------------

// One thread per word of level 0 of A, then of B: four pixels of grayscale.
const gray = (P) => /* wgsl */ `
${common(P)}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> rgba_a: array<u32>;
@group(0) @binding(2) var<storage, read> rgba_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> gray: array<u32>;
@compute @workgroup_size(${PIXEL_GROUP})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = item(gid, groups, ${u(PIXEL_GROUP)});
  if (i >= fr.words0) { return; }
  let b = i >= fr.words_a;
  var s = fr.seg[0];
  var local = i;
  if (b) {
    s = fr.seg[LEVELS];
    local = i - fr.words_a;
  }
  let y = local / s.stride;
  let x0 = (local % s.stride) * 4u;
  var word = 0u;
  for (var j = 0u; j < 4u; j++) {
    let x = x0 + j;
    if (x < s.w) {
      var p = 0u;
      if (b) { p = rgba_b[y * s.w + x]; } else { p = rgba_a[y * s.w + x]; }
      let luma = ${u(P.grayR)} * (p & 0xffu) + ${u(P.grayG)} * ((p >> 8u) & 0xffu) + ${u(P.grayB)} * ((p >> 16u) & 0xffu);
      word |= ((luma + ${u(1 << (P.grayShift - 1))}) >> ${u(P.grayShift)}) << (j << 3u);
    }
  }
  gray[s.off + local] = word;
}
`;

// One thread per word of level job.level of A, then of B, from the level
// above it.
const downscale = (P) => /* wgsl */ `
${common(P)}
struct Job { level: u32 }
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<uniform> job: Job;
@group(0) @binding(2) var<storage, read_write> g: array<u32>;
fn px(s: Seg, x: u32, y: u32) -> u32 {
  return (g[s.off + y * s.stride + (x >> 2u)] >> ((x & 3u) << 3u)) & 0xffu;
}
const WEIGHTS = array<vec2u, ${P.pyramidOut}>(${Array.from({ length: P.pyramidOut }, (_, j) => `vec2u(${u(P.pyramidWeights[j * 2])}, ${u(P.pyramidWeights[j * 2 + 1])})`).join(", ")});
@compute @workgroup_size(${PIXEL_GROUP})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = item(gid, groups, ${u(PIXEL_GROUP)});
  let da = fr.seg[job.level];
  let words_a = da.stride * da.h;
  let db = fr.seg[LEVELS + job.level];
  if (i >= words_a + db.stride * db.h) { return; }
  var d = da;
  var s = fr.seg[job.level - 1u];
  var local = i;
  if (i >= words_a) {
    d = db;
    s = fr.seg[LEVELS + job.level - 1u];
    local = i - words_a;
  }
  let y = local / d.stride;
  let x0 = (local % d.stride) * 4u;
  let sy = y / ${u(P.pyramidOut)} * ${u(P.pyramidIn)} + y % ${u(P.pyramidOut)};
  let wy = WEIGHTS[y % ${u(P.pyramidOut)}];
  var word = 0u;
  for (var j = 0u; j < 4u; j++) {
    let x = x0 + j;
    if (x < d.w) {
      let sx = x / ${u(P.pyramidOut)} * ${u(P.pyramidIn)} + x % ${u(P.pyramidOut)};
      let wx = WEIGHTS[x % ${u(P.pyramidOut)}];
      let top = wx.x * px(s, sx, sy) + wx.y * px(s, sx + 1u, sy);
      let bottom = wx.x * px(s, sx, sy + 1u) + wx.y * px(s, sx + 1u, sy + 1u);
      word |= ((wy.x * top + wy.y * bottom + ${u(1 << (P.pyramidShift - 1))}) >> ${u(P.pyramidShift)}) << (j << 3u);
    }
  }
  g[d.off + local] = word;
}
`;

// ---- Stage 2: keypoint detection ------------------------------------------------

// Whether a 16-bit circle mask has an arc of n contiguous bits, wrapping
// around: runs doubled up to the largest power of two, then the rest.
const arcTest = (n) => {
  const lines = ["let t = m | (m << 16u);", "let r1 = t;"];
  let have = 1;
  while (have * 2 <= n) {
    lines.push(`let r${have * 2} = r${have} & (r${have} >> ${have}u);`);
    have *= 2;
  }
  let run = `r${have}`;
  let at = have;
  for (let bit = have / 2; bit >= 1; bit /= 2) {
    if (at + bit <= n) {
      run = `(${run} & (r${bit} >> ${at}u))`;
      at += bit;
    }
  }
  return `fn has_arc(m: u32) -> bool {
  ${lines.join("\n  ")}
  return (${run} & 0xffffu) != 0u;
}`;
};

// One thread per 32 pixels of an interior row: V0's FAST test on each, a bit
// of the mask. The 7 rows the circle reaches are read a word at a time; the
// 4 pixels of word j see words j - 1, j and j + 1 of each row.
const fast = (P) => {
  const circle = Array.from({ length: 16 }, (_, k) => [P.fastCircle[2 * k], P.fastCircle[2 * k + 1]]);
  const reach = Math.max(...circle.map(([x, y]) => Math.max(Math.abs(x), Math.abs(y))));
  if (reach > 4) throw new Error("FAST's circle must lie within a word of the pixel");
  const rows = Array.from({ length: 2 * reach + 1 }, (_, r) => r);
  const pixel = (q) => {
    const tests = circle
      .map(([dx, dy], k) => {
        const at = 4 + q + dx;
        const word = ["p", "c", "n"][at >> 2];
        return `{ let v = i32((${word}${dy + reach} >> ${(at & 3) * 8}u) & 0xffu); b |= u32(v > hi) << ${k}u; d |= u32(v < lo) << ${k}u; }`;
      })
      .join("\n      ");
    return `{
      let center = i32((c${reach} >> ${q * 8}u) & 0xffu);
      let hi = center + THRESHOLD;
      let lo = center - THRESHOLD;
      var b = 0u;
      var d = 0u;
      ${tests}
      bits |= u32(has_arc(b) || has_arc(d)) << (j * 4u + ${q}u);
    }`;
  };
  return /* wgsl */ `
${common(P)}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> gray: array<u32>;
@group(0) @binding(2) var<storage, read_write> mask: array<u32>;
@group(0) @binding(3) var<storage, read_write> claimed: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tiles: array<u32>;
@group(0) @binding(5) var<storage, read_write> state: array<atomic<u32>>;

const THRESHOLD = ${P.fastThreshold};
const TILE = ${u(V5.TILE)};
${arcTest(P.fastArc)}

@compute @workgroup_size(${PIXEL_GROUP})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = item(gid, groups, ${u(PIXEL_GROUP)});
  if (i >= fr.fasts) { return; }
  var s = 0u;
  for (var k = 1u; k < SEGMENTS; k++) {
    if (fr.seg[k].fast0 <= i) { s = k; }
  }
  let sg = fr.seg[s];
  let local = i - sg.fast0;
  let y = BORDER + local / sg.fast_w;
  let m = BORDER / 32u + local % sg.fast_w;
  let last = sg.stride - 1u;
  ${rows.map((r) => `let row${r} = sg.off + (y + ${r}u - ${reach}u) * sg.stride;`).join("\n  ")}
  ${rows.map((r) => `var p${r} = gray[row${r} + min(m * 8u - 1u, last)];`).join("\n  ")}
  ${rows.map((r) => `var c${r} = gray[row${r} + min(m * 8u, last)];`).join("\n  ")}
  var bits = 0u;
  for (var j = 0u; j < 8u; j++) {
    let at = min(m * 8u + j + 1u, last);
    ${rows.map((r) => `let n${r} = gray[row${r} + at];`).join("\n    ")}
    ${[0, 1, 2, 3].map(pixel).join("\n    ")}
    ${rows.map((r) => `p${r} = c${r}; c${r} = n${r};`).join("\n    ")}
  }
  // Only the interior's pixels.
  let x0 = i32(m * 32u);
  let from_bit = clamp(i32(BORDER) - x0, 0, 32);
  let to_bit = clamp(i32(sg.w - BORDER) - x0, 0, 32);
  let keep = select(0u, (0xffffffffu >> u32(32 - to_bit)) & (0xffffffffu << u32(from_bit)), to_bit > from_bit);
  bits &= keep;
  mask[sg.mask + y * sg.mw + m] = bits;
  // The first corner of a tile puts the tile on detection's list.
  let first = sg.tile0 + (y - BORDER) / TILE * sg.tiles_x + (m * 32u - BORDER) / TILE;
  for (var h = 0u; h < ${u(32 / V5.TILE)}; h++) {
    if (((bits >> (h * TILE)) & ${u(2 ** V5.TILE - 1)}) != 0u && atomicLoad(&claimed[first + h]) == 0u && atomicOr(&claimed[first + h], 1u) == 0u) {
      tiles[atomicAdd(&state[ST_TILES], 1u)] = first + h;
    }
  }
}
`;
};

// One thread: detection's workgroup counts, a tile each.
const tileArgs = (P) => /* wgsl */ `
${common(P)}
@group(0) @binding(0) var<storage, read> state: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1)
fn main() {
  let n = state[ST_TILES];
  args[0] = min(n, ${u(INDIRECT_ROW)});
  args[1] = (n + ${u(INDIRECT_ROW - 1)}) / ${u(INDIRECT_ROW)};
  args[2] = 1u;
}
`;

// One workgroup per 16x16 tile of a level's interior (kBorder from every
// edge) that has a FAST corner, from FAST's list. Region coordinates: the
// block of SIDE x SIDE pixels loaded, from the tile's origin minus HALO.
// Scores are computed for the tile and the NMS ring around it, the score
// grid; FAST's mask says which of its cells are corners.
//
// WGSL zeroes a workgroup's memory before it starts, which costs more than
// the work of many tiles: little of it is used. The pixels, the Sobel
// gradients, the corners and the tile's scored cells as lists of 16-bit cell
// numbers, and one 32-bit key per cell. The key of a cell is the first word
// of its score's sort key (score_key), 0 for no score: it orders like the
// score, but two scores can share it. When a neighbor's key equals a cell's,
// both scores are computed again exactly.
const detect = (P) => {
  const { reach, halo, side } = check(P);
  const nms = P.nmsRadius;
  const ss = side - 2 * reach; // score grid
  const gs = side - 2; // gradient grid: region pixels 1 .. side - 2
  const win = 2 * P.harrisRadius + 1;
  const gOff = reach - P.harrisRadius - 1; // a score's window in gradient grid coordinates
  const rowWords = side / 4;
  const window = 2 * nms + 1;
  const ring = halo - reach; // score grid cells before the tile
  if (window * window > 96 || ss * ss > 65536 || ss > 32) throw new Error("detect's layout doesn't fit these parameters");
  return /* wgsl */ `
${common(P)}
${wide}
${keys}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> gray: array<u32>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read> tiles: array<u32>;
@group(0) @binding(4) var<storage, read_write> cand: array<u32>;
@group(0) @binding(5) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> hist: array<atomic<u32>>;

const TILE = ${u(V5.TILE)};
const HALO = ${u(halo)};
const REACH = ${u(reach)};
const RING = ${u(ring)};
const ROW = ${u(rowWords)};     // words in a row of the block
const SS = ${u(ss)};            // score grid side: region pixels REACH ..
const GS = ${u(gs)};            // gradient grid side: region pixels 1 ..
const SOBEL_RUN = 4u;
const SOBEL_RUNS = ${u(Math.ceil(gs / 4))};
const NMS = ${nms};
const WINDOW = ${u(window)};    // NMS window side

var<workgroup> pix: array<u32, ${(side * side) / 4}>;
var<workgroup> grad: array<u32, ${gs * gs}>;  // Sobel (x, y) as two 16-bit halves
var<workgroup> corner: array<atomic<u32>, ${Math.ceil((ss * ss) / 2)}>;
var<workgroup> mine: array<atomic<u32>, ${(V5.TILE * V5.TILE) / 2}>;
var<workgroup> key: array<u32, ${ss * ss}>;
var<workgroup> the_tile: u32;
var<workgroup> n_corner: atomic<u32>;
var<workgroup> n_mine: atomic<u32>;

fn item16(word: u32, j: u32) -> u32 { return (word >> ((j & 1u) << 4u)) & 0xffffu; }

fn rp(x: u32, y: u32) -> i32 {
  return i32((pix[y * ROW + (x >> 2u)] >> ((x & 3u) << 3u)) & 0xffu);
}

// V0's harris_score at score grid cell e from the gradients:
// kHarrisKInv * (a b - c^2) - (a + b)^2 in 64 bits; 0 when not positive (V0
// never keeps those, and 0 never wins a comparison).
fn cell_harris(e: u32) -> vec2u {
  let gx = e % SS + ${u(gOff)};
  let gy = e / SS + ${u(gOff)};
  var a = 0u;
  var b = 0u;
  var c = 0i;
  for (var wy = 0u; wy < ${u(win)}; wy++) {
    for (var wx = 0u; wx < ${u(win)}; wx++) {
      let g = grad[(gy + wy) * GS + gx + wx];
      let ix = bitcast<i32>(g << 16u) >> 16u;
      let iy = bitcast<i32>(g) >> 16u;
      a += u32(ix * ix);
      b += u32(iy * iy);
      c += ix * iy;
    }
  }
  // a b >= c^2 (Cauchy-Schwarz).
  let cu = u32(abs(c));
  let det = sub64(mul64(a, b), mul64(cu, cu));
  let low = mul64(det.y, ${u(P.harrisKInv)});
  let scaled = vec2u(det.x * ${u(P.harrisKInv)} + low.x, low.y);
  let trace2 = mul64(a + b, a + b);
  if (gt64(scaled, trace2)) { return sub64(scaled, trace2); }
  return vec2u(0u);
}

@compute @workgroup_size(${PIXEL_GROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) {
    let at = wid.y * groups.x + wid.x;
    the_tile = select(0xffffffffu, tiles[at], at < atomicLoad(&state[ST_TILES]));
  }
  let tile = workgroupUniformLoad(&the_tile);
  if (tile == 0xffffffffu) { return; }
  var s = 0u;
  for (var k = 1u; k < SEGMENTS; k++) {
    if (fr.seg[k].tile0 <= tile) { s = k; }
  }
  let sg = fr.seg[s];
  let local = tile - sg.tile0;
  let ox = BORDER + (local % sg.tiles_x) * TILE;
  let oy = BORDER + (local / sg.tiles_x) * TILE;

  // A thread per score grid row: its corners from the mask, interior pixels
  // only, into the corner list.
  if (t < SS) {
    let y = oy - RING + t;
    let x0 = ox - RING;
    if (y >= BORDER && y < sg.h - BORDER) {
      let row = sg.mask + y * sg.mw;
      let w0 = x0 / 32u;
      let sh = x0 % 32u;
      var bits = mask[row + w0] >> sh;
      if (sh != 0u) { bits |= mask[row + min(w0 + 1u, sg.mw - 1u)] << (32u - sh); }
      let from_bit = clamp(i32(BORDER) - i32(x0), 0, i32(SS));
      let to_bit = clamp(i32(sg.w - BORDER) - i32(x0), 0, i32(SS));
      bits &= select(0u, (0xffffffffu >> u32(32 - to_bit)) & (0xffffffffu << u32(from_bit)), to_bit > from_bit);
      let count = countOneBits(bits);
      if (count != 0u) {
        var j = atomicAdd(&n_corner, count);
        while (bits != 0u) {
          atomicOr(&corner[j >> 1u], (t * SS + countTrailingZeros(bits)) << ((j & 1u) << 4u));
          bits &= bits - 1u;
          j++;
        }
      }
    }
  }
  // The block, a word per thread (the reads past the level's edge are clamped
  // and feed only pixels outside its interior).
  for (var e = t; e < ${u((side * side) / 4)}; e += ${u(PIXEL_GROUP)}) {
    let y = min(oy - HALO + e / ROW, sg.h - 1u);
    let x = min((ox - HALO) / 4u + e % ROW, sg.stride - 1u);
    pix[e] = gray[sg.off + y * sg.stride + x];
  }
  workgroupBarrier();

  // Sobel on the gradient grid. Each thread takes SOBEL_RUN cells down a
  // column, reading each pixel of the column triple once.
  for (var task = t; task < GS * SOBEL_RUNS; task += ${u(PIXEL_GROUP)}) {
    let gx = task % GS;
    let gy0 = task / GS * SOBEL_RUN;
    var l0 = rp(gx, gy0);
    var c0 = rp(gx + 1u, gy0);
    var r0 = rp(gx + 2u, gy0);
    var l1 = rp(gx, gy0 + 1u);
    var c1 = rp(gx + 1u, gy0 + 1u);
    var r1 = rp(gx + 2u, gy0 + 1u);
    for (var k = 0u; k < SOBEL_RUN; k++) {
      let gy = gy0 + k;
      if (gy >= GS) { break; }
      let l2 = rp(gx, gy + 2u);
      let c2 = rp(gx + 1u, gy + 2u);
      let r2 = rp(gx + 2u, gy + 2u);
      let ix = (r0 + 2 * r1 + r2) - (l0 + 2 * l1 + l2);
      let iy = (l2 + 2 * c2 + r2) - (l0 + 2 * c0 + r0);
      grad[gy * GS + gx] = (bitcast<u32>(ix) & 0xffffu) | (bitcast<u32>(iy) << 16u);
      l0 = l1; c0 = c1; r0 = r1;
      l1 = l2; c1 = c2; r1 = r2;
    }
  }
  workgroupBarrier();

  // Harris on the corners. The tile's cells with a positive score go to the
  // list.
  let found = atomicLoad(&n_corner);
  for (var j = t; j < found; j += ${u(PIXEL_GROUP)}) {
    let e = item16(atomicLoad(&corner[j >> 1u]), j);
    let sc = cell_harris(e);
    if (sc.x != 0u || sc.y != 0u) {
      key[e] = score_key(sc, 0u).x;
      let tx = e % SS - RING;  // tile coordinates, wrapping below 0
      let ty = e / SS - RING;
      if (tx < TILE && ty < TILE) {
        let k = atomicAdd(&n_mine, 1u);
        atomicOr(&mine[k >> 1u], e << ((k & 1u) << 4u));
      }
    }
  }
  workgroupBarrier();

  // Non-maximum suppression for the tile's scored cells: each must beat every
  // score within NMS, the earlier pixel in raster order winning a tie. A larger
  // key means a larger score; an equal key is decided on the scores.
  if (t >= atomicLoad(&n_mine)) { return; }
  let e = item16(atomicLoad(&mine[t >> 1u]), t);
  let own = key[e];
  var beaten = false;
  var ties = vec3u(0u);  // window positions, raster order, whose key equals own
  for (var dy = -NMS; dy <= NMS; dy++) {
    for (var dx = -NMS; dx <= NMS; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let k = key[i32(e) + dy * i32(SS) + dx];
      beaten = beaten || k > own;
      let q = u32((dy + NMS) * i32(WINDOW) + dx + NMS);
      ties[q / 32u] |= u32(k == own) << (q % 32u);
    }
  }
  if (beaten) { return; }
  let sc = cell_harris(e);
  for (var w = 0u; w < 3u; w++) {
    var bits = ties[w];
    while (bits != 0u) {
      let q = w * 32u + countTrailingZeros(bits);
      bits &= bits - 1u;
      let other = cell_harris(u32(i32(e) + (i32(q / WINDOW) - NMS) * i32(SS) + i32(q % WINDOW) - NMS));
      let before = q < (WINDOW * WINDOW) / 2u;
      if ((before && ge64(other, sc)) || (!before && gt64(other, sc))) { return; }
    }
  }
  let slot = atomicAdd(&state[s], 1u);
  if (slot >= sg.cap) { return; }  // can't happen: see the region sizes
  let r = (oy - RING + e / SS) * sg.w + ox - RING + e % SS;
  let o = (sg.cand + slot) * ${u(V5.RECORD_WORDS)};
  cand[o] = r;
  cand[o + 1u] = sc.x;
  cand[o + 2u] = sc.y;
  atomicAdd(&hist[s * ${u(V5.DIGIT0_BINS)} + (own >> 20u)], 1u);
}
`;
};

// One workgroup per segment: V0's append_strongest with its carried budget.
// It keeps k = min(budget, found) candidates of the level, in key order, at
// the level's place in the image's keypoint list. A radix select finds the
// key prefix whose bucket holds the k-th key: the first 12-bit digit from the
// histogram detection counted, 8-bit digits after it, until the bucket fits in
// workgroup memory (HELD keys); then a rank inside the bucket finishes it.
// A level with more than kMaxCandidates candidates first keeps the first
// kMaxCandidates in raster order, as V0's bounded list does.
const select = (P) => /* wgsl */ `
${common(P)}
${wide}
${keys}
${scan256}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> cand: array<u32>;
@group(0) @binding(2) var<storage, read_write> state: array<u32>;
@group(0) @binding(3) var<storage, read> hist: array<u32>;
@group(0) @binding(4) var<storage, read_write> scratch: array<u32>;  // the kept keys, MAXK per segment
@group(0) @binding(5) var<storage, read_write> kps: array<u32>;

const QUOTA = array<u32, ${P.pyramidLevels}>(${P.levelKeypoints.map(u).join(", ")});
const MAX_CAND = ${u(P.maxCandidates)};
const HELD = 1024u;

var<workgroup> held: array<u32, 3072>;  // HELD keys
var<workgroup> bins: array<atomic<u32>, 256>;
var<workgroup> w_take: u32;
var<workgroup> w_off: u32;
var<workgroup> w_found: u32;
var<workgroup> w_digit: u32;
var<workgroup> w_above: u32;
var<workgroup> w_bucket: u32;
var<workgroup> n_kept: atomic<u32>;
var<workgroup> n_held: atomic<u32>;

fn gt3(a: vec3u, b: vec3u) -> bool {
  return a.x > b.x || (a.x == b.x && (a.y > b.y || (a.y == b.y && a.z > b.z)));
}
fn eq3(a: vec3u, b: vec3u) -> bool { return all(a == b); }
// The key's first p bits, the rest zero.
fn masked(key: vec3u, p: u32) -> vec3u {
  var out = vec3u(0u);
  for (var j = 0u; j < 3u; j++) {
    let b = min(max(i32(p) - 32 * i32(j), 0), 32);
    if (b == 32) { out[j] = key[j]; } else if (b > 0) { out[j] = key[j] & ~(0xffffffffu >> u32(b)); }
  }
  return out;
}
// Bits p .. p + w of the key (w <= 8, p + w <= 96).
fn digit(key: vec3u, p: u32, w: u32) -> u32 {
  let j = p / 32u;
  let o = p % 32u;
  var win = key[j];
  if (o > 0u && j < 2u) { win = (win << o) | (key[j + 1u] >> (32u - o)); } else if (o > 0u) { win <<= o; }
  return win >> (32u - w);
}
fn with_digit(key: vec3u, p: u32, w: u32, d: u32) -> vec3u {
  var out = key;
  for (var b = 0u; b < w; b++) {
    let at = p + b;
    out[at / 32u] |= ((d >> (w - 1u - b)) & 1u) << (31u - at % 32u);
  }
  return out;
}
// Mode 0: the order that keeps the first candidates in raster order; mode 1:
// the score order.
fn key_of(mode: u32, at: u32) -> vec3u {
  let r = cand[at * 3u];
  if (mode == 0u) { return vec3u(~r, 0u, 0u); }
  return score_key(vec2u(cand[at * 3u + 1u], cand[at * 3u + 2u]), r);
}
fn keep(s: u32, key: vec3u) {
  let o = (s * MAXK + atomicAdd(&n_kept, 1u)) * 3u;
  scratch[o] = key.x;
  scratch[o + 1u] = key.y;
  scratch[o + 2u] = key.z;
}
fn kept(s: u32, j: u32) -> vec3u {
  let o = (s * MAXK + j) * 3u;
  return vec3u(scratch[o], scratch[o + 1u], scratch[o + 2u]);
}

// Thread t holds the count of digit 255 - t. Finds the digit at which the count
// from the top reaches need: w_digit, the count above it (w_above) and in it
// (w_bucket).
fn pick(t: u32, v: u32, need: u32) {
  let incl = scan256(t, v);
  if (incl - v < need && need <= incl) {
    w_digit = 255u - t;
    w_above = incl - v;
    w_bucket = v;
  }
  workgroupBarrier();
}

// One radix pass: the histogram of the w-bit digit at p of the alive keys whose
// first p bits are prefix, then pick.
fn radix_pass(t: u32, mode: u32, base: u32, found: u32, last: u32, prefix: vec3u, p: u32, w: u32, need: u32) {
  atomicStore(&bins[t], 0u);
  workgroupBarrier();
  for (var i = t; i < found; i += 256u) {
    if (cand[(base + i) * 3u] > last) { continue; }
    let key = key_of(mode, base + i);
    if (eq3(masked(key, p), prefix)) { atomicAdd(&bins[digit(key, p, w)], 1u); }
  }
  workgroupBarrier();
  pick(t, atomicLoad(&bins[255u - t]), need);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let s = wid.x;
  let img = s / LEVELS;
  let level = s % LEVELS;
  let sg = fr.seg[s];
  if (t == 0u) {
    var budget = 0u;
    var off = 0u;
    var take = 0u;
    var total = 0u;
    for (var j = 0u; j < LEVELS; j++) {
      budget += QUOTA[j];
      let tk = min(budget, min(state[img * LEVELS + j], MAX_CAND));
      if (j < level) { off += tk; }
      if (j == level) { take = tk; }
      budget -= tk;
      total += tk;
    }
    w_take = take;
    w_off = off;
    w_found = min(state[s], sg.cap);
    if (level == 0u) { state[ST_KEYPOINTS + img] = total; }
    atomicStore(&n_kept, 0u);
    atomicStore(&n_held, 0u);
  }
  let k = workgroupUniformLoad(&w_take);
  let off = workgroupUniformLoad(&w_off);
  let found = workgroupUniformLoad(&w_found);
  if (k == 0u) { return; }
  let base = sg.cand;

  // V0's list holds the first MAX_CAND candidates in raster order: find the
  // last one's raster index (the MAX_CAND largest ~raster).
  var last = 0xffffffffu;
  if (found > MAX_CAND) {
    var prefix = vec3u(0u);
    var need = MAX_CAND;
    for (var p = 0u; p < 32u; p += 8u) {
      radix_pass(t, 0u, base, found, last, prefix, p, 8u, need);
      prefix = with_digit(prefix, p, 8u, workgroupUniformLoad(&w_digit));
      need -= workgroupUniformLoad(&w_above);
    }
    last = ~prefix.x;
  }

  // The bucket of the k-th key, by digits, until it fits in workgroup memory.
  let keep_all = k == min(found, MAX_CAND);
  var prefix = vec3u(0u);
  var p = 0u;
  var need = k;
  if (!keep_all) {
    if (found <= MAX_CAND) {
      // The first digit's histogram is detection's: thread t sums the 16 bins
      // of group t from the top, then looks inside the group the sum crosses.
      var group = 0u;
      for (var j = 0u; j < 16u; j++) { group += hist[s * ${u(V5.DIGIT0_BINS)} + 4095u - 16u * t - j]; }
      let incl = scan256(t, group);
      if (incl - group < need && need <= incl) {
        var acc = incl - group;
        for (var j = 0u; j < 16u; j++) {
          let bin = 4095u - 16u * t - j;
          let c = hist[s * ${u(V5.DIGIT0_BINS)} + bin];
          if (acc + c >= need) {
            w_digit = bin;
            w_above = acc;
            w_bucket = c;
            break;
          }
          acc += c;
        }
      }
      workgroupBarrier();
      prefix = vec3u(workgroupUniformLoad(&w_digit) << 20u, 0u, 0u);
      p = 12u;
    } else {
      radix_pass(t, 1u, base, found, last, prefix, 0u, 8u, need);
      prefix = vec3u(workgroupUniformLoad(&w_digit) << 24u, 0u, 0u);
      p = 8u;
    }
    need -= workgroupUniformLoad(&w_above);
    var bucket = workgroupUniformLoad(&w_bucket);
    loop {
      if (bucket <= HELD) { break; }
      let w = min(8u, 96u - p);
      radix_pass(t, 1u, base, found, last, prefix, p, w, need);
      prefix = with_digit(prefix, p, w, workgroupUniformLoad(&w_digit));
      need -= workgroupUniformLoad(&w_above);
      bucket = workgroupUniformLoad(&w_bucket);
      p += w;
    }
  }

  // Keys above the bucket are kept; the bucket's go to workgroup memory.
  for (var i = t; i < found; i += 256u) {
    if (cand[(base + i) * 3u] > last) { continue; }
    let key = key_of(1u, base + i);
    let km = masked(key, p);
    if (keep_all || gt3(km, prefix)) {
      keep(s, key);
    } else if (eq3(km, prefix)) {
      let h = atomicAdd(&n_held, 1u) * 3u;
      held[h] = key.x;
      held[h + 1u] = key.y;
      held[h + 2u] = key.z;
    }
  }
  workgroupBarrier();
  // The bucket's need strongest: their rank among the bucket.
  let nh = atomicLoad(&n_held);
  for (var h = t; h < nh; h += 256u) {
    let key = vec3u(held[h * 3u], held[h * 3u + 1u], held[h * 3u + 2u]);
    var rank = 0u;
    for (var o = 0u; o < nh; o++) {
      if (gt3(vec3u(held[o * 3u], held[o * 3u + 1u], held[o * 3u + 2u]), key)) { rank++; }
    }
    if (rank < need) { keep(s, key); }
  }
  storageBarrier();
  workgroupBarrier();

  // Rank sort of the k kept, through workgroup memory HELD at a time. Thread t
  // places keys t, t + 256, ...
  var mine: array<vec3u, 8>;
  var rank: array<u32, 8>;
  for (var q = 0u; q < 8u; q++) {
    if (t + 256u * q < k) { mine[q] = kept(s, t + 256u * q); }
  }
  for (var start = 0u; start < k; start += HELD) {
    let n = min(HELD, k - start);
    workgroupBarrier();
    for (var j = t; j < n; j += 256u) {
      let key = kept(s, start + j);
      held[j * 3u] = key.x;
      held[j * 3u + 1u] = key.y;
      held[j * 3u + 2u] = key.z;
    }
    workgroupBarrier();
    for (var q = 0u; q < 8u; q++) {
      if (t + 256u * q < k) {
        for (var o = 0u; o < n; o++) {
          if (gt3(vec3u(held[o * 3u], held[o * 3u + 1u], held[o * 3u + 2u]), mine[q])) { rank[q]++; }
        }
      }
    }
  }
  for (var q = 0u; q < 8u; q++) {
    if (t + 256u * q < k) {
      let key = mine[q];
      let r = key_raster(key);
      let sc = key_score(key);
      let o = (img * MAXK + off + rank[q]) * ${u(V5.KEYPOINT_WORDS)};
      kps[o] = r % sg.w;
      kps[o + 1u] = r / sg.w;
      kps[o + 2u] = level;
      kps[o + 3u] = 0u;
      kps[o + 4u] = sc.y;
      kps[o + 5u] = sc.x;
    }
  }
}
`;

// ---- Stage 3: description (ORB) ----------------------------------------------------

// One workgroup per keypoint: the 31x31 patch around it, blurred as V0 blurs
// the whole level (horizontal pass, rounded, then vertical, rounded), then the
// orientation bin of its intensity centroid and the 256 BRIEF tests of that
// bin's pattern.
const describe = (P) => {
  check(P);
  const pr = P.patchRadius;
  const br = P.blurRadius;
  const reach = pr + br;
  const side = 2 * reach + 1;
  const words = Math.ceil((side + 3) / 4);
  const row = words * 4;
  const out = 2 * pr + 1;
  return /* wgsl */ `
${common(P)}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> gray: array<u32>;
@group(0) @binding(2) var<storage, read> kps: array<u32>;
@group(0) @binding(3) var<storage, read> state: array<u32>;
@group(0) @binding(4) var<storage, read> tables: array<u32>;
@group(0) @binding(5) var<storage, read_write> desc: array<u32>;

const PR = ${pr};
const REACH = ${u(reach)};
const SIDE = ${u(side)};   // rows of the gray patch
const WORDS = ${u(words)}; // words read per row
const ROW = ${u(row)};
const OUT = ${u(out)};
const KERNEL = array<u32, ${2 * br + 1}>(${P.blurKernel.map(u).join(", ")});

var<workgroup> area: array<u32, ${side * row}>;  // gray, then the blurred OUT x OUT
var<workgroup> half: array<u32, ${side * out}>;   // after the horizontal pass
var<workgroup> moments: array<atomic<i32>, 2>;
var<workgroup> bits: array<atomic<u32>, 8>;
var<workgroup> w_count: u32;

// Whether the centroid direction (m10, m01) is at or past boundary k: the sign
// of boundary x m, a product too wide for 32 bits. With m = 4096 mh + ml, the
// cross product is 4096 P + Q, and 4096 (P + floor(Q / 4096)) + (Q mod 4096)
// has the sign of P + floor(Q / 4096).
fn past(k: u32, m10: i32, m01: i32) -> bool {
  let bx = bitcast<i32>(tables[k * 2u]);
  let by = bitcast<i32>(tables[k * 2u + 1u]);
  let p = bx * (m01 >> 12u) - by * (m10 >> 12u);
  let q = bx * (m01 & 4095) - by * (m10 & 4095);
  return p + (q >> 12u) >= 0;
}

@compute @workgroup_size(${V5.DESCRIBE_GROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let img = wid.x / MAXK;
  let i = wid.x % MAXK;
  if (t == 0u) {
    w_count = state[ST_KEYPOINTS + img];
    atomicStore(&moments[0], 0);
    atomicStore(&moments[1], 0);
  }
  if (t < 8u) { atomicStore(&bits[t], 0u); }
  if (i >= workgroupUniformLoad(&w_count)) { return; }

  let kp = (img * MAXK + i) * ${u(V5.KEYPOINT_WORDS)};
  let x = kps[kp];
  let y = kps[kp + 1u];
  let sg = fr.seg[img * LEVELS + kps[kp + 2u]];
  let x0 = x - REACH;
  let shift = x0 & 3u;
  for (var e = t; e < SIDE * WORDS; e += ${u(V5.DESCRIBE_GROUP)}) {
    let r = e / WORDS;
    let c = e % WORDS;
    let word = gray[sg.off + (y - REACH + r) * sg.stride + min((x0 >> 2u) + c, sg.stride - 1u)];
    for (var b = 0u; b < 4u; b++) { area[r * ROW + c * 4u + b] = (word >> (b * 8u)) & 0xffu; }
  }
  workgroupBarrier();
  for (var e = t; e < SIDE * OUT; e += ${u(V5.DESCRIBE_GROUP)}) {
    let r = e / OUT;
    let c = e % OUT;
    var sum = 0u;
    for (var k = 0u; k < ${u(2 * br + 1)}; k++) { sum += KERNEL[k] * area[r * ROW + shift + c + k]; }
    half[e] = (sum + ${u(1 << (P.blurShift - 1))}) >> ${u(P.blurShift)};
  }
  workgroupBarrier();
  for (var e = t; e < OUT * OUT; e += ${u(V5.DESCRIBE_GROUP)}) {
    let r = e / OUT;
    let c = e % OUT;
    var sum = 0u;
    for (var k = 0u; k < ${u(2 * br + 1)}; k++) { sum += KERNEL[k] * half[(r + k) * OUT + c]; }
    area[e] = (sum + ${u(1 << (P.blurShift - 1))}) >> ${u(P.blurShift)};
  }
  workgroupBarrier();

  var m10 = 0;
  var m01 = 0;
  for (var e = t; e < OUT * OUT; e += ${u(V5.DESCRIBE_GROUP)}) {
    let dx = i32(e % OUT) - PR;
    let dy = i32(e / OUT) - PR;
    if (dx * dx + dy * dy <= PR * PR) {
      let v = i32(area[e]);
      m10 += dx * v;
      m01 += dy * v;
    }
  }
  atomicAdd(&moments[0], m10);
  atomicAdd(&moments[1], m01);
  workgroupBarrier();
  m10 = atomicLoad(&moments[0]);
  m01 = atomicLoad(&moments[1]);
  var bin = 0u;  // a flat patch has no direction
  var here = past(0u, m10, m01);
  for (var k = 0u; k < ${u(P.angleBins)}; k++) {
    let next = past((k + 1u) % ${u(P.angleBins)}, m10, m01);
    if (here && !next) {
      bin = k;
      break;
    }
    here = next;
  }

  let pattern = ${u(TABLE_PATTERNS)} + bin * ${u(P.descriptorBits)};
  var word = 0u;
  for (var q = 0u; q < 4u; q++) {
    let b = t * 4u + q;
    let test = bitcast<i32>(tables[pattern + b]);
    let first = area[u32(PR + extractBits(test, 8u, 8u)) * OUT + u32(PR + extractBits(test, 0u, 8u))];
    let second = area[u32(PR + extractBits(test, 24u, 8u)) * OUT + u32(PR + extractBits(test, 16u, 8u))];
    word |= u32(first < second) << (b % 32u);
  }
  atomicOr(&bits[t / 8u], word);
  workgroupBarrier();
  if (t < 8u) { desc[(img * MAXK + i) * 8u + t] = atomicLoad(&bits[t]); }
}
`;
};

// ---- Stage 4: matching ---------------------------------------------------------------

// One thread per descriptor of A (workgroups 0 .. GROUPS - 1), then of B: its
// nearest and second-nearest in the other image, the lowest index winning a
// tie. The other image's descriptors pass through workgroup memory 64 at a time.
const nearest = (P) => {
  const groups = Math.ceil(P.maxKeypoints / V5.NEAREST_GROUP);
  return /* wgsl */ `
${common(P)}
@group(0) @binding(0) var<storage, read> desc: array<u32>;
@group(0) @binding(1) var<storage, read> state: array<u32>;
@group(0) @binding(2) var<storage, read_write> near: array<u32>;
const GROUPS = ${u(groups)};
const N = ${u(V5.NEAREST_GROUP)};
var<workgroup> tile: array<u32, ${V5.NEAREST_GROUP * 8}>;
var<workgroup> w_len: vec2u;
@compute @workgroup_size(${V5.NEAREST_GROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let side = wid.x / GROUPS;
  let first = (wid.x % GROUPS) * N;
  if (t == 0u) { w_len = vec2u(state[ST_KEYPOINTS + side], state[ST_KEYPOINTS + 1u - side]); }
  let len = workgroupUniformLoad(&w_len);
  if (first >= len.x) { return; }
  let q = first + t;
  var query: array<u32, 8>;
  if (q < len.x) {
    for (var w = 0u; w < 8u; w++) { query[w] = desc[(side * MAXK + q) * 8u + w]; }
  }
  var index = 0xffffffffu;
  var best = 0xffffffffu;
  var second = 0xffffffffu;
  for (var start = 0u; start < len.y; start += N) {
    workgroupBarrier();
    if (start + t < len.y) {
      for (var w = 0u; w < 8u; w++) { tile[t * 8u + w] = desc[((1u - side) * MAXK + start + t) * 8u + w]; }
    }
    workgroupBarrier();
    let n = min(N, len.y - start);
    for (var o = 0u; o < n; o++) {
      var d = 0u;
      for (var w = 0u; w < 8u; w++) { d += countOneBits(query[w] ^ tile[o * 8u + w]); }
      if (d < best) {
        second = best;
        best = d;
        index = start + o;
      } else if (d < second) {
        second = d;
      }
    }
  }
  if (q < len.x) {
    let o = (side * MAXK + q) * 3u;
    near[o] = index;
    near[o + 1u] = best;
    near[o + 2u] = second;
  }
}
`;
};

// One workgroup: V0's match tests (select_matches) on A's nearest neighbors,
// the matches and their correspondences in A's order (a prefix sum), then
// RANSAC's samples: kRansacIterations groups of 4 distinct indices below the
// number of correspondences, drawn as draw_samples draws them from the
// generator's outputs (V0's uniform_below, then rejecting a repeat). Each
// thread turns 4 outputs into indices; thread 0 forms the groups, which depends
// on every draw before it.
const match = (P) => {
  const per = Math.ceil(P.maxKeypoints / PIXEL_GROUP);
  return /* wgsl */ `
${common(P)}
${wide}
${scan256}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> near: array<u32>;
@group(0) @binding(2) var<storage, read> state: array<u32>;
@group(0) @binding(3) var<storage, read> kps: array<u32>;
@group(0) @binding(4) var<storage, read> stream: array<u32>;
@group(0) @binding(5) var<storage, read_write> matches: array<u32>;
@group(0) @binding(6) var<storage, read_write> result: array<u32>;
@group(0) @binding(7) var<storage, read_write> samples: array<vec4u>;

const PER = ${u(per)};
const SCALE = array<f32, ${P.pyramidLevels}>(${P.levelScaleBits.map(f32).join(", ")});
const ITERATIONS = ${u(P.ransacIterations)};
const CHUNKS = ${u(V5.STREAM / 1024)};

var<workgroup> draws: array<u32, 1024>;
var<workgroup> w_len: vec2u;
var<workgroup> w_n: u32;
var<workgroup> w_done: u32;
var<workgroup> w_chunk: u32;
var<workgroup> w_sample: vec4u;
var<workgroup> w_have: u32;

fn k(x: f32) -> f32 { return min(x, fr.inf); }
// base_position in geometry.h: a level's pixel in level-0 coordinates.
fn base_position(kp: u32) -> vec2f {
  let s = SCALE[kps[kp + 2u]];
  return vec2f(k(k(f32(kps[kp]) + 0.5) * s) - 0.5, k(k(f32(kps[kp + 1u]) + 0.5) * s) - 0.5);
}
// uniform_below: floor(r n / 2^64) for the 64-bit output r = (high, low).
fn below(r: vec2u, n: u32) -> u32 {
  let high = mul64(r.x, n);
  let low = mul64(r.y, n).x;
  return high.x + u32(high.y + low < low);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_len = vec2u(state[ST_KEYPOINTS], state[ST_KEYPOINTS + 1u]); }
  let len = workgroupUniformLoad(&w_len);
  var flags = 0u;
  var count = 0u;
  for (var q = 0u; q < PER; q++) {
    let i = t * PER + q;
    if (i < len.x) {
      let index = near[i * 3u];
      let best = near[i * 3u + 1u];
      let second = near[i * 3u + 2u];
      // With fewer than two candidates, second stays 0xffffffff and the ratio
      // test passes, as in V0.
      if (best <= ${u(P.maxMatchDistance)} && gt64(mul64(second, ${u(P.ratioNum)}), mul64(best, ${u(P.ratioDen)})) &&
          index < len.y && near[(MAXK + index) * 3u] == i) {
        flags |= 1u << q;
        count++;
      }
    }
  }
  let incl = scan256(t, count);
  var pos = incl - count;
  for (var q = 0u; q < PER; q++) {
    if (((flags >> q) & 1u) != 0u) {
      let i = t * PER + q;
      let index = near[i * 3u];
      matches[pos * 3u] = i;
      matches[pos * 3u + 1u] = index;
      matches[pos * 3u + 2u] = near[i * 3u + 1u];
      let a = base_position(i * ${u(V5.KEYPOINT_WORDS)});
      let b = base_position((MAXK + index) * ${u(V5.KEYPOINT_WORDS)});
      let o = HEADER + pos * 4u;
      result[o] = bitcast<u32>(a.x);
      result[o + 1u] = bitcast<u32>(a.y);
      result[o + 2u] = bitcast<u32>(b.x);
      result[o + 3u] = bitcast<u32>(b.y);
      pos++;
    }
  }
  if (t == 255u) {
    w_n = incl;
    result[${V5.R_COUNT}] = incl;
    result[${V5.R_FLAGS}] = 0u;
    result[${V5.R_KEYPOINTS}] = len.x;
    result[${V5.R_KEYPOINTS + 1}] = len.y;
  }
  let n = workgroupUniformLoad(&w_n);
  if (n < 4u) { return; }  // draw_samples needs 4 distinct indices

  if (t == 0u) {
    w_done = 0u;
    w_chunk = 0u;
    w_have = 0u;
  }
  loop {
    let done = workgroupUniformLoad(&w_done);
    if (done >= ITERATIONS) { break; }
    let chunk = workgroupUniformLoad(&w_chunk);
    if (chunk >= CHUNKS) {
      if (t == 0u) { result[${V5.R_FLAGS}] = 1u; }  // more draws than were uploaded
      break;
    }
    for (var q = 0u; q < 4u; q++) {
      let j = chunk * 1024u + t * 4u + q;
      draws[t * 4u + q] = below(vec2u(stream[2u * j + 1u], stream[2u * j]), n);
    }
    workgroupBarrier();
    if (t == 0u) {
      var made = done;
      var sample = w_sample;
      var have = w_have;
      for (var e = 0u; e < 1024u && made < ITERATIONS; e++) {
        let v = draws[e];
        var repeat = false;
        for (var j = 0u; j < have; j++) { repeat = repeat || sample[j] == v; }
        if (!repeat) {
          sample[have] = v;
          have++;
          if (have == 4u) {
            samples[made] = sample;
            made++;
            have = 0u;
          }
        }
      }
      w_sample = sample;
      w_have = have;
      w_done = made;
      w_chunk = chunk + 1u;
    }
  }
}
`;
};

// ---- Stage 5: homography (RANSAC) ------------------------------------------------

// Floating point as V0 rounds it: k() for every rounding (see the warping
// shader), div() for division, csqrt() for square root.
const exactFloat = /* wgsl */ `
fn k(x: f32) -> f32 { return min(x, fr.inf); }
`;

// sqrt(x) rounded to nearest, as IEEE 754 requires (WGSL allows several ulp).
// For a normal positive x = m 2^e, it finds the integer r nearest to sqrt(T),
// T = m 2^24 or m 2^23 (whichever makes the exponent even), by correcting the
// GPU's own square root until r^2 - r < T <= r^2 + r. Anything else falls back
// to the GPU's sqrt.
const exactSqrt = /* wgsl */ `
fn csqrt(x: f32) -> f32 {
  let ux = bitcast<u32>(x);
  let e = (ux >> 23u) & 0xffu;
  if (e == 0u || e == 255u || ux >= 0x80000000u) { return sqrt(x); }
  let m = (ux & 0x7fffffu) | 0x800000u;
  let ex = i32(e) - 150;  // x = m 2^ex
  var t = vec2u(m >> 8u, m << 24u);
  var er = (ex - 24) / 2;
  if ((ex & 1) != 0) {
    t = vec2u(m >> 9u, m << 23u);
    er = (ex - 23) / 2;
  }
  var r = u32(round(ldexp(sqrt(x), -er)));
  for (var j = 0; j < 16; j++) {
    let sq = mul64(r, r);
    if (gt64(t, add64(sq, vec2u(0u, r)))) {
      r++;
    } else if (!gt64(t, sub64(sq, vec2u(0u, r)))) {
      r--;
    } else {
      break;
    }
  }
  if (r == 0x1000000u) {
    r = 0x800000u;
    er++;
  }
  return bitcast<f32>((u32(er + 150) << 23u) | (r & 0x7fffffu));
}
`;

// One thread per sample: fit_homography on its 4 correspondences, with
// geometry.h's operations in the same order (normalization, DLT rows,
// Householder QR, back-substitution, denormalization). Writes 0 and no
// homography when V0 finds none, or finds one with a non-finite entry (which
// V0 counts no inliers for: every correspondence is more than kBorder / 2 from
// the origin).
const fit = (P) => /* wgsl */ `
${common(P)}
${wide}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> result: array<u32>;
@group(0) @binding(2) var<storage, read> samples: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> hyps: array<u32>;

const TOL = ${f32(P.singularToleranceBits)};
const SQRT2 = ${f32(0x3fb504f3)};

${exactFloat}
${exactDivision}
${exactSqrt}

struct Norm { s: f32, tx: f32, ty: f32 }

// normalization() for 4 points.
fn normalization(p: array<vec2f, 4>) -> Norm {
  var cx = 0.0;
  var cy = 0.0;
  for (var i = 0u; i < 4u; i++) {
    cx = k(cx + p[i].x);
    cy = k(cy + p[i].y);
  }
  cx = div(cx, 4.0);
  cy = div(cy, 4.0);
  var mean = 0.0;
  for (var i = 0u; i < 4u; i++) {
    let dx = k(p[i].x - cx);
    let dy = k(p[i].y - cy);
    mean = k(mean + csqrt(k(k(dx * dx) + k(dy * dy))));
  }
  mean = div(mean, 4.0);
  var s = 1.0;
  if (mean > TOL) { s = div(SQRT2, mean); }
  return Norm(s, k(-s * cx), k(-s * cy));
}

fn mul3(p: array<f32, 9>, q: array<f32, 9>) -> array<f32, 9> {
  var r: array<f32, 9>;
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      var v = 0.0;
      for (var c = 0u; c < 3u; c++) { v = k(v + k(p[i * 3u + c] * q[c * 3u + j])); }
      r[i * 3u + j] = v;
    }
  }
  return r;
}

fn finite(v: f32) -> bool { return ((bitcast<u32>(v) >> 23u) & 0xffu) != 0xffu; }

@compute @workgroup_size(${V5.HYPOTHESIS_GROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let h = gid.x;
  if (h >= ${u(P.ransacIterations)}) { return; }
  let o = h * ${u(V5.HYPOTHESIS_WORDS)};
  for (var j = 0u; j < ${u(V5.HYPOTHESIS_WORDS)}; j++) { hyps[o + j] = 0u; }
  if (result[${V5.R_COUNT}] < 4u) { return; }
  let sample = samples[h];
  var pa: array<vec2f, 4>;
  var pb: array<vec2f, 4>;
  for (var i = 0u; i < 4u; i++) {
    let c = HEADER + sample[i] * 4u;
    pa[i] = vec2f(bitcast<f32>(result[c]), bitcast<f32>(result[c + 1u]));
    pb[i] = vec2f(bitcast<f32>(result[c + 2u]), bitcast<f32>(result[c + 3u]));
  }
  let na = normalization(pa);
  let nb = normalization(pb);

  var rows: array<array<f32, 9>, 8>;
  for (var i = 0u; i < 4u; i++) {
    let a = vec2f(k(k(na.s * pa[i].x) + na.tx), k(k(na.s * pa[i].y) + na.ty));
    let b = vec2f(k(k(nb.s * pb[i].x) + nb.tx), k(k(nb.s * pb[i].y) + nb.ty));
    rows[2u * i] = array<f32, 9>(b.x, b.y, 1.0, 0.0, 0.0, 0.0, k(-a.x * b.x), k(-a.x * b.y), a.x);
    rows[2u * i + 1u] = array<f32, 9>(0.0, 0.0, 0.0, b.x, b.y, 1.0, k(-a.y * b.x), k(-a.y * b.y), a.y);
  }

  // solve_least_squares with m = 8.
  for (var c = 0u; c < 8u; c++) {
    var s = 0.0;
    for (var i = c; i < 8u; i++) { s = k(s + k(rows[i][c] * rows[i][c])); }
    let norm = csqrt(s);
    if (norm < TOL) { return; }
    let rcc = rows[c][c];
    var alpha = norm;
    if (rcc > 0.0) { alpha = -norm; }
    let kappa = div(1.0, k(s - k(alpha * rcc)));
    rows[c][c] = k(rcc - alpha);
    for (var j = c + 1u; j < 9u; j++) {
      var acc = 0.0;
      for (var i = c; i < 8u; i++) { acc = k(acc + k(rows[i][c] * rows[i][j])); }
      let f = k(acc * kappa);
      for (var i = c; i < 8u; i++) { rows[i][j] = k(rows[i][j] - k(f * rows[i][c])); }
    }
    rows[c][c] = alpha;
  }
  var x: array<f32, 8>;
  for (var r = 7; r >= 0; r--) {
    var v = rows[r][8];
    for (var c = r + 1; c < 8; c++) { v = k(v - k(rows[r][c] * x[c])); }
    x[r] = div(v, rows[r][r]);
  }

  // H = Na^-1 * Hn * Nb.
  let hn = array<f32, 9>(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1.0);
  let nbm = array<f32, 9>(nb.s, 0.0, nb.tx, 0.0, nb.s, nb.ty, 0.0, 0.0, 1.0);
  let inv = div(1.0, na.s);
  let nai = array<f32, 9>(inv, 0.0, div(-na.tx, na.s), 0.0, inv, div(-na.ty, na.s), 0.0, 0.0, 1.0);
  let full = mul3(nai, mul3(hn, nbm));
  if (abs(full[8]) < TOL) { return; }
  var out: array<f32, 9>;
  for (var j = 0u; j < 9u; j++) {
    out[j] = div(full[j], full[8]);
    if (!finite(out[j])) { return; }
  }
  hyps[o] = 1u;
  for (var j = 0u; j < 9u; j++) { hyps[o + 1u + j] = bitcast<u32>(out[j]); }
}
`;

// One workgroup per hypothesis: its inliers (count_inliers), then an atomic
// max that keeps the most inliers and, on a tie, the lowest index, as
// best_hypothesis keeps the earliest. The division x / w is first done with
// the GPU's own (within 2.5 ulp); only when that puts the squared distance
// within a bound of the threshold, where the rounding could decide, is it done
// again with div(). The bound covers 8 ulp of the quotients.
const count = (P) => /* wgsl */ `
${common(P)}
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read> result: array<u32>;
@group(0) @binding(2) var<storage, read_write> hyps: array<u32>;
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;

const MIN_DEPTH = ${f32(P.minDepthBits)};
const T2 = ${f32(squareBits(P.inlierThresholdBits))};  // kInlierThreshold * kInlierThreshold

${exactFloat}
${exactDivision}

var<workgroup> total: atomic<u32>;
var<workgroup> w_n: u32;
var<workgroup> w_valid: u32;

// is_inlier in geometry.h.
fn inlier(m: array<f32, 9>, j: u32) -> bool {
  let c = HEADER + j * 4u;
  let ax = bitcast<f32>(result[c]);
  let ay = bitcast<f32>(result[c + 1u]);
  let bx = bitcast<f32>(result[c + 2u]);
  let by = bitcast<f32>(result[c + 3u]);
  let w = k(k(k(m[6] * bx) + k(m[7] * by)) + m[8]);
  if (w <= MIN_DEPTH) { return false; }
  let nx = k(k(k(m[0] * bx) + k(m[1] * by)) + m[2]);
  let ny = k(k(k(m[3] * bx) + k(m[4] * by)) + m[5]);
  let qx = k(nx / w);
  let qy = k(ny / w);
  let dx = k(qx - ax);
  let dy = k(qy - ay);
  let d2 = k(k(dx * dx) + k(dy * dy));
  let e = (abs(qx) + abs(qy) + 4.0) * ${f32(0x36000000)};  // 2^-19
  if (w < 1e30 && abs(d2 - T2) > 10.0 * e + 2.0 * e * e + 1e-4) { return d2 <= T2; }
  let ex = k(div(nx, w) - ax);
  let ey = k(div(ny, w) - ay);
  return k(k(ex * ex) + k(ey * ey)) <= T2;
}

@compute @workgroup_size(${V5.HYPOTHESIS_GROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let h = wid.x;
  let o = h * ${u(V5.HYPOTHESIS_WORDS)};
  if (t == 0u) {
    w_n = result[${V5.R_COUNT}];
    w_valid = hyps[o];
    atomicStore(&total, 0u);
  }
  let n = workgroupUniformLoad(&w_n);
  if (n < 4u || workgroupUniformLoad(&w_valid) == 0u) { return; }
  var m: array<f32, 9>;
  for (var j = 0u; j < 9u; j++) { m[j] = bitcast<f32>(hyps[o + 1u + j]); }
  var c = 0u;
  for (var j = t; j < n; j += ${u(V5.HYPOTHESIS_GROUP)}) {
    if (inlier(m, j)) { c++; }
  }
  atomicAdd(&total, c);
  workgroupBarrier();
  if (t == 0u) {
    let inliers = atomicLoad(&total);
    hyps[o + 10u] = inliers;
    if (inliers > 0u) { atomicMax(&state[ST_BEST], (inliers << 16u) | (0xffffu - h)); }
  }
}
`;

// One thread: the best hypothesis into the result header.
const best = (P) => /* wgsl */ `
${common(P)}
@group(0) @binding(0) var<storage, read> state: array<u32>;
@group(0) @binding(1) var<storage, read> hyps: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
@compute @workgroup_size(1)
fn main() {
  let b = state[ST_BEST];
  result[${V5.R_INLIERS}] = b >> 16u;
  if (b == 0u) {
    result[${V5.R_BEST}] = 0xffffffffu;
    return;
  }
  let h = 0xffffu - (b & 0xffffu);
  result[${V5.R_BEST}] = h;
  for (var j = 0u; j < 9u; j++) { result[${V5.R_H}u + j] = hyps[h * ${u(V5.HYPOTHESIS_WORDS)} + 1u + j]; }
}
`;

// ---- Stage 6b: warping and blending ------------------------------------------------

// One thread per canvas pixel: geometry.h's blend_pixel, with the same
// expressions in the same order. Pixels are one RGBA word; a pixel neither image
// covers stays 0, so it is black, as in V0, and transparent.
//
// V0's float expressions are rounded after every operation; the CUDA versions
// match it by compiling with -fmad=false. WGSL has no such switch, and a shader
// compiler may fuse a product with the sum that follows it, or reorder a sum
// (Apple's does both). k() passes a value through min(x, +inf), with +inf read
// from the uniform so the compiler can't remove it: an operation whose result
// goes through k() is rounded on its own and can't be merged with the next.
// Every rounding V0 does that a compiler could skip has a k(). WGSL's division
// may also be off by 2.5 ulp (on an Apple M1, a third of random quotients
// are), so every division goes through div(), which rounds as IEEE 754 does.
// Correctly rounded division for the warp shader.
const exactDivision = /* wgsl */ `
// a / b rounded to nearest, ties to even, as IEEE 754 requires (WGSL allows
// 2.5 ulp, and Apple GPUs use that freedom). The 24-bit significands are divided
// with integers, a base-256 digit at a time. For normal a and b whose quotient
// is normal; a zero a gives a zero of the right sign, anything else falls back
// to the GPU's own division.
fn div(a: f32, b: f32) -> f32 {
  let ua = bitcast<u32>(a);
  let ub = bitcast<u32>(b);
  let sign = (ua ^ ub) & 0x80000000u;
  let ea = i32((ua >> 23u) & 0xffu);
  let eb = i32((ub >> 23u) & 0xffu);
  if (ea == 0 && (ua & 0x7fffffu) == 0u) { return bitcast<f32>(sign); }
  if (ea == 0 || eb == 0 || ea == 255 || eb == 255) { return a / b; }
  let ma = (ua & 0x7fffffu) | 0x800000u;
  let mb = (ub & 0x7fffffu) | 0x800000u;
  var q = ma / mb;  // 0 or 1
  var r = ma % mb;
  for (var j = 0; j < 3; j++) {
    let t = r << 8u;
    q = (q << 8u) | (t / mb);
    r = t % mb;
  }
  // q = floor(ma * 2^24 / mb), 24 or 25 bits.
  var e = ea - eb + 127;
  var m = 0u;
  var round = 0u;
  if (q >= 0x1000000u) {
    m = q >> 1u;
    round = q & 1u;
  } else {
    e -= 1;
    m = q;
    let t = r << 1u;
    round = t / mb;
    r = t % mb;
  }
  if (round == 1u && (r != 0u || (m & 1u) == 1u)) { m += 1u; }  // ties to even
  if (m == 0x1000000u) {
    m = 0x800000u;
    e += 1;
  }
  if (e <= 0 || e >= 255) { return a / b; }
  return bitcast<f32>(sign | (u32(e) << 23u) | (m & 0x7fffffu));
}
`;

const sampler = (name, w, h) => /* wgsl */ `
fn sample_${name}(q: vec2f) -> vec3f {
  let x0 = u32(q.x); let y0 = u32(q.y);
  let x1 = min(x0 + 1u, ${w} - 1u); let y1 = min(y0 + 1u, ${h} - 1u);
  let fx = q.x - f32(x0); let fy = q.y - f32(y0);
  let p00 = rgb(image_${name}[y0 * ${w} + x0]); let p10 = rgb(image_${name}[y0 * ${w} + x1]);
  let p01 = rgb(image_${name}[y1 * ${w} + x0]); let p11 = rgb(image_${name}[y1 * ${w} + x1]);
  let top = k3(p00 + k3(fx * (p10 - p00)));
  let bottom = k3(p01 + k3(fx * (p11 - p01)));
  return top + k3(fy * (bottom - top));
}
`;

const warp = (P) => /* wgsl */ `
struct Warp {
  kind: u32,     // 1: cylindrical, 2: planar
  width: u32,    // of the canvas
  height: u32,
  x0: i32,
  y0: i32,
  wa: u32, ha: u32, wb: u32, hb: u32,
  f: f32,
  center: vec2f,       // of A
  m0: vec3f,           // cylindrical: ray_to_b; planar: h_inv
  m1: vec3f,
  m2: vec3f,
  inf: f32,            // +infinity, see k()
}
@group(0) @binding(0) var<uniform> job: Warp;
@group(0) @binding(1) var<storage, read> image_a: array<u32>;
@group(0) @binding(2) var<storage, read> image_b: array<u32>;
@group(0) @binding(3) var<storage, read> trig: array<f32>;   // sin per column, then cos
@group(0) @binding(4) var<storage, read_write> canvas: array<u32>;

const MIN_DEPTH = ${P.minDepth};

fn item(gid: vec3u, groups: vec3u, group_size: u32) -> u32 {
  return gid.y * (groups.x * group_size) + gid.x;
}
fn k(x: f32) -> f32 { return min(x, job.inf); }
fn k3(x: vec3f) -> vec3f { return min(x, vec3f(job.inf)); }
// m . v, a row of transform() in geometry.h.
fn row(m: vec3f, v: vec3f) -> f32 { return k(k(m.x * v.x) + k(m.y * v.y)) + k(m.z * v.z); }

fn rgb(p: u32) -> vec3f { return vec3f(f32(p & 0xffu), f32((p >> 8u) & 0xffu), f32((p >> 16u) & 0xffu)); }
fn inside(w: u32, h: u32, p: vec2f) -> bool {
  return p.x >= 0.0 && p.y >= 0.0 && p.x <= f32(w - 1u) && p.y <= f32(h - 1u);
}
fn edge_distance(w: u32, h: u32, p: vec2f) -> f32 {
  return k(min(min(p.x, p.y), min(k(f32(w - 1u) - p.x), k(f32(h - 1u) - p.y)))) + 1.0;
}
fn smooth_step(t: f32) -> f32 { return k(t * t) * (3.0 - k(2.0 * t)); }
${exactDivision}
${sampler("a", "job.wa", "job.ha")}
${sampler("b", "job.wb", "job.hb")}
@compute @workgroup_size(${PIXEL_GROUP})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = item(gid, groups, ${u(PIXEL_GROUP)});
  if (i >= job.width * job.height) { return; }
  let cx = i % job.width;
  let cy = i / job.width;
  let py = f32(i32(cy) + job.y0);

  var qa = vec2f(0.0);
  var qb = vec2f(0.0);
  var in_a = false;
  var in_b = false;
  if (job.kind == 1u) {
    let ray = vec3f(trig[cx], div(py, job.f), trig[job.width + cx]);
    if (ray.z > MIN_DEPTH) {
      qa = vec2f(div(k(job.f * ray.x), ray.z) + job.center.x, div(k(job.f * ray.y), ray.z) + job.center.y);
      in_a = inside(job.wa, job.ha, qa);
    }
    let q = vec3f(row(job.m0, ray), row(job.m1, ray), row(job.m2, ray));
    if (q.z > MIN_DEPTH) {
      qb = vec2f(div(q.x, q.z), div(q.y, q.z));
      in_b = inside(job.wb, job.hb, qb);
    }
  } else {
    let p = vec3f(f32(i32(cx) + job.x0), py, 1.0);
    qa = p.xy;
    in_a = inside(job.wa, job.ha, qa);
    // project() in geometry.h: m[0] * x + m[1] * y + m[2], no product for m[2].
    let w = k(k(job.m2.x * p.x) + k(job.m2.y * p.y)) + job.m2.z;
    if (w > MIN_DEPTH) {
      let x = k(k(job.m0.x * p.x) + k(job.m0.y * p.y)) + job.m0.z;
      let y = k(k(job.m1.x * p.x) + k(job.m1.y * p.y)) + job.m1.z;
      qb = vec2f(div(x, w), div(y, w));
      in_b = inside(job.wb, job.hb, qb);
    }
  }
  if (!in_a && !in_b) {
    canvas[i] = 0u;
    return;
  }

  var pa = vec3f(0.0);
  var pb = vec3f(0.0);
  if (in_a) {
    if (job.kind == 1u) {
      pa = sample_a(qa);
    } else {
      pa = rgb(image_a[u32(qa.y) * job.wa + u32(qa.x)]);  // A's own pixel
    }
  }
  if (in_b) { pb = sample_b(qb); }
  var weight_b = 1.0;
  if (in_a) {
    weight_b = 0.0;
    if (in_b) {
      let da = edge_distance(job.wa, job.ha, qa);
      let db = edge_distance(job.wb, job.hb, qb);
      weight_b = smooth_step(div(db, k(da + db)));
    }
  }
  let v = vec3u(clamp(k3(pa + k3(weight_b * (pb - pa))) + 0.5, vec3f(0.0), vec3f(255.0)));
  canvas[i] = v.x | (v.y << 8u) | (v.z << 16u) | 0xff000000u;
}
`;

/** The warping kernel, which V1 to V4 also use: their warp_blend_kernel. */
export const warpShader = warp;

// More than two images: blend_pixel_many (src/mosaic.h) for every canvas pixel.
// The images lie one after the other in one buffer, `slot` words apart. Each
// image k sees the canvas ray through its matrix (View, MosaicMapping's
// to_pixel) and adds its sample times its weight and gain, in V0's order.
const warpMany = (P) => /* wgsl */ `
struct Many {
  width: u32,    // of the canvas
  height: u32,
  x0: i32,
  y0: i32,
  n: u32,        // images
  w: u32,        // of each image
  h: u32,
  slot: u32,     // words from one image to the next
  f: f32,
  inf: f32,      // +infinity, see k()
}
struct View {
  m0: vec4f,     // the matrix's rows; m0.w is the image's gain
  m1: vec4f,
  m2: vec4f,
}
@group(0) @binding(0) var<uniform> job: Many;
@group(0) @binding(1) var<storage, read> images: array<u32>;
@group(0) @binding(2) var<storage, read> views: array<View>;
@group(0) @binding(3) var<storage, read> trig: array<f32>;   // sin per column, then cos
@group(0) @binding(4) var<storage, read_write> canvas: array<u32>;

const MIN_DEPTH = ${P.minDepth};

fn item(gid: vec3u, groups: vec3u, group_size: u32) -> u32 {
  return gid.y * (groups.x * group_size) + gid.x;
}
fn k(x: f32) -> f32 { return min(x, job.inf); }
fn k3(x: vec3f) -> vec3f { return min(x, vec3f(job.inf)); }
fn row(m: vec3f, v: vec3f) -> f32 { return k(k(m.x * v.x) + k(m.y * v.y)) + k(m.z * v.z); }
fn rgb(p: u32) -> vec3f { return vec3f(f32(p & 0xffu), f32((p >> 8u) & 0xffu), f32((p >> 16u) & 0xffu)); }
fn inside(w: u32, h: u32, p: vec2f) -> bool {
  return p.x >= 0.0 && p.y >= 0.0 && p.x <= f32(w - 1u) && p.y <= f32(h - 1u);
}
fn edge_distance(w: u32, h: u32, p: vec2f) -> f32 {
  return k(min(min(p.x, p.y), min(k(f32(w - 1u) - p.x), k(f32(h - 1u) - p.y)))) + 1.0;
}
${exactDivision}
// sample_bilinear of the image starting at word base.
fn bilinear(base: u32, q: vec2f) -> vec3f {
  let x0 = u32(q.x); let y0 = u32(q.y);
  let x1 = min(x0 + 1u, job.w - 1u); let y1 = min(y0 + 1u, job.h - 1u);
  let fx = q.x - f32(x0); let fy = q.y - f32(y0);
  let p00 = rgb(images[base + y0 * job.w + x0]); let p10 = rgb(images[base + y0 * job.w + x1]);
  let p01 = rgb(images[base + y1 * job.w + x0]); let p11 = rgb(images[base + y1 * job.w + x1]);
  let top = k3(p00 + k3(fx * (p10 - p00)));
  let bottom = k3(p01 + k3(fx * (p11 - p01)));
  return k3(top + k3(fy * (bottom - top)));
}
@compute @workgroup_size(${PIXEL_GROUP})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let i = item(gid, groups, ${u(PIXEL_GROUP)});
  if (i >= job.width * job.height) { return; }
  let cx = i % job.width;
  let cy = i / job.width;
  let ray = vec3f(trig[cx], div(f32(i32(cy) + job.y0), job.f), trig[job.width + cx]);

  var acc = vec3f(0.0);
  var weights = 0.0;
  for (var j = 0u; j < job.n; j++) {
    let v = views[j];
    let q = vec3f(row(v.m0.xyz, ray), row(v.m1.xyz, ray), row(v.m2.xyz, ray));
    if (!(q.z > MIN_DEPTH)) { continue; }
    let p = vec2f(div(q.x, q.z), div(q.y, q.z));
    if (!inside(job.w, job.h, p)) { continue; }
    let px = bilinear(j * job.slot, p);
    let wt = edge_distance(job.w, job.h, p);
    let wg = k(wt * v.m0.w);
    acc = k3(acc + k3(wg * px));
    weights = k(weights + wt);
  }
  if (weights == 0.0) {
    canvas[i] = 0u;
    return;
  }
  let mean = vec3f(div(acc.x, weights), div(acc.y, weights), div(acc.z, weights));
  let c = vec3u(clamp(mean + 0.5, vec3f(0.0), vec3f(255.0)));
  canvas[i] = c.x | (c.y << 8u) | (c.z << 16u) | 0xff000000u;
}
`;

/** Every V5 shader's source for the parameters P. */
export function shaderSources(P) {
  return {
    gray: gray(P),
    downscale: downscale(P),
    fast: fast(P),
    tiles: tileArgs(P),
    detect: detect(P),
    select: select(P),
    describe: describe(P),
    nearest: nearest(P),
    match: match(P),
    fit: fit(P),
    count: count(P),
    best: best(P),
    warp: warp(P),
    warpMany: warpMany(P),
  };
}
