// Panorama stitcher, web version.
// Paints a panorama's empty edges with an inpainting model (MI-GAN), one
// window of the model's size at a time, so that it never shrinks the panorama.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - A. Sargsyan, S. Navasardyan, X. Xu, H. Shi. MI-GAN: a simple baseline for
//     image inpainting on mobile devices. ICCV 2023. Code and weights:
//     https://github.com/Picsart-AI-Research/MI-GAN (MIT). Its ONNX pipeline
//     takes image (uint8, 1x3xHxW) and mask (uint8, 1x1xHxW, 255 known, 0 to
//     paint) and returns result (uint8, 1x3xHxW).

// The model works at 512 px. Windows overlap, and where two have painted the
// same pixels their paintings are cross-faded. Each window is painted from the
// photos alone; measured on masked panoramas (docs/measurements/), that was
// better than larger windows the model sees at half size.
export const WINDOW = 512;
// Empty edges lie along the panorama's sides, where the model would see them
// with context on one side only and paint a dark average. Windows are cut from
// the panorama extended by PAD px of its mirror image on every side, so that
// an edge band lies between the photos and their reflection; only the
// panorama's own pixels are kept.
export const PAD = 128;
export const STRIDE = 448;
// A window keeps nothing it painted within MARGIN px of a side where the next
// window takes over: the model paints worst near a side with more to paint
// beyond it. STRIDE + MARGIN < WINDOW, so the next window reaches that strip.
export const MARGIN = 32;
// The warp leaves a soft dark rim along each photo's border; GROW px of it are
// painted over too.
export const GROW = 4;

/**
 * The empty pixels: a pixel is empty when it is outside its column's covered
 * rows, a column's covered rows running from its first to its last pixel that
 * isn't pure black (as src/frame.h's covered_spans).
 * @returns {Uint8Array} 1 for every empty pixel.
 */
export function emptyPixels({ width, height, rgb }) {
  const empty = new Uint8Array(width * height);
  const black = (x, y) => {
    const i = 3 * (y * width + x);
    return !rgb[i] && !rgb[i + 1] && !rgb[i + 2];
  };
  for (let x = 0; x < width; ++x) {
    let top = 0;
    while (top < height && black(x, top)) ++top;
    let bottom = height;
    while (bottom > top && black(x, bottom - 1)) --bottom;
    for (let y = 0; y < top; ++y) empty[y * width + x] = 1;
    for (let y = bottom; y < height; ++y) empty[y * width + x] = 1;
  }
  return grown(empty, width, height, GROW);
}

// The empty pixels and every pixel within `by` steps of one, a step going to
// one of the four neighbours.
function grown(empty, width, height, by) {
  let mask = empty;
  for (let step = 0; step < by; ++step) {
    const next = mask.slice();
    for (let y = 0; y < height; ++y)
      for (let x = 0; x < width; ++x) {
        if (mask[y * width + x]) continue;
        if ((x > 0 && mask[y * width + x - 1]) || (x + 1 < width && mask[y * width + x + 1]) || (y > 0 && mask[(y - 1) * width + x]) || (y + 1 < height && mask[(y + 1) * width + x]))
          next[y * width + x] = 1;
      }
    mask = next;
  }
  return mask;
}

// Window origins along one side: every STRIDE px, the last one flush with the end.
function origins(size) {
  if (size <= WINDOW) return [0];
  const list = [];
  for (let p = 0; p + WINDOW < size; p += STRIDE) list.push(p);
  list.push(size - WINDOW);
  return list;
}

// Index i of a side n px long, reflected about its ends into [0, n).
function reflect(i, n) {
  if (i < 0) i = -i - 1;
  if (i >= n) i = 2 * n - i - 1;
  return Math.max(0, Math.min(n - 1, i));
}

/**
 * The panorama with its empty pixels painted. Windows of the extended panorama
 * (see PAD) go in rows from the top left; each one that holds an empty pixel of
 * the panorama is painted by `paint`, the empty pixels hidden from it. A
 * window keeps what it painted except within MARGIN px of a side where another
 * window follows; where an earlier window has painted already, the two
 * paintings are cross-faded over MARGIN px, so no seam shows.
 * @param {{width: number, height: number, rgb: Uint8Array}} panorama
 * @param {Uint8Array} empty from emptyPixels: 1 for every pixel to paint
 * @param {(image: Uint8Array, mask: Uint8Array, w: number, h: number) => Promise<Uint8Array>} paint
 *   the model: image is 3 planes of w x h, mask one plane (255 known, 0 to paint); returns 3 planes
 * @param {(done: number, total: number) => void} [progress]
 * @returns {Promise<{rgb: Uint8Array, windows: number}>}
 */
export async function paintEdges(panorama, empty, paint, progress = () => {}) {
  const { width, height } = panorama;
  const rgb = panorama.rgb.slice();
  const filled = new Uint8Array(width * height);
  // The extended panorama: virtual pixel (vx, vy) shows (vx - PAD, vy - PAD) reflected.
  const vw = width + 2 * PAD;
  const vh = height + 2 * PAD;
  const w = Math.min(WINDOW, vw);
  const h = Math.min(WINDOW, vh);
  const keepW = (x0) => (x0 + w < vw ? w - MARGIN : w);
  const keepH = (y0) => (y0 + h < vh ? h - MARGIN : h);
  const todo = [];
  for (const y0 of origins(vh))
    for (const x0 of origins(vw)) {
      let any = false;
      for (let vy = Math.max(y0, PAD); vy < Math.min(y0 + keepH(y0), PAD + height) && !any; ++vy)
        for (let vx = Math.max(x0, PAD); vx < Math.min(x0 + keepW(x0), PAD + width) && !any; ++vx) any = empty[(vy - PAD) * width + vx - PAD] === 1;
      if (any) todo.push([x0, y0]);
    }
  const plane = w * h;
  const image = new Uint8Array(3 * plane);
  const mask = new Uint8Array(plane);
  for (let n = 0; n < todo.length; ++n) {
    progress(n, todo.length);
    const [x0, y0] = todo[n];
    for (let y = 0; y < h; ++y) {
      const ry = reflect(y0 + y - PAD, height);
      for (let x = 0; x < w; ++x) {
        const p = ry * width + reflect(x0 + x - PAD, width);
        const k = y * w + x;
        for (let c = 0; c < 3; ++c) image[c * plane + k] = panorama.rgb[3 * p + c];
        mask[k] = empty[p] ? 0 : 255;
      }
    }
    const out = await paint(image, mask, w, h);
    for (let y = 0; y < keepH(y0); ++y) {
      const ry = y0 + y - PAD;
      if (ry < 0 || ry >= height) continue;
      for (let x = 0; x < keepW(x0); ++x) {
        const rx = x0 + x - PAD;
        if (rx < 0 || rx >= width) continue;
        const p = ry * width + rx;
        if (!empty[p]) continue;
        const k = y * w + x;
        // The new painting's weight: 1, except over an earlier one, where it
        // rises from 0 at this window's side to 1 at MARGIN px in.
        let t = 1;
        if (filled[p]) {
          const fx = x0 > 0 ? Math.min(1, (x + 0.5) / MARGIN) : 1;
          const fy = y0 > 0 ? Math.min(1, (y + 0.5) / MARGIN) : 1;
          t = Math.min(fx, fy);
        }
        for (let c = 0; c < 3; ++c) rgb[3 * p + c] = Math.round(rgb[3 * p + c] * (1 - t) + out[c * plane + k] * t);
        filled[p] = 1;
      }
    }
  }
  progress(todo.length, todo.length);
  return { rgb, windows: todo.length };
}
