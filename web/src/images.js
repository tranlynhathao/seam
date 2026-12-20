// Panorama stitcher, web version.
// Turns a photo (a sample's URL or a user's file) into RGBA pixels.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - HTML Living Standard, createImageBitmap (imageOrientation: "from-image" applies the EXIF
//     orientation), https://html.spec.whatwg.org/multipage/imagebitmap-and-animations.html

// Both versions take the same pixels, decoded once here by the browser, so
// they can be compared byte for byte. A photo larger than the chosen size is
// scaled down so that its long edge has that many pixels; a smaller one is used
// as it is.

/** @returns {Promise<{ width: number, height: number, rgba: Uint8Array }>} */
export async function loadPixels(source, longEdge) {
  const blob = typeof source === "string" ? await fetchBlob(source) : source;
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
  } catch {
    throw new Error(`${nameOf(source)} is not an image this browser can decode (try a JPEG or PNG)`);
  }
  const scale = Math.min(1, longEdge / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(width, height) : Object.assign(document.createElement("canvas"), { width, height });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const data = ctx.getImageData(0, 0, width, height).data;
  return { width, height, rgba: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) };
}

async function fetchBlob(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`couldn't load ${url} (HTTP ${response.status})`);
  return response.blob();
}

function nameOf(source) {
  return typeof source === "string" ? source.split("/").pop() : source.name || "the file";
}

/** Draws RGBA (4 bytes per pixel) or RGB (3) pixels into a canvas. */
export function drawPixels(canvas, { width, height, rgba, rgb }) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(width, height);
  if (rgba) {
    image.data.set(rgba);
  } else {
    const out = image.data;
    for (let i = 0, j = 0; i < width * height; ++i, j += 3) {
      out[i * 4] = rgb[j];
      out[i * 4 + 1] = rgb[j + 1];
      out[i * 4 + 2] = rgb[j + 2];
      out[i * 4 + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}
