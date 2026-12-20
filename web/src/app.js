// Panorama stitcher, web version.
// The demo: pick or upload two photos and stitch them with every version, V0 on
// the CPU and V1 to V5 on the GPU. Each GPU version's results are checked
// against V0's, byte for byte, and the panorama is shown as a test strip: one
// band from each version's own output, side by side.
//
// Authors: Tran Ly Nhat Hao
// Sources and references:
//   - Icons: Lucide 1.94.0 (ISC licence), https://lucide.dev, paths copied into ICONS.
//
// slop-ok: generic copy: "seamless" here names the print's state when its seams
// (the hairlines between bands) fade out; it is not copy shown to visitors.

// mountPanoramaDemo(root, options) builds the demo inside `root`. Options give
// the URLs of the files it loads; the root's data- attributes can set them too
// (data-samples="..."), so the same module runs from this repository, from the
// assembled site and from a page of the portfolio site.

import { Stitch, compileStitch, STAGES } from "./wasm.js";
import { GpuStitcher, largestBuffer } from "./pipeline.js";
import { CudaPorts } from "./gpu-versions.js";
import { loadPixels } from "./images.js";

const here = (path) => new URL(path, import.meta.url).href;

const DEFAULTS = {
  wasmUrl: here("../dist/stitch.wasm"),
  workerUrl: here("./v0-worker.js"),
  // Folder of the sample photos: <samples>/{small,medium,large}/img1.jpg to img6.jpg,
  // 1280, 1920 and 3840 px wide. The page can set it with data-samples.
  samples: here("../../test-images/"),
  // Folder of 320 px previews of the same photos: <thumbs>/img1.jpg to img6.jpg.
  thumbs: here("../thumbs/"),
  repoUrl: "https://github.com/tranlynhathao/seam",
};

const SCENES = [
  {
    pair: 1,
    name: "St. Naum Beach",
    note: "Handheld; people moved between the shots",
    credit: ["Rašo", "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:St._Naum_Beach_1.JPG"],
  },
  {
    pair: 3,
    name: "Québec City",
    note: "Telephoto, from across the river",
    credit: ["Wilfredor", "CC0 1.0 and CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:Autumn_in_Quebec_City_(view_from_Levis,_panorama_set-DSC_0452).png"],
  },
  {
    pair: 5,
    name: "Liverpool Road station",
    note: "Indoors, wide angle, strong perspective",
    credit: ["Vera de Kok", "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:Manchester_Liverpool_Road_railway_station_02.JPG"],
  },
];

const SIZES = [
  { edge: 1280, folder: "small", label: "1280", note: "px" },
  { edge: 1920, folder: "medium", label: "1920", note: "px" },
  { edge: 3840, folder: "large", label: "3840", note: "px, 4K" },
];

// Each version's fixed furniture: what it changes, and where it comes from.
const VERSIONS = [
  { id: "v0", name: "V0", change: "Sequential C++ on one CPU core, compiled to WebAssembly", origin: "Course project" },
  { id: "v1", name: "V1", change: "Preprocessing, detection and warping move to the GPU", origin: "Course project, ported from CUDA" },
  { id: "v2", name: "V2", change: "Description and matching move to the GPU too", origin: "Course project, ported from CUDA" },
  { id: "v3", name: "V3", change: "Keeps its memory between runs; inputs placed ahead", origin: "Course project, ported from CUDA" },
  { id: "v4", name: "V4", change: "One sort for every pyramid level, one wait to detect", origin: "Course project, ported from CUDA" },
  { id: "v5", name: "V5", change: "Built for the browser: stages 1 to 5 in one GPU submission, two waits", origin: "New for the web" },
];
const byId = Object.fromEntries(VERSIONS.map((v) => [v.id, v]));

const STAGE_ROWS = [
  { key: "preprocess", label: "1\u00a0Preprocess", detail: "grayscale, 8-level pyramid, blur" },
  { key: "detect", label: "2\u00a0Detect", detail: "FAST-9, Harris, suppression, top 2000" },
  { key: "describe", label: "3\u00a0Describe", detail: "ORB orientation, 256-bit BRIEF" },
  { key: "match", label: "4\u00a0Match", detail: "Hamming search both ways, ratio test" },
  { key: "ransac", label: "5\u00a0RANSAC", detail: "2000 four-point homographies" },
  { key: "setup", label: "6a\u00a0Set up", detail: "camera, cylinder, canvas" },
  { key: "warp", label: "6b\u00a0Warp and blend", detail: "bilinear sampling, feathering" },
];

// The results each GPU version is checked on, in pipeline order.
const CHECKS = [
  { key: "kp0", label: "Keypoints, photo A", detail: "position, level, Harris score", has: (v0) => count(v0.keypoints[0].len) },
  { key: "kp1", label: "Keypoints, photo B", detail: "position, level, Harris score", has: (v0) => count(v0.keypoints[1].len) },
  { key: "desc0", label: "Descriptors, photo A", detail: "256 bits each", has: (v0) => count(v0.descriptors[0].len) },
  { key: "desc1", label: "Descriptors, photo B", detail: "256 bits each", has: (v0) => count(v0.descriptors[1].len) },
  { key: "matches", label: "Matches", detail: "pairs and distances", has: (v0) => count(v0.matches.len) },
  { key: "homography", label: "Homography", detail: "9 floats, bit for bit", has: (v0) => `${count(v0.homography.inliers)} inliers` },
  { key: "panorama", label: "Panorama", detail: "every RGB byte", has: (v0) => (v0.panorama ? `${count(v0.panorama.width * v0.panorama.height * 3)} bytes` : "none") },
];

const ICONS = {
  upload: '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>',
  download: '<path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  cross: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  swap: '<path d="M8 3 4 7l4 4"/><path d="M4 7h16"/><path d="m16 21 4-4-4-4"/><path d="M20 17H4"/>',
};

// Download formats. A browser that can't encode one gives PNG; the file is
// named after what it gave.
const FORMATS = [
  { value: "png", label: "PNG", mime: "image/png" },
  { value: "jpg", label: "JPG", mime: "image/jpeg", quality: 0.92 },
  { value: "webp", label: "WebP", mime: "image/webp", quality: 0.92 },
];
const EXTENSIONS = { "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp" };

const icon = (name) =>
  `<svg class="pano-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;

// A time: seconds from 1 s up, so that it fits under a band of the print.
const ms = (v) => {
  if (v == null || Number.isNaN(v)) return "n/a";
  if (v >= 1000) return `${(v / 1000).toFixed(2)}\u00a0s`;
  return v >= 100 ? `${Math.round(v)}\u00a0ms` : `${v.toFixed(1)}\u00a0ms`;
};
// A band's time, free to put its unit on a second line under a narrow band.
const bandTime = (v) => ms(v).replace("\u00a0", " ");
const count = (n) => n.toLocaleString("en");
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

let uid = 0;

export async function mountPanoramaDemo(root, options = {}) {
  // Options from the call, then from data- attributes of the root, then the defaults.
  const opt = { ...DEFAULTS, ...Object.fromEntries(Object.entries(root.dataset).filter(([k]) => k in DEFAULTS)), ...options };
  const folder = (base) => new URL(base.endsWith("/") ? base : `${base}/`, document.baseURI).href;
  opt.samples = folder(opt.samples);
  opt.thumbs = folder(opt.thumbs);
  opt.wasmUrl = new URL(opt.wasmUrl, document.baseURI).href;
  opt.workerUrl = new URL(opt.workerUrl, document.baseURI).href;
  const id = `pano${++uid}`;
  root.classList.add("pano");
  root.innerHTML = template(id, opt);
  const $ = (sel) => root.querySelector(sel);
  const ui = {
    device: $(".pano-device"),
    form: $(".pano-form"),
    run: $(".pano-run"),
    runLabel: $(".pano-run-label"),
    status: $(".pano-status"),
    work: $(".pano-work"),
    own: $(".pano-own"),
    files: [$(`#${id}-file-a`), $(`#${id}-file-b`)],
    fileNames: [$(`#${id}-name-a`), $(`#${id}-name-b`)],
    modes: root.querySelectorAll(`input[name="${id}-mode"]`),
    preview: $(".pano-preview"),
    previewImgs: root.querySelectorAll(".pano-preview img"),
    previewCaption: $(".pano-preview-caption"),
    print: $(".pano-print"),
    printWrap: $(".pano-print-wrap"),
    bands: $(".pano-bands"),
    labels: $(".pano-band-labels"),
    tablist: $(".pano-tablist"),
    tabs: root.querySelectorAll(".pano-tab"),
    views: root.querySelectorAll(".pano-view"),
    matchCanvas: $(".pano-matches"),
    caption: $(".pano-caption"),
    matchCaption: $(".pano-match-caption"),
    swap: $(".pano-swap"),
    exportBox: $(".pano-export"),
    trim: $(".pano-trim input"),
    trimBox: $(".pano-trim-box"),
    formats: root.querySelectorAll(`input[name="${id}-format"]`),
    download: $(".pano-download"),
    downloadLabel: $(".pano-download span"),
    empty: $(".pano-empty"),
    ladder: $(".pano-ladder tbody"),
    ladderNote: $(".pano-ladder-note"),
    verifySection: $(".pano-verify-section"),
    verify: $(".pano-verify"),
    timingSection: $(".pano-timing-section"),
    timing: $(".pano-timing"),
  };

  const state = {
    gpu: null,
    stitch: null,
    ports: null,
    worker: null,
    pending: new Map(),
    warm: {},
    runs: 0,
    busy: false,
    files: [null, null],
    previewUrls: [null, null],
    v0: null,
    rows: {},
    plan: [],
    swapped: false,
    trim: null,
    caption: "",
  };

  // ---- Start-up: the WebAssembly module, then the GPU ---------------------------
  setStatus("Loading the WebAssembly module…");
  try {
    state.stitch = await Stitch.create(await compileStitch(await fetch(opt.wasmUrl)));
  } catch (e) {
    setStatus(`Couldn't load the WebAssembly module (${e.message}). Reload the page to try again.`, "error");
    return;
  }
  state.gpu = await openGpu(state.stitch);
  describeDevice();
  renderLadder();
  showPreview();
  setStatus(state.gpu ? "Pick a scene and a size, then stitch." : "Pick a scene and a size, then stitch on the CPU.");
  ui.run.disabled = false;

  // ---- Controls ---------------------------------------------------------------------
  ui.form.addEventListener("change", (e) => {
    if (e.target.name === `${id}-scene`) {
      ui.own.hidden = e.target.value !== "own";
      if (!state.runs) showPreview();
    }
    if (e.target.name === `${id}-mode` && !state.busy) renderLadder();
  });
  ui.files.forEach((input, k) => {
    input.addEventListener("change", () => setFile(k, input.files[0] ?? null));
    const zone = input.closest(".pano-drop");
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("is-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("is-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("is-over");
      const files = [...(e.dataTransfer?.files ?? [])];
      if (files.length >= 2 && k === 0) {
        setFile(0, files[0]);
        setFile(1, files[1]);
      } else if (files[0]) {
        setFile(k, files[0]);
      }
    });
  });
  ui.tabs.forEach((tab) => tab.addEventListener("click", () => selectView(tab.dataset.view)));
  ui.tablist.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const tabs = [...ui.tabs];
    const step = e.key === "ArrowRight" ? 1 : tabs.length - 1;
    const next = tabs[(tabs.findIndex((t) => t.getAttribute("aria-selected") === "true") + step) % tabs.length];
    selectView(next.dataset.view);
    next.focus();
  });
  ui.download.addEventListener("click", download);
  ui.swap.addEventListener("click", swapPhotos);
  ui.trim.addEventListener("change", showTrim);
  ui.formats.forEach((input) => input.addEventListener("change", () => (ui.downloadLabel.textContent = `Download ${format().label}`)));
  ui.form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!state.busy) run();
  });

  function setFile(k, file) {
    state.files[k] = file;
    ui.fileNames[k].textContent = file ? file.name : "No photo chosen";
    ui.files[k].closest(".pano-drop").classList.toggle("has-file", !!file);
    if (state.previewUrls[k]) URL.revokeObjectURL(state.previewUrls[k]);
    state.previewUrls[k] = file ? URL.createObjectURL(file) : null;
    if (!state.runs) showPreview();
  }

  // The left photo becomes the right one and the other way round.
  function swapPhotos() {
    state.files.reverse();
    state.previewUrls.reverse();
    state.files.forEach((file, k) => {
      ui.fileNames[k].textContent = file ? file.name : "No photo chosen";
      ui.files[k].closest(".pano-drop").classList.toggle("has-file", !!file);
    });
    if (!state.runs) showPreview();
  }

  function selectView(view) {
    ui.tabs.forEach((t) => {
      const on = t.dataset.view === view;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
    });
    ui.views.forEach((v) => (v.hidden = v.dataset.view !== view));
  }

  function setStatus(text, kind = "info") {
    ui.status.textContent = text;
    ui.status.dataset.kind = kind;
  }

  // On a phone the form is one long column and the Stitch button stays pinned at the
  // bottom of the screen, so what a run shows can be off screen. These bring it in.
  const scrollBehavior = () => (reducedMotion() ? "auto" : "smooth");

  function revealStatus() {
    const r = ui.status.getBoundingClientRect();
    if (r.top < 0 || r.bottom > innerHeight) ui.status.scrollIntoView({ block: "nearest", behavior: scrollBehavior() });
  }

  // The print (or the reason there is none) comes after the form on a one-column
  // layout. Show it as it starts, unless the visitor has scrolled away from the form.
  function revealWork() {
    const work = ui.work.getBoundingClientRect();
    const button = ui.run.getBoundingClientRect();
    if (work.top > innerHeight * 0.6 && button.bottom > 0 && button.top < innerHeight) ui.work.scrollIntoView({ block: "start", behavior: scrollBehavior() });
  }

  function describeDevice() {
    if (state.gpu) {
      const info = state.gpu.info;
      // Safari reports "apple" as both vendor and architecture: name it once.
      const parts = [info.vendor, info.architecture].filter(Boolean);
      const raw = parts.filter((p, k) => parts.findIndex((q) => q.toLowerCase() === p.toLowerCase()) === k).join(" ") || info.description || "an unnamed adapter";
      const name = raw.charAt(0).toUpperCase() + raw.slice(1);
      ui.device.innerHTML = `<span class="pano-device-dot" data-kind="gpu" aria-hidden="true"></span><span><strong>WebGPU is on</strong> (${escapeHtml(name)}). Every version runs here.</span>`;
      ui.device.dataset.kind = "gpu";
    } else {
      ui.device.innerHTML =
        '<span class="pano-device-dot" data-kind="cpu" aria-hidden="true"></span><span><strong>No WebGPU in this browser,</strong> so only V0 runs, on the CPU. Recent Chrome, Edge and Safari, and Firefox on Windows, have it.</span>';
      ui.device.dataset.kind = "cpu";
      ui.modes.forEach((m) => (m.disabled = true));
    }
  }

  // The versions a run would use: all six, or V0 and V5; only V0 without WebGPU.
  function planFor() {
    if (!state.gpu) return ["v0"];
    const mode = [...ui.modes].find((m) => m.checked)?.value ?? "all";
    return mode === "all" ? ["v0", "v1", "v2", "v3", "v4", "v5"] : ["v0", "v5"];
  }

  // ---- Before a run: the two photos on the easel ----------------------------------------
  function showPreview() {
    const scene = new FormData(ui.form).get(`${id}-scene`);
    let srcs;
    let caption;
    if (scene === "own") {
      srcs = state.previewUrls;
      caption = srcs[0] && srcs[1] ? "Your two photos. They stay on this device." : "Choose two photos below the scenes. They stay on this device.";
    } else {
      const s = SCENES.find((x) => String(x.pair) === scene) ?? SCENES[0];
      srcs = [`${opt.thumbs}img${s.pair}.jpg`, `${opt.thumbs}img${s.pair + 1}.jpg`];
      caption = `${s.name}: photo A and photo B, overlapping by about a third.`;
    }
    ui.previewImgs.forEach((img, k) => {
      img.hidden = !srcs[k];
      if (srcs[k]) img.src = srcs[k];
    });
    ui.previewCaption.textContent = caption;
    ui.preview.hidden = false;
    ui.printWrap.hidden = true;
    ui.labels.hidden = true;
    ui.empty.hidden = true;
  }

  // ---- One run --------------------------------------------------------------------------
  async function run() {
    const data = new FormData(ui.form);
    const scene = data.get(`${id}-scene`);
    const size = SIZES.find((s) => String(s.edge) === data.get(`${id}-size`)) ?? SIZES[1];
    if (scene === "own" && (!state.files[0] || !state.files[1])) {
      setStatus("Choose two photos first: the left one and the right one, overlapping by about a third.", "error");
      (state.files[0] ? ui.files[1] : ui.files[0]).focus({ preventScroll: true });
      revealStatus();
      return;
    }
    setBusy(true);
    const plan = planFor();
    state.plan = plan;
    try {
      setStatus("Loading the photos…");
      const sources = scene === "own" ? state.files : [1, 2].map((k) => `${opt.samples}${size.folder}/img${Number(scene) + k - 1}.jpg`);
      let [a, b] = await Promise.all(sources.map((s) => loadPixels(s, size.edge)));
      checkFits(a, b);

      state.rows = Object.fromEntries(plan.map((v) => [v, { state: "pending" }]));
      renderLadder();
      clearResults();
      ++state.runs;

      // V0 first: it is the reference every other version is checked against.
      setRow("v0", { state: "running" });
      setStatus(`V0 is stitching ${a.width}×${a.height} and ${b.width}×${b.height} on one CPU core…`);
      let v0 = await runV0(a, b);
      // The pipeline maps photo B onto photo A, and some pairs only work left
      // to right. When yours don't in the order given, V0 tries the other.
      state.swapped = false;
      if (!v0.panorama && scene === "own") {
        setStatus("No panorama in this order. V0 is trying the photos the other way round…");
        const other = await runV0(b, a);
        if (other.panorama) {
          [a, b] = [b, a];
          v0 = other;
          state.swapped = true;
          swapPhotos();
        }
      }
      const sizeKey = `${a.width}x${a.height} ${b.width}x${b.height}`;
      state.v0 = v0;
      setRow("v0", { state: "done", total: v0.total });
      startPrint(plan, v0);
      if (v0.panorama) developBand(0, v0.panorama, true);

      for (const [k, version] of plan.entries()) {
        if (version === "v0") continue;
        setRow(version, { state: "running" });
        setStatus(`${byId[version].name} is stitching on the GPU…`);
        const r = await runGpu(version, a, b, sizeKey);
        const checks = verify(r, v0);
        setRow(version, { state: checks.every((c) => c.ok) ? "done" : "differs", total: r.total, counters: r.counters, checks });
        if (r.panorama) developBand(k, r.panorama, checks.find((c) => c.key === "panorama")?.ok ?? false);
        r.panorama?.release?.();
        r.panorama = null;
        if (version === "v5") state.v5 = r;
        renderVerify();
      }
      finishPrint();
      drawMatches(a, b, v0);
      renderTiming();
      setStatus(doneMessage(), Object.values(state.rows).some((r) => r.state === "differs") ? "error" : "success");
    } catch (e) {
      console.error(e);
      for (const [v, row] of Object.entries(state.rows)) if (["running", "warming", "pending"].includes(row.state)) setRow(v, { state: "failed" });
      if (state.gpu?.lost) {
        state.gpu = null;
        state.ports = null;
        state.warm = {};
        describeDevice();
      }
      setStatus(`Couldn't stitch: ${e.message}.`, "error");
      revealStatus();
    } finally {
      setBusy(false);
    }
  }

  function doneMessage() {
    const v0 = state.rows.v0;
    if (!state.v0.panorama) return "No panorama: fewer than 12 matches agree on one homography. Use two photos taken from the same spot that overlap by about a third.";
    const swapped = state.swapped ? "Your photos were right to left, so they were swapped. " : "";
    const gpu = state.plan.filter((v) => v !== "v0");
    if (!gpu.length) return `${swapped}Stitched by V0 on one CPU core in ${ms(v0.total)}.`;
    const differs = gpu.filter((v) => state.rows[v].state === "differs");
    if (differs.length) return `${swapped}${differs.map((v) => byId[v].name).join(", ")} differed from V0. Please report it with your browser and GPU.`;
    const fastest = gpu.reduce((best, v) => (state.rows[v].total < state.rows[best].total ? v : best), gpu[0]);
    const who = gpu.length === 1 ? `V0 and ${byId[gpu[0]].name}` : `all ${gpu.length + 1} versions`;
    return `${swapped}Stitched by ${who}, every result identical to V0's. ${byId[fastest].name} took ${ms(state.rows[fastest].total)}, V0 ${ms(v0.total)}.`;
  }

  function setBusy(busy) {
    state.busy = busy;
    ui.run.disabled = busy;
    ui.run.setAttribute("aria-busy", String(busy));
    ui.swap.disabled = busy;
    ui.runLabel.textContent = busy ? "Stitching…" : state.runs > 0 ? "Stitch again" : "Stitch";
    root.querySelectorAll(".pano-form input").forEach((el) => (el.disabled = busy || (el.name === `${id}-mode` && !state.gpu)));
  }

  // The GPU's buffers have size limits; a pair too large for them fails early
  // with a message instead of a device error.
  function checkFits(a, b) {
    if (!state.gpu) return;
    const limit = state.gpu.device.limits.maxStorageBufferBindingSize;
    // V1's largest buffer is a score per pixel of the photo.
    const need = Math.max(largestBuffer(state.stitch.params, a, b), ...[a, b].map((img) => img.width * img.height * 8));
    if (need > limit) throw new Error(`these photos need ${Math.ceil(need / 2 ** 20)} MiB GPU buffers and this GPU allows ${Math.floor(limit / 2 ** 20)} MiB; pick a smaller size`);
  }

  function runV0(a, b) {
    if (!state.worker) {
      state.worker = new Worker(opt.workerUrl, { type: "module" });
      state.worker.onmessage = ({ data }) => {
        const p = state.pending.get(data.id);
        state.pending.delete(data.id);
        if (data.error) p.reject(new Error(data.error));
        else p.resolve(data.result);
      };
      state.worker.onerror = (e) => {
        for (const p of state.pending.values()) p.reject(new Error(e.message || "the CPU worker stopped"));
        state.pending.clear();
        state.worker = null;
      };
    }
    const job = ++uid;
    return new Promise((resolve, reject) => {
      state.pending.set(job, { resolve, reject });
      state.worker.postMessage({ id: job, wasmUrl: String(opt.wasmUrl), a: { ...a, rgba: a.rgba.slice() }, b: { ...b, rgba: b.rgba.slice() } });
    });
  }

  // A GPU version's run: a first, untimed one whenever the photos' size
  // changed (it compiles kernels and creates buffers), then the timed one.
  async function runGpu(version, a, b, sizeKey) {
    const warm = state.warm[version] === sizeKey;
    if (version === "v5") {
      const stitcher = state.gpu.stitcher;
      const placed = [stitcher.placeInput(a), stitcher.placeInput(b)];
      try {
        if (!warm) {
          setRow(version, { state: "warming" });
          (await stitcher.run(placed[0], placed[1])).panorama?.release?.();
          state.warm[version] = sizeKey;
          setRow(version, { state: "running" });
        }
        const r = await stitcher.run(placed[0], placed[1]);
        // Its keypoints, matches and descriptors, for the comparison with V0:
        // read after the run, outside its time.
        r.descriptors = (await stitcher.readDiagnostics()).descriptors;
        return collect(r);
      } finally {
        for (const img of placed) stitcher.releaseInput(img);
      }
    }
    if (!state.ports) {
      setRow(version, { state: "warming" });
      setStatus("Compiling the kernels of V1 to V4…");
      state.ports = await CudaPorts.create(state.gpu.device, state.stitch);
    }
    const ports = state.ports;
    const inputs = [ports.placeInput(version, a), ports.placeInput(version, b)];
    try {
      if (!warm) {
        setRow(version, { state: "warming" });
        ports.trim(version);
        (await ports.run(version, inputs[0], inputs[1])).panorama?.release?.();
        state.warm[version] = sizeKey;
        setRow(version, { state: "running" });
      }
      return collect(await ports.run(version, inputs[0], inputs[1], { descriptors: true }));
    } finally {
      for (const img of inputs) ports.releaseInput(img);
    }
  }

  // A run's results, copied out of the WebAssembly module before the next run.
  function collect(r) {
    const s = state.stitch;
    return {
      total: r.total,
      counters: r.counters,
      projection: r.projection,
      panorama: r.panorama,
      descriptors: r.descriptors,
      keypoints: [s.keypoints("gpu", 0), s.keypoints("gpu", 1)],
      matches: s.matches("gpu"),
      homography: s.homography("gpu"),
      times: r.times,
      cpu: r.cpu,
    };
  }

  // ---- Checking a version against V0 -------------------------------------------------------
  function verify(r, v0) {
    const size = v0.keypointSize;
    const fields = (bytes, len) => {
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const out = [];
      for (let i = 0; i < len; ++i) out.push(`${view.getInt32(i * size, true)},${view.getInt32(i * size + 4, true)},${view.getInt32(i * size + 8, true)},${view.getBigInt64(i * size + 16, true)}`);
      return out;
    };
    const sameList = (p, q) => p.length === q.length && p.every((v, i) => v === q[i]);
    const sameBytes = (p, q) => {
      if (p.length !== q.length) return false;
      for (let i = 0; i < p.length; ++i) if (p[i] !== q[i]) return false;
      return true;
    };
    const checks = [];
    for (let i = 0; i < 2; ++i) {
      const ok = sameList(fields(r.keypoints[i].bytes, r.keypoints[i].len), fields(v0.keypoints[i].bytes, v0.keypoints[i].len));
      checks.push({ key: `kp${i}`, ok, note: ok ? count(v0.keypoints[i].len) : `${count(r.keypoints[i].len)} against ${count(v0.keypoints[i].len)}` });
    }
    for (let i = 0; i < 2; ++i) {
      const ok = sameBytes(r.descriptors[i], v0.descriptors[i].bytes);
      checks.push({ key: `desc${i}`, ok, note: count(v0.descriptors[i].len) });
    }
    const okM = sameBytes(r.matches.bytes, v0.matches.bytes);
    checks.push({ key: "matches", ok: okM, note: okM ? count(v0.matches.len) : `${count(r.matches.len)} against ${count(v0.matches.len)}` });
    const okH = r.homography.inliers === v0.homography.inliers && JSON.stringify(r.homography.h) === JSON.stringify(v0.homography.h);
    checks.push({ key: "homography", ok: okH, note: `${count(v0.homography.inliers)} inliers` });
    const p = r.panorama;
    const q = v0.panorama;
    if (p && q) {
      if (p.width !== q.width || p.height !== q.height) {
        checks.push({ key: "panorama", ok: false, note: `${p.width}×${p.height} against ${q.width}×${q.height}` });
      } else {
        let differing = 0;
        let largest = 0;
        const n = p.width * p.height;
        for (let i = 0, j = 0; i < n; ++i, j += 3) {
          for (let c = 0; c < 3; ++c) {
            const d = Math.abs(p.rgba[i * 4 + c] - q.rgb[j + c]);
            if (d) {
              ++differing;
              if (d > largest) largest = d;
            }
          }
        }
        checks.push({
          key: "panorama",
          ok: differing === 0,
          note: differing === 0 ? `${count(n * 3)} bytes` : `${count(differing)} of ${count(n * 3)} bytes differ, by up to ${largest}`,
        });
      }
    } else if (p || q) {
      checks.push({ key: "panorama", ok: false, note: p ? "only this version made one" : "only V0 made one" });
    }
    return checks;
  }

  // ---- The ladder -------------------------------------------------------------------------
  function setRow(version, values) {
    state.rows[version] = { ...state.rows[version], ...values };
    renderLadder();
  }

  function renderLadder() {
    const ran = state.busy || state.runs > 0 ? state.plan : planFor();
    const v0 = state.rows.v0?.total;
    const totals = Object.values(state.rows).map((r) => r.total ?? 0);
    const max = Math.max(1, ...totals);
    ui.ladder.innerHTML = VERSIONS.map((v) => {
      const row = state.rows[v.id] ?? {};
      const inPlan = ran.includes(v.id);
      const rowState = !inPlan ? (state.gpu || v.id === "v0" ? "skipped" : "unavailable") : (row.state ?? "idle");
      const timeCell = (() => {
        if (row.total != null) return ms(row.total);
        switch (rowState) {
          case "running":
            return "Running…";
          case "warming":
            return "Warming up…";
          case "pending":
            return "Waiting";
          case "failed":
            return "Failed";
          case "unavailable":
            return "Needs WebGPU";
          case "skipped":
            return "Not run";
          default:
            return "–";
        }
      })();
      const speedup = row.total != null && v0 != null ? (v.id === "v0" ? "1.0×" : `${(v0 / row.total).toFixed(1)}×`) : "";
      const bar = row.total != null ? `<span class="pano-bar" style="--w:${Math.max(0.6, (100 * row.total) / max).toFixed(2)}%"></span>` : `<span class="pano-bar-slot"></span>`;
      const c = row.counters;
      const counter = (n) => (v.id === "v0" ? (row.total != null ? '<span class="pano-na">–<span class="pano-sr">V0 runs on the CPU only</span></span>' : "") : c ? count(n) : "");
      const mark = (() => {
        if (v.id === "v0") return row.total != null ? '<span class="pano-mark" data-kind="reference">Reference</span>' : "";
        if (rowState === "done") return `<span class="pano-mark" data-kind="same">${icon("check")}<span>Identical</span></span>`;
        if (rowState === "differs") return `<span class="pano-mark" data-kind="differs">${icon("cross")}<span>Differs</span></span>`;
        return "";
      })();
      return `<tr data-state="${rowState}">
        <th scope="row"><div class="pano-vhead"><span class="pano-vname">${v.name}</span><span class="pano-vchange">${v.change}</span><span class="pano-vorigin">${v.origin}</span></div></th>
        <td class="pano-num pano-time">${timeCell}</td>
        <td class="pano-num pano-speed">${speedup}</td>
        <td class="pano-barcell" aria-hidden="true">${bar}</td>
        <td class="pano-num" data-label="Launches">${counter(c?.launches)}</td>
        <td class="pano-num" data-label="Waits">${counter(c?.waits)}</td>
        <td class="pano-num" data-label="Buffers">${counter(c?.allocations)}</td>
        <td class="pano-checkcell">${mark}</td>
      </tr>`;
    }).join("");
    ui.ladderNote.hidden = !state.runs;
  }

  // ---- The print: one band from each version ----------------------------------------------
  function clearResults() {
    ui.preview.hidden = true;
    ui.printWrap.hidden = true;
    ui.labels.hidden = true;
    ui.empty.hidden = true;
    ui.tablist.hidden = true;
    ui.exportBox.hidden = true;
    ui.trimBox.hidden = true;
    state.trim = null;
    state.caption = "";
    ui.caption.textContent = "";
    ui.verifySection.hidden = true;
    ui.timingSection.hidden = true;
    state.v5 = null;
    state.bands = null;
    selectView("panorama");
  }

  function startPrint(versions, v0) {
    const p = v0.panorama;
    if (!p) {
      ui.empty.hidden = false;
      revealWork();
      return;
    }
    const canvas = ui.print;
    canvas.width = p.width;
    canvas.height = p.height;
    canvas.getContext("2d").clearRect(0, 0, p.width, p.height);
    state.bands = versions.map((v, k) => {
      const x0 = Math.round((k * p.width) / versions.length);
      const x1 = Math.round(((k + 1) * p.width) / versions.length);
      return { version: v, x0, x1 };
    });
    const pct = (x) => `${((100 * x) / p.width).toFixed(4)}%`;
    ui.bands.innerHTML = state.bands.map((b) => `<span class="pano-band" style="left:${pct(b.x0)};width:${pct(b.x1 - b.x0)}"></span>`).join("");
    ui.labels.innerHTML = state.bands
      .map((b) => `<li class="pano-band-label" style="width:${pct(b.x1 - b.x0)}"><b>${byId[b.version].name}</b> <span class="pano-band-time"></span></li>`)
      .join("");
    ui.printWrap.classList.remove("is-seamless");
    ui.printWrap.hidden = false;
    ui.labels.hidden = versions.length < 2;
    ui.tablist.hidden = false;
    state.caption = `${p.width} × ${p.height} px, ${v0.projection} projection. Each band is one version's own output, developed when it finished.`;
    ui.caption.textContent = state.caption;
    canvas.setAttribute("aria-label", `Panorama of the two photos, ${p.width} by ${p.height} pixels, made of ${versions.length} bands, one from each version.`);
    revealWork();
  }

  // Copies band k of a panorama (RGBA or V0's RGB) into the print, then lets it develop.
  function developBand(k, pixels, same) {
    const band = state.bands?.[k];
    if (!band) return;
    const canvas = ui.print;
    const w = band.x1 - band.x0;
    const h = Math.min(canvas.height, pixels.height);
    if (w > 0 && h > 0 && pixels.width >= band.x1) {
      const image = new ImageData(w, h);
      const out = image.data;
      const src = pixels.rgba ?? pixels.rgb;
      const step = pixels.rgba ? 4 : 3;
      for (let y = 0; y < h; ++y) {
        let i = (y * pixels.width + band.x0) * step;
        let o = y * w * 4;
        for (let x = 0; x < w; ++x, i += step, o += 4) {
          out[o] = src[i];
          out[o + 1] = src[i + 1];
          out[o + 2] = src[i + 2];
          out[o + 3] = 255;
        }
      }
      canvas.getContext("2d").putImageData(image, band.x0, 0);
    }
    const overlay = ui.bands.children[k];
    const label = ui.labels.children[k];
    overlay.classList.toggle("is-different", !same);
    label.classList.toggle("is-different", !same);
    label.querySelector(".pano-band-time").textContent = bandTime(state.rows[band.version]?.total ?? (band.version === "v0" ? state.v0.total : null));
    requestAnimationFrame(() => overlay.classList.add("is-developed"));
  }

  function finishPrint() {
    if (!state.v0.panorama) return;
    // Times are known now for every band.
    state.bands.forEach((b, k) => (ui.labels.children[k].querySelector(".pano-band-time").textContent = bandTime(state.rows[b.version]?.total)));
    const seamless = state.plan.every((v) => state.rows[v].state === "done");
    if (seamless && state.plan.length > 1) setTimeout(() => ui.printWrap.classList.add("is-seamless"), reducedMotion() ? 0 : 700);
    ui.exportBox.hidden = false;
    showTrim();
  }

  const format = () => FORMATS.find((f) => f.value === [...ui.formats].find((i) => i.checked)?.value) ?? FORMATS[0];

  // The part of the panorama that both photos leave no gap in: the largest
  // rectangle without an empty pixel. Empty pixels are black, but so are the
  // darkest parts of a photo: a black pixel counts as empty only when black
  // pixels join it to the canvas edge.
  function coveredRect(p) {
    const { width: w, height: h, rgb } = p;
    const n = w * h;
    const empty = new Uint8Array(n);
    const stack = new Int32Array(n);
    let top = 0;
    const visit = (i) => {
      if (!empty[i] && !rgb[3 * i] && !rgb[3 * i + 1] && !rgb[3 * i + 2]) {
        empty[i] = 1;
        stack[top++] = i;
      }
    };
    for (let x = 0; x < w; ++x) visit(x), visit((h - 1) * w + x);
    for (let y = 0; y < h; ++y) visit(y * w), visit(y * w + w - 1);
    while (top) {
      const i = stack[--top];
      const x = i % w;
      if (x > 0) visit(i - 1);
      if (x < w - 1) visit(i + 1);
      if (i >= w) visit(i - w);
      if (i < n - w) visit(i + w);
    }
    // Row by row: the height of the filled run ending at each pixel, and the
    // largest rectangle under that histogram, with a stack of rising heights.
    const height = new Int32Array(w);
    const rising = new Int32Array(w + 1);
    let best = { x: 0, y: 0, width: w, height: h, area: 0 };
    for (let y = 0; y < h; ++y) {
      for (let x = 0; x < w; ++x) height[x] = empty[y * w + x] ? 0 : height[x] + 1;
      let sp = 0;
      for (let x = 0; x <= w; ++x) {
        const hx = x < w ? height[x] : 0;
        while (sp && height[rising[sp - 1]] >= hx) {
          const hh = height[rising[--sp]];
          const x0 = sp ? rising[sp - 1] + 1 : 0;
          if (hh * (x - x0) > best.area) best = { x: x0, y: y - hh + 1, width: x - x0, height: hh, area: hh * (x - x0) };
        }
        rising[sp++] = x;
      }
    }
    return best.area ? best : { x: 0, y: 0, width: w, height: h };
  }

  // The trim on the print, and its size in the caption.
  function showTrim() {
    const p = state.v0?.panorama;
    if (!p || ui.exportBox.hidden) return;
    if (ui.trim.checked && !state.trim) state.trim = coveredRect(p);
    const r = ui.trim.checked ? state.trim : null;
    ui.trimBox.hidden = !r;
    if (r) {
      const pct = (v, of) => `${((100 * v) / of).toFixed(4)}%`;
      Object.assign(ui.trimBox.style, { left: pct(r.x, p.width), top: pct(r.y, p.height), width: pct(r.width, p.width), height: pct(r.height, p.height) });
    }
    ui.caption.textContent = r ? `${state.caption} Trimmed to ${r.width} × ${r.height} px.` : state.caption;
  }

  // The panorama in the chosen format, trimmed or whole: the print when every
  // band is identical, else V0's.
  function download() {
    const p = state.v0?.panorama;
    if (!p) return;
    const seamless = state.plan.every((v) => state.rows[v].state === "done");
    let canvas = ui.print;
    if (!seamless) {
      canvas = document.createElement("canvas");
      canvas.width = p.width;
      canvas.height = p.height;
      const image = new ImageData(p.width, p.height);
      for (let i = 0, j = 0; i < p.width * p.height; ++i, j += 3) {
        image.data[i * 4] = p.rgb[j];
        image.data[i * 4 + 1] = p.rgb[j + 1];
        image.data[i * 4 + 2] = p.rgb[j + 2];
        image.data[i * 4 + 3] = 255;
      }
      canvas.getContext("2d").putImageData(image, 0, 0);
    }
    const r = ui.trim.checked && state.trim ? state.trim : { x: 0, y: 0, width: p.width, height: p.height };
    if (r.width !== p.width || r.height !== p.height) {
      const whole = canvas;
      canvas = document.createElement("canvas");
      canvas.width = r.width;
      canvas.height = r.height;
      canvas.getContext("2d").drawImage(whole, r.x, r.y, r.width, r.height, 0, 0, r.width, r.height);
    }
    const f = format();
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = Object.assign(document.createElement("a"), { href: url, download: `panorama-${r.width}x${r.height}.${EXTENSIONS[blob.type] ?? "png"}` });
        document.body.append(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 10_000);
      },
      f.mime,
      f.quality,
    );
  }

  // ---- Keypoints and matches ----------------------------------------------------------------
  // Both photos side by side. Each keypoint is a dot whose size follows its
  // Harris score's rank in its photo, on one fixed ramp; each match is a line:
  // solid for the matches the homography explains (within the inlier
  // threshold), dashed for the rest. V0's results, which every version shares.
  function drawMatches(a, b, v0) {
    const P = state.stitch.params;
    const canvas = ui.matchCanvas;
    const width = Math.min(2400, a.width + b.width);
    const scale = width / (a.width + b.width);
    const height = Math.round(Math.max(a.height, b.height) * scale);
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    const style = getComputedStyle(root);
    const inlier = style.getPropertyValue("--pano-inlier").trim() || "#f2c318";
    const outlier = style.getPropertyValue("--pano-outlier").trim() || "#ff5a4e";
    const dot = style.getPropertyValue("--pano-dot").trim() || "#ffffff";
    const tile = (img) => {
      const c = new OffscreenCanvas(img.width, img.height);
      c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(img.rgba.buffer, img.rgba.byteOffset, img.rgba.byteLength), img.width, img.height), 0, 0);
      return c;
    };
    ctx.drawImage(tile(a), 0, 0, a.width * scale, a.height * scale);
    ctx.drawImage(tile(b), a.width * scale, 0, b.width * scale, b.height * scale);
    // Darken the photos a little so that the marks read on bright skies.
    ctx.fillStyle = "rgba(0, 0, 0, 0.28)";
    ctx.fillRect(0, 0, width, height);

    const size = v0.keypointSize;
    const points = v0.keypoints.map(({ bytes, len }) => {
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const list = [];
      for (let i = 0; i < len; ++i) {
        const level = view.getInt32(i * size + 8, true);
        const s = P.levelScale[level];
        list.push({ x: (view.getInt32(i * size, true) + 0.5) * s - 0.5, y: (view.getInt32(i * size + 4, true) + 0.5) * s - 0.5, score: view.getBigInt64(i * size + 16, true) });
      }
      // Rank by score, strongest first: radius from 3.2 down to 1 px.
      const order = list.map((_, i) => i).sort((i, j) => (list[j].score > list[i].score ? 1 : list[j].score < list[i].score ? -1 : 0));
      order.forEach((i, rank) => (list[i].r = 1 + 2.2 * (1 - rank / Math.max(1, list.length - 1)) ** 2));
      return list;
    });
    const unit = Math.max(1, width / 1600);
    ctx.fillStyle = dot;
    points.forEach((list, k) => {
      const dx = k ? a.width * scale : 0;
      ctx.beginPath();
      for (const p of list) {
        ctx.moveTo(dx + p.x * scale + p.r * unit, p.y * scale);
        ctx.arc(dx + p.x * scale, p.y * scale, p.r * unit, 0, 2 * Math.PI);
      }
      ctx.fill();
    });

    const h = v0.homography.h;
    const view = new DataView(v0.matches.bytes.buffer, v0.matches.bytes.byteOffset, v0.matches.bytes.byteLength);
    let inliers = 0;
    const lines = { in: [], out: [] };
    for (let i = 0; i < v0.matches.len; ++i) {
      const pa = points[0][view.getUint32(i * 12, true)];
      const pb = points[1][view.getUint32(i * 12 + 4, true)];
      let good = false;
      if (h) {
        const w = h[6] * pb.x + h[7] * pb.y + h[8];
        if (w > 0) good = Math.hypot((h[0] * pb.x + h[1] * pb.y + h[2]) / w - pa.x, (h[3] * pb.x + h[4] * pb.y + h[5]) / w - pa.y) <= P.inlierThreshold;
      }
      if (good) ++inliers;
      (good ? lines.in : lines.out).push([pa.x * scale, pa.y * scale, a.width * scale + pb.x * scale, pb.y * scale]);
    }
    ctx.lineWidth = unit;
    for (const [kind, color] of [
      ["out", outlier],
      ["in", inlier],
    ]) {
      ctx.strokeStyle = color;
      ctx.globalAlpha = kind === "in" ? 0.7 : 0.85;
      ctx.setLineDash(kind === "in" ? [] : [6 * unit, 4 * unit]);
      ctx.beginPath();
      for (const [x0, y0, x1, y1] of lines[kind]) {
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    const n = points.map((l) => l.length);
    ui.matchCaption.textContent = `${count(n[0])} and ${count(n[1])} keypoints (dots, larger for a stronger corner), ${count(v0.matches.len)} matches (lines). ${count(inliers)} agree with the homography within ${P.inlierThreshold} px (solid); the other ${count(v0.matches.len - inliers)} don't (dashed). The same for every version.`;
    canvas.setAttribute("aria-label", ui.matchCaption.textContent);
  }

  // ---- Checked against V0 -----------------------------------------------------------------
  function renderVerify() {
    const gpu = state.plan.filter((v) => v !== "v0" && state.rows[v]?.checks);
    if (!gpu.length) return;
    const head = gpu.map((v) => `<th scope="col" class="pano-c">${byId[v].name}</th>`).join("");
    const body = CHECKS.map((c) => {
      const cells = gpu
        .map((v) => {
          const r = state.rows[v].checks.find((x) => x.key === c.key);
          if (!r) return '<td class="pano-c">–</td>';
          return `<td class="pano-c" data-kind="${r.ok ? "same" : "differs"}">${icon(r.ok ? "check" : "cross")}<span class="pano-sr">${r.ok ? "identical" : `differs: ${r.note}`}</span></td>`;
        })
        .join("");
      return `<tr><th scope="row"><span class="pano-stage">${c.label}</span><span class="pano-detail">${c.detail}</span></th><td class="pano-num pano-count">${c.has(state.v0)}</td>${cells}</tr>`;
    }).join("");
    ui.verify.innerHTML = `<div class="pano-scroll"><table class="pano-table pano-matrix">
      <caption class="pano-sr">Each GPU version's results compared with V0's</caption>
      <thead><tr><th scope="col">Result</th><th scope="col" class="pano-num">V0 has</th>${head}</tr></thead>
      <tbody>${body}</tbody></table></div>`;
    ui.verifySection.hidden = false;
  }

  // ---- Where V5's time goes ---------------------------------------------------------------
  function renderTiming() {
    const v0 = state.v0;
    const gpu = state.v5;
    if (!gpu) {
      ui.timingSection.hidden = true;
      return;
    }
    const gpuStage = gpuStageTimes(gpu);
    const rows = STAGE_ROWS.map((row, i) => ({ ...row, v0: v0.ms[i], gpu: gpuStage[row.key] ?? null }));
    const overhead = gpuStage.measured ? Math.max(0, gpu.total - Object.values(gpuStage.values).reduce((s, v) => s + v, 0)) : null;
    const max = Math.max(1, ...rows.flatMap((r) => [r.v0 ?? 0, r.gpu?.ms ?? 0]), overhead ?? 0);
    const width = (v) => `${Math.max(0.4, (100 * v) / max).toFixed(2)}%`;
    const bars = (cpu, g) =>
      `<td class="pano-bars" aria-hidden="true">${cpu == null ? "" : `<span class="pano-sbar pano-sbar--cpu" style="--w:${width(cpu)}"></span>`}${g == null ? "" : `<span class="pano-sbar pano-sbar--gpu" style="--w:${width(g)}"></span>`}</td>`;
    const num = (v) => `<td class="pano-num">${v == null ? "–" : ms(v)}</td>`;
    const body = rows
      .map((r) => {
        const where = r.gpu?.cpu ? ` <span class="pano-tag" title="${r.gpu.cpu.why}">${r.gpu.cpu.tag}</span>` : "";
        return `<tr><th scope="row"><span class="pano-stage">${r.label}${where}</span><span class="pano-detail">${r.detail}</span></th>${num(r.v0)}${num(r.gpu ? r.gpu.ms : null)}${bars(r.v0, r.gpu ? r.gpu.ms : null)}</tr>`;
      })
      .join("");
    const overheadRow = `<tr><th scope="row"><span class="pano-stage">Transfers and waiting</span><span class="pano-detail">uploads, reads, CPU and GPU waiting on each other</span></th><td class="pano-num">–</td>${num(overhead)}${bars(null, overhead)}</tr>`;
    const note = gpuStage.measured ? "" : '<p class="pano-muted">This browser doesn\u2019t expose GPU timestamps, so V5\u2019s GPU stages can\u2019t be timed one by one; its total is measured.</p>';
    ui.timing.innerHTML = `<div class="pano-scroll"><table class="pano-table pano-stages">
      <caption class="pano-sr">Time per stage, in milliseconds, for V0 and V5</caption>
      <thead><tr><th scope="col">Stage</th><th scope="col" class="pano-num"><span class="pano-key pano-key--cpu"></span>V0</th><th scope="col" class="pano-num"><span class="pano-key pano-key--gpu"></span>V5</th><th scope="col"><span class="pano-sr">Bars on one scale</span></th></tr></thead>
      <tbody>${body}${overheadRow}</tbody>
      <tfoot><tr><th scope="row">Total</th><td class="pano-num">${ms(v0.total)}</td><td class="pano-num">${ms(gpu.total)}</td><td></td></tr></tfoot>
    </table></div>${note}`;
    ui.timingSection.hidden = false;
  }

  // V5's time per stage: its GPU passes (summed over both images) plus the
  // steps it runs in WebAssembly. cpu, when set, tags the stage and says why.
  function gpuStageTimes(gpu) {
    const passes = gpu.times?.gpu ?? [];
    const measured = passes.length > 0;
    const sum = (n) => passes.filter((p) => p.label.startsWith(n)).reduce((s, p) => s + p.ms, 0);
    const values = {};
    const out = { measured, values };
    const put = (key, v, cpu = null) => {
      values[key] = v;
      out[key] = { ms: v, cpu };
    };
    if (measured) {
      put("preprocess", sum("1"));
      put("detect", sum("2"));
      put("describe", sum("3"));
      put("match", sum("4"));
      put("ransac", sum("5") + gpu.cpu.refine, { tag: "+\u00a0CPU", why: "The 2000 hypotheses run on the GPU; the refit on the best one\u2019s inliers runs in WebAssembly" });
      put("warp", sum("6"));
    }
    put("setup", gpu.cpu.setup, { tag: "CPU", why: "V5 runs this step in WebAssembly" });
    return out;
  }
}

// ---- WebGPU -----------------------------------------------------------------------------

async function openGpu(stitch) {
  if (!navigator.gpu) return null;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    const features = ["timestamp-query"].filter((f) => adapter.features.has(f));
    const device = await adapter.requestDevice({
      requiredFeatures: features,
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    const gpu = { adapter, device, info: adapter.info ?? {}, timestamps: features.includes("timestamp-query"), lost: false };
    device.lost.then(() => (gpu.lost = true));
    gpu.stitcher = await GpuStitcher.create(device, stitch);
    return gpu;
  } catch (e) {
    console.warn("WebGPU is present but couldn't start:", e);
    return null;
  }
}

// ---- Markup -------------------------------------------------------------------------------

function template(id, opt) {
  const scenes = SCENES.map(
    (s, k) => `
      <label class="pano-scene">
        <input type="radio" name="${id}-scene" value="${s.pair}" ${k === 0 ? "checked" : ""}>
        <span class="pano-thumbs" aria-hidden="true">
          <img src="${opt.thumbs}img${s.pair}.jpg" alt="" width="160" height="90" loading="lazy" decoding="async">
          <img src="${opt.thumbs}img${s.pair + 1}.jpg" alt="" width="160" height="90" loading="lazy" decoding="async">
        </span>
        <span class="pano-scene-text"><span class="pano-scene-name">${s.name}</span><span class="pano-scene-note">${s.note}</span></span>
      </label>`,
  ).join("");
  const sizes = SIZES.map(
    (s, k) =>
      `<label class="pano-chip"><input type="radio" name="${id}-size" value="${s.edge}" ${k === 1 ? "checked" : ""}><span><b>${s.label}</b> ${s.note}</span></label>`,
  ).join("");
  const drop = (k, side) => `
    <label class="pano-drop" for="${id}-file-${k}">
      ${icon("upload")}
      <span class="pano-drop-title">${side} photo</span>
      <span class="pano-drop-name" id="${id}-name-${k}">No photo chosen</span>
      <input class="pano-file" type="file" id="${id}-file-${k}" accept="image/*" aria-describedby="${id}-own-help">
    </label>`;
  const credits = SCENES.map(
    (s) => `<li>${s.name}: photos by ${s.credit[0]}, ${s.credit[1]}, <a href="${s.credit[2]}" rel="noopener">Wikimedia Commons</a>.</li>`,
  ).join("");
  return `
  <div class="pano-desk">
    <form class="pano-form" novalidate>
      <p class="pano-device" role="note">Checking for WebGPU…</p>
      <fieldset class="pano-field">
        <legend class="pano-legend">Scene</legend>
        <div class="pano-scenes">
          ${scenes}
          <label class="pano-scene pano-scene--own">
            <input type="radio" name="${id}-scene" value="own">
            <span class="pano-own-art" aria-hidden="true">${icon("upload")}</span>
            <span class="pano-scene-text"><span class="pano-scene-name">Your own photos</span><span class="pano-scene-note">Never uploaded; they stay here</span></span>
          </label>
        </div>
        <div class="pano-own" hidden>
          <p class="pano-help" id="${id}-own-help">Two shots from the same spot, turning the camera between them so that they overlap by about a third. Left first; you can drop both files on the left box. If they turn out to be the wrong way round, they are swapped for you.</p>
          <div class="pano-drops">${drop("a", "Left")}${drop("b", "Right")}</div>
          <button type="button" class="pano-swap">${icon("swap")}<span>Swap left and right</span></button>
        </div>
      </fieldset>
      <fieldset class="pano-field">
        <legend class="pano-legend">Long edge</legend>
        <div class="pano-chips">${sizes}</div>
      </fieldset>
      <fieldset class="pano-field">
        <legend class="pano-legend">Versions</legend>
        <div class="pano-modes">
          <label class="pano-mode"><input type="radio" name="${id}-mode" value="all" checked><span><b>All six</b> V0 to V5</span></label>
          <label class="pano-mode"><input type="radio" name="${id}-mode" value="quick"><span><b>Quick</b> V0 and V5</span></label>
        </div>
      </fieldset>
      <button type="submit" class="pano-run" disabled><span class="pano-run-label">Stitch</span></button>
      <p class="pano-status" role="status" aria-live="polite"></p>
    </form>

    <div class="pano-work">
      <div class="pano-tablist" role="tablist" aria-label="Result view" hidden>
        <button type="button" class="pano-tab" role="tab" id="${id}-tab-panorama" data-view="panorama" aria-controls="${id}-view-panorama" aria-selected="true">Panorama</button>
        <button type="button" class="pano-tab" role="tab" id="${id}-tab-matches" data-view="matches" aria-controls="${id}-view-matches" aria-selected="false" tabindex="-1">Keypoints and matches</button>
      </div>
      <div class="pano-view" data-view="panorama" id="${id}-view-panorama" role="tabpanel" aria-labelledby="${id}-tab-panorama"><figure class="pano-figure">
        <div class="pano-easel">
          <div class="pano-paper">
            <div class="pano-preview">
              <span class="pano-preview-pair">
                <img src="${opt.thumbs}img${SCENES[0].pair}.jpg" alt="Photo A" width="320" height="180" decoding="async">
                <img src="${opt.thumbs}img${SCENES[0].pair + 1}.jpg" alt="Photo B" width="320" height="180" decoding="async">
              </span>
              <span class="pano-preview-caption"></span>
            </div>
            <p class="pano-empty" hidden>No panorama: fewer than 12 matches agree on one homography. Use two photos taken from the same spot that overlap by about a third.</p>
            <div class="pano-print-wrap" hidden>
              <canvas class="pano-print" role="img"></canvas>
              <div class="pano-bands" aria-hidden="true"></div>
              <div class="pano-trim-box" aria-hidden="true" hidden></div>
            </div>
            <ol class="pano-band-labels" aria-label="Which version made each band" hidden></ol>
          </div>
        </div>
        <figcaption class="pano-figcaption"><span class="pano-caption"></span>
          <span class="pano-export" hidden>
            <label class="pano-trim"><input type="checkbox">Trim the empty edges</label>
            <fieldset class="pano-formats"><legend class="pano-sr">File format</legend>
              ${FORMATS.map((f, k) => `<label class="pano-format"><input type="radio" name="${id}-format" value="${f.value}" ${k ? "" : "checked"}><span>${f.label}</span></label>`).join("")}
            </fieldset>
            <button type="button" class="pano-download">${icon("download")}<span>Download PNG</span></button>
          </span></figcaption>
      </figure></div>
      <div class="pano-view" data-view="matches" id="${id}-view-matches" role="tabpanel" aria-labelledby="${id}-tab-matches" hidden><figure class="pano-figure">
        <div class="pano-easel"><div class="pano-paper"><canvas class="pano-matches" role="img"></canvas></div></div>
        <figcaption class="pano-figcaption"><span class="pano-match-caption"></span></figcaption>
      </figure></div>
    </div>
  </div>

  <section class="pano-section" aria-labelledby="${id}-ladder-h">
    <h2 class="pano-h" id="${id}-ladder-h">Six versions of one pipeline</h2>
    <p class="pano-lede">The CUDA versions of the course project, V1 to V4, ported kernel for kernel to WebGPU, between the sequential V0 they started from and V5, built for the browser. Each runs the whole pipeline on these photos, on this device.</p>
    <div class="pano-scroll"><table class="pano-ladder">
      <caption class="pano-sr">Each version's time and the work it gave the GPU</caption>
      <thead><tr>
        <th scope="col">Version</th>
        <th scope="col" class="pano-num">Time</th>
        <th scope="col" class="pano-num pano-nowrap">Speed-up</th>
        <th scope="col" class="pano-barcell"><span class="pano-sr">Time, on one scale</span></th>
        <th scope="col" class="pano-num">Kernel launches</th>
        <th scope="col" class="pano-num">Waits for the GPU</th>
        <th scope="col" class="pano-num">Buffers created</th>
        <th scope="col">Output</th>
      </tr></thead>
      <tbody></tbody>
    </table></div>
    <p class="pano-muted pano-ladder-note" hidden>Times run from pixels in memory to the panorama in memory. Each GPU version's time is its second run at this size: the first compiles its kernels and creates its buffers. V3 and V4 then take every buffer from their pool. Launches, waits and buffers are counted the way the CUDA versions count them.</p>
  </section>

  <section class="pano-section pano-verify-section" aria-labelledby="${id}-verify-h" hidden>
    <h2 class="pano-h" id="${id}-verify-h">Checked against V0, byte for byte</h2>
    <div class="pano-verify"></div>
  </section>

  <section class="pano-section pano-timing-section" aria-labelledby="${id}-timing-h" hidden>
    <h2 class="pano-h" id="${id}-timing-h">Where V5's time goes</h2>
    <div class="pano-timing"></div>
  </section>

  <details class="pano-credits"><summary>Photo credits</summary><ul>${credits}</ul>
    <p>Panoramas made from CC BY-SA photos are adaptations and share their licence.</p></details>`;
}

export { STAGES };
