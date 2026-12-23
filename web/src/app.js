// Panorama stitcher, web version.
// The demo: pick or upload photos and stitch them with every version, V0 on
// the CPU and V1 to V5 on the GPU (three photos or more: V0 and V5, the
// versions that stitch them). Each GPU version's results are checked against
// V0's, byte for byte, and the panorama is shown as a test strip: one band from
// each version's own output, side by side.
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
  // The inpainting worker, and the folder of its model (MI-GAN) and of ONNX
  // Runtime Web's files, which web/ai.sh puts there.
  aiWorkerUrl: here("./ai-worker.js"),
  aiUrl: here("../dist/ai/"),
  // Folder of the sample photos: <samples>/{small,medium,large}/img1.jpg to img15.jpg,
  // 1280, 1920 and 3840 px wide. The page can set it with data-samples.
  samples: here("../../test-images/"),
  // Folder of 320 px previews of the same photos: <thumbs>/img1.jpg to img15.jpg.
  thumbs: here("../thumbs/"),
  repoUrl: "https://github.com/tranlynhathao/seam",
};

// Each scene's photos are <samples>/<size>/img<n>.jpg, left to right. Scenes of
// three photos or more run on V0 and V5 only, like your own.
const SCENES = [
  {
    photos: [1, 2],
    name: "St. Naum Beach",
    note: "Handheld; people moved between the shots",
    credit: ["Rašo", "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:St._Naum_Beach_1.JPG"],
  },
  {
    photos: [3, 4],
    name: "Québec City",
    note: "Telephoto, from across the river",
    credit: ["Wilfredor", "CC0 1.0 and CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:Autumn_in_Quebec_City_(view_from_Levis,_panorama_set-DSC_0452).png"],
  },
  {
    photos: [5, 6],
    name: "Liverpool Road station",
    note: "Indoors, wide angle, strong perspective",
    credit: ["Vera de Kok", "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:Manchester_Liverpool_Road_railway_station_02.JPG"],
  },
  {
    photos: [7, 8, 9, 3, 4],
    name: "Old Québec, five photos",
    note: "One sweep along the cliff; V0 and V5",
    credit: ["Wilfredor", "CC0 1.0 and CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/Category:Source_images_for_stitched_panoramic_photographs_of_Quebec"],
  },
  {
    photos: [10, 11, 12, 13, 14, 15],
    name: "Port of Québec, six photos",
    note: "Grain elevators, low contrast; V0 and V5",
    credit: ["Wilfredor", "CC0 1.0 and CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/Category:Source_images_for_stitched_panoramic_photographs_of_Quebec"],
  },
].map((s) => ({ ...s, key: String(s.photos[0]) }));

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
// The versions that stitch three photos or more.
const MANY = ["v0", "v5"];
// How many of your own photos one run takes. Each needs a slot in one GPU buffer,
// and the canvas grows with them.
const MAX_PHOTOS = 12;

const STAGE_ROWS = [
  { key: "preprocess", label: "1\u00a0Preprocess", detail: "grayscale, 8-level pyramid, blur" },
  { key: "detect", label: "2\u00a0Detect", detail: "FAST-9, Harris, suppression, top 2000" },
  { key: "describe", label: "3\u00a0Describe", detail: "ORB orientation, 256-bit BRIEF" },
  { key: "match", label: "4\u00a0Match", detail: "Hamming search both ways, ratio test" },
  { key: "ransac", label: "5\u00a0RANSAC", detail: "2000 four-point homographies" },
  { key: "setup", label: "6a\u00a0Set up", detail: "camera, cylinder, canvas" },
  { key: "warp", label: "6b\u00a0Warp and blend", detail: "bilinear sampling, feathering" },
];

// Three photos or more: what changes in the stages. 1 to 3 run per photo, 4 and
// 5 per pair of neighbours, then the cameras are solved together.
const MANY_STAGE_DETAILS = {
  match: { detail: "each photo with the next, both ways" },
  ransac: { detail: "2000 four-point homographies per pair" },
  setup: { detail: "cameras together (bundle adjustment), gains, canvas" },
  warp: { detail: "bilinear sampling, every photo weighted" },
};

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
  up: '<path d="m5 12 7-7 7 7"/><path d="M12 19V5"/>',
  down: '<path d="M12 5v14"/><path d="m19 12-7 7-7-7"/>',
};

// Download formats. A browser that can't encode one gives PNG; the file is
// named after what it gave.
const FORMATS = [
  { value: "png", label: "PNG", mime: "image/png" },
  { value: "jpg", label: "JPG", mime: "image/jpeg", quality: 0.92 },
  { value: "webp", label: "WebP", mime: "image/webp", quality: 0.92 },
];
// MI-GAN's ONNX pipeline (github.com/Picsart-AI-Research/MI-GAN, MIT), in the
// folder aiUrl.
const AI_MODEL = "migan_pipeline_v2.onnx";
const EXTENSIONS = { "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp" };
// What to do with the canvas's empty edges.
const EDGES = [
  { value: "whole", label: "Whole" },
  { value: "crop", label: "Crop" },
  { value: "fill", label: "Fill" },
  { value: "ai", label: "AI" },
];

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
  opt.aiWorkerUrl = new URL(opt.aiWorkerUrl, document.baseURI).href;
  opt.aiUrl = folder(opt.aiUrl);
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
    fileInput: $(`#${id}-files`),
    drop: $(".pano-drop"),
    photos: $(".pano-photos"),
    modes: root.querySelectorAll(`input[name="${id}-mode"]`),
    preview: $(".pano-preview"),
    previewPhotos: $(".pano-preview-pair"),
    previewCaption: $(".pano-preview-caption"),
    print: $(".pano-print"),
    printWrap: $(".pano-print-wrap"),
    bands: $(".pano-bands"),
    labels: $(".pano-band-labels"),
    tablist: $(".pano-tablist"),
    tabs: root.querySelectorAll(".pano-tab"),
    matchesTab: $(`#${id}-tab-matches`),
    views: root.querySelectorAll(".pano-view"),
    matchCanvas: $(".pano-matches"),
    caption: $(".pano-caption"),
    matchCaption: $(".pano-match-caption"),
    swap: $(".pano-swap"),
    exportBox: $(".pano-export"),
    edges: root.querySelectorAll(`input[name="${id}-edges"]`),
    fill: $(".pano-fill"),
    mark: $(".pano-painted"),
    markToggle: $(".pano-painted-toggle"),
    markInput: $(".pano-painted-toggle input"),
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
    // Your own photos, left to right: { file, url } each.
    photos: [],
    // The last run stitched three photos or more.
    many: false,
    v0: null,
    rows: {},
    plan: [],
    swapped: false,
    trim: null,
    // The panorama warped to fill its rectangle, and with its empty edges
    // painted by the model: promises, made when first asked for.
    fill: null,
    ai: null,
    aiWorker: null,
    aiPending: new Map(),
    // The worker has its model: no download before the next painting.
    aiLoaded: false,
    // Which of the two the fill canvas shows.
    drawn: null,
    labels: false,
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
      if (!state.busy) renderLadder();
    }
    if (e.target.name === `${id}-mode` && !state.busy) renderLadder();
  });
  ui.fileInput.addEventListener("change", () => {
    addPhotos([...ui.fileInput.files]);
    ui.fileInput.value = "";
  });
  ui.drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    ui.drop.classList.add("is-over");
  });
  ui.drop.addEventListener("dragleave", () => ui.drop.classList.remove("is-over"));
  ui.drop.addEventListener("drop", (e) => {
    e.preventDefault();
    ui.drop.classList.remove("is-over");
    addPhotos([...(e.dataTransfer?.files ?? [])]);
  });
  ui.photos.addEventListener("click", (e) => {
    const button = e.target.closest("button[data-act]");
    if (!button || state.busy) return;
    const k = Number(button.closest("li").dataset.k);
    const act = button.dataset.act;
    if (act === "remove") {
      URL.revokeObjectURL(state.photos[k].url);
      state.photos.splice(k, 1);
    } else {
      const j = act === "up" ? k - 1 : k + 1;
      [state.photos[k], state.photos[j]] = [state.photos[j], state.photos[k]];
    }
    renderPhotos();
    // Keep the keyboard where it was: on the same button of the moved photo, or the next one.
    const next = act === "remove" ? Math.min(k, state.photos.length - 1) : act === "up" ? k - 1 : k + 1;
    const target = ui.photos.querySelector(`li[data-k="${next}"] button[data-act="${act}"]:not(:disabled)`) ?? ui.photos.querySelector(`li[data-k="${next}"] button[data-act="remove"]`) ?? ui.fileInput;
    target.focus({ preventScroll: true });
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
  ui.edges.forEach((input) => input.addEventListener("change", showEdges));
  ui.markInput.addEventListener("change", showEdges);
  ui.formats.forEach((input) => input.addEventListener("change", () => (ui.downloadLabel.textContent = `Download ${format().label}`)));
  ui.form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!state.busy) run();
  });

  // New photos go after those already chosen, in the order given (a file
  // dialog gives them by name, which is usually the order they were shot in).
  function addPhotos(files) {
    const images = files.filter((f) => !f.type || f.type.startsWith("image/"));
    const room = MAX_PHOTOS - state.photos.length;
    for (const file of images.slice(0, room)) state.photos.push({ file, url: URL.createObjectURL(file) });
    renderPhotos();
    if (images.length > room) setStatus(`One run takes up to ${MAX_PHOTOS} photos; the first ${MAX_PHOTOS} are kept.`, "error");
    else if (images.length < files.length) setStatus("Only image files can be stitched; the others were left out.", "error");
  }

  // The photos left to right, each with buttons to move it or take it out.
  function renderPhotos() {
    const n = state.photos.length;
    ui.photos.innerHTML = state.photos
      .map(
        ({ file, url }, k) => `<li class="pano-photo" data-k="${k}">
          <img src="${url}" alt="" width="64" height="36" decoding="async">
          <span class="pano-photo-text"><span class="pano-photo-num">${k + 1}</span><span class="pano-photo-name">${escapeHtml(file.name)}</span></span>
          <span class="pano-photo-acts">
            <button type="button" class="pano-act" data-act="up" ${k === 0 || state.busy ? "disabled" : ""}>${icon("up")}<span class="pano-sr">Move photo ${k + 1} one place left</span></button>
            <button type="button" class="pano-act" data-act="down" ${k === n - 1 || state.busy ? "disabled" : ""}>${icon("down")}<span class="pano-sr">Move photo ${k + 1} one place right</span></button>
            <button type="button" class="pano-act" data-act="remove" ${state.busy ? "disabled" : ""}>${icon("cross")}<span class="pano-sr">Remove photo ${k + 1}</span></button>
          </span>
        </li>`,
      )
      .join("");
    ui.photos.hidden = n === 0;
    ui.drop.classList.toggle("has-file", n > 0);
    ui.swap.hidden = n < 2;
    if (!state.runs) showPreview();
    if (!state.busy) renderLadder();
  }

  // Left to right becomes right to left.
  function swapPhotos() {
    state.photos.reverse();
    renderPhotos();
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

  function ownScene() {
    return new FormData(ui.form).get(`${id}-scene`) === "own";
  }

  function sampleScene() {
    const key = new FormData(ui.form).get(`${id}-scene`);
    return SCENES.find((s) => s.key === key) ?? SCENES[0];
  }

  // Three photos or more: V0 and V5 stitch them, V1 to V4 take two.
  function manyPhotos() {
    return ownScene() ? state.photos.length > 2 : sampleScene().photos.length > 2;
  }

  // What a run loads: your files, or the scene's photos at this size.
  function sources(size) {
    return ownScene() ? state.photos.map((p) => p.file) : sampleScene().photos.map((n) => `${opt.samples}${size.folder}/img${n}.jpg`);
  }

  // The versions a run would use: all six, or V0 and V5; only V0 without WebGPU.
  function planFor() {
    if (!state.gpu) return ["v0"];
    if (manyPhotos()) return MANY;
    const mode = [...ui.modes].find((m) => m.checked)?.value ?? "all";
    return mode === "all" ? ["v0", "v1", "v2", "v3", "v4", "v5"] : ["v0", "v5"];
  }

  // ---- Before a run: the photos on the easel ---------------------------------------------
  function showPreview() {
    const scene = new FormData(ui.form).get(`${id}-scene`);
    let srcs;
    let caption;
    if (scene === "own") {
      srcs = state.photos.map((p) => p.url);
      const n = srcs.length;
      caption =
        n === 0
          ? "Choose two photos or more below the scenes. They stay on this device."
          : n === 1
            ? "Choose one more photo at least. They stay on this device."
            : `Your ${n} photos, left to right. They stay on this device.`;
    } else {
      const s = sampleScene();
      srcs = s.photos.map((n) => `${opt.thumbs}img${n}.jpg`);
      caption =
        srcs.length > 2
          ? `${s.name.split(",")[0]}: ${srcs.length} photos, left to right, each overlapping the next.`
          : `${s.name}: photo A and photo B, overlapping by about a third.`;
    }
    ui.previewPhotos.style.setProperty("--count", String(Math.max(2, srcs.length)));
    ui.previewPhotos.toggleAttribute("data-many", srcs.length > 2);
    ui.previewPhotos.innerHTML = srcs.map((src, k) => `<img src="${src}" alt="Photo ${k + 1}" width="320" height="180" decoding="async">`).join("");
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
    if (scene === "own" && state.photos.length < 2) {
      setStatus("Choose two photos or more first, left to right, each overlapping the next by about a third.", "error");
      ui.fileInput.focus({ preventScroll: true });
      revealStatus();
      return;
    }
    // Read the form before setBusy disables it: FormData leaves disabled inputs out.
    const list = sources(size);
    if (manyPhotos()) return runMany(list, size);
    setBusy(true);
    const plan = planFor();
    state.plan = plan;
    state.many = false;
    try {
      setStatus("Loading the photos…");
      let [a, b] = await Promise.all(list.map((s) => loadPixels(s, size.edge)));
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

  // Three photos or more: V0, then V5, checked pair by pair against V0.
  async function runMany(list, size) {
    setBusy(true);
    const plan = state.gpu ? MANY : ["v0"];
    state.plan = plan;
    state.many = true;
    state.swapped = false;
    try {
      setStatus(`Loading ${list.length} photos…`);
      const images = await Promise.all(list.map((s) => loadPixels(s, size.edge)));
      const [first] = images;
      if (images.some((img) => img.width !== first.width || img.height !== first.height))
        throw new Error("the photos must all have the same size and orientation; take them with one camera, all in landscape or all in portrait");
      checkFitsMany(images);

      state.rows = Object.fromEntries(plan.map((v) => [v, { state: "pending" }]));
      renderLadder();
      clearResults();
      ++state.runs;

      setRow("v0", { state: "running" });
      setStatus(`V0 is stitching ${images.length} photos of ${first.width}×${first.height} on one CPU core…`);
      const v0 = await runV0Many(images);
      state.v0 = v0;
      setRow("v0", { state: "done", total: v0.total });
      startPrint(plan, v0);
      if (v0.panorama) {
        developBand(0, v0.panorama, true);
        if (plan.includes("v5")) {
          setRow("v5", { state: "running" });
          setStatus("V5 is stitching on the GPU…");
          const r = await runGpuMany(images);
          const checks = verifyMany(r, v0);
          setRow("v5", { state: checks.every((c) => c.ok) ? "done" : "differs", total: r.total, counters: r.counters, checks });
          if (r.panorama) developBand(1, r.panorama, checks.find((c) => c.key === "panorama")?.ok ?? false);
          r.panorama?.release?.();
          r.panorama = null;
          state.v5 = r;
          renderVerify();
        }
      } else if (plan.includes("v5")) {
        setRow("v5", { state: "skipped" });
      }
      finishPrint();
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
    if (!state.v0.panorama && state.many) return manyFailure(state.v0);
    if (!state.v0.panorama) return "No panorama: fewer than 12 matches agree on one homography. Use two photos taken from the same spot that overlap by about a third.";
    const swapped = state.swapped ? "Your photos were right to left, so they were swapped. " : "";
    const gpu = state.plan.filter((v) => v !== "v0");
    if (!gpu.length) return `${swapped}Stitched by V0 on one CPU core in ${ms(v0.total)}.`;
    const differs = gpu.filter((v) => state.rows[v].state === "differs");
    if (differs.length) return `${swapped}${differs.map((v) => byId[v].name).join(", ")} differed from V0. Please report it with your browser and GPU.`;
    const fastest = gpu.reduce((best, v) => (state.rows[v].total < state.rows[best].total ? v : best), gpu[0]);
    const who = gpu.length === 1 ? `V0 and ${byId[gpu[0]].name}` : `all ${gpu.length + 1} versions`;
    if (state.many) return `${state.v0.pairs.length + 1} photos stitched by ${who}, every result identical to V0's. ${byId[fastest].name} took ${ms(state.rows[fastest].total)}, V0 ${ms(v0.total)}.`;
    return `${swapped}Stitched by ${who}, every result identical to V0's. ${byId[fastest].name} took ${ms(state.rows[fastest].total)}, V0 ${ms(v0.total)}.`;
  }

  function setBusy(busy) {
    state.busy = busy;
    ui.run.disabled = busy;
    ui.run.setAttribute("aria-busy", String(busy));
    ui.swap.disabled = busy;
    ui.runLabel.textContent = busy ? "Stitching…" : state.runs > 0 ? "Stitch again" : "Stitch";
    root.querySelectorAll(".pano-form input").forEach((el) => (el.disabled = busy || (el.name === `${id}-mode` && !state.gpu)));
    renderPhotos();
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

  // Why V0 made no panorama of three photos or more.
  function manyFailure(v0) {
    const k = v0.pairs.findIndex((p) => !p.inliers);
    if (k >= 0)
      return `No panorama: photos ${k + 1} and ${k + 2} have fewer than 12 matches that agree on one homography. Check that they are next to each other, left to right, and overlap by about a third.`;
    return "No panorama: the photos don't fit one turning camera, or they would go all the way round. Take them from one spot, turning the camera between shots.";
  }

  // As checkFits, for V5's run on three photos or more: they lie in one buffer.
  function checkFitsMany(images) {
    if (!state.gpu) return;
    const limit = state.gpu.device.limits.maxStorageBufferBindingSize;
    const [a] = images;
    const slot = Math.ceil((a.width * a.height * 4) / 256) * 256;
    const need = Math.max(largestBuffer(state.stitch.params, a, a), slot * images.length);
    if (need > limit) throw new Error(`${images.length} photos of this size need ${Math.ceil(need / 2 ** 20)} MiB GPU buffers and this GPU allows ${Math.floor(limit / 2 ** 20)} MiB; pick a smaller size or fewer photos`);
  }

  function runV0Many(images) {
    return askWorker({ images: images.map((img) => ({ ...img, rgba: img.rgba.slice() })) });
  }

  // V5 on three photos or more, warmed up as runGpu does.
  async function runGpuMany(images) {
    const stitcher = state.gpu.stitcher;
    const sizeKey = `${images.length} × ${images[0].width}x${images[0].height}`;
    const placed = images.map((img) => stitcher.placeInput(img));
    try {
      if (state.warm.v5 !== sizeKey) {
        setRow("v5", { state: "warming" });
        (await stitcher.runMany(placed)).panorama?.release?.();
        state.warm.v5 = sizeKey;
        setRow("v5", { state: "running" });
      }
      const r = await stitcher.runMany(placed);
      return {
        total: r.total,
        counters: r.counters,
        panorama: r.panorama,
        pairs: images.slice(1).map((_, i) => state.stitch.pair(1, i)),
        mosaic: r.mosaic,
        times: r.times,
        cpu: r.cpu,
      };
    } finally {
      for (const img of placed) stitcher.releaseInput(img);
    }
  }

  function runV0(a, b) {
    return askWorker({ a: { ...a, rgba: a.rgba.slice() }, b: { ...b, rgba: b.rgba.slice() } });
  }

  // V0 in the worker; the message's images are copies, moved to the worker.
  function askWorker(message) {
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
    const transfer = message.rectangle ? [message.rectangle.rgb.buffer] : (message.images ?? [message.a, message.b]).map((img) => img.rgba.buffer);
    return new Promise((resolve, reject) => {
      state.pending.set(job, { resolve, reject });
      state.worker.postMessage({ id: job, wasmUrl: String(opt.wasmUrl), ...message }, transfer);
    });
  }

  // The model in its own worker, loaded on first use; the panorama is a copy,
  // moved to the worker. onProgress hears of each window painted.
  function askAi(panorama, onProgress) {
    if (!state.aiWorker) {
      state.aiWorker = new Worker(opt.aiWorkerUrl, { type: "module" });
      state.aiWorker.onmessage = ({ data }) => {
        const p = state.aiPending.get(data.id);
        if (!p) return;
        if (data.progress) return p.onProgress(data.progress);
        state.aiPending.delete(data.id);
        if (data.error) p.reject(new Error(data.error));
        else {
          state.aiLoaded = true;
          p.resolve(data.result);
        }
      };
      state.aiWorker.onerror = (e) => {
        for (const p of state.aiPending.values()) p.reject(new Error(e.message || "the inpainting worker stopped"));
        state.aiPending.clear();
        state.aiWorker = null;
        state.aiLoaded = false;
      };
    }
    const job = ++uid;
    return new Promise((resolve, reject) => {
      state.aiPending.set(job, { resolve, reject, onProgress });
      const message = { id: job, ortUrl: opt.aiUrl, modelUrl: new URL(AI_MODEL, opt.aiUrl).href, panorama };
      state.aiWorker.postMessage(message, [panorama.rgb.buffer]);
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
    const panorama = comparePanoramas(r.panorama, v0.panorama);
    if (panorama) checks.push(panorama);
    return checks;
  }

  // Three photos or more: every pair's matched points and homography, the
  // cameras, canvas and gains, then the panorama.
  function verifyMany(r, v0) {
    const sameBytes = (p, q) => p.length === q.length && p.every((v, i) => v === q[i]);
    // Floats bit for bit: as their encodings, so that -0 differs from 0.
    const sameBits = (p, q) => sameBytes(new Uint32Array(p.buffer, p.byteOffset, p.length), new Uint32Array(q.buffer, q.byteOffset, q.length));
    const checks = v0.pairs.map((q, i) => {
      const p = r.pairs[i];
      const ok = p.len === q.len && sameBytes(p.bytes, q.bytes) && p.inliers === q.inliers && sameBits(new Float32Array(p.h ?? []), new Float32Array(q.h ?? []));
      return { key: `pair${i}`, ok, note: ok ? `${count(q.inliers)} inliers` : `${count(p.inliers)} inliers against ${count(q.inliers)}` };
    });
    const a = r.mosaic;
    const b = v0.mosaic;
    const okCams = !!a && !!b && JSON.stringify(a.canvas) === JSON.stringify(b.canvas) && sameBits(a.views, b.views) && sameBits(a.sin, b.sin) && sameBits(a.cos, b.cos);
    checks.push({ key: "cameras", ok: okCams, note: b ? `${b.canvas.images} cameras` : "none" });
    const panorama = comparePanoramas(r.panorama, v0.panorama);
    if (panorama) checks.push(panorama);
    return checks;
  }

  // A GPU version's panorama (RGBA) against V0's (RGB), byte for byte.
  function comparePanoramas(p, q) {
    if (p && q) {
      if (p.width !== q.width || p.height !== q.height) {
        return { key: "panorama", ok: false, note: `${p.width}×${p.height} against ${q.width}×${q.height}` };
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
        return {
          key: "panorama",
          ok: differing === 0,
          note: differing === 0 ? `${count(n * 3)} bytes` : `${count(differing)} of ${count(n * 3)} bytes differ, by up to ${largest}`,
        };
      }
    }
    if (p || q) return { key: "panorama", ok: false, note: p ? "only this version made one" : "only V0 made one" };
    return null;
  }

  // ---- The ladder -------------------------------------------------------------------------
  function setRow(version, values) {
    state.rows[version] = { ...state.rows[version], ...values };
    renderLadder();
  }

  function renderLadder() {
    const ran = state.busy || state.runs > 0 ? state.plan : planFor();
    const many = state.busy || state.runs > 0 ? state.many : manyPhotos();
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
            return many && !MANY.includes(v.id) ? "Two photos only" : "Not run";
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
    ui.fill.hidden = true;
    ui.mark.hidden = true;
    ui.markToggle.hidden = true;
    ui.print.hidden = false;
    ui.bands.hidden = false;
    state.trim = null;
    state.fill = null;
    state.ai = null;
    state.drawn = null;
    state.caption = "";
    ui.caption.textContent = "";
    ui.verifySection.hidden = true;
    ui.timingSection.hidden = true;
    state.v5 = null;
    state.bands = null;
    // Keypoints and matches are drawn for a pair only.
    ui.matchesTab.hidden = state.many;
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
    state.labels = versions.length > 1;
    ui.labels.hidden = !state.labels;
    ui.tablist.hidden = false;
    const photos = state.many ? v0.pairs.length + 1 : 2;
    const how = state.many ? `${photos} photos on one cylinder` : `${v0.projection} projection`;
    state.caption = `${p.width} × ${p.height} px, ${how}. Each band is one version's own output, developed when it finished.`;
    ui.caption.textContent = state.caption;
    canvas.setAttribute("aria-label", `Panorama of the ${photos === 2 ? "two" : photos} photos, ${p.width} by ${p.height} pixels, made of ${versions.length} bands, one from each version.`);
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
    showEdges();
  }

  const format = () => FORMATS.find((f) => f.value === [...ui.formats].find((i) => i.checked)?.value) ?? FORMATS[0];

  // The largest rectangle the photos cover, found by V0's code in WebAssembly
  // (src/frame.h): an empty pixel is pure black, as the warp leaves it, and the
  // covered rows of each column are one run. The whole canvas if none is found.
  function coveredRect(p) {
    const r = state.stitch.cropRect(p.rgb, p.width, p.height);
    return r.width && r.height ? r : { x: 0, y: 0, width: p.width, height: p.height };
  }

  const edges = () => [...ui.edges].find((i) => i.checked)?.value ?? "whole";

  // An RGB image on a canvas.
  function rgbCanvas(width, height, rgb, canvas = document.createElement("canvas")) {
    canvas.width = width;
    canvas.height = height;
    const image = new ImageData(width, height);
    for (let i = 0, j = 0; i < width * height; ++i, j += 3) {
      image.data[i * 4] = rgb[j];
      image.data[i * 4 + 1] = rgb[j + 1];
      image.data[i * 4 + 2] = rgb[j + 2];
      image.data[i * 4 + 3] = 255;
    }
    canvas.getContext("2d").putImageData(image, 0, 0);
    return canvas;
  }

  // The empty edges as chosen: the whole canvas, the crop marked on the print,
  // or the panorama warped to fill its rectangle (src/rectangle.cpp, in the
  // worker), shown in place of the print. The caption says which.
  async function showEdges() {
    const v0 = state.v0;
    const p = v0?.panorama;
    if (!p || ui.exportBox.hidden) return;
    const mode = edges();
    if (mode === "crop" && !state.trim) state.trim = coveredRect(p);
    const r = mode === "crop" ? state.trim : null;
    ui.trimBox.hidden = !r;
    if (r) {
      const pct = (v, of) => `${((100 * v) / of).toFixed(4)}%`;
      Object.assign(ui.trimBox.style, { left: pct(r.x, p.width), top: pct(r.y, p.height), width: pct(r.width, p.width), height: pct(r.height, p.height) });
    }
    // The warped or painted panorama, drawn in place of the print.
    let shown = null;
    if (mode === "fill" || mode === "ai") {
      if (!state[mode]) {
        const copy = { width: p.width, height: p.height, rgb: p.rgb.slice() };
        if (mode === "fill") {
          ui.caption.textContent = `${state.caption} Warping the photos to fill the rectangle…`;
          state.fill = askWorker({ rectangle: copy });
        } else {
          ui.caption.textContent = state.aiLoaded
            ? `${state.caption} Painting the empty edges…`
            : `${state.caption} Downloading the inpainting model and its runtime, up to 57 MB the first time…`;
          state.ai = askAi(copy, ({ done, total }) => {
            if (state.v0 === v0 && edges() === "ai")
              ui.caption.textContent = `${state.caption} Painting the empty edges: ${done} of ${total} windows done…`;
          });
        }
        state[mode] = state[mode].catch((e) => ({ error: e.message }));
      }
      shown = await state[mode];
      if (state.v0 !== v0 || edges() !== mode) return; // another run or another choice since
      if (!shown?.rgb) {
        ui.caption.textContent =
          mode === "fill"
            ? `${state.caption} This panorama can't be warped to fill its rectangle${shown?.error ? `: ${shown.error}` : ""}.`
            : `${state.caption} The empty edges couldn't be painted${shown?.error ? `: ${shown.error}` : ""}.`;
        return;
      }
      if (state.drawn !== shown) {
        rgbCanvas(shown.width, shown.height, shown.rgb, ui.fill);
        ui.fill.setAttribute(
          "aria-label",
          mode === "fill"
            ? `The panorama warped to fill a rectangle of ${shown.width} by ${shown.height} pixels.`
            : `The panorama with its empty edges painted by an inpainting model, ${shown.width} by ${shown.height} pixels.`,
        );
        state.drawn = shown;
        ui.fill.dataset.shows = mode;
      }
    }
    const marking = mode === "ai" && !!shown && ui.markInput.checked;
    if (marking && !shown.markUrl) shown.markUrl = await maskUrl(shown);
    if (state.v0 !== v0 || edges() !== mode) return;
    if (marking) {
      ui.mark.style.maskImage = ui.mark.style.webkitMaskImage = `url("${shown.markUrl}")`;
    }
    ui.fill.hidden = !shown;
    ui.mark.hidden = !marking;
    ui.markToggle.hidden = mode !== "ai" || !shown;
    ui.print.hidden = ui.bands.hidden = !!shown;
    ui.labels.hidden = !!shown || !state.labels;
    ui.caption.textContent =
      mode === "fill" && shown
        ? `Warped to fill ${shown.width} × ${shown.height} px, after He, Chang and Sun (2013): nothing is cut off and nothing is invented, so shapes near the edges stretch a little.`
        : mode === "ai" && shown
          ? `Empty edges painted by MI-GAN (Sargsyan et al., 2023) in ${shown.windows} windows, ${ms(shown.ms)} on the ${shown.backend === "webgpu" ? "GPU" : "CPU"}: ${paintedShare(shown)} of the picture is invented, not photographed.`
          : r
            ? `${state.caption} Cropped to ${r.width} × ${r.height} px.`
            : state.caption;
  }

  // The share of the picture the model painted, as a percentage.
  function paintedShare(result) {
    let n = 0;
    for (const v of result.painted) n += v;
    const pct = (100 * n) / result.painted.length;
    return `${pct < 1 ? pct.toFixed(1) : Math.round(pct)}%`;
  }

  // An image whose opaque pixels are those the model painted, for the mark's CSS mask.
  function maskUrl(result) {
    const canvas = document.createElement("canvas");
    canvas.width = result.width;
    canvas.height = result.height;
    const image = new ImageData(result.width, result.height);
    for (let i = 0; i < result.painted.length; ++i) image.data[4 * i + 3] = result.painted[i] ? 255 : 0;
    canvas.getContext("2d").putImageData(image, 0, 0);
    return new Promise((resolve) => canvas.toBlob((blob) => resolve(URL.createObjectURL(blob)), "image/png"));
  }

  // The panorama in the chosen format, with its edges as chosen: from the print
  // when every band is identical, else from V0's.
  function download() {
    const p = state.v0?.panorama;
    if (!p) return;
    const mode = edges();
    const seamless = state.plan.every((v) => state.rows[v].state === "done");
    let canvas = seamless ? ui.print : rgbCanvas(p.width, p.height, p.rgb);
    if (mode === "fill" || mode === "ai") {
      if (ui.fill.hidden || ui.fill.dataset.shows !== mode) return; // still warping or painting
      canvas = ui.fill;
    }
    const r = mode === "crop" && state.trim ? state.trim : { x: 0, y: 0, width: canvas.width, height: canvas.height };
    if (r.width !== canvas.width || r.height !== canvas.height) {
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
  // The rows of the check table for three photos or more.
  function manyChecks(v0) {
    const pairs = v0.pairs.map((p, i) => ({ key: `pair${i}`, label: `Photos ${i + 1} and ${i + 2}`, detail: "matched points, homography", has: () => `${count(p.inliers)} inliers` }));
    return [
      ...pairs,
      { key: "cameras", label: "Cameras", detail: "focal length, rotations, exposure gains, canvas", has: (r) => (r.mosaic ? `${r.mosaic.canvas.images} cameras` : "none") },
      CHECKS.find((c) => c.key === "panorama"),
    ];
  }

  function renderVerify() {
    const gpu = state.plan.filter((v) => v !== "v0" && state.rows[v]?.checks);
    if (!gpu.length) return;
    const head = gpu.map((v) => `<th scope="col" class="pano-c">${byId[v].name}</th>`).join("");
    const rows = state.many ? manyChecks(state.v0) : CHECKS;
    const body = rows.map((c) => {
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
    const rows = STAGE_ROWS.map((row, i) => ({ ...row, ...(state.many ? MANY_STAGE_DETAILS[row.key] : null), v0: v0.ms[i], gpu: gpuStage[row.key] ?? null }));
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
        <input type="radio" name="${id}-scene" value="${s.key}" ${k === 0 ? "checked" : ""}>
        <span class="pano-thumbs" aria-hidden="true" style="--n: ${s.photos.length}">
          ${s.photos.map((n, j) => `<img src="${opt.thumbs}img${n}.jpg" alt="" width="160" height="90" loading="lazy" decoding="async" style="--k: ${j}">`).join("")}
        </span>
        <span class="pano-scene-text"><span class="pano-scene-name">${s.name}</span><span class="pano-scene-note">${s.note}</span></span>
      </label>`,
  ).join("");
  const sizes = SIZES.map(
    (s, k) =>
      `<label class="pano-chip"><input type="radio" name="${id}-size" value="${s.edge}" ${k === 1 ? "checked" : ""}><span><b>${s.label}</b> ${s.note}</span></label>`,
  ).join("");
  // One line per set of photos on Commons; scenes from the same set share it.
  const credits = SCENES.filter((s, k) => SCENES.findIndex((t) => t.credit[2] === s.credit[2]) === k)
    .map((s) => {
      const names = SCENES.filter((t) => t.credit[2] === s.credit[2]).map((t) => t.name.split(",")[0]);
      return `<li>${names.join(" and ")}: photos by ${s.credit[0]}, ${s.credit[1]}, <a href="${s.credit[2]}" rel="noopener">Wikimedia Commons</a>.</li>`;
    })
    .join("");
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
          <p class="pano-help" id="${id}-own-help">Shots from one spot, turning the camera between them so that each overlaps the next by about a third, left to right. Two photos run on all six versions; three to ${MAX_PHOTOS} on V0 and V5. Two the wrong way round are swapped for you.</p>
          <label class="pano-drop" for="${id}-files">
            ${icon("upload")}
            <span class="pano-drop-title">Add photos</span>
            <span class="pano-drop-name">Drop them here or choose them; you can pick several at once</span>
            <input class="pano-file" type="file" id="${id}-files" accept="image/*" multiple aria-describedby="${id}-own-help">
          </label>
          <ol class="pano-photos" aria-label="Your photos, left to right" hidden></ol>
          <button type="button" class="pano-swap" hidden>${icon("swap")}<span>Reverse the order</span></button>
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
                ${SCENES[0].photos.map((n, k) => `<img src="${opt.thumbs}img${n}.jpg" alt="Photo ${k + 1}" width="320" height="180" decoding="async">`).join("")}
              </span>
              <span class="pano-preview-caption"></span>
            </div>
            <p class="pano-empty" hidden>No panorama: fewer than 12 matches agree on one homography. Use two photos taken from the same spot that overlap by about a third.</p>
            <div class="pano-print-wrap" hidden>
              <canvas class="pano-print" role="img"></canvas>
              <div class="pano-bands" aria-hidden="true"></div>
              <div class="pano-trim-box" aria-hidden="true" hidden></div>
              <canvas class="pano-fill" role="img" hidden></canvas>
              <div class="pano-painted" aria-hidden="true" hidden></div>
            </div>
            <ol class="pano-band-labels" aria-label="Which version made each band" hidden></ol>
          </div>
        </div>
        <figcaption class="pano-figcaption"><span class="pano-caption"></span>
          <span class="pano-export" hidden>
            <span class="pano-edges"><span class="pano-edges-label" aria-hidden="true">Edges</span>
              <fieldset class="pano-formats"><legend class="pano-sr">Empty edges</legend>
                ${EDGES.map((e, k) => `<label class="pano-format"><input type="radio" name="${id}-edges" value="${e.value}" ${k ? "" : "checked"}><span>${e.label}</span></label>`).join("")}
              </fieldset></span>
            <label class="pano-painted-toggle" hidden><input type="checkbox"><span>Mark painted</span></label>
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
