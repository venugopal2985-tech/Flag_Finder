import {
  AutoProcessor,
  AutoTokenizer,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  RawImage,
  env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

// Keep Transformers.js fully static / remote-CDN friendly (GitHub Pages compatible)
env.allowLocalModels = false;
env.useBrowserCache = true;

const MODEL_ID = "Xenova/clip-vit-base-patch32";
const CODES_URL = "https://flagcdn.com/en/codes.json";
const FLAG_IMG_BASE = "https://flagcdn.com/w160";
const ACCEPTED_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const TEXT_BATCH_SIZE = 32;
// OpenAI CLIP ViT-B/32 learned logit scale (exp(logit_scale) clamped to 100.0)
const CLIP_LOGIT_SCALE = 100.0;
const EMBED_CACHE_NAME = "flag-finder-embed-cache";
const EMBED_CACHE_STORE = "embeddings";

// DOM Elements
const els = {
  backendBadge: document.getElementById("backend-badge"),
  statusBadge: document.getElementById("status-badge"),
  statusBadgeText: document.getElementById("status-badge-text"),
  loaderPanel: document.getElementById("loader-panel"),
  loaderSpinner: document.getElementById("loader-spinner"),
  loaderTitle: document.getElementById("loader-title"),
  loaderSubtitle: document.getElementById("loader-subtitle"),
  loaderPercent: document.getElementById("loader-percent"),
  progressBar: document.getElementById("progress-bar"),
  progressFill: document.getElementById("progress-fill"),
  loaderDetail: document.getElementById("loader-detail"),
  loaderBytes: document.getElementById("loader-bytes"),
  errorBanner: document.getElementById("error-banner"),
  errorTitle: document.getElementById("error-title"),
  errorMessage: document.getElementById("error-message"),
  errorDismiss: document.getElementById("error-dismiss"),
  fileInput: document.getElementById("file-input"),
  dropzone: document.getElementById("dropzone"),
  previewStage: document.getElementById("preview-stage"),
  previewImage: document.getElementById("preview-image"),
  previewOverlay: document.getElementById("preview-overlay"),
  previewOverlayText: document.getElementById("preview-overlay-text"),
  fileName: document.getElementById("file-name"),
  fileDetails: document.getElementById("file-details"),
  clearBtn: document.getElementById("clear-btn"),
  changeBtn: document.getElementById("change-btn"),
  resultsMeta: document.getElementById("results-meta"),
  resultsEmpty: document.getElementById("results-empty"),
  resultsLoading: document.getElementById("results-loading"),
  resultsLoadingText: document.getElementById("results-loading-text"),
  resultsList: document.getElementById("results-list"),
  lowConfidenceNote: document.getElementById("low-confidence-note"),
  countryCountLabel: document.getElementById("country-count-label"),
};

// App State
const state = {
  ready: false,
  backend: null, // "webgpu" | "wasm"
  dtype: null,
  processor: null,
  visionModel: null,
  countries: [], // Array<{ code: string, name: string }>
  textEmbeds: null, // Float32Array of shape [numCountries * embedDim], L2-normalized
  embedDim: 512,
  pendingFile: null,
  currentObjectUrl: null,
  classifying: false,
  downloadProgress: new Map(), // file -> { loaded, total }
};

// ---------- Helpers ----------

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  const kb = bytes / 1024;
  return `${Math.max(1, Math.round(kb))} KB`;
}

function setProgress(percent, detailText, bytesText = "") {
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  els.progressFill.style.width = `${clamped}%`;
  els.progressBar.setAttribute("aria-valuenow", String(clamped));
  els.loaderPercent.textContent = `${clamped}%`;
  if (detailText !== undefined) els.loaderDetail.textContent = detailText;
  if (bytesText !== undefined) els.loaderBytes.textContent = bytesText;
}

function setStatusBadge(variant, text) {
  els.statusBadge.classList.remove("badge-loading", "badge-ready", "badge-error");
  els.statusBadge.classList.add(`badge-${variant}`);
  els.statusBadgeText.textContent = text;
}

function showError(title, message) {
  els.errorTitle.textContent = title;
  els.errorMessage.textContent = message;
  els.errorBanner.classList.remove("hidden");
}

function hideError() {
  els.errorBanner.classList.add("hidden");
}

function l2Normalize(vec, offset = 0, length = vec.length) {
  let sumSq = 0;
  for (let i = 0; i < length; i++) {
    const v = vec[offset + i];
    sumSq += v * v;
  }
  const invNorm = sumSq > 0 ? 1 / Math.sqrt(sumSq) : 0;
  for (let i = 0; i < length; i++) {
    vec[offset + i] *= invNorm;
  }
}

function softmax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const probs = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    probs[i] = e;
    sum += e;
  }
  const invSum = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < probs.length; i++) {
    probs[i] *= invSum;
  }
  return probs;
}

// Compute a lightweight deterministic key for cached text embeddings
function computeCodesKey(countries, dtype) {
  let hash = 2166136261;
  for (const c of countries) {
    const str = `${c.code}:${c.name}|`;
    for (let i = 0; i < str.length; i++) {
      hash ^= str.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
  }
  return `${MODEL_ID}::${dtype}::${countries.length}::${(hash >>> 0).toString(16)}`;
}

// ---------- IndexedDB Cache for Precomputed Text Embeddings ----------

function openEmbedDB() {
  return new Promise((resolve, reject) => {
    if (!("indexedDB" in window)) {
      resolve(null);
      return;
    }
    const req = indexedDB.open(EMBED_CACHE_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(EMBED_CACHE_STORE)) {
        db.createObjectStore(EMBED_CACHE_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
    req.onblocked = () => resolve(null);
  });
}

async function readCachedEmbeddings(key) {
  try {
    const db = await openEmbedDB();
    if (!db) return null;
    return await new Promise((resolve) => {
      const tx = db.transaction(EMBED_CACHE_STORE, "readonly");
      const req = tx.objectStore(EMBED_CACHE_STORE).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  }
}

async function writeCachedEmbeddings(key, value) {
  try {
    const db = await openEmbedDB();
    if (!db) return;
    await new Promise((resolve) => {
      const tx = db.transaction(EMBED_CACHE_STORE, "readwrite");
      tx.objectStore(EMBED_CACHE_STORE).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {
    // Non-fatal cache error
  }
}

// ---------- Runtime Detection ----------

async function detectPreferredBackend() {
  // Allow opting into WebGPU FP16 via query string (?backend=webgpu).
  // Default to WASM q8 (~147 MB): near-FP32 CLIP accuracy (q4f16 degrades
  // fine-grained flag discrimination), universal browser support, and zero
  // WebGPU execution-provider fallback errors.
  const params = new URLSearchParams(window.location.search);
  if (params.get("backend") === "webgpu" && "gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter?.features?.has("shader-f16")) {
        return { device: "webgpu", dtype: "fp16" };
      }
      if (adapter) {
        return { device: "webgpu", dtype: "fp32" };
      }
    } catch {
      // Fall through to WASM
    }
  }
  return { device: "wasm", dtype: "q8" };
}

// ---------- Country List Loading ----------

async function fetchCountries() {
  const response = await fetch(CODES_URL);
  if (!response.ok) {
    throw new Error(`Failed to fetch country codes (HTTP ${response.status}).`);
  }
  const data = await response.json();
  // Filter to ISO 3166-1 alpha-2 two-letter codes (excludes sub-regions like us-ca, gb-eng)
  const countries = Object.entries(data)
    .filter(([code]) => /^[a-z]{2}$/.test(code))
    .map(([code, name]) => ({ code, name }))
    .sort((a, b) => a.name.localeCompare(b.name));

  if (countries.length === 0) {
    throw new Error("Country list from flagcdn.com was empty.");
  }
  return countries;
}

// ---------- Download Progress Handler ----------

function handleDownloadProgress(info) {
  if (!info || !info.file) return;

  if (info.status === "initiate") {
    state.downloadProgress.set(info.file, { loaded: 0, total: info.total || 0 });
  } else if (info.status === "progress") {
    state.downloadProgress.set(info.file, {
      loaded: info.loaded || 0,
      total: info.total || 0,
    });
  } else if (info.status === "done") {
    const prev = state.downloadProgress.get(info.file);
    const total = prev?.total || info.loaded || 0;
    state.downloadProgress.set(info.file, { loaded: total, total });
  }

  let totalLoaded = 0;
  let totalSize = 0;
  let onnxCount = 0;
  for (const [file, entry] of state.downloadProgress.entries()) {
    totalLoaded += entry.loaded;
    totalSize += entry.total;
    if (file.endsWith(".onnx") && entry.total > 0) onnxCount++;
  }

  if (totalSize > 0) {
    // Wait until both text & vision ONNX files have reported sizes before jumping high
    const denominator = onnxCount >= 2 ? totalSize : Math.max(totalSize, 148 * 1024 * 1024);
    const ratio = Math.min(1, totalLoaded / denominator);
    const shortName = info.file.split("/").pop();
    const bytesLabel =
      onnxCount >= 2
        ? `${formatBytes(totalLoaded)} / ${formatBytes(totalSize)}`
        : `${formatBytes(totalLoaded)} downloaded`;
    setProgress(ratio * 82, `Downloading ${shortName}…`, bytesLabel);
  }
}

// ---------- Model & Text Embedding Initialization ----------

async function loadModelsWithFallback(preferred) {
  const candidates =
    preferred.device === "webgpu"
      ? [preferred, { device: "wasm", dtype: "q8" }]
      : [preferred];

  let lastError = null;
  for (const cfg of candidates) {
    try {
      state.downloadProgress.clear();
      els.backendBadge.textContent =
        cfg.device === "webgpu" ? `WebGPU · ${cfg.dtype}` : `WASM · ${cfg.dtype}`;
      setProgress(2, `Loading CLIP model on ${cfg.device.toUpperCase()}…`, "");

      const [tokenizer, processor, textModel, visionModel] = await Promise.all([
        AutoTokenizer.from_pretrained(MODEL_ID, {
          progress_callback: handleDownloadProgress,
        }),
        AutoProcessor.from_pretrained(MODEL_ID, {
          progress_callback: handleDownloadProgress,
        }),
        CLIPTextModelWithProjection.from_pretrained(MODEL_ID, {
          device: cfg.device,
          dtype: cfg.dtype,
          progress_callback: handleDownloadProgress,
        }),
        CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, {
          device: cfg.device,
          dtype: cfg.dtype,
          progress_callback: handleDownloadProgress,
        }),
      ]);

      return { tokenizer, processor, textModel, visionModel, cfg };
    } catch (err) {
      lastError = err;
      if (cfg.device === "webgpu") {
        console.warn("WebGPU initialization failed, falling back to WASM:", err);
      }
    }
  }
  throw lastError || new Error("Unable to load CLIP model.");
}

async function computeTextEmbeddings(tokenizer, textModel, countries, dtype) {
  const cacheKey = computeCodesKey(countries, dtype);
  const cached = await readCachedEmbeddings(cacheKey);
  if (
    cached &&
    cached.embeds instanceof Float32Array &&
    cached.embedDim > 0 &&
    cached.embeds.length === countries.length * cached.embedDim
  ) {
    setProgress(98, `Loaded cached embeddings for ${countries.length} countries`, "");
    return { embeds: cached.embeds, embedDim: cached.embedDim };
  }

  let embeds = null;
  let embedDim = 512;
  const total = countries.length;

  for (let start = 0; start < total; start += TEXT_BATCH_SIZE) {
    const end = Math.min(start + TEXT_BATCH_SIZE, total);
    const prompts = countries
      .slice(start, end)
      .map((c) => `the national flag of ${c.name}`);

    const textInputs = tokenizer(prompts, { padding: true, truncation: true });
    const { text_embeds } = await textModel(textInputs);

    if (!embeds) {
      embedDim = text_embeds.dims[1];
      embeds = new Float32Array(total * embedDim);
    }

    const batchData = text_embeds.data;
    const batchCount = end - start;
    for (let i = 0; i < batchCount; i++) {
      const srcOffset = i * embedDim;
      const dstOffset = (start + i) * embedDim;
      embeds.set(batchData.subarray(srcOffset, srcOffset + embedDim), dstOffset);
      l2Normalize(embeds, dstOffset, embedDim);
    }

    // Allocate 82%–99% to precomputing text embeddings
    const ratio = end / total;
    setProgress(
      82 + ratio * 17,
      `Indexing country flag prompts (${end} / ${total})…`,
      ""
    );

    // Yield to browser so progress bar renders smoothly
    await new Promise((r) => setTimeout(r, 0));
  }

  await writeCachedEmbeddings(cacheKey, { embeds, embedDim });
  return { embeds, embedDim };
}

async function initializeApp() {
  try {
    setStatusBadge("loading", "Loading model…");
    setProgress(1, "Fetching ISO 3166-1 country list…", "");

    const [preferred, countries] = await Promise.all([
      detectPreferredBackend(),
      fetchCountries(),
    ]);

    state.countries = countries;
    els.countryCountLabel.textContent = `${countries.length} country`;

    const { tokenizer, processor, textModel, visionModel, cfg } =
      await loadModelsWithFallback(preferred);

    state.backend = cfg.device;
    state.dtype = cfg.dtype;
    state.processor = processor;
    state.visionModel = visionModel;

    setProgress(82, `Indexing ${countries.length} country flag prompts…`, "");
    const { embeds, embedDim } = await computeTextEmbeddings(
      tokenizer,
      textModel,
      countries,
      cfg.dtype
    );

    state.textEmbeds = embeds;
    state.embedDim = embedDim;
    state.ready = true;

    // Release text encoder resources once embeddings are precomputed
    if (typeof textModel.dispose === "function") {
      try {
        await textModel.dispose();
      } catch {
        // Ignore dispose errors
      }
    }

    // Update UI to ready state
    setProgress(100, `Ready — ${countries.length} countries indexed`, "");
    els.loaderSpinner.classList.add("hidden");
    els.loaderPanel.classList.add("ready");
    els.loaderTitle.textContent = "Model Ready";
    els.loaderSubtitle.innerHTML =
      `Using <code>${MODEL_ID}</code> (${cfg.device.toUpperCase()} · ${cfg.dtype}) — drop any flag photo below`;
    els.backendBadge.textContent =
      cfg.device === "webgpu" ? `WebGPU · ${cfg.dtype}` : `WASM · ${cfg.dtype}`;
    setStatusBadge("ready", "Ready");

    // If user uploaded a photo while the model was still loading, classify it now
    if (state.pendingFile) {
      const queuedFile = state.pendingFile;
      state.pendingFile = null;
      await classifyFile(queuedFile);
    }
  } catch (err) {
    console.error("Flag Finder initialization error:", err);
    setStatusBadge("error", "Load failed");
    els.loaderSpinner.classList.add("hidden");
    els.loaderTitle.textContent = "Failed to load AI model";
    els.loaderDetail.textContent = err.message || "Unexpected error during initialization.";
    showError(
      "Could not initialize Flag Finder",
      `${err.message || "Unknown error"} Ensure you have an internet connection and reload the page.`
    );
  }
}

// ---------- Image Classification ----------

async function classifyFile(file) {
  if (!state.ready) {
    state.pendingFile = file;
    els.previewOverlay.classList.remove("hidden");
    els.previewOverlayText.textContent = "Waiting for model download…";
    els.resultsEmpty.classList.add("hidden");
    els.resultsList.classList.add("hidden");
    els.lowConfidenceNote.classList.add("hidden");
    els.resultsLoading.classList.remove("hidden");
    els.resultsLoadingText.textContent =
      "Model is still downloading — classification will start automatically.";
    return;
  }

  if (state.classifying) return;
  state.classifying = true;
  hideError();

  els.previewOverlay.classList.remove("hidden");
  els.previewOverlayText.textContent = "Identifying flag…";
  els.resultsEmpty.classList.add("hidden");
  els.resultsList.classList.add("hidden");
  els.lowConfidenceNote.classList.add("hidden");
  els.resultsLoading.classList.remove("hidden");
  els.resultsLoadingText.textContent = `Comparing against ${state.countries.length} countries…`;
  els.resultsMeta.textContent = "";

  try {
    const startTime = performance.now();

    const image = await RawImage.fromBlob(file);
    const imageInputs = await state.processor(image);
    const { image_embeds } = await state.visionModel(imageInputs);

    const imgVec = Float32Array.from(image_embeds.data);
    const dim = state.embedDim;
    l2Normalize(imgVec, 0, dim);

    const numCountries = state.countries.length;
    const textEmbeds = state.textEmbeds;
    const logits = new Float64Array(numCountries);

    for (let i = 0; i < numCountries; i++) {
      const offset = i * dim;
      let dot = 0;
      for (let j = 0; j < dim; j++) {
        dot += imgVec[j] * textEmbeds[offset + j];
      }
      logits[i] = dot * CLIP_LOGIT_SCALE;
    }

    const probs = softmax(logits);
    const scored = new Array(numCountries);
    for (let i = 0; i < numCountries; i++) {
      scored[i] = {
        ...state.countries[i],
        probability: probs[i],
      };
    }
    scored.sort((a, b) => b.probability - a.probability);

    const elapsedMs = Math.round(performance.now() - startTime);
    renderResults(scored.slice(0, 3), elapsedMs);
  } catch (err) {
    console.error("Classification error:", err);
    els.resultsLoading.classList.add("hidden");
    els.resultsEmpty.classList.remove("hidden");
    showError(
      "Classification failed",
      err.message || "Could not process the selected image. Try another PNG, JPG, or WEBP file."
    );
  } finally {
    state.classifying = false;
    els.previewOverlay.classList.add("hidden");
  }
}

function renderResults(top3, elapsedMs) {
  els.resultsLoading.classList.add("hidden");
  els.resultsList.innerHTML = "";

  top3.forEach((item, index) => {
    const rank = index + 1;
    const pct = item.probability * 100;
    const pctDisplay = pct >= 10 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`;

    const li = document.createElement("li");
    li.className = `result-item rank-${rank}`;

    const img = document.createElement("img");
    img.className = "flag-thumb";
    img.src = `${FLAG_IMG_BASE}/${item.code}.png`;
    img.alt = `Flag of ${item.name}`;
    img.loading = "eager";
    img.width = rank === 1 ? 84 : 68;
    img.height = rank === 1 ? 56 : 46;

    const body = document.createElement("div");
    body.className = "result-body";

    const topRow = document.createElement("div");
    topRow.className = "result-top-row";

    const countryWrap = document.createElement("div");
    countryWrap.className = "result-country-wrap";

    const rankPill = document.createElement("span");
    rankPill.className = "rank-pill";
    rankPill.textContent = `#${rank}`;

    const countryName = document.createElement("span");
    countryName.className = "result-country";
    countryName.textContent = item.name;
    countryName.title = item.name;

    countryWrap.append(rankPill, countryName);

    const confText = document.createElement("span");
    confText.className = "result-confidence";
    confText.textContent = pctDisplay;

    topRow.append(countryWrap, confText);

    const track = document.createElement("div");
    track.className = "conf-track";
    const fill = document.createElement("div");
    fill.className = "conf-fill";
    track.appendChild(fill);

    const subRow = document.createElement("div");
    subRow.className = "result-sub-row";

    const iso = document.createElement("span");
    iso.className = "iso-tag";
    iso.textContent = `ISO: ${item.code}`;
    subRow.appendChild(iso);

    if (rank === 1) {
      const label = document.createElement("span");
      label.className = "best-match-label";
      label.textContent = "Best match";
      subRow.appendChild(label);
    }

    body.append(topRow, track, subRow);
    li.append(img, body);
    els.resultsList.appendChild(li);

    // Animate width on next frame
    requestAnimationFrame(() => {
      fill.style.width = `${Math.max(1, Math.min(100, pct))}%`;
    });
  });

  els.resultsList.classList.remove("hidden");
  els.resultsMeta.textContent = `${elapsedMs} ms · ${state.countries.length} flags`;

  if (top3[0] && top3[0].probability < 0.15) {
    els.lowConfidenceNote.classList.remove("hidden");
  } else {
    els.lowConfidenceNote.classList.add("hidden");
  }
}

// ---------- File Handling & UI Events ----------

function handleFileSelection(file) {
  if (!file) return;
  hideError();

  if (!ACCEPTED_TYPES.has(file.type)) {
    showError(
      "Unsupported file format",
      `Please upload a PNG, JPG, or WEBP image (received: ${file.type || "unknown"}).`
    );
    return;
  }

  if (state.currentObjectUrl) {
    URL.revokeObjectURL(state.currentObjectUrl);
  }
  const objectUrl = URL.createObjectURL(file);
  state.currentObjectUrl = objectUrl;

  els.previewImage.src = objectUrl;
  els.previewImage.onload = () => {
    const dims = `${els.previewImage.naturalWidth} × ${els.previewImage.naturalHeight}`;
    els.fileDetails.textContent = `${dims} · ${formatBytes(file.size)}`;
  };
  els.fileName.textContent = file.name || "pasted-image";
  els.fileDetails.textContent = formatBytes(file.size);

  els.dropzone.classList.add("hidden");
  els.previewStage.classList.remove("hidden");
  els.clearBtn.classList.remove("hidden");

  classifyFile(file);
}

function clearSelection() {
  if (state.currentObjectUrl) {
    URL.revokeObjectURL(state.currentObjectUrl);
    state.currentObjectUrl = null;
  }
  state.pendingFile = null;
  els.fileInput.value = "";
  els.previewImage.removeAttribute("src");
  els.previewStage.classList.add("hidden");
  els.previewOverlay.classList.add("hidden");
  els.dropzone.classList.remove("hidden");
  els.clearBtn.classList.add("hidden");
  els.resultsList.classList.add("hidden");
  els.resultsLoading.classList.add("hidden");
  els.lowConfidenceNote.classList.add("hidden");
  els.resultsEmpty.classList.remove("hidden");
  els.resultsMeta.textContent = "";
  hideError();
}

function bindEvents() {
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });

  els.changeBtn.addEventListener("click", () => els.fileInput.click());
  els.clearBtn.addEventListener("click", clearSelection);
  els.errorDismiss.addEventListener("click", hideError);

  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    handleFileSelection(file);
  });

  // Drag & drop (on dropzone and entire document for convenience)
  let dragDepth = 0;
  ["dragenter", "dragover"].forEach((evt) => {
    document.addEventListener(evt, (e) => {
      e.preventDefault();
      if (evt === "dragenter") dragDepth++;
      els.dropzone.classList.add("drag-active");
    });
  });

  document.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      els.dropzone.classList.remove("drag-active");
    }
  });

  document.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    els.dropzone.classList.remove("drag-active");
    const file = e.dataTransfer?.files?.[0];
    handleFileSelection(file);
  });

  // Clipboard paste support
  document.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.kind === "file" && ACCEPTED_TYPES.has(item.type)) {
        const file = item.getAsFile();
        if (file) {
          handleFileSelection(file);
          break;
        }
      }
    }
  });
}

bindEvents();
initializeApp();
