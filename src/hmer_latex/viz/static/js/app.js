// Vanilla JS, no build step -- this is a local dev tool, not a product.

const checkpointSelect = document.getElementById("checkpoint-select");
const sampleSelect = document.getElementById("sample-select");
const sampleImage = document.getElementById("sample-image");
const samplePickerContainer = document.getElementById("sample-picker-container");
const sampleImageContainer = document.getElementById("sample-image-container");
const drawContainer = document.getElementById("draw-container");
const drawCanvas = document.getElementById("draw-canvas");
const drawCanvasCtx = drawCanvas.getContext("2d");
const undoStrokeButton = document.getElementById("undo-stroke-button");
const clearCanvasButton = document.getElementById("clear-canvas-button");
const sourceRadiosContainer = document.getElementById("source-radios");
const variationPanel = document.getElementById("variation-panel");
const variationKnobsContainer = document.getElementById("variation-knobs");
const variationSeedInput = document.getElementById("variation-seed");
const variationRerollButton = document.getElementById("variation-reroll");
const variationResetButton = document.getElementById("variation-reset");
const variationPresetNoneButton = document.getElementById("variation-preset-none");
const variationPresetSmallButton = document.getElementById("variation-preset-small");
const variationPresetLargeButton = document.getElementById("variation-preset-large");
const variationPreview = document.getElementById("variation-preview");
const variationRegimeLabel = document.getElementById("variation-regime-label");
const runButton = document.getElementById("run-button");
const matchIndicator = document.getElementById("match-indicator");
const errorBox = document.getElementById("error-box");
const predLatexBox = document.getElementById("pred-latex");
const refLatexBox = document.getElementById("ref-latex");
const predTypesetBox = document.getElementById("pred-typeset");
const refTypesetBox = document.getElementById("ref-typeset");
const diffBox = document.getElementById("diff-box");
const preprocessedImage = document.getElementById("preprocessed-image");
const overlayCanvas = document.getElementById("overlay-canvas");
const overlayCanvasCtx = overlayCanvas.getContext("2d");
const noActiveTokenHint = document.getElementById("no-active-token-hint");
const crossAttnLabel = document.getElementById("cross-attn-label");
const selfAttnLabel = document.getElementById("self-attn-label");
const selfAttnStrip = document.getElementById("self-attn-strip");
const layerSelect = document.getElementById("layer-select");
const headSelect = document.getElementById("head-select");
const showAllHeadsCheckbox = document.getElementById("show-all-heads-checkbox");
const allHeadsGrid = document.getElementById("all-heads-grid");
const topkLabel = document.getElementById("topk-label");
const topkPanel = document.getElementById("topk-panel");
const vocabWarningBox = document.getElementById("vocab-warning-box");

// Full last /api/infer response (includes cross_attn/self_attn/grid/stride/
// image_size/preprocessed_image), plus which predicted token is "active" --
// the single piece of state that drives both the cross-attention overlay
// and the self-attention strip below. null = no inference result yet;
// -1 = have a result but nothing hovered/clicked yet (no panels shown).
let lastResult = null;
let activeTokenIndex = -1;

// Drawing state for the "Draw" input mode: `strokes` is `number[][][]`
// (strokes -> points -> [x, y]), in canvas-pixel coordinates (the backend
// auto-scales, so these are sent as-is with no client-side normalization).
// `currentStroke` is the in-progress stroke being accumulated between
// pointerdown and pointerup/pointercancel, or null when no pointer is down.
let strokes = [];
let currentStroke = null;

// Cached /api/sources response -- read by updateInputModeVisibility (to
// decide whether the current source supports variations) and by the
// variation-preview/infer paths (to resolve the current source's id),
// so neither needs its own fetch.
let sourcesCache = [];

// Cached /api/variation_spec response ({knobs, levels}), plus the live
// {knob_name: value} map the sliders write into. `knobValues` always has
// one entry per spec knob (seeded at each knob's none_value on load), so
// isVariationDirty/render payloads never have to guard for missing keys.
let variationSpec = null;
let knobValues = {};
// Which level (if any) the current `knobValues` is a /api/variation_sample
// draw from -- "none" / "small" / "large", or null once the user manually
// drags a slider (at that point the values are no longer a draw from any
// level's distribution, just an arbitrary point). Drives the one-line
// regime label ("small draw (seed 1234)" / "manual") and what Reroll
// re-draws.
let activeLevel = null;
// Debounced /api/render guard: each render request captures the counter
// value at send time, and a response is only applied if the counter
// hasn't moved on -- i.e. a newer request wasn't issued while this one
// was in flight. Plain monotonic counter, no need for anything fancier.
let variationRequestCounter = 0;
let variationDebounceTimer = null;

function clearError() {
  errorBox.textContent = "";
}

function showError(message) {
  errorBox.textContent = message;
}

// The selected input-source radio's value: a dataset source id (from
// /api/sources) or the fixed sentinel "draw" for the freehand canvas.
function currentSource() {
  const checked = sourceRadiosContainer.querySelector('input[name="input-mode"]:checked');
  return checked ? checked.value : null;
}

// Shows/hides the vocab-staleness banner near the prediction output, based
// on the /api/infer response's vocab_mismatch/reconstructed_vocab/
// vocab_mismatch_message fields. Hidden whenever vocab_mismatch is
// absent/false (including before any run), so a clean checkpoint never
// shows a stale warning left over from a previous run.
function updateVocabWarning(body) {
  if (!body || !body.vocab_mismatch) {
    vocabWarningBox.hidden = true;
    vocabWarningBox.textContent = "";
    vocabWarningBox.classList.remove("vocab-warning-info", "vocab-warning-severe");
    return;
  }
  vocabWarningBox.hidden = false;
  const message = body.vocab_mismatch_message || "this checkpoint's vocab does not match the current vocab.";
  if (body.reconstructed_vocab) {
    vocabWarningBox.classList.add("vocab-warning-info");
    vocabWarningBox.classList.remove("vocab-warning-severe");
    vocabWarningBox.textContent = `⚠ running against a reconstructed checkpoint-era vocab (decode is correct): ${message}`;
  } else {
    vocabWarningBox.classList.add("vocab-warning-severe");
    vocabWarningBox.classList.remove("vocab-warning-info");
    vocabWarningBox.textContent = `⚠ vocab mismatch -- token ids may not align, treat this output as suspect: ${message}`;
  }
}

function isDrawMode() {
  return currentSource() === "draw";
}

function updateRunButtonState() {
  const hasInput = isDrawMode() ? strokes.length > 0 : !!sampleSelect.value;
  runButton.disabled = !checkpointSelect.value || !hasInput;
}

// Converts a PointerEvent's client coordinates into canvas-pixel
// coordinates, accounting for the canvas's displayed CSS size possibly
// differing from its actual pixel buffer size (width/height attributes).
function canvasPointFromEvent(evt) {
  const rect = drawCanvas.getBoundingClientRect();
  const scaleX = drawCanvas.width / rect.width;
  const scaleY = drawCanvas.height / rect.height;
  return [(evt.clientX - rect.left) * scaleX, (evt.clientY - rect.top) * scaleY];
}

function redrawStrokes() {
  drawCanvasCtx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  drawCanvasCtx.fillStyle = "#fff";
  drawCanvasCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  drawCanvasCtx.strokeStyle = "#000";
  drawCanvasCtx.lineWidth = 3.5;
  drawCanvasCtx.lineCap = "round";
  drawCanvasCtx.lineJoin = "round";
  for (const stroke of strokes) {
    if (stroke.length === 0) continue;
    drawCanvasCtx.beginPath();
    drawCanvasCtx.moveTo(stroke[0][0], stroke[0][1]);
    for (let i = 1; i < stroke.length; i++) {
      drawCanvasCtx.lineTo(stroke[i][0], stroke[i][1]);
    }
    drawCanvasCtx.stroke();
  }
}

function handlePointerDown(evt) {
  evt.preventDefault();
  try {
    drawCanvas.setPointerCapture(evt.pointerId);
  } catch {
    // no-op: capture is a nice-to-have (keeps the stroke tracking even if
    // the pointer leaves the canvas mid-drag) but isn't required for
    // correctness, and some pointer ids (e.g. synthetic events) can't be
    // captured at all.
  }
  currentStroke = [canvasPointFromEvent(evt)];
  drawCanvasCtx.strokeStyle = "#000";
  drawCanvasCtx.lineWidth = 3.5;
  drawCanvasCtx.lineCap = "round";
  drawCanvasCtx.lineJoin = "round";
  drawCanvasCtx.beginPath();
  drawCanvasCtx.moveTo(currentStroke[0][0], currentStroke[0][1]);
}

function handlePointerMove(evt) {
  if (!currentStroke) return;
  const [x, y] = canvasPointFromEvent(evt);
  currentStroke.push([x, y]);
  drawCanvasCtx.lineTo(x, y);
  drawCanvasCtx.stroke();
}

function finishStroke(evt) {
  if (!currentStroke) return;
  if (currentStroke.length > 1) {
    strokes.push(currentStroke);
  }
  currentStroke = null;
  try {
    drawCanvas.releasePointerCapture(evt.pointerId);
  } catch {
    // no-op: capture may already be released (e.g. pointercancel)
  }
  updateRunButtonState();
}

function clearDrawing() {
  strokes = [];
  currentStroke = null;
  redrawStrokes();
  updateRunButtonState();
}

function undoLastStroke() {
  strokes.pop();
  redrawStrokes();
  updateRunButtonState();
}

function updateInputModeVisibility() {
  const drawMode = isDrawMode();
  samplePickerContainer.hidden = drawMode;
  sampleImageContainer.hidden = drawMode;
  drawContainer.hidden = !drawMode;
  const meta = sourcesCache.find((s) => s.id === currentSource());
  variationPanel.hidden = drawMode || !meta || !meta.supports_variations;
  updateRunButtonState();
}

// Mirrors `reduce_attention` in inspect.py, client-side: `fullTensorForToken`
// is the nested-array shape `[layers][heads][...rest]` from
// `cross_attn_full[i]`/`self_attn_full[i]` ("rest" is `(H', W')` for
// cross-attention, `(T',)` for self-attention -- this helper doesn't care,
// it only ever touches the outer two axes and leaves "rest" untouched).
// `layerSel`/`headSel` are each either the string "mean" or an index
// (string or number) into that axis -- same convention as `reduce_attention`
// in inspect.py, whose own signature defaults to `layer="mean", head="mean"`
// (matching this helper's UI default). Note this is NOT the same reduction
// app.py's /api/infer route applies for its precomputed `cross_attn`/
// `self_attn` fields -- that route explicitly passes `layer=last_layer`
// (not "mean"), so this helper's "mean"/"mean" default intentionally
// produces a different (full-layer-averaged) view; passing `layer=<last
// layer index>, head="mean"` here reproduces `cross_attn`/`self_attn`
// exactly (verified against a live /api/infer response -- max abs diff
// ~6e-5, within the backend's own 4-decimal rounding).
function reduceAttention(fullTensorForToken, layerSel, headSel) {
  const perLayer = layerSel === "mean" ? meanOverOuterAxis(fullTensorForToken) : fullTensorForToken[Number(layerSel)];
  return headSel === "mean" ? meanOverOuterAxis(perLayer) : perLayer[Number(headSel)];
}

// Averages a list of same-shaped nested arrays/numbers elementwise over
// the outermost axis, recursing structurally so it works for any trailing
// "rest" shape (grid, vector, or even a bare scalar) without needing to
// know how many axes are left.
function meanOverOuterAxis(items) {
  if (!Array.isArray(items[0])) {
    return items.reduce((a, b) => a + b, 0) / items.length;
  }
  return items[0].map((_, i) => meanOverOuterAxis(items.map((x) => x[i])));
}

// Populates the shared layer/head reduction <select>s once per inference
// run, from the response's `layers`/`heads` counts. Defaults to "mean" for
// both, matching the backend's default reduction.
function populateReductionControls(numLayers, numHeads) {
  layerSelect.innerHTML = "";
  headSelect.innerHTML = "";
  const meanLayerOpt = document.createElement("option");
  meanLayerOpt.value = "mean";
  meanLayerOpt.textContent = "mean";
  layerSelect.appendChild(meanLayerOpt);
  for (let l = 0; l < numLayers; l++) {
    const opt = document.createElement("option");
    opt.value = String(l);
    opt.textContent = `layer ${l}`;
    layerSelect.appendChild(opt);
  }
  layerSelect.value = "mean";

  const meanHeadOpt = document.createElement("option");
  meanHeadOpt.value = "mean";
  meanHeadOpt.textContent = "mean";
  headSelect.appendChild(meanHeadOpt);
  for (let h = 0; h < numHeads; h++) {
    const opt = document.createElement("option");
    opt.value = String(h);
    opt.textContent = `head ${h}`;
    headSelect.appendChild(opt);
  }
  headSelect.value = "mean";
}

async function loadCheckpoints() {
  const res = await fetch("/api/checkpoints");
  const checkpoints = await res.json();
  checkpointSelect.innerHTML = "";
  for (const ckpt of checkpoints) {
    const meta = ckpt.metadata || {};
    const option = document.createElement("option");
    option.value = ckpt.id;

    const parts = [ckpt.id];
    if (meta.encoder !== null && meta.encoder !== undefined) parts.push(meta.encoder);
    if (meta.epoch !== null && meta.epoch !== undefined) parts.push(`ep ${meta.epoch}`);
    if (meta.best_exprate !== null && meta.best_exprate !== undefined) {
      parts.push(`exprate ${(meta.best_exprate * 100).toFixed(1)}%`);
    }
    // Show the vocab file's basename + loaded size inline, so e.g.
    // "vocab_union.json (187)" vs "vocab.json (117)" is visible at a
    // glance without opening the tooltip.
    if (meta.vocab_path) {
      const basename = String(meta.vocab_path).split(/[\\/]/).pop();
      const size =
        meta.vocab_size !== null && meta.vocab_size !== undefined ? ` (${meta.vocab_size})` : "";
      parts.push(`${basename}${size}`);
    }
    option.textContent = parts.join(" | ");

    // title attribute: combine the vocab-mismatch message (if any) with the
    // load_error message (if any) -- both can apply at once (a checkpoint
    // can be both stale-vocab AND unloadable), so neither silently drops.
    const titleParts = [];
    if (meta.vocab_mismatch && meta.vocab_mismatch_message) titleParts.push(meta.vocab_mismatch_message);
    if (!meta.loadable) titleParts.push(meta.load_error || "not loadable");
    if (titleParts.length > 0) option.title = titleParts.join(" | ");

    // `usable` (loadable AND vocab-matched) is what actually gates
    // selection now -- a checkpoint can be `loadable` yet decode through
    // a misaligned vocab, which is exactly what vocab_mismatch catches.
    if (!meta.usable) {
      option.disabled = true;
      option.textContent += meta.vocab_mismatch ? " (vocab mismatch)" : " (not loadable)";
    }
    checkpointSelect.appendChild(option);
  }
  // Prefer the first usable checkpoint as the default selection.
  const firstUsable = Array.from(checkpointSelect.options).find((o) => !o.disabled);
  if (firstUsable) checkpointSelect.value = firstUsable.value;
  updateRunButtonState();
}

// Builds the "Input source" radios from /api/sources plus a fixed "Draw"
// sentinel, caches the response (so updateInputModeVisibility doesn't
// need its own fetch to check supports_variations), and loads the
// default source's samples.
async function loadSources() {
  const res = await fetch("/api/sources");
  sourcesCache = await res.json();

  sourceRadiosContainer.innerHTML = "";
  for (const source of sourcesCache) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "input-mode";
    input.value = source.id;
    if (!source.available) {
      input.disabled = true;
      label.title = source.unavailable_reason || "unavailable";
    }
    input.addEventListener("change", handleSourceChange);
    label.appendChild(input);
    label.appendChild(document.createTextNode(` ${source.label} (${source.count})`));
    sourceRadiosContainer.appendChild(label);
  }
  const drawLabel = document.createElement("label");
  const drawInput = document.createElement("input");
  drawInput.type = "radio";
  drawInput.name = "input-mode";
  drawInput.value = "draw";
  drawInput.addEventListener("change", handleSourceChange);
  drawLabel.appendChild(drawInput);
  drawLabel.appendChild(document.createTextNode(" Draw"));
  sourceRadiosContainer.appendChild(drawLabel);

  const firstAvailable = sourcesCache.find((s) => s.available);
  const defaultInput = sourceRadiosContainer.querySelector(
    `input[value="${firstAvailable ? firstAvailable.id : "draw"}"]`
  );
  if (defaultInput) defaultInput.checked = true;

  updateInputModeVisibility();
  if (!isDrawMode()) {
    await loadSamples(currentSource());
  }
}

async function handleSourceChange() {
  updateInputModeVisibility();
  if (!isDrawMode()) {
    await loadSamples(currentSource());
  }
}

async function loadSamples(sourceId) {
  const res = await fetch(`/api/samples?source=${encodeURIComponent(sourceId)}`);
  const samples = await res.json();
  sampleSelect.innerHTML = "";
  for (const sample of samples) {
    const option = document.createElement("option");
    option.value = sample.id;
    const tags = (sample.tags || []).join(", ");
    option.textContent = `${sample.id} [${tags}] -- ${sample.reference}`;
    sampleSelect.appendChild(option);
  }
  if (samples.length > 0) {
    sampleSelect.value = samples[0].id;
  }
  updateSampleImage();
  scheduleVariationPreviewUpdate();
  updateRunButtonState();
}

function updateSampleImage() {
  if (!sampleSelect.value || isDrawMode()) {
    sampleImage.hidden = true;
    return;
  }
  sampleImage.src = `/api/samples/${encodeURIComponent(currentSource())}/${encodeURIComponent(sampleSelect.value)}/image`;
  sampleImage.hidden = false;
}

// -- Variation panel -----------------------------------------------------
//
// Built entirely from /api/variation_spec rather than hardcoded, so a
// knob added to Python's KNOB_SPEC shows up here with no parallel edit.

async function loadVariationSpec() {
  const res = await fetch("/api/variation_spec");
  variationSpec = await res.json();
  for (const knob of variationSpec.knobs) {
    knobValues[knob.name] = knob.none_value;
  }
  buildVariationPanel();
  updateVariationRegimeLabel();
}

// jpeg_quality's UI value isn't its config value -- 0 means "skip the
// JPEG round-trip entirely" (VariationConfig.jpeg_quality=None), not
// "quality 0". Showing a bare "0" on the slider readout would read as a
// real (if extreme) quality setting, which is exactly backwards -- make
// the "off" meaning visible instead of a trap for whoever's dragging it.
function formatKnobReadout(knob, value) {
  if (knob.name === "jpeg_quality" && Number(value) <= 0) return "off";
  return String(value);
}

function buildKnobRow(knob) {
  const row = document.createElement("div");
  row.className = "variation-knob-row";

  const label = document.createElement("span");
  label.className = "variation-knob-label";
  label.textContent = knob.label;
  row.appendChild(label);

  const input = document.createElement("input");
  input.type = "range";
  input.min = String(knob.min);
  input.max = String(knob.max);
  input.step = String(knob.step);
  input.value = String(knobValues[knob.name]);
  input.dataset.knob = knob.name;

  const readout = document.createElement("span");
  readout.className = "variation-knob-readout";
  readout.textContent = formatKnobReadout(knob, knobValues[knob.name]);

  input.addEventListener("input", () => {
    const value = Number(input.value);
    knobValues[knob.name] = value;
    readout.textContent = formatKnobReadout(knob, value);
    // A manually dragged slider is no longer a draw from any level's
    // distribution -- clear the active-level tracking so the regime
    // label reads "manual" instead of a now-stale level/seed.
    activeLevel = null;
    updateVariationRegimeLabel();
    scheduleVariationPreviewUpdate();
  });

  row.appendChild(input);
  row.appendChild(readout);
  return row;
}

function buildVariationPanel() {
  variationKnobsContainer.innerHTML = "";
  const byGroup = {};
  for (const knob of variationSpec.knobs) {
    (byGroup[knob.group] = byGroup[knob.group] || []).push(knob);
  }
  // Matches variations.py's own three documented groups; a group with no
  // knobs (shouldn't happen today) is simply skipped.
  for (const groupName of ["geometry", "raster", "photometric"]) {
    const knobs = byGroup[groupName];
    if (!knobs) continue;
    const groupDiv = document.createElement("div");
    groupDiv.className = "variation-group";
    const heading = document.createElement("h3");
    heading.textContent = groupName;
    groupDiv.appendChild(heading);
    for (const knob of knobs) {
      groupDiv.appendChild(buildKnobRow(knob));
    }
    variationKnobsContainer.appendChild(groupDiv);
  }
}

// Writes `values` (a flat {knob_name: value} dict -- a level draw, or
// every knob's none_value for Reset) into both `knobValues` and the live
// slider/readout DOM, then re-renders the preview.
function setKnobValues(values) {
  for (const knob of variationSpec.knobs) {
    const value = values[knob.name] !== undefined ? values[knob.name] : knob.none_value;
    knobValues[knob.name] = value;
    const input = variationKnobsContainer.querySelector(`input[data-knob="${knob.name}"]`);
    if (!input) continue;
    input.value = String(value);
    const readout = input.parentElement.querySelector(".variation-knob-readout");
    if (readout) readout.textContent = formatKnobReadout(knob, value);
  }
  scheduleVariationPreviewUpdate();
}

// One compact line naming the regime the sliders currently reflect:
// "<level> draw (seed <seed>)" after a preset/reroll draw, "manual" once
// a slider's been hand-dragged (activeLevel === null), or blank before
// the panel's ever been touched.
function updateVariationRegimeLabel() {
  if (!variationRegimeLabel) return;
  if (activeLevel) {
    variationRegimeLabel.textContent = `${activeLevel} draw (seed ${variationSeedInput.value})`;
  } else {
    variationRegimeLabel.textContent = "manual";
  }
}

// Fetches a fresh draw from `level`'s actual training ranges at the
// given `seed` (the sampling counterpart to the old client-side
// `variationSpec.presets[level]` extreme-corner lookup) and writes it
// into the sliders. Tracks `activeLevel` so Reroll knows what to
// re-draw and the regime label stays honest.
async function applyLevelSample(level, seed) {
  const res = await fetch(
    `/api/variation_sample?level=${encodeURIComponent(level)}&seed=${encodeURIComponent(seed)}`
  );
  const body = await res.json();
  if (!res.ok) {
    showError(body.error || `variation_sample failed (${res.status})`);
    return;
  }
  activeLevel = level;
  variationSeedInput.value = String(body.seed);
  setKnobValues(body.values);
  updateVariationRegimeLabel();
}

// "Dirty" = at least one knob differs from its none_value -- the signal
// that decides whether Run sends a plain sample_id or a variation+seed,
// and whether the preview shows the plain image or a rendered one.
// Gated on the *current* source supporting variations at all: knobValues
// isn't reset on a source switch (there's no need to, since the panel is
// just hidden), so without this check, leaving CROHME with a non-default
// preset active and switching to HME100K/Draw would still read as dirty
// and try to send a variation to a source with no stroke cache.
function isVariationDirty() {
  if (!variationSpec) return false;
  const meta = sourcesCache.find((s) => s.id === currentSource());
  if (!meta || !meta.supports_variations) return false;
  return variationSpec.knobs.some((knob) => knobValues[knob.name] !== knob.none_value);
}

function scheduleVariationPreviewUpdate() {
  if (variationDebounceTimer) clearTimeout(variationDebounceTimer);
  variationDebounceTimer = setTimeout(renderVariationPreview, 150);
}

async function renderVariationPreview() {
  const source = currentSource();
  const meta = sourcesCache.find((s) => s.id === source);
  if (!variationSpec || !meta || !meta.supports_variations || !sampleSelect.value) {
    variationPreview.hidden = true;
    return;
  }

  if (!isVariationDirty()) {
    // No knob has moved off its no-op value -- just show the plain
    // catalog image rather than paying for a render round-trip that
    // would reproduce it byte-for-byte anyway.
    variationPreview.src = `/api/samples/${encodeURIComponent(source)}/${encodeURIComponent(sampleSelect.value)}/image`;
    variationPreview.hidden = false;
    return;
  }

  const requestId = ++variationRequestCounter;
  try {
    const res = await fetch("/api/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source,
        sample_id: sampleSelect.value,
        variation: { ...knobValues },
        seed: Number(variationSeedInput.value) || 0,
      }),
    });
    const body = await res.json();
    // A newer render was requested while this one was in flight --
    // discard this (now-stale) response rather than clobbering a fresher
    // preview with an older one.
    if (requestId !== variationRequestCounter) return;
    if (!res.ok) {
      showError(body.error || `render failed (${res.status})`);
      return;
    }
    variationPreview.src = body.image;
    variationPreview.hidden = false;
  } catch (err) {
    if (requestId === variationRequestCounter) showError(String(err));
  }
}

// Attaches hover/click handlers to a token chip that corresponds to a real
// predicted token (has a predIdx into `tokens`/`cross_attn`/`self_attn`).
// "del" diff ops render a reference-only token with no predIdx -- those
// aren't hoverable since there's no attention data for them.
function makeHoverable(span, predIdx) {
  span.dataset.predIdx = String(predIdx);
  span.addEventListener("mouseenter", () => setActiveToken(predIdx));
  span.addEventListener("click", () => setActiveToken(predIdx));
}

// Tints a predicted-token chip's bottom border by how confident the model
// was in the token it actually picked (`topk[predIdx][0].prob`) -- a
// second, low-key visual channel (border opacity/thickness, not
// background) chosen specifically so it composes with rather than fights
// the existing equal/sub/ins/del background coloring. Uncertain tokens
// get a more opaque/thicker underline so they visibly "pop"; confident
// tokens get a thin, near-invisible one. `.tok` has a transparent
// border-bottom by default so untinted chips (e.g. no topk data) don't
// shift layout.
function applyConfidenceTint(span, predIdx, topk) {
  if (!topk || !topk[predIdx]) return;
  const prob = topk[predIdx][0].prob;
  const uncertainty = Math.min(1, Math.max(0, 1 - prob));
  const thickness = 1.5 + 3 * uncertainty; // px, 1.5..4.5
  span.style.borderBottom = `${thickness.toFixed(1)}px solid rgba(161, 22, 22, ${(0.15 + 0.7 * uncertainty).toFixed(3)})`;
  span.title = `model confidence in this token: ${(prob * 100).toFixed(1)}%`;
}

// `diff` is null for canvas (freehand) input, since there's no ground
// truth to align against -- render plain, undecorated (but still
// hoverable/clickable, still confidence-tinted) chips for each predicted
// token instead of calling into the align_tokens-derived diff rendering.
function renderDiffTokens(diff, predTokens, refTokens, topk) {
  diffBox.innerHTML = "";
  if (diff === null) {
    predTokens.forEach((tok, predIdx) => {
      const span = document.createElement("span");
      span.className = "tok tok-equal";
      span.textContent = tok;
      makeHoverable(span, predIdx);
      applyConfidenceTint(span, predIdx, topk);
      diffBox.appendChild(span);
      diffBox.appendChild(document.createTextNode(" "));
    });
    updateActiveTokenHighlight();
    return;
  }
  for (const [op, predIdx, refIdx] of diff) {
    if (op === "equal") {
      const span = document.createElement("span");
      span.className = "tok tok-equal";
      span.textContent = predTokens[predIdx];
      makeHoverable(span, predIdx);
      applyConfidenceTint(span, predIdx, topk);
      diffBox.appendChild(span);
    } else if (op === "sub") {
      const oldSpan = document.createElement("span");
      oldSpan.className = "tok tok-sub";
      oldSpan.textContent = refTokens[refIdx];
      diffBox.appendChild(oldSpan);
      const newSpan = document.createElement("span");
      newSpan.className = "tok tok-sub-new";
      newSpan.textContent = predTokens[predIdx];
      makeHoverable(newSpan, predIdx);
      applyConfidenceTint(newSpan, predIdx, topk);
      diffBox.appendChild(newSpan);
    } else if (op === "ins") {
      const span = document.createElement("span");
      span.className = "tok tok-ins";
      span.textContent = predTokens[predIdx];
      makeHoverable(span, predIdx);
      applyConfidenceTint(span, predIdx, topk);
      diffBox.appendChild(span);
    } else if (op === "del") {
      const span = document.createElement("span");
      span.className = "tok tok-del";
      span.textContent = refTokens[refIdx];
      diffBox.appendChild(span);
    }
    diffBox.appendChild(document.createTextNode(" "));
  }
  updateActiveTokenHighlight();
}

function updateActiveTokenHighlight() {
  for (const span of diffBox.querySelectorAll(".tok[data-pred-idx]")) {
    span.classList.toggle("tok-active", Number(span.dataset.predIdx) === activeTokenIndex);
  }
}

function setActiveToken(idx) {
  activeTokenIndex = idx;
  updateActiveTokenHighlight();
  renderCrossAttnOverlay();
  renderSelfAttnStrip();
  renderTopkPanel();
}

// Draws a single (H', W') attention grid (a softmax distribution over
// grid cells) as a semi-transparent heatmap onto `canvas`/`ctx`, scaled to
// (imgW, imgH) via `stride`. Each grid cell (r, c) maps to the pixel rect
// (c*stride, r*stride, stride, stride), clipped to image_size -- same
// convention the backend documents in app.py. Opacity per cell is
// normalized against this grid's own max so low-attention tokens/heads
// still show a visible (if faint) peak rather than being invisible.
// Shared by the main overlay and each small-multiple in the all-heads
// view, parameterized by target canvas and `alphaScale` (the max opacity
// at the grid's own peak) rather than duplicated.
function drawAttentionOverlay(canvas, ctx, grid, gridH, gridW, stride, imgW, imgH, alphaScale = 0.75) {
  canvas.width = imgW;
  canvas.height = imgH;
  ctx.clearRect(0, 0, imgW, imgH);

  let maxVal = 0;
  for (let r = 0; r < gridH; r++) {
    for (let c = 0; c < gridW; c++) {
      maxVal = Math.max(maxVal, grid[r][c]);
    }
  }
  if (maxVal <= 0) maxVal = 1; // degenerate guard, shouldn't happen with real data

  for (let r = 0; r < gridH; r++) {
    for (let c = 0; c < gridW; c++) {
      const x = c * stride;
      const y = r * stride;
      if (x >= imgW || y >= imgH) continue;
      const w = Math.min(stride, imgW - x);
      const h = Math.min(stride, imgH - y);
      const alpha = Math.min(1, grid[r][c] / maxVal) * alphaScale;
      ctx.fillStyle = `rgba(220, 30, 30, ${alpha})`;
      ctx.fillRect(x, y, w, h);
    }
  }
}

// Small-multiples view: one miniature overlay per head, for a single
// layer. Lets you see what any one head is actually doing instead of the
// pooled (mean-over-heads) signal the main overlay shows by default --
// the specific problem called out in the M5 plan. Layer choice: while
// "show all heads" is active, the shared layer <select> is ignored and
// this always uses the LAST decoder layer (matching the plan's note that
// mean-over-layers is less interpretable than picking a specific layer,
// and the backend's own default-reduction choice of last-layer for the
// same reason) -- simpler than cross-wiring "mean" to also mean something
// here, and the control's own label calls this out.
function renderAllHeadsGrid(fullTensorForToken, gridH, gridW, stride, imgW, imgH, numLayers, numHeads) {
  allHeadsGrid.innerHTML = "";
  const lastLayer = numLayers - 1;
  const layerData = fullTensorForToken[lastLayer]; // [heads][H'][W']
  const imgSrc = preprocessedImage.src;

  for (let head = 0; head < numHeads; head++) {
    const cell = document.createElement("div");
    cell.className = "all-heads-cell";

    const label = document.createElement("div");
    label.className = "all-heads-cell-label";
    label.textContent = `layer ${lastLayer}, head ${head}`;
    cell.appendChild(label);

    const miniContainer = document.createElement("div");
    miniContainer.className = "all-heads-mini-container";
    const miniImg = document.createElement("img");
    miniImg.className = "all-heads-mini-image";
    miniImg.src = imgSrc;
    const miniCanvas = document.createElement("canvas");
    miniCanvas.className = "all-heads-mini-canvas";
    miniContainer.appendChild(miniImg);
    miniContainer.appendChild(miniCanvas);
    cell.appendChild(miniContainer);
    allHeadsGrid.appendChild(cell);

    drawAttentionOverlay(miniCanvas, miniCanvas.getContext("2d"), layerData[head], gridH, gridW, stride, imgW, imgH);
  }
}

function renderCrossAttnOverlay() {
  if (!lastResult || activeTokenIndex < 0) {
    overlayCanvas.hidden = true;
    allHeadsGrid.innerHTML = "";
    noActiveTokenHint.hidden = false;
    noActiveTokenHint.textContent = lastResult
      ? "Hover or click a predicted token above to see its cross-attention overlay."
      : "Run inference, then hover/click a predicted token above to see what the model attended to.";
    crossAttnLabel.textContent = "";
    return;
  }
  noActiveTokenHint.hidden = true;

  const {
    grid,
    stride,
    image_size: imageSize,
    cross_attn_full: crossAttnFull,
    tokens,
    layers: numLayers,
    heads: numHeads,
  } = lastResult;
  const [gridH, gridW] = grid;
  const [imgH, imgW] = imageSize;
  const fullTensorForToken = crossAttnFull[activeTokenIndex]; // [layers][heads][H'][W']

  const gridLabel = `grid ${gridH}x${gridW}, stride ${stride}`;

  if (showAllHeadsCheckbox.checked) {
    overlayCanvas.hidden = true;
    renderAllHeadsGrid(fullTensorForToken, gridH, gridW, stride, imgW, imgH, numLayers, numHeads);
    crossAttnLabel.textContent = `-- token ${activeTokenIndex}: "${tokens[activeTokenIndex]}" (all heads, last layer) -- ${gridLabel}`;
  } else {
    allHeadsGrid.innerHTML = "";
    overlayCanvas.hidden = false;
    const reducedGrid = reduceAttention(fullTensorForToken, layerSelect.value, headSelect.value);
    drawAttentionOverlay(overlayCanvas, overlayCanvasCtx, reducedGrid, gridH, gridW, stride, imgW, imgH);
    crossAttnLabel.textContent = `-- token ${activeTokenIndex}: "${tokens[activeTokenIndex]}" (layer ${layerSelect.value}, head ${headSelect.value}) -- ${gridLabel}`;
  }
}

// Renders self_attn_full[activeTokenIndex] (reduced client-side to length
// i+1: position 0 is <sos>, positions 1..i are tokens[0..i-1]) as a row of
// chips, background intensity proportional to attention weight. Reuses
// the .tok chip look from the diff row so this doesn't read as a visually
// disconnected second representation.
function renderSelfAttnStrip() {
  selfAttnStrip.innerHTML = "";
  if (!lastResult || activeTokenIndex < 0) {
    selfAttnLabel.textContent = "";
    return;
  }
  const { self_attn_full: selfAttnFull, tokens } = lastResult;
  const weights = reduceAttention(selfAttnFull[activeTokenIndex], layerSelect.value, headSelect.value);
  selfAttnLabel.textContent = `-- token ${activeTokenIndex}: "${tokens[activeTokenIndex]}" attending back over <sos> + tokens[0..${activeTokenIndex - 1}] (layer ${layerSelect.value}, head ${headSelect.value})`;

  const maxVal = Math.max(...weights, 1e-9);
  for (let pos = 0; pos < weights.length; pos++) {
    const weight = weights[pos];
    const label = pos === 0 ? "<sos>" : tokens[pos - 1];
    const cell = document.createElement("span");
    cell.className = "tok self-attn-cell";
    const intensity = weight / maxVal; // 0..1, relative to this row's own max
    const alpha = 0.12 + 0.75 * intensity;
    cell.style.background = `rgba(43, 108, 176, ${alpha})`;
    cell.title = `position ${pos} (${label}): attention weight ${weight.toFixed(4)}`;

    const text = document.createElement("span");
    text.textContent = label;
    cell.appendChild(text);

    const weightLabel = document.createElement("span");
    weightLabel.className = "self-attn-weight";
    weightLabel.textContent = weight.toFixed(3);
    cell.appendChild(weightLabel);

    selfAttnStrip.appendChild(cell);
  }
}

// Renders topk[activeTokenIndex] (up to 5 candidates, sorted descending by
// prob) as a small panel of rows -- token string, a probability bar, and
// the numeric value. topk[i][0] is always the token the model actually
// picked (same guarantee the backend documents), so that row is marked
// distinctly (bold + a "chosen" badge) as an anchor, even though its
// value is redundant with the confidence tint on the diff chip above.
function renderTopkPanel() {
  topkPanel.innerHTML = "";
  if (!lastResult || activeTokenIndex < 0) {
    topkLabel.textContent = "";
    return;
  }
  const { topk, tokens } = lastResult;
  const candidates = topk[activeTokenIndex];
  topkLabel.textContent = `-- token ${activeTokenIndex}: "${tokens[activeTokenIndex]}" top-${candidates.length} candidates`;

  candidates.forEach((cand, i) => {
    const row = document.createElement("div");
    row.className = "topk-row" + (i === 0 ? " topk-row-chosen" : "");

    const tokenLabel = document.createElement("span");
    tokenLabel.className = "topk-token";
    tokenLabel.textContent = cand.token;
    if (i === 0) {
      const badge = document.createElement("span");
      badge.className = "topk-chosen-badge";
      badge.textContent = "chosen";
      tokenLabel.appendChild(badge);
    }
    row.appendChild(tokenLabel);

    const barContainer = document.createElement("span");
    barContainer.className = "topk-bar-container";
    const bar = document.createElement("span");
    bar.className = "topk-bar";
    bar.style.width = `${Math.max(2, cand.prob * 100)}%`;
    barContainer.appendChild(bar);
    row.appendChild(barContainer);

    const probLabel = document.createElement("span");
    probLabel.className = "topk-prob";
    probLabel.textContent = cand.prob.toFixed(4);
    row.appendChild(probLabel);

    topkPanel.appendChild(row);
  });
}

// Attempts to typeset `latexStr` (the space-joined token string already
// returned by /api/infer, e.g. "\frac 1 { 1 9 2 }" -- LaTeX itself ignores
// whitespace between tokens in essentially all contexts that matter here,
// so this is safe to feed to KaTeX as-is) into `container` via katex.render.
// On success, shows the typeset math. On failure (KaTeX throws a ParseError
// for malformed/unbalanced LaTeX -- expected to happen often, especially
// for ground truth and early-training predictions per the plan doc), shows
// a small, clearly-marked "couldn't render" state instead of letting the
// exception propagate -- this must never break the rest of the page.
// `placeholderText`, if given, is shown verbatim (no typeset attempt) --
// used for the "(no ground truth -- freehand input)" case.
function renderTypeset(container, latexStr, placeholderText) {
  container.innerHTML = "";
  container.classList.remove("typeset-error");

  if (placeholderText !== undefined) {
    const span = document.createElement("span");
    span.className = "latex-box-placeholder";
    span.textContent = placeholderText;
    container.appendChild(span);
    return;
  }

  try {
    katex.render(latexStr, container, { throwOnError: true, displayMode: true });
  } catch (err) {
    container.innerHTML = "";
    container.classList.add("typeset-error");

    const label = document.createElement("div");
    label.className = "typeset-error-label";
    label.textContent = "⚠ couldn't render as LaTeX";
    container.appendChild(label);

    const raw = document.createElement("div");
    raw.className = "latex-box";
    raw.textContent = latexStr;
    container.appendChild(raw);

    const detail = document.createElement("span");
    detail.className = "typeset-error-detail";
    detail.textContent = err && err.message ? err.message : String(err);
    container.appendChild(detail);
  }
}

async function runInference() {
  clearError();
  matchIndicator.textContent = "";
  predLatexBox.textContent = "";
  refLatexBox.textContent = "";
  predTypesetBox.innerHTML = "";
  predTypesetBox.classList.remove("typeset-error");
  refTypesetBox.innerHTML = "";
  refTypesetBox.classList.remove("typeset-error");
  diffBox.innerHTML = "";
  lastResult = null;
  activeTokenIndex = -1;
  updateVocabWarning(null);
  preprocessedImage.hidden = true;
  overlayCanvas.hidden = true;
  allHeadsGrid.innerHTML = "";
  showAllHeadsCheckbox.checked = false;
  renderSelfAttnStrip();
  renderTopkPanel();

  runButton.disabled = true;
  try {
    let requestBody;
    if (isDrawMode()) {
      requestBody = { checkpoint_id: checkpointSelect.value, strokes };
    } else {
      requestBody = {
        checkpoint_id: checkpointSelect.value,
        source: currentSource(),
        sample_id: sampleSelect.value,
      };
      // Only send variation/seed when the panel is actually dirty --
      // matches the preview's own plain-vs-rendered split, and keeps a
      // "None"-preset run byte-identical to a plain sample run.
      if (isVariationDirty()) {
        requestBody.variation = { ...knobValues };
        requestBody.seed = Number(variationSeedInput.value) || 0;
      }
    }
    const res = await fetch("/api/infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestBody),
    });
    const body = await res.json();
    if (!res.ok) {
      showError(body.error || `request failed (${res.status})`);
      return;
    }

    lastResult = body;
    updateVocabWarning(body);
    populateReductionControls(body.layers, body.heads);

    predLatexBox.textContent = body.latex;
    renderTypeset(predTypesetBox, body.latex);
    renderDiffTokens(body.diff, body.tokens, body.reference_tokens, body.topk);

    if (body.reference === null) {
      refLatexBox.textContent = "(no ground truth -- freehand input)";
      renderTypeset(refTypesetBox, null, "(no ground truth -- freehand input)");
      matchIndicator.textContent = "";
      matchIndicator.className = "";
    } else {
      refLatexBox.textContent = body.reference;
      renderTypeset(refTypesetBox, body.reference);
      matchIndicator.textContent = body.exact_match ? "EXACT MATCH" : "MISMATCH";
      matchIndicator.className = body.exact_match ? "match-true" : "match-false";
    }

    preprocessedImage.src = body.preprocessed_image;
    preprocessedImage.hidden = false;

    // Default to the first predicted token so the panels show something
    // useful right away, rather than an empty prompt state.
    setActiveToken(body.tokens.length > 0 ? 0 : -1);
  } catch (err) {
    showError(String(err));
  } finally {
    updateRunButtonState();
  }
}

checkpointSelect.addEventListener("change", updateRunButtonState);
sampleSelect.addEventListener("change", () => {
  updateSampleImage();
  scheduleVariationPreviewUpdate();
  updateRunButtonState();
});
runButton.addEventListener("click", runInference);

variationPresetNoneButton.addEventListener("click", () => {
  applyLevelSample("none", Number(variationSeedInput.value) || 0).catch((err) => showError(String(err)));
});
variationPresetSmallButton.addEventListener("click", () => {
  applyLevelSample("small", Number(variationSeedInput.value) || 0).catch((err) => showError(String(err)));
});
variationPresetLargeButton.addEventListener("click", () => {
  applyLevelSample("large", Number(variationSeedInput.value) || 0).catch((err) => showError(String(err)));
});
variationResetButton.addEventListener("click", () => {
  const noneValues = {};
  for (const knob of variationSpec.knobs) noneValues[knob.name] = knob.none_value;
  activeLevel = null;
  updateVariationRegimeLabel();
  setKnobValues(noneValues);
});
// Reroll walks the actual training distribution: when a level is active,
// a new seed re-draws THAT level's sample (the behavioral heart of this
// fix -- previously every preset click/reroll just re-displayed the same
// fixed worst-case corner, since the range knobs weren't sampled at all).
// With no active level (manual sliders, or before any preset's been
// clicked), Reroll only changes the seed that the *amplitude* knobs'
// stochastic stages (warp/jitter/dropout/truncation/illumination/
// texture/jpeg) consume inside render_variant, same as before.
variationRerollButton.addEventListener("click", () => {
  const seed = Math.floor(Math.random() * 1_000_000_000);
  variationSeedInput.value = String(seed);
  if (activeLevel) {
    applyLevelSample(activeLevel, seed).catch((err) => showError(String(err)));
  } else {
    scheduleVariationPreviewUpdate();
  }
});
variationSeedInput.addEventListener("input", () => {
  // A manually typed seed, same as Reroll, re-draws the active level at
  // the new seed rather than leaving stale knob values paired with a
  // seed that no longer produced them.
  if (activeLevel) {
    applyLevelSample(activeLevel, Number(variationSeedInput.value) || 0).catch((err) =>
      showError(String(err))
    );
  } else {
    updateVariationRegimeLabel();
    scheduleVariationPreviewUpdate();
  }
});

drawCanvas.addEventListener("pointerdown", handlePointerDown);
drawCanvas.addEventListener("pointermove", handlePointerMove);
drawCanvas.addEventListener("pointerup", finishStroke);
drawCanvas.addEventListener("pointercancel", finishStroke);
undoStrokeButton.addEventListener("click", undoLastStroke);
clearCanvasButton.addEventListener("click", clearDrawing);

redrawStrokes(); // paint the initial blank-white canvas

// Shared layer/head reduction controls drive both attention panels at
// once -- a change re-renders both instantly from already-fetched data,
// no network call. The "show all heads" toggle only affects the
// cross-attention panel (see renderCrossAttnOverlay/renderAllHeadsGrid).
layerSelect.addEventListener("change", () => {
  renderCrossAttnOverlay();
  renderSelfAttnStrip();
});
headSelect.addEventListener("change", () => {
  renderCrossAttnOverlay();
  renderSelfAttnStrip();
});
showAllHeadsCheckbox.addEventListener("change", renderCrossAttnOverlay);

loadCheckpoints().catch((err) => showError(String(err)));
loadVariationSpec().catch((err) => showError(String(err)));
loadSources().catch((err) => showError(String(err)));
