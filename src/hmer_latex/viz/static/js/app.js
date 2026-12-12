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
const modeSampleRadio = document.getElementById("mode-sample");
const modeDrawRadio = document.getElementById("mode-draw");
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

function clearError() {
  errorBox.textContent = "";
}

function showError(message) {
  errorBox.textContent = message;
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
  return modeDrawRadio.checked;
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
    if (meta.vocab_mismatch && meta.vocab_size !== null && meta.vocab_size !== undefined) {
      parts.push(`⚠ vocab ${meta.vocab_size}`);
    }
    option.textContent = parts.join(" | ");

    // title attribute: combine the vocab-mismatch message (if any) with the
    // load_error message (if any) -- both can apply at once (a checkpoint
    // can be both stale-vocab AND unloadable), so neither silently drops.
    const titleParts = [];
    if (meta.vocab_mismatch && meta.vocab_mismatch_message) titleParts.push(meta.vocab_mismatch_message);
    if (!meta.loadable) titleParts.push(meta.load_error || "not loadable");
    if (titleParts.length > 0) option.title = titleParts.join(" | ");

    if (!meta.loadable) {
      option.disabled = true;
      option.textContent += " (not loadable)";
    }
    checkpointSelect.appendChild(option);
  }
  // Prefer the first loadable checkpoint as the default selection.
  const firstLoadable = Array.from(checkpointSelect.options).find((o) => !o.disabled);
  if (firstLoadable) checkpointSelect.value = firstLoadable.value;
  updateRunButtonState();
}

async function loadSamples() {
  const res = await fetch("/api/samples");
  const samples = await res.json();
  sampleSelect.innerHTML = "";
  for (const sample of samples) {
    const option = document.createElement("option");
    option.value = sample.id;
    option.textContent = `${sample.filename} -- ${sample.reference}`;
    sampleSelect.appendChild(option);
  }
  if (samples.length > 0) {
    sampleSelect.value = samples[0].id;
    updateSampleImage();
  }
  updateRunButtonState();
}

function updateSampleImage() {
  if (!sampleSelect.value) {
    sampleImage.hidden = true;
    return;
  }
  sampleImage.src = `/api/samples/${encodeURIComponent(sampleSelect.value)}/image`;
  sampleImage.hidden = false;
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
    const requestBody = isDrawMode()
      ? { checkpoint_id: checkpointSelect.value, strokes }
      : { checkpoint_id: checkpointSelect.value, sample_id: sampleSelect.value };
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
  updateRunButtonState();
});
runButton.addEventListener("click", runInference);

modeSampleRadio.addEventListener("change", updateInputModeVisibility);
modeDrawRadio.addEventListener("change", updateInputModeVisibility);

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
loadSamples().catch((err) => showError(String(err)));
