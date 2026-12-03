// Vanilla JS, no build step -- this is a local dev tool, not a product.

const checkpointSelect = document.getElementById("checkpoint-select");
const sampleSelect = document.getElementById("sample-select");
const sampleImage = document.getElementById("sample-image");
const runButton = document.getElementById("run-button");
const matchIndicator = document.getElementById("match-indicator");
const errorBox = document.getElementById("error-box");
const predLatexBox = document.getElementById("pred-latex");
const refLatexBox = document.getElementById("ref-latex");
const diffBox = document.getElementById("diff-box");
const preprocessedImage = document.getElementById("preprocessed-image");
const overlayCanvas = document.getElementById("overlay-canvas");
const overlayCanvasCtx = overlayCanvas.getContext("2d");
const noActiveTokenHint = document.getElementById("no-active-token-hint");
const crossAttnLabel = document.getElementById("cross-attn-label");
const selfAttnLabel = document.getElementById("self-attn-label");
const selfAttnStrip = document.getElementById("self-attn-strip");

// Full last /api/infer response (includes cross_attn/self_attn/grid/stride/
// image_size/preprocessed_image), plus which predicted token is "active" --
// the single piece of state that drives both the cross-attention overlay
// and the self-attention strip below. null = no inference result yet;
// -1 = have a result but nothing hovered/clicked yet (no panels shown).
let lastResult = null;
let activeTokenIndex = -1;

function clearError() {
  errorBox.textContent = "";
}

function showError(message) {
  errorBox.textContent = message;
}

function updateRunButtonState() {
  runButton.disabled = !checkpointSelect.value || !sampleSelect.value;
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
    if (meta.epoch !== null && meta.epoch !== undefined) parts.push(`epoch ${meta.epoch}`);
    if (meta.best_exprate !== null && meta.best_exprate !== undefined) {
      parts.push(`exprate ${(meta.best_exprate * 100).toFixed(1)}%`);
    }
    option.textContent = parts.join(" | ");

    if (!meta.loadable) {
      option.disabled = true;
      option.title = meta.load_error || "not loadable";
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

function renderDiffTokens(diff, predTokens, refTokens) {
  diffBox.innerHTML = "";
  for (const [op, predIdx, refIdx] of diff) {
    if (op === "equal") {
      const span = document.createElement("span");
      span.className = "tok tok-equal";
      span.textContent = predTokens[predIdx];
      makeHoverable(span, predIdx);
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
      diffBox.appendChild(newSpan);
    } else if (op === "ins") {
      const span = document.createElement("span");
      span.className = "tok tok-ins";
      span.textContent = predTokens[predIdx];
      makeHoverable(span, predIdx);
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
}

// Draws cross_attn[activeTokenIndex] (an (H', W') grid, a softmax
// distribution over grid cells) as a semi-transparent heatmap on top of
// the preprocessed image. Each grid cell (r, c) maps to the pixel rect
// (c*stride, r*stride, stride, stride), clipped to image_size -- same
// convention the backend documents in app.py. Opacity per cell is
// normalized against this token's own max so low-attention tokens still
// show a visible (if faint) peak rather than being invisible.
function renderCrossAttnOverlay() {
  if (!lastResult || activeTokenIndex < 0) {
    overlayCanvas.hidden = true;
    noActiveTokenHint.hidden = false;
    noActiveTokenHint.textContent = lastResult
      ? "Hover or click a predicted token above to see its cross-attention overlay."
      : "Run inference, then hover/click a predicted token above to see what the model attended to.";
    crossAttnLabel.textContent = "";
    return;
  }
  noActiveTokenHint.hidden = true;
  overlayCanvas.hidden = false;

  const { grid, stride, image_size: imageSize, cross_attn: crossAttn, tokens } = lastResult;
  const [gridH, gridW] = grid;
  const [imgH, imgW] = imageSize;
  const map = crossAttn[activeTokenIndex];

  overlayCanvas.width = imgW;
  overlayCanvas.height = imgH;
  overlayCanvasCtx.clearRect(0, 0, imgW, imgH);

  let maxVal = 0;
  for (let r = 0; r < gridH; r++) {
    for (let c = 0; c < gridW; c++) {
      maxVal = Math.max(maxVal, map[r][c]);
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
      const alpha = Math.min(1, map[r][c] / maxVal) * 0.75;
      overlayCanvasCtx.fillStyle = `rgba(220, 30, 30, ${alpha})`;
      overlayCanvasCtx.fillRect(x, y, w, h);
    }
  }

  crossAttnLabel.textContent = `-- token ${activeTokenIndex}: "${tokens[activeTokenIndex]}"`;
}

// Renders self_attn[activeTokenIndex] (length i+1: position 0 is <sos>,
// positions 1..i are tokens[0..i-1]) as a row of chips, background
// intensity proportional to attention weight. Reuses the .tok chip look
// from the diff row so this doesn't read as a visually disconnected
// second representation.
function renderSelfAttnStrip() {
  selfAttnStrip.innerHTML = "";
  if (!lastResult || activeTokenIndex < 0) {
    selfAttnLabel.textContent = "";
    return;
  }
  const { self_attn: selfAttn, tokens } = lastResult;
  const weights = selfAttn[activeTokenIndex];
  selfAttnLabel.textContent = `-- token ${activeTokenIndex}: "${tokens[activeTokenIndex]}" attending back over <sos> + tokens[0..${activeTokenIndex - 1}]`;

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

async function runInference() {
  clearError();
  matchIndicator.textContent = "";
  predLatexBox.textContent = "";
  refLatexBox.textContent = "";
  diffBox.innerHTML = "";
  lastResult = null;
  activeTokenIndex = -1;
  preprocessedImage.hidden = true;
  overlayCanvas.hidden = true;
  renderSelfAttnStrip();

  runButton.disabled = true;
  try {
    const res = await fetch("/api/infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        checkpoint_id: checkpointSelect.value,
        sample_id: sampleSelect.value,
      }),
    });
    const body = await res.json();
    if (!res.ok) {
      showError(body.error || `request failed (${res.status})`);
      return;
    }

    lastResult = body;

    predLatexBox.textContent = body.latex;
    refLatexBox.textContent = body.reference;
    renderDiffTokens(body.diff, body.tokens, body.reference_tokens);

    matchIndicator.textContent = body.exact_match ? "EXACT MATCH" : "MISMATCH";
    matchIndicator.className = body.exact_match ? "match-true" : "match-false";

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

loadCheckpoints().catch((err) => showError(String(err)));
loadSamples().catch((err) => showError(String(err)));
