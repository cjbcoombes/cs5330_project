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

function renderDiffTokens(diff, predTokens, refTokens) {
  diffBox.innerHTML = "";
  for (const [op, predIdx, refIdx] of diff) {
    if (op === "equal") {
      const span = document.createElement("span");
      span.className = "tok tok-equal";
      span.textContent = predTokens[predIdx];
      diffBox.appendChild(span);
    } else if (op === "sub") {
      const oldSpan = document.createElement("span");
      oldSpan.className = "tok tok-sub";
      oldSpan.textContent = refTokens[refIdx];
      diffBox.appendChild(oldSpan);
      const newSpan = document.createElement("span");
      newSpan.className = "tok tok-sub-new";
      newSpan.textContent = predTokens[predIdx];
      diffBox.appendChild(newSpan);
    } else if (op === "ins") {
      const span = document.createElement("span");
      span.className = "tok tok-ins";
      span.textContent = predTokens[predIdx];
      diffBox.appendChild(span);
    } else if (op === "del") {
      const span = document.createElement("span");
      span.className = "tok tok-del";
      span.textContent = refTokens[refIdx];
      diffBox.appendChild(span);
    }
    diffBox.appendChild(document.createTextNode(" "));
  }
}

async function runInference() {
  clearError();
  matchIndicator.textContent = "";
  predLatexBox.textContent = "";
  refLatexBox.textContent = "";
  diffBox.innerHTML = "";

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

    predLatexBox.textContent = body.latex;
    refLatexBox.textContent = body.reference;
    renderDiffTokens(body.diff, body.tokens, body.reference_tokens);

    matchIndicator.textContent = body.exact_match ? "EXACT MATCH" : "MISMATCH";
    matchIndicator.className = body.exact_match ? "match-true" : "match-false";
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
