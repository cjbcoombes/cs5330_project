# Visualization tool: goals & requirements

A local Flask-served web tool for interactively inspecting model behavior on
single images: what it predicts, where it's looking, and what it considered
instead. Primarily a debugging/analysis aid, secondarily something to pull
figures/examples from for the writeup.

This document is scope and requirements only -- no implementation details,
route structures, or code design. Those get planned separately once the
goals here are agreed on.

## Goals

- Make it fast to answer "what did the model do on this specific input, and
  why" without writing a one-off script each time.
- Make failure cases legible: not just "wrong LaTeX" but which token the
  model lost track of, and what it was attending to when it did.
- Support side-by-side comparison across checkpoints (e.g. before/after a
  training change) on the same input.
- Produce visuals worth dropping directly into the final report/slides.

## Requirements

### Input selection
- Browse and select from a small fixed set of sample images (a few dozen)
  spanning CROHME and HME100K test splits.
- Draw a custom expression freehand on a canvas as an alternative input.
- Configure CROHME-style synthetic rendering options (stroke weight,
  distortion/noise parameters) when generating an input from InkML,
  rather than using the default renderer settings.

### Model selection
- Choose which trained checkpoint to run, including enough metadata about
  each (architecture/config, training run, epoch) to tell checkpoints
  apart without guessing from the filename.
- Support switching checkpoints without restarting the whole tool.

### Output
- Show the predicted LaTeX string.
- Render the predicted LaTeX as typeset math when it's valid; degrade
  gracefully (show raw string + error) when it isn't.
- When the input image has a ground-truth label (sample images, not
  freehand drawings), show it alongside the prediction and highlight where
  they diverge.

### Attention inspection
- Each output token is hoverable.
- Hovering a token shows its self-attention back over previously generated
  tokens.
- Hovering a token shows its cross-attention as an overlay on the input
  image, aligned to the image regions it attended to.
- Attention is naturally per-layer and per-head; decide on a default
  reduction (e.g. averaged across heads/layers) and allow drilling into an
  individual head, since pooled attention can wash out what any one head
  is actually doing.

### Alternatives / confidence
- Show per-token confidence (not just the chosen token) -- e.g. top-k
  candidate tokens and their probabilities.
- (Future) Hovering a token shows beam search alternatives at that
  position, and selecting an alternative re-decodes forced through that
  choice, so you can see how one substitution changes the rest of the
  output.

## Non-goals (for now)

- Training or fine-tuning from this tool.
- Serving to anyone other than local developer use (no auth, no
  multi-user concerns, no deployment hardening).
- Full dataset browsing/search -- the sample set is intentionally small
  and curated, not a replacement for the real dataset tooling.
- Editing/correcting ground-truth labels from this tool.

## Open questions / risks

- Getting per-layer/per-head attention weights out of the current decoder
  requires instrumentation that doesn't exist yet (today's forward pass
  doesn't expose them) -- needs its own scoping once attention display is
  prioritized.
- ~~How much of the "future" CROHME rendering-options feature is worth
  building now vs. staying out of scope until the main tool is useful.~~
  Resolved: built now. The CROHME->HME100K transfer work needed the same
  rendering knobs for training-data augmentation anyway, so exposing them
  in the viz as sliders over an existing, already-tested mechanism was
  nearly free, and it directly serves this tool's own "what did the model
  do and why" goal -- seeing a prediction degrade as distortion increases
  is itself a legible failure case.
- Whether freehand canvas input needs to match the sample-image
  preprocessing exactly (size, stroke rendering) to give the model a fair
  input, or whether approximate parity is good enough for exploratory use.
