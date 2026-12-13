"""Flask app factory for the HMER viz tool.

Routes are deliberately thin: everything model/vocab/metrics-related lives
in `hmer_latex.inspect` / `hmer_latex.eval` / `hmer_latex.metrics` (M1), and
checkpoint/sample bookkeeping lives in `registry.py` / `samples.py`. This
module just wires HTTP onto those.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

from hmer_latex.data.render_inkml import render_strokes
from hmer_latex.data.variations import (
    KNOB_SPEC,
    LEVELS,
    VariationConfig,
    config_from_values,
    render_variant,
    sample_values,
)
from hmer_latex.data.vocab import SOS_R2L
from hmer_latex.inspect import inspect_image, prepare_image, reduce_attention
from hmer_latex.metrics import align_tokens

from .registry import ModelRegistry
from .samples import SampleCatalog

_PACKAGE_DIR = Path(__file__).resolve().parent
_DEFAULT_SAMPLE_MANIFEST = _PACKAGE_DIR / "curated_samples.json"


def _rounded_nested_list(tensor: torch.Tensor, decimals: int = 4) -> list:
    """Tensor -> nested Python list, rounded to `decimals` -- used for every
    attention field in the /api/infer response (reduced and full alike), so
    rounding behavior can't drift between them."""
    return np.round(tensor.detach().cpu().numpy(), decimals).tolist()


def _direction_attention_json(tokens: list[str], topk: list[list[dict]], self_attn: torch.Tensor, cross_attn: torch.Tensor) -> dict:
    """The six per-token fields `/api/infer` reports for one decode
    direction: `tokens`, `topk`, `cross_attn`, `self_attn`,
    `cross_attn_full`, `self_attn_full`. Shared by the top-level response
    fields and each entry of `directions` (Slice 7) so the rounding/
    slicing/reduction convention -- and the offset convention documented
    at the original call site below -- can't drift between the winning
    direction (top level) and either direction's `directions` entry.

    `tokens`/`topk`/`self_attn`/`cross_attn` follow `InspectionResult`'s
    own convention: `tokens[0]` is the leading <sos>, so `topk`/`self_attn`/
    `cross_attn` all have one more entry along their token axis than the
    predicted-tokens list this returns.
    """
    pred_tokens = tokens[1:]
    num_layers = self_attn.shape[0]
    last_layer = num_layers - 1

    # Default reduction: last decoder layer (most interpretable alignment
    # signal; averaging over layers blends qualitatively different
    # behaviors), mean over heads. See the offset-convention comment at
    # the original (now top-level) call site for why cross_attn[i]/
    # self_attn[i]/topk[i] all describe the same decoder position i.
    cross_attn_reduced = reduce_attention(cross_attn, layer=last_layer, head="mean")  # (T, H', W')
    self_attn_reduced = reduce_attention(self_attn, layer=last_layer, head="mean")  # (T, T)

    cross_attn_json = [
        [[round(v, 4) for v in row] for row in cell.tolist()] for cell in cross_attn_reduced[: len(pred_tokens)]
    ]
    self_attn_json = [
        [round(v, 4) for v in self_attn_reduced[i, : i + 1].tolist()] for i in range(len(pred_tokens))
    ]

    cross_attn_full_json = [
        _rounded_nested_list(cross_attn[:, :, i, :, :]) for i in range(len(pred_tokens))
    ]
    self_attn_full_json = [
        _rounded_nested_list(self_attn[:, :, i, : i + 1]) for i in range(len(pred_tokens))
    ]

    topk_json = [
        [{"token": c["token"], "id": c["id"], "prob": round(c["prob"], 4)} for c in candidates]
        for candidates in topk[: len(pred_tokens)]
    ]

    return {
        "tokens": pred_tokens,
        "topk": topk_json,
        "cross_attn": cross_attn_json,
        "self_attn": self_attn_json,
        "cross_attn_full": cross_attn_full_json,
        "self_attn_full": self_attn_full_json,
    }


def _png_data_url(pil_image: Image.Image) -> str:
    """PIL image -> `data:image/png;base64,...`. Shared tail of
    `_preprocessed_image_data_url` and `/api/render` -- both end up with a
    PIL image they just want to hand to the browser, and the base64 encode
    shouldn't be duplicated between them."""
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _preprocessed_image_data_url(image_tensor: torch.Tensor) -> str:
    """`(1, 1, H, W)` model-input tensor -> `data:image/png;base64,...`.

    `prepare_image` (via `data/datasets.py::default_transform`) inverts
    polarity relative to the source PNG: ink=1.0, background=0.0 (see that
    module's docstring). Displaying the raw float values as grayscale would
    render ink as *white* on a *black* background -- the opposite of how a
    person reads a scanned expression. Invert back (`1 - x`) before scaling
    to `[0, 255]` so the encoded PNG looks like an ordinary black-ink-on-
    white-background image, matching what a viewer expects regardless of
    what polarity convention the model happens to train on internally.
    """
    arr = image_tensor.detach().to("cpu").squeeze(0).squeeze(0).clamp(0.0, 1.0).numpy()
    pixels = ((1.0 - arr) * 255.0).round().astype(np.uint8)
    pil_image = Image.fromarray(pixels, mode="L")
    return _png_data_url(pil_image)


def _strokes_to_arrays(raw_strokes: object) -> list[np.ndarray]:
    """Validate and convert the JSON `strokes` field (list of strokes, each
    a list of `[x, y]` pairs) into the `list[np.ndarray]` shape `render_strokes`
    expects. Raises `ApiError` (400) on any malformed input, so garbage from
    a client never reaches `render_strokes`/numpy as an unhandled exception.
    """
    if not isinstance(raw_strokes, list) or len(raw_strokes) == 0:
        raise ApiError("'strokes' must be a non-empty list of strokes", 400)

    arrays: list[np.ndarray] = []
    for stroke_idx, stroke in enumerate(raw_strokes):
        if not isinstance(stroke, list) or len(stroke) == 0:
            raise ApiError(f"stroke {stroke_idx} must be a non-empty list of [x, y] points", 400)
        points: list[list[float]] = []
        for point_idx, point in enumerate(stroke):
            if (
                not isinstance(point, (list, tuple))
                or len(point) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in point)
            ):
                raise ApiError(
                    f"stroke {stroke_idx} point {point_idx} must be a [x, y] pair of numbers", 400
                )
            points.append([float(point[0]), float(point[1])])
        arrays.append(np.asarray(points, dtype=np.float64))
    return arrays


def _coerce_seed(raw: object, default: int = 0) -> int:
    """Best-effort non-negative int(raw), falling back to `default` for
    anything else -- `np.random.default_rng` only accepts an int (or
    None), and this is fed straight from a browser's JSON body, so a
    missing/garbled seed (a string, a float, negative) must degrade to
    the default rather than raising or poisoning the RNG construction."""
    if raw is None or isinstance(raw, bool):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    if value < 0:
        return default
    return value


def _coerce_beam_width(raw: object, default: int) -> int:
    """Best-effort int(raw), clamped to `[1, 10]`, falling back to
    `default` for anything that doesn't degrade cleanly -- a sibling of
    `_coerce_seed` with the same contract (garbage from a browser's JSON
    body must degrade, never raise or 500). 10 is the UI's advertised max
    beam width (see registry.py's `_DEFAULT_BEAM_WIDTH` comment for why 5
    is the default); clamping here, not just in the frontend, means a
    hand-crafted request can't force an arbitrarily expensive beam search.
    """
    if raw is None or isinstance(raw, bool):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    if value < 1:
        return default
    return min(value, 10)


# KNOB_SPEC name -> the VariationConfig field it reads for /api/variation_spec's
# `levels` payload. Every range-valued field reports as [lo, hi]; every
# scalar (amplitude) field reports as-is. truncate_frac_max isn't a
# VariationConfig field directly -- it's the upper end of truncate_frac
# (see variations.py's own KNOB_SPEC comment) -- and jpeg_quality needs
# the None-is-"off" special case, so both are handled by hand below
# rather than through this table.
_RANGE_FIELDS = (
    "rotation_deg",
    "shear_deg",
    "aspect_scale",
    "stroke_width",
    "target_height",
    "margin",
    "opacity",
    "blur_radius",
)
_SCALAR_FIELDS = (
    "warp_amplitude",
    "stroke_jitter",
    "dropout_prob",
    "truncate_prob",
    "illumination",
    "texture_noise",
)


def _level_ranges(level: str) -> dict:
    """A level's actual knob ranges, in KNOB_SPEC's flat naming -- the
    `levels` payload /api/variation_spec reports. Range-valued knobs
    come back as `[lo, hi]`; the 6 amplitude knobs come back as their
    single scalar value (there is no range to report)."""
    cfg: VariationConfig = LEVELS[level]
    ranges: dict = {}
    for name in _RANGE_FIELDS:
        lo, hi = getattr(cfg, name)
        ranges[name] = [lo, hi]
    for name in _SCALAR_FIELDS:
        ranges[name] = getattr(cfg, name)
    ranges["truncate_frac_max"] = cfg.truncate_frac[1]
    ranges["jpeg_quality"] = (
        [0, 0] if cfg.jpeg_quality is None else list(cfg.jpeg_quality)
    )
    return ranges


class ApiError(Exception):
    """A clean, intentional 4xx -- as opposed to a bug. Caught by the
    error handler registered in `create_app` and turned into a JSON body
    instead of a 500 traceback."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def create_app(
    checkpoint_root: str | Path = "checkpoints",
    sample_manifest: str | Path | None = None,
    data_root: str | Path | None = None,
    device: str = "cpu",
) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_PACKAGE_DIR / "templates"),
        static_folder=str(_PACKAGE_DIR / "static"),
    )

    if sample_manifest is None:
        sample_manifest = _DEFAULT_SAMPLE_MANIFEST

    registry = ModelRegistry(checkpoint_root, device=device, data_root=data_root)
    catalog = SampleCatalog(sample_manifest, data_root=data_root)

    @app.errorhandler(ApiError)
    def _handle_api_error(err: ApiError):
        return jsonify({"error": err.message}), err.status_code

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/api/checkpoints")
    def list_checkpoints():
        return jsonify(registry.list_checkpoints())

    @app.get("/api/sources")
    def list_sources():
        return jsonify(catalog.list_sources())

    @app.get("/api/samples")
    def list_samples():
        source_id = request.args.get("source")
        if not source_id:
            raise ApiError("'source' query parameter is required", 400)
        try:
            return jsonify(catalog.list_samples(source_id))
        except KeyError as e:
            raise ApiError(str(e), 404) from e

    @app.get("/api/samples/<source_id>/<sample_id>/image")
    def sample_image(source_id: str, sample_id: str):
        try:
            path = catalog.image_path(source_id, sample_id)
        except KeyError as e:
            raise ApiError(str(e), 404) from e
        return send_file(path)

    @app.get("/api/variation_spec")
    def variation_spec():
        # `levels` is built from LEVELS' own keys/fields (not hardcoded)
        # so a new level added to variations.LEVELS shows up here for
        # free. Unlike the old `presets` field (which gave each level's
        # joint-worst-case corner, see level_extremes's docstring for why
        # that's misleading), this reports each level's actual [lo, hi]
        # range per range-valued knob, and the scalar value for each
        # amplitude knob -- the raw training distribution, not a single
        # point sampled/picked from it. The None/Small/Large buttons
        # don't read this field at all; they call /api/variation_sample
        # for an actual draw. This is for a client to show the user
        # where a dragged slider's value sits relative to what training
        # draws from, if it chooses to.
        return jsonify(
            {
                "knobs": list(KNOB_SPEC),
                "levels": {level: _level_ranges(level) for level in LEVELS},
            }
        )

    @app.get("/api/variation_sample")
    def variation_sample():
        level = request.args.get("level")
        if not level or level not in LEVELS:
            raise ApiError(
                f"'level' query parameter must be one of {sorted(LEVELS)}", 400
            )
        seed = _coerce_seed(request.args.get("seed"))
        values = sample_values(level, np.random.default_rng(seed))
        return jsonify({"level": level, "seed": seed, "values": values})

    def _render_variation(source_id: str, sample_id: str, variation: dict, seed: object) -> Image.Image:
        """Shared by /api/render and /api/infer's variation path. Raises
        `ApiError` 400 for a source with no stroke cache (named in the
        message) and 404 for an unknown source/sample."""
        try:
            cache = catalog.stroke_cache(source_id)
        except KeyError as e:
            message = str(e)
            # stroke_cache raises KeyError both for an unknown source id
            # and for a known source that simply has no cache -- only the
            # latter is a 400 ("this source doesn't support variations");
            # an unknown source is a 404 like every other unknown-id path.
            if source_id not in {s["id"] for s in catalog.list_sources()}:
                raise ApiError(message, 404) from e
            raise ApiError(f"source {source_id!r} does not support variations", 400) from e

        try:
            strokes, _label = cache.get_by_id(Path(sample_id).stem)
        except KeyError as e:
            raise ApiError(str(e), 404) from e

        cfg = config_from_values(variation)
        rng = np.random.default_rng(_coerce_seed(seed))
        return render_variant(strokes, cfg, rng)

    @app.post("/api/render")
    def render():
        body = request.get_json(silent=True) or {}
        source_id = body.get("source")
        sample_id = body.get("sample_id")
        variation = body.get("variation") or {}
        seed = body.get("seed")
        if not source_id or not sample_id:
            raise ApiError("'source' and 'sample_id' are required", 400)

        image = _render_variation(source_id, sample_id, variation, seed)
        return jsonify({"image": _png_data_url(image)})

    @app.post("/api/infer")
    def infer():
        body = request.get_json(silent=True) or {}
        checkpoint_id = body.get("checkpoint_id")
        source_id = body.get("source")
        sample_id = body.get("sample_id")
        raw_strokes = body.get("strokes")
        variation = body.get("variation") or None
        seed = body.get("seed")
        raw_beam_width = body.get("beam_width")
        raw_bidirectional = body.get("bidirectional")
        if not checkpoint_id:
            raise ApiError("'checkpoint_id' is required", 400)
        if sample_id and raw_strokes is not None:
            raise ApiError("provide exactly one of 'sample_id' or 'strokes', not both", 400)
        if not sample_id and raw_strokes is None:
            raise ApiError("'checkpoint_id' and exactly one of 'sample_id'/'strokes' are required", 400)
        if sample_id and not source_id:
            raise ApiError("'source' is required alongside 'sample_id'", 400)
        if raw_strokes is not None and variation:
            raise ApiError("'variation' is only valid with 'sample_id', not 'strokes'", 400)

        if sample_id:
            try:
                catalog_image, reference_tokens = catalog.get_sample(source_id, sample_id)
            except KeyError as e:
                raise ApiError(str(e), 404) from e
            if variation:
                # Re-render the ink through the variation knobs instead of
                # the plain catalog image -- the label doesn't change when
                # the ink does, so reference_tokens above still stands.
                image = _render_variation(source_id, sample_id, variation, seed)
            else:
                image = catalog_image
        else:
            stroke_arrays = _strokes_to_arrays(raw_strokes)
            image = render_strokes(stroke_arrays)
            reference_tokens = None

        try:
            decode_defaults = registry.decode_defaults(checkpoint_id)
            model, vocab, _device, load_info = registry.get_model(checkpoint_id)
        except KeyError as e:
            raise ApiError(str(e), 404) from e
        except RuntimeError as e:
            raise ApiError(str(e), 400) from e

        # beam_width/bidirectional: an explicit request value is coerced
        # defensively (see _coerce_beam_width); an omitted one falls back
        # to this checkpoint's own decode_defaults (beam_width=5,
        # bidirectional read from its stored train config -- never the run
        # name, see registry.decode_defaults's docstring).
        beam_width = _coerce_beam_width(raw_beam_width, decode_defaults["beam_width"])
        bidirectional = bool(raw_bidirectional) if raw_bidirectional is not None else decode_defaults["bidirectional"]
        sos_r2l_id = vocab.stoi.get(SOS_R2L)
        if bidirectional and sos_r2l_id is None:
            raise ApiError(
                f"checkpoint {checkpoint_id!r} has no {SOS_R2L!r} token in its vocab -- "
                "it cannot decode bidirectionally",
                400,
            )

        image_tensor = prepare_image(image)
        with registry.inference_lock:
            result = inspect_image(
                model,
                vocab,
                image_tensor,
                beam_width=beam_width,
                bidirectional=bidirectional,
                sos_r2l_id=sos_r2l_id,
                top_k=5,
            )

        # Drop the leading <sos> that inspect_image keeps for position
        # bookkeeping -- it's not part of the predicted expression and
        # would otherwise show up as a spurious "ins" in the diff.
        pred_tokens = result.tokens[1:]

        if reference_tokens is not None:
            diff = align_tokens(pred_tokens, reference_tokens)
            reference = " ".join(reference_tokens)
            exact_match = pred_tokens == reference_tokens
            diff_json = [[op, pred_idx, ref_idx] for op, pred_idx, ref_idx in diff]
        else:
            reference = None
            exact_match = None
            diff_json = None

        num_layers = result.self_attn.shape[0]

        # Offset convention (see inspect.py's topk docstring for the
        # underlying decoder-position bookkeeping this mirrors): both
        # cross_attn[i] and self_attn[i] (0-indexed over pred_tokens) are
        # decoder position i in the full <sos>-prefixed sequence -- the
        # SAME position topk[i] describes, i.e. "the attention that
        # informed the production of pred_tokens[i]". Self-attention's
        # causal row at position i covers positions 0..i inclusive
        # (length i + 1). Keeping both at the same query position means a
        # single hovered token answers "why was this token predicted" for
        # both the image overlay and the back-reference over prior tokens,
        # with no extra offset for the frontend to track.
        #
        # topk[i] has one extra trailing entry (the continuation past the
        # last predicted token, typically eos) that has no corresponding
        # pred_tokens index -- _direction_attention_json drops it (same as
        # cross_attn_full[i]: (L, nhead, H', W'); self_attn_full[i]:
        # (L, nhead, i + 1)).
        #
        # Computed via _direction_attention_json so this top-level
        # (winning-direction) computation and each `directions` entry
        # below share one rounding/slicing/reduction implementation --
        # see that helper's docstring.
        winner_attn_json = _direction_attention_json(
            result.tokens, result.topk, result.self_attn, result.cross_attn
        )
        cross_attn_json = winner_attn_json["cross_attn"]
        self_attn_json = winner_attn_json["self_attn"]
        cross_attn_full_json = winner_attn_json["cross_attn_full"]
        self_attn_full_json = winner_attn_json["self_attn_full"]
        topk_json = winner_attn_json["topk"]

        # The checkpoint's encoder name (e.g. "densenet" vs "row_lstm") comes
        # from the scanned metadata rather than a second model load --
        # `.get()` so this degrades gracefully if the metadata predates the
        # "encoder" key (e.g. a pre-contract eval.py).
        encoder = registry.metadata(checkpoint_id).get("encoder")

        # nbest is None at beam_width == 1 (inspect_image only populates it
        # for beam_width > 1); jsonify emits that as JSON null, which the
        # frontend treats the same as an absent key.
        nbest_json = (
            None
            if result.nbest is None
            else [
                {
                    "tokens": cand["tokens"],
                    "latex": cand["latex"],
                    "logprob": round(cand["logprob"], 4),
                    "logprob_norm": round(cand["logprob_norm"], 4),
                }
                for cand in result.nbest
            ]
        )

        # fusion is None/null whenever bidirectional=False (inspect_image
        # only populates result.fusion for a bidirectional decode). The
        # inter-direction diff is computed with the exact same
        # align_tokens() the pred-vs-reference diff above uses -- always
        # L2R as "pred" and R2L as "ref", regardless of which one actually
        # won the fusion, so the diff's pred_idx/ref_idx convention is
        # stable across samples. The frontend derives its agreement shading
        # on the winning token strip from this same diff rather than a
        # second alignment.
        fusion_json = None
        if result.fusion is not None:
            fusion = result.fusion
            fusion_diff = align_tokens(fusion["l2r"]["tokens"], fusion["r2l"]["tokens"])

            def _direction_json(direction: dict) -> dict:
                return {
                    "tokens": direction["tokens"],
                    "latex": direction["latex"],
                    "logprob": round(direction["logprob"], 4),
                    "length": direction["length"],
                    "logprob_norm": round(direction["logprob_norm"], 4),
                }

            fusion_json = {
                "winner": fusion["winner"],
                "margin": round(fusion["margin"], 4),
                "l2r": _direction_json(fusion["l2r"]),
                "r2l": _direction_json(fusion["r2l"]),
                "diff": [[op, pred_idx, ref_idx] for op, pred_idx, ref_idx in fusion_diff],
            }

        # directions is None/null whenever bidirectional=False
        # (inspect_image only populates result.directions for a
        # bidirectional decode, see its docstring). Each of "l2r"/"r2l"
        # carries the same six per-token fields the top level does, via
        # the same _direction_attention_json helper -- the winning
        # direction's entry is therefore computed from the exact same
        # InspectionResult tensors as the top-level fields above (just
        # run through the helper a second time), so it can never
        # numerically disagree with them. Each entry also gets its own
        # pred-vs-reference `diff` (same align_tokens() the top-level
        # `diff` above uses) so the frontend's Token Diff panel can show
        # either direction's diff, not just the winner's.
        #
        # `directions["r2l"]["tokens"]` is in the R2L decoder's own native
        # decode order -- reverse reading order, per InspectionResult's
        # docstring -- not the reading order `reference_tokens` is in.
        # Diffing it against `reference_tokens` unreversed would align two
        # sequences that are each other's near-mirror image, producing a
        # huge, meaningless edit distance even for a correct R2L decode.
        # So each direction gets its own `reference_tokens` to diff
        # against -- reversed for r2l, unchanged for l2r -- and that
        # direction-local reference is what the frontend's Token Diff
        # panel must render `diff`'s ref_idx against, not the top-level
        # `reference_tokens` (which stays reading-order for display
        # elsewhere, e.g. the Ground truth LaTeX box).
        directions_json = None
        if result.directions is not None:
            directions_json = {}
            for key, payload in result.directions.items():
                entry = _direction_attention_json(
                    payload["tokens"], payload["topk"], payload["self_attn"], payload["cross_attn"]
                )
                if reference_tokens is not None:
                    direction_ref_tokens = (
                        reference_tokens if key == "l2r" else list(reversed(reference_tokens))
                    )
                    direction_diff = align_tokens(entry["tokens"], direction_ref_tokens)
                    entry["diff"] = [[op, pred_idx, ref_idx] for op, pred_idx, ref_idx in direction_diff]
                    entry["reference_tokens"] = direction_ref_tokens
                else:
                    entry["diff"] = None
                    entry["reference_tokens"] = None
                directions_json[key] = entry

        return jsonify(
            {
                "latex": " ".join(pred_tokens),
                "tokens": pred_tokens,
                "reference": reference,
                "reference_tokens": reference_tokens,
                "diff": diff_json,
                "exact_match": exact_match,
                "grid": list(result.grid),
                "stride": result.stride,
                "image_size": list(result.image_size),
                "layers": num_layers,
                "heads": result.self_attn.shape[1],
                "preprocessed_image": _preprocessed_image_data_url(image_tensor),
                "cross_attn": cross_attn_json,
                "self_attn": self_attn_json,
                "cross_attn_full": cross_attn_full_json,
                "self_attn_full": self_attn_full_json,
                "topk": topk_json,
                # Echoed back so the frontend can tell a varied run from a
                # plain one without re-deriving it from request state it
                # may no longer have (e.g. after a Reroll).
                "variation": variation,
                "seed": _coerce_seed(seed) if variation else None,
                "beam_width": beam_width,
                "bidirectional": bidirectional,
                "nbest": nbest_json,
                "fusion": fusion_json,
                "directions": directions_json,
                "encoder": encoder,
                "vocab_mismatch": load_info.vocab_mismatch,
                "vocab_mismatch_message": load_info.vocab_mismatch_message,
                "vocab_size": load_info.vocab_size,
            }
        )

    return app
