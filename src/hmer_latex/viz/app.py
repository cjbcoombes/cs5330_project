"""Flask app factory for the HMER viz tool (M2: walking skeleton).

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
from hmer_latex.inspect import inspect_image, prepare_image, reduce_attention
from hmer_latex.metrics import align_tokens

from .registry import ModelRegistry
from .samples import SampleStore

_PACKAGE_DIR = Path(__file__).resolve().parent


def _rounded_nested_list(tensor: torch.Tensor, decimals: int = 4) -> list:
    """Tensor -> nested Python list, rounded to `decimals` -- used for every
    attention field in the /api/infer response (reduced and full alike), so
    rounding behavior can't drift between them."""
    return np.round(tensor.detach().cpu().numpy(), decimals).tolist()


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
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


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
    sample_root: str | Path = "data/processed/crohme_test",
    device: str = "cpu",
) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_PACKAGE_DIR / "templates"),
        static_folder=str(_PACKAGE_DIR / "static"),
    )

    registry = ModelRegistry(checkpoint_root, device=device)
    samples = SampleStore(sample_root)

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

    @app.get("/api/samples")
    def list_samples():
        return jsonify(samples.list_samples())

    @app.get("/api/samples/<sample_id>/image")
    def sample_image(sample_id: str):
        try:
            path = samples.image_path(sample_id)
        except KeyError as e:
            raise ApiError(str(e), 404) from e
        return send_file(path)

    @app.post("/api/infer")
    def infer():
        body = request.get_json(silent=True) or {}
        checkpoint_id = body.get("checkpoint_id")
        sample_id = body.get("sample_id")
        raw_strokes = body.get("strokes")
        if not checkpoint_id:
            raise ApiError("'checkpoint_id' is required", 400)
        if sample_id and raw_strokes is not None:
            raise ApiError("provide exactly one of 'sample_id' or 'strokes', not both", 400)
        if not sample_id and raw_strokes is None:
            raise ApiError("'checkpoint_id' and exactly one of 'sample_id'/'strokes' are required", 400)

        if sample_id:
            try:
                image, reference_tokens = samples.get_sample(sample_id)
            except KeyError as e:
                raise ApiError(str(e), 404) from e
        else:
            stroke_arrays = _strokes_to_arrays(raw_strokes)
            image = render_strokes(stroke_arrays)
            reference_tokens = None

        try:
            model, vocab, _device, load_info = registry.get_model(checkpoint_id)
        except KeyError as e:
            raise ApiError(str(e), 404) from e
        except RuntimeError as e:
            raise ApiError(str(e), 400) from e

        image_tensor = prepare_image(image)
        with registry.inference_lock:
            result = inspect_image(model, vocab, image_tensor, top_k=5)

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
        last_layer = num_layers - 1

        # Default reduction: last decoder layer (most interpretable
        # alignment signal; averaging over layers blends qualitatively
        # different behaviors -- see plan notes), mean over heads.
        cross_attn_reduced = reduce_attention(result.cross_attn, layer=last_layer, head="mean")  # (T, H', W')
        self_attn_reduced = reduce_attention(result.self_attn, layer=last_layer, head="mean")  # (T, T)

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
        cross_attn_json = [
            [[round(v, 4) for v in row] for row in cell.tolist()] for cell in cross_attn_reduced[: len(pred_tokens)]
        ]
        self_attn_json = [
            [round(v, 4) for v in self_attn_reduced[i, : i + 1].tolist()] for i in range(len(pred_tokens))
        ]

        # Full (non-reduced) attention, for client-side layer/head
        # drill-down with no extra network round trips. Same per-token
        # indexing as cross_attn_json/self_attn_json above -- index i into
        # `result.cross_attn`/`result.self_attn`'s T axis is the same
        # full-sequence decoder position used there (and by topk below),
        # just keeping the (layer, head) axes instead of reducing them.
        #
        # cross_attn_full[i]: (L, nhead, H', W')
        # self_attn_full[i]: (L, nhead, i + 1)
        cross_attn_full_json = [
            _rounded_nested_list(result.cross_attn[:, :, i, :, :]) for i in range(len(pred_tokens))
        ]
        self_attn_full_json = [
            _rounded_nested_list(result.self_attn[:, :, i, : i + 1]) for i in range(len(pred_tokens))
        ]

        # topk[i]: alternative candidates for the same decoder position as
        # cross_attn[i]/self_attn[i] above -- i.e. topk[i][0] is always
        # pred_tokens[i] itself for greedy decoding (see inspect.py's
        # topk docstring and test_inspect.py's rank-0 invariant test).
        # result.topk has one extra trailing entry (the continuation past
        # the last predicted token, typically eos) that has no
        # corresponding pred_tokens index -- drop it here.
        topk_json = [
            [{"token": c["token"], "id": c["id"], "prob": round(c["prob"], 4)} for c in candidates]
            for candidates in result.topk[: len(pred_tokens)]
        ]

        # The checkpoint's encoder name (e.g. "densenet" vs "row_lstm") comes
        # from the scanned metadata rather than a second model load --
        # `.get()` so this degrades gracefully if the metadata predates the
        # "encoder" key (e.g. a pre-contract eval.py).
        encoder = registry.metadata(checkpoint_id).get("encoder")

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
                "encoder": encoder,
                "vocab_mismatch": load_info.vocab_mismatch,
                "vocab_mismatch_message": load_info.vocab_mismatch_message,
                "reconstructed_vocab": load_info.reconstructed_vocab,
                "vocab_size": load_info.vocab_size,
            }
        )

    return app
