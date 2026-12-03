"""Flask app factory for the HMER viz tool (M2: walking skeleton).

Routes are deliberately thin: everything model/vocab/metrics-related lives
in `hmer_latex.inspect` / `hmer_latex.eval` / `hmer_latex.metrics` (M1), and
checkpoint/sample bookkeeping lives in `registry.py` / `samples.py`. This
module just wires HTTP onto those.
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

from hmer_latex.inspect import inspect_image, prepare_image
from hmer_latex.metrics import align_tokens

from .registry import ModelRegistry
from .samples import SampleStore

_PACKAGE_DIR = Path(__file__).resolve().parent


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
        if not checkpoint_id or not sample_id:
            raise ApiError("'checkpoint_id' and 'sample_id' are both required", 400)

        try:
            image, reference_tokens = samples.get_sample(sample_id)
        except KeyError as e:
            raise ApiError(str(e), 404) from e

        try:
            model, vocab, _device = registry.get_model(checkpoint_id)
        except KeyError as e:
            raise ApiError(str(e), 404) from e
        except RuntimeError as e:
            raise ApiError(str(e), 400) from e

        image_tensor = prepare_image(image)
        with registry.inference_lock:
            result = inspect_image(model, vocab, image_tensor, top_k=1)

        # Drop the leading <sos> that inspect_image keeps for position
        # bookkeeping -- it's not part of the predicted expression and
        # would otherwise show up as a spurious "ins" in the diff.
        pred_tokens = result.tokens[1:]

        diff = align_tokens(pred_tokens, reference_tokens)

        return jsonify(
            {
                "latex": " ".join(pred_tokens),
                "tokens": pred_tokens,
                "reference": " ".join(reference_tokens),
                "reference_tokens": reference_tokens,
                "diff": [[op, pred_idx, ref_idx] for op, pred_idx, ref_idx in diff],
                "exact_match": pred_tokens == reference_tokens,
            }
        )

    return app
