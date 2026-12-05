"""make_loader tests for the train_source="strokes" branch and the seeded
train_limit subsample -- both new in Stage 3 (see the plan doc). Builds a
synthetic stroke cache and vocab on the fly; no real data."""

from __future__ import annotations

from torch.utils.data import Subset

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.datasets import StrokeVariationDataset
from hmer_latex.data.loaders import make_loader
from hmer_latex.data.stroke_cache import save_stroke_cache
from hmer_latex.data.vocab import Vocab

INKML_TEMPLATE = """<ink xmlns="http://www.w3.org/2003/InkML">
<traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/></traceFormat>
<annotation type="truth">{label}</annotation>
<trace id="0">{x0} {y0}, {x1} {y1}, {x2} {y2}</trace>
</ink>
"""


def _write_stroke_corpus(tmp_path, n: int):
    for i in range(n):
        (tmp_path / f"expr_{i}.inkml").write_text(
            INKML_TEMPLATE.format(
                label=f"$x_{{{i}}}$", x0=0, y0=0, x1=10 + i, y1=20, x2=30, y2=10
            )
        )
    cache_path = tmp_path / "cache.npz"
    save_stroke_cache([tmp_path], cache_path, show_progress=False)
    return cache_path


def _config(tmp_path, cache_path, **overrides):
    config = ExperimentConfig()
    config.model.encoder = "simple"
    config.model.d_model = 16
    config.model.nhead = 1
    config.model.num_decoder_layers = 1
    config.model.dim_feedforward = 32
    config.data.train_source = "strokes"
    config.data.stroke_cache = str(cache_path)
    config.data.variation_level = "small"
    config.data.batch_size = 4
    config.data.num_workers = 0
    for key, value in overrides.items():
        setattr(config.data, key, value)
    return config


def _vocab(n):
    return Vocab.build_from_labels([f"x _ {{ {i} }}" for i in range(n)])


def test_make_loader_strokes_builds_stroke_variation_dataset(tmp_path):
    cache_path = _write_stroke_corpus(tmp_path, 5)
    config = _config(tmp_path, cache_path)
    vocab = _vocab(5)

    loader = make_loader(
        config.data.train_dir, vocab, config, shuffle=True, is_train=True
    )
    assert isinstance(loader.dataset, StrokeVariationDataset)
    assert len(loader.dataset) == 5


def test_make_loader_images_path_unaffected_by_default(tmp_path):
    """train_source defaults to 'images'; is_train=True must not change
    behavior for any existing preset relying on HMEDataset."""
    from PIL import Image

    from hmer_latex.data.datasets import HMEDataset

    Image.new("L", (8, 8), 255).save(tmp_path / "a.png")
    with open(tmp_path / "labels.tsv", "w", newline="") as f:
        f.write("a.png\tx\n")

    config = ExperimentConfig()
    config.model.encoder = "simple"
    vocab = Vocab.build_from_labels(["x"])

    loader = make_loader(tmp_path, vocab, config, is_train=True)
    assert isinstance(loader.dataset, HMEDataset)


def test_train_limit_zero_uses_all_samples(tmp_path):
    cache_path = _write_stroke_corpus(tmp_path, 6)
    config = _config(tmp_path, cache_path, train_limit=0)
    vocab = _vocab(6)

    loader = make_loader(config.data.train_dir, vocab, config, is_train=True)
    assert len(loader.dataset) == 6
    assert isinstance(loader.dataset, StrokeVariationDataset)


def test_train_limit_is_reproducible_under_a_fixed_seed(tmp_path):
    cache_path = _write_stroke_corpus(tmp_path, 10)
    vocab = _vocab(10)

    config_a = _config(tmp_path, cache_path, train_limit=4, train_limit_seed=7)
    config_b = _config(tmp_path, cache_path, train_limit=4, train_limit_seed=7)

    loader_a = make_loader(config_a.data.train_dir, vocab, config_a, is_train=True)
    loader_b = make_loader(config_b.data.train_dir, vocab, config_b, is_train=True)

    assert isinstance(loader_a.dataset, Subset)
    assert len(loader_a.dataset) == 4
    assert loader_a.dataset.indices == loader_b.dataset.indices


def test_train_limit_differs_under_a_different_seed(tmp_path):
    cache_path = _write_stroke_corpus(tmp_path, 10)
    vocab = _vocab(10)

    config_a = _config(tmp_path, cache_path, train_limit=4, train_limit_seed=1)
    config_b = _config(tmp_path, cache_path, train_limit=4, train_limit_seed=2)

    loader_a = make_loader(config_a.data.train_dir, vocab, config_a, is_train=True)
    loader_b = make_loader(config_b.data.train_dir, vocab, config_b, is_train=True)

    assert loader_a.dataset.indices != loader_b.dataset.indices


def test_train_limit_seed_independent_of_train_seed(tmp_path):
    """train_limit_seed must drive the subsample, not train.seed -- so all
    experiment arms (which differ in train.seed) still see the identical
    subsample."""
    cache_path = _write_stroke_corpus(tmp_path, 10)
    vocab = _vocab(10)

    config_a = _config(tmp_path, cache_path, train_limit=4, train_limit_seed=5)
    config_a.train.seed = 0
    config_b = _config(tmp_path, cache_path, train_limit=4, train_limit_seed=5)
    config_b.train.seed = 999

    loader_a = make_loader(config_a.data.train_dir, vocab, config_a, is_train=True)
    loader_b = make_loader(config_b.data.train_dir, vocab, config_b, is_train=True)

    assert loader_a.dataset.indices == loader_b.dataset.indices
