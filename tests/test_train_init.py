"""train.init_from, --resume/init_from mutual exclusion, and
build_coverage_labels.

Builds tiny checkpoints and tiny image splits on the fly (checkpoints/ and
data/ are both gitignored and may not exist in CI) rather than depending on
any real checkpoint or prepared dataset -- see tests/test_eval.py's idiom.
"""

from __future__ import annotations

import csv
import importlib.util
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from PIL import Image

from hmer_latex import train as train_module
from hmer_latex.config import ExperimentConfig
from hmer_latex.data.vocab import Vocab
from hmer_latex.eval import build_model


def _tiny_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.model.encoder = "simple"
    config.model.d_model = 16
    config.model.nhead = 1
    config.model.num_decoder_layers = 1
    config.model.dim_feedforward = 32
    config.model.max_seq_len = 16
    config.data.size_multiple = 32
    return config


def _write_vocab(tmp_path, tokens: list[str]) -> str:
    vocab = Vocab(tokens)
    path = tmp_path / "vocab.json"
    vocab.save(path)
    return str(path)


def _write_checkpoint(tmp_path, name: str, config: ExperimentConfig, vocab: Vocab, **extra) -> str:
    model = build_model(config, len(vocab))
    path = tmp_path / name
    blob = {
        "model": model.state_dict(),
        "optimizer": {},
        "scheduler": {},
        "scaler": {},
        "epoch": 7,
        "best_exprate": 0.42,
        "best_val_loss": 1.23,
        "config": asdict(config),
        "vocab_path": config.data.vocab_path,
    }
    blob.update(extra)
    torch.save(blob, path)
    return str(path)


def _write_tiny_split(split_dir: Path, samples: list[tuple[str, str]]) -> None:
    """A minimal HMEDataset-compatible split: tiny blank PNGs + labels.tsv."""
    split_dir.mkdir(parents=True, exist_ok=True)
    for filename, _ in samples:
        Image.new("L", (32, 32), 255).save(split_dir / filename)
    with open(split_dir / "labels.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(samples)


# ---------------------------------------------------------------------------
# load_init_weights: the direct unit, independent of the full train() loop.
# ---------------------------------------------------------------------------


def test_load_init_weights_loads_weights(tmp_path):
    config = _tiny_config()
    vocab = Vocab(["a", "b", "+"])
    config.data.vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    ckpt_path = _write_checkpoint(tmp_path, "pretrain.pt", config, vocab)

    source_model = build_model(config, len(vocab))
    source_model.load_state_dict(torch.load(ckpt_path, weights_only=False)["model"])

    fresh_model = build_model(config, len(vocab))
    # Sanity: freshly-initialized weights differ from the checkpoint's.
    assert not torch.equal(
        fresh_model.decoder.embed.weight, source_model.decoder.embed.weight
    )

    train_module.load_init_weights(ckpt_path, fresh_model, vocab, torch.device("cpu"))

    assert torch.equal(fresh_model.decoder.embed.weight, source_model.decoder.embed.weight)


def test_load_init_weights_hard_fails_on_vocab_mismatch(tmp_path):
    """A checkpoint trained with a different vocab size must raise, not
    silently rebuild at the checkpoint's own size the way
    eval.load_for_inference does for plain inference loading."""
    config = _tiny_config()
    small_vocab = Vocab(["a", "b"])
    config.data.vocab_path = _write_vocab(tmp_path, ["a", "b"])
    ckpt_path = _write_checkpoint(tmp_path, "pretrain.pt", config, small_vocab)

    big_vocab = Vocab(["a", "b", "+", "-", "="])  # different size than the checkpoint
    target_model = build_model(config, len(big_vocab))

    with pytest.raises(SystemExit):
        train_module.load_init_weights(ckpt_path, target_model, big_vocab, torch.device("cpu"))


# ---------------------------------------------------------------------------
# train(): the --resume / init_from mutual exclusion guard.
# ---------------------------------------------------------------------------


def test_resume_and_init_from_together_raises(tmp_path):
    config = _tiny_config()
    config.data.vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.train.init_from = "/some/checkpoint.pt"  # never loaded; this must fail first

    with pytest.raises(SystemExit):
        train_module.train(config, resume_path="/some/other/checkpoint.pt")


# ---------------------------------------------------------------------------
# train(): a real (tiny) end-to-end round trip through init_from, exercising
# the full path train.py wires it through -- fresh optimizer/scheduler,
# start_epoch reset to 0, source path logged.
# ---------------------------------------------------------------------------


def _tiny_train_config(tmp_path, vocab_path) -> ExperimentConfig:
    config = _tiny_config()
    config.data.vocab_path = vocab_path
    config.data.train_dir = str(tmp_path / "split")
    config.data.val_dir = str(tmp_path / "split")
    config.data.test_dir = str(tmp_path / "split")
    config.data.batch_size = 2
    config.data.num_workers = 0
    config.data.augment = False
    config.train.epochs = 1
    config.train.val_exprate_samples = 2
    config.train.warmup_steps = 0
    config.train.checkpoint_dir = str(tmp_path / "checkpoints")
    config.train.log_dir = str(tmp_path / "runs")
    return config


def test_init_from_round_trip_resets_epoch_and_loads_weights(tmp_path):
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    vocab = Vocab.load(vocab_path)
    _write_tiny_split(
        tmp_path / "split",
        [("s0.png", "a + b"), ("s1.png", "b + a"), ("s2.png", "a"), ("s3.png", "b")],
    )

    # "Pretrain": a tiny run that produces a real best.pt via train().
    pretrain_config = _tiny_train_config(tmp_path, vocab_path)
    pretrain_config.train.run_name = "pretrain_run"
    train_module.train(pretrain_config)
    pretrain_ckpt = Path(pretrain_config.train.checkpoint_dir) / "pretrain_run" / "best.pt"
    assert pretrain_ckpt.exists()
    pretrain_blob = torch.load(pretrain_ckpt, weights_only=False)

    # "Finetune": init_from the pretrain checkpoint, one more tiny epoch.
    finetune_config = _tiny_train_config(tmp_path, vocab_path)
    finetune_config.train.run_name = "finetune_run"
    finetune_config.train.init_from = str(pretrain_ckpt)
    train_module.train(finetune_config)
    finetune_ckpt = Path(finetune_config.train.checkpoint_dir) / "finetune_run" / "last.pt"
    finetune_blob = torch.load(finetune_ckpt, weights_only=False)

    # start_epoch was reset to 0 (not continued from pretrain's saved epoch),
    # so after training for 1 epoch the saved "epoch" is 0, not 1+.
    assert finetune_blob["epoch"] == 0
    # A fresh optimizer: both ran exactly 2 steps (one tiny epoch each), so
    # if finetune had instead *resumed* the pretrain optimizer/scheduler
    # state (the --resume path), its step count would be 4, not 2.
    finetune_steps = next(iter(finetune_blob["optimizer"]["state"].values()))["step"]
    pretrain_steps = next(iter(pretrain_blob["optimizer"]["state"].values()))["step"]
    assert finetune_steps == pretrain_steps


# ---------------------------------------------------------------------------
# evaluate.py CLI: must surface a vocab mismatch as a hard failure.
# ---------------------------------------------------------------------------


def test_evaluate_cli_surfaces_vocab_mismatch(tmp_path, capsys):
    from hmer_latex import evaluate as evaluate_module

    config = _tiny_config()
    small_vocab = Vocab(["a", "b"])
    config.data.vocab_path = _write_vocab(tmp_path, ["a", "b"])
    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, small_vocab)

    big_vocab_path = _write_vocab(tmp_path, ["a", "b", "+", "-", "="])
    _write_tiny_split(tmp_path / "split", [("s0.png", "a b")])

    with pytest.raises(SystemExit):
        evaluate_module.main(
            [
                "--checkpoint",
                ckpt_path,
                "--vocab",
                big_vocab_path,
                "--data-dir",
                str(tmp_path / "split"),
            ]
        )


def test_evaluate_cli_happy_path_runs(tmp_path):
    """Matching vocab sizes: the CLI should run end to end and print metrics."""
    from hmer_latex import evaluate as evaluate_module

    config = _tiny_config()
    vocab = Vocab(["a", "b", "+"])
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, vocab)
    _write_tiny_split(tmp_path / "split", [("s0.png", "a + b"), ("s1.png", "b")])

    # Should not raise.
    evaluate_module.main(
        [
            "--checkpoint",
            ckpt_path,
            "--vocab",
            vocab_path,
            "--data-dir",
            str(tmp_path / "split"),
            "--device",
            "cpu",
        ]
    )


# ---------------------------------------------------------------------------
# scripts/build_coverage_labels.py: partitions rows by CROHME token coverage.
# ---------------------------------------------------------------------------


def _load_build_coverage_labels():
    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "build_coverage_labels", repo_root / "scripts" / "build_coverage_labels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_coverage_labels_partitions_rows(tmp_path):
    module = _load_build_coverage_labels()

    crohme_labels = tmp_path / "crohme_train_labels.tsv"
    with open(crohme_labels, "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(
            [("c0.png", "a + b"), ("c1.png", "a - a")]
        )
    covering_tokens = module.crohme_token_set(crohme_labels)
    assert covering_tokens == {"a", "+", "b", "-"}

    rows = [
        ["h0.png", "a + b"],       # fully covered
        ["h1.png", "a - a"],       # fully covered
        ["h2.png", "a + D"],       # D is HME100K-only, not in CROHME's set
        ["h3.png", "Q"],           # entirely uncovered
    ]
    covered, uncovered = module.partition(rows, covering_tokens)

    assert [r[0] for r in covered] == ["h0.png", "h1.png"]
    assert [r[0] for r in uncovered] == ["h2.png", "h3.png"]
    assert len(covered) + len(uncovered) == len(rows)


def test_build_coverage_labels_main_writes_files_and_reports_fractions(tmp_path, capsys, monkeypatch):
    module = _load_build_coverage_labels()
    monkeypatch.setattr(module, "PROCESSED_DIR", tmp_path)

    crohme_dir = tmp_path / "crohme_train"
    crohme_dir.mkdir()
    with open(crohme_dir / "labels.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows([("c0.png", "a + b")])

    hme_dir = tmp_path / "hme100k_fake"
    hme_dir.mkdir()
    with open(hme_dir / "labels.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(
            [("h0.png", "a + b"), ("h1.png", "a + D")]
        )

    monkeypatch.setattr(
        "sys.argv",
        [
            "build_coverage_labels.py",
            "--splits",
            "hme100k_fake",
            "--crohme-train-labels",
            str(crohme_dir / "labels.tsv"),
        ],
    )
    module.main()

    covered_rows = list(csv.reader(open(hme_dir / "labels_covered.tsv", newline=""), delimiter="\t"))
    uncovered_rows = list(csv.reader(open(hme_dir / "labels_uncovered.tsv", newline=""), delimiter="\t"))
    assert [r[0] for r in covered_rows] == ["h0.png"]
    assert [r[0] for r in uncovered_rows] == ["h1.png"]

    out = capsys.readouterr().out
    assert "hme100k_fake" in out
    assert "50.00%" in out  # 1 of 2 covered
