"""Score any checkpoint against any data directory from the command line.

`eval.py` has no entry point of its own, and `train.score_best_checkpoint`
hardcodes exactly two splits (val/test of the run's own config). This gives
one reusable command for every cross-dataset number the transfer experiment
needs: zero-shot CROHME->HME100K, the finetuned arms' CROHME/HME100K test
numbers, and the easy/medium/hard breakdown (via `--labels-file`).

Usage:
    uv run python -m hmer_latex.evaluate --checkpoint checkpoints/run/best.pt \
        --vocab data/processed/vocab_union.json \
        --data-dir data/processed/hme100k_test \
        --labels-file labels_hard.tsv --beam-width 5 --bidirectional \
        --json out.json

Unlike `eval.load_for_inference`, which silently falls back to the
checkpoint's own vocab size on a mismatch (so plain ad-hoc inference doesn't
crash), this CLI treats that fallback as a hard failure: a checkpoint scored
against the wrong vocab produces fluent-looking nonsense and a plausible but
meaningless metric, which is exactly the failure mode this tool exists to
report honestly.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from hmer_latex.data.loaders import make_loader
from hmer_latex.data.vocab import Vocab
from hmer_latex.eval import evaluate, format_metrics, load_for_inference


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="path to a train.save_checkpoint file")
    parser.add_argument(
        "--vocab",
        required=True,
        help="vocab.json path to score against -- compared against the "
        "checkpoint's own vocab size; mismatch is a hard failure",
    )
    parser.add_argument("--data-dir", required=True, help="split directory, e.g. data/processed/hme100k_test")
    parser.add_argument(
        "--labels-file",
        default="labels.tsv",
        help="which labels file in --data-dir to score, e.g. labels_hard.tsv or labels_covered.tsv",
    )
    parser.add_argument("--beam-width", type=int, default=1, help="1 == greedy")
    parser.add_argument("--bidirectional", action="store_true", help="fuse an R2L decode (BTTR-style)")
    parser.add_argument("--batch-size", type=int, default=None, help="override the checkpoint's own batch_size")
    parser.add_argument("--device", default="auto", help="'auto' picks cuda > mps > cpu")
    parser.add_argument("--json", default=None, help="also write the metrics dict to this path")
    args = parser.parse_args(argv)

    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model, vocab, config, info = load_for_inference(args.checkpoint, device)

    # Score against the vocab the caller asked for, not whatever
    # load_for_inference silently fell back to -- the checkpoint's model
    # was already (re)built at the checkpoint's own vocab size if these
    # disagree, so continuing would silently score token ids that don't
    # mean what --vocab says they mean.
    requested_vocab = Vocab.load(args.vocab)
    if info.vocab_mismatch or len(requested_vocab) != len(vocab):
        raise SystemExit(
            f"vocab size mismatch: checkpoint '{args.checkpoint}' was loaded "
            f"against a {len(vocab)}-token vocab (its own), but "
            f"'{args.vocab}' has {len(requested_vocab)} tokens. "
            + (info.vocab_mismatch_message or "")
            + "\nRefusing to score -- a silent mismatch here produces "
            "fluent nonsense and a plausible-looking but meaningless metric."
        )
    vocab = requested_vocab

    if args.batch_size is not None:
        config.data.batch_size = args.batch_size

    loader = make_loader(args.data_dir, vocab, config, labels_file=args.labels_file)
    metrics, samples = evaluate(
        model,
        loader,
        vocab,
        device,
        beam_width=args.beam_width,
        bidirectional=args.bidirectional,
    )

    print(f"checkpoint  {args.checkpoint}")
    print(f"data_dir    {args.data_dir} / {args.labels_file}")
    print(f"  {format_metrics(metrics)}")
    print("\nsample predictions:")
    for ref, pred in samples:
        print(f"  ref  {ref}")
        print(f"  pred {pred}\n")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"wrote metrics to {args.json}")


if __name__ == "__main__":
    main(sys.argv[1:])
