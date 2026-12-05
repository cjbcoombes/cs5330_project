"""Build the union vocab for the CROHME -> HME100K transfer experiment.

Usage:
    uv run python scripts/build_union_vocab.py

Reads data/processed/{crohme_train,hme100k_train}/labels.tsv and writes
data/processed/vocab_union.json.

Why a *new* file rather than extending vocab.json: `Vocab.build_from_labels`
sorts the token set (`data/vocab.py:85-89`), so adding even one token
reorders every id above it, and token ids are baked into every existing
checkpoint. vocab.json must stay byte-identical across this script's runs;
the same refuse-to-overwrite-on-disagreement guard `prepare_data.py` uses
for vocab.json is applied here to vocab_union.json for the same reason.

Train splits only, same as prepare_data.py: val/test unknowns are expected
and should map to <unk> rather than inflating the vocab with labels no
training signal ever touches.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from prepare_data import PROCESSED_DIR, read_labels, unk_rate

from hmer_latex.data.vocab import Vocab

UNION_VOCAB_PATH = PROCESSED_DIR / "vocab_union.json"

# (split name, dir name) for every split the union vocab's <unk> rate should
# be reported against -- the three CROHME splits plus the three HME100K ones.
ALL_SPLITS = [
    ("crohme_train", "crohme_train"),
    ("crohme_val", "crohme_val"),
    ("crohme_test", "crohme_test"),
    ("hme100k_train", "hme100k_train"),
    ("hme100k_val", "hme100k_val"),
    ("hme100k_test", "hme100k_test"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-vocab",
        action="store_true",
        help=(
            "Overwrite an existing vocab_union.json that disagrees with the "
            "freshly built vocab, instead of refusing. Use only when the "
            "disagreement is an intentional labeling-rule change and every "
            "checkpoint built on the old union vocab is known-expendable."
        ),
    )
    args = parser.parse_args()

    crohme_train = PROCESSED_DIR / "crohme_train"
    hme100k_train = PROCESSED_DIR / "hme100k_train"
    missing = [d for d in (crohme_train, hme100k_train) if not (d / "labels.tsv").exists()]
    if missing:
        raise SystemExit(
            "Missing processed train labels:\n  "
            + "\n  ".join(str(d / "labels.tsv") for d in missing)
            + "\n\nRun: uv run python scripts/prepare_data.py "
            "&& uv run python scripts/prepare_hme100k.py"
        )

    labels = read_labels(crohme_train) + read_labels(hme100k_train)
    vocab = Vocab.build_from_labels(labels)

    if UNION_VOCAB_PATH.exists():
        existing = Vocab.load(UNION_VOCAB_PATH)
        if existing.itos != vocab.itos:
            if args.force_vocab:
                print(
                    f"  --force-vocab: overwriting {UNION_VOCAB_PATH} "
                    f"({len(existing)} -> {len(vocab)} tokens); "
                    f"every existing checkpoint is now undecodable."
                )
                vocab.save(UNION_VOCAB_PATH)
            else:
                raise SystemExit(
                    f"{UNION_VOCAB_PATH} disagrees with the vocab built from "
                    f"{crohme_train} + {hme100k_train} "
                    f"({len(existing)} vs {len(vocab)} tokens). "
                    f"Pass --force-vocab to overwrite (only if this "
                    f"disagreement is intentional and every checkpoint built "
                    f"on the old union vocab is expendable), or delete it to "
                    f"rebuild, and retrain anything that used it."
                )
    else:
        vocab.save(UNION_VOCAB_PATH)

    print(f"\n{'=' * 58}\nbuild_union_vocab summary\n{'=' * 58}")
    print(f"  vocab_union   {len(vocab):>6} tokens -> {UNION_VOCAB_PATH}")
    for name, dir_name in ALL_SPLITS:
        split_dir = PROCESSED_DIR / dir_name
        if not (split_dir / "labels.tsv").exists():
            print(f"  <unk> rate    (missing)  on {name}")
            continue
        rate = unk_rate(read_labels(split_dir), vocab)
        print(f"  <unk> rate    {rate * 100:>6.3f}%  on {name}")


if __name__ == "__main__":
    main()
