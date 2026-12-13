"""Repoint stale `vocab_path` entries recorded inside checkpoint blobs.

Why this script exists
-----------------------
Slice 1 renamed the data layout: `data/processed` (the old CROHME-only layout)
became `data/processed_old`, and `data/processed_both` (the merged
CROHME+HME100K layout) was moved in as the new `data/processed`. That new
`data/processed` directory holds four vocab files of different sizes:

    vocab.json           117 tokens  (the new canonical merged vocab)
    vocab_pre_bttr.json  138 tokens  (pre-BTTR-era vocab, no <sos_r2l>)
    vocab_old.json       139 tokens  (legacy vocab, has <sos_r2l>)
    vocab_union.json     187 tokens  (CROHME+HME100K token union)

Every checkpoint trained before this rename stored its `vocab_path` relative
to the *old* `data/processed`, where `vocab.json` meant the 139-token legacy
vocab. After the rename, `data/processed/vocab.json` means something else
entirely (117 tokens). So any checkpoint whose stored path still says
`vocab.json` is now pointing at a vocab of the wrong size, and the vocab
"reconstruction" shim that used to paper over size mismatches has been
deleted (slice 2) -- a mismatch is now a hard error instead of a silent
patch-up.

The stored path is exactly the thing that's unreliable here: it reflects
where a vocab file used to live, not what the checkpoint was actually trained
against. The one piece of ground truth every checkpoint carries is its own
decoder embedding table -- `decoder.embed.weight` has one row per vocab
entry, so its first dimension is the true vocab size the model was trained
with, independent of any path string. This script trusts that number, maps
it to the correctly-sized vocab file under the new `data/processed`, and
rewrites the checkpoint's stored path (both the top-level `vocab_path` key
and the copy embedded in `config["data"]["vocab_path"]`, since the viz picker
displays the latter) to match.

Usage
-----
    python scripts/repoint_checkpoint_vocab.py              # dry run (default)
    python scripts/repoint_checkpoint_vocab.py --write       # actually rewrite
    python scripts/repoint_checkpoint_vocab.py --checkpoint-root checkpoints
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

# Embedding size -> correct vocab file under data/processed.
SIZE_TO_VOCAB = {
    138: "vocab_pre_bttr.json",
    139: "vocab_old.json",
    187: "vocab_union.json",
}

EMBED_KEY = "decoder.embed.weight"


def _iter_checkpoint_files(checkpoint_root: Path):
    for run_dir in sorted(checkpoint_root.iterdir()):
        if not run_dir.is_dir():
            continue
        for name in ("best.pt", "last.pt"):
            path = run_dir / name
            if path.exists():
                yield path


def _plan_for(path: Path) -> dict:
    """Inspect a single checkpoint and decide what (if anything) to do."""
    blob = torch.load(path, map_location="cpu", weights_only=False)

    model_state = blob.get("model") if isinstance(blob, dict) else None
    embed = model_state.get(EMBED_KEY) if isinstance(model_state, dict) else None
    if embed is None:
        return {
            "path": path,
            "status": "no-embedding",
            "embed_size": None,
            "stored_path": blob.get("vocab_path") if isinstance(blob, dict) else None,
            "target": None,
            "blob": blob,
        }

    embed_size = int(embed.shape[0])
    stored_path = blob.get("vocab_path") if isinstance(blob, dict) else None
    target_name = SIZE_TO_VOCAB.get(embed_size)

    if target_name is None:
        status = "unhandled-size"
        target = None
    else:
        stored_basename = Path(stored_path).name if stored_path else None
        if stored_basename == target_name:
            status = "already-correct"
        else:
            status = "needs-rewrite"
        target = f"data/processed/{target_name}"

    return {
        "path": path,
        "status": status,
        "embed_size": embed_size,
        "stored_path": stored_path,
        "target": target,
        "blob": blob,
    }


def _apply_rewrite(plan: dict) -> None:
    blob = plan["blob"]
    target = plan["target"]

    blob["vocab_path"] = target

    config = blob.get("config")
    if isinstance(config, dict):
        data_cfg = config.get("data")
        if isinstance(data_cfg, dict):
            data_cfg["vocab_path"] = target

    torch.save(blob, plan["path"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("checkpoints"),
        help="Directory containing one subdirectory per run (default: checkpoints).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Actually rewrite checkpoints. Without this flag, only report planned changes.",
    )
    args = parser.parse_args()

    checkpoint_root = args.checkpoint_root
    if not checkpoint_root.is_dir():
        raise SystemExit(f"checkpoint root not found: {checkpoint_root}")

    rows = []
    for path in _iter_checkpoint_files(checkpoint_root):
        rows.append(_plan_for(path))

    header = f"{'path':55} {'embed':>6} {'stored':25} {'target':25} status"
    print(header)
    print("-" * len(header))

    n_rewrite = 0
    n_already = 0
    n_unhandled = 0
    n_no_embed = 0

    for row in rows:
        rel = str(row["path"])
        stored_basename = Path(row["stored_path"]).name if row["stored_path"] else "(none)"
        target_basename = Path(row["target"]).name if row["target"] else "(n/a)"
        embed_display = row["embed_size"] if row["embed_size"] is not None else "?"
        print(f"{rel:55} {str(embed_display):>6} {stored_basename:25} {target_basename:25} {row['status']}")

        if row["status"] == "needs-rewrite":
            n_rewrite += 1
        elif row["status"] == "already-correct":
            n_already += 1
        elif row["status"] == "unhandled-size":
            n_unhandled += 1
        elif row["status"] == "no-embedding":
            n_no_embed += 1

    print()
    print(
        f"{len(rows)} checkpoint files scanned: "
        f"{n_rewrite} need rewrite, {n_already} already correct, "
        f"{n_unhandled} unhandled size, {n_no_embed} no embedding found."
    )

    if not args.write:
        print("\nDry run only -- no files written. Pass --write to apply changes.")
        return

    written = 0
    for row in rows:
        if row["status"] == "needs-rewrite":
            _apply_rewrite(row)
            written += 1
            print(f"wrote: {row['path']} -> {row['target']}")

    print(f"\nWrote {written} checkpoint file(s).")


if __name__ == "__main__":
    main()
