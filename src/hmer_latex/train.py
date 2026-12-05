"""Training entry point.

Usage:
    uv run python -m hmer_latex.train --preset densenet_small
    uv run python -m hmer_latex.train --preset simple_mvp \
        --set data.train_dir=data/processed/crohme_tiny data.augment=false

Logs scalars to TensorBoard under `{train.log_dir}/{train.run_name}`:

    uv run tensorboard --logdir runs

Each epoch logs teacher-forced train/val loss plus greedy-decoded val
ExpRate, and `best.pt` is selected on **val ExpRate** -- not on loss, which
can keep improving while exact-match accuracy stalls. Expect ExpRate to sit
at 0 for the first several epochs even as token accuracy looks healthy:
labels average 15 tokens, so exact match needs almost every token right.
"""

from __future__ import annotations

import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.loaders import (
    label_lengths,
    make_loader,
    test_loader,
    train_loader,
    val_loader,
)
from hmer_latex.data.vocab import PAD, Vocab
from hmer_latex.eval import (
    _VOCAB_SIZED_KEY,
    amp_ctx,
    amp_dtype,
    build_model,
    evaluate,
    format_metrics,
    load_for_inference,
)


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed everything that affects a run: init, shuffling, augmentation.

    Without this, two configs that differ by a percent or two of ExpRate
    can't be told apart from run-to-run noise.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    lr_sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    config: ExperimentConfig,
    epoch: int,
    best_exprate: float,
    best_val_loss: float,
) -> None:
    """Write everything needed to either resume training or run inference.

    `config` is here because you need d_model/nhead/num_decoder_layers to
    *construct* the model before load_state_dict will accept the weights;
    `vocab_path` because token id 47 means nothing on its own, and a
    rebuilt vocab reorders ids and silently produces fluent nonsense.
    `best_val_loss` is the ExpRate tie-break (see `train`) -- it has to be
    saved alongside `best_exprate`, or resuming restarts the tie-break at
    +inf and a worse checkpoint can overwrite `best.pt` on a tie. `scaler`
    carries the fp16 loss-scale factor (a no-op dict when disabled), so a
    resumed run doesn't have to re-discover it by trial and error.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": lr_sched.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_exprate": best_exprate,
            "best_val_loss": best_val_loss,
            "config": asdict(config),
            "vocab_path": config.data.vocab_path,
        },
        path,
    )


def load_init_weights(path: str, model: torch.nn.Module, vocab: Vocab, device: torch.device) -> None:
    """Load only `blob["model"]` from `path` into `model`, in place.

    This is `train.init_from`: a *finetune* init, not `--resume`. Unlike
    `--resume` (which also restores optimizer/scheduler/epoch, so resuming a
    finished pretrain lands on a cosine-annealed LR of ~0), this is meant to
    start a fresh run -- fresh optimizer, scheduler, scaler, start_epoch=0 --
    from another run's weights.

    Hard-fails if the checkpoint's vocab size (read off
    `eval._VOCAB_SIZED_KEY`, the same key `load_for_inference` inspects)
    disagrees with `len(vocab)`, rather than silently degrading the way
    `load_for_inference` does for plain inference loading -- a silent
    mismatch here would quietly scramble every token id for the rest of
    training.
    """
    blob = torch.load(path, map_location=device, weights_only=False)
    state = blob["model"]
    vocab_size = len(vocab)
    if _VOCAB_SIZED_KEY in state:
        ckpt_vocab_size = state[_VOCAB_SIZED_KEY].shape[0]
        if ckpt_vocab_size != vocab_size:
            raise SystemExit(
                f"train.init_from='{path}' was trained with a "
                f"{ckpt_vocab_size}-token vocab, but the current vocab has "
                f"{vocab_size} tokens. Loading anyway would silently scramble "
                "every token id -- use a checkpoint trained on the same "
                "vocab, or rebuild the vocab to match."
            )
    model.load_state_dict(state)


def check_label_lengths(loader: DataLoader, max_seq_len: int) -> None:
    """Fail now, with a useful message, rather than on a shape assert later.

    collate adds one position for sos/eos, and the decoder's causal mask and
    positional encoding are only built out to max_seq_len. The longest real
    CROHME train label is 204 tokens, so a default of 100 blows up partway
    into the first epoch -- on whichever batch happens to contain it.
    """
    lengths = label_lengths(loader)
    if not lengths:
        return
    longest, label = lengths[0]
    if longest + 1 > max_seq_len:
        raise SystemExit(
            f"the training data contains a {longest}-token label, which needs "
            f"max_seq_len >= {longest + 1} (currently {max_seq_len}).\n"
            f"Either raise --set model.max_seq_len={longest + 1} or drop the "
            f"sample.\n  {label[:120]}"
        )


def build_schedule(
    opt: torch.optim.Optimizer, warmup: int, total_steps: int
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warmup then cosine decay, stepped once per batch.

    Post-norm transformers are famously unstable in the first few hundred
    steps without the warmup. Cosine's T_max is in *steps*, not epochs --
    get that wrong and the LR anneals to zero in the first epoch.
    """
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps - warmup)
    if warmup <= 0:
        return cosine
    return torch.optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, total_iters=warmup),
            cosine,
        ],
        milestones=[warmup],
    )


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    lr_sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    ce_loss: torch.nn.Module,
    pad_id: int,
    device: torch.device,
    writer: SummaryWriter,
    step: int,
    desc: str,
    bidirectional: bool = False,
) -> tuple[int, float, float]:
    """One pass over the training split -> (next step, epoch loss, token acc).

    Both epoch figures are token-weighted rather than a mean of batch means:
    T varies per batch, so averaging batch losses over-weights batches of
    short formulas.

    `scaler` is a no-op pass-through when constructed with `enabled=False`
    (bf16/CPU/MPS, see `train`'s amp_dtype check) -- it's threaded through
    unconditionally so this function doesn't need its own device branching.

    `bidirectional`: `loader` yields BTTR-style 8-tuples (see
    data/datasets.py::collate_batch) and the L2R and R2L teacher-forced CE
    losses are *averaged* into one scalar. Both directions' real
    tokens count toward the epoch's token accuracy.
    """
    model.train()
    loss_sum, correct, tokens = 0.0, 0, 0

    bar = tqdm(loader, desc=desc, leave=False)
    if bidirectional:
        for imgs, img_mask, tgt_in, tgt_out, tgt_mask, tgt_in_r2l, tgt_out_r2l, tgt_mask_r2l in bar:
            imgs, img_mask = imgs.to(device), img_mask.to(device)
            tgt_in, tgt_out, tgt_mask = tgt_in.to(device), tgt_out.to(device), tgt_mask.to(device)
            tgt_in_r2l = tgt_in_r2l.to(device)
            tgt_out_r2l, tgt_mask_r2l = tgt_out_r2l.to(device), tgt_mask_r2l.to(device)

            opt.zero_grad()
            with amp_ctx(device):
                logits_l2r, logits_r2l = model.forward_bidirectional(
                    imgs, img_mask, tgt_in, tgt_mask, tgt_in_r2l, tgt_mask_r2l
                )
                loss = (
                    ce_loss(logits_l2r.transpose(1, 2), tgt_out)
                    + ce_loss(logits_r2l.transpose(1, 2), tgt_out_r2l)
                ) / 2
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            lr_sched.step()

            real = tgt_out != pad_id
            real_r2l = tgt_out_r2l != pad_id
            n_tokens = int(real.sum()) + int(real_r2l.sum())
            with torch.no_grad():
                n_correct = int(((logits_l2r.argmax(-1) == tgt_out) & real).sum())
                n_correct += int(((logits_r2l.argmax(-1) == tgt_out_r2l) & real_r2l).sum())

            loss_sum += loss.item() * n_tokens
            correct += n_correct
            tokens += n_tokens

            batch_acc = n_correct / max(n_tokens, 1)
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/token_acc", batch_acc, step)
            writer.add_scalar("train/lr", lr_sched.get_last_lr()[0], step)
            bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{batch_acc:.3f}")
            step += 1

        return step, loss_sum / max(tokens, 1), correct / max(tokens, 1)

    for imgs, img_mask, tgt_in, tgt_out, tgt_mask in bar:
        imgs, img_mask = imgs.to(device), img_mask.to(device)
        tgt_in, tgt_out = tgt_in.to(device), tgt_out.to(device)
        tgt_mask = tgt_mask.to(device)

        opt.zero_grad()
        with amp_ctx(device):
            logits = model(imgs, img_mask, tgt_in, tgt_mask)
            loss = ce_loss(logits.transpose(1, 2), tgt_out)
        # fp16 grads can underflow before clipping/stepping, so they're
        # unscaled back to true magnitude first; bf16/fp32 scaler.unscale_
        # is a no-op since scaler.scale(loss) was already a no-op there.
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(opt)
        scaler.update()
        lr_sched.step()

        real = tgt_out != pad_id
        n_tokens = int(real.sum())
        with torch.no_grad():
            n_correct = int(((logits.argmax(-1) == tgt_out) & real).sum())

        loss_sum += loss.item() * n_tokens
        correct += n_correct
        tokens += n_tokens

        batch_acc = n_correct / max(n_tokens, 1)
        writer.add_scalar("train/loss", loss.item(), step)
        writer.add_scalar("train/token_acc", batch_acc, step)
        writer.add_scalar("train/lr", lr_sched.get_last_lr()[0], step)
        bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{batch_acc:.3f}")
        step += 1

    return step, loss_sum / max(tokens, 1), correct / max(tokens, 1)


@torch.no_grad()
def validation_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    ce_loss: torch.nn.Module,
    pad_id: int,
    device: torch.device,
) -> float:
    """Teacher-forced loss over the val split -- cheap, and the signal for
    overfitting. ExpRate is the metric that matters, but it is slow and sits
    at 0 early in training, when loss is still the only thing moving."""
    model.eval()
    loss_sum, tokens = 0.0, 0
    for imgs, img_mask, tgt_in, tgt_out, tgt_mask in loader:
        imgs, img_mask = imgs.to(device), img_mask.to(device)
        tgt_in, tgt_out = tgt_in.to(device), tgt_out.to(device)
        tgt_mask = tgt_mask.to(device)
        with amp_ctx(device):
            logits = model(imgs, img_mask, tgt_in, tgt_mask)
            loss = ce_loss(logits.transpose(1, 2), tgt_out)
        n = int((tgt_out != pad_id).sum())
        loss_sum += loss.item() * n
        tokens += n
    return loss_sum / max(tokens, 1)


def log_validation(
    writer: SummaryWriter,
    epoch: int,
    val_loss: float,
    metrics: dict,
    samples: list[tuple[str, str]],
) -> None:
    writer.add_scalar("val/loss", val_loss, epoch)
    writer.add_scalar("val/exprate", metrics["exprate"], epoch)
    writer.add_scalar("val/exprate_leq1", metrics["exprate_leq1"], epoch)
    writer.add_scalar("val/exprate_leq2", metrics["exprate_leq2"], epoch)
    writer.add_scalar("val/ser", metrics["symbol_error_rate"], epoch)
    writer.add_text(
        "val/predictions",
        "\n\n".join(f"ref  `{r}`\n\npred `{p}`" for r, p in samples),
        epoch,
    )


def score_best_checkpoint(
    checkpoint: Path, config: ExperimentConfig, vocab: Vocab, device: torch.device
) -> dict:
    """Reload the best checkpoint and score it on the *full* val and test
    splits. The per-epoch ExpRate is a subset estimate; these are the numbers
    to report.

    Unlike the per-epoch ExpRate (always greedy/L2R, for a fast, comparable
    per-epoch signal), this final pass uses the run's actual configured
    `train.beam_width`/`train.bidirectional`.
    """
    print(f"\nScoring '{checkpoint}' on the full val and test splits...")
    model, _, _, _ = load_for_inference(checkpoint, device)

    results: dict = {}
    for split, data_dir in (("val", config.data.val_dir), ("test", config.data.test_dir)):
        metrics, _ = evaluate(
            model,
            make_loader(data_dir, vocab, config),
            vocab,
            device,
            beam_width=config.train.beam_width,
            bidirectional=config.train.bidirectional,
        )
        print(f"  {split:<5} {format_metrics(metrics)}")
        results[f"final_{split}/exprate"] = metrics["exprate"]
        results[f"final_{split}/exprate_leq1"] = metrics["exprate_leq1"]
        results[f"final_{split}/exprate_leq2"] = metrics["exprate_leq2"]
        results[f"final_{split}/ser"] = metrics["symbol_error_rate"]
    return results


def train(config: ExperimentConfig, resume_path: str | None = None) -> None:
    if resume_path is not None and config.train.init_from:
        raise SystemExit(
            "--resume and train.init_from are mutually exclusive: --resume "
            "continues *this* run (restores optimizer/scheduler/epoch too), "
            "while init_from starts a fresh run from another run's weights. "
            "Pick one."
        )

    set_seed(config.train.seed)
    device = pick_device(config.train.device)
    print(f"Training on device: {device}")

    vocab = Vocab.load(config.data.vocab_path)
    pad_id = vocab.stoi[PAD]
    print(f"Loaded vocab from '{config.data.vocab_path}' with {len(vocab)} symbols")

    train_dl = train_loader(config, vocab)
    val_dl = val_loader(config, vocab)
    exprate_dl = val_loader(config, vocab, limit=config.train.val_exprate_samples)
    # Checked against all three splits so a too-long label fails now, not
    # mid-epoch (train) or after the whole training budget is spent, during
    # score_best_checkpoint's final test-split pass (val/test).
    check_label_lengths(train_dl, config.model.max_seq_len)
    check_label_lengths(val_dl, config.model.max_seq_len)
    check_label_lengths(test_loader(config, vocab), config.model.max_seq_len)
    print(
        f"Train '{config.data.train_dir}' {len(train_dl.dataset)} samples, "
        f"val '{config.data.val_dir}' {len(val_dl.dataset)} samples, "
        f"batch_size={config.data.batch_size}, batches={len(train_dl)}"
    )

    model = build_model(config, len(vocab)).to(device)
    print(
        f"Built {config.model.encoder} encoder + {config.model.num_decoder_layers}-layer "
        f"decoder, d_model={config.model.d_model}, nhead={config.model.nhead}"
    )
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    if config.train.init_from:
        print(f"Initializing weights from '{config.train.init_from}' (fresh optimizer/scheduler, epoch 0)")
        load_init_weights(config.train.init_from, model, vocab, device)

    num_epochs = config.train.epochs
    total_steps = max(num_epochs * len(train_dl), 1)
    opt = torch.optim.AdamW(
        model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    lr_sched = build_schedule(
        opt, min(config.train.warmup_steps, total_steps - 1), total_steps
    )
    ce_loss = torch.nn.CrossEntropyLoss(ignore_index=pad_id)
    # Only fp16 needs loss scaling (see amp_dtype's docstring); bf16/fp32
    # construct a disabled scaler, which makes scale/unscale_/step/update
    # no-ops so train_one_epoch doesn't need its own device branching.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype(device) == torch.float16)

    ckpt_dir = Path(config.train.checkpoint_dir) / config.train.run_name
    writer = SummaryWriter(log_dir=Path(config.train.log_dir) / config.train.run_name)
    writer.add_text("config", f"```\n{config}\n```")
    if config.train.init_from:
        writer.add_text("init_from", config.train.init_from)
    print(f"Logging to '{writer.log_dir}', checkpointing to '{ckpt_dir}'")

    start_epoch = 0
    step = 0
    best_exprate = -1.0
    best_val_loss = float("inf")
    final_metrics: dict = {}

    if resume_path is not None:
        print(f"Resuming from '{resume_path}'")
        blob = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["optimizer"])
        lr_sched.load_state_dict(blob["scheduler"])
        scaler.load_state_dict(blob["scaler"])
        start_epoch = blob["epoch"] + 1
        best_exprate = blob["best_exprate"]
        best_val_loss = blob["best_val_loss"]
        step = start_epoch * len(train_dl)
        print(
            f"Resumed at epoch {start_epoch}/{num_epochs}, "
            f"best_exprate={best_exprate:.4f}, best_val_loss={best_val_loss:.4f}"
        )

    for epoch_i in range(start_epoch, num_epochs):
        # StrokeVariationDataset reseeds its per-sample RNG from (epoch,
        # index) so epochs genuinely differ under on-the-fly rendering (see
        # the plan doc's Stage 3). Guarded by hasattr so this lands
        # independently of that dataset existing yet, and unwrapped through
        # Subset (train_limit wraps the dataset in one) since set_epoch
        # lives on the underlying dataset, not the Subset view.
        epoch_target = train_dl.dataset
        if isinstance(epoch_target, Subset):
            epoch_target = epoch_target.dataset
        if hasattr(epoch_target, "set_epoch"):
            epoch_target.set_epoch(epoch_i)

        step, epoch_loss, epoch_acc = train_one_epoch(
            model, train_dl, opt, lr_sched, scaler, ce_loss, pad_id, device, writer,
            step, desc=f"epoch {epoch_i + 1}/{num_epochs}",
            bidirectional=config.train.bidirectional,
        )
        writer.add_scalar("train/loss_epoch", epoch_loss, epoch_i)
        writer.add_scalar("train/token_acc_epoch", epoch_acc, epoch_i)

        val_loss = validation_loss(model, val_dl, ce_loss, pad_id, device)
        val_metrics, samples = evaluate(model, exprate_dl, vocab, device)
        log_validation(writer, epoch_i, val_loss, val_metrics, samples)
        print(
            f"epoch {epoch_i + 1}/{num_epochs}  train_loss={epoch_loss:.4f}  "
            f"token_acc={epoch_acc:.4f}  val_loss={val_loss:.4f}  "
            f"{format_metrics(val_metrics)}  lr={lr_sched.get_last_lr()[0]:.2e}"
        )

        # ExpRate first, val loss as the tie-break -- early on every epoch
        # ties at 0.0 ExpRate, and loss is the only thing distinguishing them.
        # Resolved *before* saving last.pt, so last.pt (the resume point)
        # always carries the true best-so-far rather than last epoch's.
        exprate = val_metrics["exprate"]
        is_best = exprate > best_exprate or (exprate == best_exprate and val_loss < best_val_loss)
        if is_best:
            best_exprate, best_val_loss = exprate, val_loss

        save_checkpoint(
            ckpt_dir / "last.pt", model, opt, lr_sched, scaler, config, epoch_i,
            best_exprate, best_val_loss,
        )
        if is_best:
            save_checkpoint(
                ckpt_dir / "best.pt", model, opt, lr_sched, scaler, config, epoch_i,
                best_exprate, best_val_loss,
            )

        final_metrics = {"val/exprate": exprate, "val/loss": val_loss}

    final_metrics.update(score_best_checkpoint(ckpt_dir / "best.pt", config, vocab, device))
    writer.add_hparams(config.flat(), final_metrics)
    writer.close()
    print(f"\nDone. best val ExpRate={best_exprate:.4f}, checkpoints in '{ckpt_dir}'")


def main() -> None:
    config, resume_path = ExperimentConfig.from_cli(sys.argv[1:])
    train(config, resume_path)


if __name__ == "__main__":
    main()
