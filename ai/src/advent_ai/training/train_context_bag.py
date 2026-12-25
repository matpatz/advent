"""Train the sparse context-bag name classifier on CPU (fast v0 experiment)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from advent_ai.evaluation.metrics import name_metrics
from advent_ai.model.context_bag import (
    ContextBagConfig, ContextBagRenamer, build_examples, checkpoint_payload_context,
    collate_bags, load_context_checkpoint, target_binding_kind,
)
from advent_ai.naming import is_machine_generated_name
from advent_ai.training.train_tiny import load_windows


@torch.no_grad()
def predict_context_with_confidence(
    model: ContextBagRenamer, labels: Sequence[str], bags: Sequence[Any], batch_size: int = 2048,
) -> tuple[list[str], list[float]]:
    model.eval()
    predictions: list[str] = []
    confidences: list[float] = []
    for start in range(0, len(bags), batch_size):
        indices, offsets = collate_bags(bags, range(start, min(start + batch_size, len(bags))))
        logits = model(indices, offsets)
        probs = torch.softmax(logits, dim=-1)
        top_probs, predicted = probs.max(dim=-1)
        predictions.extend(labels[index] for index in predicted.tolist())
        confidences.extend(float(p) for p in top_probs.tolist())
    return predictions, confidences


@torch.no_grad()
def predict_context(
    model: ContextBagRenamer, labels: Sequence[str], bags: Sequence[Any], batch_size: int = 2048,
) -> list[str]:
    predictions, _ = predict_context_with_confidence(model, labels, bags, batch_size=batch_size)
    return predictions


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    train_windows = load_windows(data_dir / "train.pkl.gz")
    val_windows = load_windows(data_dir / "val.pkl.gz")
    if not 0 < args.train_fraction <= 1:
        raise ValueError("--train-fraction must be in (0, 1]")
    if args.train_fraction < 1:
        # Nested, seed-independent window subsample for learning-curve probes.
        order = list(range(len(train_windows)))
        random.Random(1337).shuffle(order)
        keep = sorted(order[:max(1, int(len(train_windows) * args.train_fraction))])
        train_windows = [train_windows[index] for index in keep]
        print(f"train subsample: {len(train_windows)}/{len(order)} windows "
              f"({args.train_fraction:g})", flush=True)
    started = time.time()
    train_bags, train_labels, _ = build_examples(
        train_windows, buckets=args.buckets, feature_version=args.feature_version,
        token_vocab=meta["token_vocab"],
    )
    val_bags, val_labels, _ = build_examples(
        val_windows, buckets=args.buckets, feature_version=args.feature_version,
        token_vocab=meta["token_vocab"],
    )
    print(f"built bags: train {len(train_bags)}, val {len(val_bags)} in {time.time()-started:.1f}s",
          flush=True)
    counts = Counter(
        label for label in train_labels
        if not (args.exclude_machine_labels and is_machine_generated_name(label))
    )
    top_labels = [label for label, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:args.num_labels]]
    label_to_id = {label: index for index, label in enumerate(top_labels)}
    train_label_ids = [label_to_id.get(label, -1) for label in train_labels]
    coverage = sum(1 for index in train_label_ids if index >= 0) / len(train_label_ids)
    print(f"labels {len(top_labels)}, train coverage {coverage:.3f}", flush=True)
    if args.target_kinds:
        wanted_kinds = {kind.strip() for kind in args.target_kinds.split(",") if kind.strip()}
        vocab = meta["token_vocab"]

        def kinds_for(windows):
            return [
                target_binding_kind(window, target, vocab)[0]
                for window in windows
                for target in window["targets"]
            ]

        train_keep = [i for i, kind in enumerate(kinds_for(train_windows)) if kind in wanted_kinds]
        val_keep = [i for i, kind in enumerate(kinds_for(val_windows)) if kind in wanted_kinds]
        if not train_keep:
            raise ValueError("--target-kinds selected no training targets")
        train_bags = [train_bags[i] for i in train_keep]
        train_labels = [train_labels[i] for i in train_keep]
        train_label_ids = [train_label_ids[i] for i in train_keep]
        val_bags = [val_bags[i] for i in val_keep]
        val_labels = [val_labels[i] for i in val_keep]
        print(
            f"target kinds {sorted(wanted_kinds)}: train {len(train_keep)}, val {len(val_keep)}",
            flush=True,
        )
    num_views = 3 if args.feature_version >= 5 else 1
    config = ContextBagConfig(
        buckets=args.buckets, dim=args.dim, num_labels=len(top_labels),
        dropout=args.dropout, feature_version=args.feature_version,
        hidden_dim=args.hidden_dim, num_views=num_views,
    )
    model = ContextBagRenamer(config)
    if args.init_checkpoint is not None:
        initial_model, initial_payload = load_context_checkpoint(args.init_checkpoint)
        if initial_payload["labels"] != top_labels:
            raise ValueError("--init-checkpoint label shortlist does not match this dataset")
        model.load_state_dict(initial_model.state_dict())
        print(f"initialized from {args.init_checkpoint}", flush=True)
    print(f"parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_bags) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs), eta_min=args.lr * 0.05
    )
    rng = random.Random(args.seed)
    history: list[dict[str, Any]] = []
    best_key: tuple[float, float] | None = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_bags)))
        rng.shuffle(order)
        epoch_started = time.time()
        total_loss = 0.0
        total_seen = 0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            batch_indices, offsets = collate_bags(train_bags, indices)
            targets = torch.tensor([train_label_ids[index] for index in indices], dtype=torch.long)
            keep = targets >= 0
            if not bool(keep.any()):
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_indices, offsets)[keep]
            loss = F.cross_entropy(logits, targets[keep], label_smoothing=args.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * int(keep.sum().item())
            total_seen += int(keep.sum().item())
            if args.log_every and ((start // args.batch_size) + 1) % args.log_every == 0:
                print(f"epoch {epoch} step {start + len(indices)}/{len(order)} "
                      f"loss {total_loss/max(1,total_seen):.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} elapsed {time.time()-started:.0f}s",
                      flush=True)
        predictions, confidences = predict_context_with_confidence(model, top_labels, val_bags)
        metrics = name_metrics([{"label": label} for label in val_labels], predictions)
        accepted_030 = [i for i, c in enumerate(confidences) if c >= 0.3]
        conf30_rate = len(accepted_030) / max(1, len(confidences))
        conf30_exact = (
            sum(1 for i in accepted_030 if predictions[i] == val_labels[i]) / max(1, len(accepted_030))
        )
        entry = {
            "epoch": epoch, "train_loss": total_loss / max(1, total_seen),
            "val_exact": metrics["exact_accuracy"],
            "val_exact_informative": metrics["informative_exact_accuracy"],
            "val_renamed_rate": metrics["renamed_rate"],
            "val_conf30_rate": conf30_rate,
            "val_conf30_exact": conf30_exact,
            "seconds": round(time.time() - started, 1),
            "epoch_seconds": round(time.time() - epoch_started, 1),
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(entry)
        print("EPOCH", json.dumps(entry), flush=True)
        with (out_dir / "train_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        checkpoint = checkpoint_payload_context(model, top_labels, meta, extra={
            "epoch": epoch, "history": history, "train_args": vars(args),
            "val_metrics": metrics, "train_label_coverage": coverage,
        })
        torch.save(checkpoint, out_dir / "last.pt")
        key = (metrics["exact_accuracy"], -entry["train_loss"])
        if best_key is None or key > best_key:
            best_key = key
            torch.save(checkpoint, out_dir / "best.pt")
            print(f"saved best.pt exact={metrics['exact_accuracy']:.4f}", flush=True)
    summary = {
        "model": "advent-context-bag-v0", "parameters": sum(p.numel() for p in model.parameters()),
        "config": config.__dict__, "history": history, "seconds": round(time.time() - started, 1),
        "train_label_coverage": coverage, "best_val_exact": max(e["val_exact"] for e in history),
        "best_val_exact_informative": max(e["val_exact_informative"] for e in history),
        "train_fraction": args.train_fraction, "train_targets": len(train_bags),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset-v0"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/models/context-bag-v0"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buckets", type=int, default=65536)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--num-labels", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--feature-version", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=0,
                        help="optional hidden MLP width after pooled context bag(s)")
    parser.add_argument("--exclude-machine-labels", action="store_true", default=False,
                        help="exclude machine-generated placeholder names (v0, arg1, ...) from training labels")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="nested deterministic subsample of training windows (learning-curve probes)")
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="initialize weights from an existing context-bag checkpoint")
    parser.add_argument("--target-kinds", default="",
                        help="comma-separated binding kinds to train on: param,loop_key,loop_val")
    args = parser.parse_args(argv)
    summary = train(args)
    print("done", json.dumps({k: summary[k] for k in ("parameters", "best_val_exact",
                                                      "best_val_exact_informative", "seconds")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
