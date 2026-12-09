"""End-to-end training, evaluation, and efficiency benchmarking script."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import create_dataloaders
from src.metrics import (
    benchmark_inference_latency,
    compute_classification_metrics,
    file_size_mb,
    plot_confusion_matrices,
    plot_efficiency_tradeoffs,
    plot_roc_and_pr_curves,
    plot_training_curves,
)
from src.models import (
    build_model,
    get_parameter_groups,
    model_size_stats,
    set_backbone_trainable,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run one training or evaluation epoch and return (loss, y_true, y_prob)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            probs = torch.softmax(logits, dim=1)[:, 1]
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_targets.append(labels.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    return avg_loss, np.concatenate(all_targets), np.concatenate(all_probs)


def train_one_model(
    model_name: str,
    loaders: Dict[str, DataLoader],
    class_weights: torch.Tensor,
    device: torch.device,
    total_epochs: int,
    freeze_epochs: int,
    img_size: int,
    ckpt_dir: Path,
    latency_runs: int,
) -> Tuple[dict, pd.DataFrame, Dict[str, np.ndarray]]:
    """Train, select best checkpoint on val F1, and benchmark on test set."""
    print(f"\n{'=' * 70}")
    print(f"Training & Benchmarking: {model_name}")
    print(f"{'=' * 70}")

    is_transfer = model_name.lower() != "scratch_cnn"
    model = build_model(model_name, num_classes=2, pretrained=is_transfer).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_state = copy.deepcopy(model.state_dict())
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    history_rows = []
    train_start = time.perf_counter()

    if is_transfer and freeze_epochs > 0:
        warmup_epochs = min(freeze_epochs, total_epochs)
        set_backbone_trainable(model, model_name, trainable=False)
        optimizer = torch.optim.AdamW(
            get_parameter_groups(model, model_name, backbone_lr=0.0, head_lr=1e-3),
            weight_decay=1e-4,
        )
        scheduler = None
    else:
        warmup_epochs = 0
        set_backbone_trainable(model, model_name, trainable=True)
        lr = 1e-3 if not is_transfer else 3e-4
        optimizer = torch.optim.AdamW(
            get_parameter_groups(model, model_name, backbone_lr=1e-4, head_lr=lr),
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    for epoch in range(1, total_epochs + 1):
        # Transition from frozen head warmup to full fine-tuning
        if is_transfer and warmup_epochs > 0 and epoch == warmup_epochs + 1:
            set_backbone_trainable(model, model_name, trainable=True)
            remaining = max(1, total_epochs - warmup_epochs)
            optimizer = torch.optim.AdamW(
                get_parameter_groups(model, model_name, backbone_lr=1e-4, head_lr=5e-4),
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)
            print(f"  [Phase 2] Unfroze backbone for fine-tuning (epochs {epoch}-{total_epochs})")

        ep_t0 = time.perf_counter()
        train_loss, train_y, train_p = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_y, val_p = run_epoch(model, loaders["val"], criterion, device, optimizer=None)
        if scheduler is not None:
            scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        train_metrics = compute_classification_metrics(train_y, train_p)
        val_metrics = compute_classification_metrics(val_y, val_p)

        history_rows.append(
            {
                "model": model_name,
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_acc": train_metrics["accuracy"],
                "val_acc": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
                "epoch_sec": round(ep_sec, 2),
            }
        )

        print(
            f"  Epoch {epoch:02d}/{total_epochs:02d} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} | "
            f"{ep_sec:.1f}s"
        )

        if (val_metrics["f1"] > best_val_f1) or (
            val_metrics["f1"] == best_val_f1 and val_loss < best_val_loss
        ):
            best_val_f1 = val_metrics["f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    total_train_sec = time.perf_counter() - train_start

    # Restore best weights & save checkpoint
    model.load_state_dict(best_state)
    ckpt_path = ckpt_dir / f"{model_name}_best.pt"
    torch.save(
        {
            "model_name": model_name,
            "img_size": img_size,
            "class_names": ["legitimate", "phishing"],
            "best_epoch": best_epoch,
            "model_state_dict": best_state,
        },
        ckpt_path,
    )

    # Unfreeze all params temporarily just to report total_params consistently alongside trainable_params
    set_backbone_trainable(model, model_name, trainable=True)
    size_stats = model_size_stats(model)
    disk_mb = file_size_mb(ckpt_path)

    # Evaluate on held-out test set
    test_loss, test_y, test_p = run_epoch(model, loaders["test"], criterion, device, optimizer=None)
    test_metrics = compute_classification_metrics(test_y, test_p)

    # Measure single-image inference latency
    latency_stats = benchmark_inference_latency(
        model,
        device=device,
        img_size=img_size,
        warmup_runs=15,
        measure_runs=latency_runs,
    )

    summary = {
        "model": model_name,
        "paradigm": "Transfer Learning" if is_transfer else "From Scratch",
        "best_epoch": best_epoch,
        "epochs_run": total_epochs,
        "train_time_sec": round(total_train_sec, 2),
        "sec_per_epoch": round(total_train_sec / total_epochs, 2),
        "test_loss": round(test_loss, 4),
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "f1_macro": test_metrics["f1_macro"],
        "roc_auc": test_metrics["roc_auc"],
        "pr_auc": test_metrics["pr_auc"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "total_params": size_stats["total_params"],
        "in_memory_mb": size_stats["in_memory_mb"],
        "disk_size_mb": disk_mb,
        **latency_stats,
        "checkpoint_path": str(ckpt_path),
    }

    print(
        f"  -> Best epoch {best_epoch}: Test Acc={summary['accuracy']:.4f}, "
        f"F1={summary['f1']:.4f}, ROC-AUC={summary['roc_auc']}, "
        f"Disk={disk_mb:.2f} MB, Latency={summary['latency_mean_ms']:.2f} ms"
    )

    return summary, pd.DataFrame(history_rows), {"y_true": test_y, "y_prob": test_p}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark phishing screenshot classifiers")
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["scratch_cnn", "mobilenet_v2", "resnet18"],
        choices=["scratch_cnn", "mobilenet_v2", "resnet18"],
    )
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs per model")
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=2,
        help="Head-warmup epochs with frozen backbone for transfer models",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--latency-runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | PyTorch {torch.__version__}")

    ckpt_dir = args.out_dir / "checkpoints"
    results_dir = args.out_dir / "results"
    plots_dir = args.out_dir / "plots"
    for d in (ckpt_dir, results_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    loaders, split_dfs, class_weights = create_dataloaders(
        manifest_path=args.manifest,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=0,
    )
    print(
        f"Loaded splits -> train: {len(split_dfs['train'])}, "
        f"val: {len(split_dfs['val'])}, test: {len(split_dfs['test'])} | "
        f"class_weights: {class_weights.tolist()}"
    )

    summaries = []
    histories: Dict[str, pd.DataFrame] = {}
    test_predictions: Dict[str, Dict[str, np.ndarray]] = {}

    for model_name in args.models:
        summary, hist_df, pred_dict = train_one_model(
            model_name=model_name,
            loaders=loaders,
            class_weights=class_weights,
            device=device,
            total_epochs=args.epochs,
            freeze_epochs=args.freeze_epochs,
            img_size=args.img_size,
            ckpt_dir=ckpt_dir,
            latency_runs=args.latency_runs,
        )
        summaries.append(summary)
        histories[model_name] = hist_df
        test_predictions[model_name] = pred_dict

    summary_df = pd.DataFrame(summaries)
    flat_df = summary_df.drop(columns=["confusion_matrix"])
    flat_df.to_csv(results_dir / "benchmark_summary.csv", index=False)

    all_hist_df = pd.concat(histories.values(), ignore_index=True)
    all_hist_df.to_csv(results_dir / "training_history.csv", index=False)

    with open(results_dir / "benchmark_details.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "img_size": args.img_size,
                "epochs": args.epochs,
                "freeze_epochs": args.freeze_epochs,
                "split_sizes": {k: len(v) for k, v in split_dfs.items()},
                "results": summaries,
            },
            f,
            indent=2,
        )

    plot_training_curves(histories, plots_dir / "training_curves.png")
    plot_roc_and_pr_curves(test_predictions, plots_dir / "roc_pr_curves.png")
    plot_confusion_matrices(test_predictions, plots_dir / "confusion_matrices.png")
    plot_efficiency_tradeoffs(summary_df, plots_dir / "efficiency_tradeoffs.png")

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 70)
    cols = [
        "model",
        "paradigm",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "train_time_sec",
        "disk_size_mb",
        "latency_mean_ms",
    ]
    print(flat_df[cols].to_string(index=False))
    print(f"\nOutputs saved under: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
