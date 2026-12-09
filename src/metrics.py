"""Evaluation metrics, latency/size benchmarking, and comparison visualizations."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute binary classification metrics for phishing (1) vs legitimate (0)."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else float("nan")

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def benchmark_inference_latency(
    model: nn.Module,
    device: torch.device,
    img_size: int = 224,
    warmup_runs: int = 15,
    measure_runs: int = 100,
) -> Dict[str, float]:
    """Measure single-image inference latency (ms) and throughput (img/s)."""
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        latencies_ms: List[float] = []
        for _ in range(measure_runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "latency_mean_ms": round(mean_ms, 2),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "latency_std_ms": round(float(np.std(arr)), 2),
        "throughput_img_per_sec": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def file_size_mb(path: Path) -> float:
    """Return file size in megabytes."""
    return round(path.stat().st_size / (1024.0 * 1024.0), 3)


def plot_training_curves(histories: Dict[str, pd.DataFrame], out_path: Path) -> None:
    """Plot validation accuracy and loss curves across epochs for all models."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for model_name, hist in histories.items():
        axes[0].plot(hist["epoch"], hist["val_loss"], marker="o", linewidth=2, label=model_name)
        axes[1].plot(hist["epoch"], hist["val_f1"], marker="o", linewidth=2, label=model_name)

    axes[0].set_title("Validation Loss by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].set_title("Validation F1-Score by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_roc_and_pr_curves(
    predictions: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Plot ROC and Precision-Recall curves on the test set."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for model_name, pred in predictions.items():
        y_true = pred["y_true"]
        y_prob = pred["y_prob"]
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        axes[1].plot(rec, prec, linewidth=2, label=f"{model_name} (AP={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set_title("Test ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].set_title("Test Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrices(
    predictions: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Plot side-by-side test confusion matrices."""
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.0))
    if n == 1:
        axes = [axes]

    for ax, (model_name, pred) in zip(axes, predictions.items()):
        y_true = pred["y_true"]
        y_pred = (pred["y_prob"] >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Legit (0)", "Phish (1)"],
            yticklabels=["Legit (0)", "Phish (1)"],
            ax=ax,
        )
        ax.set_title(model_name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_efficiency_tradeoffs(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Accuracy/F1, Training Time, Model Disk Size, and Inference Latency."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    models_list = summary_df["model"].tolist()
    palette = sns.color_palette("Set2", n_colors=len(models_list))

    # 1. Classification performance
    x = np.arange(len(models_list))
    w = 0.35
    axes[0, 0].bar(x - w / 2, summary_df["accuracy"], width=w, label="Accuracy", color="#4C72B0")
    axes[0, 0].bar(x + w / 2, summary_df["f1"], width=w, label="F1 (Phishing)", color="#55A868")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(models_list)
    axes[0, 0].set_ylim(0, 1.08)
    axes[0, 0].set_title("Test Classification Performance")
    axes[0, 0].legend()

    # 2. Training time
    axes[0, 1].bar(models_list, summary_df["train_time_sec"], color=palette)
    axes[0, 1].set_title("Total Training Time (seconds)")
    axes[0, 1].set_ylabel("Seconds")

    # 3. Model disk size
    axes[1, 0].bar(models_list, summary_df["disk_size_mb"], color=palette)
    axes[1, 0].set_title("Checkpoint Size on Disk (MB)")
    axes[1, 0].set_ylabel("MB")

    # 4. Single-image inference latency
    axes[1, 1].bar(models_list, summary_df["latency_mean_ms"], color=palette)
    axes[1, 1].set_title("Single-Image Inference Latency (ms)")
    axes[1, 1].set_ylabel("Milliseconds (lower is faster)")

    for ax in axes.ravel():
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=2, fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
