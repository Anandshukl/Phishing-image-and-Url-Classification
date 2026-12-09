"""Run a fast live evaluation and sample-screenshot demo from saved checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from src.dataset import create_dataloaders
from src.metrics import compute_classification_metrics, file_size_mb
from src.models import build_model
from src.predict import predict_image
from src.train_and_benchmark import run_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved checkpoints and run sample predictions")
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset_manifest.csv"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--num-samples", type=int, default=3, help="Samples per class to demo")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, split_dfs, class_weights = create_dataloaders(args.manifest, img_size=224, batch_size=32)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    print("=== Test Set Evaluation (Saved Checkpoints) ===")
    rows = []
    for model_name in ("scratch_cnn", "mobilenet_v2", "resnet18"):
        ckpt_path = args.ckpt_dir / f"{model_name}_best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = build_model(model_name, num_classes=2, pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        loss, y_true, y_prob = run_epoch(model, loaders["test"], criterion, device, optimizer=None)
        m = compute_classification_metrics(y_true, y_prob)
        rows.append(
            {
                "model": model_name,
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "disk_mb": file_size_mb(ckpt_path),
            }
        )
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))

    best_ckpt = args.ckpt_dir / "mobilenet_v2_best.pt"
    if best_ckpt.exists():
        test_df = split_dfs["test"]
        samples = pd.concat(
            [
                test_df[test_df["label"] == 0].head(args.num_samples),
                test_df[test_df["label"] == 1].head(args.num_samples),
            ]
        )
        print(f"\n=== Sample Screenshot Predictions ({best_ckpt.name}) ===")
        for _, row in samples.iterrows():
            res = predict_image(best_ckpt, Path(row["local_path"]))
            actual = "phishing" if int(row["label"]) == 1 else "legitimate"
            status = "PASS" if res["prediction"] == actual else "MISS"
            print(
                f"[{status}] actual={actual:<10} pred={res['prediction']:<10} "
                f"p_phish={res['phishing_probability']:.4f} "
                f"latency={res['inference_latency_ms']:6.2f} ms | {Path(row['local_path']).name}"
            )


if __name__ == "__main__":
    main()
