"""Single-command runner for the Phishing Website Screenshot Classification project."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.webapp import serve

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "dataset_manifest.csv"
SUMMARY_PATH = ROOT / "outputs" / "results" / "benchmark_summary.csv"
CHECKPOINTS = [
    ROOT / "outputs" / "checkpoints" / f"{name}_best.pt"
    for name in ("scratch_cnn", "mobilenet_v2", "resnet18")
]


def run_step(title: str, args: list[str]) -> None:
    """Execute a python module command and stream output."""
    print(f"\n>>> {title}")
    cmd = [sys.executable, "-u", *args]
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Phishing Screenshot Classification project in one command"
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Re-prepare dataset and re-train all models from scratch",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Re-train all models and regenerate benchmark plots",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run terminal-only evaluation & demo instead of launching the Web UI",
    )
    parser.add_argument("--port", type=int, default=8000, help="Web UI port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--epochs", type=int, default=6, help="Epochs per model if training")
    parser.add_argument("--freeze-epochs", type=int, default=2, help="Frozen head warmup epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument(
        "--predict",
        type=Path,
        default=None,
        help="Optional screenshot path to classify using MobileNetV2",
    )
    args = parser.parse_args()

    if args.predict is not None:
        run_step(
            f"Predicting on {args.predict}",
            [
                "-m",
                "src.predict",
                str(args.predict),
                "--checkpoint",
                "outputs/checkpoints/mobilenet_v2_best.pt",
            ],
        )
        return

    if args.fresh or not MANIFEST_PATH.exists():
        run_step(
            "Step 1/3: Downloading and preparing balanced screenshot dataset",
            ["-m", "src.prepare_data", "--max-legitimate", "450", "--workers", "8"],
        )
    else:
        print(f"[OK] Dataset ready: {MANIFEST_PATH}")

    need_train = args.fresh or args.retrain or not all(p.exists() for p in CHECKPOINTS) or not SUMMARY_PATH.exists()
    if need_train:
        run_step(
            "Step 2/3: Training & benchmarking ScratchCNN, MobileNetV2, and ResNet-18",
            [
                "-m",
                "src.train_and_benchmark",
                "--epochs",
                str(args.epochs),
                "--freeze-epochs",
                str(args.freeze_epochs),
                "--batch-size",
                str(args.batch_size),
            ],
        )
    else:
        print("[OK] Trained checkpoints ready.")

    if not args.cli:
        print("\n>>> Launching PhishVision Interactive Web UI...")
        serve(host="127.0.0.1", port=args.port, open_browser=not args.no_browser)
        return

    run_step("Step 3/3: Running live test evaluation & sample predictions", ["-m", "src.demo"])

    if SUMMARY_PATH.exists():
        print("\n=== Full Benchmark Summary (outputs/results/benchmark_summary.csv) ===")
        df = pd.read_csv(SUMMARY_PATH)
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
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
