"""Predict whether a website screenshot is legitimate or phishing."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from src.dataset import build_transforms
from src.models import build_model


def predict_image(checkpoint_path: Path, image_path: Path) -> dict:
    """Load a saved checkpoint and classify a single website screenshot."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model_name = ckpt["model_name"]
    img_size = int(ckpt.get("img_size", 224))
    class_names = ckpt.get("class_names", ["legitimate", "phishing"])

    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    _, eval_tf = build_transforms(img_size=img_size)
    with Image.open(image_path) as img:
        tensor = eval_tf(img.convert("RGB")).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(probs[1] >= 0.5)
    return {
        "image": str(image_path),
        "model": model_name,
        "prediction": class_names[pred_idx],
        "phishing_probability": round(probs[1], 4),
        "legitimate_probability": round(probs[0], 4),
        "inference_latency_ms": round(latency_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a website screenshot")
    parser.add_argument("image", type=Path, help="Path to website screenshot (PNG/JPG)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/checkpoints/mobilenet_v2_best.pt"),
        help="Path to model checkpoint",
    )
    args = parser.parse_args()

    result = predict_image(args.checkpoint, args.image)
    print(f"Model                : {result['model']}")
    print(f"Prediction           : {result['prediction'].upper()}")
    print(f"Phishing probability : {result['phishing_probability']:.4f}")
    print(f"Legitimate prob.     : {result['legitimate_probability']:.4f}")
    print(f"Inference latency    : {result['inference_latency_ms']:.2f} ms")


if __name__ == "__main__":
    main()
