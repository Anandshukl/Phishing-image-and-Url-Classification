"""PyTorch Dataset and DataLoader utilities for website screenshot classification."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ScreenshotDataset(Dataset):
    """Dataset reading pre-processed website screenshots from a manifest DataFrame."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
        self.paths = df["local_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.paths[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, self.labels[idx]


def build_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return train (augmented) and eval (deterministic) image transforms.

    Webpage screenshots preserve semantic layout horizontally, so we avoid
    vertical flips and aggressive rotations, using gentle crop/scale jitter,
    mild color jitter, and horizontal flip instead.
    """
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def create_dataloaders(
    manifest_path: Path,
    img_size: int = 224,
    batch_size: int = 16,
    num_workers: int = 0,
) -> Tuple[Dict[str, DataLoader], Dict[str, pd.DataFrame], torch.Tensor]:
    """Build train/val/test DataLoaders and compute inverse-frequency class weights."""
    manifest = pd.read_csv(manifest_path)
    train_tf, eval_tf = build_transforms(img_size=img_size)

    split_dfs: Dict[str, pd.DataFrame] = {}
    loaders: Dict[str, DataLoader] = {}
    for split_name in ("train", "val", "test"):
        sub = manifest[manifest["split"] == split_name].reset_index(drop=True)
        split_dfs[split_name] = sub
        tf = train_tf if split_name == "train" else eval_tf
        ds = ScreenshotDataset(sub, transform=tf)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    # Compute balanced class weights for CrossEntropyLoss: N / (C * count_c)
    train_counts = split_dfs["train"]["label"].value_counts().sort_index()
    total_train = len(split_dfs["train"])
    weights = [total_train / (2.0 * max(1, int(train_counts.get(c, 1)))) for c in (0, 1)]
    class_weights = torch.tensor(weights, dtype=torch.float32)

    return loaders, split_dfs, class_weights
