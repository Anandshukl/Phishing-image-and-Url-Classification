"""Model definitions: Scratch CNN baseline and pretrained transfer-learning CNNs."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """Reusable Conv -> BatchNorm -> ReLU -> MaxPool block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ScratchCNN(nn.Module):
    """4-stage CNN trained from random initialization as a from-scratch baseline."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),      # 224 -> 112
            ConvBlock(32, 64),     # 112 -> 56
            ConvBlock(64, 128),    # 56 -> 28
            ConvBlock(128, 256),   # 28 -> 14
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(model_name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Instantiate a model by name ('scratch_cnn', 'mobilenet_v2', 'resnet18')."""
    name = model_name.lower()
    if name == "scratch_cnn":
        return ScratchCNN(num_classes=num_classes)

    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    """Freeze or unfreeze the feature-extractor backbone while keeping classifier head trainable."""
    name = model_name.lower()
    if name == "scratch_cnn":
        for p in model.parameters():
            p.requires_grad = True
        return

    for p in model.parameters():
        p.requires_grad = trainable

    # Always keep the classification head trainable
    head = model.classifier if name == "mobilenet_v2" else model.fc
    for p in head.parameters():
        p.requires_grad = True


def get_parameter_groups(
    model: nn.Module,
    model_name: str,
    backbone_lr: float,
    head_lr: float,
) -> list[dict]:
    """Return differential learning-rate parameter groups for fine-tuning."""
    name = model_name.lower()
    if name == "scratch_cnn":
        return [{"params": model.parameters(), "lr": head_lr}]

    head = model.classifier if name == "mobilenet_v2" else model.fc
    head_ids = {id(p) for p in head.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


def model_size_stats(model: nn.Module) -> Dict[str, float]:
    """Return parameter counts and in-memory weight footprint in MB."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    memory_mb = (param_bytes + buffer_bytes) / (1024.0 * 1024.0)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "in_memory_mb": round(memory_mb, 3),
    }
