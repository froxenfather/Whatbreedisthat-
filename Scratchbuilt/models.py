"""Backbones with a swappable classification head."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models as tvm

# name -> (constructor, ImageNet weights). Pretrained ImageNet features are what make
# ~100 images per breed enough; ImageNet itself contains 120 dog breeds.
BACKBONES = {
    "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (tvm.resnet34, tvm.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2),
    "convnext_tiny": (tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "convnext_small": (tvm.convnext_small, tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1),
    "efficientnet_v2_s": (tvm.efficientnet_v2_s, tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
}


def _new_head(in_features: int, num_classes: int, dropout: float) -> nn.Module:
    """Final classifier. Small random weights + zero bias so the untrained network predicts
    ~uniformly and the first loss is ~ln(num_classes) (a standard sanity check)."""
    linear = nn.Linear(in_features, num_classes)
    nn.init.normal_(linear.weight, std=0.01)
    nn.init.zeros_(linear.bias)
    return nn.Sequential(nn.Dropout(dropout), linear) if dropout > 0 else linear


def _swap_head(model: nn.Module, name: str, num_classes: int, dropout: float) -> None:
    if name.startswith("convnext"):
        model.classifier[2] = _new_head(model.classifier[2].in_features, num_classes, dropout)
    elif name.startswith("efficientnet"):
        model.classifier[1] = _new_head(model.classifier[1].in_features, num_classes, dropout)
    elif name.startswith("resnet"):
        model.fc = _new_head(model.fc.in_features, num_classes, dropout)
    else:
        raise ValueError(name)


def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.0) -> nn.Module:
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONES)}")
    ctor, weights = BACKBONES[name]
    model = ctor(weights=weights if pretrained else None)
    _swap_head(model, name, num_classes, dropout)
    return model


def split_parameters(model: nn.Module, name: str):
    """Return (backbone_params, head_params)."""
    if name.startswith("convnext"):
        head = model.classifier[2]
    elif name.startswith("efficientnet"):
        head = model.classifier[1]
    else:
        head = model.fc
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return backbone, list(head.parameters())
