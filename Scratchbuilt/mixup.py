"""MixUp / CutMix with soft targets.

Used for two things:
  * training the model to output a *distribution* over breeds for blended images
    (the "mixed-breed" proxy - there are no labelled mixed-breed photos), and
  * building synthetic mixes with a known ground-truth ratio for evaluation.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def smooth_onehot(y: torch.Tensor, num_classes: int, eps: float = 0.0) -> torch.Tensor:
    t = torch.full((y.size(0), num_classes), eps / num_classes, device=y.device)
    t.scatter_(1, y[:, None], 1.0 - eps + eps / num_classes)
    return t


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    return -(soft_targets * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()


def blend(x_a: torch.Tensor, x_b: torch.Tensor, lam: float, kind: str) -> tuple[torch.Tensor, float]:
    """Combine two image batches. Returns (images, effective lam of x_a).

    kind='mixup'  : pixel-wise lam*a + (1-lam)*b
    kind='cutmix' : paste a rectangle of b into a; lam becomes the kept-area fraction
    """
    if kind == "mixup":
        return lam * x_a + (1.0 - lam) * x_b, lam
    if kind == "cutmix":
        _, _, h, w = x_a.shape
        cut = math.sqrt(1.0 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = int(torch.randint(h, (1,))), int(torch.randint(w, (1,)))
        y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        out = x_a.clone()
        out[:, :, y0:y1, x0:x1] = x_b[:, :, y0:y1, x0:x1]
        return out, 1.0 - (y1 - y0) * (x1 - x0) / (h * w)
    raise ValueError(kind)


def mix_batch(
    x: torch.Tensor,
    soft_targets: torch.Tensor,
    alpha: float = 1.0,
    kind: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix a batch with a shuffled copy of itself. kind=None picks mixup/cutmix at random."""
    kind = kind or ("mixup" if torch.rand(()) < 0.5 else "cutmix")
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    perm = torch.randperm(x.size(0), device=x.device)
    mixed, lam = blend(x, x[perm], lam, kind)
    return mixed, lam * soft_targets + (1.0 - lam) * soft_targets[perm]
