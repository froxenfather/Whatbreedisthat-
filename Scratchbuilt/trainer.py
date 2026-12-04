"""Training / evaluation loops shared by train.py, sanity.py and lr_search.py."""
from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from engine import accuracy_from_logits, autocast, collect_logits
from mixup import mix_batch, smooth_onehot, soft_cross_entropy


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine(total_steps: int, warmup_steps: int, floor: float = 0.01):
    """LR multiplier: linear warmup, then cosine decay to `floor`."""

    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(floor, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return f


def train_epoch(
    model,
    loader,
    opt,
    sched,
    device,
    num_classes: int,
    *,
    label_smoothing: float = 0.0,
    mix_prob: float = 0.0,
    mix_alpha: float = 1.0,
    accum: int = 1,
    max_steps: int | None = None,
    grad_clip: float = 1.0,
) -> dict:
    """One pass over `loader` (or `max_steps` optimizer steps). `accum` micro-batches per step.

    Returns the training objective and `ce`: plain hard-label cross-entropy measured on the
    un-mixed batches. `ce` is the number to put next to the validation loss when judging
    over/underfitting, because the objective includes label smoothing and mixing.
    """
    model.train()
    obj_sum = ce_sum = 0.0
    n_obj = n_ce = steps = micro = 0
    opt.zero_grad(set_to_none=True)
    for x, y in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        t = smooth_onehot(y, num_classes, label_smoothing)
        mixed = mix_prob > 0 and random.random() < mix_prob
        if mixed:
            x, t = mix_batch(x, t, alpha=mix_alpha)
        with autocast(device):
            logits = model(x)
        loss = soft_cross_entropy(logits, t)
        (loss / accum).backward()
        obj_sum += loss.item() * x.size(0)
        n_obj += x.size(0)
        if not mixed:
            ce_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
            n_ce += x.size(0)
        micro += 1
        if micro % accum == 0:
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            if sched is not None:
                sched.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
    return {"loss": obj_sum / max(1, n_obj), "ce": ce_sum / n_ce if n_ce else float("nan"), "steps": steps}


def evaluate(model, loader, device, max_batches: int | None = None) -> dict:
    """Plain cross-entropy loss + top-1/top-5 on a loader (valid split while tuning)."""
    logits, labels = collect_logits(model, loader, device, max_batches)
    return accuracy_from_logits(logits, labels)
