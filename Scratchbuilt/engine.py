"""Helpers shared by train / evaluate / predict / app: device, checkpoints, batched logits."""
from __future__ import annotations

from pathlib import Path

import torch

from dogdata import RUNS_ROOT
from models import build_model


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device):
    # bf16 on Ampere+ GPUs: no loss scaling needed. No-op on CPU.
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def run_dir(run: str) -> Path:
    return RUNS_ROOT / run


def save_checkpoint(path: Path, model: torch.nn.Module, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({**meta, "state_dict": state}, path)


def load_checkpoint(run_or_path: str | Path, device: torch.device | str = "cpu", name: str = "best.pt"):
    """Load a run name (-> RUNS_ROOT/<run>/best.pt) or an explicit .pt path.

    Returns (model in eval mode on `device`, meta dict with classes/size/backbone/...).
    """
    p = Path(run_or_path)
    if p.suffix != ".pt":
        p = run_dir(str(run_or_path)) / name
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    model = build_model(ckpt["backbone"], len(ckpt["classes"]), pretrained=False, dropout=ckpt.get("dropout", 0.0))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta


@torch.no_grad()
def collect_logits(model, loader, device, max_batches: int | None = None):
    """Run a loader through the model. Returns (logits [N, C] float32 on CPU, labels [N])."""
    model.eval()
    outs, labels = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with autocast(device):
            outs.append(model(x).float().cpu())
        labels.append(y)
    return torch.cat(outs), torch.cat(labels)


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor, ks=(1, 5)) -> dict:
    ks = [k for k in ks if k <= logits.size(1)]
    top = logits.topk(max(ks), dim=1).indices
    hit = top == labels[:, None]
    res = {f"top{k}": hit[:, :k].any(dim=1).float().mean().item() for k in ks}
    res["loss"] = torch.nn.functional.cross_entropy(logits, labels).item()
    return res
