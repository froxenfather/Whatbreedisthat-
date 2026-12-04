"""Learning-rate search: short runs, coarse to fine (step 4 of the recipe).

  python lr_search.py --dataset smalldog --backbone resnet18

Every candidate starts from the SAME pretrained weights and sees the SAME batches, trains for
--steps optimizer steps (short warmup, then a constant LR) and is scored on the VALIDATION split
(never test). Phase 1 sweeps a coarse grid (~3x apart); phase 2 refines around the best point.
The winner is the LR to give train.py, which then adds a warmup + cosine schedule.

Short runs favour slightly higher LRs than long runs do, so also try best/2 or best/3 in a full run.
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dogdata import AUG_LEVELS, RUNS_ROOT, load_dataset, make_loaders
from engine import get_device
from models import BACKBONES, build_model, split_parameters
from trainer import evaluate, set_seed, train_epoch, warmup_cosine

COARSE = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]


def run_candidate(lr: float, args, data, loaders, device) -> dict:
    set_seed(args.seed)  # same head init for every candidate
    model = build_model(args.backbone, data.num_classes, dropout=args.dropout).to(device)
    model = model.to(memory_format=torch.channels_last)
    backbone_params, head_params = split_parameters(model, args.backbone)
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": lr}, {"params": head_params, "lr": lr * args.head_lr_mult}],
        weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(args.steps, args.warmup, floor=1.0))
    torch.manual_seed(args.seed)  # same batches / augmentations for every candidate
    tr = train_epoch(model, loaders["train"], opt, sched, device, data.num_classes,
                     label_smoothing=args.label_smoothing, accum=args.accum, max_steps=args.steps)
    if not math.isfinite(tr["loss"]):
        return {"lr": lr, "train_ce": float("inf"), "valid_loss": float("inf"), "valid_top1": 0.0, "diverged": True}
    val = evaluate(model, loaders["valid"], device)
    del model, opt
    return {"lr": lr, "train_ce": tr["ce"], "valid_loss": val["loss"], "valid_top1": val["top1"], "diverged": False}


def show(rec: dict, phase: str) -> None:
    flag = "  DIVERGED" if rec["diverged"] else ""
    print(f"  [{phase}] lr {rec['lr']:.2e} (head {rec['lr'] * 0 + rec['lr'] * ARGS.head_lr_mult:.1e}) | "
          f"train ce {rec['train_ce']:.4f} | valid loss {rec['valid_loss']:.4f} | valid top1 {rec['valid_top1'] * 100:5.1f}%{flag}",
          flush=True)


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="smalldog", choices=["smalldog", "stanford", "combined"])
    ap.add_argument("--backbone", default="resnet18", choices=sorted(BACKBONES))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=150, help="optimizer steps per candidate")
    ap.add_argument("--warmup", type=int, default=10, help="warmup steps")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--aug", default="medium", choices=AUG_LEVELS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=float, nargs="+", default=COARSE, help="coarse backbone LRs")
    ARGS = args = ap.parse_args()

    device = get_device()
    data = load_dataset(args.dataset)
    print(data.summary(), "|", args.backbone, f"| {args.steps} steps/candidate, batch {args.batch_size}x{args.accum}")
    loaders = make_loaders(data, args.size, args.batch_size, args.workers, aug=args.aug)

    results: list[dict] = []
    print("phase 1: coarse grid")
    for lr in args.grid:
        results.append({**run_candidate(lr, args, data, loaders, device), "phase": "coarse"})
        show(results[-1], "coarse")
    best = min((r for r in results if not r["diverged"]), key=lambda r: r["valid_loss"])["lr"]

    print(f"phase 2: fine grid around {best:.1e}")
    for lr in sorted({best / 2, best / 1.4, best * 1.4, best * 2} - {r["lr"] for r in results}):
        results.append({**run_candidate(lr, args, data, loaders, device), "phase": "fine"})
        show(results[-1], "fine ")

    ok = [r for r in results if not r["diverged"]]
    winner = min(ok, key=lambda r: r["valid_loss"])
    print(f"\nbest LR by valid loss: {winner['lr']:.2e}  (valid loss {winner['valid_loss']:.4f}, "
          f"top1 {winner['valid_top1'] * 100:.1f}%)")
    print(f"suggested for train.py: --lr {winner['lr']:.1e}   (also try {winner['lr'] / 2:.1e} for a long run)")

    out = RUNS_ROOT / "lr_search"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_{args.backbone}"
    (out / f"{tag}.json").write_text(json.dumps({"args": vars(args), "results": results, "best_lr": winner["lr"]}, indent=2))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    pts = sorted(results, key=lambda r: r["lr"])
    xs = [r["lr"] for r in pts if not r["diverged"]]
    ax.plot(xs, [r["valid_loss"] for r in pts if not r["diverged"]], "o-", label="valid loss")
    ax.plot(xs, [r["train_ce"] for r in pts if not r["diverged"]], "s--", label="train CE", alpha=0.7)
    ax.axvline(winner["lr"], color="gray", ls=":", label=f"best {winner['lr']:.1e}")
    ax.set_xscale("log")
    ax.set_xlabel("backbone learning rate")
    ax.set_ylabel("loss after short run")
    ax.set_title(f"LR search - {tag}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{tag}.png", dpi=110)
    print("saved ->", out / f"{tag}.png")


if __name__ == "__main__":
    main()
