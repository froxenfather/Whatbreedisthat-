"""Fine-tune a pretrained backbone on a dog-breed dataset.

Follows the usual recipe: start from a small standard network with ImageNet initialisation,
train the new head first, then fine-tune everything with warmup + cosine decay, watching
training vs validation loss every epoch. This script NEVER touches the test split - run
evaluate.py once, at the very end, for the final number.

Examples
  python train.py --dataset smalldog --smoke                                  # pipeline check
  python train.py --dataset smalldog --backbone resnet18 --run sd_r18         # baseline
  python plot_curves.py sd_r18                                                # look at the curves
  # mixed-breed fine-tune, starting from the pure-breed model:
  python train.py --dataset smalldog --init sd_r18 --head-epochs 0 --epochs 5 --lr 3e-5 \
      --mix-prob 0.5 --keep last --run sd_r18_mix
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from dogdata import AUG_LEVELS, load_dataset, make_loaders
from engine import get_device, load_checkpoint, run_dir, save_checkpoint
from models import BACKBONES, build_model, split_parameters
from trainer import evaluate, set_seed, train_epoch, warmup_cosine


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="smalldog", choices=["smalldog", "stanford", "combined"])
    p.add_argument("--backbone", default="resnet18", choices=sorted(BACKBONES))
    p.add_argument("--run", default=None, help="run name (default: <dataset>_<backbone>)")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64, help="micro-batch size (what sits in VRAM)")
    p.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (effective batch = bs*accum)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--head-epochs", type=int, default=2, help="stage 1: head-only epochs")
    p.add_argument("--epochs", type=int, default=12, help="stage 2: full fine-tune epochs")
    p.add_argument("--lr", type=float, default=3e-4, help="stage 2 backbone LR (find it with lr_search.py)")
    p.add_argument("--head-lr-mult", type=float, default=10.0, help="head LR = lr * this")
    p.add_argument("--head-lr", type=float, default=1e-3, help="stage 1 (head-only) LR")
    p.add_argument("--wd", type=float, default=0.05, help="weight decay (AdamW)")
    p.add_argument("--dropout", type=float, default=0.0, help="dropout before the final linear layer")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--aug", default="medium", choices=AUG_LEVELS, help="augmentation strength (see dogdata.build_transforms)")
    p.add_argument("--no-balanced", action="store_true", help="plain shuffling instead of class-balanced sampling")
    p.add_argument("--use-bbox", action="store_true", help="crop to bounding boxes (datasets that have them)")
    p.add_argument("--mix-prob", type=float, default=0.0, help="chance a batch is MixUp/CutMix-ed")
    p.add_argument("--mix-alpha", type=float, default=1.0, help="Beta(a,a) for the mix ratio; 1.0 = uniform")
    p.add_argument("--patience", type=int, default=0, help="early stop after this many epochs without valid improvement (0 = off)")
    p.add_argument("--init", default=None, help="start from this run's best.pt (same dataset/classes)")
    p.add_argument("--keep", default="best", choices=["best", "last"],
                   help="which epoch to keep. Use 'last' for mix runs (valid acc on pure images favours weak mixing)")
    p.add_argument("--max-batches", type=int, default=0, help="cap micro-batches per epoch (smoke tests)")
    p.add_argument("--smoke", action="store_true", help="tiny run to check everything works")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.smoke:
        args.max_batches, args.epochs, args.head_epochs, args.workers = 20, 1, 1, 4
        args.run = args.run or "smoke"
    args.run = args.run or f"{args.dataset}_{args.backbone}"
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out = run_dir(args.run)
    out.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args.dataset)
    print(data.summary(), "| device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    loaders = make_loaders(data, args.size, args.batch_size, args.workers, not args.no_balanced, args.use_bbox, args.aug)
    valid_loader = loaders["valid"]  # the test loader is deliberately never used here

    if args.init:
        model, meta = load_checkpoint(args.init, device)
        assert meta["classes"] == data.classes, "init checkpoint was trained on different classes"
        args.backbone, args.size, args.dropout = meta["backbone"], meta["size"], meta.get("dropout", 0.0)
        print(f"initialised from run {args.init!r} (valid top1 {meta.get('valid_top1', float('nan')):.4f})")
    else:
        model = build_model(args.backbone, data.num_classes, dropout=args.dropout).to(device)
    model = model.to(memory_format=torch.channels_last)
    backbone_params, head_params = split_parameters(model, args.backbone)

    micro_per_epoch = len(loaders["train"]) if not args.max_batches else min(len(loaders["train"]), args.max_batches)
    steps_per_epoch = max(1, micro_per_epoch // args.accum)
    history: list[dict] = []
    state = {"best_top1": -1.0, "best_loss": float("inf"), "epoch": 0, "stale": 0}

    def run_stage(name: str, epochs: int, groups: list[dict], warmup_epochs: float, schedule: bool) -> bool:
        """Returns True if early stopping ended the stage."""
        if epochs <= 0:
            return False
        opt = torch.optim.AdamW(groups, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, warmup_cosine(epochs * steps_per_epoch, int(warmup_epochs * steps_per_epoch), floor=0.01 if schedule else 1.0))
        for _ in range(epochs):
            t0 = time.time()
            tr = train_epoch(model, loaders["train"], opt, sched, device, data.num_classes,
                             label_smoothing=args.label_smoothing, mix_prob=args.mix_prob, mix_alpha=args.mix_alpha,
                             accum=args.accum, max_steps=steps_per_epoch)
            val = evaluate(model, valid_loader, device, args.max_batches or None)
            state["epoch"] += 1
            rec = {"epoch": state["epoch"], "stage": name, "train_loss": tr["loss"], "train_ce": tr["ce"],
                   "valid_loss": val["loss"], "valid_top1": val["top1"], "valid_top5": val.get("top5"),
                   "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[{name:>4}] epoch {rec['epoch']:>2} | train ce {tr['ce']:.4f} (obj {tr['loss']:.4f}) | "
                  f"valid loss {val['loss']:.4f} top1 {val['top1']:.4f} top5 {val.get('top5', float('nan')):.4f} | "
                  f"lr {rec['lr']:.1e} | {rec['seconds']}s", flush=True)
            improved = val["top1"] > state["best_top1"] or (val["top1"] == state["best_top1"] and val["loss"] < state["best_loss"])
            if improved:
                state.update(best_top1=val["top1"], best_loss=val["loss"], stale=0)
            else:
                state["stale"] += 1
            if (args.keep == "best" and improved) or args.keep == "last":
                save_checkpoint(out / "best.pt", model, {
                    "backbone": args.backbone, "classes": data.classes, "size": args.size, "dataset": data.name,
                    "dropout": args.dropout, "valid_top1": val["top1"], "epoch": state["epoch"], "temperature": 1.0,
                    "args": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                             for k, v in vars(args).items()}})
            if name == "full" and args.patience and state["stale"] >= args.patience:
                print(f"early stopping: no valid improvement for {args.patience} epochs")
                return True
        return False

    # Stage 1: head only (backbone frozen), constant LR
    if args.head_epochs > 0 and not args.init:
        for p_ in backbone_params:
            p_.requires_grad_(False)
        run_stage("head", args.head_epochs, [{"params": head_params, "lr": args.head_lr}], warmup_epochs=0.2, schedule=False)
        for p_ in backbone_params:
            p_.requires_grad_(True)

    # Stage 2: everything, small backbone LR, warmup + cosine
    run_stage("full", args.epochs,
              [{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.lr * args.head_lr_mult}],
              warmup_epochs=1.0 if not args.smoke else 0.2, schedule=True)

    (out / "metrics.json").write_text(json.dumps({"args": vars(args), "num_classes": data.num_classes,
                                                  "history": history, "best_valid_top1": state["best_top1"]},
                                                 indent=2, default=str))
    print(f"\nbest valid top1 {state['best_top1']:.4f}  (kept: {args.keep})  ->  {out}")
    print("test split untouched. When tuning is finished, run once:  python evaluate.py --run", args.run)


if __name__ == "__main__":
    main()
