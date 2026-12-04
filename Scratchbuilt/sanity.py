"""Pre-flight checks - run these BEFORE any real training.

  python sanity.py --dataset smalldog --backbone resnet18

  1. Leaks     : no byte-identical image shared between train / valid / test (it would inflate scores).
  2. Augment   : writes a grid of augmented training images so you can eyeball them.
  3. Init loss : an untrained head should score ~ln(num_classes) (uniform guess).
  4. Overfit   : the network must be able to memorise a handful of examples (loss -> ~0, acc 100%).
                 If it can't, there is a bug (labels, LR, loss, data pipeline) - fix it before training.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import math
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dogdata import (AUG_LEVELS, IMAGENET_MEAN, IMAGENET_STD, RUNS_ROOT, DogDataset, balanced_sampler,
                     build_transforms, load_dataset)
from engine import autocast, get_device
from models import BACKBONES, build_model
from trainer import set_seed


def check_leaks(data) -> bool:
    seen: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for split, samples in data.splits.items():
        for s in samples:
            seen[hashlib.md5(s.path.read_bytes()).hexdigest()].append((split, s.path.parent.name))
    dup_groups = {h: v for h, v in seen.items() if len(v) > 1}
    cross = {h: v for h, v in dup_groups.items() if len({sp for sp, _ in v}) > 1}
    total = sum(len(v) for v in seen.values())
    print(f"[1] leaks    : the loader already dropped {data.info.get('dropped')} valid/test images that were exact "
          f"copies of earlier-split images ({data.info.get('label_conflicts', 0)} with conflicting labels)")
    print(f"             re-hashed the cleaned data: {total} images, {len(dup_groups)} duplicate groups remain "
          f"(inside train, harmless); {len(cross)} span more than one split (must be 0)")
    for h, v in list(cross.items())[:5]:
        print("             e.g.", v)
    return not cross


def aug_grid(data, size: int, out_path, aug: str = "medium", n: int = 16, seed: int = 0) -> None:
    rng = random.Random(seed)
    picks = rng.sample(data.splits["train"], n)
    ds = DogDataset(picks, build_transforms(size, train=True, aug=aug))
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    fig, axes = plt.subplots(4, n // 4, figsize=(9, 9))
    for ax, i in zip(axes.flat, range(n)):
        x, y = ds[i]
        ax.imshow((x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(data.classes[y][:22], fontsize=8)
        ax.axis("off")
    fig.suptitle(f"augmented training samples, aug='{aug}' (what the network actually sees)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    # the pixel statistics that "standardise the inputs" is supposed to produce
    xs = torch.stack([ds[i][0] for i in range(n)])
    print(f"[2] augment  : grid -> {out_path}\n"
          f"             standardised input stats: mean {xs.mean().item():+.2f}, std {xs.std().item():.2f} "
          f"(expect roughly 0 and 1)")
    # the class-balanced sampler should give every breed ~equal airtime
    idx = list(balanced_sampler(data.splits["train"], data.num_classes))[:20000]
    counts = collections.Counter(data.splits["train"][i].label for i in idx)
    shares = [counts[c] / len(idx) for c in range(data.num_classes)]
    print(f"             balanced sampler: breed share min {min(shares) * 100:.2f}% / max {max(shares) * 100:.2f}% "
          f"(uniform = {100 / data.num_classes:.2f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="smalldog", choices=["smalldog", "stanford", "combined"])
    ap.add_argument("--backbone", default="resnet18", choices=sorted(BACKBONES))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--aug", default="medium", choices=AUG_LEVELS)
    ap.add_argument("--grid-only", action="store_true", help="only write the augmentation grid")
    ap.add_argument("--n", type=int, default=64, help="examples to overfit")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--skip-leaks", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    data = load_dataset(args.dataset)
    print(data.summary())
    ok = True
    if not (args.skip_leaks or args.grid_only):
        ok &= check_leaks(data)
    aug_grid(data, args.size, RUNS_ROOT / "sanity" / f"aug_grid_{args.dataset}_{args.aug}.png", args.aug)
    if args.grid_only:
        return

    # a small fixed batch: n random training images, NO augmentation
    picks = random.Random(args.seed).sample(data.splits["train"], args.n)
    ds = DogDataset(picks, build_transforms(args.size, train=False))
    x, y = next(iter(DataLoader(ds, batch_size=args.n, shuffle=False)))
    x = x.to(device).contiguous(memory_format=torch.channels_last)
    y = y.to(device)
    print(f"             overfit set: {args.n} images covering {len(set(y.tolist()))} breeds")

    model = build_model(args.backbone, data.num_classes).to(device).to(memory_format=torch.channels_last)
    expect = math.log(data.num_classes)
    model.eval()
    with torch.no_grad(), autocast(device):
        loss0 = F.cross_entropy(model(x).float(), y).item()
    verdict = "ok" if abs(loss0 - expect) < 0.5 else "CHECK THE HEAD INITIALISATION"
    print(f"[3] init loss: {loss0:.3f}  vs ln({data.num_classes}) = {expect:.3f}  -> {verdict}")
    ok &= abs(loss0 - expect) < 0.5

    # overfit: constant LR, no weight decay / dropout / smoothing / augmentation
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    model.train()
    print(f"[4] overfit  : {args.steps} steps on the same {args.n} images")
    loss = acc = None
    for step in range(1, args.steps + 1):
        with autocast(device):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        acc = (logits.argmax(1) == y).float().mean().item()
        if step in (1, 5, 10) or step % 25 == 0 or step == args.steps:
            print(f"             step {step:>4}  loss {loss.item():.4f}  acc {acc * 100:5.1f}%")
    passed = loss.item() < 0.05 and acc == 1.0
    print(f"             -> {'PASS' if passed else 'FAIL: could not memorise a tiny set'}")
    ok &= passed
    print("\nSANITY CHECKS", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
