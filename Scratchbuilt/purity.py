"""How often does the app's 'pure-bred' verdict fire? (validation split)

  python purity.py --run sd_cnxt_t sd_cnxt_t_mix2

The app calls a photo "pure-bred" when the top breed probability is >= a threshold T. For each T this shows
  pure called pure : share of REAL pure-bred validation photos with top probability >= T  (want high)
  mixes called mix : share of SYNTHETIC mixes with top probability < T                   (want high)
The first column is real data; the second is only a proxy (synthetic blends of two photos).
"""
from __future__ import annotations

import argparse
import random

import torch
from torch.utils.data import DataLoader

from dogdata import DogDataset, build_transforms, load_dataset
from engine import autocast, collect_logits, get_device, load_checkpoint
from evaluate import PairDataset
from mixup import blend

THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--mixes", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    device = get_device()

    for run in args.run:
        model, meta = load_checkpoint(run, device)
        model = model.to(memory_format=torch.channels_last)
        data = load_dataset(meta["dataset"])
        tf = build_transforms(meta["size"], False)
        temp = meta.get("temperature", 1.0)

        ds = DogDataset(data.splits["valid"], tf)
        logits, _ = collect_logits(model, DataLoader(ds, args.batch_size, num_workers=args.workers), device)
        pure_conf = torch.softmax(logits / temp, 1).max(1).values

        rng = random.Random(0)
        valid = data.splits["valid"]
        pairs = []
        while len(pairs) < args.mixes:
            a, b = rng.sample(range(len(valid)), 2)
            if valid[a].label != valid[b].label:
                pairs.append((a, b))
        torch.manual_seed(0)
        mix_conf = {("mixup", 0.5): [], ("cutmix", 0.65): []}
        for xa, xb, _, _ in DataLoader(PairDataset(ds, pairs), args.batch_size, num_workers=args.workers):
            xa, xb = xa.to(device), xb.to(device)
            for (kind, lam), store in mix_conf.items():
                x, _ = blend(xa, xb, lam, kind)
                with autocast(device):
                    out = model(x.contiguous(memory_format=torch.channels_last)).float()
                store.append(torch.softmax(out / temp, 1).max(1).values.cpu())
        mix_conf = {k: torch.cat(v) for k, v in mix_conf.items()}

        print(f"\n=== {run} ({meta['dataset']}) - median top-prob: pure photos {pure_conf.median():.2f}, "
              f"pixel-blend 50/50 {mix_conf[('mixup', 0.5)].median():.2f}, patch 65/35 {mix_conf[('cutmix', 0.65)].median():.2f}")
        print("  threshold   pure called pure   mixup-50/50 called mix   cutmix-65/35 called mix")
        for t in THRESHOLDS:
            print(f"  {t:>8.2f}   {(pure_conf >= t).float().mean() * 100:>13.1f}%   "
                  f"{(mix_conf[('mixup', 0.5)] < t).float().mean() * 100:>20.1f}%   "
                  f"{(mix_conf[('cutmix', 0.65)] < t).float().mean() * 100:>21.1f}%")


if __name__ == "__main__":
    main()
