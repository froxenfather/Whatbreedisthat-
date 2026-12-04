"""Evaluate trained runs: pure-breed accuracy and a synthetic mixed-breed test.

  python evaluate.py --run sd_cnxt_t
  python evaluate.py --run sd_cnxt_t sd_cnxt_t_mix2 --mixes 1000
  python evaluate.py --run st_cnxt_t_ft --split test --no-copies   # without photos that copy a training photo

Synthetic mixes: two test photos of DIFFERENT breeds are blended (MixUp = pixel blend, CutMix =
pasted patch) at a known ratio. A good "mix-aware" model should put both breeds in its top 2 and
estimate the ratio. This is only a proxy - a real mixed-breed dog is one animal with blended
features, not two photos - but it is the only ground truth available without DNA-tested photos.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

import torch
from torch.utils.data import DataLoader, Dataset

from copies import has_copy
from dogdata import DogDataset, build_transforms, load_dataset
from engine import accuracy_from_logits, autocast, collect_logits, get_device, load_checkpoint, run_dir
from mixup import blend


def pure_eval(model, meta, data, device, workers, batch_size, use_bbox, split="valid") -> dict:
    ds = DogDataset(data.splits[split], build_transforms(meta["size"], False), use_bbox=use_bbox)
    logits, labels = collect_logits(model, DataLoader(ds, batch_size, num_workers=workers), device)
    res = accuracy_from_logits(logits, labels)
    preds = logits.argmax(1)
    classes = data.classes
    per_class = {}
    for c, name in enumerate(classes):
        m = labels == c
        per_class[name] = (preds[m] == c).float().mean().item() if m.any() else float("nan")
    confusions = Counter(
        (classes[t], classes[p]) for t, p in zip(labels.tolist(), preds.tolist()) if t != p
    ).most_common(12)
    res["groups"] = {}  # e.g. the combined set: Stanford breeds and added breeds, scored separately
    for group, ids in data.info.get("groups", {}).items():
        m = torch.isin(labels, torch.tensor(ids))
        if m.any():
            res["groups"][group] = {"top1": (preds[m] == labels[m]).float().mean().item(), "n": int(m.sum())}
    res["worst_breeds"] = sorted((kv for kv in per_class.items() if kv[1] == kv[1]), key=lambda kv: kv[1])[:10]
    res["top_confusions"] = [{"true": t, "predicted": p, "count": n} for (t, p), n in confusions]
    res["n"] = len(labels)
    res["split"] = split
    return res


class PairDataset(Dataset):
    def __init__(self, ds: DogDataset, pairs):
        self.ds, self.pairs = ds, pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b = self.pairs[i]
        (xa, la), (xb, lb) = self.ds[a], self.ds[b]
        return xa, xb, la, lb


@torch.no_grad()
def mix_eval(model, meta, data, device, n_pairs, workers, batch_size, seed=0, use_bbox=False, split="valid") -> dict:
    test = data.splits[split]
    rng = random.Random(seed)
    pairs = []
    while len(pairs) < n_pairs:
        a, b = rng.sample(range(len(test)), 2)
        if test[a].label != test[b].label:
            pairs.append((a, b))
    ds = DogDataset(test, build_transforms(meta["size"], False), use_bbox=use_bbox)
    loader = DataLoader(PairDataset(ds, pairs), batch_size, num_workers=workers)
    temperature = meta.get("temperature", 1.0)

    lams, kinds = (0.5, 0.65, 0.8), ("mixup", "cutmix")
    acc = {(k, l): {"n": 0, "top1_in_pair": 0, "both_in_top2": 0, "dominant_first": 0, "dom_n": 0,
                    "err_sum": 0.0, "err_n": 0} for k in kinds for l in lams}
    torch.manual_seed(seed)
    for xa, xb, la, lb in loader:
        xa, xb, la, lb = (t.to(device) for t in (xa, xb, la, lb))
        for kind in kinds:
            for lam in lams:
                x, eff = blend(xa, xb, lam, kind)  # eff = realised weight of image A
                with autocast(device):
                    logits = model(x.contiguous(memory_format=torch.channels_last)).float()
                probs = torch.softmax(logits / temperature, dim=1)
                top2 = probs.topk(2, dim=1).indices
                s = acc[(kind, lam)]
                n = xa.size(0)
                s["n"] += n
                s["top1_in_pair"] += ((top2[:, 0] == la) | (top2[:, 0] == lb)).sum().item()
                match = ((top2[:, 0] == la) & (top2[:, 1] == lb)) | ((top2[:, 0] == lb) & (top2[:, 1] == la))
                s["both_in_top2"] += match.sum().item()
                if abs(eff - 0.5) > 0.05:  # a clear majority breed exists
                    dominant = la if eff > 0.5 else lb
                    s["dominant_first"] += (top2[:, 0] == dominant).sum().item()
                    s["dom_n"] += n
                if match.any():
                    pa = probs.gather(1, la[:, None])[:, 0]
                    pb = probs.gather(1, lb[:, None])[:, 0]
                    est = pa / (pa + pb + 1e-9)
                    s["err_sum"] += (est - eff).abs()[match].sum().item()
                    s["err_n"] += match.sum().item()

    table = []
    for (kind, lam), s in acc.items():
        table.append({
            "kind": kind, "ratio_A": lam, "n": s["n"],
            "top1_in_pair": s["top1_in_pair"] / s["n"],
            "both_breeds_in_top2": s["both_in_top2"] / s["n"],
            "dominant_breed_first": (s["dominant_first"] / s["dom_n"]) if s["dom_n"] else None,
            "ratio_mae_when_found": (s["err_sum"] / s["err_n"]) if s["err_n"] else None,
        })
    return {"pairs": n_pairs, "rows": table}


def fmt(v):
    return "   -  " if v is None else f"{v * 100:5.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"],
                    help="'valid' while tuning (default). 'test' is the final, once-only number - do not tune on it")
    ap.add_argument("--mixes", type=int, default=0, help="number of synthetic mixed-breed pairs (0 = skip)")
    ap.add_argument("--bbox", default="off", choices=["off", "on", "both"], help="crop test images to bboxes")
    ap.add_argument("--no-copies", action="store_true",
                    help="score only photos with no resized or cropped copy in the training split (copies.py)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = get_device()
    if args.split == "test":
        print("*** TEST SPLIT: this is the final number. Do not change the model based on it. ***")
    datasets = {}  # loaded once per dataset, shared by the runs trained on it
    for run in args.run:
        model, meta = load_checkpoint(run, device)
        model = model.to(memory_format=torch.channels_last)
        if meta["dataset"] not in datasets:
            data = datasets[meta["dataset"]] = load_dataset(meta["dataset"])
            if args.no_copies:
                held = data.splits[args.split]
                data.splits[args.split] = [s for s, copy in zip(held, has_copy(held, data.splits["train"])) if not copy]
                print(f"{data.name}: {len(held) - len(data.splits[args.split])} of {len(held)} {args.split} photos "
                      "have a copy in the training split and are left out")
        data = datasets[meta["dataset"]]
        report = {"run": run, "dataset": meta["dataset"], "backbone": meta["backbone"], "no_copies": args.no_copies}
        print(f"\n=== {run}  ({meta['backbone']}, {meta['dataset']}, {data.num_classes} breeds) ===")
        for use_bbox in {"off": [False], "on": [True], "both": [False, True]}[args.bbox]:
            r = pure_eval(model, meta, data, device, args.workers, args.batch_size, use_bbox, args.split)
            tag = "bbox-crops" if use_bbox else "full photos"
            print(f"pure-breed {args.split} ({tag}, n={r['n']}): top1 {r['top1'] * 100:.2f}%  top5 {r.get('top5', 0) * 100:.2f}%")
            for group, g in r["groups"].items():
                print(f"  {group}: top1 {g['top1'] * 100:.2f}% (n={g['n']})")
            print("  weakest breeds:", ", ".join(f"{n} {a * 100:.0f}%" for n, a in r["worst_breeds"][:6]))
            print("  top confusions:", "; ".join(f"{c['true']}->{c['predicted']} x{c['count']}" for c in r["top_confusions"][:6]))
            report["pure_bbox" if use_bbox else "pure"] = r
        if args.mixes:
            m = mix_eval(model, meta, data, device, args.mixes, args.workers, args.batch_size, split=args.split)
            report["mixes"] = m
            print(f"synthetic mixes ({m['pairs']} pairs of different breeds):")
            print("  kind    ratioA  top1-in-pair  both-in-top2  dominant-first  ratio-MAE")
            for row in m["rows"]:
                print(f"  {row['kind']:<7} {row['ratio_A']:>5}   {fmt(row['top1_in_pair']):>10}   "
                      f"{fmt(row['both_breeds_in_top2']):>10}   {fmt(row['dominant_breed_first']):>12}   "
                      f"{row['ratio_mae_when_found'] if row['ratio_mae_when_found'] is None else round(row['ratio_mae_when_found'], 3)}")
        out_file = run_dir(run) / f"eval_{args.split}{'_nocopies' if args.no_copies else ''}.json"
        out_file.write_text(json.dumps(report, indent=2))
        print("saved ->", out_file)


if __name__ == "__main__":
    main()
