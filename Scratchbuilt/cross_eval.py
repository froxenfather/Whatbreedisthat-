"""Cross-dataset check: how does a model trained on ONE dataset do on the OTHER dataset's photos?

  python cross_eval.py --run st_cnxt_t_ft                       # Stanford-trained -> smalldog VALID photos
  python cross_eval.py --run sd_cnxt_t                          # smalldog-trained -> Stanford VALID photos
  python cross_eval.py --run st_cnxt_t_ft --target-splits test  # final report: run once, no tuning after

smalldog is partly made of Stanford photos, resized or cropped, so a photo is scored only if it has no copy
anywhere in the model's own dataset (copies.py). The two datasets still look alike, so treat this as a check
for over-fitting to one dataset, not as a measure of real-world accuracy.

Only breeds present in both datasets are scored (name mapping below). A prediction counts as
correct if it falls in the mapped set (e.g. smalldog 'Corgi' = Stanford 'Pembroke' or 'Cardigan').
Reported twice:
  unrestricted : argmax over ALL of the model's breeds
  restricted   : argmax over only the breeds that exist in both datasets (an easier setting)
Same discipline as everywhere else: score the other dataset's VALID split while choosing between
models, and its TEST split once for the final report.
"""
from __future__ import annotations

import argparse
import collections

import torch
from torch.utils.data import DataLoader

from copies import has_copy
from dogdata import DogDataset, build_transforms, load_dataset
from engine import autocast, get_device, load_checkpoint

# smalldog breed -> Stanford breed(s). Breeds with no clear counterpart are deliberately omitted
# (e.g. Dalmation, Bulldog, Pit Bull, Shiba Inu, Coyote; and Greyhound, whose smalldog photos are mostly
# Italian greyhounds).
MAPPING = {
    "Afghan": ["Afghan hound"], "African Wild Dog": ["African hunting dog"], "Airedale": ["Airedale"],
    "Basenji": ["basenji"], "Basset": ["basset"], "Beagle": ["beagle"], "Bermaise": ["Bernese mountain dog"],
    "Blenheim": ["Blenheim spaniel"], "Bloodhound": ["bloodhound"], "Bluetick": ["bluetick"],
    "Border Collie": ["Border collie"], "Borzoi": ["borzoi"], "Boston Terrier": ["Boston bull"],
    "Boxer": ["boxer"], "Bull Mastiff": ["bull mastiff"], "Cairn": ["cairn"], "Chihuahua": ["Chihuahua"],
    "Chow": ["chow"], "Clumber": ["clumber"], "Cocker": ["cocker spaniel"], "Collie": ["collie"],
    "Corgi": ["Pembroke", "Cardigan"], "Dhole": ["dhole"], "Dingo": ["dingo"], "Doberman": ["Doberman"],
    "Elk Hound": ["Norwegian elkhound"], "French Bulldog": ["French bulldog"],
    "German Sheperd": ["German shepherd"], "Golden Retriever": ["golden retriever"],
    "Great Dane": ["Great Dane"], "Great Perenees": ["Great Pyrenees"], "Groenendael": ["groenendael"],
    "Irish Spaniel": ["Irish water spaniel"],
    "Irish Wolfhound": ["Irish wolfhound"], "Japanese Spaniel": ["Japanese spaniel"], "Komondor": ["komondor"],
    "Labrador": ["Labrador retriever"], "Lhasa": ["Lhasa"], "Malinois": ["malinois"], "Maltese": ["Maltese dog"],
    "Mex Hairless": ["Mexican hairless"], "Newfoundland": ["Newfoundland"], "Pekinese": ["Pekinese"],
    "Pomeranian": ["Pomeranian"], "Poodle": ["toy poodle", "miniature poodle", "standard poodle"], "Pug": ["pug"],
    "Rhodesian": ["Rhodesian ridgeback"], "Rottweiler": ["Rottweiler"], "Saint Bernard": ["Saint Bernard"],
    "Schnauzer": ["miniature schnauzer", "giant schnauzer", "standard schnauzer"],
    "Scotch Terrier": ["Scotch terrier"], "Shih-Tzu": ["Shih-Tzu"], "Siberian Husky": ["Siberian husky"],
    "Vizsla": ["vizsla"], "Yorkie": ["Yorkshire terrier"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--target-splits", nargs="+", default=["valid"], choices=["train", "valid", "test"],
                    help="which splits of the OTHER dataset to score. 'valid' while choosing between models; "
                         "'test' once, for the final report")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = get_device()
    model, meta = load_checkpoint(args.run, device)
    model = model.to(memory_format=torch.channels_last)
    src_name = meta["dataset"]
    if src_name not in ("smalldog", "stanford"):
        ap.error(f"{args.run} was trained on {src_name!r}: there is no 'other' dataset to score it on")
    tgt_name = "smalldog" if src_name == "stanford" else "stanford"
    src, tgt = load_dataset(src_name), load_dataset(tgt_name)
    sd, st = (src, tgt) if src_name == "smalldog" else (tgt, src)  # smalldog / stanford DogData

    # acceptable[target label] = set of source-model labels that count as correct
    sd_idx = {c: i for i, c in enumerate(sd.classes)}
    st_idx = {c: i for i, c in enumerate(st.classes)}
    missing = [n for k, v in MAPPING.items() for n in [k, *v] if n not in sd_idx and n not in st_idx]
    assert not missing, f"names not found in either dataset: {missing}"
    acceptable: dict[int, set[int]] = collections.defaultdict(set)
    for sd_name, st_names in MAPPING.items():
        if src_name == "stanford":          # target = smalldog
            acceptable[sd_idx[sd_name]] |= {st_idx[n] for n in st_names}
        else:                               # target = stanford
            for n in st_names:
                acceptable[st_idx[n]].add(sd_idx[sd_name])
    allowed_cols = sorted(set().union(*acceptable.values()))

    # target images of overlapping breeds, minus any that also exist (resized, cropped) in the source dataset
    candidates = [s for split_name in args.target_splits for s in tgt.splits[split_name] if s.label in acceptable]
    source = [s for split_samples in src.splits.values() for s in split_samples]
    samples = [s for s, copy in zip(candidates, has_copy(candidates, source)) if not copy]
    print(f"model {args.run!r} ({src_name}-trained, {meta['backbone']}) -> {tgt_name} photos")
    print(f"{len(acceptable)} overlapping breeds, {len(samples)} target images from {tgt_name} "
          f"{'+'.join(args.target_splits)} ({len(candidates) - len(samples)} left out as copies of {src_name} photos)")

    loader = DataLoader(DogDataset(samples, build_transforms(meta["size"], False)), args.batch_size,
                        num_workers=args.workers)
    logits_all, labels_all = [], []
    with torch.no_grad():
        for x, y in loader:
            with autocast(device):
                logits_all.append(model(x.to(device).contiguous(memory_format=torch.channels_last)).float().cpu())
            labels_all.append(y)
    logits, labels = torch.cat(logits_all), torch.cat(labels_all)

    restricted = torch.full_like(logits, float("-inf"))
    restricted[:, allowed_cols] = logits[:, allowed_cols]
    tgt_classes = tgt.classes
    for tag, lg in (("unrestricted", logits), ("restricted  ", restricted)):
        pred = lg.argmax(1).tolist()
        hit = [p in acceptable[t] for p, t in zip(pred, labels.tolist())]
        print(f"{tag}: top-1 {100 * sum(hit) / len(hit):.2f}%  ({sum(hit)}/{len(hit)})")
    # per-breed breakdown (unrestricted)
    per = collections.defaultdict(lambda: [0, 0])
    for p, t in zip(logits.argmax(1).tolist(), labels.tolist()):
        per[tgt_classes[t]][0] += p in acceptable[t]
        per[tgt_classes[t]][1] += 1
    worst = sorted(per.items(), key=lambda kv: kv[1][0] / kv[1][1])[:8]
    print("weakest breeds (unrestricted):", ", ".join(f"{n} {100 * h / c:.0f}% (n={c})" for n, (h, c) in worst))


if __name__ == "__main__":
    main()
