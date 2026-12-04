"""Dataset "combined": the 120 Stanford breeds plus breeds only smalldog has, 130 breeds in one model.

Only the extra breeds are taken from smalldog. Its photos of shared breeds are largely Stanford photos saved
again at another size (see copies.py), so adding them would mostly repeat training photos and could slip
held-out photos into training. The Stanford splits are unchanged, so scores on them compare directly with the
120-breed models.

Problems found by looking through the smalldog folders, handled here:
  - "Bulldog": most photos are Boston Terriers (many of them Stanford's own Boston Terrier photos), plus a few
    French bulldogs, a German shepherd and others. The files listed in MISLABELLED are left out.
  - Not used at all: "Greyhound" (mostly Italian greyhounds, already a Stanford breed), "American Spaniel"
    (a jumble of several breeds), "Coyote" (not a dog breed), "Cockapoo" and "Labradoodle" (crosses: without
    them such a dog can come out as its parent breeds).
"""
from __future__ import annotations

import json

from copies import SIMILARITY, has_copy
from dogdata import DATA_ROOT, SPLITS, DogData, Sample, load_dataset

# smalldog breed -> its name in the combined model
EXTRA = {
    "American Hairless": "American Hairless", "Bearded Collie": "Bearded Collie", "Bichon Frise": "Bichon Frise",
    "Bull Terrier": "Bull Terrier", "Bulldog": "Bulldog", "Chinese Crested": "Chinese Crested",
    "Dalmation": "Dalmatian", "Pit Bull": "Pit Bull", "Shar_Pei": "Shar Pei", "Shiba Inu": "Shiba Inu",
}
# (smalldog breed, split) -> file names (without .jpg) that show a different breed
MISLABELLED = {
    ("Bulldog", "train"): {"004", "017", "021", "023", "044"} | {f"{i:03d}" for i in range(46, 126)},
    ("Bulldog", "valid"): {"05", "06", "08"},
    ("Bulldog", "test"): {"01", "04", "05", "06", "07", "08", "09", "10"},
}


def _key(s: Sample) -> str:
    return "/".join(s.path.parts[-3:])


def _copies_to_drop(extra: dict[str, list[Sample]], stanford: DogData) -> set[str]:
    """Added photos that copy a Stanford photo, and held-out ones that copy an earlier split. Cached on disk."""
    cache = DATA_ROOT / "combined_copies.json"
    candidates = sorted(_key(s) for samples in extra.values() for s in samples)
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved["threshold"] == SIMILARITY and saved["candidates"] == candidates:
            return set(saved["dropped"])
    print("looking for resized / cropped copies among the added photos (first time only, a few minutes)...", flush=True)
    everything = [s for split in SPLITS for s in extra[split]]
    all_stanford = [s for split in SPLITS for s in stanford.splits[split]]
    dropped = {_key(s) for s, copy in zip(everything, has_copy(everything, all_stanford)) if copy}
    earlier = [s for s in extra["train"] if _key(s) not in dropped]
    for split in ("valid", "test"):
        rest = [s for s in extra[split] if _key(s) not in dropped]
        dropped |= {_key(s) for s, copy in zip(rest, has_copy(rest, earlier)) if copy}
        earlier += [s for s in rest if _key(s) not in dropped]
    cache.write_text(json.dumps({"threshold": SIMILARITY, "candidates": candidates, "dropped": sorted(dropped)}))
    return dropped


def load_combined() -> DogData:
    stanford, smalldog = load_dataset("stanford"), load_dataset("smalldog")
    classes = stanford.classes + sorted(EXTRA.values())
    extra: dict[str, list[Sample]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        for s in smalldog.splits[split]:
            breed = smalldog.classes[s.label]
            if breed in EXTRA and s.path.stem not in MISLABELLED.get((breed, split), ()):
                extra[split].append(Sample(s.path, classes.index(EXTRA[breed])))
    drop = _copies_to_drop(extra, stanford)
    extra = {split: [s for s in samples if _key(s) not in drop] for split, samples in extra.items()}
    info = {
        **stanford.info,  # how many exact duplicates the Stanford loader dropped
        "groups":{"the Stanford breeds": list(range(stanford.num_classes)),
                   "the added breeds": list(range(stanford.num_classes, len(classes)))},
        "note": f" (of which added breeds: { {split: len(v) for split, v in extra.items()} }; "
                f"{len(drop)} copied photos left out)",
    }
    splits = {split: stanford.splits[split] + extra[split] for split in SPLITS}
    return DogData("combined", classes, splits, info)
