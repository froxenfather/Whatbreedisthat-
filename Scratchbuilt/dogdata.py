"""Dataset loading for Whatbreedisthat-.

Every dataset is reduced to the same shape (`DogData`): a sorted class list and
train / valid / test lists of `Sample`s. Training code never needs to know which
dataset it is looking at.

  smalldog - 70 breeds, pre-split by dogs.csv (extracted from smalldog.zip)
  stanford - Stanford Dogs from Kaggle, 120 breeds, with bounding boxes
  combined - the 120 Stanford breeds plus the ones only smalldog has (dogdata_combined.py)

Data and run outputs live OUTSIDE the repo (and outside OneDrive) under
WHATBREED_HOME, default ~/whatbreed:
    ~/whatbreed/data/smalldog/...     extracted datasets
    ~/whatbreed/runs/<run name>/...   checkpoints and metrics
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

HOME_ROOT = Path(os.environ.get("WHATBREED_HOME", Path.home() / "whatbreed"))
DATA_ROOT = HOME_ROOT / "data"
RUNS_ROOT = HOME_ROOT / "runs"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SPLITS = ("train", "valid", "test")


@dataclass
class Sample:
    path: Path
    label: int
    bbox: tuple[int, int, int, int] | None = None  # xmin, ymin, xmax, ymax in pixels


@dataclass
class DogData:
    name: str
    classes: list[str]
    splits: dict[str, list[Sample]]
    info: dict = field(default_factory=dict)  # e.g. how many duplicate images were dropped

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def summary(self) -> str:
        counts = {k: len(v) for k, v in self.splits.items()}
        extra = ""
        dropped = self.info.get("dropped")
        if dropped and any(dropped.values()):
            extra = f" (dropped duplicates of earlier-split images: {dict(dropped)})"
        return f"{self.name}: {self.num_classes} breeds, {counts}{extra}{self.info.get('note', '')}"


def drop_cross_split_duplicates(data: DogData, cache: Path | None = None) -> DogData:
    """Remove byte-identical images that leak between splits.

    Priority is train > valid > test: an image in valid/test that is an exact copy of an image in
    an earlier split is dropped from valid/test (train is never reduced), so evaluation numbers
    are not inflated by memorised duplicates. Only exact duplicates are caught - near-duplicates
    (re-crops, re-encodes) are not. MD5s are cached in `cache` because hashing is the slow part.
    """
    known = json.loads(cache.read_text()) if cache and cache.exists() else {}
    fresh = False

    def md5(s: Sample) -> str:
        nonlocal fresh
        key = "/".join(s.path.parts[-3:])
        if key not in known:
            known[key] = hashlib.md5(s.path.read_bytes()).hexdigest()
            fresh = True
        return known[key]

    owner: dict[str, int] = {}  # md5 -> label of the first (highest-priority) copy
    kept: dict[str, list[Sample]] = {split: [] for split in data.splits}
    info = {"dropped": {split: 0 for split in data.splits}, "label_conflicts": 0}
    for split in SPLITS:
        for s in data.splits.get(split, []):
            h = md5(s)
            if split != "train" and h in owner:
                info["dropped"][split] += 1
                info["label_conflicts"] += owner[h] != s.label
                continue
            owner.setdefault(h, s.label)
            kept[split].append(s)
    if cache and fresh:
        cache.write_text(json.dumps(known))
    return DogData(data.name, data.classes, kept, info)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_smalldog(root: Path | None = None) -> DogData:
    root = Path(root or DATA_ROOT / "smalldog")
    df = pd.read_csv(root / "dogs.csv")
    # The dataset has a typo: the 10 validation photos of "American Spaniel" live in a folder named
    # "American  Spaniel" (two spaces). Collapse whitespace so they join the right breed instead of
    # creating a 71st class that no training image belongs to.
    df["labels"] = df["labels"].map(lambda s: " ".join(s.split()))
    classes = sorted(df["labels"].unique())
    index = {c: i for i, c in enumerate(classes)}
    splits: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    for fp, label, tag in zip(df["filepaths"], df["labels"], df["data set"]):
        split = fp.split("/")[0]  # folder name is the source of truth
        if split not in splits or split != tag:
            raise ValueError(f"dogs.csv row disagrees with its folder: {fp!r} tagged {tag!r}")
        splits[split].append(Sample(root / fp, index[label]))
    for split, samples in splits.items():
        missing = set(range(len(classes))) - {s.label for s in samples}
        if missing:
            raise ValueError(f"{split} has no images for: {[classes[i] for i in sorted(missing)]}")
    return drop_cross_split_duplicates(DogData("smalldog", classes, splits), cache=root / "md5_cache.json")


def load_dataset(name: str, **kwargs) -> DogData:
    if name == "smalldog":
        return load_smalldog(**kwargs)
    if name == "stanford":
        from dogdata_stanford import load_stanford  # added once the download is inspected

        return load_stanford(**kwargs)
    if name == "combined":
        from dogdata_combined import load_combined

        return load_combined(**kwargs)
    raise ValueError(f"unknown dataset {name!r}")


# --------------------------------------------------------------------------- #
# Torch dataset + transforms
# --------------------------------------------------------------------------- #
class DogDataset(Dataset):
    def __init__(self, samples: list[Sample], transform, use_bbox: bool = False, bbox_margin: float = 0.08):
        self.samples = samples
        self.transform = transform
        self.use_bbox = use_bbox
        self.bbox_margin = bbox_margin

    def __len__(self) -> int:
        return len(self.samples)

    def load_image(self, i: int) -> Image.Image:
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        if self.use_bbox and s.bbox is not None:
            x0, y0, x1, y1 = s.bbox
            mx, my = (x1 - x0) * self.bbox_margin, (y1 - y0) * self.bbox_margin
            box = (max(0, x0 - mx), max(0, y0 - my), min(img.width, x1 + mx), min(img.height, y1 + my))
            img = img.crop(tuple(int(v) for v in box))
        return img

    def __getitem__(self, i: int):
        return self.transform(self.load_image(i)), self.samples[i].label


AUG_LEVELS = ("none", "light", "medium", "strong")


def build_transforms(size: int = 224, train: bool = True, aug: str = "medium"):
    """Inputs are standardised with ImageNet mean/std (what the pretrained weights expect).

    Augmentation levels (training only). Coat colour and pattern are what separate breeds, so the
    milder levels avoid colour-destroying ops (solarize/posterize/invert) and extreme crops:
      none   : plain resize + centre crop
      light  : crop (>=60% of the image) + flip + mild brightness/contrast/saturation jitter
      medium : crop (>=40%) + flip + small rotation + jitter + small random-erase
      strong : crop (>=30%) + flip + TrivialAugmentWide + random-erase (known to be too harsh here)
    """
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    bicubic = InterpolationMode.BICUBIC
    evaluation = T.Compose([T.Resize(size, interpolation=bicubic), T.CenterCrop(size), T.ToTensor(), normalize])
    if not train or aug == "none":
        return evaluation
    if aug == "light":
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25), interpolation=bicubic),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2, 0.0),
            T.ToTensor(), normalize])
    if aug == "medium":
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(0.75, 1.33), interpolation=bicubic),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.RandomRotation(10, interpolation=InterpolationMode.BILINEAR)], p=0.3),
            T.ColorJitter(0.3, 0.3, 0.3, 0.03),
            T.ToTensor(), normalize,
            T.RandomErasing(p=0.15, scale=(0.02, 0.12), value=0)])  # 0 = the mean colour after normalising
    if aug == "strong":
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.3, 1.0), interpolation=bicubic),
            T.RandomHorizontalFlip(),
            T.TrivialAugmentWide(interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(), normalize,
            T.RandomErasing(p=0.2, value="random")])
    raise ValueError(f"aug must be one of {AUG_LEVELS}, got {aug!r}")


def balanced_sampler(samples: list[Sample], num_classes: int) -> WeightedRandomSampler:
    labels = torch.tensor([s.label for s in samples])
    counts = torch.bincount(labels, minlength=num_classes).float()
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(weights, num_samples=len(samples), replacement=True)


def make_loaders(
    data: DogData,
    size: int = 224,
    batch_size: int = 64,
    workers: int = 8,
    balanced: bool = True,
    use_bbox: bool = False,
    aug: str = "medium",
) -> dict[str, DataLoader]:
    """One DataLoader per split. Only `train` is augmented and shuffled."""
    loaders: dict[str, DataLoader] = {}
    for split, samples in data.splits.items():
        train = split == "train"
        ds = DogDataset(samples, build_transforms(size, train, aug), use_bbox=use_bbox)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=train and not balanced,
            sampler=balanced_sampler(samples, data.num_classes) if (train and balanced) else None,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=True,
            drop_last=train,
        )
    return loaders
