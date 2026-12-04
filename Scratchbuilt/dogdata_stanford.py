"""Stanford Dogs (Kaggle: jessicali9530/stanford-dogs-dataset) -> DogData.

Layout of the Kaggle copy (verified):
    images/Images/<wnid>-<Breed>/<wnid>_<n>.jpg          20,580 images, 120 breeds
    annotations/Annotation/<wnid>-<Breed>/<wnid>_<n>     PASCAL-VOC style XML (no extension), bounding boxes
There are no official train/test lists in this copy, so a seeded, stratified 80/10/10 split is made
(every breed contributes to every split). Splitting is deterministic for a given --seed.

NOTE: Stanford Dogs photos come from ImageNet. ImageNet-pretrained backbones have very likely seen many
of the held-out images during pre-training, so accuracy here is optimistic. See README for the
cross-dataset check against smalldog.
"""
from __future__ import annotations

import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from dogdata import DATA_ROOT, DogData, Sample, drop_cross_split_duplicates

KAGGLE_SLUG = "jessicali9530/stanford-dogs-dataset"


def find_root() -> Path:
    """Locate the downloaded dataset: $STANFORD_DOGS_DIR, else the kagglehub cache, else download."""
    env = os.environ.get("STANFORD_DOGS_DIR")
    if env:
        return Path(env)
    cache = Path.home() / ".cache" / "kagglehub" / "datasets" / "jessicali9530" / "stanford-dogs-dataset" / "versions"
    versions = sorted(cache.glob("*")) if cache.exists() else []
    if versions and (versions[-1] / "images" / "Images").exists():
        return versions[-1]
    import kagglehub  # imported lazily: only needed for the first download

    return Path(kagglehub.dataset_download(KAGGLE_SLUG))


def read_bbox(xml_path: Path) -> tuple[int, int, int, int] | None:
    """Union box of all annotated dogs in the image (None if the XML is missing or unparsable)."""
    try:
        boxes = [tuple(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
                 for b in ET.parse(xml_path).getroot().iter("bndbox")]
    except (OSError, ET.ParseError, TypeError, ValueError):
        return None
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def pretty_name(folder: str) -> str:
    return folder.split("-", 1)[1].replace("_", " ")  # 'n02086240-Shih-Tzu' -> 'Shih-Tzu'


def load_stanford(root: Path | None = None, seed: int = 0, fractions: tuple[float, float] = (0.1, 0.1)) -> DogData:
    """fractions = (valid, test); the rest is train."""
    root = Path(root) if root else find_root()
    img_root, ann_root = root / "images" / "Images", root / "annotations" / "Annotation"
    folders = sorted(p.name for p in img_root.iterdir() if p.is_dir())
    classes = [pretty_name(f) for f in folders]
    rng = random.Random(seed)
    splits: dict[str, list[Sample]] = {"train": [], "valid": [], "test": []}
    for label, folder in enumerate(folders):
        files = sorted((img_root / folder).glob("*.jpg"))
        rng.shuffle(files)
        n_valid, n_test = round(len(files) * fractions[0]), round(len(files) * fractions[1])
        for i, f in enumerate(files):
            split = "valid" if i < n_valid else "test" if i < n_valid + n_test else "train"
            splits[split].append(Sample(f, label, read_bbox(ann_root / folder / f.stem)))
    data = DogData("stanford", classes, splits)
    return drop_cross_split_duplicates(data, cache=DATA_ROOT / "stanford_md5_cache.json")
