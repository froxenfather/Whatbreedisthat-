"""Estimate the breeds in a dog photo, or in every dog photo in a folder.

  python predict.py photo.jpg                       # one photo
  python predict.py path/to/mixed_dogs              # a whole folder -> table + CSV next to the photos
  python predict.py path/to/mixed_dogs --run sd_cnxt_t_mix2
  python predict.py path/to/mixed_dogs --per-dog    # one sub-folder per dog: average that dog's photos
  python predict.py --list-breeds                   # which breeds the model can name

The percentages are the MODEL'S CONFIDENCE in each breed, not measured ancestry. Breeds scoring at
least --min-percent are listed (top --max-breeds); everything else is added up as "other". The model
can only name breeds it was trained on, and it looks at the centre square of the photo.

The functions here are also what app.py uses.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps

from dogdata import RUNS_ROOT, build_transforms
from engine import autocast, get_device, load_checkpoint

# the models described in the README: run name -> what it is (the app lists these first)
MODELS = {
    "co_cnxt_t_mix": "130 breeds, mix-aware",
    "co_cnxt_t": "130 breeds, pure-breed",
    "st_cnxt_t_ft_mix2": "120 breeds, mix-aware",
    "st_cnxt_t_ft": "120 breeds, pure-breed",
    "sd_cnxt_t_mix2": "70 breeds, mix-aware",
    "sd_cnxt_t": "70 breeds, pure-breed",
}
# used when --run is not given: the first of these that exists (mix-aware models, longest breed list first)
DEFAULT_RUNS = ("co_cnxt_t_mix", "st_cnxt_t_ft_mix2", "sd_cnxt_t_mix2")
# .heic/.heif are listed so that they are reported as unreadable instead of being silently ignored
IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif", ".heic", ".heif"}
MIN_SHARE = 0.05
MAX_BREEDS = 4


def default_run() -> str | None:
    return next((r for r in DEFAULT_RUNS if (RUNS_ROOT / r / "best.pt").exists()), None)


def csv_name(run: str) -> str:
    """One file per model, so that trying a second model does not overwrite the first one's results."""
    label = Path(run).parent.name if run.endswith(".pt") else run
    return f"breed_estimates_{label}.csv"


def open_photo(source) -> Image.Image:
    """Open a path or file object as upright RGB (phone photos often rely on an EXIF rotation tag)."""
    return ImageOps.exif_transpose(Image.open(source)).convert("RGB")


@torch.no_grad()
def predict_probs(model, meta: dict, img: Image.Image, device: torch.device, tta: bool = True) -> torch.Tensor:
    """Softmax probabilities over breeds for one PIL image (flip-averaged if tta)."""
    x = build_transforms(meta["size"], train=False)(img.convert("RGB")).unsqueeze(0).to(device)
    x = x.contiguous(memory_format=torch.channels_last)
    with autocast(device):
        logits = model(x).float()
        if tta:
            logits = (logits + model(torch.flip(x, dims=[3])).float()) / 2
    return torch.softmax(logits / meta.get("temperature", 1.0), dim=1)[0].cpu()


def nice(breed: str) -> str:
    """Capitalise the first letter for display (Stanford Dogs names many breeds in lower case)."""
    return breed[:1].upper() + breed[1:]


def top_k(probs: torch.Tensor, classes: list[str], k: int = 5) -> list[tuple[str, float]]:
    p, idx = probs.topk(min(k, len(classes)))
    return [(classes[i], float(v)) for v, i in zip(p, idx)]


def breed_makeup(probs: torch.Tensor, classes: list[str], min_share: float = MIN_SHARE,
                 max_breeds: int = MAX_BREEDS) -> tuple[list[tuple[str, float]], float]:
    """([(breed, percent), ...], other_percent). The percentages are the model's confidence, NOT rescaled.

    Breeds below `min_share`, and any beyond `max_breeds`, are counted in `other_percent`. The top
    breed is always listed. Listed breeds plus "other" add up to 100.
    """
    best = top_k(probs, classes, max_breeds)
    kept = [(c, p) for c, p in best if p >= min_share] or best[:1]
    breeds = [(nice(c), round(100.0 * p, 1)) for c, p in kept]
    other = round(max(0.0, 100.0 - sum(pct for _, pct in breeds)), 1)
    return breeds, other


def format_makeup(breeds: list[tuple[str, float]], other: float) -> str:
    parts = [f"{name} {pct:.0f}%" for name, pct in breeds]
    if other >= 0.5:
        parts.append(f"other {other:.0f}%")
    return " | ".join(parts)


def purity_verdict(probs: torch.Tensor, pure_threshold: float = 0.75) -> str:
    return "pure-bred" if float(probs.max()) >= pure_threshold else "possible mix"


def natural(path: Path) -> list:
    """Sort key that puts dog 2 before dog 10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(path))]


def find_photos(folder: Path) -> list[Path]:
    return sorted((p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural)


def dog_probs(model, meta: dict, images: list, device: torch.device) -> torch.Tensor:
    """One estimate from several photos of the same dog: the average of the per-photo probabilities."""
    return torch.stack([predict_probs(model, meta, img, device) for img in images]).mean(0)


def estimate_folder(model, meta: dict, device: torch.device, folder: Path, out: Path,
                    min_share: float, max_breeds: int, per_dog: bool = False) -> None:
    """Print one line per photo (or per dog) and write the same estimates to `out`."""
    groups: dict[str, list[Path]] = {}
    for p in find_photos(folder):
        rel = p.relative_to(folder)
        # per_dog: each sub-folder is one dog; loose photos still count as one dog each
        groups.setdefault(rel.parts[0] if per_dog and len(rel.parts) > 1 else str(rel), []).append(p)
    if not groups:
        raise SystemExit(f"no photos found in {folder}")
    label = "dog" if per_dog else "photo"
    width = min(max(map(len, groups)), 40)
    rows, skipped = [], []
    for name, paths in groups.items():
        images = []
        for path in paths:
            try:
                images.append(open_photo(path))
            except Exception as e:  # unreadable or unsupported file: report it and carry on
                skipped.append(f"{path.relative_to(folder)} ({type(e).__name__})")
        if not images:
            continue
        probs = dog_probs(model, meta, images, device)
        breeds, other = breed_makeup(probs, meta["classes"], min_share, max_breeds)
        print(f"{name:<{width}}  {format_makeup(breeds, other)}")
        row = {label: name, "other_percent": other}
        if per_dog:
            row["photos"] = len(images)
        for i, (breed, pct) in enumerate(breeds, 1):
            row[f"breed_{i}"], row[f"percent_{i}"] = breed, pct
        rows.append(row)

    columns = [label, *(["photos"] if per_dog else []),
               *(c for i in range(1, max_breeds + 1) for c in (f"breed_{i}", f"percent_{i}")), "other_percent"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:  # -sig so that Excel reads accents correctly
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} {label}s estimated -> {out}")
    if skipped:
        print(f"skipped {len(skipped)} unreadable files (convert HEIC photos to JPG): {', '.join(skipped)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", help="a dog photo, or a folder of dog photos")
    ap.add_argument("--run", help=f"run name or .pt file (default: first that exists of {', '.join(DEFAULT_RUNS)})")
    ap.add_argument("--min-percent", type=float, default=MIN_SHARE * 100,
                    help="list a breed only if the model gives it at least this percentage")
    ap.add_argument("--max-breeds", type=int, default=MAX_BREEDS, help="most breeds listed per dog")
    ap.add_argument("--out", help="CSV written in folder mode (default: <folder>/breed_estimates_<run>.csv)")
    ap.add_argument("--list-breeds", action="store_true", help="print the breeds the model knows, then stop")
    ap.add_argument("--per-dog", action="store_true",
                    help="folder mode: each sub-folder is one dog; average its photos into one estimate")
    args = ap.parse_args()
    run = args.run or default_run()
    if run is None:
        ap.error("no trained model found: pass --run")
    if not args.list_breeds and not args.path:
        ap.error("give a photo or a folder of photos")
    if args.path and not Path(args.path).exists():
        ap.error(f"not found: {args.path}")
    sys.stdout.reconfigure(errors="replace")  # odd characters in file names must not stop the run

    device = get_device()
    model, meta = load_checkpoint(run, device)
    model = model.to(memory_format=torch.channels_last)
    classes = meta["classes"]
    if args.list_breeds:
        print(f"{run}: {len(classes)} breeds")
        print("\n".join(nice(c) for c in classes))
        return

    print(f"model {run}: {len(classes)} breeds. Percentages are the model's confidence, not DNA ancestry.\n")
    path, min_share = Path(args.path), args.min_percent / 100
    if path.is_dir():
        name = csv_name(run) if not args.per_dog else csv_name(run).replace(".csv", "_per_dog.csv")
        out = Path(args.out) if args.out else path / name
        estimate_folder(model, meta, device, path, out, min_share, args.max_breeds, args.per_dog)
    else:
        probs = predict_probs(model, meta, open_photo(path), device)
        print(f"{path.name}  ({purity_verdict(probs)})")
        print(f"  {format_makeup(*breed_makeup(probs, classes, min_share, args.max_breeds))}")


if __name__ == "__main__":
    main()
