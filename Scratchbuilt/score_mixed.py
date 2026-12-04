"""Score the models on REAL mixed-breed dogs with known ancestry.

  python score_mixed.py "path/to/data"                      # every model, both photo folders
  python score_mixed.py "path/to/data" --runs co_cnxt_t_mix
  python score_mixed.py "path/to/data" --merge-synonyms

<data> holds Mixed_breed_dataset.xlsx (one row per photo, named <dog>_<n>; one column per breed with
that breed's share of the dog's ancestry) and the folders Mixed_breed_dataset_single/<dog>/ and
Mixed_breed_dataset_multiple/<dog>/. A dog's photos in a folder are averaged into one estimate.

Nothing is trained or tuned here. Every model is scored against each dog's FULL ancestry, so models with
different breed lists compare fairly: a breed a model cannot name counts against it. Two yardsticks go
with every score:
  common breeds : ignore the photo, always answer with the set's average ancestry over the model's breeds
                  (it uses the answers, so it is a generous yardstick)
  random        : pick breeds blindly
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import math
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import torch

from cross_eval import MAPPING
from dogdata import HOME_ROOT, RUNS_ROOT
from engine import get_device, load_checkpoint
from predict import breed_makeup, dog_probs, find_photos, format_makeup, open_photo

DEFAULT_RUNS = ["co_cnxt_t_mix", "st_cnxt_t_ft_mix2", "sd_cnxt_t_mix2", "co_cnxt_t", "st_cnxt_t_ft", "sd_cnxt_t"]
SETS = ("single", "multiple")
MAJOR = 0.20  # a breed is a "major" part of a dog from this share of its ancestry


def canon(name: str) -> str:
    return " ".join(name.replace("_", " ").split()).lower()


# spreadsheet breed -> breed name of the 70-breed (smalldog) models, same breed only
SMALLDOG_NAMES = {canon(st): sd for sd, names in MAPPING.items() for st in names} | {
    "bichon frise": "Bichon Frise", "dalmation": "Dalmation", "american pit bull terrier": "Pit Bull",
    "bulldog": "Bulldog", "bull terrier": "Bull Terrier", "coyote": "Coyote",
    "american hairless terrier": "American Hairless",
}
# the combined models use the spreadsheet's names except for these
COMBINED_NAMES = {"american pit bull terrier": "Pit Bull", "dalmation": "Dalmatian",
                  "american hairless terrier": "American Hairless", "chinese shar-pei": "Shar Pei"}
# the same breed under a second column name; only merged with --merge-synonyms
SYNONYMS = {"treeing walker coonhound": "walker hound", "japanese chin": "japanese spaniel",
            "xoloitzcuintli": "mexican hairless", "belgian malinois": "malinois"}
MEASURES = {
    "any": "top guess is one of the dog's breeds",
    "major": f"top guess is a breed making up {MAJOR:.0%} or more",
    "top3": "dog's biggest breed is in the top 3",
    "overlap": "share of the real mix the estimate matches",
}


def read_sheet(path: Path) -> dict[str, dict[str, float]]:
    """{photo name: {breed column: share}} from the first sheet of an xlsx file (standard library only)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{ns}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{ns}si")]
        rows = []
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{ns}row"):
            cells = {}
            for c in row.findall(f"{ns}c"):
                column = 0
                for ch in c.get("r"):
                    if not ch.isalpha():
                        break
                    column = column * 26 + ord(ch.upper()) - 64
                v = c.find(f"{ns}v")
                if v is not None:
                    cells[column - 1] = shared[int(v.text)] if c.get("t") == "s" else v.text
            rows.append(cells)

    header = rows[0]
    out = {}
    for cells in rows[1:]:
        name = cells.get(0, "").strip()
        if not name or name == header[0]:  # blank rows, and the header repeated half-way down
            continue
        shares = {}
        for i, value in cells.items():
            breed = header.get(i, "").strip()
            if i and breed and breed != "SUM" and value.strip() and float(value):
                shares[breed] = float(value)
        out[name] = shares
    return out


def load_dogs(folder: Path, sheet: dict) -> tuple[dict, list[str]]:
    """{dog id: (photo paths, ancestry)}; a dog entered twice (same photos, same ancestry) counts once."""
    dogs, seen, notes = {}, {}, []
    for d in sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: int(p.name)):
        photos = find_photos(d)
        rows = [v for k, v in sheet.items() if k.split("_")[0] == d.name]
        if not photos or not rows:
            notes.append(f"dog {d.name}: skipped (no {'photos' if not photos else 'label'})")
            continue
        key = frozenset(hashlib.md5(p.read_bytes()).hexdigest() for p in photos)
        if key in seen:
            first = seen[key]
            if dogs[first][1] == rows[0]:
                notes.append(f"dog {d.name}: same photos and ancestry as dog {first}, counted once")
                continue
            notes.append(f"dog {d.name}: SAME PHOTOS as dog {first} but DIFFERENT ancestry; both kept")
        seen[key] = d.name
        dogs[d.name] = (photos, rows[0])
    return dogs, notes


def column_key(column: str, merge: bool) -> str:
    key = canon(column)
    return SYNONYMS.get(key, key) if merge else key


def class_index(column: str, classes: list[str], dataset: str, merge: bool) -> int | None:
    """This model's breed for a spreadsheet column, or None if it has no such breed."""
    key = column_key(column, merge)
    if dataset == "smalldog":
        key = canon(SMALLDOG_NAMES.get(key, ""))
    elif dataset == "combined":
        key = canon(COMBINED_NAMES.get(key, key))
    return next((i for i, c in enumerate(classes) if canon(c) == key), None)


def target_for(ancestry: dict, classes: list[str], dataset: str, merge: bool) -> torch.Tensor:
    """The dog's ancestry as shares over this model's breeds (they add up to the fraction it can name)."""
    t = torch.zeros(len(classes))
    total = sum(ancestry.values())
    for column, share in ancestry.items():
        i = class_index(column, classes, dataset, merge)
        if i is not None:
            t[i] += share / total
    return t


def biggest_breed(ancestry: dict, merge: bool) -> tuple[float, list[str]]:
    """(share, column names) of the dog's biggest breed(s), whether or not a model can name them."""
    shares: collections.Counter = collections.Counter()
    for column, share in ancestry.items():
        shares[column_key(column, merge)] += share
    top = max(shares.values())
    return top / sum(ancestry.values()), [k for k, v in shares.items() if v >= top - 1e-9]


def score(estimates: list[torch.Tensor], targets: list[torch.Tensor], biggest: list[float],
          main: list[set[int]]) -> dict:
    """{measure: (mean over the dogs it applies to, number of dogs)}.

    biggest = the share of each dog's biggest breed; main = that breed in this model (empty if it lacks it).
    """
    hits = {k: [] for k in MEASURES}
    for p, t, big, wanted in zip(estimates, targets, biggest, main):
        top = int(p.argmax())
        hits["any"].append(float(t[top] > 0))
        hits["overlap"].append(float(torch.minimum(p, t).sum()))
        if big >= MAJOR - 1e-5:  # dogs that have such a breed at all
            hits["major"].append(float(t[top] >= MAJOR - 1e-5))
        hits["top3"].append(float(bool(wanted & set(p.topk(3).indices.tolist()))))
    return {k: (sum(v) / len(v), len(v)) for k, v in hits.items() if v}


def random_score(targets: list[torch.Tensor], biggest: list[float], main: list[set[int]]) -> dict[str, float]:
    """Expected value of each measure when breeds are picked blindly."""
    hits = {k: [] for k in MEASURES}
    for t, big, wanted in zip(targets, biggest, main):
        n = len(t)
        hits["any"].append(float((t > 0).sum()) / n)
        hits["overlap"].append(float(torch.minimum(torch.full_like(t, 1 / n), t).sum()))
        if big >= MAJOR - 1e-5:
            hits["major"].append(float((t >= MAJOR - 1e-5).sum()) / n)
        hits["top3"].append(1 - math.comb(n - len(wanted), 3) / math.comb(n, 3))
    return {k: sum(v) / len(v) for k, v in hits.items() if v}


def common_breeds_guess(targets: list[torch.Tensor]) -> list[torch.Tensor]:
    """The same answer for every dog: the set's average ancestry over this model's breeds."""
    mean = torch.stack(targets).mean(0)
    return [mean / mean.sum()] * len(targets)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="folder with Mixed_breed_dataset.xlsx and the two photo folders")
    ap.add_argument("--runs", nargs="+", help=f"default: those of {', '.join(DEFAULT_RUNS)} that exist")
    ap.add_argument("--out", default=str(HOME_ROOT / "mixed_results"), help="where the results are written")
    ap.add_argument("--merge-synonyms", action="store_true",
                    help="count e.g. 'Japanese Chin' as 'Japanese spaniel' (same breed, second column)")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_synonyms" if args.merge_synonyms else ""
    sheet = read_sheet(data / "Mixed_breed_dataset.xlsx")
    device = get_device()
    report: list[str] = []

    def say(line: str = "") -> None:
        print(line, flush=True)
        report.append(line)

    sets, table = {}, {}
    for which in SETS:
        sets[which], notes = load_dogs(data / f"Mixed_breed_dataset_{which}", sheet)
        say(f"{which}: {len(sets[which])} dogs, {sum(len(p) for p, _ in sets[which].values())} photos")
        for note in notes:
            say(f"    {note}")
        table[which] = {}
        for dog, (photos, ancestry) in sets[which].items():
            total = sum(ancestry.values())
            actual = sorted(ancestry.items(), key=lambda kv: -kv[1])[:6]
            table[which][dog] = {"dog": dog, "photos": len(photos), "actual_ancestry": " | ".join(
                f"{b.replace('_', ' ')} {v / total:.0%}" for b, v in actual)}

    runs = args.runs or [r for r in DEFAULT_RUNS if (RUNS_ROOT / r / "best.pt").exists()]
    for run in runs:
        model, meta = load_checkpoint(run, device)
        model = model.to(memory_format=torch.channels_last)
        classes = meta["classes"]
        kind = "mix-aware" if meta.get("args", {}).get("mix_prob") else "pure-breed"
        column = f"estimate: {len(classes)} breeds, {kind} ({run})"
        for which, dogs in sets.items():
            estimates, targets, biggest, main = [], [], [], []
            for dog, (photos, ancestry) in dogs.items():
                p = dog_probs(model, meta, [open_photo(f) for f in photos], device)
                estimates.append(p)
                targets.append(target_for(ancestry, classes, meta["dataset"], args.merge_synonyms))
                share, columns = biggest_breed(ancestry, args.merge_synonyms)
                biggest.append(share)
                found_in_model = {class_index(c, classes, meta["dataset"], args.merge_synonyms) for c in columns}
                main.append(found_in_model - {None})
                table[which][dog][column] = format_makeup(*breed_makeup(p, classes))
            found = score(estimates, targets, biggest, main)
            common = score(common_breeds_guess(targets), targets, biggest, main)
            blind = random_score(targets, biggest, main)
            coverage = sum(float(t.sum()) for t in targets) / len(targets)
            say()
            say(f"=== {run} ({len(classes)} breeds), '{which}' photos. "
                f"Breeds it knows make up {coverage:.0%} of the average dog.")
            say(f"    {'':<46}{'model':>7}{'common breeds':>16}{'random':>9}{'dogs':>7}")
            for key, text in MEASURES.items():
                value, n = found[key]
                say(f"    {text:<46}{value:>7.0%}{common[key][0]:>16.0%}{blind[key]:>9.0%}{n:>7}")

    for which, rows in table.items():
        rows = list(rows.values())
        with (out / f"mixed_dogs_{which}{suffix}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / f"summary{suffix}.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nper-dog estimates next to the real ancestry, and this summary -> {out}")


if __name__ == "__main__":
    main()
