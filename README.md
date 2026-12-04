# Whatbreedisthat-

Dog breed identification from a photo, in two parts:

1. **Pure-breed classifier** - name the breed of a pure-bred dog (goal: as close to 100% as the data allows).
2. **Mixed-breed estimate** - estimate which breeds make up a mixed-breed dog, with the model's confidence in each.
   This part is still weak: see [Real mixed-breed dogs](#real-mixed-breed-dogs).

Every model is an ImageNet-pretrained ConvNeXt-Tiny fine-tuned on dog photos. The code is in
[`Scratchbuilt/`](Scratchbuilt).

## Run a model

**Once per PowerShell window**, starting in the repository folder:

```powershell
cd Scratchbuilt
```

```powershell
$py = "$HOME\whatbreed\venv\Scripts\python.exe"
```

That is where Python lives on the development machine; on another machine point `$py` at your own (see
[Setup](#setup)). Trained models are kept in `~\whatbreed\runs\`, not in the repo.

**Easiest: the upload app.** Pick the model in the sidebar, so you can try the same photo on several. The six models
[below](#the-models) are listed first, then any other training runs on your machine:

```powershell
& $py -m streamlit run app.py
```

The first time, Streamlit may ask for an email address in the terminal; press Enter to skip. Stop the app with Ctrl+C.

**Or from the command line.** `--run` picks the model; without it you get `co_cnxt_t_mix`.

| What you want | Command |
|---|---|
| estimate one photo | `& $py predict.py "C:\path\to\dog.jpg" --run co_cnxt_t_mix` |
| estimate every photo in a folder (sub-folders too) | `& $py predict.py "C:\path\to\folder" --run co_cnxt_t_mix` |
| estimate a folder with one sub-folder per dog | `& $py predict.py "C:\path\to\folder" --run co_cnxt_t_mix --per-dog` |
| list the breeds a model knows | `& $py predict.py --list-breeds --run co_cnxt_t_mix` |

Folder mode also writes `breed_estimates_<model>.csv` into the folder, so a second model does not overwrite the first
one's results. `--per-dog` averages each dog's photos and adds `_per_dog` to the file name. Other options:
`--max-breeds 6` (default 4), `--min-percent 2` (default 5), `--out results.csv`.

For best results: one dog per photo, near the middle (the model only looks at the centre square), saved as JPG, PNG or
WebP. HEIC photos from an iPhone must be converted first; in folder mode the script lists any file it could not read.

**What the percentages mean:** how confident the model is in each breed. They are not measured ancestry, and "60%
Beagle" does not mean the dog is 60% Beagle by DNA. Even a clear pure-bred usually scores about 90%, not 100%, because
of how the models are trained (label smoothing).

## The models

| Model (`--run`) | Breeds | Training | Test top-1 |
|---|---|---|---|
| `co_cnxt_t_mix` (default) | 130 | mix-aware | 93.8% |
| `co_cnxt_t` | 130 | pure-breed | 94.0% |
| `st_cnxt_t_ft_mix2` | 120 | mix-aware | 94.2% |
| `st_cnxt_t_ft` | 120 | pure-breed | 94.3% |
| `sd_cnxt_t_mix2` | 70 | mix-aware | 98.3% (read the [catch](#problems-found-in-the-data)) |
| `sd_cnxt_t` | 70 | pure-breed | 97.9% (same catch) |

- **Pure-breed** models are trained on photos of one breed at a time. **Mix-aware** models get a second round on blends
  of two breeds, which makes them better at naming both halves of a blend and costs little or no pure-breed accuracy.
- Each breed list has its own test photos, so compare accuracy only within one list.

### 130 breeds: `co_cnxt_t_mix` and `co_cnxt_t`

The widest list: the 120 Stanford breeds plus American Hairless, Bearded Collie, Bichon Frise, Bull Terrier, Bulldog,
Chinese Crested, Dalmatian, Pit Bull, Shar Pei and Shiba Inu. The catch: those ten are recognised well on photos like
the ones they were learned from (92-94% on 79 test photos) but were
[never the top guess on real mixed dogs](#real-mixed-breed-dogs).

Mix-aware (the default):

```powershell
& $py predict.py "C:\path\to\photo-or-folder" --run co_cnxt_t_mix
```

Pure-breed:

```powershell
& $py predict.py "C:\path\to\photo-or-folder" --run co_cnxt_t
```

Train them again, about 15 minutes for the pair (the pure-breed one first; the mix-aware one starts from it):

```powershell
& $py train.py --dataset combined --backbone convnext_tiny --batch-size 16 --accum 4 --lr 2e-5 --head-epochs 1 --epochs 4 --keep last --run co_cnxt_t
```

```powershell
& $py train.py --dataset combined --init co_cnxt_t --batch-size 16 --accum 4 --head-epochs 0 --epochs 6 --lr 2e-5 --mix-prob 0.8 --keep last --run co_cnxt_t_mix
```

### 120 breeds: `st_cnxt_t_ft_mix2` and `st_cnxt_t_ft`

Stanford Dogs only. No Bulldog, Pit Bull, Dalmatian, Shiba Inu or Bichon Frise.

Mix-aware:

```powershell
& $py predict.py "C:\path\to\photo-or-folder" --run st_cnxt_t_ft_mix2
```

Pure-breed:

```powershell
& $py predict.py "C:\path\to\photo-or-folder" --run st_cnxt_t_ft
```

Train them again, about 15 minutes for the pair:

```powershell
& $py train.py --dataset stanford --backbone convnext_tiny --batch-size 32 --accum 2 --lr 2e-5 --head-epochs 1 --epochs 4 --keep last --run st_cnxt_t_ft
```

```powershell
& $py train.py --dataset stanford --init st_cnxt_t_ft --batch-size 32 --accum 2 --head-epochs 0 --epochs 6 --lr 2e-5 --mix-prob 0.8 --keep last --run st_cnxt_t_ft_mix2
```

### 70 breeds: `sd_cnxt_t_mix2` and `sd_cnxt_t`

smalldog only. Fewer look-alikes to choose from, so the confidence is less split: one clear Beagle photo came out as
"Beagle 59%, English foxhound 24%" on the 120-breed mix-aware model and "Beagle 92%" on the 70-breed one. The catch:
these two often call a Boston Terrier "Bulldog", and their "Greyhound" means Italian Greyhound
([why](#problems-found-in-the-data)).

Mix-aware:

```powershell
& $py predict.py "C:\path\to\photo-or-folder" --run sd_cnxt_t_mix2
```

Pure-breed:

```powershell
& $py predict.py "C:\path\to\photo-or-folder" --run sd_cnxt_t
```

Train them again, about 15 minutes for the pair:

```powershell
& $py train.py --dataset smalldog --backbone convnext_tiny --batch-size 8 --accum 8 --lr 1e-4 --head-epochs 1 --epochs 8 --patience 3 --run sd_cnxt_t
```

```powershell
& $py train.py --dataset smalldog --init sd_cnxt_t --batch-size 32 --accum 2 --head-epochs 0 --epochs 6 --lr 5e-5 --mix-prob 0.8 --keep last --run sd_cnxt_t_mix2
```

### Score a model

Pure-breed accuracy and synthetic mixes on the test photos (swap in any run name):

```powershell
& $py evaluate.py --run co_cnxt_t_mix --split test --mixes 1000 --batch-size 32
```

Real mixed-breed dogs with known ancestry, from a folder holding the spreadsheet and the two photo folders (scores all
six models, or the ones named after `--runs`; each dog's estimates go to `~\whatbreed\mixed_results\`):

```powershell
& $py score_mixed.py "C:\path\to\mixed_breed_data"
```

Training times are for an RTX 3070. If other programs are holding your graphics memory, lower `--batch-size` and raise
`--accum` so their product stays the same.

## Results

Test-split scores from 3 December 2026. Every training setting was fixed on validation photos before its test run.

### Pure-breed accuracy

"Without copies" leaves out test photos that look like a resized or cropped copy of a training photo.

| Model | Breeds | Test photos | Top-1 | Top-5 | Top-1 without copies |
|---|---|---|---|---|---|
| `co_cnxt_t` | 130 | 2,123 | **93.97%** | 99.81% | 94.03% |
| `co_cnxt_t_mix` | 130 | 2,123 | **93.78%** | 99.81% | 93.88% |
| `st_cnxt_t_ft` | 120 | 2,044 | **94.32%** | 99.80% | 94.46% |
| `st_cnxt_t_ft_mix2` | 120 | 2,044 | **94.23%** | 99.85% | 94.30% |
| `sd_cnxt_t` | 70 | 659 | **97.88%** | 100% | 97.73% |
| `sd_cnxt_t_mix2` | 70 | 659 | **98.33%** | 100% | 98.22% |

The 130-breed test photos are the 2,044 Stanford ones plus 79 of the added breeds. On the Stanford ones alone the
130-breed models score 93.98% and 93.84%, so adding ten breeds cost under half a point. On the 79 added-breed photos
they score 93.67% and 92.41% (the 70-breed models, with fewer look-alikes, get all 79).

So "almost 100%" is about 94% on 120-130 breeds. Most misses are look-alikes (collie / Border collie, Siberian husky /
Eskimo dog, English foxhound / Walker hound). Cropping Stanford photos to the dog's bounding box did not help (it was
about a point worse).

### Problems found in the data

Looking through the photos turned up problems that change how some numbers should be read:

- **smalldog is partly Stanford Dogs.** 249 of its 659 test photos also exist in Stanford, resized or cropped (200 of
  them among Stanford's training photos). An earlier "other dataset" check here (96.6% and 93.8%) was therefore not
  independent; it is redone below without the copies. Copies between train and test *inside* one dataset are 5-6% of
  the test photos and barely move accuracy (last column above).
- **smalldog's "Bulldog" folder is about 60% Boston Terriers**, and its "Greyhound" folder is mostly Italian
  Greyhounds. The 70-breed models learned it that way and their test scores count it as correct. On Stanford test photos
  with no copy in smalldog's training set, `sd_cnxt_t` called 10 of 14 Boston Terriers "Bulldog" and all 18 Italian
  Greyhounds "Greyhound".
- smalldog's "American Spaniel" folder is a jumble of several breeds.

The 130-breed models leave those folders out or clean them.

### Photos from the other dataset

A check that a model has not just learned the quirks of one dataset. Only breeds in both are scored, and only photos
with no copy in the model's own dataset. The two are still alike, so this does not measure real-world accuracy.

| Model | Scored on | Photos | Top-1 |
|---|---|---|---|
| `st_cnxt_t_ft` | smalldog test photos | 272 | 95.59% |
| `st_cnxt_t_ft_mix2` | smalldog test photos | 272 | 95.96% |
| `sd_cnxt_t` | Stanford test photos | 741 | 92.58% |
| `sd_cnxt_t_mix2` | Stanford test photos | 741 | 92.58% |

To repeat a row (the 130-breed models learned from both datasets, so there is no "other" one for them):

```powershell
& $py cross_eval.py --run st_cnxt_t_ft --target-splits test
```

### Real mixed-breed dogs

55 dogs (95 photos) with DNA-test ancestry, none of them seen in training (`score_mixed.py`; the set is not in this
repo). Each dog's photos are averaged. Every model is measured against each dog's full ancestry, so a breed it cannot
name counts against it. Two yardsticks: **common** ignores the photo and always answers with the set's most common
breeds; **random** picks blindly.

| Measure (mix-aware models) | 130 breeds | common | 120 breeds | common | 70 breeds | common |
|---|---|---|---|---|---|---|
| Top guess is one of the dog's breeds | **38%** | 45% | **38%** | 49% | **42%** | 45% |
| Top guess is a breed making up 20% or more | **12%** | 20% | **12%** | 16% | **18%** | 20% |
| Dog's biggest breed is in the top 3 | **22%** | 40% | **31%** | 31% | **27%** | 36% |
| Share of the real mix the estimate matches | **14%** | 22% | **14%** | 20% | **15%** | 22% |

Random picking scores 6-9% on the first row, 1% on the second, 2-3% on the third and 6-8% on the fourth. The second
row covers the 51 dogs that have a breed making up 20% or more.

**The models are far better than random but no better than guessing the common breeds.** The mixed-breed estimate does
not work well enough yet.

- **The ten added breeds did not help.** The 130-breed list covers 75% of these dogs' ancestry (63% for 120 breeds),
  but the model gives the added breeds only 3.9% of its confidence on these photos and never puts one first. Of 10 dogs
  that are at least 20% pit bull, it called none "Pit Bull" and 5 one of the near-identical Staffordshire breeds. One
  likely reason: the Pit Bull training photos are mostly close-up head shots, while the Staffordshire photos mostly show
  more of the dog.
- On dogs that are at least half one breed the model knows, that breed came first for 4 of 19 (130 breeds) and 4 of 18
  (120 breeds), and in the top three for 5 and 10 of them.
- A high percentage helps only a little: when the top guess was 60% or more, it was one of the dog's breeds for 10 of
  19 dogs (130 breeds), 9 of 20 (120) and 9 of 15 (70).
- Pure-breed and mix-aware models score about the same here. With only 55 dogs, differences of less than about 13
  points could easily be chance. One photo per dog gave much the same results as several.
- Likely reasons overall: about a quarter of the dogs' ancestry is in breeds that even the 130-breed models do not know
  (biggest gaps: Australian Cattle Dog, Dachshund, American Bulldog); mixed dogs often do not look like their parent
  breeds; and training used only pure-bred photos and artificial blends.
- Cleaning notes on the set: four dogs were entered twice (counted once), one labelled dog has no photos, and one file
  in folder 56 is named `57_1.jpg`. Some breeds appear under two column names (such as Japanese Chin for Japanese
  spaniel); `--merge-synonyms` counts them together and moves the models' scores by 4 points at most.

### Mixed breeds: synthetic blends (not real mixed-breed dogs)

1,000 pairs of test photos of different breeds, blended together. Share of blends where **both** breeds are the model's
top two:

| Blend (first : second) | 70, pure | 70, mix-aware | 120, pure | 120, mix-aware | 130, pure | 130, mix-aware |
|---|---|---|---|---|---|---|
| pixel blend 50:50 | 42% | 59% | 22% | 31% | 21% | 29% |
| pixel blend 65:35 | 27% | 45% | 15% | 21% | 12% | 21% |
| pixel blend 80:20 | 10% | 21% | 4% | 6% | 4% | 7% |
| pasted patch 50:50 | 67% | 78% | 39% | 45% | 40% | 46% |
| pasted patch 65:35 | 55% | 68% | 30% | 37% | 30% | 37% |
| pasted patch 80:20 | 39% | 54% | 21% | 26% | 20% | 25% |

Mix-aware training helped in every row without a meaningful cost in pure-breed accuracy. The model's single best guess
was one of the two breeds in 89-97% of blends on 70 breeds, 80-93% on 120 and 78-92% on 130 (depending on the model and
the kind of blend). Finding the *second* breed is the weak part. The three breed lists use different photos, so their
columns are not a like-for-like comparison.

### "Pure-bred or possible mix?" (validation split)

The app and single-photo mode call a dog pure-bred when the top breed reaches 75%.

| Model | Real pure-bred photos called pure | 50:50 pixel blends called mix | 65:35 patch blends called mix |
|---|---|---|---|
| `co_cnxt_t_mix` | 83% | 89% | 64% |
| `st_cnxt_t_ft_mix2` | 84% | 88% | 60% |
| `sd_cnxt_t_mix2` | 95% | 86% | 57% |

## Setup

Developed on Windows, Python 3.11, an RTX 3070 (8 GB). On a new machine, from the repository folder:

```powershell
python -m venv "$HOME\whatbreed\venv"
```

```powershell
$py = "$HOME\whatbreed\venv\Scripts\python.exe"
```

```powershell
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

```powershell
& $py -m pip install -r Scratchbuilt\requirements.txt
```

`smalldog.zip` (215 MB) is too large to store as an ordinary file on GitHub. If your copy of the repo lacks it, put a
copy in `Scratchbuilt\` first, then unzip it:

```powershell
Expand-Archive Scratchbuilt\smalldog.zip "$HOME\whatbreed\data\smalldog"
```

Match the `torch` index to your CUDA driver. Data and trained models live **outside the repo** (and, on this machine,
outside OneDrive) in the folder named by the `WHATBREED_HOME` environment variable, default `~\whatbreed`:

```
~\whatbreed\data\smalldog\      the unzipped smalldog set (train\ valid\ test\ dogs.csv)
~\whatbreed\runs\<run>\         best.pt, metrics.json, eval_*.json
```

Stanford Dogs downloads itself through `kagglehub` (about 750 MB) the first time it is needed. Trained models are not
in the repo, so on a new machine train them first (commands [above](#the-models)).

## How it was built (the recipe followed)

| Step | Command (run from `Scratchbuilt`) |
|---|---|
| 1. Prepare data: splits, augmentation, standardisation | `& $py sanity.py --grid-only` (look at `~\whatbreed\runs\sanity\aug_grid_*.png`) |
| 2. Start simple, pipeline end to end | `& $py train.py --smoke` |
| 3. Sanity checks: leaks, initial loss ~ ln(classes), overfit a tiny set | `& $py sanity.py --dataset smalldog --backbone resnet18` |
| 4. Find the learning rate, coarse to fine | `& $py lr_search.py --dataset smalldog --backbone convnext_tiny --batch-size 8 --accum 8 --steps 100` |
| 5. Train and watch train/valid curves | `train.py` (commands above), then `& $py plot_curves.py <run>` |
| 6-7. Under/overfitting fixes | `--epochs`, `--aug`, `--wd`, `--dropout`, `--patience`, bigger `--backbone` |
| 8. Tune on **valid**; score **test** once | `& $py evaluate.py --run <run> --split valid`, finally `--split test` |

`train.py` never reads the test split, and `evaluate.py` defaults to `--split valid`. Other checks:
`& $py purity.py --run <run>` (the pure/mix threshold), `& $py cross_eval.py --run <run>` (the other dataset; 70- and
120-breed models) and `& $py evaluate.py --run <run> --split test --no-copies`.

## Files

| File | Purpose |
|---|---|
| `predict.py`, `app.py` | breed estimates for a photo or a folder; Streamlit upload app |
| `dogdata.py`, `dogdata_stanford.py`, `dogdata_combined.py` | the three datasets, augmentation, duplicate removal |
| `copies.py` | finds resized or cropped copies of a photo |
| `models.py` | ResNet / ConvNeXt / EfficientNetV2 backbones with a swappable head |
| `trainer.py`, `engine.py` | training loop, schedule, checkpoints, batched inference |
| `train.py`, `lr_search.py`, `sanity.py`, `plot_curves.py` | the recipe, step by step |
| `mixup.py` | MixUp / CutMix with soft targets (mix-aware training and synthetic test mixes) |
| `evaluate.py`, `purity.py`, `cross_eval.py` | pure-breed and synthetic-mix metrics; pure/mix threshold; other-dataset check |
| `score_mixed.py` | scores the models on real mixed-breed dogs against their DNA ancestry |

## Datasets

- **smalldog** (`smalldog.zip`): 70 breeds, pre-split.
  - 73 of its 1,400 validation/test images were byte-identical copies of images in an earlier split (train, or
    validation for a test image). They are dropped at load time (train is untouched), leaving 668 validation and 659
    test images.
  - A folder typo (`American  Spaniel`, two spaces) would have created a phantom 71st breed; labels are normalised.
  - Mislabelled folders and Stanford copies: [above](#problems-found-in-the-data).
- **Stanford Dogs** (Kaggle `jessicali9530/stanford-dogs-dataset`): 120 breeds, 20,580 images, no official split in this
  copy, so a seeded stratified 80/10/10 split is used (16,458 / 2,045 / 2,044 after dropping 33 exact duplicates).
  16 of those duplicates carried **different breed labels** for the same photo, so there is some label noise.
- **combined** (built by `dogdata_combined.py`): Stanford with its splits unchanged, plus smalldog photos of ten breeds
  Stanford lacks (908 / 76 / 79 images). Left out: smalldog's photos of shared breeds, mislabelled "Bulldog" files,
  copied photos, and the Greyhound, American Spaniel, Coyote, Cockapoo and Labradoodle folders.

## Limits (read before trusting the mixed-breed output)

- **A model can only name breeds it was trained on.** None knows Dachshund, Australian Shepherd, Australian Cattle Dog
  (heeler), American Bulldog, Jack Russell Terrier, Akita, Havanese or the full-size Greyhound, among others; a dog with
  those in it is described as its nearest look-alikes.
- **No labelled mixed-breed photos to learn from.** The mix-aware models learn from *synthetic* blends of two breed
  photos. A real mixed-breed dog is one animal with blended features, not two photos, and
  [on real dogs](#real-mixed-breed-dogs) performance is far below the synthetic numbers.
- The real-dog set is small (55 dogs) and is used only for testing. Training on it would leave nothing to test with.
- The breed lists include wild dogs (dingo, dhole, African wild dog, and coyote on the 70-breed models), so a dog that
  merely looks like one can be given that name.
- Stanford Dogs photos come from ImageNet, which the pretrained backbones have already seen, so held-out accuracy is
  optimistic. Expect lower accuracy on your own photos.
- Some breeds are near-indistinguishable (Pit Bull / American Staffordshire terrier, Lhasa / Shih-Tzu, Siberian husky /
  Eskimo dog). Expect errors there even with a perfect model.
