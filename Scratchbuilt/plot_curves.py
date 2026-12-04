"""Plot training vs validation curves (step 5 of the recipe) and print an over/underfitting hint.

  python plot_curves.py sd_r18_base
  python plot_curves.py run_a run_b          # overlay several runs (solid = valid, dashed = train)

Loss curves use PLAIN hard-label cross-entropy for both train and valid, so they are comparable.
(Training with label smoothing 0.1 on 70 breeds cannot go below a train CE of ~0.10.)
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dogdata import RUNS_ROOT


def diagnose(hist: list[dict], smoothing: float, num_classes: int) -> list[str]:
    full = [h for h in hist if h["stage"] == "full"] or hist
    last = full[-1]
    tr, va = last["train_ce"], last["valid_loss"]
    floor = -math.log(1 - smoothing + smoothing / num_classes) if smoothing else 0.0
    best = max(hist, key=lambda h: (h["valid_top1"], -h["valid_loss"]))
    vmin = min(h["valid_loss"] for h in full)
    out = [f"best valid top1 {best['valid_top1'] * 100:.2f}% at epoch {best['epoch']} of {hist[-1]['epoch']}",
           f"final: train CE {tr:.3f} (floor with smoothing ~{floor:.2f}), valid loss {va:.3f}, gap {va - tr:+.3f}"]
    notes = []
    if tr - floor > 0.5:
        notes.append("UNDERFITTING hint: train CE is still far above its floor -> bigger model, longer training, "
                     "better LR, or weaker augmentation/regularisation")
    if va - tr > 0.5:
        notes.append("OVERFITTING hint: large train/valid gap -> stronger augmentation, weight decay, dropout, "
                     "more data, or early stopping")
    if len(full) >= 3 and va > vmin * 1.05 and full[-1]["train_ce"] < full[-3]["train_ce"]:
        notes.append("valid loss has turned upward while train CE keeps falling -> early stopping would help")
    if len(full) >= 2 and full[-1]["valid_top1"] >= best["valid_top1"] - 1e-9 and full[-1]["train_ce"] < full[-2]["train_ce"] - 0.02:
        notes.append("still improving at the last epoch -> more epochs may help")
    return out + (notes or ["no obvious under/overfitting signal"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None, help="output png (default: <first run>/curves.png)")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, run in enumerate(args.runs):
        m = json.loads((RUNS_ROOT / run / "metrics.json").read_text())
        hist, a = m["history"], m["args"]
        c = colors[i % len(colors)]
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_ce"] for h in hist], "--", color=c, label=f"{run} train")
        axes[0].plot(ep, [h["valid_loss"] for h in hist], "-", color=c, label=f"{run} valid")
        axes[1].plot(ep, [h["valid_top1"] * 100 for h in hist], "-o", ms=3, color=c, label=run)
        axes[2].plot(ep, [h["lr"] for h in hist], "-", color=c, label=run)
        if i == 0:
            heads = [h["epoch"] for h in hist if h["stage"] == "head"]
            if heads:
                for ax in axes[:2]:
                    ax.axvspan(0.5, max(heads) + 0.5, color="gray", alpha=0.12)
        print(f"\n== {run} ==")
        for line in diagnose(hist, a.get("label_smoothing", 0.0), m.get("num_classes", 70)):
            print("  " + line)
    axes[0].set(title="loss (plain CE): train vs valid", xlabel="epoch", ylabel="cross-entropy", yscale="log")
    axes[1].set(title="validation top-1 accuracy (%)", xlabel="epoch", ylim=(None, 100.5))
    axes[2].set(title="learning rate (backbone)", xlabel="epoch", yscale="log")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = args.out or str(RUNS_ROOT / args.runs[0] / "curves.png")
    fig.savefig(out, dpi=110)
    print("\nsaved ->", out)


if __name__ == "__main__":
    main()
