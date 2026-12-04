"""Streamlit demo: upload a dog photo -> breed prediction and (first-pass) breed makeup.

  streamlit run app.py
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st
import torch

from dogdata import RUNS_ROOT
from engine import get_device, load_checkpoint
from predict import (MIN_SHARE, MODELS, breed_makeup, default_run, nice, open_photo, predict_probs, purity_verdict,
                     top_k)

st.set_page_config(page_title="What breed is that?", page_icon="🐕", layout="centered")

HIDDEN_RUNS = {"smoke", "sanity", "lr_search"}


@st.cache_resource(show_spinner="Loading model...")
def get_model(run: str):
    device = get_device()
    model, meta = load_checkpoint(run, device)
    return model.to(memory_format=torch.channels_last), meta, device


def available_runs() -> list[str]:
    """Trained runs on this machine: the README's models first, then any others."""
    found = [p.parent.name for p in RUNS_ROOT.glob("*/best.pt") if p.parent.name not in HIDDEN_RUNS]
    order = list(MODELS)
    return sorted(found, key=lambda r: (order.index(r) if r in order else len(order), r))


def run_label(run: str) -> str:
    name = f"{MODELS[run]}: {run}" if run in MODELS else run
    f = RUNS_ROOT / run / "metrics.json"
    if f.exists():
        m = json.loads(f.read_text())
        # the saved weights are the last epoch for --keep last runs, otherwise the best epoch
        last = m.get("args", {}).get("keep") == "last"
        acc = m["history"][-1]["valid_top1"] if last else m.get("best_valid_top1")
        if acc is not None:
            return f"{name}  (valid {acc * 100:.1f}%)"
    return name


st.title("🐕 What breed is that?")
runs = available_runs()
if not runs:
    st.error(f"No trained models found under {RUNS_ROOT}. Train one first: `python train.py --dataset smalldog`.")
    st.stop()

with st.sidebar:
    preferred = default_run()
    run = st.selectbox("Model", runs, index=runs.index(preferred) if preferred in runs else 0, format_func=run_label)
    min_share = st.slider("List a breed if the model gives it at least (%)", 1, 30, int(MIN_SHARE * 100),
                          help="Everything below this is added up as 'Other / not sure'.") / 100
    pure_thr = st.slider("Call it 'pure-bred' above", 0.50, 0.99, 0.75, 0.01)
    st.caption("Percentages are the model's confidence, not measured ancestry. Mixed-breed output is a first-pass "
               "estimate: the mix-aware models are trained on synthetic blends of two breed photos, not on "
               "DNA-tested mixed-breed dogs.")

model, meta, device = get_model(run)
classes = meta["classes"]

upload = st.file_uploader("Upload a photo of a dog", type=["jpg", "jpeg", "png", "webp"])
if upload is None:
    st.info(f"Model trained on {len(classes)} breeds ({meta['dataset']}, {meta['backbone']}).")
    st.stop()

img = open_photo(upload)
st.image(img, width="stretch")
probs = predict_probs(model, meta, img, device)

verdict = purity_verdict(probs, pure_thr)
best, p_best = top_k(probs, classes, 1)[0]
if verdict == "pure-bred":
    st.success(f"**{nice(best)}** - {p_best * 100:.0f}% confident (looks pure-bred)")
else:
    st.warning(f"Best guess **{nice(best)}** at only {p_best * 100:.0f}% - this may be a mixed-breed dog")

st.subheader("Breed makeup (model confidence)")
breeds, other = breed_makeup(probs, classes, min_share=min_share)
rows = breeds + ([("Other / not sure", other)] if other >= 0.5 else [])
st.dataframe(pd.DataFrame(rows, columns=["breed", "confidence %"]).round(0).astype({"confidence %": int}),
             hide_index=True, width="stretch")

st.subheader("Top 5 predictions")
top = pd.DataFrame([(nice(c), p) for c, p in top_k(probs, classes, 5)], columns=["breed", "probability"])
st.bar_chart(top.set_index("breed"), width="stretch")
