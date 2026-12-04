"""Find resized or cropped copies of a photo - the duplicates a byte-for-byte check misses.

smalldog turned out to contain many Stanford Dogs photos saved again at another size or cropped to the
dog, so "the other dataset" was not independent. Each photo is reduced to small grey thumbnails (whole,
centre square and, when there is a bounding box, three crops around the dog); two photos count as copies
when a thumbnail of one is almost identical to a thumbnail of the other. Some tight crops slip through,
so counts are a lower bound; a few innocent look-alikes (plain backgrounds) are counted too.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

N = 32
SIMILARITY = 0.85  # correlation between two thumbnails; chosen by looking at matched pairs


def _thumb(im: Image.Image) -> np.ndarray:
    v = np.asarray(im.resize((N, N), Image.BILINEAR), dtype=np.float32).ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def _views(sample) -> np.ndarray:
    with Image.open(sample.path) as f:
        im = f.convert("L")
    w, h = im.size
    side = min(w, h)
    boxes = [(0, 0, w, h), ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)]
    if sample.bbox:
        x0, y0, x1, y1 = sample.bbox
        mx, my, s = (x1 - x0) // 10, (y1 - y0) // 10, max(x1 - x0, y1 - y0)
        sx = min(max(0, (x0 + x1 - s) // 2), max(0, w - s))
        sy = min(max(0, (y0 + y1 - s) // 2), max(0, h - s))
        boxes += [(x0, y0, x1, y1), (x0 - mx, y0 - my, x1 + mx, y1 + my), (sx, sy, sx + s, sy + s)]
    else:
        boxes += [(0, 0, w, h)] * 3
    return np.stack([_thumb(im.crop((max(0, a), max(0, b), min(w, c), min(h, d)))) for a, b, c, d in boxes])


def thumbnails(samples) -> np.ndarray:
    """(photos, 5, N*N). Each thumbnail is centred and unit length, so a dot product is a correlation."""
    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(_views, samples)))


def _probes(t: np.ndarray) -> list[np.ndarray]:
    """What is compared with every view of another photo: the whole photo, its centre square, its mirror image."""
    return [t[:, 0], t[:, 1], t[:, 0].reshape(-1, N, N)[:, :, ::-1].reshape(len(t), -1)]


def best_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each photo of `a` (as thumbnails), its highest similarity to any photo of `b`, matched both ways round."""
    best = np.full(len(a), -1.0, dtype=np.float32)
    views = b.reshape(-1, N * N).T
    for probe in _probes(a):
        for i in range(0, len(a), 256):
            best[i:i + 256] = np.maximum(best[i:i + 256], (probe[i:i + 256] @ views).max(axis=1))
    views = a.reshape(-1, N * N).T
    back = np.full(views.shape[1], -1.0, dtype=np.float32)
    for probe in _probes(b):
        for i in range(0, len(b), 256):
            back = np.maximum(back, (probe[i:i + 256] @ views).max(axis=0))
    return np.maximum(best, back.reshape(len(a), -1).max(axis=1))


def has_copy(samples, others, threshold: float = SIMILARITY) -> list[bool]:
    """For each of `samples`: is there a copy of it (identical, resized or cropped) among `others`?"""
    if not samples or not others:
        return [False] * len(samples)
    return (best_similarity(thumbnails(samples), thumbnails(others)) >= threshold).tolist()
