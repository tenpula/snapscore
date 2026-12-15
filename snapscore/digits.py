"""Independent local digit recognizer used only as a second opinion for OCR.

A small multilayer perceptron (numpy only) classifies one glyph as a digit 0-9 or "not a digit".
It never decides anything alone: a digit reading from the OCR engine is accepted automatically only
when this model agrees with it, and a letter/symbol reading that this model sees as a digit
(o vs 0, / vs 1, ...) goes to a person. Without a model file the OCR works as before.

Training data: handwritten digits from the public MNIST training split (anonymous writers) plus
digits and symbols rendered from local fonts. Nothing is downloaded at runtime.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

NOT_DIGIT = 10
SYMBOLS = "+-=()/.,xyzabcmkgsxXCMKN*^[]|<>"  # rendered as the "not a digit" class


def normalize(mask: np.ndarray) -> np.ndarray:
    """Binary/grey glyph (ink > 0) -> 28x28 float in [0,1], MNIST convention: longest side 20 px,
    centred by centre of mass."""
    m = np.asarray(mask, dtype=np.float64)
    if m.max() <= 0:
        return np.zeros((28, 28))
    m = m / m.max()
    ys, xs = np.where(m > 0.1)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    img = Image.fromarray((m * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    out = np.zeros((28, 28))
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = np.asarray(img, dtype=np.float64) / 255
    cy, cx = ndimage.center_of_mass(out)
    return ndimage.shift(out, (14 - cy, 14 - cx), order=1, mode="constant")


class DigitModel:
    def __init__(self, params: dict, digest: str):
        self.p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        self.digest = digest

    @classmethod
    def load(cls, path: str) -> "DigitModel":
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:12]
        with np.load(path) as d:
            return cls({k: d[k] for k in d.files}, digest)

    def probs(self, glyphs: list[np.ndarray]) -> np.ndarray:
        x = np.stack([normalize(g).reshape(-1) for g in glyphs])
        return _forward(self.p, x)[-1]


def _forward(p, x):
    h1 = np.maximum(0, x @ p["w1"] + p["b1"])
    h2 = np.maximum(0, h1 @ p["w2"] + p["b2"])
    z = h2 @ p["w3"] + p["b3"]
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return h1, h2, e / e.sum(axis=1, keepdims=True)


def _rendered(fonts, n, rng: random.Random):
    """Font-rendered digits and symbols with small random rotation/thickness."""
    xs, ys = [], []
    chars = [(str(d), d) for d in range(10)] + [(c, NOT_DIGIT) for c in SYMBOLS]
    for _ in range(n):
        ch, label = rng.choice(chars)
        size = rng.randint(28, 60)
        font = ImageFont.truetype(rng.choice(fonts), size)
        img = Image.new("L", (size * 2, size * 2), 0)
        ImageDraw.Draw(img).text((size * 0.4, size * 0.3), ch, font=font, fill=255)
        img = img.rotate(rng.uniform(-12, 12), resample=Image.BILINEAR)
        a = np.asarray(img, dtype=np.float64)
        if rng.random() < 0.4:
            a = ndimage.grey_dilation(a, size=(3, 3))
        if a.max() > 0:
            xs.append(normalize(a).reshape(-1))
            ys.append(label)
    return xs, ys


def train(mnist_npz: str, out_path: str, fonts: list[str], epochs=8, seed=0) -> dict:
    """Train deterministically and write the weights to out_path. Returns held-out accuracies."""
    rng = random.Random(seed)
    npr = np.random.default_rng(seed)
    with np.load(mnist_npz) as d:
        xtr, ytr, xte, yte = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    X = [normalize(a).reshape(-1) for a in xtr]
    Y = list(ytr.astype(int))
    rx, ry = _rendered(fonts, 30000, rng)
    X, Y = np.array(X + rx), np.array(Y + ry)
    sizes = (784, 256, 128, 11)
    p = {"w1": npr.normal(0, np.sqrt(2 / sizes[0]), sizes[:2]), "b1": np.zeros(sizes[1]),
         "w2": npr.normal(0, np.sqrt(2 / sizes[1]), sizes[1:3]), "b2": np.zeros(sizes[2]),
         "w3": npr.normal(0, np.sqrt(2 / sizes[2]), sizes[2:]), "b3": np.zeros(sizes[3])}
    lr, bs = 0.05, 128
    for ep in range(epochs):
        order = npr.permutation(len(X))
        for i in range(0, len(X), bs):
            idx = order[i:i + bs]
            x, y = X[idx], Y[idx]
            h1, h2, pr = _forward(p, x)
            g = pr.copy()
            g[np.arange(len(y)), y] -= 1
            g /= len(y)
            gw3, gb3 = h2.T @ g, g.sum(0)
            g2 = (g @ p["w3"].T) * (h2 > 0)
            gw2, gb2 = h1.T @ g2, g2.sum(0)
            g1 = (g2 @ p["w2"].T) * (h1 > 0)
            gw1, gb1 = x.T @ g1, g1.sum(0)
            for k, gr in (("w1", gw1), ("b1", gb1), ("w2", gw2), ("b2", gb2), ("w3", gw3), ("b3", gb3)):
                p[k] -= lr * gr
        lr *= 0.7
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **p)
    m = DigitModel.load(out_path)
    te = m.probs(list(xte)).argmax(1)
    vx, vy = _rendered(fonts, 3000, random.Random(seed + 1))
    vp = _forward(m.p, np.array(vx))[-1].argmax(1)
    return {"mnist_test_accuracy": float((te == yte).mean()), "rendered_heldout_accuracy": float((vp == np.array(vy)).mean()),
            "model": out_path, "sha256_12": m.digest}


_MODEL: DigitModel | None = None
_LOADED = False


def model() -> DigitModel | None:
    """The configured model (SNAPSCORE_DIGIT_MODEL), or None."""
    global _MODEL, _LOADED
    if not _LOADED:
        path = os.environ.get("SNAPSCORE_DIGIT_MODEL")
        _MODEL = DigitModel.load(path) if path and os.path.exists(path) else None
        _LOADED = True
    return _MODEL
