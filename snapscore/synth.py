"""Synthetic (artificial) data for development, tests and demos.

No real exam, student or answer data is used anywhere in development.
Filled answer sheets are simulated by drawing text onto the printed sheet and
then distorting the page like a scanner would (rotation, shift, noise).
"""
from __future__ import annotations

import io
import random
import re

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

from .sheets import ID_COL, ID_ROW, ID_X0, ID_Y0, pdf_to_images

FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
]
JP_FONT = "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"

QUESTION_PAPER = """数学・物理 確認テスト (人工データ)
問1 次の計算をせよ。
(1) 1/4 + 1/4 を計算せよ。 [5点]
(2) (x+1)^2 を展開せよ。 [5点]
(3) 3x + 1 = 7 を解け。 [5点]
問2 円周率の近似値を小数第2位まで求めよ。 [5点]
問3 長さ 1 m を表す量を答えよ。 [5点]
問4 次の中から素数をすべて選べ。 ア: 4 イ: 5 ウ: 9 エ: 7 [5点]
問5 x/x を簡単にせよ。 [5点]
問6 √2 が無理数であることを証明せよ。 [10点]
問7 ベクトル a = (1, 2), b = (3, 1) の和を求めよ。 [5点]
問8 f(x) = x^3 の導関数を求めよ。途中式も書くこと。 [5点]
"""

ANSWER_KEY = """模範解答
問1
(1) 1/2
(2) x^2+2x+1
(3) x = 2
問2 3.14 (許容誤差 ±0.01)
問3 1 m
問4 イ, エ
問5 1
問6 (証明略) 背理法による。
問7 (4, 3)
問8 3x^2
"""

# Student answer patterns used by the demo (item id -> text). "" = blank,
# "@scribble" = illegible strokes, "@faint" = a faint mark.
DEMO_STUDENTS = {
    "240001": {"1-1": "2/4", "1-2": "x^2+2x+1", "1-3": "x=2", "2": "3.145", "3": "100 cm",
               "4": "イ,エ", "5": "1", "6": "@proof", "7": "(4,3)", "8": "3x^2"},
    "240002": {"1-1": "1/2", "1-2": "(x+1)^2", "1-3": "x=3", "2": "3.20", "3": "1 kg",
               "4": "イ", "5": "x/x", "6": "", "7": "(4,4)", "8": "3x^2"},
    "240003": {"1-1": "0.5", "1-2": "x^2+2x+1", "1-3": "", "2": "3.14", "3": "1000 mm",
               "4": "エ,イ", "5": "1", "6": "@proof", "7": "(4,3)", "8": "x^3"},
    "240004": {"1-1": "@scribble", "1-2": "x^2+1", "1-3": "x=2", "2": "3.1", "3": "1 m",
               "4": "ア", "5": "1", "6": "@proof", "7": "(4,3)", "8": "3x^2"},
}


def _font(size, jp=False, rng=None):
    if jp:
        return ImageFont.truetype(JP_FONT, size)
    return ImageFont.truetype((rng or random).choice(FONTS), size)


def fill_page(page: Image.Image, layout: dict, page_no: int, student_id: str | None,
              answers: dict, rng: random.Random, ambiguous_bubble=False, style="print") -> Image.Image:
    img = page.convert("L").copy()
    d = ImageDraw.Draw(img)
    s = img.width / 210.0
    if student_id:
        for col, ch in enumerate(student_id):
            cx = (ID_X0 + col * ID_COL) * s
            cy = (ID_Y0 + 2 + int(ch) * ID_ROW + 1) * s
            r = 1.6 * s
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rng.randint(10, 60))
            d.text((cx - 1.5 * s, (ID_Y0 - 7.5) * s), ch, fill=30, font=_font(int(4 * s), rng=rng))
        if ambiguous_bubble:
            cx, cy = ID_X0 * s, (ID_Y0 + 2 + 9 * ID_ROW + 1) * s
            d.ellipse((cx - 1.6 * s, cy - 1.6 * s, cx + 1.6 * s, cy + 1.6 * s), fill=40)
    for iid, text in answers.items():
        box = layout["boxes"].get(iid)
        if not box or box["page"] != page_no or not text:
            continue
        x = (box["x"] + 3 + rng.uniform(0, 4)) * s
        y = (box["y"] + 3 + rng.uniform(0, 2)) * s
        if text == "@scribble":
            pts = [(x + rng.uniform(0, 30 * s), y + rng.uniform(0, 9 * s)) for _ in range(14)]
            d.line(pts, fill=20, width=max(2, int(0.5 * s)), joint="curve")
        elif text == "@faint":
            d.line([(x, y + 4 * s), (x + 3 * s, y + 4.3 * s)], fill=150, width=2)
        elif text == "@proof":
            f = _font(int(4.2 * s), jp=True)
            lines = ["√2 = p/q (既約) と仮定すると", "p^2 = 2q^2 より p は偶数 ...", "よって矛盾。"]
            for i, ln in enumerate(lines):
                d.text((x, y + i * 7 * s), ln, fill=25, font=f)
        elif text == "@ambiguous17":
            # a '1' with a long flag: deliberately between '1' and '7'
            w = max(3, int(0.6 * s))
            d.line([(x + 1.5 * s, y + 1 * s), (x + 4.5 * s, y + 1 * s)], fill=25, width=w)
            d.line([(x + 4.2 * s, y + 1 * s), (x + 3.0 * s, y + 9 * s)], fill=25, width=w)
            d.line([(x + 1.0 * s, y + 3.0 * s), (x + 4.2 * s, y + 1 * s)], fill=25, width=w)
        else:
            jp = any(ord(c) > 0x2E80 for c in text)
            size = int(rng.uniform(5.5, 6.5) * s)
            path = JP_FONT if jp else rng.choice(FONTS)
            if style in ("hand", "digits", "real") and not jp:
                draw_hand(img, x, y, text, path, size, rng, real_digits=style in ("digits", "real"))
            else:
                draw_math(d, x, y, text, ImageFont.truetype(path, size),
                          ImageFont.truetype(path, int(size * 0.62)), rng.randint(10, 50))
    return img


_DIGITS: dict | None = None


def load_handwritten_digits(path: str) -> None:
    """Use real handwritten digits (the public, anonymous MNIST test split, .npz as distributed by
    Keras) for every digit drawn with style="digits". Never needed at runtime; evaluation only."""
    global _DIGITS
    with np.load(path) as d:
        xs, ys = d["x_test"], d["y_test"]
    _DIGITS = {str(k): xs[ys == k] for k in range(10)}


def load_handwritten_letters(path: str) -> None:
    """Real handwritten letters (EMNIST ByClass test split, case-sensitive labels), as an .npz with
    `images` (N, 28, 28, upright) and `chars` (N,). Evaluation only."""
    global _LETTERS
    with np.load(path) as d:
        xs, cs = d["images"], d["chars"]
    _LETTERS = {c: xs[cs == c] for c in set(cs.tolist()) if c.isalpha()}


_LETTERS: dict | None = None


def _real_sample(ch):
    if ch.isdigit() and _DIGITS is not None:
        return _DIGITS[ch]
    if ch.isalpha() and _LETTERS is not None and ch in _LETTERS:
        return _LETTERS[ch]
    return None


def _handwritten_char(samples, ch, fs, font, rng):
    """One real handwritten sample, scaled to the size of the font's own glyph for ch (so a lowercase
    x keeps its x-height) and placed where the font would put it."""
    sample = samples[rng.randrange(len(samples))]
    ink = 255 - sample.astype(np.float32)  # white on black in the datasets
    ys, xs = np.where(sample > 40)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    b = font.getbbox(ch)
    h = max(2, b[3] - b[1])
    w = max(2, int(round(ink.shape[1] * h / ink.shape[0])))
    glyph = Image.fromarray(np.clip(ink, 0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)
    g = Image.new("L", (fs * 2, fs * 2), 255)
    g.paste(glyph, (int(fs * 0.4 + b[0]), int(fs * 0.3 + b[1])))
    return g, w + b[0] + fs * 0.12


def draw_hand(img: Image.Image, x, y, text, path, size, rng: random.Random, real_digits=False):
    """Handwriting-like rendering (simulated, not real handwriting): every character gets its own
    size, tilt and baseline; the whole answer is slanted, elastically deformed and drawn with a
    varying pen width."""
    pw, ph = int(size * (len(text) + 4)), int(size * 2.4)
    patch = Image.new("L", (pw, ph), 255)
    pd = ImageDraw.Draw(patch)
    cx, top = size * 0.5, size * 0.6
    for m in re.finditer(r"\^(\([^)]*\)|[0-9a-z])|([^^])", text):
        sup = m.group(1) is not None
        for ch in (m.group(1).strip("()") if sup else m.group(2)):
            fs = int(size * (0.62 if sup else 1.0) * rng.uniform(0.85, 1.15))
            font = ImageFont.truetype(path, fs)
            samples = _real_sample(ch) if real_digits else None
            if samples is not None:
                g, adv = _handwritten_char(samples, ch, fs, font, rng)
            else:
                g = Image.new("L", (fs * 2, fs * 2), 255)
                ImageDraw.Draw(g).text((fs * 0.4, fs * 0.3), ch, font=font, fill=0)
                g = g.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC, fillcolor=255)
                adv = pd.textlength(ch, font=font)
            dy = rng.uniform(-0.08, 0.08) * size - (0.22 * size if sup else 0)
            patch.paste(ImageChops.darker(patch.crop((int(cx - fs * 0.4), int(top + dy - fs * 0.3),
                                                      int(cx + fs * 1.6), int(top + dy + fs * 1.7))), g),
                        (int(cx - fs * 0.4), int(top + dy - fs * 0.3)))
            cx += adv * rng.uniform(0.95, 1.25) + 1
    if real_digits:  # real handwriting needs no simulated distortion
        _paste_ink(img, patch, x, y, size, rng)
        return
    shear = rng.uniform(-0.25, 0.1)
    patch = patch.transform(patch.size, Image.AFFINE, (1, shear, -shear * ph / 2, 0, 1, 0),
                            resample=Image.BICUBIC, fillcolor=255)
    a = np.asarray(patch, dtype=np.float32)
    r = np.random.default_rng(rng.randint(0, 2**31))
    alpha, sigma = size * 0.045, size * 0.35  # displacement (std, px) and smoothness of the field
    dx, dy = (ndimage.gaussian_filter(r.uniform(-1, 1, a.shape), sigma) for _ in range(2))
    dx, dy = dx / (dx.std() + 1e-9) * alpha, dy / (dy.std() + 1e-9) * alpha
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    a = ndimage.map_coordinates(a, [yy + dy, xx + dx], order=1, mode="nearest")
    patch = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:  # thicker pen
        patch = patch.filter(ImageFilter.MinFilter(3))
    _paste_ink(img, patch, x, y, size, rng)


def _paste_ink(img, patch, x, y, size, rng):
    ink = rng.randint(10, 60)
    patch = patch.point(lambda v: 255 - (255 - v) * (255 - ink) // 255)
    box = (int(x - size * 0.5), int(y - size * 0.6))
    region = img.crop((box[0], box[1], box[0] + patch.width, box[1] + patch.height))
    img.paste(ImageChops.darker(region, patch), box)


def draw_math(d, x, y, text, font, small, fill):
    """Draw linear text, rendering ^n / ^(..) as raised superscripts."""
    for m in re.finditer(r"\^(\([^)]*\)|[0-9a-z])|([^^]+)", text):
        if m.group(2):
            d.text((x, y), m.group(2), font=font, fill=fill)
            x += d.textlength(m.group(2), font=font) + 1
        else:
            sup = m.group(1).strip("()")
            d.text((x + 1, y - font.size * 0.22), sup, font=small, fill=fill)
            x += d.textlength(sup, font=small) + 3


def scanify(img: Image.Image, rng: random.Random, angle=None, quality="normal") -> Image.Image:
    """Simulate a scanner: slight rotation, shift, noise, blur."""
    angle = rng.uniform(-1.2, 1.2) if angle is None else angle
    out = img.rotate(angle, resample=Image.BICUBIC, fillcolor=245,
                     translate=(rng.uniform(-15, 15), rng.uniform(-15, 15)))
    if quality == "blurry":
        out = out.filter(ImageFilter.GaussianBlur(6))
    elif quality == "lowres":
        out = out.resize((out.width // 4, out.height // 4))
    else:
        out = out.filter(ImageFilter.GaussianBlur(0.6))
    arr = np.asarray(out, dtype=np.float32)
    arr = arr + np.random.default_rng(rng.randint(0, 2**31)).normal(0, 8, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out


def make_student_pdf(template_pdf: bytes, layout: dict, student_id: str | None, answers: dict,
                     seed: int, quality="normal", drop_pages=(), ambiguous_bubble=False,
                     style="print") -> bytes:
    """A scanned, filled answer sheet as a multi-page PDF of images."""
    rng = random.Random(seed)
    pages = pdf_to_images(template_pdf, dpi=200)
    scans = []
    for i, page in enumerate(pages, start=1):
        if i in drop_pages:
            continue
        filled = fill_page(page, layout, i, student_id, answers, rng, ambiguous_bubble, style)
        scans.append(scanify(filled, rng, quality=quality).convert("RGB"))
    buf = io.BytesIO()
    scans[0].save(buf, format="PDF", save_all=True, append_images=scans[1:], resolution=200)
    return buf.getvalue()
