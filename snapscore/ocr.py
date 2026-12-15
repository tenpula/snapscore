"""Answer recognition with a local OCR engine (Tesseract, run as a subprocess).

The recognizer sees only the cropped answer image. It never receives the
answer key, so recognition cannot be steered toward the correct answer.
Outcomes are kept distinct: recognized / blank / unreadable / uncertain.
Low confidence never silently becomes a final answer.

For mathematical answers the line is segmented into glyphs (connected
components), each glyph is classified separately (one Tesseract process per
answer, one "page" per glyph) and the layout (raised, smaller glyphs =
exponents; wide gaps = spaces) is reconstructed deterministically. This gives
a confidence for every character, so a single doubtful character (e.g. 1 vs 7)
makes the whole answer "uncertain".
"""
from __future__ import annotations

import itertools

import os
import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

from . import digits
from .engine import R_BLANK, R_OK, R_UNCERTAIN, R_UNREADABLE
from .mathexpr import MathParseError, parse

BLANK_PIXELS = 30        # fewer dark pixels than this: nothing written
# faint marks, relative to the crop's own paper level (measured on synthetic scans: blank boxes 0
# pixels, faint strokes 92-127 at delta 10; marks not covered by recognized writing <= 12 at delta 14)
FAINT_PIXELS = 20
FAINT_DELTA = 10      # grey levels below the paper that count as a (faint) mark
LEFTOVER_DELTA = 14   # same, for marks left over next to dark writing
CONF_OK = 85.0           # every character must reach this to be accepted
CONF_UNREADABLE = 30.0
VOTES_REQUIRED = 6        # of 6 distorted variants must give the same character
MIN_MARGIN = 30.0         # top choice must beat any different character by this much
MAX_GLYPHS = 60
MATH_CHARS = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-*/^()=.,[]|")
# letters whose upper and lower case differ (almost) only in size
CASE_BY_SIZE = set("cosuvwxzCOSUVWXZ")
CASE_LOWER_SURE, CASE_UPPER_SURE = 0.75, 1.3  # height / digit height, see _recognize_math
MAX_CASE_DOUBTS = 3
DIGIT_LOOKALIKES = set("oOlI|/zZsSbgqB")  # letters/symbols a handwritten digit may be read as
DIGIT_AGREE_P = 0.8
MATH_KINDS = {"expression", "numeric", "quantity", "equation", "solution_set", "vector", "matrix"}
ENGINE = "tesseract-glyph-1"


def available() -> bool:
    return shutil.which("tesseract") is not None


def _env():
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "OMP_THREAD_LIMIT": "1"}


def _tsv_words(tsv: str):
    """[(page, text, conf)] from Tesseract TSV output."""
    out = []
    for line in tsv.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) == 12 and cols[11].strip():
            try:
                out.append((int(cols[1]), cols[11].strip(), float(cols[10])))
            except ValueError:
                pass
    return out


def _run(images: list[Image.Image], lang: str, psm: int, fmt: str, extra=(), timeout=60) -> str:
    with tempfile.TemporaryDirectory(prefix="ocr-", dir=os.environ.get("SNAPSCORE_TMP")) as td:
        paths = []
        for i, im in enumerate(images):
            p = os.path.join(td, f"{i:03d}.png")
            im.save(p)
            paths.append(p)
        listfile = os.path.join(td, "list.txt")
        with open(listfile, "w") as f:
            f.write("\n".join(paths) + "\n")
        r = subprocess.run(["tesseract", listfile, "stdout", "-l", lang, "--psm", str(psm), *extra, fmt],
                           capture_output=True, text=True, timeout=timeout, env=_env(), check=False)
    return r.stdout


def _tesseract_pages(images: list[Image.Image], lang: str, psm: int, timeout=60):
    return _tsv_words(_run(images, lang, psm, "tsv", timeout=timeout))


class _HocrChoices(HTMLParser):
    """Collect, per page, the word text and the LSTM alternatives per timestep."""

    def __init__(self):
        super().__init__()
        self.pages: dict[int, dict] = {}
        self.page = 0
        self.mode = None
        self.cur_conf = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls, title, ident = a.get("class", ""), a.get("title", ""), a.get("id", "")
        if cls == "ocr_page":
            self.page += 1
            self.pages[self.page] = {"text": "", "steps": []}
        elif cls == "ocrx_word":
            self.mode = "word"
        elif cls == "ocrx_cinfo" and ident.startswith("lstm_choices"):
            self.pages[self.page]["steps"].append([])
            self.mode = None
        elif cls == "ocrx_cinfo" and ident.startswith("choice"):
            m = re.search(r"x_confs ([0-9.]+)", title)
            self.cur_conf = float(m.group(1)) if m else 0.0
            self.mode = "choice"

    def handle_endtag(self, tag):
        if self.mode == "choice":
            self.mode = None

    def handle_data(self, data):
        if self.mode == "word" and data.strip():
            self.pages[self.page]["text"] += data.strip()
        elif self.mode == "choice" and data:
            self.pages[self.page]["steps"][-1].append((data, self.cur_conf))


def _same(a: str, b: str) -> bool:
    return a == b or (a.lower() == b.lower() and a in CASE_BY_SIZE and b in CASE_BY_SIZE)


def _classify_glyphs(images: list[Image.Image]):
    """Per glyph: (text, top confidence, margin to the best different alternative)."""
    parser = _HocrChoices()
    parser.feed(_run(images, "eng", 10, "hocr", extra=("-c", "lstm_choice_mode=2")))
    out = []
    for i in range(1, len(images) + 1):
        page = parser.pages.get(i)
        if not page or not page["text"] or not page["steps"]:
            out.append(("", 0.0, 0.0))
            continue
        top_conf, margin, chars = 100.0, 100.0, []
        for step in page["steps"]:
            if not step:
                continue
            best_char, best = step[0]
            # competitors that could not appear in a math answer are irrelevant
            alt = max((c for ch, c in step[1:] if not _same(ch, best_char) and ch in MATH_CHARS), default=0.0)
            top_conf, margin = min(top_conf, best), min(margin, best - alt)
            if not chars or not _same(chars[-1], best_char):
                chars.append(best_char)
        out.append(("".join(chars), top_conf, margin))
    return out


def _prepare(crop: Image.Image) -> Image.Image:
    g = crop.convert("L")
    bbox = ImageOps.invert(g).point(lambda v: 255 if v > 90 else 0).getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        g = g.crop((max(0, x0 - 6), max(0, y0 - 6), min(g.width, x1 + 6), min(g.height, y1 + 6)))
    g = ImageOps.expand(g, border=20, fill=255)
    if g.height < 60:
        g = g.resize((g.width * 2, g.height * 2), Image.LANCZOS)
    return g


def segment(img: Image.Image):
    """Split one line of writing into glyphs with layout information."""
    a = np.asarray(img.convert("L"))
    lab, _ = ndimage.label(a < 170, structure=np.ones((3, 3)))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or (lab[sl] == i).sum() < 6:
            continue
        comps.append([sl[1].start, sl[1].stop, sl[0].start, sl[0].stop, [i]])
    comps.sort()
    glyphs = []
    for c in comps:  # merge vertically stacked parts ('=', 'i', ...)
        if glyphs:
            m = glyphs[-1]
            overlap = min(m[1], c[1]) - max(m[0], c[0])
            # stacked parts of one character ('=', 'i') are centred on each other; a superscript that
            # merely overlaps a slanted letter is not
            offset = abs((m[0] + m[1]) - (c[0] + c[1])) / 2
            if overlap > 0.4 * min(m[1] - m[0], c[1] - c[0]) and offset < 0.3 * max(m[1] - m[0], c[1] - c[0]):
                m[5].append(tuple(c[:4]))
                m[0], m[1] = min(m[0], c[0]), max(m[1], c[1])
                m[2], m[3] = min(m[2], c[2]), max(m[3], c[3])
                m[4] += c[4]
                continue
        glyphs.append(c + [[tuple(c[:4])]])
    if not glyphs:
        return a, lab, [], 0.0, 0.0
    hmax = max(g[3] - g[2] for g in glyphs)
    tall = [g for g in glyphs if g[3] - g[2] > 0.5 * hmax]
    h = float(np.percentile([g[3] - g[2] for g in tall], 75))
    base = float(np.median([g[3] for g in tall]))
    out = []
    for g in glyphs:
        gh = g[3] - g[2]
        sup = g[3] < base - 0.45 * h and 0.25 * h < gh < 0.85 * h
        out.append({"x0": g[0], "x1": g[1], "y0": g[2], "y1": g[3], "ids": g[4], "sup": bool(sup), "bars": g[5]})
    return a, lab, out, h, base


def _glyph_image(a, lab, g, h, base):
    top = base - h
    if g["sup"]:
        y0, y1 = g["y0"], g["y1"]
    else:
        y0, y1 = int(max(0, min(g["y0"], top - 0.3 * h))), int(max(g["y1"], base + 0.3 * h))
    region = a[y0:y1, g["x0"]:g["x1"]].copy()
    region[~np.isin(lab[y0:y1, g["x0"]:g["x1"]], g["ids"])] = 255
    im = Image.fromarray(region)
    if g["sup"]:
        s = h / max(1, g["y1"] - g["y0"])
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    return ImageOps.expand(im, border=max(8, int(h * 0.4)), fill=255)


def _punctuation(g, h, base):
    """Classify small marks by geometry alone (isolated dots are ambiguous to OCR).

    Returns None whenever the shape is not clearly one of the marks below.
    """
    gh, gw = g["y1"] - g["y0"], g["x1"] - g["x0"]
    if g["sup"] or gw == 0:
        return None
    if len(g["ids"]) == 2 and "bars" in g:
        (a0, a1, b0, b1), (c0, c1, d0, d1) = g["bars"]  # (x0, x1, y0, y1) of each part
        flat = all((x1 - x0) > 2.5 * (y1 - y0) and (y1 - y0) < 0.2 * h for x0, x1, y0, y1 in g["bars"])
        similar = abs((a1 - a0) - (c1 - c0)) < 0.3 * max(a1 - a0, c1 - c0)
        stacked = min(b1, d1) <= max(b0, d0) and abs((g["y0"] + g["y1"]) / 2 - (base - 0.45 * h)) < 0.2 * h
        if flat and similar and stacked and gh < 0.6 * h:
            return "="
        return None
    if len(g["ids"]) != 1:
        return None
    aspect = gh / gw
    if gh < 0.22 * h and 0.7 <= aspect <= 1.35:
        if abs(g["y1"] - base) < 0.1 * h:
            return "."
        if abs((g["y0"] + g["y1"]) / 2 - (base - 0.45 * h)) < 0.12 * h:
            return "*"
    if gh < 0.4 * h and aspect >= 1.6 and g["y0"] > base - 0.35 * h and g["y1"] > base:
        return ","
    if gw > 2.5 * gh and gh < 0.25 * h and abs((g["y0"] + g["y1"]) / 2 - (base - 0.45 * h)) < 0.2 * h:
        return "-"
    return None


def _variants(im: Image.Image) -> list[Image.Image]:
    """Fixed, mild distortions used to test whether a reading is stable.

    Stretching changes aspect ratio, which is what separates 0 from O, so
    stretched variants are compared modulo 0/O/o.
    """
    return [im,
            im.rotate(-4, resample=Image.BICUBIC, fillcolor=255, expand=True),
            im.rotate(4, resample=Image.BICUBIC, fillcolor=255, expand=True),
            im.filter(ImageFilter.MinFilter(3)),
            # stretched variants: compared modulo 0/O/o (see _agree)
            im.resize((max(1, int(im.width * 1.25)), im.height), Image.LANCZOS),
            im.resize((max(1, int(im.width * 0.8)), im.height), Image.LANCZOS)]


STRETCHED = (4, 5)
ROUND = set("0Oo")


def _agree(variant: int, t: str, text: str) -> bool:
    if len(t) != len(text):
        return False
    for x, y in zip(t, text):
        if _same(x, y) or (variant in STRETCHED and x in ROUND and y in ROUND):
            continue
        return False
    return True


SEVEN_FLAG_INK = 0.18


def _seven_has_flag(lab, g) -> bool:
    """A '7' has nothing below the left end of its top bar. Ink there is a '1'-style flag:
    the glyph may be a 1, so the reading must not be accepted automatically."""
    m = np.isin(lab[g["y0"]:g["y1"], g["x0"]:g["x1"]], g["ids"])
    hh, ww = m.shape
    region = m[int(0.15 * hh):int(0.4 * hh), :max(1, int(0.35 * ww))]
    return region.size > 0 and float(region.mean()) > SEVEN_FLAG_INK


def _recognize_math(img: Image.Image):
    a, lab, glyphs, h, base = segment(img)
    if not glyphs:
        return "", 0.0, "文字を検出できない", []
    if len(glyphs) > MAX_GLYPHS:
        return "", 0.0, "文字数が多すぎる", []
    base_imgs = [_glyph_image(a, lab, g, h, base) for g in glyphs]
    batch = []
    for im in base_imgs:
        batch += _variants(im)
    flat = _classify_glyphs(batch)
    nv = len(flat) // len(glyphs)
    results = []
    for k in range(len(glyphs)):
        votes = flat[k * nv:(k + 1) * nv]
        text, conf, margin = votes[0]
        agree = sum(1 for v, (t, _, _) in enumerate(votes) if _agree(v, t, text))
        if agree < VOTES_REQUIRED:
            margin = min(margin, 0.0)  # the reading flips under tiny distortions: ambiguous
        else:  # stable, but the runner-up must also stay clearly behind on average
            margin = min(margin, sum(m for _, _, m in votes) / len(votes))
        results.append((text, conf, margin))
    # second opinion on digits from an independent local model (if configured): a digit is accepted
    # only when both agree, and a letter/symbol that the model sees as a digit goes to a person
    second = {}
    dm = digits.model()
    if dm is not None:
        idx = [k for k, (t, _, _) in enumerate(results) if len(t) == 1 and (t.isdigit() or t in DIGIT_LOOKALIKES)]
        if idx:
            ink = 255.0 - a.astype(np.float64)
            masks = []
            for k in idx:
                g = glyphs[k]
                m = np.isin(lab[g["y0"]:g["y1"], g["x0"]:g["x1"]], g["ids"])
                masks.append(ink[g["y0"]:g["y1"], g["x0"]:g["x1"]] * m)
            for k, pr in zip(idx, dm.probs(masks)):
                second[k] = (int(pr.argmax()), float(pr.max()))
    # reference height for deciding letter case: digits / unambiguous capitals
    refs = [g["y1"] - g["y0"] for g, (t, _, _) in zip(glyphs, results)
            if len(t) == 1 and not g["sup"] and (t.isdigit() or (t.isupper() and t not in CASE_BY_SIZE))]
    ref = float(np.median(refs)) if refs else None
    chars, confs, notes, doubtful = [], [], [], []
    for i, (g, (text, conf, margin)) in enumerate(zip(glyphs, results), start=1):
        mark = _punctuation(g, h, base)
        if mark:
            text, conf, margin = mark, 95.0, 100.0
        if not text:
            return "", 0.0, f"{i} 文字目を認識できない", []
        if margin < MIN_MARGIN:
            conf = min(conf, CONF_OK - 1)
            notes.append(f"{i} 文字目が曖昧 ({text})")
        elif text == "7" and _seven_has_flag(lab, g):
            conf = min(conf, CONF_OK - 1)
            notes.append(f"{i} 文字目が 1 と 7 のどちらか判別できない")
        if i - 1 in second and not mark:
            label, p = second[i - 1]
            if text.isdigit() and (label != int(text) or p < DIGIT_AGREE_P):
                conf = min(conf, CONF_OK - 1)
                notes.append(f"{i} 文字目: 2 つの認識器の読みが一致しない ({text} / "
                             f"{'数字以外' if label == digits.NOT_DIGIT else label})")
            elif not text.isdigit() and label != digits.NOT_DIGIT and p >= 0.5:
                conf = min(conf, CONF_OK - 1)
                notes.append(f"{i} 文字目: 文字 {text} とも数字 {label} とも読める")
        if len(text) == 1 and text in CASE_BY_SIZE:
            # x/X, c/C ... differ only in size. Measured height ratios to digits: print lowercase
            # 0.62-0.88, uppercase 0.94-1.13; handwriting-like 0.5-1.2 vs 0.6-1.4. Only clear cases are
            # decided; otherwise the other case is kept as an explicit alternative reading.
            r = None if ref is None else (g["y1"] - g["y0"]) * (1 if not g["sup"] else 0.6) / ref
            if r is not None and r < CASE_LOWER_SURE:
                text = text.lower()
            elif r is not None and r > CASE_UPPER_SURE:
                text = text.upper()
            else:
                text = text.upper() if r is not None and r > 0.9 else text.lower()
                doubtful.append(len(chars))
                notes.append(f"{i} 文字目の大文字/小文字は大きさだけでは確定できない")
        if not all(c in MATH_CHARS for c in text):
            notes.append("数式に使えない文字を含む")
            conf = min(conf, CONF_OK - 1)
        chars.append((g, text))
        confs.append(conf)
    alternatives = []
    if len(doubtful) > MAX_CASE_DOUBTS:
        confs.append(CONF_OK - 1)
        notes.append("大文字/小文字を確定できない文字が多すぎる")
    elif doubtful:
        for flips in itertools.product([False, True], repeat=len(doubtful)):
            if any(flips):
                alt = list(chars)
                for k, flip in zip(doubtful, flips):
                    if flip:
                        alt[k] = (alt[k][0], alt[k][1].swapcase())
                alternatives.append(" ".join(_layout_text(alt, h).split()))
    return _layout_text(chars, h), min(confs), "; ".join(notes), alternatives


def _layout_text(chars, h):
    out = []
    prev = None
    for g, text in chars:
        if prev is not None and g["x0"] - prev["x1"] > 0.55 * h and not g["sup"]:
            out.append(" ")
        if g["sup"]:
            if prev is not None and prev["sup"] and out and out[-1].startswith("^"):
                out[-1] = out[-1] + text
            else:
                out.append("^" + text)
        else:
            out.append(text)
        prev = g
    return "".join(f"^({p[1:]})" if p.startswith("^") and len(p) > 2 else p for p in out)


def recognize(crop: Image.Image, kind: str | None) -> dict:
    """Return {status, text, confidence, ink, engine[, note]}."""
    a = np.asarray(crop.convert("L"), dtype=np.float32)
    dark = int(ndimage.binary_opening(a < 140, structure=np.ones((2, 2))).sum())
    # faint marks: anything clearly darker than this crop's own paper after light smoothing
    smooth = ndimage.gaussian_filter(a, 1.0)
    paper = np.median(smooth)
    light = int(ndimage.binary_opening(smooth < paper - FAINT_DELTA, structure=np.ones((2, 2))).sum())
    marks = ndimage.binary_opening(smooth < paper - LEFTOVER_DELTA, structure=np.ones((2, 2)))
    dm = digits.model()
    res = {"ink": dark, "engine": ENGINE + (f"+digits-{dm.digest}" if dm else ""), "text": "", "confidence": None}
    if dark < BLANK_PIXELS:
        if light >= FAINT_PIXELS:
            return {**res, "status": R_UNCERTAIN, "note": "薄い筆跡"}
        return {**res, "status": R_BLANK}
    if kind == "manual":
        # written work is evaluated by a person from the image itself
        return {**res, "status": R_OK, "text": "[記述解答: 画像を参照]"}
    if not available():
        return {**res, "status": R_UNREADABLE, "engine": "none", "note": "OCR エンジンがありません"}
    # marks too light for the recognizer (e.g. a faint superscript) would silently vanish from the
    # reading: if any visible mark is not part of the dark writing, a person has to look
    lab, n = ndimage.label(a < 170, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(a), lab, range(1, n + 1)) if n else np.zeros(0)
    writing = ndimage.binary_dilation(np.isin(lab, 1 + np.flatnonzero(sizes >= 6)), iterations=4)
    if int((marks & ~writing).sum()) >= FAINT_PIXELS:
        return {**res, "status": R_UNCERTAIN, "note": "読み取れない薄い筆跡が含まれている"}
    img = _prepare(crop)
    note, alternatives = "", []
    if kind in MATH_KINDS:
        text, conf, note, alternatives = _recognize_math(img)
    else:
        words = _tesseract_pages([img], "jpn+eng" if kind in ("choice", "text") else "eng",
                                 7 if crop.height < 200 else 6)
        text = " ".join(t for _, t, _ in words)
        conf = min((c for _, _, c in words), default=0.0)
    text = " ".join(text.split())
    res.update(text=text, confidence=round(conf, 1))
    if note:
        res["note"] = note
    if alternatives:
        res["alternatives"] = alternatives
    if not text:
        return {**res, "status": R_UNREADABLE}
    if conf < CONF_UNREADABLE:
        return {**res, "status": R_UNREADABLE}
    if conf < CONF_OK:
        return {**res, "status": R_UNCERTAIN}
    if kind in MATH_KINDS and kind != "quantity":
        try:
            parse(text)
        except MathParseError:
            return {**res, "status": R_UNCERTAIN, "note": "数式として解釈できない"}
    return {**res, "status": R_OK}
