"""Answer sheet layout, printing and scanning.

The system designs the answer sheet itself so that scanned pages can be
mapped back reliably: four corner fiducials for alignment, a binary page code
(exam code + page number + checksum), a bubble grid for the student number,
and one box per gradable item.

All coordinates are millimetres on an A4 page, origin top-left.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter, ImageOps

PAGE_W, PAGE_H = 210.0, 297.0
FID = 8.0
FIDUCIALS = [(10, 10), (192, 10), (10, 279), (192, 279)]  # top-left corners
FID_CENTERS = [(x + FID / 2, y + FID / 2) for x, y in FIDUCIALS]
BIT_Y, BIT_X0, BIT_PITCH, BIT_SIZE, N_BITS = 11.0, 30.0, 6.0, 4.0, 20
ID_X0, ID_Y0, ID_COL, ID_ROW, ID_R = 30.0, 40.0, 7.0, 5.0, 1.8
ANSWER_TOP, ANSWER_BOTTOM = 100.0, 272.0
BOX_X, BOX_W, LABEL_W = 18.0, 174.0, 22.0
RES = 8  # px per mm for the canonical (aligned) image, ~203 dpi


def exam_code(exam_id: str) -> int:
    return int(exam_id[:3], 16) & 0xFFF


def page_bits(code: int, page_no: int) -> list[int]:
    v = (code << 4) | (page_no & 0xF)
    check = sum((v >> (4 * i)) & 0xF for i in range(4)) & 0xF
    v = (v << 4) | check
    return [(v >> (N_BITS - 1 - i)) & 1 for i in range(N_BITS)]


def decode_bits(bits: list[int]):
    v = 0
    for b in bits:
        v = (v << 1) | b
    check = v & 0xF
    v >>= 4
    if sum((v >> (4 * i)) & 0xF for i in range(4)) & 0xF != check:
        return None
    return v >> 4, v & 0xF


def make_layout(exam_id: str, items: list[dict], id_digits: int = 6) -> dict:
    boxes = {}
    page, y = 1, ANSWER_TOP
    for it in items:
        h = float(it.get("box_height") or 18)
        if y + h > ANSWER_BOTTOM:
            page, y = page + 1, ANSWER_TOP
            if page > 15:
                raise ValueError("解答用紙が 15 ページを超えます")
        boxes[it["id"]] = {"page": page, "x": BOX_X + LABEL_W, "y": y, "w": BOX_W - LABEL_W, "h": h,
                           "label": it["label"]}
        y += h + 3
    return {"exam_code": exam_code(exam_id), "pages": page, "id_digits": id_digits, "boxes": boxes}


def _font():
    from reportlab.pdfbase import pdfmetrics
    for path in ("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
                 "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"):
        if os.path.exists(path):
            from reportlab.pdfbase.ttfonts import TTFont
            if "JP" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("JP", path))
            return "JP"
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5"))
    return "HeiseiKakuGo-W5"


def render_pdf(title: str, layout: dict) -> bytes:
    """Printable answer sheet (one copy per student)."""
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(PAGE_W * mm, PAGE_H * mm))
    c.setTitle("answer sheet")
    font = _font()
    Y = lambda y: (PAGE_H - y) * mm  # noqa: E731
    for p in range(1, layout["pages"] + 1):
        c.setFillGray(0)
        for x, y in FIDUCIALS:
            c.rect(x * mm, Y(y + FID), FID * mm, FID * mm, stroke=0, fill=1)
        for i, b in enumerate(page_bits(layout["exam_code"], p)):
            x = BIT_X0 + i * BIT_PITCH
            c.setLineWidth(0.6)
            c.rect(x * mm, Y(BIT_Y + BIT_SIZE), BIT_SIZE * mm, BIT_SIZE * mm, stroke=1, fill=b)
        c.setFont(font, 12)
        c.drawString(30 * mm, Y(24), f"{title}  解答用紙")
        c.setFont(font, 9)
        c.drawRightString(190 * mm, Y(24), f"{p} / {layout['pages']} ページ")
        c.drawString(ID_X0 * mm, Y(31), "学籍番号 (各列に1つ塗りつぶす)")
        for d in range(layout["id_digits"]):
            cx = ID_X0 + d * ID_COL
            c.rect((cx - 2.5) * mm, Y(37.5), 5 * mm, 5 * mm, stroke=1, fill=0)
            for r in range(10):
                cy = ID_Y0 + 2 + r * ID_ROW + 1
                c.setLineWidth(0.4)
                c.circle(cx * mm, Y(cy), ID_R * mm, stroke=1, fill=0)
                if d == 0:
                    c.setFont(font, 7)
                    c.drawCentredString((ID_X0 - 6) * mm, Y(cy) - 2.4, str(r))
        if p == 1:
            c.setFont(font, 9)
            c.drawString(110 * mm, Y(31), "氏名")
            c.rect(110 * mm, Y(48), 80 * mm, 15 * mm, stroke=1, fill=0)
        for iid, b in layout["boxes"].items():
            if b["page"] != p:
                continue
            c.setLineWidth(0.8)
            c.rect(BOX_X * mm, Y(b["y"] + b["h"]), BOX_W * mm, b["h"] * mm, stroke=1, fill=0)
            c.line(b["x"] * mm, Y(b["y"]), b["x"] * mm, Y(b["y"] + b["h"]))
            c.setFont(font, 10)
            c.drawString((BOX_X + 2) * mm, Y(b["y"] + 6), b["label"])
        c.showPage()
    c.save()
    return buf.getvalue()


def pdf_to_images(data: bytes, dpi: int = 200, max_pages: int = 60) -> list[Image.Image]:
    import pymupdf
    doc = pymupdf.open(stream=data, filetype="pdf")
    if doc.page_count > max_pages:
        raise ValueError(f"ページ数が多すぎます ({doc.page_count})")
    out = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        out.append(Image.frombytes("L", (pix.width, pix.height), pix.samples))
    return out


def load_images(data: bytes, filename: str) -> list[Image.Image]:
    if data[:5] == b"%PDF-":
        return pdf_to_images(data)
    Image.MAX_IMAGE_PIXELS = 80_000_000
    img = Image.open(io.BytesIO(data))
    frames = []
    for i in range(getattr(img, "n_frames", 1)):
        img.seek(i)
        frames.append(ImageOps.exif_transpose(img.convert("L")))
        if i > 60:
            break
    return frames


# --------------------------------------------------------------------------
# Scanning


@dataclass
class PageScan:
    ok: bool
    issues: list = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    aligned: Image.Image | None = None
    page_no: int | None = None
    exam_code: int | None = None
    student_id: str | None = None
    id_state: str = "unknown"  # ok | blank | ambiguous


def _find_fiducial(arr: np.ndarray, region, size: int):
    x0, y0, x1, y1 = region
    sub = arr[y0:y1, x0:x1]
    if sub.shape[0] < size or sub.shape[1] < size:
        return None
    ii = np.pad(sub.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    yy, xx = np.unravel_index(np.argmax(sums), sums.shape)
    frac = sums[yy, xx] / (size * size)
    if frac < 0.8:
        return None
    # refine: centroid of dark pixels in a slightly larger window
    pad = size // 3
    ya, yb = max(0, yy - pad), min(sub.shape[0], yy + size + pad)
    xa, xb = max(0, xx - pad), min(sub.shape[1], xx + size + pad)
    win = sub[ya:yb, xa:xb]
    ys, xs = np.nonzero(win)
    return (x0 + xa + xs.mean(), y0 + ya + ys.mean(), float(frac))


def _perspective_coeffs(dst, src):
    """Coefficients mapping output(dst) -> input(src) for PIL PERSPECTIVE."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def _dark(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    white = np.percentile(arr, 90)
    black = np.percentile(arr, 1)
    thr = black + (white - black) * 0.5
    return arr < thr


def scan_page(img: Image.Image, layout: dict) -> PageScan:
    img = img.convert("L")
    w, h = img.size
    q = {"width": w, "height": h}
    scan = PageScan(ok=False, quality=q)
    if min(w, h) < 900:
        scan.issues.append(f"画像の解像度が不足しています ({w}x{h})")
        return scan
    if w > h * 1.05:
        img = img.rotate(90, expand=True)
        w, h = img.size
    arr = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(arr, 0.3), np.percentile(arr, 95)
    q["contrast"] = float(hi - lo)
    if hi - lo < 80:
        scan.issues.append("画像のコントラストが不足しています")
        return scan
    dark = arr < (lo + hi) / 2
    s = w / PAGE_W
    size = int(FID * s * 0.8)
    rw, rh = int(w * 0.2), int(h * 0.12)
    regions = [(0, 0, rw, rh), (w - rw, 0, w, rh), (0, h - rh, rw, h), (w - rw, h - rh, w, h)]
    found = [_find_fiducial(dark, r, size) for r in regions]
    if any(f is None for f in found):
        scan.issues.append("位置合わせマークを検出できません (用紙の欠け・画像品質不足・別の用紙の可能性)")
        return scan
    pts = [(f[0], f[1]) for f in found]
    top = np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    bottom = np.hypot(pts[3][0] - pts[2][0], pts[3][1] - pts[2][1])
    left = np.hypot(pts[2][0] - pts[0][0], pts[2][1] - pts[0][1])
    right = np.hypot(pts[3][0] - pts[1][0], pts[3][1] - pts[1][1])
    ratio = ((left + right) / 2) / ((top + bottom) / 2)
    expected = (FID_CENTERS[2][1] - FID_CENTERS[0][1]) / (FID_CENTERS[1][0] - FID_CENTERS[0][0])
    q["geometry_error"] = float(abs(ratio / expected - 1))
    if abs(ratio / expected - 1) > 0.04 or abs(top / bottom - 1) > 0.04 or abs(left / right - 1) > 0.04:
        scan.issues.append("用紙の歪みが大きすぎます")
        return scan
    dst = [(x * RES, y * RES) for x, y in FID_CENTERS]
    coeffs = _perspective_coeffs(dst, pts)
    aligned = img.transform((int(PAGE_W * RES), int(PAGE_H * RES)), Image.PERSPECTIVE, coeffs,
                            Image.BILINEAR, fillcolor=255)
    scan.aligned = aligned
    a = np.asarray(aligned, dtype=np.float32)
    lap = a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    q["sharpness"] = float(lap.var())
    if lap.var() < 150:
        scan.issues.append("画像がぼやけています")
        return scan
    d = _dark(aligned)

    def fill(x, y, wmm, hmm):
        y0, y1, x0, x1 = int(y * RES), int((y + hmm) * RES), int(x * RES), int((x + wmm) * RES)
        return float(d[y0:y1, x0:x1].mean())

    bits = []
    for i in range(N_BITS):
        f = fill(BIT_X0 + i * BIT_PITCH + 0.8, BIT_Y + 0.8, BIT_SIZE - 1.6, BIT_SIZE - 1.6)
        if f > 0.6:
            bits.append(1)
        elif f < 0.25:
            bits.append(0)
        else:
            scan.issues.append("ページ識別コードを読み取れません")
            return scan
    dec = decode_bits(bits)
    if dec is None:
        scan.issues.append("ページ識別コードが不正です (別の用紙の可能性)")
        return scan
    scan.exam_code, scan.page_no = dec
    if scan.exam_code != layout["exam_code"]:
        scan.issues.append("登録された試験の解答用紙ではありません")
        return scan
    if not 1 <= scan.page_no <= layout["pages"]:
        scan.issues.append(f"ページ番号 {scan.page_no} はこの試験に存在しません")
        return scan
    # student number bubbles
    digits, state = [], "ok"
    blank_cols = 0
    for col in range(layout["id_digits"]):
        cx = ID_X0 + col * ID_COL
        fills = [fill(cx - 1.1, ID_Y0 + 2 + r * ID_ROW + 1 - 1.1, 2.2, 2.2) for r in range(10)]
        marked = [r for r, f in enumerate(fills) if f > 0.45]
        unclear = [r for r, f in enumerate(fills) if 0.15 < f <= 0.45]
        if len(marked) == 1 and not unclear:
            digits.append(str(marked[0]))
        elif not marked and not unclear:
            blank_cols += 1
            digits.append("?")
        else:
            state = "ambiguous"
            digits.append("?")
    if blank_cols == layout["id_digits"]:
        scan.id_state = "blank"
    elif state == "ambiguous" or blank_cols:
        scan.id_state = "ambiguous"
        scan.issues.append(f"学籍番号を認識できません (読み取り: {''.join(digits)})")
    else:
        scan.id_state = "ok"
        scan.student_id = "".join(digits)
    scan.ok = True
    return scan


def crop_box(aligned: Image.Image, box: dict, margin: float = 1.2) -> Image.Image:
    x0, y0 = (box["x"] + margin) * RES, (box["y"] + margin) * RES
    x1, y1 = (box["x"] + box["w"] - margin) * RES, (box["y"] + box["h"] - margin) * RES
    return aligned.crop((int(x0), int(y0), int(x1), int(y1)))


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def blur(img: Image.Image, r: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(r))
