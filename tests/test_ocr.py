"""Recognition behaviour on rendered images (real Tesseract)."""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from snapscore import digits, ocr, synth


def crop_with(text, size=48):
    img = Image.new("L", (600, 110), 250)
    ImageDraw.Draw(img).text((20, 20), text, font=ImageFont.truetype(synth.FONTS[0], size), fill=20)
    return img


@pytest.fixture
def second_opinion(monkeypatch):
    def use(params):
        monkeypatch.setattr(digits, "_MODEL", digits.DigitModel(params, "test"))
        monkeypatch.setattr(digits, "_LOADED", True)
    yield use


def _constant_model(label):
    """A 'model' that always answers `label`, to test the agreement rule itself."""
    p = {"w1": np.zeros((784, 2)), "b1": np.zeros(2), "w2": np.zeros((2, 2)), "b2": np.zeros(2),
         "w3": np.zeros((2, 11)), "b3": np.zeros(11)}
    p["b3"][label] = 50.0
    return p


def test_second_opinion_disagreement_goes_to_a_person(second_opinion):
    second_opinion(_constant_model(digits.NOT_DIGIT))
    r = ocr.recognize(crop_with("3.14"), "numeric")
    assert r["status"] == "uncertain" and "一致しない" in r["note"]
    assert r["engine"].endswith("+digits-test")


def test_second_opinion_agreement_keeps_reading(second_opinion):
    second_opinion(_constant_model(7))
    r = ocr.recognize(crop_with("7"), "numeric")
    assert r["status"] == "recognized" and r["text"] == "7"


def test_faint_mark_is_not_blank():
    img = Image.new("L", (600, 110), 250)
    ImageDraw.Draw(img).line([(40, 50), (70, 52)], fill=200, width=2)
    assert ocr.recognize(img, "numeric")["status"] == "uncertain"
    assert ocr.recognize(Image.new("L", (600, 110), 250), "numeric")["status"] == "blank"
