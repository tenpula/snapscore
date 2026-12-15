"""Physical units: parse unit strings into an exact scale factor and SI dimensions.

Only a fixed table of units is accepted; anything else is a parse error.
Dimensions are vectors over (m, kg, s, A, K, mol, cd).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction


class UnitError(ValueError):
    pass


def _d(m=0, kg=0, s=0, A=0, K=0, mol=0, cd=0):
    return (m, kg, s, A, K, mol, cd)


DIMLESS = _d()

# symbol -> (scale relative to SI, dimension, prefixable)
_BASE: dict[str, tuple[Fraction, tuple, bool]] = {
    "m": (Fraction(1), _d(m=1), True),
    "g": (Fraction(1, 1000), _d(kg=1), True),
    "s": (Fraction(1), _d(s=1), True),
    "A": (Fraction(1), _d(A=1), True),
    "K": (Fraction(1), _d(K=1), True),
    "mol": (Fraction(1), _d(mol=1), True),
    "cd": (Fraction(1), _d(cd=1), False),
    "N": (Fraction(1), _d(m=1, kg=1, s=-2), True),
    "J": (Fraction(1), _d(m=2, kg=1, s=-2), True),
    "W": (Fraction(1), _d(m=2, kg=1, s=-3), True),
    "Pa": (Fraction(1), _d(m=-1, kg=1, s=-2), True),
    "Hz": (Fraction(1), _d(s=-1), True),
    "C": (Fraction(1), _d(s=1, A=1), True),
    "V": (Fraction(1), _d(m=2, kg=1, s=-3, A=-1), True),
    "Ω": (Fraction(1), _d(m=2, kg=1, s=-3, A=-2), True),
    "ohm": (Fraction(1), _d(m=2, kg=1, s=-3, A=-2), False),
    "F": (Fraction(1), _d(m=-2, kg=-1, s=4, A=2), True),
    "T": (Fraction(1), _d(kg=1, s=-2, A=-1), True),
    "Wb": (Fraction(1), _d(m=2, kg=1, s=-2, A=-1), True),
    "H": (Fraction(1), _d(m=2, kg=1, s=-2, A=-2), True),
    "L": (Fraction(1, 1000), _d(m=3), True),
    "l": (Fraction(1, 1000), _d(m=3), False),
    "eV": (Fraction(1602176634, 10**28), _d(m=2, kg=1, s=-2), True),
    "min": (Fraction(60), _d(s=1), False),
    "h": (Fraction(3600), _d(s=1), False),
    "rad": (Fraction(1), DIMLESS, False),
    "%": (Fraction(1, 100), DIMLESS, False),
}

_PREFIX = {
    "G": Fraction(10**9), "M": Fraction(10**6), "k": Fraction(1000),
    "h": Fraction(100), "d": Fraction(1, 10), "c": Fraction(1, 100),
    "m": Fraction(1, 1000), "μ": Fraction(1, 10**6), "u": Fraction(1, 10**6),
    "n": Fraction(1, 10**9), "p": Fraction(1, 10**12),
}

# Units with an offset (affine) scale cannot be converted multiplicatively.
OFFSET_UNITS = {"°C", "℃", "degC"}


@dataclass(frozen=True)
class Unit:
    scale: Fraction
    dims: tuple
    text: str
    offset: bool = False

    @property
    def dimensionless(self) -> bool:
        return self.dims == DIMLESS and not self.offset


def _symbol(sym: str) -> tuple[Fraction, tuple]:
    if sym in _BASE:
        scale, dims, _ = _BASE[sym]
        return scale, dims
    for p, pscale in _PREFIX.items():
        if sym.startswith(p) and sym[len(p):] in _BASE:
            scale, dims, prefixable = _BASE[sym[len(p):]]
            if prefixable:
                return pscale * scale, dims
    raise UnitError(f"未知の単位: {sym}")


_TOKEN = re.compile(r"\s*(?:([A-Za-zΩμ%]+)|(\^)|(-?\d+)|([*/·]))")


def normalize_unit_text(text: str) -> str:
    t = text.strip()
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + m.group(0).translate(sup), t)
    t = t.replace("µ", "μ").replace("Ω", "Ω").replace("・", "·").replace("⋅", "·")
    t = unicodedata.normalize("NFKC", t) if not any(c in t for c in "Ωμ") else t
    return t.replace("**", "^").strip()


def parse_unit(text: str) -> Unit:
    t = normalize_unit_text(text)
    if not t:
        return Unit(Fraction(1), DIMLESS, "")
    if len(t) > 40:
        raise UnitError("単位が長すぎます")
    if t in OFFSET_UNITS:
        return Unit(Fraction(1), _d(K=1), "°C", offset=True)
    scale = Fraction(1)
    dims = [0] * 7
    pos = 0
    sign = 1
    expect_unit = True
    while pos < len(t):
        m = _TOKEN.match(t, pos)
        if not m or m.end() == pos:
            raise UnitError(f"単位を解釈できません: {text}")
        pos = m.end()
        if m.group(1):
            if not expect_unit:
                sign = 1  # implicit multiplication by whitespace, e.g. "N m"
            s, d = _symbol(m.group(1))
            exp = 1
            m2 = re.compile(r"\s*\^\s*\(?\s*(-?\d+)\s*\)?").match(t, pos)
            if m2:
                exp = int(m2.group(1))
                if abs(exp) > 6:
                    raise UnitError("指数が大きすぎます")
                pos = m2.end()
            e = sign * exp
            scale *= s ** e
            dims = [a + b * e for a, b in zip(dims, d)]
            expect_unit = False
        elif m.group(4):
            if expect_unit:
                raise UnitError(f"単位を解釈できません: {text}")
            sign = -1 if m.group(4) == "/" else 1
            expect_unit = True
        else:
            raise UnitError(f"単位を解釈できません: {text}")
    if expect_unit:
        raise UnitError(f"単位を解釈できません: {text}")
    return Unit(scale, tuple(dims), t)
