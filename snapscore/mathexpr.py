"""Safe parsing of mathematical answers.

Answers are untrusted input. They are tokenized and parsed by a small,
whitelisted grammar into an AST; nothing is ever passed to eval(), sympify()
or parse_expr(). Size limits bound the work any single input can cause.

Supported: integers, decimals, + - * / ^ (or **), implicit multiplication
(2x, x(x+1), (a)(b)), unary minus, factorial, |x|, sqrt/√, sin cos tan, asin
acos atan (arcsin...), sinh cosh tanh, exp, log/ln (natural), pi/π, e,
equations (a = b), comma separated lists, vectors [a, b] / (a, b) and
matrices [[a, b], [c, d]].
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction

import sympy as sp

MAX_LEN = 400
MAX_TOKENS = 250
MAX_DEPTH = 40
MAX_INT_DIGITS = 40
MAX_EXPONENT = 64
MAX_FACTORIAL = 30
MAX_LIST = 36


class MathParseError(ValueError):
    """The answer is outside the accepted syntax (never treated as wrong)."""


FUNCS = {
    "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log, "abs": sp.Abs,
}
CONSTS = {"pi": sp.pi, "π": sp.pi, "e": sp.E}
_NAMES = sorted(list(FUNCS) + list(CONSTS), key=len, reverse=True)

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def normalize(text: str) -> str:
    """Canonicalize notation (full width, superscripts, math symbols)."""
    t = text
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^(" + m.group(0).translate(_SUP) + ")", t)
    t = unicodedata.normalize("NFKC", t)
    for a, b in (("−", "-"), ("–", "-"), ("ー", "-"), ("×", "*"), ("·", "*"), ("⋅", "*"),
                 ("÷", "/"), ("**", "^"), ("√", "sqrt"), ("（", "("), ("）", ")"),
                 ("，", ","), ("、", ","), ("［", "["), ("］", "]"), ("＝", "=")):
        t = t.replace(a, b)
    return t.strip()


@dataclass
class Tok:
    kind: str  # num, name, op, end
    text: str


_TOKEN_RE = re.compile(r"\s*(?:(\d+\.\d*|\.\d+|\d+)|([A-Za-zα-ωΑ-Ωπ]+)|(\^|[-+*/()=,\[\]|!]))")


def tokenize(text: str) -> list[Tok]:
    if len(text) > MAX_LEN:
        raise MathParseError("入力が長すぎます")
    toks: list[Tok] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise MathParseError(f"使用できない文字があります: {text[pos:pos + 10]!r}")
        pos = m.end()
        if m.group(1):
            num = m.group(1)
            if len(num.replace(".", "")) > MAX_INT_DIGITS:
                raise MathParseError("数値の桁数が多すぎます")
            toks.append(Tok("num", num))
        elif m.group(2):
            word = m.group(2)
            i = 0
            while i < len(word):  # split "xsin" -> x, sin ; "xy" -> x, y
                for name in _NAMES:
                    if word.startswith(name, i):
                        toks.append(Tok("name", name))
                        i += len(name)
                        break
                else:
                    toks.append(Tok("name", word[i]))
                    i += 1
        else:
            toks.append(Tok("op", m.group(3)))
        if len(toks) > MAX_TOKENS:
            raise MathParseError("式が複雑すぎます")
    toks.append(Tok("end", ""))
    return toks


# AST nodes are tuples: ('num', '2.5'), ('sym', 'x'), ('const', 'pi'),
# ('neg', a), ('+', a, b), ('-', a, b), ('*', a, b, implicit), ('/', a, b),
# ('^', a, b), ('call', f, a), ('abs', a), ('fact', a), ('eq', a, b),
# ('list', [items], bracket)


class _Parser:
    def __init__(self, toks: list[Tok]):
        self.toks = toks
        self.i = 0
        self.depth = 0

    def peek(self) -> Tok:
        return self.toks[self.i]

    def take(self, text=None) -> Tok:
        t = self.toks[self.i]
        if text is not None and t.text != text:
            raise MathParseError(f"'{text}' が必要です")
        self.i += 1
        return t

    def enter(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise MathParseError("入れ子が深すぎます")

    def parse_top(self):
        items = [self.equation()]
        while self.peek().text == ",":
            self.take()
            items.append(self.equation())
            if len(items) > MAX_LIST:
                raise MathParseError("要素が多すぎます")
        if self.peek().kind != "end":
            raise MathParseError(f"解釈できない記号: {self.peek().text!r}")
        return items[0] if len(items) == 1 else ("list", items, "")

    def equation(self):
        left = self.expr()
        if self.peek().text == "=":
            self.take()
            right = self.expr()
            if self.peek().text == "=":
                raise MathParseError("等号が複数あります")
            return ("eq", left, right)
        return left

    def expr(self):
        self.enter()
        node = self.term()
        while self.peek().text in ("+", "-"):
            op = self.take().text
            node = (op, node, self.term())
        self.depth -= 1
        return node

    def _starts_atom(self, t: Tok) -> bool:
        return t.kind in ("num", "name") or t.text in ("(", "[")

    def term(self):
        node = self.unary()
        while True:
            t = self.peek()
            if t.text in ("*", "/"):
                self.take()
                rhs = self.unary()
                node = ("*", node, rhs, False) if t.text == "*" else ("/", node, rhs)
            elif self._starts_atom(t):
                prev = self.toks[self.i - 1]
                if prev.kind == "name" and t.kind == "num":
                    # "x2" is ambiguous (x^2? x*2? misread?) -> refuse.
                    raise MathParseError("変数の直後の数字は曖昧です")
                if prev.kind == "num" and t.kind == "num":
                    raise MathParseError("数字が連続しています")
                node = ("*", node, self.power(), True)
            else:
                return node

    def unary(self):
        t = self.peek()
        if t.text in ("-", "+"):
            self.take()
            self.enter()
            operand = self.unary()
            self.depth -= 1
            return ("neg", operand) if t.text == "-" else operand
        return self.power()

    def power(self):
        base = self.postfix()
        if self.peek().text == "^":
            self.take()
            self.enter()
            exp = self.unary()
            self.depth -= 1
            return ("^", base, exp)
        return base

    def postfix(self):
        node = self.atom()
        while self.peek().text == "!":
            self.take()
            node = ("fact", node)
        return node

    def atom(self):
        t = self.take()
        if t.kind == "num":
            return ("num", t.text)
        if t.kind == "name":
            if t.text in FUNCS:
                if self.peek().text != "(":
                    raise MathParseError(f"{t.text} の後には括弧が必要です")
                self.take("(")
                arg = self.expr()
                self.take(")")
                return ("call", t.text, arg)
            if t.text in CONSTS:
                return ("const", t.text)
            return ("sym", t.text)
        if t.text in ("(", "["):
            close = ")" if t.text == "(" else "]"
            self.enter()
            items = [self.expr()]
            while self.peek().text == ",":
                self.take()
                items.append(self.expr())
                if len(items) > MAX_LIST:
                    raise MathParseError("要素が多すぎます")
            self.take(close)
            self.depth -= 1
            if t.text == "(" and len(items) == 1:
                return items[0]
            return ("list", items, t.text)
        if t.text == "|":
            self.enter()
            inner = self.expr()
            self.take("|")
            self.depth -= 1
            return ("abs", inner)
        raise MathParseError(f"解釈できない記号: {t.text!r}")


def parse(text: str):
    """Parse an answer into an AST. Raises MathParseError."""
    t = normalize(text)
    if not t:
        raise MathParseError("空の入力")
    return _Parser(tokenize(t)).parse_top()


# --------------------------------------------------------------------------
# AST -> sympy, collecting definedness conditions.


@dataclass
class Converted:
    expr: object
    # conditions under which the written expression is defined:
    # ('ne0', e) e != 0 ; ('ge0', e) e >= 0 ; ('gt0', e) e > 0
    conds: list = field(default_factory=list)


_SYMS: dict[str, sp.Symbol] = {}


def symbol(name: str) -> sp.Symbol:
    if name not in _SYMS:
        _SYMS[name] = sp.Symbol(name, real=True)
    return _SYMS[name]


def _num(text: str):
    return sp.Rational(Fraction(text if not text.startswith(".") else "0" + text))


def to_sympy(node) -> Converted:
    conds: list = []
    expr = _conv(node, conds)
    return Converted(expr, conds)


def _check_size(e):
    if isinstance(e, sp.Integer) and abs(e) > 10 ** 400:
        raise MathParseError("数値が大きすぎます")


def _conv(node, conds):
    kind = node[0]
    if kind == "num":
        return _num(node[1])
    if kind == "sym":
        return symbol(node[1])
    if kind == "const":
        return CONSTS[node[1]]
    if kind == "neg":
        return -_conv(node[1], conds)
    if kind == "+":
        return _conv(node[1], conds) + _conv(node[2], conds)
    if kind == "-":
        return _conv(node[1], conds) - _conv(node[2], conds)
    if kind == "*":
        r = _conv(node[1], conds) * _conv(node[2], conds)
        _check_size(r)
        return r
    if kind == "/":
        a, b = _conv(node[1], conds), _conv(node[2], conds)
        if b.free_symbols:
            conds.append(("ne0", b))
        elif b == 0:
            raise MathParseError("0 による除算")
        return a / b
    if kind == "^":
        a, b = _conv(node[1], conds), _conv(node[2], conds)
        if b.free_symbols:
            if a.free_symbols:
                conds.append(("gt0", a))
            return a ** b
        if not b.is_number or not b.is_real:
            raise MathParseError("指数を評価できません")
        if abs(float(b)) > MAX_EXPONENT:
            raise MathParseError("指数が大きすぎます")
        if a.free_symbols:
            if b.is_negative:
                conds.append(("ne0", a))
            if not b.is_integer:
                conds.append(("ge0", a))
        elif a == 0 and b.is_negative:
            raise MathParseError("0 による除算")
        elif a.is_number and abs(float(sp.N(a))) > 1 and abs(float(b)) * math.log10(abs(float(sp.N(a)))) > 400:
            raise MathParseError("数値が大きすぎます")
        return a ** b
    if kind == "call":
        name, arg = node[1], _conv(node[2], conds)
        if name == "sqrt" and arg.free_symbols:
            conds.append(("ge0", arg))
        if name in ("log", "ln"):
            if arg.free_symbols:
                conds.append(("gt0", arg))
            elif arg.is_number and arg.is_real and not arg.is_positive:
                raise MathParseError("対数の真数が正ではありません")
        if name == "tan" and arg.free_symbols:
            conds.append(("ne0", sp.cos(arg)))
        return FUNCS[name](arg)
    if kind == "abs":
        return sp.Abs(_conv(node[1], conds))
    if kind == "fact":
        a = _conv(node[1], conds)
        if not (a.is_Integer and 0 <= a <= MAX_FACTORIAL):
            raise MathParseError("階乗は 0〜30 の整数のみ")
        return sp.factorial(a)
    raise MathParseError(f"この位置では使用できません: {kind}")


# --------------------------------------------------------------------------
# Structural (form) inspection on the AST.


def walk(node):
    yield node
    for child in node[1:]:
        if isinstance(child, tuple):
            yield from walk(child)
        elif isinstance(child, list):
            for c in child:
                yield from walk(c)


def integer_fractions_reduced(node) -> bool:
    """False if an integer fraction like 2/4 appears that is not in lowest terms."""
    for n in walk(node):
        if n[0] == "/" and n[1][0] == "num" and n[2][0] == "num":
            a, b = Fraction(n[1][1]), Fraction(n[2][1])
            if a.denominator == 1 and b.denominator == 1 and math.gcd(int(a), int(b)) != 1:
                return False
    return True


def has_radical_in_denominator(node) -> bool:
    for n in walk(node):
        if n[0] == "/":
            for m in walk(n[2]):
                if (m[0] == "call" and m[1] == "sqrt") or (m[0] == "^" and m[2][0] == "/"):
                    return True
    return False


def is_decimal_literal(node) -> bool:
    if node[0] == "neg":
        node = node[1]
    return node[0] == "num"


def significant_figures(text: str):
    """Significant figures of a plain decimal literal (optionally a×10^k).

    Returns None when the count is ambiguous (e.g. 1200) or not a literal.
    """
    t = normalize(text).replace(" ", "")
    m = re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)(?:\*10\^\(?[-+]?\d+\)?)?", t)
    if not m:
        return None
    digits = m.group(1)
    if "." in digits:
        stripped = digits.replace(".", "").lstrip("0")
        return len(stripped) if stripped else None
    stripped = digits.lstrip("0")
    if not stripped:
        return None
    if stripped.endswith("0"):
        return None  # trailing zeros of an integer are ambiguous
    return len(stripped)
