"""Deterministic grading engine.

Given an *approved* rule and an answer text, decide the outcome using only
string comparison, exact arithmetic and symbolic computation. When the engine
cannot establish correctness or incorrectness it says so (REVIEW) instead of
guessing. No AI is involved here.
"""
from __future__ import annotations

import re
import unicodedata
from fractions import Fraction

import sympy as sp

from . import ENGINE_VERSION
from .mathexpr import (Converted, MathParseError, has_radical_in_denominator,
                       integer_fractions_reduced, is_decimal_literal, normalize,
                       parse, significant_figures, to_sympy)
from .units import UnitError, parse_unit

# Grade statuses
CORRECT = "correct"
INCORRECT = "incorrect"
PARTIAL = "partial"
REVIEW = "review"                    # 要確認: engine could not decide
MANUAL = "manual_pending"            # 手動採点待ち
NO_ANSWER = "no_answer"              # 未解答
RECOGNITION = "recognition_pending"  # 認識結果の確認待ち
ERROR = "error"                      # 処理エラー (never counted as 0)

STATUS_LABELS = {
    CORRECT: "正解", INCORRECT: "不正解", PARTIAL: "部分正解", REVIEW: "要確認",
    MANUAL: "手動採点待ち", NO_ANSWER: "未解答", RECOGNITION: "認識確認待ち",
    ERROR: "処理エラー",
}
# statuses whose score is final without a human
DETERMINED = {CORRECT, INCORRECT, PARTIAL, NO_ANSWER}

# Recognition statuses
R_OK = "recognized"
R_BLANK = "blank"
R_UNREADABLE = "unreadable"
R_UNCERTAIN = "uncertain"
RECOG_LABELS = {R_OK: "認識済み", R_BLANK: "未解答", R_UNREADABLE: "認識不能", R_UNCERTAIN: "認識不確実"}

EQUAL, NOT_EQUAL, UNKNOWN = "equal", "not_equal", "unknown"

KINDS = ("expression", "numeric", "quantity", "choice", "text", "equation",
         "solution_set", "vector", "matrix", "manual")
FORMS = ("expanded", "factored", "lowest_terms", "decimal", "rationalized")

_COMMON_KEYS = {"kind", "points", "answer", "alternatives", "partial", "requires_work",
                "manual_reason", "note"}
_KIND_KEYS = {
    "expression": {"domain", "required_form", "on_form_violation"},
    "numeric": {"tolerance", "sig_figs", "required_form", "on_form_violation"},
    "quantity": {"tolerance", "sig_figs", "unit_policy", "unit_missing", "on_form_violation"},
    "choice": {"options"},
    "text": {"case_sensitive", "on_mismatch"},
    "equation": {"domain"},
    "solution_set": {"domain"},
    "vector": {"domain", "tolerance"},
    "matrix": {"domain", "tolerance"},
    "manual": set(),
}


# --------------------------------------------------------------------------
# Rule validation (applied to human edits and to LLM proposals alike)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_rule(rule) -> list[str]:
    """Return a list of problems; an empty list means the rule is well formed."""
    errs: list[str] = []
    if not isinstance(rule, dict):
        return ["ルールはオブジェクトである必要があります"]
    kind = rule.get("kind")
    if kind not in KINDS:
        return [f"不正な判定方法: {kind!r}"]
    allowed = _COMMON_KEYS | _KIND_KEYS[kind]
    for k in rule:
        if k not in allowed:
            errs.append(f"未知の項目: {k}")
    pts = rule.get("points")
    if not _num(pts) or not (0 <= pts <= 1000):
        errs.append("配点は 0〜1000 の数値が必要です")
    if kind == "manual":
        return errs
    if "answer" not in rule:
        errs.append("正解 (answer) が必要です")
        return errs
    answers = [rule["answer"]] + list(rule.get("alternatives") or [])
    if not isinstance(rule.get("alternatives", []), list):
        errs.append("alternatives はリストが必要です")
    for a in answers:
        errs += _validate_answer(kind, a, rule)
    for p in rule.get("partial") or []:
        if not isinstance(p, dict) or set(p) - {"answer", "points", "note"} or "answer" not in p:
            errs.append("partial の各要素は {answer, points[, note]} が必要です")
            continue
        if not _num(p.get("points")) or not (0 < p["points"] < (pts if _num(pts) else 0)):
            errs.append("部分点は 0 より大きく配点未満である必要があります")
        errs += _validate_answer(kind, p["answer"], rule)
    tol = rule.get("tolerance")
    if tol is not None:
        if not isinstance(tol, dict) or not tol or set(tol) - {"abs", "rel"} or \
                not all(_num(v) and v >= 0 for v in tol.values()):
            errs.append("tolerance は {abs: 数値} または {rel: 数値} です")
    if "sig_figs" in rule and (not isinstance(rule["sig_figs"], int) or not 1 <= rule["sig_figs"] <= 15):
        errs.append("sig_figs は 1〜15 の整数です")
    if rule.get("required_form") not in (None,) + FORMS:
        errs.append(f"不正な解答形式: {rule.get('required_form')!r}")
    for key, choices in (("on_form_violation", ("incorrect", "review")),
                         ("unit_missing", ("incorrect", "review")),
                         ("unit_policy", ("convertible", "exact")),
                         ("on_mismatch", ("incorrect", "review"))):
        if key in rule and rule[key] not in choices:
            errs.append(f"{key} は {choices} のいずれかです")
    for d in rule.get("domain") or []:
        try:
            parse_domain(d)
        except (MathParseError, ValueError, TypeError) as e:
            errs.append(f"定義域を解釈できません: {d!r} ({e})")
    if "options" in rule and (not isinstance(rule["options"], list) or
                              not all(isinstance(o, str) for o in rule["options"])):
        errs.append("options は文字列のリストです")
    for b in ("requires_work", "case_sensitive"):
        if b in rule and not isinstance(rule[b], bool):
            errs.append(f"{b} は真偽値です")
    return errs


def _validate_answer(kind, a, rule) -> list[str]:
    if kind == "choice":
        ok = isinstance(a, str) and a.strip() or (isinstance(a, list) and a and all(isinstance(x, str) for x in a))
        return [] if ok else [f"選択肢の正解が不正です: {a!r}"]
    if not isinstance(a, str) or not a.strip():
        return [f"正解は空でない文字列が必要です: {a!r}"]
    if kind == "text":
        return []
    try:
        if kind == "quantity":
            num, unit = split_quantity(a)
            to_sympy(parse(num))
            if not unit:
                return [f"物理量の正解には単位が必要です: {a!r}"]
            parse_unit(unit)
        else:
            ast = parse(a)
            _convert_leaves(ast)
            if kind in ("expression", "numeric") and ast[0] in ("eq", "list"):
                return [f"{kind} の正解に等式やリストは使えません: {a!r}"]
            if kind == "equation" and ast[0] != "eq":
                return [f"方程式の正解は '左辺 = 右辺' の形式です: {a!r}"]
            if kind in ("vector", "matrix") and _shape(ast) in ((), "ragged") or "ragged" in str(_shape(ast)):
                return [f"ベクトル/行列の正解は [a, b] の形式です: {a!r}"]
            if kind == "numeric" and to_sympy(ast).expr.free_symbols:
                return [f"数値の正解に変数は使えません: {a!r}"]
    except (MathParseError, UnitError) as e:
        return [f"正解を解釈できません: {a!r} ({e})"]
    return []


def _convert_leaves(ast):
    if ast[0] == "list":
        for n in ast[1]:
            _convert_leaves(n)
    elif ast[0] == "eq":
        to_sympy(ast[1]), to_sympy(ast[2])
    else:
        to_sympy(ast)


def parse_domain(text: str):
    m = re.fullmatch(r"\s*(.+?)\s*(!=|≠|>=|≥|<=|≤|>|<)\s*(.+?)\s*", normalize(str(text)))
    if not m:
        raise ValueError("条件は 'x != 0', 'x > 0' などの形式です")
    l, op, r = to_sympy(parse(m.group(1))).expr, m.group(2), to_sympy(parse(m.group(3))).expr
    return {"!=": ("ne0", l - r), "≠": ("ne0", l - r), ">": ("gt0", l - r), "<": ("gt0", r - l),
            ">=": ("ge0", l - r), "≥": ("ge0", l - r), "<=": ("ge0", r - l), "≤": ("ge0", r - l)}[op]


# --------------------------------------------------------------------------
# Equivalence


_SAMPLES = [sp.Rational(n, d) for n, d in (
    (7, 10), (-13, 10), (23, 10), (-31, 7), (5, 3), (11, 4), (-2, 9), (17, 6),
    (3, 11), (-19, 8), (29, 5), (1, 13), (-7, 3), (41, 9), (13, 17), (-5, 12))]


def _cond_holds(cond, subs) -> bool | None:
    kind, e = cond
    v = e.subs(subs).evalf(30)
    if not v.is_real:
        return False
    if kind == "ne0":
        return abs(v) > 1e-20
    if kind == "gt0":
        return v > 1e-20
    return v > -1e-20


def _numeric_probe(s, k, conds, symbols):
    """Look for a point where both sides are defined and differ.

    Returns (counterexample or None, number of valid points tested).
    """
    syms = sorted(symbols, key=lambda x: x.name)
    tested = 0
    for j in range(24):
        subs = {x: _SAMPLES[(j * 5 + i * 7) % len(_SAMPLES)] + (j // 16) for i, x in enumerate(syms)}
        if not all(_cond_holds(c, subs) for c in conds):
            continue
        try:
            sv = sp.N(s.subs(subs), 40)
            kv = sp.N(k.subs(subs), 40)
        except (ZeroDivisionError, ValueError, TypeError):
            continue
        if not (sv.is_number and kv.is_number) or sv.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or \
                kv.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            continue
        if not (sv.is_real and kv.is_real):
            continue
        tested += 1
        if abs(sv - kv) > sp.Float("1e-25") * max(1, abs(kv)):
            return subs, tested
        if tested >= 8:
            break
    return None, tested


def _covered(cond, pool) -> bool:
    kind, e = cond
    if kind == "ne0":
        _, factors = sp.factor_list(e) if e.is_polynomial() else (1, [(e, 1)])
        for f, _m in factors:
            if not f.free_symbols or f.is_positive or f.is_negative:
                continue
            if not any(c[0] in ("ne0", "gt0") and sp.cancel(c[1] / f).is_polynomial() and
                       not sp.denom(sp.cancel(c[1] / f)).free_symbols for c in pool):
                return False
        return True
    if (kind == "gt0" and e.is_positive) or (kind == "ge0" and e.is_nonnegative):
        return True
    ok_kinds = ("gt0",) if kind == "gt0" else ("gt0", "ge0")
    for c in pool:
        if c[0] in ok_kinds:
            r = sp.cancel(e / c[1])
            if not r.free_symbols and r.is_positive:
                return True
    return False


def equivalent(s: Converted, k: Converted, domain=()) -> tuple[str, str]:
    """Decide whether student expression s equals key k (as functions)."""
    se, ke = s.expr, k.expr
    if not isinstance(se, sp.Basic) or not isinstance(ke, sp.Basic):
        return UNKNOWN, "比較できない形式"
    symbols = se.free_symbols | ke.free_symbols
    pool = list(k.conds) + list(domain)
    verdict = None
    d = se - ke
    if d == 0:
        verdict = EQUAL
    else:
        cex, tested = _numeric_probe(se, ke, list(s.conds) + list(k.conds) + list(domain), symbols)
        if cex is not None:
            where = ", ".join(f"{x}={v}" for x, v in cex.items()) or "数値"
            return NOT_EQUAL, f"値が一致しない ({where} で異なる)"
        for f in (sp.expand, lambda x: sp.cancel(sp.together(x)), sp.simplify):
            if f(d) == 0:
                verdict = EQUAL
                break
        if verdict is None:
            return UNKNOWN, f"等価性を確定できない (数値検査 {tested} 点では一致)"
    missing = [c for c in s.conds if not _covered(c, pool)]
    if missing:
        desc = ", ".join(f"{e} {'≠ 0' if kd == 'ne0' else ('> 0' if kd == 'gt0' else '≥ 0')}" for kd, e in missing)
        return UNKNOWN, f"式は一致するが定義域が異なる可能性 (解答は {desc} を要する。定義域が未指定)"
    return EQUAL, "数学的に等価"


# --------------------------------------------------------------------------
# Answer parsing helpers


_QTY = re.compile(r"^\s*([0-9.+\-*/^()\s]*[0-9)])\s*(.*?)\s*$")


def split_quantity(text: str) -> tuple[str, str]:
    t = normalize(text) if not any(c in text for c in "Ωμ") else text.strip()
    t = t.replace("×", "*").replace("−", "-")
    m = _QTY.match(t)
    if not m:
        raise MathParseError("数値と単位を分離できません")
    return m.group(1).strip(), m.group(2).strip()


def norm_text(text: str, case_sensitive=False) -> str:
    t = unicodedata.normalize("NFKC", str(text)).strip()
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"^[(\[]([^()\[\]]+)[)\]]$", r"\1", t)
    return t if case_sensitive else t.upper()


def _as_value(node):
    """Solution set element: 'x = 2' -> (x, 2) ; '2' -> (None, 2)."""
    if node[0] == "eq" and node[1][0] == "sym":
        return node[1][1], node[2]
    if node[0] == "eq":
        return "?", node[2]
    return None, node


# --------------------------------------------------------------------------
# Comparators: (rule, student_text, key_text) -> (verdict, detail, checks)


def _cmp_expression(rule, stext, ktext):
    s_ast, k_ast = parse(stext), parse(ktext)
    if s_ast[0] in ("eq", "list") and k_ast[0] not in ("eq", "list"):
        return UNKNOWN, "解答形式が想定 (式) と異なる", s_ast
    domain = [parse_domain(d) for d in rule.get("domain") or []]
    v, detail = equivalent(to_sympy(s_ast), to_sympy(k_ast), domain)
    return v, detail, s_ast


def _cmp_numeric(rule, stext, ktext):
    s_ast, k_ast = parse(stext), parse(ktext)
    s, k = to_sympy(s_ast), to_sympy(k_ast)
    if s.expr.free_symbols or s_ast[0] in ("eq", "list"):
        return UNKNOWN, "数値以外の解答", s_ast
    tol = rule.get("tolerance")
    if tol:
        return (*_within(s.expr, k.expr, tol, 1), s_ast)
    v, d = equivalent(s, k)
    return v, d, s_ast


def _within(sv, kv, tol, scale):
    diff = abs(sp.N(sv, 40) - sp.N(kv, 40))
    lim = sp.Rational(Fraction(str(tol.get("abs", 0)))) * scale
    if "rel" in tol:
        lim = max(lim, sp.Rational(Fraction(str(tol["rel"]))) * abs(sp.N(kv, 40)))
    # compare with exact rationals when possible to avoid float artefacts
    if (sv - kv).is_Rational:
        diff = abs(sv - kv)
    if diff <= lim:
        return EQUAL, f"許容誤差内 (差 {sp.N(diff, 6)} ≤ {sp.N(lim, 6)})"
    return NOT_EQUAL, f"許容誤差外 (差 {sp.N(diff, 6)} > {sp.N(lim, 6)})"


def _cmp_quantity(rule, stext, ktext):
    snum, sunit = split_quantity(stext)
    knum, kunit = split_quantity(ktext)
    s_ast = parse(snum)
    s, k = to_sympy(s_ast).expr, to_sympy(parse(knum)).expr
    if s.free_symbols:
        return UNKNOWN, "数値部分を解釈できない", s_ast
    ku = parse_unit(kunit)
    if not sunit:
        if rule.get("unit_missing", "review") == "incorrect":
            return NOT_EQUAL, "単位が記載されていない", s_ast
        return UNKNOWN, "単位が記載されていない (扱いが未指定)", s_ast
    su = parse_unit(sunit)
    if su.dims != ku.dims:
        return NOT_EQUAL, f"次元が異なる ({sunit} と {kunit})", s_ast
    if su.offset != ku.offset or (su.offset and su.text != ku.text):
        return UNKNOWN, "温度など換算にオフセットを伴う単位", s_ast
    if rule.get("unit_policy") == "exact" and su.text != ku.text:
        return NOT_EQUAL, f"指定の単位 ({kunit}) で解答されていない", s_ast
    s_si, k_si = s * sp.Rational(su.scale), k * sp.Rational(ku.scale)
    tol = rule.get("tolerance")
    if tol:
        v, d = _within(s_si, k_si, tol, sp.Rational(ku.scale))
    else:
        v, d = equivalent(Converted(s_si), Converted(k_si))
    if sunit != kunit and v == EQUAL:
        d += f" ({stext.strip()} を {kunit} に換算)"
    return v, d, s_ast


def _cmp_choice(rule, stext, ktext):
    cs = False
    to_set = lambda x: frozenset(norm_text(p, cs) for p in (x if isinstance(x, list) else re.split(r"[,、\s]+", str(x).strip())) if p)
    sset, kset = to_set(stext), to_set(ktext)
    opts = rule.get("options")
    if opts and not sset <= {norm_text(o) for o in opts}:
        return UNKNOWN, "選択肢にない記号", None
    if sset == kset:
        return EQUAL, "選択肢が一致", None
    return NOT_EQUAL, "選択肢が一致しない", None


def _cmp_text(rule, stext, ktext):
    cs = rule.get("case_sensitive", False)
    if norm_text(stext, cs) == norm_text(ktext, cs):
        return EQUAL, "文字列が一致", None
    if rule.get("on_mismatch", "review") == "incorrect":
        return NOT_EQUAL, "文字列が一致しない", None
    return UNKNOWN, "文字列が一致しない (表記揺れの可能性)", None


def _cmp_equation(rule, stext, ktext):
    s_ast, k_ast = parse(stext), parse(ktext)
    if s_ast[0] != "eq" or k_ast[0] != "eq":
        return UNKNOWN, "方程式の形式ではない", s_ast
    sl, sr = to_sympy(s_ast[1]).expr, to_sympy(s_ast[2]).expr
    kl, kr = to_sympy(k_ast[1]).expr, to_sympy(k_ast[2]).expr
    sd, kd = sp.expand(sl - sr), sp.expand(kl - kr)
    if sd == 0 or kd == 0:
        return UNKNOWN, "恒等式は比較できない", s_ast
    ratio = sp.cancel(sp.together(sd / kd))
    if not ratio.free_symbols and ratio != 0:
        return EQUAL, "方程式が同値 (定数倍)", s_ast
    # ratio is not a constant: check whether it actually varies
    vals = set()
    syms = sorted(ratio.free_symbols, key=lambda x: x.name)
    for j in range(8):
        subs = {x: _SAMPLES[(j * 5 + i * 7) % len(_SAMPLES)] for i, x in enumerate(syms)}
        try:
            v = sp.N(ratio.subs(subs), 30)
        except (ZeroDivisionError, ValueError, TypeError):
            continue
        if v.is_real and v.is_finite:
            vals.add(round(float(v), 12))
    if len(vals) > 1:
        return NOT_EQUAL, "方程式が同値でない", s_ast
    return UNKNOWN, "方程式の同値性を確定できない", s_ast


def _elements_equal(s_nodes, k_nodes, domain, tol=None):
    """Pairwise compare ordered elements."""
    worst = EQUAL
    details = []
    for i, (a, b) in enumerate(zip(s_nodes, k_nodes)):
        sa, kb = to_sympy(a), to_sympy(b)
        if tol:
            v, d = _within(sa.expr, kb.expr, tol, 1) if not (sa.expr.free_symbols or kb.expr.free_symbols) \
                else equivalent(sa, kb, domain)
        else:
            v, d = equivalent(sa, kb, domain)
        details.append(f"[{i + 1}] {d}")
        if v == NOT_EQUAL:
            return NOT_EQUAL, "; ".join(details)
        if v == UNKNOWN:
            worst = UNKNOWN
    return worst, "; ".join(details)


def _cmp_solution_set(rule, stext, ktext):
    s_ast, k_ast = parse(stext), parse(ktext)
    s_items = s_ast[1] if s_ast[0] == "list" and s_ast[2] == "" else [s_ast]
    k_items = k_ast[1] if k_ast[0] == "list" and k_ast[2] == "" else [k_ast]
    domain = [parse_domain(d) for d in rule.get("domain") or []]
    s_vals = [_as_value(n) for n in s_items]
    k_vals = [_as_value(n) for n in k_items]
    kvars = {v for v, _ in k_vals if v}
    if any(v == "?" or (v and kvars and v not in kvars) for v, _ in s_vals):
        return UNKNOWN, "解の変数が想定と異なる", s_ast
    if len(s_vals) != len(k_vals):
        return NOT_EQUAL, f"解の個数が異なる ({len(s_vals)} 個, 正解は {len(k_vals)} 個)", s_ast
    remaining = list(range(len(s_vals)))
    unknown = False
    for _, kv in k_vals:
        found = None
        for idx in remaining:
            v, _d = equivalent(to_sympy(s_vals[idx][1]), to_sympy(kv), domain)
            if v == EQUAL:
                found = idx
                break
            if v == UNKNOWN:
                unknown = True
        if found is None:
            if unknown:
                return UNKNOWN, "解の一致を確定できない", s_ast
            return NOT_EQUAL, "解が一致しない", s_ast
        remaining.remove(found)
    return EQUAL, "解の集合が一致", s_ast


def _shape(node):
    if node[0] == "list" and node[2] in ("[", "("):
        inner = [_shape(n) for n in node[1]]
        return (len(node[1]), inner[0]) if inner and all(i == inner[0] for i in inner) else (len(node[1]), "ragged")
    return ()


def _flatten(node):
    if node[0] == "list" and node[2] in ("[", "("):
        out = []
        for n in node[1]:
            out += _flatten(n)
        return out
    return [node]


def _cmp_array(rule, stext, ktext):
    s_ast, k_ast = parse(stext), parse(ktext)
    if _shape(k_ast) == ():
        raise MathParseError("正解がベクトル/行列ではない")
    if _shape(s_ast) == () or "ragged" in str(_shape(s_ast)):
        return UNKNOWN, "ベクトル/行列の形式ではない", s_ast
    if _shape(s_ast) != _shape(k_ast):
        return NOT_EQUAL, "次元 (サイズ) が異なる", s_ast
    domain = [parse_domain(d) for d in rule.get("domain") or []]
    v, d = _elements_equal(_flatten(s_ast), _flatten(k_ast), domain, rule.get("tolerance"))
    return v, d, s_ast


COMPARATORS = {
    "expression": _cmp_expression, "numeric": _cmp_numeric, "quantity": _cmp_quantity,
    "choice": _cmp_choice, "text": _cmp_text, "equation": _cmp_equation,
    "solution_set": _cmp_solution_set, "vector": _cmp_array, "matrix": _cmp_array,
}


def _form_violation(rule, stext, s_ast):
    form = rule.get("required_form")
    if rule.get("sig_figs"):
        num = split_quantity(stext)[0] if rule["kind"] == "quantity" else stext
        n = significant_figures(num)
        if n is None:
            return "review", "有効数字の桁数を判定できない"
        if n != rule["sig_figs"]:
            return rule.get("on_form_violation", "incorrect"), f"有効数字が {rule['sig_figs']} 桁ではない ({n} 桁)"
    if not form or s_ast is None:
        return None
    ok = True
    if form == "expanded":
        e = to_sympy(s_ast).expr
        ok = sp.expand(e) == e
    elif form == "factored":
        e = to_sympy(s_ast).expr
        ok = sp.factor(e) == e
    elif form == "lowest_terms":
        ok = integer_fractions_reduced(s_ast)
    elif form == "decimal":
        ok = is_decimal_literal(s_ast)
    elif form == "rationalized":
        ok = not has_radical_in_denominator(s_ast)
    if ok:
        return None
    labels = {"expanded": "展開された形", "factored": "因数分解された形", "lowest_terms": "既約分数",
              "decimal": "小数", "rationalized": "分母が有理化された形"}
    return rule.get("on_form_violation", "incorrect"), f"要求された解答形式 ({labels[form]}) ではない"


# --------------------------------------------------------------------------


def _result(status, score, reason, checks, answer_text):
    return {"status": status, "score": score, "reason": reason, "checks": checks,
            "answer": answer_text, "engine_version": ENGINE_VERSION}


def grade(rule: dict, answer_text: str | None, recognition: str = R_OK) -> dict:
    """Grade one answer against one approved rule. Pure and deterministic."""
    errs = validate_rule(rule)
    if errs:
        return _result(ERROR, None, "採点ルールが不正: " + "; ".join(errs), [], answer_text)
    pts = rule["points"]
    text = (answer_text or "").strip()
    if recognition == R_BLANK or (recognition == R_OK and not text):
        return _result(NO_ANSWER, 0, "未解答", [{"check": "recognition", "result": "blank"}], answer_text)
    if recognition in (R_UNREADABLE, R_UNCERTAIN):
        return _result(RECOGNITION, None, f"認識結果の確認が必要 ({RECOG_LABELS[recognition]})",
                       [{"check": "recognition", "result": recognition}], answer_text)
    if rule["kind"] == "manual":
        return _result(MANUAL, None, rule.get("manual_reason") or "人間による評価が必要な設問",
                       [{"check": "kind", "result": "manual"}], answer_text)

    checks = []
    cmp = COMPARATORS[rule["kind"]]
    verdict, s_ast = None, None
    try:
        for i, key in enumerate([rule["answer"]] + list(rule.get("alternatives") or [])):
            v, detail, s_ast = cmp(rule, text, key)
            checks.append({"check": "answer" if i == 0 else f"alternative {i}", "against": key,
                           "result": v, "detail": detail})
            if v == EQUAL:
                verdict = EQUAL
                break
            if v == UNKNOWN:
                verdict = UNKNOWN
        verdict = verdict or NOT_EQUAL
        if verdict == EQUAL:
            fv = _form_violation(rule, text, s_ast)
            if fv:
                action, why = fv
                checks.append({"check": "form", "result": "violation", "detail": why})
                verdict = NOT_EQUAL if action == "incorrect" else UNKNOWN
                checks[-1]["action"] = action
        partial = None
        if verdict == NOT_EQUAL and not any(c["check"] == "form" for c in checks):
            for p in rule.get("partial") or []:
                v, detail, _ = cmp(rule, text, p["answer"])
                checks.append({"check": "partial", "against": p["answer"], "result": v, "detail": detail,
                               "points": p["points"]})
                if v == EQUAL:
                    partial = p
                    break
                if v == UNKNOWN:
                    verdict = UNKNOWN
                    break
    except (MathParseError, UnitError) as e:
        checks.append({"check": "parse", "result": "failed", "detail": str(e)})
        verdict, partial = UNKNOWN, None
    except (RecursionError, OverflowError, MemoryError) as e:
        checks.append({"check": "limits", "result": "failed", "detail": type(e).__name__})
        verdict, partial = UNKNOWN, None

    final_detail = checks[-1].get("detail", "") if checks else ""
    if rule.get("requires_work"):
        summary = {EQUAL: "最終解答は正解と一致", NOT_EQUAL: "最終解答は正解と不一致",
                   UNKNOWN: "最終解答の一致を確定できない"}[verdict]
        return _result(MANUAL, None, f"計算過程の評価が必要 ({summary})", checks, answer_text)
    if verdict == EQUAL:
        return _result(CORRECT, pts, final_detail, checks, answer_text)
    if partial is not None:
        return _result(PARTIAL, partial["points"], f"部分点ルールに一致: {partial.get('note') or partial['answer']}",
                       checks, answer_text)
    if verdict == NOT_EQUAL:
        return _result(INCORRECT, 0, final_detail, checks, answer_text)
    return _result(REVIEW, None, final_detail or "判定を確定できない", checks, answer_text)


MAX_READINGS = 8


def grade_readings(rule: dict, answer_text: str | None, recognition: str = R_OK, other_readings=()) -> dict:
    """Grade an answer whose recognition left a few explicit alternatives (e.g. x / X decided only by
    size). The alternatives are what the student may have written, never derived from the answer key.
    If every reading gets the same result, that result stands; otherwise a person must confirm what
    was written. Pure and deterministic like grade()."""
    res = grade(rule, answer_text, recognition)
    others = [t for t in (other_readings or []) if t != answer_text]
    if recognition != R_OK or not others:
        return res
    if len(others) > MAX_READINGS:
        return _result(RECOGNITION, None, "読み取りの候補が多すぎるため、解答の確認が必要",
                       [{"check": "recognition", "result": "ambiguous", "readings": len(others) + 1}], answer_text)
    outcomes = [{"reading": answer_text, "status": res["status"], "score": res["score"]}]
    for t in others:
        r = grade(rule, t, recognition)
        outcomes.append({"reading": t, "status": r["status"], "score": r["score"]})
    if any((o["status"], o["score"]) != (res["status"], res["score"]) for o in outcomes):
        return _result(RECOGNITION, None, "読み取りの候補 (大文字/小文字など) によって採点結果が変わるため、解答の確認が必要",
                       [{"check": "recognition", "result": "ambiguous", "outcomes": outcomes}], answer_text)
    res["checks"].append({"check": "recognition", "result": "alternatives give the same result",
                          "readings": [o["reading"] for o in outcomes]})
    return res
