"""Exam registration: structure question papers / answer keys and propose rules.

Everything here is deterministic. It never decides a student's score; it only
produces *proposals* that a person must confirm/approve. Whenever structure
is unclear an issue is attached instead of guessing.
"""
from __future__ import annotations

import re
import unicodedata

from .engine import validate_rule
from .mathexpr import MathParseError, parse, to_sympy
from .units import UnitError, parse_unit

_Q_HEAD = re.compile(r"^\s*(?:第\s*(\d+)\s*問|問\s*(\d+)|大問\s*(\d+)|(\d+)\s*[.．]\s)\s*[.．:：]?\s*(.*)$")
_SUB_HEAD = re.compile(r"^\s*[(（]\s*(\d+)\s*[)）]\s*(.*)$")
_POINTS = re.compile(r"[\[［【(（]\s*(?:配点\s*[:：]?\s*)?(\d+(?:\.\d+)?)\s*点\s*[\]］】)）]")


def _nfkc_digits(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def _split_blocks(text: str):
    """Yield (qno, subno|None, body) leaf blocks from exam-style text."""
    blocks: list[list] = []
    q = None
    for raw in text.splitlines():
        line = _nfkc_digits(raw).rstrip()
        if not line.strip():
            continue
        m = _Q_HEAD.match(line)
        if m:
            q = next(g for g in m.groups()[:4] if g)
            blocks.append([q, None, m.group(5).strip()])
            continue
        m = _SUB_HEAD.match(line)
        if m and q is not None:
            blocks.append([q, m.group(1), m.group(2).strip()])
            continue
        if blocks:
            blocks[-1][2] = (blocks[-1][2] + "\n" + line.strip()).strip()
        else:
            blocks.append([None, None, line.strip()])
    return blocks


def parse_paper(text: str):
    """Parse question paper text into items: dict id -> {...}. Returns (items, issues)."""
    blocks = _split_blocks(text)
    items: dict[str, dict] = {}
    preamble: dict[str, str] = {}
    issues: list[str] = []
    has_subs = {b[0] for b in blocks if b[1]}
    for q, sub, body in blocks:
        if q is None:
            continue  # title / instructions
        if sub is None and q in has_subs:
            preamble[q] = body
            continue
        iid = f"{q}-{sub}" if sub else q
        if iid in items:
            issues.append(f"設問 {iid} が重複しています")
            items[iid]["issues"].append("設問番号が重複")
            continue
        pts = [float(p) for p in _POINTS.findall(body)]
        item_issues = []
        if not pts:
            item_issues.append("配点が見つかりません")
        elif len(pts) > 1:
            item_issues.append("配点の記載が複数あります")
        clean = _POINTS.sub("", body).strip()
        items[iid] = {
            "id": iid, "label": f"問{q}" + (f"({sub})" if sub else ""),
            "question_text": ((preamble.get(q, "") + "\n") if sub else "") + clean,
            "points": pts[0] if len(pts) == 1 else None, "answer_text": None,
            "issues": item_issues,
        }
    if not items:
        issues.append("設問を抽出できませんでした")
    return items, issues


def parse_answer_key(text: str):
    """Parse answer key text: returns ({id: answer_text}, issues)."""
    blocks = _split_blocks(text)
    answers: dict[str, str] = {}
    issues: list[str] = []
    has_subs = {b[0] for b in blocks if b[1]}
    for q, sub, body in blocks:
        if q is None:
            continue
        if sub is None and q in has_subs and not body:
            continue
        iid = f"{q}-{sub}" if sub else q
        if iid in answers:
            issues.append(f"解答 {iid} が重複しています")
            continue
        answers[iid] = body.strip()
    return answers, issues


def merge(items: dict, answers: dict, key_issues: list[str]):
    issues = list(key_issues)
    for iid, it in items.items():
        if iid in answers:
            it["answer_text"] = answers[iid]
            if not answers[iid]:
                it["issues"].append("模範解答が空です")
        else:
            it["issues"].append("対応する模範解答が見つかりません")
    for iid in answers:
        if iid not in items:
            issues.append(f"模範解答 {iid} に対応する設問がありません")
    return items, issues


# --------------------------------------------------------------------------
# Classification / rule proposal (heuristic, no AI)

MANUAL_WORDS = {
    "証明": "証明問題", "示せ": "証明問題", "説明せよ": "理由の説明", "理由": "理由の説明",
    "述べよ": "論述", "論ぜよ": "論述", "図示": "図の評価", "グラフをかけ": "グラフの評価",
    "グラフを描": "グラフの評価", "作図": "図の評価", "導出": "導出過程の評価",
}
WORK_WORDS = ("途中式", "計算過程", "過程も", "過程を", "考え方も")


def _evidence_tolerance(text: str):
    m = re.search(r"(?:±|\+-|誤差\s*[±]?\s*)(\d+(?:\.\d+)?)", _nfkc_digits(text))
    if m:
        return {"abs": float(m.group(1))}
    m = re.search(r"(?:相対誤差|誤差)\s*(\d+(?:\.\d+)?)\s*%", _nfkc_digits(text))
    if m:
        return {"rel": float(m.group(1)) / 100}
    return None


def clean_answer(answer: str) -> str:
    """Strip annotations like (許容誤差 ±0.01) from a key answer."""
    a = _nfkc_digits(answer)
    a = re.sub(r"[(（\[［][^()（）\[\]［］]*(?:誤差|有効数字|単位|別解|注)[^()（）\[\]［］]*[)）\]］]", "", a)
    a = re.sub(r"(?:許容)?誤差.*$", "", a)
    return a.strip()


def _classify_answer(a: str):
    """Guess the comparison kind from the answer text alone."""
    m = re.match(r"^\s*([0-9.+\-*/^()\s×]*[0-9)])\s*([^\s0-9].*)$", a)
    if m:  # number followed by a known unit -> physical quantity
        try:
            parse(m.group(1))
            parse_unit(m.group(2))
            return "quantity"
        except (MathParseError, UnitError):
            pass
    try:
        ast = parse(a)
    except MathParseError:
        ast = None
    if ast is not None:
        try:
            if ast[0] == "eq":
                single_value = ast[1][0] == "sym" and not to_sympy(ast[2]).expr.free_symbols
                return "solution_set" if single_value else "equation"
            if ast[0] == "list" and ast[2] == "":
                return "solution_set"
            if ast[0] == "list":
                return "matrix" if any(n[0] == "list" for n in ast[1]) else "vector"
            e = to_sympy(ast).expr
            return "expression" if e.free_symbols else "numeric"
        except MathParseError:
            pass
    if re.fullmatch(r"[(（]?[ア-ンA-Za-z①-⑳][)）]?(\s*[,、]\s*[(（]?[ア-ンA-Za-z①-⑳][)）]?)*", a.strip()):
        return "choice"
    return None


def propose_rule(item: dict):
    """Return (rule or None, notes). Deterministic heuristic proposal."""
    q = item.get("question_text") or ""
    a_raw = item.get("answer_text") or ""
    pts = item.get("points")
    notes: list[str] = []
    if pts is None:
        return None, ["配点が未確定のため提案できません"]
    for word, why in MANUAL_WORDS.items():
        if word in q:
            if re.search(r"求めよ|答えよ", q) and why in ("証明問題",):
                notes.append("証明と値の要求が混在: 解答欄の分割 (証明部分と最終解答部分) を検討してください")
            return {"kind": "manual", "points": pts, "manual_reason": f"{why}のため人間が評価"}, notes
    a = clean_answer(a_raw)
    if not a:
        return None, ["模範解答がないため提案できません"]
    if re.search(r"(選べ|選択|記号で)", q):
        kind = "choice"
    else:
        kind = _classify_answer(a)
    if kind is None:
        return None, ["模範解答の形式を分類できません (人間による確認が必要)"]
    rule = {"kind": kind, "points": pts, "answer": a}
    text_all = q + "\n" + a_raw
    tol = _evidence_tolerance(text_all)
    if tol and kind in ("numeric", "quantity", "vector", "matrix"):
        rule["tolerance"] = tol
        notes.append(f"許容誤差 {tol} は問題文/模範解答の記載に基づく")
    m = re.search(r"有効数字\s*(\d+)\s*桁", _nfkc_digits(text_all))
    if m and kind in ("numeric", "quantity"):
        rule["sig_figs"] = int(m.group(1))
    if kind == "expression":
        if "展開" in q:
            rule["required_form"] = "expanded"
        elif "因数分解" in q:
            rule["required_form"] = "factored"
        elif "有理化" in q:
            rule["required_form"] = "rationalized"
    if kind == "numeric" and "既約分数" in q:
        rule["required_form"] = "lowest_terms"
    if kind == "quantity" and re.search(r"単位\s*[をは]?\s*\S+\s*で", q):
        rule["unit_policy"] = "exact"
    if any(w in q for w in WORK_WORDS):
        rule["requires_work"] = True
        notes.append("計算過程の提示が要求されているため最終得点は人間が決定")
    errs = validate_rule(rule)
    if errs:
        return None, ["提案ルールが検証に失敗: " + "; ".join(errs)]
    return rule, notes
