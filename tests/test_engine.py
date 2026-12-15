"""Deterministic grading engine: acceptance scenarios A01-A08, A18, A26."""
import os
import time

import pytest

from snapscore.engine import (grade_readings, CORRECT, INCORRECT, MANUAL, NO_ANSWER, PARTIAL, RECOGNITION, REVIEW,
                              grade, validate_rule)


def g(rule, answer, recog="recognized"):
    rule = {"points": 5, **rule}
    return grade(rule, answer, recog)


def test_A01_equivalent_fractions():
    assert g({"kind": "numeric", "answer": "1/2"}, "2/4")["status"] == CORRECT
    assert g({"kind": "expression", "answer": "1/2"}, "2/4")["status"] == CORRECT
    assert g({"kind": "numeric", "answer": "1/2"}, "0.5")["status"] == CORRECT


def test_A02_unexpanded_equivalent_without_form_requirement():
    r = g({"kind": "expression", "answer": "x^2+2x+1"}, "(x+1)^2")
    assert r["status"] == CORRECT and r["score"] == 5
    assert g({"kind": "expression", "answer": "x²+2x+1"}, "(x+1)²")["status"] == CORRECT


def test_A03_form_requirement_is_enforced():
    rule = {"kind": "expression", "answer": "x^2+2x+1", "required_form": "expanded"}
    r = g(rule, "(x+1)^2")
    assert r["status"] != CORRECT and r["score"] != 5
    assert g(rule, "1+2x+x^2")["status"] == CORRECT
    r = g({**rule, "on_form_violation": "review"}, "(x+1)^2")
    assert r["status"] == REVIEW and r["score"] is None
    assert g({"kind": "numeric", "answer": "1/2", "required_form": "lowest_terms"}, "2/4")["status"] == INCORRECT


def test_A04_A05_tolerance():
    rule = {"kind": "numeric", "answer": "3.14", "tolerance": {"abs": 0.01}}
    assert g(rule, "3.145")["status"] == CORRECT
    assert g(rule, "3.15")["status"] == CORRECT          # boundary is inclusive, exact arithmetic
    assert g(rule, "3.20")["status"] == INCORRECT


def test_A06_domain_unknown_is_review():
    r = g({"kind": "expression", "answer": "1"}, "x/x")
    assert r["status"] == REVIEW and r["score"] is None
    assert g({"kind": "expression", "answer": "1", "domain": ["x != 0"]}, "x/x")["status"] == CORRECT


def test_A07_units():
    assert g({"kind": "quantity", "answer": "1 m"}, "100 cm")["status"] == CORRECT
    assert g({"kind": "quantity", "answer": "1 m"}, "1000mm")["status"] == CORRECT
    assert g({"kind": "quantity", "answer": "1 m", "unit_policy": "exact"}, "100 cm")["status"] == INCORRECT
    assert g({"kind": "quantity", "answer": "1 m"}, "1 kg")["status"] == INCORRECT
    assert g({"kind": "quantity", "answer": "36 km/h"}, "10 m/s")["status"] == CORRECT
    # a missing unit is not silently judged unless the rule says how
    assert g({"kind": "quantity", "answer": "1 m"}, "1")["status"] == REVIEW


def test_A08_unprovable_equivalence_is_review_not_incorrect():
    # a true identity the symbolic simplifier cannot prove
    r = g({"kind": "expression", "answer": "cos(x)^6+sin(x)^6"}, "1-3sin(x)^2cos(x)^2")
    assert r["status"] == REVIEW and r["score"] is None
    # but a counterexample is proof of non-equivalence
    assert g({"kind": "expression", "answer": "x^2+2x+1"}, "(x-1)^2")["status"] == INCORRECT


def test_parse_failure_is_never_incorrect():
    for bad in ["x2", "sin x", "((x+1", "x==1", "2 3"]:
        assert g({"kind": "expression", "answer": "x+1"}, bad)["status"] == REVIEW


def test_other_kinds():
    assert g({"kind": "equation", "answer": "y=2x+1"}, "2y-4x=2")["status"] == CORRECT
    assert g({"kind": "equation", "answer": "y=2x+1"}, "y=2x-1")["status"] == INCORRECT
    assert g({"kind": "solution_set", "answer": "x=2, x=3"}, "x=3, x=2")["status"] == CORRECT
    assert g({"kind": "solution_set", "answer": "x=2, x=3"}, "x=2")["status"] == INCORRECT
    assert g({"kind": "vector", "answer": "(4, 3)"}, "[4,3]")["status"] == CORRECT
    assert g({"kind": "matrix", "answer": "[[1,2],[3,4]]"}, "[[1,2],[3,5]]")["status"] == INCORRECT
    assert g({"kind": "choice", "answer": "イ, エ"}, "エ,イ")["status"] == CORRECT
    assert g({"kind": "choice", "answer": "イ, エ"}, "イ")["status"] == INCORRECT
    assert g({"kind": "text", "answer": "ニュートン"}, "ﾆｭｰﾄﾝ")["status"] == CORRECT
    assert g({"kind": "text", "answer": "ニュートン"}, "N")["status"] == REVIEW


def test_partial_only_from_rule():
    rule = {"kind": "expression", "answer": "2x", "partial": [{"answer": "-2x", "points": 2}]}
    r = g(rule, "-2x")
    assert r["status"] == PARTIAL and r["score"] == 2
    assert g(rule, "3x")["status"] == INCORRECT


def test_A09_A10_manual_and_work_required():
    assert g({"kind": "manual"}, "[記述解答]")["status"] == MANUAL
    r = g({"kind": "expression", "answer": "3x^2", "requires_work": True}, "3x^2")
    assert r["status"] == MANUAL and r["score"] is None


def test_A12_A13_blank_and_unreadable_are_distinct():
    rule = {"kind": "numeric", "answer": "1"}
    blank = g(rule, "", "blank")
    unread = g(rule, "", "unreadable")
    assert blank["status"] == NO_ANSWER and blank["score"] == 0
    assert unread["status"] == RECOGNITION and unread["score"] is None
    assert g(rule, "7", "uncertain")["status"] == RECOGNITION


def test_A18_deterministic():
    rule = {"kind": "expression", "answer": "x^2+2x+1", "required_form": "expanded"}
    outs = [g(rule, a) for a in ["(x+1)^2", "x^2+2x+1", "x/x", "(x-1)^2"] for _ in range(3)]
    for i in range(0, len(outs), 3):
        assert outs[i] == outs[i + 1] == outs[i + 2]


@pytest.mark.parametrize("payload", [
    "__import__('os').system('touch /tmp/snapscore_pwned')",
    "eval(\"1\")", "exec('x=1')", "lambda: 1", "open('/etc/passwd')", "x.__class__",
    "1; import os", "`id`", "$(id)",
])
def test_A26_code_is_never_executed(payload):
    r = g({"kind": "expression", "answer": "1"}, payload)
    assert r["status"] in (REVIEW, INCORRECT)
    assert r["score"] in (None, 0)
    assert not os.path.exists("/tmp/snapscore_pwned")
    assert validate_rule({"kind": "expression", "points": 1, "answer": payload})


@pytest.mark.parametrize("payload", ["9^9^9^9", "(" * 300 + "x" + ")" * 300, "x" * 399,
                                     "1" * 300, "30!", "100!", "(x+1)^64*(x-1)^64"])
def test_complex_input_is_bounded(payload):
    t = time.time()
    r = g({"kind": "expression", "answer": "x"}, payload)
    assert time.time() - t < 10
    assert r["status"] in (REVIEW, INCORRECT)


def test_ambiguous_reading_routes_only_when_it_matters():
    """A recognized letter whose case is uncertain (x / X) must not decide the score by guesswork."""
    rule = {"kind": "expression", "answer": "3x^2", "points": 5}
    r = grade_readings(rule, "3x^2", "recognized", ["3X^2"])
    assert r["status"] == RECOGNITION and r["score"] is None
    assert {o["reading"] for o in r["checks"][0]["outcomes"]} == {"3x^2", "3X^2"}
    # both readings are wrong: the result does not depend on the ambiguity
    r = grade_readings(rule, "x^3", "recognized", ["X^3"])
    assert r["status"] == INCORRECT and r["score"] == 0
    # without alternatives it is plain grade()
    assert grade_readings(rule, "3x^2", "recognized")["status"] == CORRECT
