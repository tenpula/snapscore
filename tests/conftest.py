"""Shared fixtures. All data is synthetic (see snapscore/synth.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snapscore import synth  # noqa: E402
from snapscore.service import App  # noqa: E402


def setup_exam(app, user, title="テスト", approve=True, students=()):
    eid = app.create_exam(title, user)
    E = app.exam(eid, user)
    E.register_documents(synth.QUESTION_PAPER, synth.ANSWER_KEY)
    for it in E.items():
        if it["id"] == "6":
            E.save_item(it["id"], it["label"], it["question_text"], it["answer_text"], it["points"], 60)
        E.confirm_item(it["id"])
    props = E.propose_rules()
    if approve:
        for p in props.values():
            if p["rule_id"]:
                E.approve_rule(p["rule_id"], regrade=False)
    return E




@pytest.fixture
def app(tmp_path):
    a = App(tmp_path / "data")
    a.create_user("teacher", "password123", "admin")
    return a


@pytest.fixture
def user(app):
    return app.user("teacher")


_PDF_CACHE = {}


def student_pdf(E, sid, answers, seed=None, **kw):
    """Synthetic scanned sheet for this exam (cached per layout + content)."""
    lay = E.freeze_layout()
    key = (lay["exam_code"], sid, tuple(sorted(answers.items())), seed, tuple(sorted(kw.items())))
    if key not in _PDF_CACHE:
        template = E.answer_sheet_pdf()
        _PDF_CACHE[key] = synth.make_student_pdf(template, lay, sid, answers, seed=seed or int(sid), **kw)
    return _PDF_CACHE[key]
