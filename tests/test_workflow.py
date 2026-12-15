"""End-to-end behaviour through the real pipeline (synthetic scans, Tesseract,
engine, SQLite). Covers A09-A13, A15, A19-A21, A24, A25 and B01-B08."""
import json

import pytest

from snapscore.engine import RECOGNITION
from snapscore.service import Conflict
from conftest import setup_exam, student_pdf

S1 = {"1-1": "2/4", "1-2": "x^2+2x+1", "1-3": "x=2", "2": "3.14", "3": "100 cm", "4": "イ,エ",
      "5": "1", "6": "@proof", "7": "(4,3)", "8": "3x^2"}


def cell(E, sid, iid):
    for row in E.results()["rows"]:
        if row["student"]["id"] == sid:
            return row["cells"][iid], row
    raise KeyError(sid)


def test_B01_registration_extracts_and_flags(app, user):
    E = app.exam(app.create_exam("x", user), user)
    paper = "問1 1+1 を計算せよ。 [3点]\n問2 2+2 を計算せよ。\n問3 3+3 を計算せよ。 [3点]"
    key = "問1 2\n問2 4\n問4 9"
    r = E.register_documents(paper, key)
    items = {i["id"]: i for i in E.items()}
    assert set(items) == {"1", "2", "3"}
    assert items["1"]["answer_text"] == "2" and items["1"]["points"] == 3
    assert "配点が見つかりません" in items["2"]["issues"]               # not guessed
    assert "対応する模範解答が見つかりません" in items["3"]["issues"]
    assert any("4" in i for i in r["issues"])                         # orphan answer reported
    with pytest.raises(Conflict):
        E.confirm_item("2")                                           # points unknown -> cannot confirm
    E.save_item("2", "問2", items["2"]["question_text"], "4", 3)       # person corrects
    E.confirm_item("2")
    rid = E.propose_rules(["2"])["2"]["rule_id"]
    E.approve_rule(rid)
    assert E.approved_rule("2")["rule"]["answer"] == "4"


def test_B02_classification_and_split(app, user):
    E = setup_exam(app, user, approve=False)
    rules = {i["id"]: E.rules(i["id"])[0]["rule"] for i in E.items()}
    assert rules["6"]["kind"] == "manual"                     # proof
    assert rules["8"]["requires_work"] is True                # work required
    assert rules["1-2"]["required_form"] == "expanded"
    assert rules["2"]["tolerance"] == {"abs": 0.01}           # only because the key states it
    assert "tolerance" not in rules["1-1"]
    E2 = app.exam(app.create_exam("split", user), user)
    E2.register_documents("問1 a=b を証明せよ。また a の値を求めよ。 [10点]", "問1 a=1")
    rule, notes = __import__("snapscore.examparse", fromlist=["x"]).propose_rule(E2.items()[0])
    assert rule["kind"] == "manual" and any("分割" in n for n in notes)
    ids = E2.split_item("1", [{"label": "問1 証明", "points": 6, "box_height": 60},
                              {"label": "問1 値", "points": 4, "answer_text": "1"}])
    assert len(ids) == 2
    with pytest.raises(ValueError):
        E2.split_item(ids[0], [{"points": 1}, {"points": 1}])  # point totals must match


def test_A15_unapproved_rule_never_scores(app, user):
    E = setup_exam(app, user, approve=False)
    E.ingest_sheet(student_pdf(E, "240001", S1), "s.pdf")
    res = E.results()
    assert all(c["score"] is None for row in res["rows"] for c in row["cells"].values())
    assert res["counts"]["no_rule"] == 10
    with pytest.raises(Conflict):
        E.finalize()
    with pytest.raises(Conflict):  # approval requires a confirmed item
        E2 = setup_exam(app, user, approve=False)
        E2.save_item("1-1", "問1(1)", "q", "1/2", 5)
        E2.approve_rule(E2.save_rule("1-1", {"kind": "numeric", "points": 5, "answer": "1/2"}))


@pytest.fixture
def graded(app, user):
    E = setup_exam(app, user)
    S2 = dict(S1, **{"1-1": "1/3", "5": "@ambiguous17", "1-3": "", "2": "@scribble", "6": ""})
    E.ingest_sheet(student_pdf(E, "240001", S1), "a.pdf")
    E.ingest_sheet(student_pdf(E, "240002", S2), "b.pdf")
    return E


def test_full_flow_A09_A11_A12_A13_A21_finalize_export(graded):
    E = graded
    c, row = cell(E, "240001", "6")
    assert c["group"] == "manual" and c["score"] is None                  # A09 proof
    c, _ = cell(E, "240001", "8")
    assert c["group"] in ("manual", "recognition") and c["score"] is None  # A10 work required
    if c["group"] == "recognition":
        E.correct_answer(c["answer_id"], "3x^2")
        c, _ = cell(E, "240001", "8")
        assert c["group"] == "manual" and c["score"] is None
    c, _ = cell(E, "240002", "5")
    assert c["group"] == "recognition" and c["recog"] in ("uncertain", "unreadable")  # A11
    blank, _ = cell(E, "240002", "1-3")
    scrib, _ = cell(E, "240002", "2")
    assert blank["status"] == "no_answer" and blank["score"] == 0         # A12
    assert scrib["status"] == RECOGNITION and scrib["score"] is None      # A13 distinct from blank
    # A21: undecided cells are not zero and block finalization
    assert row["total"] is None and row["pending"] > 0
    with pytest.raises(Conflict):
        E.finalize()
    csv_text = E.export("csv")[0].decode("utf-8-sig")
    assert "未確定 (暫定)" in csv_text
    # people resolve everything: recognition review + manual grading
    for _ in range(3):
        for q in E.queue("recognition"):
            truth = {"240001": S1, "240002": dict(S1, **{"5": "1", "2": "3.1"})}[q["student_id"]][q["item_id"]]
            E.correct_answer(q["answer_id"], truth)
        for grp in ("manual", "review"):
            for q in E.queue(grp):
                E.manual_grade(q["answer_id"], 4, "ok")
    assert E.finalize_blockers() == []
    E.finalize()
    data = json.loads(E.export("json")[0])
    assert data["finalized"] is True
    s1 = next(s for s in data["students"] if s["student_id"] == "240001")
    assert s1["total"] == sum(i["score"] for i in s1["items"].values())
    with pytest.raises(Conflict):
        E.manual_grade(E.queue("human")[0]["answer_id"] if E.queue("human") else 1, 1)


def test_A19_duplicate_registration(graded):
    E = graded
    n_answers = E.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
    again = E.ingest_sheet(student_pdf(E, "240001", S1), "again.pdf")       # identical file
    assert again["duplicate"] is True
    rescan = E.ingest_sheet(student_pdf(E, "240001", S1, seed=99), "rescan.pdf")  # same student, new scan
    assert rescan["duplicate"] is False
    assert E.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == n_answers
    issues = [i for p in E.attention()["pages"] for i in p["issues"]]
    assert any("重複" in i for i in issues)
    g = E.grade()
    assert g["changed"] == 0                                                 # A18 idempotent regrade


def test_A20_human_grade_not_overwritten(graded):
    E = graded
    aid = cell(E, "240001", "1-1")[0]["answer_id"]
    assert E.current_grade(aid)["score"] == 5
    E.manual_grade(aid, 3, "途中の約分が不十分")
    # rule change + automatic regrade
    rid = E.save_rule("1-1", {"kind": "numeric", "points": 5, "answer": "1/2", "required_form": "lowest_terms"})
    E.approve_rule(rid)
    cur = E.current_grade(aid)
    assert cur["source"] == "human" and cur["score"] == 3
    assert cell(E, "240001", "1-1")[0]["group"] == "conflict"
    E.resolve_conflict(aid, accept=False)
    assert E.current_grade(aid)["score"] == 3


def test_A24_rule_change_impact_and_history(graded):
    E = graded
    old = E.approved_rule("1-1")
    pv = E.preview_rule_change("1-1", {"kind": "numeric", "points": 5, "answer": "1/2",
                                       "required_form": "lowest_terms"})
    changed = {c["student_id"]: c for c in pv["changes"]}
    assert changed["240001"]["old_score"] == 5 and changed["240001"]["new_score"] == 0
    rid = E.save_rule("1-1", {"kind": "numeric", "points": 5, "answer": "1/2", "required_form": "lowest_terms"})
    E.approve_rule(rid)
    statuses = {r["version"]: r["status"] for r in E.rules("1-1")}
    assert statuses[old["version"]] == "superseded"
    aid = cell(E, "240001", "1-1")[0]["answer_id"]
    hist = E.answer_detail(aid)["history"]
    assert [h["score"] for h in hist if h["state"] == "history"] == [5]
    assert E.current_grade(aid)["score"] == 0


def test_A25_evidence_traceable(graded):
    E = graded
    aid = cell(E, "240001", "3")[0]["answer_id"]
    d = E.answer_detail(aid)
    assert E.file_path(d["answer"]["crop_path"]).exists()          # original answer image
    assert E.file_path(d["page"]["image_path"]).exists()           # whole page
    assert d["page"]["filename"] == "a.pdf"
    if d["current"]["status"] == "correct":
        assert d["current"]["evidence"][0]["against"] == "1 m"
        assert d["current"]["rule_id"] == d["approved_rule"]["id"]


def test_B06_bulk_and_sequential(graded):
    E = graded
    before = E.metrics()
    groups = E.answer_groups("7")
    key = next(iter(groups))
    n = E.bulk_grade("7", key, 5)
    assert n == len(groups[key])
    after = E.metrics()
    # one bulk operation is measured as one human operation, however many answers it decided
    assert after["human_operations"] == before["human_operations"] + 1
    assert after["answers_without_human_action"] == before["answers_without_human_action"] - n
    q_item = E.queue("manual", item_id="8")
    assert all(x["item_id"] == "8" for x in q_item)
    q_student = E.queue("manual", student_id="240001")
    assert all(x["student_id"] == "240001" for x in q_student)


def test_access_control(app, user, graded):
    app.create_user("other", "password456", "grader")
    other = app.user("other")
    with pytest.raises(PermissionError):
        app.exam(graded.id, other)
    assert app.list_exams(other) == []
    app.add_member(graded.id, "other", user)
    assert app.exam(graded.id, other).title


def test_missing_page_and_wrong_exam(app, user):
    E = setup_exam(app, user)
    E.ingest_sheet(student_pdf(E, "240003", S1, drop_pages=(2,)), "half.pdf")
    assert E.missing_pages() == [{"student_id": "240003", "pages": [2]}]
    assert any("解答なし" in b for b in E.finalize_blockers())
    other = setup_exam(app, user, title="別の試験")
    other.ingest_sheet(student_pdf(E, "240004", S1), "wrong.pdf")
    issues = [i for p in other.attention()["pages"] for i in p["issues"]]
    assert any("登録された試験の解答用紙ではありません" in i or "識別" in i for i in issues)


def test_bad_quality_and_ambiguous_id(app, user):
    E = setup_exam(app, user)
    E.ingest_sheet(student_pdf(E, "240005", S1, quality="lowres"), "low.pdf")
    E.ingest_sheet(student_pdf(E, "240006", S1, quality="blurry"), "blur.pdf")
    E.ingest_sheet(student_pdf(E, "240007", S1, ambiguous_bubble=True), "id.pdf")
    issues = " ".join(i for p in E.attention()["pages"] for i in p["issues"])
    assert "解像度" in issues and "ぼやけ" in issues and "学籍番号を認識できません" in issues
    assert E.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 0  # nothing auto-attributed
    page = next(p for p in E.attention()["pages"] if "学籍番号" in " ".join(p["issues"]))
    E.assign_page(page["id"], "240007")                                 # a person decides
    assert E.db.execute("SELECT COUNT(*) FROM answers WHERE student_id='240007'").fetchone()[0] > 0


def test_delete_exam_removes_everything(app, user, graded):
    d = graded.dir
    assert any(d.rglob("*.png"))
    graded.close()
    app.delete_exam(graded.id, user)
    assert not d.exists()
    assert app.list_exams(user) == []
