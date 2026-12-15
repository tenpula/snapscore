"""Web UI behaviour over HTTP (Flask test client)."""
import re
import time

import pytest

from snapscore.web import create_app
from conftest import setup_exam, student_pdf


def token(client, path="/"):
    return re.search(r'name="csrf" value="(\w+)"', client.get(path).text).group(1)


def login(client, user="teacher", pw="password123"):
    t = token(client, "/login")
    return client.post("/login", data={"username": user, "password": pw, "csrf": t})


@pytest.fixture
def env(app, user):
    E = setup_exam(app, user)
    E.ingest_sheet(student_pdf(E, "240001", {"1-1": "2/4", "6": "@proof", "7": "(4,3)"}), "a.pdf")
    return app, E, create_app(app).test_client()


def test_login_required_and_csrf(env):
    app, E, c = env
    assert c.get(f"/e/{E.id}").status_code == 302
    assert c.get(f"/e/{E.id}/export.csv").status_code == 302
    assert login(c, pw="wrong").status_code == 200        # stays on login page
    assert login(c).status_code == 302
    assert c.post(f"/e/{E.id}/action", data={"action": "regrade", "csrf": "forged"}).status_code == 400


def test_no_access_to_other_exams(env):
    app, E, c = env
    app.create_user("grader2", "password999", "grader")
    login(c, "grader2", "password999")
    for path in [f"/e/{E.id}", f"/e/{E.id}/results", f"/e/{E.id}/export.csv", f"/e/{E.id}/backup.zip"]:
        assert c.get(path).status_code == 404
    crop = E.db.execute("SELECT crop_path FROM answers LIMIT 1").fetchone()[0]
    assert c.get(f"/e/{E.id}/file/{crop}").status_code == 404


def test_pages_render_without_external_resources(env):
    app, E, c = env
    login(c)
    aid = E.queue("manual")[0]["answer_id"]
    paths = ["/", f"/e/{E.id}", f"/e/{E.id}/items", f"/e/{E.id}/items/1-2", f"/e/{E.id}/sheets",
             f"/e/{E.id}/results", f"/e/{E.id}/queue/manual", f"/e/{E.id}/a/{aid}", f"/e/{E.id}/bulk/7",
             f"/e/{E.id}/audit", f"/e/{E.id}/register", "/users"]
    for p in paths:
        r = c.get(p)
        assert r.status_code == 200, p
        assert not re.search(r'(src|href)="(https?:)?//', r.text), p
        assert "default-src 'self'" in r.headers["Content-Security-Policy"]
        assert r.headers["Cache-Control"] == "no-store"
    assert c.get(f"/e/{E.id}/file/../exam.db").status_code == 404
    assert c.get(f"/e/{E.id}/file/files/x").status_code == 404
    assert c.get(f"/e/{E.id}/sheet.pdf").data[:5] == b"%PDF-"


def test_manual_grade_and_finalize_over_http(env):
    app, E, c = env
    login(c)
    t = token(c, f"/e/{E.id}")
    aid = E.queue("manual")[0]["answer_id"]
    for q in E.queue("recognition"):  # (if any reading was uncertain, a person confirms it first)
        c.post(f"/e/{E.id}/a/{q['answer_id']}", data={"action": "correct", "text": "(4,3)" if q["item_id"] == "7"
                                                      else "2/4", "csrf": t})
    r = c.post(f"/e/{E.id}/action", data={"action": "finalize", "csrf": t}, follow_redirects=True)
    assert "確定できません" in r.text and "手動採点待ち" in r.text and not E.finalized
    page = c.get(f"/e/{E.id}/a/{aid}").text
    assert "手動採点が必要な理由" in page and "模範解答" in page and "/file/crops/" in page
    r = c.post(f"/e/{E.id}/a/{aid}", data={"action": "grade", "score": "99", "csrf": t})
    assert E.current_grade(aid)["status"] == "manual_pending"     # out of range refused
    r = c.post(f"/e/{E.id}/a/{aid}", data={"action": "grade", "score": "8", "comment": "良い", "csrf": t})
    g = E.current_grade(aid)
    assert g["source"] == "human" and g["score"] == 8 and g["grader"] == "teacher"
    assert "未確定" in c.get(f"/e/{E.id}/export.csv").data.decode("utf-8-sig")
    r = c.post(f"/e/{E.id}/action", data={"action": "finalize", "csrf": t}, follow_redirects=True)
    assert "成績を確定しました" in r.text and E.finalized
    csv = c.get(f"/e/{E.id}/export.csv").data.decode("utf-8-sig")
    assert "確定済み" in csv and "240001" in csv
    r = c.post(f"/e/{E.id}/a/{aid}", data={"action": "grade", "score": "1", "csrf": t})
    assert E.current_grade(aid)["score"] == 8                      # finalized grades are frozen


def test_human_grading_time_is_measured_from_real_operations(env):
    """Grading time is measured from what graders actually do through the UI (timestamps), not estimated."""
    app, E, c = env
    login(c)
    t = token(c, f"/e/{E.id}")
    aid = E.queue("manual")[0]["answer_id"]
    before = E.metrics()
    c.post(f"/e/{E.id}/a/{aid}", data={"action": "grade", "score": "5", "csrf": t})
    time.sleep(1.2)  # the grader looks at the next answer
    c.post(f"/e/{E.id}/a/{aid}", data={"action": "grade", "score": "6", "comment": "見直し", "csrf": t})
    m = E.metrics()
    assert m["human_operations"] == before["human_operations"] + 2
    assert 1.2 <= m["human_active_seconds"] - before["human_active_seconds"] < 10
    assert m["human_seconds_per_operation"] is not None


def test_time_study_measures_manual_vs_assisted_grading_time(env):
    """Grading-time reduction is computed from two measurements, never estimated: server-timed
    grading of a sample without the system, and the timed operations of graders using it."""
    app, E, c = env
    login(c)
    t = token(c, f"/e/{E.id}")
    before = {a["id"]: E.current_grade(a["id"]) for a in E.db.execute("SELECT id FROM answers")}
    page = c.get(f"/e/{E.id}/timing?go=1").text
    assert "認識結果や自動採点の結果は表示しません" in page and "/file/crops/" in page
    aid = int(re.search(r'name="answer_id" value="(\d+)"', page).group(1))
    assert "認識結果:" not in page                           # traditional grading: image only
    time.sleep(1.1)
    c.post(f"/e/{E.id}/timing", data={"answer_id": aid, "score": "0", "csrf": t})
    s = E.time_study()
    assert s["sample_measured"] == 1 and s["manual_seconds_per_answer"] >= 1.1
    assert "time_reduction" not in s                          # assisted grading not finished yet
    assert {a: E.current_grade(a) for a in before} == before  # study scores never touch grades
    # finish the real grading with the system (as the finalize test does), then the reduction appears
    for q in E.queue("recognition"):
        c.post(f"/e/{E.id}/a/{q['answer_id']}", data={"action": "correct", "text": "(4,3)" if q["item_id"] == "7"
                                                      else "2/4", "csrf": t})
    for q in E.queue("manual"):
        c.post(f"/e/{E.id}/a/{q['answer_id']}", data={"action": "grade", "score": "8", "csrf": t})
    s = E.time_study()
    assert s["grading_complete"] and "time_reduction" in s
    assert s["time_reduction"] == round(1 - s["assisted_seconds_measured"] / s["manual_seconds_all_answers"], 4)
    assert "採点時間の削減率" in c.get(f"/e/{E.id}/timing").text
