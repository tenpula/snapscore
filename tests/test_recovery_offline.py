"""A17/A27 (offline, no external traffic) and A23 (forced kill) as real runs."""
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _can_unshare():
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _can_unshare(), reason="network namespaces unavailable")
def test_A17_A27_whole_workflow_without_network():
    """Runs the Definition-of-Done script in a namespace that has no network at all."""
    r = subprocess.run(["unshare", "-rn", sys.executable, os.path.join(ROOT, "scripts", "offline_e2e.py")],
                       capture_output=True, text=True, timeout=1200, cwd=ROOT)
    report = json.loads(r.stdout[r.stdout.index("{"):])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert report["internet_reachable"] is False
    assert report["external_connection_attempts"] == []
    assert report["steps"]["8_finalized"]["finalized"] is True


CHILD = textwrap.dedent("""
    import sys, os, time
    sys.path.insert(0, {root!r}); sys.path.insert(0, {tests!r})
    from snapscore.service import App
    from conftest import setup_exam, student_pdf
    app = App({data!r})
    if not app.has_users():
        app.create_user("teacher", "password123", "admin")
    u = app.user("teacher")
    E = setup_exam(app, u)
    S = {{"1-1": "2/4", "5": "1", "7": "(4,3)"}}
    E.ingest_sheet(student_pdf(E, "240001", S), "a.pdf")
    aid = E.db.execute("SELECT id FROM answers WHERE item_id='6'").fetchone()[0]
    E.manual_grade(aid, 7, "human decision")
    pdfs = [student_pdf(E, str(240010 + i), S) for i in range(6)]
    print("EXAM", E.id, aid, flush=True)
    for i, p in enumerate(pdfs):
        E.ingest_sheet(p, f"b{{i}}.pdf", process=False)
    print("PROCESSING", flush=True)
    E.run_jobs()
    print("DONE", flush=True)
""")


def test_A23_forced_kill_keeps_committed_data(tmp_path):
    data = tmp_path / "data"
    code = CHILD.format(root=ROOT, tests=os.path.join(ROOT, "tests"), data=str(data))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=ROOT)
    exam_id = aid = None
    for line in p.stdout:
        if line.startswith("EXAM"):
            _, exam_id, aid = line.split()
        if line.startswith("PROCESSING"):
            time.sleep(4)  # in the middle of recognition / grading
            p.send_signal(signal.SIGKILL)
            break
    p.wait(30)
    assert p.returncode == -signal.SIGKILL and exam_id
    sys.path.insert(0, ROOT)
    from snapscore.service import App
    app = App(data)
    E = app.exam(exam_id, app.user("teacher"))
    assert E.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    g = E.current_grade(int(aid))
    assert g["source"] == "human" and g["score"] == 7                  # confirmed result survived
    assert E.db.execute("SELECT COUNT(*) FROM sheets").fetchone()[0] == 7  # registered files survived
    assert all(E.approved_rule(i["id"]) for i in E.items())
    pending = [j for j in E.jobs() if j["status"] != "done"]
    assert pending                                                     # the interrupted work is visible
    E.run_jobs()                                                       # re-run only what is unfinished
    assert all(j["status"] == "done" for j in E.jobs())
    n = E.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
    assert n == 7 * 10
    dup = E.db.execute("SELECT COUNT(*) FROM (SELECT answer_id FROM grades WHERE state='current' "
                       "GROUP BY answer_id HAVING COUNT(*) > 1)").fetchone()[0]
    assert dup == 0
    E.run_jobs()
    E.grade()
    assert E.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == n  # no duplicate registration
    assert E.current_grade(int(aid))["score"] == 7
