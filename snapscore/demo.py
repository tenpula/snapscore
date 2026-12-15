"""Build a demo exam from synthetic data (no real exam or student data)."""
from __future__ import annotations

import getpass
import os

from . import synth
from .service import App


def build_exam(app: App, user: dict, runtime=None, students=None, title="確認テスト (デモ・人工データ)",
               style="print"):
    eid = app.create_exam(title, user)
    E = app.exam(eid, user)
    E.register_documents(synth.QUESTION_PAPER, synth.ANSWER_KEY)
    for it in E.items():
        if it["id"] == "6":  # proof: give it a large answer box
            E.save_item(it["id"], it["label"], it["question_text"], it["answer_text"], it["points"], 60)
        E.confirm_item(it["id"])
    props = E.propose_rules(use_llm=False)
    llm_props = E.propose_rules(use_llm=True) if runtime else {}
    for iid, p in props.items():
        lp = llm_props.get(iid, {})
        # in the demo the heuristic proposal is approved; LLM proposals stay visible for comparison
        rid = p.get("rule_id") or lp.get("rule_id")
        if rid:
            E.approve_rule(rid, regrade=False)
    pdf = E.answer_sheet_pdf()
    for sid, answers in (students or synth.DEMO_STUDENTS).items():
        E.ingest_sheet(synth.make_student_pdf(pdf, E.layout(), sid, answers, seed=int(sid), style=style), f"scan_{sid}.pdf")
    return E


def run_demo(data_dir, username, runtime=None):
    app = App(data_dir, runtime)
    user = app.user(username)
    if not user:
        pw = os.environ.get("SNAPSCORE_PASSWORD") or getpass.getpass(f"{username} のパスワード (新規作成): ")
        app.create_user(username, pw, "admin")
        user = app.user(username)
    E = build_exam(app, user, runtime)
    res = E.results()
    print(f"デモ試験を作成しました: {E.title} (id {E.id})")
    print("状態別件数:", {k: v for k, v in res["counts"].items() if v})
    print("確定前に必要な作業:", E.finalize_blockers())
