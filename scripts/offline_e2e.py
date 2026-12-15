"""Definition-of-Done run: the whole workflow on synthetic data, offline.

Run it inside a network namespace without any network, e.g.
    unshare -rn python3 scripts/offline_e2e.py [--model /path/model.gguf]
Steps: register paper + key -> local LLM proposals -> human approval ->
register sheets of several students -> recognition -> automatic grading ->
routing of undecidable answers / proofs to people -> human grading/corrections
-> finalize -> export. Prints a JSON report; exit code 0 only if all steps hold.
"""
import argparse
import json
import os
import socket
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def internet_reachable() -> bool:
    """Probe (before the guard is installed) whether this process has any network."""
    try:
        with socket.socket() as s:
            s.settimeout(3)
            return s.connect_ex(("1.1.1.1", 443)) == 0
    except OSError:
        return False


REACHABLE = internet_reachable()

from snapscore import netguard  # noqa: E402

netguard.install()

from snapscore import llm, synth  # noqa: E402
from snapscore.service import App  # noqa: E402

TRUTH = {sid: dict(a) for sid, a in synth.DEMO_STUDENTS.items()}
TRUTH["240004"]["1-1"] = "1/2"     # what a person reads from the scribble image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("SNAPSCORE_LLM_MODEL_PATH", "/home/user/models/smollm2.gguf"))
    args = ap.parse_args()
    report = {"steps": {}}
    report["internet_reachable"] = REACHABLE  # must be False when run under `unshare -rn`
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        runtime = llm.LlamaCppRuntime(args.model) if os.path.exists(args.model) else None
        app = App(td, runtime)
        app.create_user("teacher", "password123", "admin")
        u = app.user("teacher")
        E = app.exam(app.create_exam("オフライン確認テスト", u), u)
        r = E.register_documents(synth.QUESTION_PAPER, synth.ANSWER_KEY)
        report["steps"]["1_register"] = r
        for it in E.items():
            if it["id"] == "6":
                E.save_item(it["id"], it["label"], it["question_text"], it["answer_text"], it["points"], 60)
            E.confirm_item(it["id"])
        llm_res = E.propose_rules(use_llm=True) if runtime else {}
        heur = E.propose_rules(use_llm=False)
        report["steps"]["2_llm_proposals"] = {
            "model": runtime.name if runtime else None,
            "accepted": sorted(k for k, v in llm_res.items() if v["rule_id"]),
            "rejected": {k: v["errors"] for k, v in llm_res.items() if not v["rule_id"]}}
        # 3. a person reviews: approve the LLM proposal where it matches the person's own
        #    rule (the heuristic draft here), otherwise approve the person's rule.
        approved = {}
        for iid, h in heur.items():
            lid = llm_res.get(iid, {}).get("rule_id")
            lrule = next((x["rule"] for x in E.rules(iid) if x["id"] == lid), None) if lid else None
            hrule = next(x["rule"] for x in E.rules(iid) if x["id"] == h["rule_id"])
            rid = lid if lrule == hrule else h["rule_id"]
            E.approve_rule(rid, regrade=False)
            approved[iid] = "llm" if rid == lid else "human"
        report["steps"]["3_approved"] = approved
        pdf = E.answer_sheet_pdf()
        for sid, ans in synth.DEMO_STUDENTS.items():
            E.ingest_sheet(synth.make_student_pdf(pdf, E.layout(), sid, ans, seed=int(sid)), f"{sid}.pdf")
        res = E.results()
        report["steps"]["4_5_6_after_auto"] = {k: v for k, v in res["counts"].items() if v}
        # 7. people: compare images, correct readings, grade proofs/work/undecided answers
        human = 0
        for _ in range(3):
            for q in E.queue("recognition"):
                E.correct_answer(q["answer_id"], TRUTH[q["student_id"]][q["item_id"]].replace("@proof", "[記述]"))
                human += 1
            for grp in ("manual", "review"):
                for q in E.queue(grp):
                    it = E.item(q["item_id"])
                    E.manual_grade(q["answer_id"], it["points"], "確認済み")
                    human += 1
        report["steps"]["7_human_actions"] = human
        blockers = E.finalize_blockers()
        E.finalize()
        data = json.loads(E.export("json")[0])
        csv_bytes = E.export("csv")[0]
        report["steps"]["8_finalized"] = {"blockers_before": blockers, "finalized": data["finalized"],
                                          "totals": {s["student_id"]: s["total"] for s in data["students"]},
                                          "csv_bytes": len(csv_bytes)}
        report["metrics"] = E.metrics()
    report["seconds"] = round(time.time() - t0, 1)
    report["external_connection_attempts"] = [a for a in netguard.attempts if not a[2]]
    ok = (data["finalized"] and all(t is not None for t in report["steps"]["8_finalized"]["totals"].values())
          and not report["external_connection_attempts"] and not report["internet_reachable"])
    report["ok"] = bool(ok)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
