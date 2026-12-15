"""Local web UI. Binds to 127.0.0.1 by default; no external assets."""
from __future__ import annotations

import functools
import json
import os
import secrets
import time

from flask import (Flask, Response, abort, flash, g, redirect, render_template, request, send_file,
                   session, url_for)

from .engine import RECOG_LABELS, STATUS_LABELS
from . import digits
from .service import GRADE_GROUPS, App, Conflict, Denied
from .store import atomic_write


def create_app(app: App) -> Flask:
    web = Flask(__name__)
    key_path = app.root.root / "secret.key"
    if not key_path.exists():
        atomic_write(key_path, secrets.token_bytes(32))
    web.secret_key = key_path.read_bytes()
    web.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict",
                      MAX_CONTENT_LENGTH=200 * 1024 * 1024)
    web.jinja_env.globals.update(STATUS=STATUS_LABELS, RECOG=RECOG_LABELS, GROUPS=GRADE_GROUPS)
    web.jinja_env.filters["dt"] = lambda ts: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts else ""
    web.jinja_env.filters["pretty"] = lambda o: json.dumps(o, ensure_ascii=False, indent=2)

    @web.after_request
    def headers(resp):
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; "
                                                   "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                                                   "connect-src 'self'; form-action 'self'; frame-ancestors 'none'")
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @web.before_request
    def load_user():
        g.user = app.user(session["u"]) if session.get("u") else None
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        if request.method == "POST" and request.form.get("csrf") != session["csrf"]:
            abort(400, "CSRF token mismatch")

    def login_required(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            if not g.user:
                return redirect(url_for("login", next=request.path))
            return fn(*a, **kw)
        return wrapper

    def exam_view(fn):
        @functools.wraps(fn)
        @login_required
        def wrapper(eid, *a, **kw):
            try:
                E = app.exam(eid, g.user)
            except (Denied, ValueError, KeyError):
                abort(404)
            try:
                return fn(E, *a, **kw)
            except (Conflict, ValueError) as e:
                flash(str(e), "error")
                return redirect(request.referrer or url_for("dashboard", eid=E.id))
            finally:
                E.close()
        return wrapper

    @web.errorhandler(Denied)
    def denied(_e):
        return "アクセス権がありません", 403

    # auth -------------------------------------------------------------------
    @web.route("/setup", methods=["GET", "POST"])
    def setup():
        if app.has_users():
            return redirect(url_for("login"))
        if request.method == "POST":
            try:
                app.create_user(request.form["username"], request.form["password"], "admin")
            except ValueError as e:
                flash(str(e), "error")
                return redirect(url_for("setup"))
            return redirect(url_for("login"))
        return render_template("setup.html")

    @web.route("/login", methods=["GET", "POST"])
    def login():
        if not app.has_users():
            return redirect(url_for("setup"))
        if request.method == "POST":
            u = app.authenticate(request.form.get("username", ""), request.form.get("password", ""))
            if u:
                session.clear()
                session["u"] = u["username"]
                session["csrf"] = secrets.token_hex(16)
                nxt = request.args.get("next", "/")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
            flash("ユーザー名またはパスワードが違います", "error")
        return render_template("login.html")

    @web.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @web.route("/")
    @login_required
    def index():
        return render_template("index.html", exams=app.list_exams(g.user), llm=app.llm_runtime)

    @web.route("/exams", methods=["POST"])
    @login_required
    def create_exam():
        title = request.form.get("title", "").strip() or "無題の試験"
        eid = app.create_exam(title[:200], g.user)
        return redirect(url_for("register", eid=eid))

    @web.route("/users", methods=["GET", "POST"])
    @login_required
    def users():
        if g.user["role"] != "admin":
            abort(403)
        if request.method == "POST":
            try:
                app.create_user(request.form["username"], request.form["password"], request.form.get("role", "grader"))
                flash("ユーザーを作成しました")
            except Exception as e:  # noqa: BLE001
                flash(f"作成できません: {e}", "error")
        rows = app.root.db.execute("SELECT username, role FROM users ORDER BY username").fetchall()
        return render_template("users.html", users=rows)

    # exam ---------------------------------------------------------------------
    @web.route("/e/<eid>")
    @exam_view
    def dashboard(E):
        return render_template("dashboard.html", E=E, res=E.results(), att=E.attention(),
                               blockers=E.finalize_blockers(), metrics=E.metrics(), jobs=E.jobs(),
                               digit_check=digits.model() is not None)

    @web.route("/e/<eid>/register", methods=["GET", "POST"])
    @exam_view
    def register(E):
        if request.method == "POST":
            def src(name):
                f = request.files.get(name + "_file")
                if f and f.filename:
                    return (f.read(), f.filename)
                return request.form.get(name + "_text", "")
            r = E.register_documents(src("paper"), src("key"))
            flash(f"{r['items']} 個の設問を抽出しました。内容を確認してください。")
            for i in r["issues"]:
                flash(i, "error")
            return redirect(url_for("items", eid=E.id))
        return render_template("register.html", E=E)

    @web.route("/e/<eid>/items", methods=["GET", "POST"])
    @exam_view
    def items(E):
        if request.method == "POST":
            action = request.form["action"]
            if action == "propose":
                res = E.propose_rules(use_llm=request.form.get("engine") == "llm")
                ok = sum(1 for r in res.values() if r["rule_id"])
                flash(f"{ok} 件の採点ルールを提案しました (承認されるまで使用されません)")
                for iid, r in res.items():
                    for e in r.get("errors", []):
                        flash(f"{iid}: {e}", "error")
            elif action == "new":
                iid = E.save_item(None, request.form["label"], "", "", None)
                return redirect(url_for("item", eid=E.id, iid=iid))
            elif action == "confirm_all":
                for it in E.items():
                    if not it["confirmed"] and not it["issues"] and it["points"] is not None:
                        E.confirm_item(it["id"])
            return redirect(url_for("items", eid=E.id))
        return render_template("items.html", E=E, items=E.items(), llm=E.app.llm_runtime,
                               issues=E.attention()["registration_issues"])

    @web.route("/e/<eid>/items/<iid>", methods=["GET", "POST"])
    @exam_view
    def item(E, iid):
        preview = None
        if request.method == "POST":
            a = request.form["action"]
            if a == "save":
                E.save_item(iid, request.form["label"], request.form["question_text"],
                            request.form["answer_text"], request.form["points"], request.form["box_height"])
                flash("保存しました (再確認が必要です)")
            elif a == "confirm":
                E.confirm_item(iid)
            elif a == "delete":
                E.delete_item(iid)
                return redirect(url_for("items", eid=E.id))
            elif a == "split":
                parts = json.loads(request.form["parts"])
                E.split_item(iid, parts)
                return redirect(url_for("items", eid=E.id))
            elif a == "propose":
                r = E.propose_rules([iid], use_llm=request.form.get("engine") == "llm")[iid]
                for e in r.get("errors", []):
                    flash(e, "error")
            elif a == "save_rule":
                E.save_rule(iid, request.form["rule_json"])
                flash("ルールを提案として保存しました。承認すると適用されます。")
            elif a == "preview":
                preview = E.preview_rule_change(iid, json.loads(request.form["rule_json"]))
            elif a == "approve":
                rule = next(r for r in E.rules(iid) if r["id"] == int(request.form["rule_id"]))
                pv = E.preview_rule_change(iid, rule["rule"])
                r = E.approve_rule(int(request.form["rule_id"]))
                flash(f"承認しました。再採点: 変更 {r['changed']} 件 / 手動採点との相違 (承認待ち) {r['conflicts']} 件"
                      f" / 影響を受けた解答 {len(pv['changes'])} 件")
            elif a == "reject":
                E.reject_rule(int(request.form["rule_id"]))
            if preview is None:
                return redirect(url_for("item", eid=E.id, iid=iid))
        try:
            it = E.item(iid)
        except KeyError:
            abort(404)
        runs = E.db.execute("SELECT * FROM llm_runs WHERE item_id=? ORDER BY id DESC LIMIT 5", (iid,)).fetchall()
        return render_template("item.html", E=E, it=it, rules=E.rules(iid), approved=E.approved_rule(iid),
                               preview=preview, runs=runs, has_sheets=E.has_sheets(),
                               rule_text=request.form.get("rule_json") if preview else None)

    @web.route("/e/<eid>/sheet.pdf")
    @exam_view
    def sheet_pdf(E):
        return Response(E.answer_sheet_pdf(), mimetype="application/pdf",
                        headers={"Content-Disposition": "attachment; filename=answer_sheet.pdf"})

    @web.route("/e/<eid>/sheets", methods=["GET", "POST"])
    @exam_view
    def sheets_view(E):
        if request.method == "POST":
            a = request.form["action"]
            if a == "upload":
                n = dup = 0
                for f in request.files.getlist("files"):
                    if f.filename:
                        r = E.ingest_sheet(f.read(), f.filename, process=False)
                        dup += r["duplicate"]
                        n += 1
                E.run_jobs()
                flash(f"{n} ファイルを受け付けました (うち同一ファイルの再登録 {dup} 件は無視)")
            elif a == "assign":
                E.assign_page(int(request.form["page_id"]), request.form["student_id"].strip())
            elif a == "discard":
                E.discard_page(int(request.form["page_id"]))
            elif a == "retry":
                E.retry_failed()
            elif a == "roster":
                n = E.import_roster(request.form.get("roster", ""))
                flash(f"名簿 {n} 名を登録しました")
            return redirect(url_for("sheets_view", eid=E.id))
        rows = E.db.execute("SELECT * FROM sheets ORDER BY id DESC").fetchall()
        return render_template("sheets.html", E=E, sheets=rows, att=E.attention(), jobs=E.jobs(),
                               json=json)

    @web.route("/e/<eid>/queue/<group>")
    @exam_view
    def queue(E, group):
        q = E.queue(group, request.args.get("item") or None, request.args.get("student") or None)
        return render_template("queue.html", E=E, q=q, group=group, items=E.items())

    @web.route("/e/<eid>/a/<int:aid>", methods=["GET", "POST"])
    @exam_view
    def answer(E, aid):
        nxt = request.args.get("next_group")
        if request.method == "POST":
            a = request.form["action"]
            if a == "correct":
                E.correct_answer(aid, request.form.get("text", ""), blank=request.form.get("blank") == "1")
            elif a == "grade":
                E.manual_grade(aid, request.form["score"], request.form.get("comment", ""))
            elif a in ("accept", "reject"):
                E.resolve_conflict(aid, a == "accept")
            if nxt:
                q = E.queue(nxt, request.args.get("item") or None, request.args.get("student") or None)
                if q:
                    return redirect(url_for("answer", eid=E.id, aid=q[0]["answer_id"], next_group=nxt,
                                            item=request.args.get("item", ""), student=request.args.get("student", "")))
                flash("このキューの作業は完了しました")
                return redirect(url_for("dashboard", eid=E.id))
            return redirect(url_for("answer", eid=E.id, aid=aid))
        try:
            d = E.answer_detail(aid)
        except KeyError:
            abort(404)
        return render_template("answer.html", E=E, d=d, next_group=nxt)

    @web.route("/e/<eid>/bulk/<iid>", methods=["GET", "POST"])
    @exam_view
    def bulk(E, iid):
        if request.method == "POST":
            n = E.bulk_grade(iid, request.form["key"], request.form["score"], request.form.get("comment", ""))
            flash(f"{n} 件を一括採点しました")
            return redirect(url_for("bulk", eid=E.id, iid=iid))
        groups = E.answer_groups(iid)
        cur = {}
        for key, ids in groups.items():
            cur[key] = [E.current_grade(i) for i in ids]
        return render_template("bulk.html", E=E, it=E.item(iid), groups=groups, cur=cur,
                               rule=E.approved_rule(iid))

    @web.route("/e/<eid>/results")
    @exam_view
    def results(E):
        return render_template("results.html", E=E, res=E.results())

    @web.route("/e/<eid>/action", methods=["POST"])
    @exam_view
    def action(E):
        a = request.form["action"]
        if a == "regrade":
            r = E.grade()
            flash(f"再採点: 変更 {r['changed']} 件 / 手動採点との相違 {r['conflicts']} 件")
        elif a == "finalize":
            E.finalize()
            flash("成績を確定しました")
        elif a == "unfinalize":
            E.unfinalize(request.form.get("reason", ""))
            flash("確定を解除しました")
        elif a == "delete":
            if request.form.get("confirm_title") != E.title:
                raise ValueError("削除するには試験名を正確に入力してください")
            E.close()
            app.delete_exam(E.id, g.user)
            flash("試験と関連データをすべて削除しました")
            return redirect(url_for("index"))
        elif a == "member":
            app.add_member(E.id, request.form["username"].strip(), g.user)
        return redirect(url_for("dashboard", eid=E.id))

    @web.route("/e/<eid>/export.<fmt>")
    @exam_view
    def export(E, fmt):
        if fmt not in ("csv", "json"):
            abort(404)
        data, mime = E.export(fmt)
        state = "final" if E.finalized else "provisional"
        return Response(data, mimetype=mime,
                        headers={"Content-Disposition": f"attachment; filename=results_{state}.{fmt}"})

    @web.route("/e/<eid>/backup.zip")
    @exam_view
    def backup(E):
        return Response(app.backup_exam(E.id, g.user), mimetype="application/zip",
                        headers={"Content-Disposition": "attachment; filename=exam_backup.zip"})

    @web.route("/e/<eid>/timing", methods=["GET", "POST"])
    @exam_view
    def timing(E):
        if request.method == "POST":
            try:
                E.time_study_record(int(request.form["answer_id"]), request.form["score"])
            except (ValueError, Conflict) as e:
                flash(str(e), "error")
            return redirect(url_for("timing", eid=E.id, go=1))
        nxt = E.time_study_next() if request.args.get("go") else None
        return render_template("timing.html", E=E, nxt=nxt, study=E.time_study())

    @web.route("/e/<eid>/audit")
    @exam_view
    def audit(E):
        return render_template("audit.html", E=E, rows=E.audit(), metrics=E.metrics(), study=E.time_study())

    @web.route("/e/<eid>/file/<path:rel>")
    @exam_view
    def file(E, rel):
        if not rel.startswith(("crops/", "pages/")):
            abort(404)
        try:
            p = E.file_path(rel)
        except Denied:
            abort(404)
        if not p.exists():
            abort(404)
        return send_file(p, mimetype="image/png", max_age=0)

    return web


def serve(data_dir: str, host="127.0.0.1", port=8800, llm_runtime=None):
    from werkzeug.serving import run_simple
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("SNAPSCORE_ALLOW_LAN"):
        raise SystemExit("ローカル以外で待ち受けるには SNAPSCORE_ALLOW_LAN=1 を設定してください")
    run_simple(host, port, create_app(App(data_dir, llm_runtime)), threaded=False)
