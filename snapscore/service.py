"""Workflows: exam registration -> rules -> sheets -> recognition -> grading ->
manual grading -> finalization -> export.

Rules of the road enforced here:
  * a score exists only from an approved rule (deterministic engine) or a person;
  * undecidable / unreadable answers are never scored;
  * human grades are never replaced without explicit approval;
  * every write is transactional, every repeat is idempotent.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import uuid
import zipfile
from pathlib import Path

from . import ENGINE_VERSION, examparse, gradeproc, llm, ocr, sheets
from .engine import (CORRECT, DETERMINED, ERROR, INCORRECT, MANUAL, NO_ANSWER, PARTIAL,
                     R_BLANK, R_OK, RECOGNITION, REVIEW, STATUS_LABELS, validate_rule)
from .store import DataRoot, atomic_write, jdump, jload, now, tx


class Denied(PermissionError):
    pass


class Conflict(RuntimeError):
    """Operation refused because it would violate an invariant."""


# ---------------------------------------------------------------- passwords

def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 240_000)
    return f"pbkdf2${salt.hex()}${dk.hex()}"


def check_password(pw: str, stored: str) -> bool:
    try:
        _, salt, dk = stored.split("$")
    except ValueError:
        return False
    cand = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 240_000)
    return secrets.compare_digest(cand.hex(), dk)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_text(data: bytes, filename: str) -> str:
    """Text of a question paper / answer key: text file, PDF text layer or OCR."""
    if data[:5] == b"%PDF-":
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
        if text.strip():
            return text
        imgs = sheets.pdf_to_images(data, dpi=300)
    elif filename.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        imgs = sheets.load_images(data, filename)
    else:
        return data.decode("utf-8-sig", errors="replace")
    words = []
    for im in imgs:
        out = ocr._run([im], "jpn+eng", 4, "txt")
        words.append(out)
    return "\n".join(words)


# ---------------------------------------------------------------- application

def _readings(a) -> list:
    """Alternative readings recorded by recognition, valid only while the text is the machine's own
    reading (a person's confirmation or correction replaces them)."""
    if a["corrected_by"] or a["recog_status"] != R_OK:
        return []
    o = jload(a["ocr_text"], {})
    return list(o.get("alternatives") or []) if o.get("text") == a["text"] else []


class App:
    def __init__(self, data_dir, llm_runtime=None):
        self.root = DataRoot(data_dir)
        self.llm_runtime = llm_runtime
        os.environ.setdefault("SNAPSCORE_TMP", str(self.root.root / "tmp"))
        (self.root.root / "tmp").mkdir(mode=0o700, exist_ok=True)
        for leftover in (self.root.root / "tmp").iterdir():  # temp files never outlive a run
            shutil.rmtree(leftover, ignore_errors=True) if leftover.is_dir() else leftover.unlink()

    # users ---------------------------------------------------------------
    def create_user(self, username: str, password: str, role: str = "grader"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", username) or len(password) < 8:
            raise ValueError("ユーザー名は英数字、パスワードは 8 文字以上")
        with tx(self.root.db) as c:
            c.execute("INSERT INTO users (username, pw_hash, role, created_at) VALUES (?,?,?,?)",
                      (username, hash_password(password), role, now()))

    def authenticate(self, username: str, password: str):
        row = self.root.db.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if row and check_password(password, row["pw_hash"]):
            return {"username": row["username"], "role": row["role"]}
        return None

    def user(self, username: str):
        row = self.root.db.execute("SELECT username, role FROM users WHERE username=?", (username,)).fetchone()
        return dict(row) if row else None

    def has_users(self) -> bool:
        return self.root.db.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None

    # exams ---------------------------------------------------------------
    def create_exam(self, title: str, user: dict) -> str:
        exam_id = uuid.uuid4().hex
        conn = self.root.create_exam_storage(exam_id)
        with tx(conn) as c:
            c.execute("INSERT INTO meta VALUES ('title', ?)", (title,))
            c.execute("INSERT INTO audit (ts, username, action, detail) VALUES (?,?,?,?)",
                      (now(), user["username"], "create_exam", ""))
        conn.close()
        with tx(self.root.db) as c:
            c.execute("INSERT INTO exams VALUES (?,?,?,?)", (exam_id, title, user["username"], now()))
            c.execute("INSERT INTO exam_members VALUES (?,?)", (exam_id, user["username"]))
        return exam_id

    def list_exams(self, user: dict):
        if user["role"] == "admin":
            rows = self.root.db.execute("SELECT * FROM exams ORDER BY created_at DESC").fetchall()
        else:
            rows = self.root.db.execute(
                "SELECT e.* FROM exams e JOIN exam_members m ON m.exam_id=e.id WHERE m.username=? "
                "ORDER BY created_at DESC", (user["username"],)).fetchall()
        return [dict(r) for r in rows]

    def can_access(self, user: dict | None, exam_id: str) -> bool:
        if not user:
            return False
        if user["role"] == "admin":
            return self.root.db.execute("SELECT 1 FROM exams WHERE id=?", (exam_id,)).fetchone() is not None
        return self.root.db.execute("SELECT 1 FROM exam_members WHERE exam_id=? AND username=?",
                                    (exam_id, user["username"])).fetchone() is not None

    def add_member(self, exam_id: str, username: str, user: dict):
        self._require(user, exam_id)
        if not self.user(username):
            raise ValueError("ユーザーが存在しません")
        with tx(self.root.db) as c:
            c.execute("INSERT OR IGNORE INTO exam_members VALUES (?,?)", (exam_id, username))

    def _require(self, user, exam_id):
        if not self.can_access(user, exam_id):
            raise Denied("この試験へのアクセス権がありません")

    def exam(self, exam_id: str, user: dict) -> "Exam":
        self._require(user, exam_id)
        return Exam(self, exam_id, user)

    def delete_exam(self, exam_id: str, user: dict):
        """Remove every file and record of the exam (explicit user action only)."""
        self._require(user, exam_id)
        d = self.root.exam_dir(exam_id)
        with tx(self.root.db) as c:
            c.execute("DELETE FROM exam_members WHERE exam_id=?", (exam_id,))
            c.execute("DELETE FROM exams WHERE id=?", (exam_id,))
        if d.exists():
            for p in sorted(d.rglob("*"), reverse=True):  # overwrite before unlinking
                if p.is_file():
                    try:
                        size = p.stat().st_size
                        with open(p, "r+b") as f:
                            f.write(b"\0" * size)
                            f.flush()
                            os.fsync(f.fileno())
                    except OSError:
                        pass
            shutil.rmtree(d)
        self.root.db.execute("VACUUM")

    def backup_exam(self, exam_id: str, user: dict) -> bytes:
        self._require(user, exam_id)
        d = self.root.exam_dir(exam_id)
        conn = self.root.open_exam(exam_id)
        snap = d / "tmp" / f"backup-{uuid.uuid4().hex}.db"
        try:
            dst = __import__("sqlite3").connect(str(snap))
            conn.backup(dst)
            dst.close()
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                z.write(snap, "exam.db")
                for sub in ("files", "pages", "crops"):
                    for p in sorted((d / sub).rglob("*")):
                        if p.is_file():
                            z.write(p, str(p.relative_to(d)))
            return buf.getvalue()
        finally:
            conn.close()
            if snap.exists():
                snap.unlink()


# ---------------------------------------------------------------- one exam

GRADE_GROUPS = {
    "auto": "自動採点済み", "human": "手動採点済み", "manual": "手動採点待ち",
    "review": "要確認", "recognition": "認識確認待ち", "error": "処理エラー",
    "no_rule": "採点ルール未承認", "conflict": "再採点の承認待ち",
}


class Exam:
    def __init__(self, app: App, exam_id: str, user: dict):
        self.app, self.id, self.user = app, exam_id, user
        self.dir = app.root.exam_dir(exam_id)
        self.db = app.root.open_exam(exam_id)

    def close(self):
        self.db.close()

    # helpers -------------------------------------------------------------
    def meta(self, key, default=None):
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def _set_meta(self, c, key, value):
        c.execute("INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                  (key, value))

    def _audit(self, c, action, detail=""):
        c.execute("INSERT INTO audit (ts, username, action, detail) VALUES (?,?,?,?)",
                  (now(), self.user["username"], action, detail if isinstance(detail, str) else jdump(detail)))

    @property
    def title(self):
        return self.meta("title", "")

    @property
    def finalized(self) -> bool:
        return self.db.execute("SELECT 1 FROM finalizations WHERE active=1").fetchone() is not None

    def _check_open(self):
        if self.finalized:
            raise Conflict("成績は確定済みです。変更するには確定を解除してください")

    def _store_file(self, sub: str, data: bytes, suffix: str) -> str:
        name = f"{sha256(data)}{suffix}"
        path = self.dir / sub / name
        if not path.exists():
            atomic_write(path, data)
        return f"{sub}/{name}"

    def file_path(self, rel: str) -> Path:
        p = (self.dir / rel).resolve()
        if not str(p).startswith(str(self.dir.resolve()) + os.sep) or ".." in rel:
            raise Denied("invalid path")
        return p

    # B01: registration -------------------------------------------------------
    def register_documents(self, paper: tuple[bytes, str] | str, key: tuple[bytes, str] | str):
        """Register the question paper and answer key; extract and match items."""
        self._check_open()
        if self.has_sheets():
            raise Conflict("解答用紙の登録後は設問構成を変更できません")
        texts = {}
        with tx(self.db) as c:
            for role, src in (("question", paper), ("answer_key", key)):
                if isinstance(src, str):
                    data, fname = src.encode(), f"{role}.txt"
                else:
                    data, fname = src
                text = extract_text(data, fname)
                texts[role] = text
                rel = self._store_file("files", data, Path(fname).suffix[:8])
                c.execute("INSERT OR IGNORE INTO source_docs (role, filename, sha256, path, text, created_at) "
                          "VALUES (?,?,?,?,?,?)", (role, fname, sha256(data), rel, text, now()))
        items, issues = examparse.parse_paper(texts["question"])
        answers, key_issues = examparse.parse_answer_key(texts["answer_key"])
        items, merge_issues = examparse.merge(items, answers, key_issues)
        issues += merge_issues
        with tx(self.db) as c:
            existing = {r["id"] for r in c.execute("SELECT id FROM items")}
            for ord_, it in enumerate(items.values()):
                if it["id"] in existing:
                    continue
                c.execute("INSERT INTO items (id, ord, label, question_text, answer_text, points, issues, "
                          "confirmed, box_height) VALUES (?,?,?,?,?,?,?,0,?)",
                          (it["id"], ord_, it["label"], it["question_text"], it["answer_text"], it["points"],
                           jdump(it["issues"]), 18))
            self._set_meta(c, "registration_issues", jdump(issues))
            self._audit(c, "register_documents", {"items": len(items), "issues": issues})
        return {"items": len(items), "issues": issues}

    def items(self):
        rows = self.db.execute("SELECT * FROM items ORDER BY ord, id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["issues"] = jload(d["issues"], [])
            d["rule"] = self.approved_rule(d["id"])
            out.append(d)
        return out

    def item(self, item_id):
        r = self.db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        if not r:
            raise KeyError(item_id)
        d = dict(r)
        d["issues"] = jload(d["issues"], [])
        return d

    def save_item(self, item_id: str | None, label: str, question_text: str, answer_text: str,
                  points, box_height=18):
        """Create or correct an item. Any edit requires re-confirmation."""
        self._check_open()
        if self.has_sheets():
            raise Conflict("解答用紙の登録後は設問構成を変更できません")
        try:
            points = float(points) if points not in (None, "") else None
        except ValueError:
            raise ValueError("配点は数値です") from None
        box_height = max(10.0, min(160.0, float(box_height or 18)))
        with tx(self.db) as c:
            if item_id is None:
                n = c.execute("SELECT COALESCE(MAX(ord),0)+1 FROM items").fetchone()[0]
                item_id = re.sub(r"[^0-9A-Za-z_-]", "-", label) or f"q{n}"
                if c.execute("SELECT 1 FROM items WHERE id=?", (item_id,)).fetchone():
                    item_id = f"{item_id}-{n}"
                c.execute("INSERT INTO items (id, ord, label, question_text, answer_text, points, issues, "
                          "confirmed, box_height) VALUES (?,?,?,?,?,?,'[]',0,?)",
                          (item_id, n, label, question_text, answer_text, points, box_height))
            else:
                c.execute("UPDATE items SET label=?, question_text=?, answer_text=?, points=?, box_height=?, "
                          "confirmed=0 WHERE id=?",
                          (label, question_text, answer_text, points, box_height, item_id))
            self._audit(c, "save_item", item_id)
        return item_id

    def delete_item(self, item_id):
        self._check_open()
        if self.has_sheets():
            raise Conflict("解答用紙の登録後は設問構成を変更できません")
        with tx(self.db) as c:
            c.execute("DELETE FROM rules WHERE item_id=?", (item_id,))
            c.execute("DELETE FROM items WHERE id=?", (item_id,))
            self._audit(c, "delete_item", item_id)

    def split_item(self, item_id: str, parts: list[dict]):
        """B02: split an item with mixed requirements (e.g. proof + value)."""
        it = self.item(item_id)
        if len(parts) < 2:
            raise ValueError("2 つ以上に分割してください")
        total = sum(float(p["points"]) for p in parts)
        if it["points"] is not None and abs(total - float(it["points"])) > 1e-9:
            raise ValueError(f"分割後の配点合計 ({total}) が元の配点 ({it['points']}) と一致しません")
        self.delete_item(item_id)
        ids = []
        for i, p in enumerate(parts):
            ids.append(self.save_item(None, p.get("label") or f"{it['label']}-{chr(97 + i)}",
                                      p.get("question_text", it["question_text"]),
                                      p.get("answer_text", ""), p["points"], p.get("box_height", 18)))
        with tx(self.db) as c:
            for i, nid in enumerate(ids):
                c.execute("UPDATE items SET ord=? WHERE id=?", (it["ord"] + i / 10, nid))
        return ids

    def confirm_item(self, item_id):
        self._check_open()
        it = self.item(item_id)
        if it["points"] is None:
            raise Conflict("配点が未確定です")
        with tx(self.db) as c:
            c.execute("UPDATE items SET confirmed=1, issues='[]' WHERE id=?", (item_id,))
            self._audit(c, "confirm_item", item_id)

    # B02/B03: rules -----------------------------------------------------------
    def rules(self, item_id):
        rows = self.db.execute("SELECT * FROM rules WHERE item_id=? ORDER BY version DESC", (item_id,)).fetchall()
        return [dict(r, rule=jload(r["rule_json"]), notes=jload(r["notes"], [])) for r in rows]

    def approved_rule(self, item_id):
        r = self.db.execute("SELECT * FROM rules WHERE item_id=? AND status='approved'", (item_id,)).fetchone()
        return dict(r, rule=jload(r["rule_json"])) if r else None

    def _add_rule(self, item_id, rule, source, notes=()):
        with tx(self.db) as c:
            v = c.execute("SELECT COALESCE(MAX(version),0)+1 FROM rules WHERE item_id=?", (item_id,)).fetchone()[0]
            cur = c.execute("INSERT INTO rules (item_id, version, rule_json, source, status, notes, created_at, "
                            "created_by) VALUES (?,?,?,?,?,?,?,?)",
                            (item_id, v, jdump(rule), source, "proposed", jdump(list(notes)), now(),
                             self.user["username"]))
            self._audit(c, "propose_rule", {"item": item_id, "version": v, "source": source})
            return cur.lastrowid

    def propose_rules(self, item_ids=None, use_llm=False):
        """Generate proposals (never approved automatically)."""
        out = {}
        for it in self.items():
            if item_ids and it["id"] not in item_ids:
                continue
            if use_llm:
                if self.app.llm_runtime is None:
                    raise Conflict("ローカル LLM が設定されていません (ヒューリスティック提案または手入力を使用してください)")
                res = llm.propose(self.app.llm_runtime, it)
                with tx(self.db) as c:
                    c.execute("INSERT INTO llm_runs (item_id, model, prompt, raw_output, accepted, errors, seconds, "
                              "created_at) VALUES (?,?,?,?,?,?,?,?)",
                              (it["id"], res["model"], res["prompt"], res["raw"], int(res["rule"] is not None),
                               jdump(res["errors"]), res["seconds"], now()))
                if res["rule"]:
                    out[it["id"]] = {"rule_id": self._add_rule(it["id"], res["rule"], "llm", res["notes"]),
                                     "notes": res["notes"]}
                else:
                    out[it["id"]] = {"rule_id": None, "errors": res["errors"]}
            else:
                rule, notes = examparse.propose_rule(it)
                if rule:
                    out[it["id"]] = {"rule_id": self._add_rule(it["id"], rule, "heuristic", notes), "notes": notes}
                else:
                    out[it["id"]] = {"rule_id": None, "errors": notes}
        return out

    def save_rule(self, item_id, rule: dict | str, notes=()):
        """A person writes/edits a rule (no LLM needed). Stored as a proposal."""
        self.item(item_id)
        if isinstance(rule, str):
            try:
                rule = json.loads(rule)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON が不正です: {e}") from None
        errs = validate_rule(rule)
        if errs:
            raise ValueError("; ".join(errs))
        return self._add_rule(item_id, rule, "manual", notes)

    def reject_rule(self, rule_id):
        with tx(self.db) as c:
            c.execute("UPDATE rules SET status='rejected' WHERE id=? AND status='proposed'", (rule_id,))
            self._audit(c, "reject_rule", rule_id)

    def approve_rule(self, rule_id, regrade=True):
        """Approve a proposal. Replaces the previously approved rule (kept as history)."""
        self._check_open()
        r = self.db.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
        if not r or r["status"] != "proposed":
            raise Conflict("承認できるのは提案中のルールのみです")
        it = self.item(r["item_id"])
        if not it["confirmed"]:
            raise Conflict("設問の抽出結果が未確認です。先に設問を確認してください")
        rule = jload(r["rule_json"])
        errs = validate_rule(rule)
        if errs:
            raise Conflict("; ".join(errs))
        if it["points"] is not None and abs(rule["points"] - it["points"]) > 1e-9:
            raise Conflict(f"ルールの配点 ({rule['points']}) が設問の配点 ({it['points']}) と異なります")
        with tx(self.db) as c:
            c.execute("UPDATE rules SET status='superseded' WHERE item_id=? AND status='approved'", (r["item_id"],))
            c.execute("UPDATE rules SET status='approved', approved_at=?, approved_by=? WHERE id=?",
                      (now(), self.user["username"], rule_id))
            self._audit(c, "approve_rule", {"rule": rule_id, "item": r["item_id"]})
        if regrade:
            return self.grade(item_ids=[r["item_id"]])
        return None

    def preview_rule_change(self, item_id, new_rule: dict):
        """B07/A24: which answers would change, and how, under new_rule."""
        errs = validate_rule(new_rule)
        if errs:
            raise ValueError("; ".join(errs))
        answers = self.db.execute("SELECT * FROM answers WHERE item_id=?", (item_id,)).fetchall()
        tasks = [(a["id"], new_rule, a["text"], a["recog_status"], _readings(a)) for a in answers]
        results = gradeproc.grade_many(tasks)
        changes = []
        for a in answers:
            cur = self.current_grade(a["id"])
            new = results[a["id"]]
            old_s = (cur["status"], cur["score"]) if cur else (None, None)
            if old_s != (new["status"], new["score"]):
                changes.append({"answer_id": a["id"], "student_id": a["student_id"], "text": a["text"],
                                "old_status": old_s[0], "old_score": old_s[1], "new_status": new["status"],
                                "new_score": new["score"], "human_locked": bool(cur and cur["source"] == "human"),
                                "reason": new["reason"]})
        return {"total": len(answers), "changes": changes}

    # layout / answer sheet ---------------------------------------------------
    def has_sheets(self) -> bool:
        return self.db.execute("SELECT 1 FROM sheets LIMIT 1").fetchone() is not None

    def layout(self) -> dict:
        frozen = self.meta("layout")
        if frozen:
            return jload(frozen)
        items = self.items()
        if not items:
            raise Conflict("設問が登録されていません")
        return sheets.make_layout(self.id, [{"id": i["id"], "label": i["label"], "box_height": i["box_height"]}
                                            for i in items], int(self.meta("id_digits", "6")))

    def freeze_layout(self):
        if self.meta("layout"):
            return jload(self.meta("layout"))
        unconfirmed = [i["label"] for i in self.items() if not i["confirmed"]]
        if unconfirmed:
            raise Conflict(f"未確認の設問があります: {', '.join(unconfirmed)}")
        lay = self.layout()
        with tx(self.db) as c:
            self._set_meta(c, "layout", jdump(lay))
            self._audit(c, "freeze_layout")
        return lay

    def answer_sheet_pdf(self) -> bytes:
        return sheets.render_pdf(self.title, self.freeze_layout())

    # roster ----------------------------------------------------------------
    def import_roster(self, csv_text: str):
        n = 0
        with tx(self.db) as c:
            for row in csv.reader(io.StringIO(csv_text)):
                if not row or not row[0].strip() or not row[0].strip().isdigit():
                    continue
                c.execute("INSERT INTO students (id, name) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET "
                          "name=excluded.name", (row[0].strip(), row[1].strip() if len(row) > 1 else ""))
                n += 1
            self._set_meta(c, "roster", "1")
            self._audit(c, "import_roster", {"count": n})
        return n

    # B04: answer sheets --------------------------------------------------------
    def ingest_sheet(self, data: bytes, filename: str, process=True):
        """Register one uploaded file (PDF or image). Idempotent by content hash."""
        self._check_open()
        lay = self.freeze_layout()
        digest = sha256(data)
        row = self.db.execute("SELECT id FROM sheets WHERE sha256=?", (digest,)).fetchone()
        if row:
            return {"sheet_id": row["id"], "duplicate": True}
        rel = self._store_file("files", data, Path(filename).suffix[:8].lower())
        with tx(self.db) as c:
            cur = c.execute("INSERT INTO sheets (sha256, filename, path, status, created_at) VALUES (?,?,?,?,?)",
                            (digest, filename[:200], rel, "registered", now()))
            sid = cur.lastrowid
            c.execute("INSERT INTO jobs (kind, target, status, updated_at) VALUES ('process_sheet', ?, 'pending', ?)",
                      (str(sid), now()))
            self._audit(c, "ingest_sheet", {"sheet": sid, "file": filename[:200]})
        if process:
            self.run_jobs()
        return {"sheet_id": sid, "duplicate": False, "layout_pages": lay["pages"]}

    def run_jobs(self):
        """Process pending jobs. Safe to call repeatedly or after a crash."""
        self.db.execute("UPDATE jobs SET status='pending' WHERE status='running'")  # interrupted earlier
        jobs = self.db.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY id").fetchall()
        for j in jobs:
            with tx(self.db) as c:
                c.execute("UPDATE jobs SET status='running', attempts=attempts+1, updated_at=? WHERE id=?",
                          (now(), j["id"]))
            try:
                if j["kind"] == "process_sheet":
                    self._process_sheet(int(j["target"]))
                with tx(self.db) as c:
                    c.execute("UPDATE jobs SET status='done', error=NULL, updated_at=? WHERE id=?", (now(), j["id"]))
            except Exception as e:  # noqa: BLE001 - recorded, retryable, never scored
                with tx(self.db) as c:
                    c.execute("UPDATE jobs SET status='failed', error=?, updated_at=? WHERE id=?",
                              (f"{type(e).__name__}: {e}"[:500], now(), j["id"]))
                    if j["kind"] == "process_sheet":
                        c.execute("UPDATE sheets SET status='error' WHERE id=?", (int(j["target"]),))
        self.grade()

    def retry_failed(self):
        with tx(self.db) as c:
            c.execute("UPDATE jobs SET status='pending' WHERE status='failed'")
        self.run_jobs()

    def jobs(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM jobs ORDER BY id")]

    def _process_sheet(self, sheet_id: int):
        lay = self.freeze_layout()
        sheet = self.db.execute("SELECT * FROM sheets WHERE id=?", (sheet_id,)).fetchone()
        data = self.file_path(sheet["path"]).read_bytes()
        images = sheets.load_images(data, sheet["filename"] or "")
        sheet_issues = []
        prev = None  # (student_id, page_no) of the previous page in this file
        for idx, img in enumerate(images):
            existing = self.db.execute("SELECT id FROM pages WHERE sheet_id=? AND page_index=?",
                                       (sheet_id, idx)).fetchone()
            if existing:  # already processed (job re-run after a crash)
                pg = self.db.execute("SELECT * FROM pages WHERE id=?", (existing["id"],)).fetchone()
                if pg["status"] == "ok":  # finish answers the crash may have cut short (idempotent)
                    from PIL import Image
                    self._extract_answers(pg["id"], Image.open(self.file_path(pg["image_path"])),
                                          pg["page_no"], pg["student_id"], lay)
                prev = (pg["student_id"], pg["page_no"])
                continue
            scan = sheets.scan_page(img, lay)
            issues = list(scan.issues)
            student = scan.student_id
            if scan.ok and scan.id_state == "blank":
                if prev and prev[0] and prev[1] == scan.page_no - 1:
                    student = prev[0]  # continuation page of the same student in this file
                else:
                    issues.append("学籍番号が記入されていません")
            if student and self.meta("roster") and not self.db.execute(
                    "SELECT 1 FROM students WHERE id=?", (student,)).fetchone():
                issues.append(f"学籍番号 {student} は名簿にありません")
                student = None
            if scan.ok and student:
                dup = self.db.execute("SELECT 1 FROM pages WHERE student_id=? AND page_no=? AND status='ok'",
                                      (student, scan.page_no)).fetchone()
                if dup:
                    issues.append(f"解答用紙の重複: 学籍番号 {student} の {scan.page_no} ページは登録済み")
                    student = None
            image_rel = self._store_file("pages", sheets.png_bytes(scan.aligned or img.convert("L")), ".png")
            status = "ok" if (scan.ok and student and not issues) else "needs_attention"
            with tx(self.db) as c:
                cur = c.execute("INSERT INTO pages (sheet_id, page_index, image_path, page_no, student_id, status, "
                                "issues, quality) VALUES (?,?,?,?,?,?,?,?)",
                                (sheet_id, idx, image_rel, scan.page_no, student if status == "ok" else None,
                                 status, jdump(issues), jdump(scan.quality)))
                page_id = cur.lastrowid
            if status == "ok":
                self._extract_answers(page_id, scan.aligned, scan.page_no, student, lay)
            else:
                sheet_issues += [f"{idx + 1} 枚目: {i}" for i in issues]
            prev = (student, scan.page_no) if status == "ok" else None
        with tx(self.db) as c:
            c.execute("UPDATE sheets SET status=?, issues=? WHERE id=?",
                      ("processed" if not sheet_issues else "needs_attention", jdump(sheet_issues), sheet_id))

    def _extract_answers(self, page_id, aligned, page_no, student, lay):
        kinds = {i["id"]: (i["rule"]["rule"]["kind"] if i["rule"] else self._guess_kind(i)) for i in self.items()}
        for iid, box in lay["boxes"].items():
            if box["page"] != page_no:
                continue
            if self.db.execute("SELECT 1 FROM answers WHERE student_id=? AND item_id=?", (student, iid)).fetchone():
                continue  # already extracted (or a duplicate page): never registered twice
            crop = sheets.crop_box(aligned, box)
            rel = self._store_file("crops", sheets.png_bytes(crop), ".png")
            r = ocr.recognize(crop, kinds.get(iid))
            text = r["text"] if r["status"] == R_OK else (r["text"] or "")
            with tx(self.db) as c:
                c.execute("INSERT INTO students (id, name) VALUES (?, '') ON CONFLICT(id) DO NOTHING", (student,))
                c.execute("INSERT INTO answers (student_id, item_id, page_id, crop_path, ocr_text, ocr_conf, "
                          "recog_status, text) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(student_id, item_id) DO NOTHING",
                          (student, iid, page_id, rel, jdump(r), r["confidence"], r["status"], text))

    def _guess_kind(self, item):
        rule, _ = examparse.propose_rule(item)
        return rule["kind"] if rule else None

    def assign_page(self, page_id: int, student_id: str):
        """Resolve a page that could not be attributed automatically (person decides)."""
        self._check_open()
        if not re.fullmatch(r"\d{1,20}", student_id or ""):
            raise ValueError("学籍番号は数字です")
        pg = self.db.execute("SELECT * FROM pages WHERE id=?", (page_id,)).fetchone()
        if not pg or pg["status"] == "ok":
            raise Conflict("このページは割り当て済みです")
        if pg["page_no"] is None:
            raise Conflict("ページ識別ができない画像は割り当てできません (再スキャンしてください)")
        if self.db.execute("SELECT 1 FROM pages WHERE student_id=? AND page_no=? AND status='ok'",
                           (student_id, pg["page_no"])).fetchone():
            raise Conflict("その学生の同じページが既に登録されています")
        lay = self.freeze_layout()
        from PIL import Image
        aligned = Image.open(self.file_path(pg["image_path"]))
        with tx(self.db) as c:
            c.execute("UPDATE pages SET student_id=?, status='ok', issues=? WHERE id=?",
                      (student_id, jdump(jload(pg["issues"], []) + [f"{self.user['username']} が手動で割り当て"]),
                       page_id))
            self._audit(c, "assign_page", {"page": page_id, "student": student_id})
        self._extract_answers(page_id, aligned, pg["page_no"], student_id, lay)
        self.grade()

    def discard_page(self, page_id: int):
        with tx(self.db) as c:
            c.execute("UPDATE pages SET status='discarded' WHERE id=? AND status!='ok'", (page_id,))
            self._audit(c, "discard_page", page_id)

    # B04: recognition review --------------------------------------------------
    def correct_answer(self, answer_id: int, text: str, blank: bool = False):
        """A person confirms/corrects what the student wrote (compared with the image)."""
        self._check_open()
        a = self.answer(answer_id)
        status = R_BLANK if blank else R_OK
        text = "" if blank else (text or "").strip()
        if not blank and not text:
            raise ValueError("解答を入力するか、未解答を選択してください")
        with tx(self.db) as c:
            c.execute("UPDATE answers SET text=?, recog_status=?, corrected_by=?, corrected_at=? WHERE id=?",
                      (text, status, self.user["username"], now(), answer_id))
            self._audit(c, "correct_answer", {"answer": answer_id, "before": a["text"], "after": text})
        self.grade(answer_ids=[answer_id])

    # B05: deterministic grading ----------------------------------------------------
    def current_grade(self, answer_id):
        r = self.db.execute("SELECT * FROM grades WHERE answer_id=? AND state='current'", (answer_id,)).fetchone()
        return dict(r, evidence=jload(r["evidence"], [])) if r else None

    def grade(self, item_ids=None, answer_ids=None):
        """(Re)grade with approved rules. Idempotent; never overrides human grades."""
        if self.finalized:
            return {"graded": 0, "changed": 0, "conflicts": 0}
        rules = {i["id"]: i["rule"] for i in self.items() if i["rule"]}
        q = "SELECT * FROM answers"
        answers = [a for a in self.db.execute(q).fetchall()
                   if (not item_ids or a["item_id"] in item_ids) and (not answer_ids or a["id"] in answer_ids)]
        tasks = [(a["id"], rules[a["item_id"]]["rule"], a["text"], a["recog_status"], _readings(a))
                 for a in answers if a["item_id"] in rules]
        results = gradeproc.grade_many(tasks)
        changed = conflicts = 0
        for a in answers:
            if a["id"] not in results:
                continue
            res, rule_id = results[a["id"]], rules[a["item_id"]]["id"]
            cur = self.current_grade(a["id"])
            same = cur and cur["status"] == res["status"] and cur["score"] == res["score"] and \
                (cur["source"] == "human" or (cur["rule_id"] == rule_id and cur["answer_text"] == a["text"]))
            if same:
                continue
            with tx(self.db) as c:
                if cur and cur["source"] == "human":
                    # never overwrite a person's decision: record for explicit approval instead
                    if c.execute("SELECT 1 FROM grades WHERE answer_id=? AND state='pending_approval' AND rule_id=? "
                                 "AND status=? AND score IS ?", (a["id"], rule_id, res["status"],
                                                                 res["score"])).fetchone():
                        continue
                    c.execute("UPDATE grades SET state='history' WHERE answer_id=? AND state='pending_approval'",
                              (a["id"],))
                    state = "pending_approval"
                    conflicts += 1
                else:
                    c.execute("UPDATE grades SET state='history' WHERE answer_id=? AND state='current'", (a["id"],))
                    state = "current"
                    changed += 1
                c.execute("INSERT INTO grades (answer_id, rule_id, status, score, reason, evidence, answer_text, "
                          "source, engine_version, created_at, state) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          (a["id"], rule_id, res["status"], res["score"], res["reason"], jdump(res["checks"]),
                           a["text"], "auto", res.get("engine_version", ENGINE_VERSION), now(), state))
        return {"graded": len(tasks), "changed": changed, "conflicts": conflicts}

    # B06: manual grading --------------------------------------------------------------
    def manual_grade(self, answer_id: int, score, comment: str = "", status: str | None = None):
        self._check_open()
        a = self.answer(answer_id)
        it = self.item(a["item_id"])
        try:
            score = float(score)
        except (TypeError, ValueError):
            raise ValueError("得点は数値です") from None
        if it["points"] is None or not 0 <= score <= it["points"]:
            raise ValueError(f"得点は 0〜{it['points']} の範囲です")
        status = status or (CORRECT if score == it["points"] else INCORRECT if score == 0 else PARTIAL)
        if status not in (CORRECT, INCORRECT, PARTIAL, NO_ANSWER):
            raise ValueError("判定が不正です")
        rule = self.approved_rule(a["item_id"])
        with tx(self.db) as c:
            c.execute("UPDATE grades SET state='history' WHERE answer_id=? AND state IN ('current','pending_approval')",
                      (answer_id,))
            c.execute("INSERT INTO grades (answer_id, rule_id, status, score, reason, evidence, answer_text, source, "
                      "grader, comment, engine_version, created_at, state) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (answer_id, rule["id"] if rule else None, status, score, "人間による採点", "[]", a["text"],
                       "human", self.user["username"], (comment or "")[:2000], ENGINE_VERSION, now(), "current"))
            self._audit(c, "manual_grade", {"answer": answer_id, "score": score})

    def answer_groups(self, item_id):
        """Answers of one item grouped by identical (normalized) text, for bulk grading."""
        groups: dict[str, list] = {}
        for a in self.db.execute("SELECT * FROM answers WHERE item_id=? AND recog_status=?", (item_id, R_OK)):
            if a["text"].startswith("[記述解答"):
                continue  # written work is never "identical" by text
            key = re.sub(r"\s+", "", a["text"])
            groups.setdefault(key, []).append(a["id"])
        return groups

    def bulk_grade(self, item_id, text_key: str, score, comment=""):
        ids = self.answer_groups(item_id).get(text_key)
        if not ids:
            raise ValueError("該当する解答がありません")
        for aid in ids:
            self.manual_grade(aid, score, comment)
        return len(ids)

    def resolve_conflict(self, answer_id: int, accept: bool):
        """Explicitly accept or reject an automatic result that differs from a human grade."""
        self._check_open()
        p = self.db.execute("SELECT * FROM grades WHERE answer_id=? AND state='pending_approval'",
                            (answer_id,)).fetchone()
        if not p:
            raise Conflict("承認待ちの再採点結果はありません")
        with tx(self.db) as c:
            if accept:
                c.execute("UPDATE grades SET state='history' WHERE answer_id=? AND state='current'", (answer_id,))
                c.execute("UPDATE grades SET state='current', grader=? WHERE id=?", (self.user["username"], p["id"]))
            else:
                c.execute("UPDATE grades SET state='rejected' WHERE id=?", (p["id"],))
            self._audit(c, "resolve_conflict", {"answer": answer_id, "accept": accept})

    # views ----------------------------------------------------------------------------
    def answer(self, answer_id):
        r = self.db.execute("SELECT * FROM answers WHERE id=?", (answer_id,)).fetchone()
        if not r:
            raise KeyError(answer_id)
        return dict(r)

    def answer_detail(self, answer_id):
        """A25: everything needed to explain a result."""
        a = self.answer(answer_id)
        it = self.item(a["item_id"])
        hist = [dict(r, evidence=jload(r["evidence"], [])) for r in self.db.execute(
            "SELECT * FROM grades WHERE answer_id=? ORDER BY id DESC", (answer_id,))]
        rule_ids = {h["rule_id"] for h in hist if h["rule_id"]}
        rules = {r["id"]: dict(r, rule=jload(r["rule_json"])) for r in self.db.execute(
            f"SELECT * FROM rules WHERE id IN ({','.join('?' * len(rule_ids))})", tuple(rule_ids))} if rule_ids else {}
        page = self.db.execute("SELECT p.*, s.filename FROM pages p JOIN sheets s ON s.id=p.sheet_id WHERE p.id=?",
                               (a["page_id"],)).fetchone()
        return {"answer": a, "ocr": jload(a["ocr_text"], {}), "item": it, "current": self.current_grade(answer_id),
                "history": hist, "rules": rules, "approved_rule": self.approved_rule(a["item_id"]),
                "page": dict(page) if page else None,
                "pending": next((h for h in hist if h["state"] == "pending_approval"), None)}

    def group_of(self, grade, answer) -> str:
        if grade is None:
            return "no_rule" if not self.approved_rule(answer["item_id"]) else "error"
        if grade["state"] != "current":
            return "conflict"
        if grade["source"] == "human":
            return "human"
        return {MANUAL: "manual", REVIEW: "review", RECOGNITION: "recognition", ERROR: "error"}.get(
            grade["status"], "auto")

    def results(self):
        """Matrix of students x items. Undecided cells carry no score (never 0)."""
        items = self.items()
        lay = self.meta("layout") and jload(self.meta("layout"))
        students = [dict(r) for r in self.db.execute(
            "SELECT DISTINCT s.id, s.name FROM students s JOIN answers a ON a.student_id=s.id ORDER BY s.id")]
        grades = {}
        for r in self.db.execute("SELECT a.id AS aid, a.student_id, a.item_id, a.recog_status, a.text, "
                                 "g.status, g.score, g.source, g.state, g.rule_id FROM answers a "
                                 "LEFT JOIN grades g ON g.answer_id=a.id AND g.state='current'"):
            grades[(r["student_id"], r["item_id"])] = dict(r)
        conflicts = {r["answer_id"] for r in self.db.execute(
            "SELECT answer_id FROM grades WHERE state='pending_approval'")}
        rows = []
        counts = {k: 0 for k in GRADE_GROUPS} | {"missing": 0}
        for s in students:
            cells, total, pending = {}, 0.0, 0
            for it in items:
                g = grades.get((s["id"], it["id"]))
                if g is None:
                    cells[it["id"]] = {"group": "missing", "score": None}
                    counts["missing"] += 1
                    pending += 1
                    continue
                grp = self.group_of({"status": g["status"], "source": g["source"], "state": "current"}
                                    if g["status"] else None, {"item_id": it["id"]})
                if g["aid"] in conflicts:
                    grp = "conflict"
                counts[grp] += 1
                decided = g["status"] in DETERMINED and grp != "conflict" and it["rule"] is not None
                if decided:
                    total += g["score"]
                else:
                    pending += 1
                cells[it["id"]] = {"group": grp, "status": g["status"], "score": g["score"] if decided else None,
                                   "answer_id": g["aid"], "text": g["text"], "recog": g["recog_status"]}
            rows.append({"student": s, "cells": cells, "decided_sum": total, "pending": pending,
                         "total": total if pending == 0 else None})
        missing_pages = self.missing_pages(lay)
        return {"items": items, "rows": rows, "counts": counts, "missing_pages": missing_pages}

    def missing_pages(self, lay=None):
        lay = lay or (self.meta("layout") and jload(self.meta("layout")))
        if not lay:
            return []
        out = []
        have: dict[str, set] = {}
        for r in self.db.execute("SELECT student_id, page_no FROM pages WHERE status='ok'"):
            have.setdefault(r["student_id"], set()).add(r["page_no"])
        for sid, pages in sorted(have.items()):
            miss = sorted(set(range(1, lay["pages"] + 1)) - pages)
            if miss:
                out.append({"student_id": sid, "pages": miss})
        return out

    def attention(self):
        """Everything a person must look at, by category."""
        pages = [dict(r, issues=jload(r["issues"], [])) for r in self.db.execute(
            "SELECT p.*, s.filename FROM pages p JOIN sheets s ON s.id=p.sheet_id WHERE p.status='needs_attention'")]
        failed = [dict(r) for r in self.db.execute("SELECT * FROM jobs WHERE status='failed'")]
        items = [i for i in self.items() if not i["confirmed"] or not i["rule"]]
        return {"pages": pages, "failed_jobs": failed, "items": items, "missing_pages": self.missing_pages(),
                "registration_issues": jload(self.meta("registration_issues"), [])}

    def queue(self, group: str, item_id=None, student_id=None):
        """Answers in a group (manual/review/recognition/conflict...) for sequential work."""
        out = []
        res = self.results()
        for row in res["rows"]:
            if student_id and row["student"]["id"] != student_id:
                continue
            for it in res["items"]:
                if item_id and it["id"] != item_id:
                    continue
                cell = row["cells"][it["id"]]
                if cell["group"] == group and cell.get("answer_id"):
                    out.append({"answer_id": cell["answer_id"], "student_id": row["student"]["id"],
                                "item_id": it["id"], "label": it["label"]})
        key = (lambda x: (x["student_id"], x["item_id"])) if student_id else (lambda x: (x["item_id"], x["student_id"]))
        return sorted(out, key=key)

    # B07: finalize / export -------------------------------------------------------
    def finalize_blockers(self):
        res = self.results()
        b = []
        if not res["rows"]:
            b.append("採点対象の解答がありません")
        for k, label in GRADE_GROUPS.items():
            if k not in ("auto", "human") and res["counts"][k]:
                b.append(f"{label}: {res['counts'][k]} 件")
        if res["counts"]["missing"]:
            b.append(f"解答なし (ページ欠落など): {res['counts']['missing']} 件")
        att = self.attention()
        if att["pages"]:
            b.append(f"対応付けできていないページ: {len(att['pages'])} 件")
        if att["failed_jobs"]:
            b.append(f"失敗した処理: {len(att['failed_jobs'])} 件")
        return b

    def finalize(self):
        if self.finalized:
            raise Conflict("既に確定済みです")
        blockers = self.finalize_blockers()
        if blockers:
            raise Conflict("確定できません: " + " / ".join(blockers))
        snap = self._export_rows(final=True)
        with tx(self.db) as c:
            c.execute("INSERT INTO finalizations (created_at, username, snapshot, active) VALUES (?,?,?,1)",
                      (now(), self.user["username"], jdump(snap)))
            self._audit(c, "finalize")

    def unfinalize(self, reason: str):
        if not reason.strip():
            raise ValueError("確定解除の理由を入力してください")
        with tx(self.db) as c:
            c.execute("UPDATE finalizations SET active=0 WHERE active=1")
            self._audit(c, "unfinalize", reason[:500])

    def _export_rows(self, final=False):
        res = self.results()
        out = []
        for row in res["rows"]:
            rec = {"student_id": row["student"]["id"], "name": row["student"]["name"] or "",
                   "total": row["total"], "decided_sum": row["decided_sum"], "undecided_items": row["pending"],
                   "items": {}}
            for it in res["items"]:
                cell = row["cells"][it["id"]]
                rec["items"][it["id"]] = {"label": it["label"], "score": cell["score"],
                                          "status": STATUS_LABELS.get(cell.get("status"), "未採点")
                                          if cell["group"] != "missing" else "解答なし"}
            out.append(rec)
        return {"exam": self.title, "engine_version": ENGINE_VERSION, "finalized": final, "students": out}

    def export(self, fmt="csv") -> tuple[bytes, str]:
        fin = self.db.execute("SELECT * FROM finalizations WHERE active=1").fetchone()
        data = jload(fin["snapshot"]) if fin else self._export_rows(final=False)
        if fmt == "json":
            return json.dumps(data, ensure_ascii=False, indent=2).encode(), "application/json"
        buf = io.StringIO()
        w = csv.writer(buf)
        item_ids = list(data["students"][0]["items"]) if data["students"] else [i["id"] for i in self.items()]
        labels = [data["students"][0]["items"][i]["label"] for i in item_ids] if data["students"] else item_ids
        w.writerow(["成績状態", "確定済み" if data["finalized"] else "未確定 (暫定)"])
        w.writerow(["学籍番号", "氏名", "合計", "確定分小計", "未確定設問数"]
                   + [f"{lb} 得点" for lb in labels] + [f"{lb} 状態" for lb in labels])
        for s in data["students"]:
            w.writerow([s["student_id"], s["name"], "" if s["total"] is None else s["total"], s["decided_sum"],
                        s["undecided_items"]]
                       + ["" if s["items"][i]["score"] is None else s["items"][i]["score"] for i in item_ids]
                       + [s["items"][i]["status"] for i in item_ids])
        return ("﻿" + buf.getvalue()).encode("utf-8"), "text/csv; charset=utf-8"

    # measurements -----------------------------------------------------------------
    def metrics(self):
        """Counts that make claims about automation measurable (no estimates)."""
        ans = self.db.execute(
            "SELECT COUNT(*) n, SUM(json_extract(ocr_text,'$.status')='recognized') ok, "
            "SUM(json_extract(ocr_text,'$.status')='blank') blank, "
            "SUM(json_extract(ocr_text,'$.status') IN ('uncertain','unreadable')) routed, "
            "SUM(corrected_by IS NOT NULL) corrected, "
            "SUM(corrected_by IS NOT NULL AND json_extract(ocr_text,'$.status')='recognized' "
            "AND json_extract(ocr_text,'$.text') != text) ocr_wrong FROM answers").fetchone()
        g = self.db.execute("SELECT COUNT(*) n, SUM(source='auto' AND status IN ('correct','incorrect','partial',"
                            "'no_answer')) auto, SUM(source='human') human, "
                            "SUM(source='human' AND answer_id IN (SELECT answer_id FROM grades WHERE source='auto' "
                            "AND state='history' AND status IN ('correct','incorrect','partial'))) overridden "
                            "FROM grades WHERE state='current'").fetchone()
        n = g["n"] or 0
        # human work, measured from the timestamps of what graders actually did. Events of one user
        # less than 0.5 s apart are one operation (a bulk grade); gaps over 10 min count as breaks.
        events = sorted([(r[0], r[1]) for r in self.db.execute(
            "SELECT grader, created_at FROM grades WHERE source='human' AND state IN ('current','history')")] +
            [(r[0], r[1]) for r in self.db.execute(
                "SELECT corrected_by, corrected_at FROM answers WHERE corrected_by IS NOT NULL")])
        ops, active, last = 0, 0.0, {}
        for user, ts in events:
            prev = last.get(user)
            if prev is None or ts - prev >= 0.5:
                ops += 1
                if prev is not None and ts - prev < 600:
                    active += ts - prev
            last[user] = ts
        untouched = self.db.execute(
            "SELECT COUNT(*) FROM answers a WHERE a.corrected_by IS NULL AND NOT EXISTS (SELECT 1 FROM grades g "
            "WHERE g.answer_id=a.id AND g.source='human')").fetchone()[0]
        ok, auto = ans["ok"] or 0, g["auto"] or 0
        return {"answers": ans["n"], "recognized_automatically": ans["ok"], "blank_detected": ans["blank"],
                "recognition_routed_to_human": ans["routed"],
                "recognition_confirmed_or_corrected_by_human": ans["corrected"],
                "auto_recognized_but_human_changed": ans["ocr_wrong"],
                "grades": n, "auto_determined": g["auto"], "human_graded": g["human"],
                "auto_rate": round((g["auto"] or 0) / n, 4) if n else None,
                "human_overrode_auto": g["overridden"],
                "recognition_human_correction_rate": round((ans["ocr_wrong"] or 0) / ok, 4) if ok else None,
                "grading_human_correction_rate": round((g["overridden"] or 0) / auto, 4) if auto else None,
                "answers_without_human_action": untouched,
                "human_operations": ops, "human_active_seconds": round(active, 1),
                "human_seconds_per_operation": round(active / (ops - 1), 1) if ops > 1 else None}

    # time study: measured grading time without the system, on a sample ------------------
    TIME_STUDY_SIZE = 20
    TIME_STUDY_BREAK = 600  # a single answer taking longer than this is an interruption, not grading

    def _time_study_sample(self):
        """A fixed, reproducible sample of answers (independent of their content and results)."""
        ids = [r[0] for r in self.db.execute("SELECT id FROM answers")]
        return sorted(ids, key=lambda i: hashlib.sha256(f"{self.id}:{i}".encode()).hexdigest())[:self.TIME_STUDY_SIZE]

    def time_study_next(self):
        """Start timing the next sample answer for this user: the person grades it the traditional way,
        from the image, question and model answer only (no recognition or automatic result shown).
        These scores are kept apart and never affect any grade."""
        done = {r[0] for r in self.db.execute(
            "SELECT answer_id FROM time_study WHERE username=? AND ended_at IS NOT NULL", (self.user["username"],))}
        for aid in self._time_study_sample():
            if aid not in done:
                with tx(self.db) as c:
                    c.execute("INSERT INTO time_study (answer_id, username, started_at) VALUES (?,?,?) "
                              "ON CONFLICT(answer_id, username) DO UPDATE SET started_at=excluded.started_at",
                              (aid, self.user["username"], now()))
                a = self.answer(aid)
                return {"answer": a, "item": self.item(a["item_id"])}
        return None

    def time_study_record(self, answer_id: int, score):
        a = self.answer(answer_id)
        pts = self.item(a["item_id"])["points"]
        score = float(score)
        if not 0 <= score <= pts:
            raise ValueError(f"得点は 0〜{pts} の範囲で入力してください")
        with tx(self.db) as c:
            n = c.execute("UPDATE time_study SET ended_at=?, score=? WHERE answer_id=? AND username=? "
                          "AND ended_at IS NULL", (now(), score, answer_id, self.user["username"])).rowcount
        if not n:
            raise Conflict("この解答の計測は開始されていません")

    def time_study(self):
        """Grading-time reduction from two measurements in this exam: seconds per answer when grading
        without the system (time study sample) and the measured active time of graders using it."""
        secs = [r[0] for r in self.db.execute(
            "SELECT ended_at - started_at FROM time_study WHERE ended_at IS NOT NULL")
            if r[0] <= self.TIME_STUDY_BREAK]
        n_all = self.db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
        m = self.metrics()
        out = {"sample_measured": len(secs), "sample_size": min(self.TIME_STUDY_SIZE, n_all), "answers": n_all,
               "manual_seconds_per_answer": round(sum(secs) / len(secs), 1) if secs else None,
               "assisted_seconds_measured": m["human_active_seconds"],
               "grading_complete": not any("待ち" in b or "要確認" in b for b in self.finalize_blockers())}
        if secs:
            out["manual_seconds_all_answers"] = round(out["manual_seconds_per_answer"] * n_all, 1)
            if out["grading_complete"] and m["human_operations"]:
                out["time_reduction"] = round(1 - m["human_active_seconds"] / out["manual_seconds_all_answers"], 4)
        return out

    def audit(self, limit=200):
        return [dict(r) for r in self.db.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))]
