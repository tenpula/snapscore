"""Run the grading engine in a separate process with per-answer time limits.

A pathological answer can never hang or crash the application: it times out
and becomes "要確認" (review), and a crashed worker yields "処理エラー" for the
unfinished answers (retryable) instead of any score.
"""
from __future__ import annotations

import multiprocessing as mp
import signal

from .engine import ERROR, REVIEW, grade_readings

PER_ANSWER_SECONDS = 5


class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout()


def _worker(conn, tasks, per_answer):
    signal.signal(signal.SIGALRM, _alarm)
    for key, rule, text, recog, *rest in tasks:
        try:
            signal.alarm(per_answer)
            res = grade_readings(rule, text, recog, rest[0] if rest else ())
            signal.alarm(0)
        except _Timeout:
            res = {"status": REVIEW, "score": None, "reason": "判定が時間内に終わらない (複雑すぎる式)",
                   "checks": [{"check": "limits", "result": "timeout"}], "answer": text}
        except Exception as e:  # noqa: BLE001 - never let one answer stop the batch
            signal.alarm(0)
            res = {"status": ERROR, "score": None, "reason": f"処理エラー: {type(e).__name__}",
                   "checks": [], "answer": text}
        conn.send((key, res))
    conn.send(None)
    conn.close()


def grade_many(tasks: list[tuple], per_answer: int = PER_ANSWER_SECONDS) -> dict:
    """tasks: [(key, rule, text, recog_status[, other_readings])] -> {key: result}"""
    if not tasks:
        return {}
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker, args=(child, tasks, per_answer), daemon=True)
    proc.start()
    child.close()
    results: dict = {}
    deadline = per_answer * len(tasks) + 30
    try:
        while True:
            if not parent.poll(deadline):
                break
            msg = parent.recv()
            if msg is None:
                break
            results[msg[0]] = msg[1]
    except EOFError:
        pass
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
    for key, _rule, text, *_ in tasks:
        if key not in results:
            results[key] = {"status": ERROR, "score": None, "reason": "処理エラー: 採点プロセスが異常終了",
                            "checks": [], "answer": text}
    return results
