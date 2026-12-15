"""Command line: python -m snapscore <command>

  serve     [--data DIR] [--port 8800]    start the local web UI
  adduser   USER [--admin]                create a user (asks for password)
  demo      [--data DIR]                  create a demo exam from synthetic data
  train-digits --mnist mnist.npz [--out models/digits.npz]   optional second-opinion digit model
  evaluate  [--students N] [--style print|hand|digits|real]              measure recognition / grading on synthetic sheets

Local LLM (optional, for rule proposals only):
  SNAPSCORE_LLM_MODEL_PATH=/path/model.gguf   in-process llama.cpp
  SNAPSCORE_LLM_URL=http://127.0.0.1:8080/v1   OpenAI-compatible local server
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys

from . import netguard


def main(argv=None):
    netguard.install()  # before anything else can open a connection
    p = argparse.ArgumentParser(prog="snapscore")
    p.add_argument("--data", default=os.environ.get("SNAPSCORE_DATA", "data"))
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8800)
    u = sub.add_parser("adduser")
    u.add_argument("username")
    u.add_argument("--admin", action="store_true")
    d = sub.add_parser("demo")
    d.add_argument("--user", default="teacher")
    d.add_argument("--llm", action="store_true", help="use the local LLM for rule proposals")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--students", type=int, default=20)
    ev.add_argument("--seed", type=int, default=7)
    ev.add_argument("--style", choices=["print", "hand", "digits", "real"], default="print",
                    help="hand: simulated handwriting-like distortion; digits: real handwritten digits "
                         "(MNIST test split, needs --digits-file); real: also real handwritten letters "
                         "(EMNIST ByClass test split, needs --letters-file)")
    ev.add_argument("--digits-file", help="mnist.npz (x_test / y_test arrays), for --style digits / real")
    ev.add_argument("--letters-file", help="npz with images (N,28,28) and chars (N,), for --style real")
    td = sub.add_parser("train-digits")
    td.add_argument("--mnist", required=True, help="mnist.npz (x_train/y_train/x_test/y_test)")
    td.add_argument("--out", default="models/digits.npz")
    args = p.parse_args(argv)

    from .llm import LLMError, runtime_from_env
    try:
        runtime = runtime_from_env()
    except LLMError as e:
        print(f"ローカル LLM を使用しません: {e}", file=sys.stderr)
        runtime = None

    if args.cmd == "serve":
        from .web import serve
        print(f"SnapScore: http://{args.host}:{args.port}/  (データ: {os.path.abspath(args.data)})")
        serve(args.data, args.host, args.port, runtime)
    elif args.cmd == "adduser":
        from .service import App
        pw = os.environ.get("SNAPSCORE_PASSWORD") or getpass.getpass("パスワード: ")
        App(args.data).create_user(args.username, pw, "admin" if args.admin else "grader")
        print("作成しました")
    elif args.cmd == "demo":
        from .demo import run_demo
        run_demo(args.data, args.user, runtime if args.llm else None)
    elif args.cmd == "train-digits":
        import json
        from . import digits, synth
        print(json.dumps(digits.train(args.mnist, args.out, synth.FONTS + [synth.JP_FONT]), indent=1))
    elif args.cmd == "evaluate":
        from .evaluate import run
        if args.style in ("digits", "real"):
            if not args.digits_file or (args.style == "real" and not args.letters_file):
                p.error("--style digits needs --digits-file; --style real also --letters-file")
            from . import synth
            synth.load_handwritten_digits(args.digits_file)
            if args.style == "real":
                synth.load_handwritten_letters(args.letters_file)
        run(args.students, args.seed, args.style)


if __name__ == "__main__":
    main()
