"""Portable launcher for eval-loop-engineering (no PYTHONPATH setup required).

Usage:
  python3 <plugin-root>/scripts/eval_loop.py run --experiment EXP [--advice ADV] --run-dir DIR
  python3 <plugin-root>/scripts/eval_loop.py report --run-dir DIR
  python3 <plugin-root>/scripts/eval_loop.py normalize --run-dir DIR
  python3 <plugin-root>/scripts/eval_loop.py demo --run-dir DIR
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from eval_loop.__main__ import main as cli_main  # noqa: E402
from eval_loop.advisor import Advisor  # noqa: E402
from eval_loop.controller import (  # noqa: E402
    DeclarationError,
    EvalLoopController,
    PreflightError,
    load_declaration_file,
)
from eval_loop.record import format_normalized_jsonl, read_events  # noqa: E402


def _run_demo(run_dir: str) -> int:
    demo_dir = PLUGIN_ROOT / "fixtures" / "demo"
    exp_path = demo_dir / "experiment.json"
    advice_path = demo_dir / "advice.json"
    expected_path = demo_dir / "expected-normalized.jsonl"

    rd = Path(run_dir)
    try:
        decl = load_declaration_file(exp_path)
        advisor = Advisor.from_file(advice_path)
        controller = EvalLoopController(decl, advisor, rd)
        controller.run()
    except (DeclarationError, PreflightError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    events = read_events(rd / "events.jsonl")
    actual = format_normalized_jsonl(events, run_dir=rd)

    if not expected_path.exists():
        print(f"Error: expected file not found: {expected_path}", file=sys.stderr)
        return 1

    expected = expected_path.read_text(encoding="utf-8")
    if actual == expected:
        print("DEMO MATCH")
        return 0

    diff = difflib.unified_diff(
        expected.splitlines(keepends=True),
        actual.splitlines(keepends=True),
        fromfile="expected-normalized.jsonl",
        tofile="actual-normalized.jsonl",
    )
    sys.stdout.writelines(diff)
    return 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "demo":
        parser = argparse.ArgumentParser(
            prog="eval_loop.py demo",
            description="Run the shipped demo experiment and compare its normalized record.",
        )
        parser.add_argument(
            "--run-dir",
            required=True,
            help="Directory for demo run output (holdout history is stored in its parent).",
        )
        parsed = parser.parse_args(args[1:])
        return _run_demo(parsed.run_dir)

    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
