"""Command-line interface for eval_loop: run, report, and normalize."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .advisor import Advisor
from .controller import (
    DeclarationError,
    EvalLoopController,
    HoldoutIntegrityError,
    PreflightError,
    load_declaration_file,
)
from .record import format_normalized_jsonl, read_events
from .report import generate_report_files


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval_loop",
        description="Eval Loop Engineering controller, report generator, and record normalizer.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Run or resume an evaluation loop experiment.")
    p_run.add_argument("--experiment", required=True, help="Path to experiment declaration JSON.")
    p_run.add_argument(
        "--advice",
        required=False,
        default=None,
        help="Path to recorded offline advice JSON (optional; unavailable mode if omitted).",
    )
    p_run.add_argument("--run-dir", required=True, help="Directory for events.jsonl and reports.")
    p_run.add_argument(
        "--stop-at",
        required=False,
        default=None,
        choices=["combination-plan"],
        help="Stop after lever loops and write a combination_checkpoint event before combination search.",
    )

    p_rep = sub.add_parser("report", help="Regenerate report.md and report.json from events.jsonl.")
    p_rep.add_argument("--run-dir", required=True, help="Run directory containing events.jsonl.")

    p_norm = sub.add_parser(
        "normalize",
        help="Print normalized events.jsonl with volatile and machine-local fields removed.",
    )
    p_norm.add_argument("--run-dir", required=True, help="Run directory containing events.jsonl.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 2 on declaration/preflight error."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "run":
        try:
            decl = load_declaration_file(args.experiment, run_dir=args.run_dir)
            advisor = Advisor.from_file(args.advice)
            controller = EvalLoopController(decl, advisor, args.run_dir)
            controller.run(stop_at=args.stop_at)
        except (DeclarationError, PreflightError, HoldoutIntegrityError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.subcommand == "report":
        rd = Path(args.run_dir)
        events_file = rd / "events.jsonl"
        if not events_file.exists():
            print(f"Error: events.jsonl not found in {rd}", file=sys.stderr)
            return 2
        try:
            generate_report_files(rd)
        except (ValueError, HoldoutIntegrityError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.subcommand == "normalize":
        rd = Path(args.run_dir)
        events_file = rd / "events.jsonl"
        if not events_file.exists():
            print(f"Error: events.jsonl not found in {rd}", file=sys.stderr)
            return 2
        try:
            events = read_events(events_file)
            sys.stdout.write(format_normalized_jsonl(events, run_dir=rd))
        except (ValueError, HoldoutIntegrityError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
