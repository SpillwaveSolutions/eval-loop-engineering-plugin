"""Command-line interface for eval_loop: run, report, and normalize."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .advisor import Advisor
from .controller import (
    DeclarationError,
    EvalLoopController,
    HoldoutIntegrityError,
    PreflightError,
    load_case_units,
    load_declaration_file,
)
from .design import DesignError, assign_arm, sample_ratio_check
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

    p_design = sub.add_parser(
        "design",
        help="Check the experiment design (hypothesis, assignment, sample size) before running.",
    )
    p_design.add_argument("--experiment", required=True, help="Path to experiment declaration JSON.")

    p_assign = sub.add_parser(
        "assign",
        help="Deterministically assign users or sessions to treatment or control.",
    )
    p_assign.add_argument("--salt", required=True, help="Experiment salt; a new salt reshuffles.")
    p_assign.add_argument(
        "--unit-id", action="append", default=[], help="User or session ID (repeatable)."
    )
    p_assign.add_argument(
        "--ids-file", default=None, help="File with one user or session ID per line."
    )
    p_assign.add_argument(
        "--treatment-share", type=float, default=0.5, help="Share of units sent to treatment."
    )

    return parser


def _design_check(experiment: str) -> int:
    decl = load_declaration_file(experiment)
    design = decl.design
    assert design is not None
    out: dict = {"experiment_design": design.to_payload()}
    needed = design.sample_size.required_units
    if design.assignment_method == "paired":
        out["mode"] = "offline"
        units = load_case_units(decl.holdout_dataset_path, design.assignment_unit)
        out["holdout_case_count"] = len(units)
        out["holdout_unit_count"] = len(set(units.values()))
        out["powered"] = out["holdout_unit_count"] >= needed
        out["ready_to_run"] = out["powered"]
    else:
        # A valid hash design is ready to start collecting live traffic. Power is checked
        # against the units collected, which only the live system knows.
        out["mode"] = "live"
        out["powered"] = None
        out["ready_to_run"] = True
        out["required_units"] = needed
        out["next_step"] = (
            f"Route each {design.assignment_unit} with the 'assign' command and collect at least "
            f"{needed} {design.assignment_unit}s in total before reading the result. Check the "
            "sample ratio mismatch result too. The offline 'run' command needs method 'paired'."
        )
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    if design.assignment_method == "paired" and not out["powered"]:
        print(
            f"Error: underpowered: holdout has {out['holdout_unit_count']} distinct "
            f"{design.assignment_unit}s, design needs {needed}",
            file=sys.stderr,
        )
        return 2
    return 0


def _assign(args: argparse.Namespace) -> int:
    ids = list(args.unit_id)
    if args.ids_file:
        ids.extend(
            line.strip()
            for line in Path(args.ids_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if not ids:
        raise DesignError("pass at least one --unit-id or an --ids-file")
    rows = [
        {"unit_id": uid, "arm": assign_arm(uid, args.salt, args.treatment_share)}
        for uid in dict.fromkeys(ids)
    ]
    t = sum(1 for r in rows if r["arm"] == "treatment")
    out = {
        "salt": args.salt,
        "treatment_share": args.treatment_share,
        "assignments": rows,
        "sample_ratio_check": sample_ratio_check(t, len(rows) - t, args.treatment_share),
    }
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return 0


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

    if args.subcommand == "design":
        try:
            return _design_check(args.experiment)
        except (DeclarationError, PreflightError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    if args.subcommand == "assign":
        try:
            return _assign(args)
        except (DesignError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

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
