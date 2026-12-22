"""Command-line interface for the MATCHMAKERS TCR Design Challenge toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from matchmakers_tcr.reference import load_reference
from matchmakers_tcr.submission import (
    build_submission_rows,
    read_candidates_csv,
    write_submission_csv,
)
from matchmakers_tcr.validation import validate_submission_csv


def _cmd_info(args: argparse.Namespace) -> int:
    ref = load_reference(args.ref_dir)
    print("MATCHMAKERS TCR Design Challenge — Reference Summary")
    print(f"  Submission deadline (PST): {ref.submission_deadline_pst}")
    print(f"  CDR3 length bounds:        {ref.cdr3_min_length}-{ref.cdr3_max_length} aa")
    print(
        f"  Design cap per target:     {ref.max_designs_per_target} "
        f"(top {ref.guaranteed_tested_per_target} guaranteed tested)"
    )
    print("  Targets:")
    for target in ref.targets:
        print(f"    {target.epitope_number}: {target.peptide} ({target.hla_allele})")
    print("  TCRAFT Germline Gene Panel:")
    print(
        f"    TRAV: {len(ref.trav)} | TRAJ: {len(ref.traj)} | "
        f"TRBV: {len(ref.trbv)} | TRBJ: {len(ref.trbj)}"
    )
    print(f"    TRAJ with W anchor: {', '.join(ref.w_anchor_traj_genes)}")
    print(f"    TRAC length: {len(ref.trac)} aa | TRBC length: {len(ref.trbc)} aa")
    return 0


def _resolve_cli_reference(args: argparse.Namespace):
    ref = load_reference(args.ref_dir)
    manifest_path: Path | None = getattr(args, "manifest", None)
    if manifest_path is not None:
        from matchmakers_tcr.pipelines.cofold_screen import reference_for_manifest
        from matchmakers_tcr.pipelines.schemas import load_design_manifest

        manifest = load_design_manifest(manifest_path)
        return reference_for_manifest(manifest, ref)
    return ref


def _cmd_assemble(args: argparse.Namespace) -> int:
    ref = _resolve_cli_reference(args)
    candidates = read_candidates_csv(args.input_csv)
    rows = build_submission_rows(
        candidates,
        team_name=args.team,
        ref=ref,
        auto_rank=args.auto_rank,
    )
    out_path = write_submission_csv(rows, args.output)
    print(f"Wrote {len(rows)} assembled designs to {out_path}")

    if not args.no_validate:
        report = validate_submission_csv(out_path, ref=ref, expected_team=args.team)
        print(report.format_text())
        return 0 if report.is_valid else 1
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    ref = _resolve_cli_reference(args)
    report = validate_submission_csv(
        args.submission_csv,
        ref=ref,
        expected_team=args.team,
        require_single_team=not args.allow_multiple_teams,
        check_developability=not args.no_developability,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())

    if not report.is_valid:
        return 1
    if args.strict_warnings and report.warnings:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matchmakers-tcr",
        description="MATCHMAKERS TCR Design Challenge reference, assembly, and validation CLI.",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=None,
        help="Path to data/reference directory (defaults to repo data/reference).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser(
        "info", help="Display competition targets, rules, and TCRAFT panel counts."
    )
    p_info.set_defaults(func=_cmd_info)

    p_asm = sub.add_parser(
        "assemble",
        help="Assemble a candidate design CSV into a full competition submission CSV.",
    )
    p_asm.add_argument("input_csv", type=Path, help="Candidate CSV with V/J/CDR3/Epitope columns.")
    p_asm.add_argument(
        "-o", "--output", type=Path, required=True, help="Output submission CSV path."
    )
    p_asm.add_argument(
        "--team", required=True, help="Team/model name (lowercase letters, digits, hyphens)."
    )
    p_asm.add_argument(
        "--auto-rank",
        action="store_true",
        help="Assign consecutive ranks 1..N per epitope in input row order.",
    )
    p_asm.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional design manifest JSON to scope target epitopes and sizing caps.",
    )
    p_asm.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip post-assembly validation.",
    )
    p_asm.set_defaults(func=_cmd_assemble)

    p_val = sub.add_parser(
        "validate",
        help="Validate a submission CSV against all MATCHMAKERS competition rules.",
    )
    p_val.add_argument("submission_csv", type=Path, help="Submission CSV file to validate.")
    p_val.add_argument(
        "--team", default=None, help="Assert that every Sample_id uses this team prefix."
    )
    p_val.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional design manifest JSON to scope target epitopes and sizing caps.",
    )
    p_val.add_argument(
        "--allow-multiple-teams",
        action="store_true",
        help="Allow rows from multiple team names in a single CSV.",
    )
    p_val.add_argument(
        "--no-developability",
        action="store_true",
        help="Disable non-fatal expression/developability warnings.",
    )
    p_val.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Exit non-zero if any warnings are emitted.",
    )
    p_val.add_argument("--json", action="store_true", help="Emit validation report as JSON.")
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
