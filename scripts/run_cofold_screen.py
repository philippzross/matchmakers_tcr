#!/usr/bin/env python3
"""Provider-agnostic CLI for TCR-pMHC co-folding screen, scoring, and submission export.

Modes:
  prepare      Generate paired Boltz-2/Protenix input files and `cofold_jobs.json`.
  run-local    Execute prepared jobs locally with checkpointing/resume (supports GPU sharding).
  score        Parse finished structures/PAE/confidence into `evaluated_candidates.csv`.
  rank-export  Diversify, basin-balance, rank 1..200 per target, and validate submission CSV.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matchmakers_tcr.pipelines.cofold_screen import (
    ENGINE_BOLTZ_CONFIGS,
    SUPPORTED_ENGINES,
    CofoldJobSpec,
    build_boltz2_cli_command,
    build_protenix_cli_command,
    build_v_gene_msa_cache_plan,
    export_validated_submission,
    prepare_cofold_jobs,
    score_completed_jobs,
    select_ranked_portfolio,
)
from matchmakers_tcr.pipelines.schemas import (
    ALL_CONFORMER_SCORE_COLUMNS,
    EVALUATED_CANDIDATE_COLUMNS,
    DesignedCandidateRecord,
    EvaluatedCandidateRecord,
    load_design_manifest,
    read_records_csv,
    write_records_csv,
)


def _load_jobs(plan_path: Path) -> list[CofoldJobSpec]:
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    jobs: list[CofoldJobSpec] = []
    for item in raw:
        jobs.append(
            CofoldJobSpec(
                job_id=str(item["job_id"]),
                candidate_id=str(item["candidate_id"]),
                target_id=str(item["target_id"]),
                condition=str(item["condition"]),
                conformer_id=item.get("conformer_id"),
                is_wt=bool(item.get("is_wt", False)),
                peptide=str(item["peptide"]),
                engine=str(item["engine"]),
                method=item.get("method"),
                groove_only=bool(item.get("groove_only", False)),
                include_b2m=bool(item.get("include_b2m", True)),
                template_cif_path=item.get("template_cif_path"),
                input_path=str(item["input_path"]),
                cdr3_alpha_range=(
                    int(item["cdr3_alpha_range"][0]),
                    int(item["cdr3_alpha_range"][1]),
                ),
                cdr3_beta_range=(
                    int(item["cdr3_beta_range"][0]),
                    int(item["cdr3_beta_range"][1]),
                ),
                chain_lengths={str(k): int(v) for k, v in item["chain_lengths"].items()},
            )
        )
    return jobs


def _run_job_local(
    job: CofoldJobSpec,
    out_dir: Path,
    *,
    cache_dir: str | None,
    protenix_root: str | None,
    protenix_model: str,
    seed: int,
    diffusion_samples: int,
    recycling_steps: int,
    sampling_steps: int,
    use_msa_server: bool,
    dry_run: bool,
) -> dict[str, Any]:
    ckpt_file = out_dir / "checkpoints" / job.engine / f"{job.job_id}.done.json"
    if ckpt_file.is_file():
        return {"job_id": job.job_id, "status": "skipped_cached"}

    job_results_dir = out_dir / "results" / job.engine / job.job_id
    tmp_dir = out_dir / "tmp" / job.engine / job.job_id

    if job.engine in ENGINE_BOLTZ_CONFIGS:
        boltz_cache = cache_dir or os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz"))
        cmd = build_boltz2_cli_command(
            job.input_path,
            tmp_dir,
            boltz_cache,
            engine=job.engine,
            diffusion_samples=diffusion_samples,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            seed=seed,
            use_msa_server=use_msa_server,
        )
        env = os.environ.copy()
        env["BOLTZ_CACHE"] = boltz_cache
        env["PYTHONUNBUFFERED"] = "1"
    else:
        cmd = build_protenix_cli_command(
            job.input_path,
            tmp_dir,
            model_name=protenix_model,
            seeds=(seed,),
            n_sample=diffusion_samples,
            use_msa=True,
        )
        env = os.environ.copy()
        if protenix_root:
            env["PROTENIX_ROOT_DIR"] = protenix_root
        env["PYTHONUNBUFFERED"] = "1"

    if dry_run:
        return {"job_id": job.job_id, "status": "dry_run", "cmd": cmd}

    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    job_results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Co-fold job {job.job_id} ({job.engine}) failed (rc={proc.returncode}):\n"
            f"{proc.stderr[-1500:]}"
        )

    # Collect prediction artifacts into canonical `results/<engine>/<job_id>/`.
    if job.engine in ENGINE_BOLTZ_CONFIGS:
        pred_dirs = list(tmp_dir.glob("boltz_results_*/predictions/*"))
        if not pred_dirs:
            raise FileNotFoundError(f"No Boltz-2 prediction dir found under {tmp_dir}")
        for artifact in pred_dirs[0].iterdir():
            if artifact.is_file():
                shutil.copy2(artifact, job_results_dir / artifact.name)
    else:
        pred_dirs = list(tmp_dir.glob(f"{job.job_id}/seed_{seed}/predictions"))
        if not pred_dirs:
            pred_dirs = list(tmp_dir.glob("*/seed_*/predictions"))
        if not pred_dirs:
            raise FileNotFoundError(f"No Protenix prediction dir found under {tmp_dir}")
        for artifact in pred_dirs[0].iterdir():
            if artifact.is_file():
                shutil.copy2(artifact, job_results_dir / artifact.name)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    meta = {
        "job_id": job.job_id,
        "engine": job.engine,
        "status": "completed",
        "elapsed_sec": elapsed,
        "seed": seed,
    }
    ckpt_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare, run, score, and export TCR-pMHC co-folding screens."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["prepare", "run-local", "score", "rank-export"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--manifest",
        default="configs/tcr_design_manifest.json",
        help="Path to shared TCR design manifest JSON.",
    )
    parser.add_argument(
        "--candidates-csv",
        default="experiments/tcr_design/designed_candidates.csv",
        help="Path to designed_candidates.csv (input for prepare/run-local/score).",
    )
    parser.add_argument(
        "--out-dir",
        default="experiments/tcr_design/cofold",
        help="Output directory for prepared inputs, checkpoints, results, and CSVs.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target ID filter (e.g., YLS AID).",
    )
    parser.add_argument(
        "--max-candidates-per-target",
        type=int,
        default=None,
        help="Optional cap per target (smoke-test / budget guardrail).",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=list(SUPPORTED_ENGINES),
        default=list(SUPPORTED_ENGINES),
        help="Co-folding engines to schedule or run.",
    )
    parser.add_argument(
        "--no-decoys",
        action="store_true",
        help="Skip unrelated HLA-A*02:01 decoy jobs (3REW/7ZUC).",
    )
    parser.add_argument(
        "--groove-only",
        action="store_true",
        help="Use truncated HLA alpha1-alpha2 groove (1-180) without B2M for fast screening.",
    )
    parser.add_argument(
        "--template-matrix",
        action="store_true",
        help="Generate 7x per-conformer template-conditioned Boltz-2 jobs for top finalists.",
    )
    parser.add_argument(
        "--template-top-k",
        type=int,
        default=20,
        help="Number of top candidates per target included in --template-matrix.",
    )
    parser.add_argument(
        "--msa-dir",
        default=None,
        help="Directory holding cached heavy/b2m MSAs and optional v_genes/ germline MSAs.",
    )
    parser.add_argument(
        "--use-msa-server",
        action="store_true",
        help=(
            "Omit `msa:` on non-peptide Boltz-2 chains lacking cached MSAs and pass "
            "`--use_msa_server` to `boltz predict` (keeps `msa: empty` for peptide chain C)."
        ),
    )
    parser.add_argument(
        "--targets-dir",
        default=None,
        help="Local cache directory containing curated target conformer .cif files.",
    )
    parser.add_argument(
        "--boltz-cache",
        default=None,
        help="Boltz-2 weights cache directory (defaults to $BOLTZ_CACHE or ~/.boltz).",
    )
    parser.add_argument(
        "--protenix-root",
        default=None,
        help="Protenix weights root directory (defaults to $PROTENIX_ROOT_DIR).",
    )
    parser.add_argument(
        "--protenix-model",
        default="protenix_base_default_v1.0.0",
        help="Protenix checkpoint name.",
    )
    parser.add_argument("--seed", type=int, default=101, help="Random seed for inference.")
    parser.add_argument(
        "--diffusion-samples",
        type=int,
        default=1,
        help="Diffusion samples per job.",
    )
    parser.add_argument("--recycling-steps", type=int, default=3, help="Boltz-2 recycling steps.")
    parser.add_argument("--sampling-steps", type=int, default=200, help="Boltz-2 sampling steps.")
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Zero-based shard index for multi-GPU execution.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards for multi-GPU execution.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions/commands without launching GPU binaries.",
    )
    parser.add_argument(
        "--evaluated-csv",
        default=None,
        help="Optional override path for evaluated_candidates.csv.",
    )
    parser.add_argument(
        "--all-conformer-csv",
        default=None,
        help="Optional override path for all_conformer_scores.csv.",
    )
    parser.add_argument(
        "--max-per-scaffold",
        type=int,
        default=8,
        help="Soft diversity cap per scaffold_id during portfolio selection.",
    )
    parser.add_argument(
        "--max-per-v-pair",
        type=int,
        default=12,
        help="Soft diversity cap per (V_alpha, V_beta) pair during portfolio selection.",
    )
    parser.add_argument(
        "--submission-out",
        default="submissions/pross-tfold.csv",
        help="Output path for the validated competition submission CSV.",
    )
    parser.add_argument(
        "--write-msa-plan",
        action="store_true",
        help="Also emit v_gene_msa_cache_plan.json during --mode prepare.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_design_manifest(args.manifest)
    out_dir = Path(args.out_dir)
    eval_csv = (
        Path(args.evaluated_csv) if args.evaluated_csv else out_dir / "evaluated_candidates.csv"
    )
    all_conf_csv = (
        Path(args.all_conformer_csv)
        if args.all_conformer_csv
        else out_dir / "all_conformer_scores.csv"
    )
    plan_path = out_dir / "cofold_jobs.json"

    if args.mode == "prepare":
        candidates = read_records_csv(args.candidates_csv, DesignedCandidateRecord)
        if args.targets:
            wanted = set(args.targets)
            candidates = [c for c in candidates if c.target_id in wanted]
        jobs = prepare_cofold_jobs(
            candidates,
            manifest,
            out_dir,
            engines=args.engines,
            include_decoys=not args.no_decoys,
            groove_only=args.groove_only,
            msa_dir=args.msa_dir,
            targets_dir=args.targets_dir,
            template_matrix=args.template_matrix,
            template_top_k=args.template_top_k,
            max_candidates_per_target=args.max_candidates_per_target,
            use_msa_server=args.use_msa_server,
        )
        if args.write_msa_plan:
            trav = sorted({c.V_alpha for c in candidates})
            trbv = sorted({c.V_beta for c in candidates})
            plan = build_v_gene_msa_cache_plan(
                trav, trbv, manifest=manifest, cache_dir=args.msa_dir or "msas"
            )
            (out_dir / "v_gene_msa_cache_plan.json").write_text(
                json.dumps(plan, indent=2), encoding="utf-8"
            )
        print(
            json.dumps(
                {
                    "mode": "prepare",
                    "n_candidates": len(candidates),
                    "n_jobs": len(jobs),
                    "engines": list(args.engines),
                    "plan_path": str(plan_path),
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "run-local":
        if not plan_path.is_file():
            candidates = read_records_csv(args.candidates_csv, DesignedCandidateRecord)
            if args.targets:
                wanted = set(args.targets)
                candidates = [c for c in candidates if c.target_id in wanted]
            jobs = prepare_cofold_jobs(
                candidates,
                manifest,
                out_dir,
                engines=args.engines,
                include_decoys=not args.no_decoys,
                groove_only=args.groove_only,
                msa_dir=args.msa_dir,
                targets_dir=args.targets_dir,
                template_matrix=args.template_matrix,
                template_top_k=args.template_top_k,
                max_candidates_per_target=args.max_candidates_per_target,
                use_msa_server=args.use_msa_server,
            )
        else:
            jobs = [j for j in _load_jobs(plan_path) if j.engine in set(args.engines)]

        if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
            raise ValueError(
                f"Invalid shard arguments: shard_index={args.shard_index}, "
                f"num_shards={args.num_shards}"
            )
        shard_jobs = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard_index]

        summaries = [
            _run_job_local(
                job,
                out_dir,
                cache_dir=args.boltz_cache,
                protenix_root=args.protenix_root,
                protenix_model=args.protenix_model,
                seed=args.seed,
                diffusion_samples=args.diffusion_samples,
                recycling_steps=args.recycling_steps,
                sampling_steps=args.sampling_steps,
                use_msa_server=args.use_msa_server,
                dry_run=args.dry_run,
            )
            for job in shard_jobs
        ]
        print(
            json.dumps(
                {
                    "mode": "run-local",
                    "shard": f"{args.shard_index}/{args.num_shards}",
                    "n_shard_jobs": len(shard_jobs),
                    "completed": sum(1 for s in summaries if s["status"] == "completed"),
                    "skipped_cached": sum(
                        1 for s in summaries if s["status"] == "skipped_cached"
                    ),
                    "dry_run": args.dry_run,
                },
                indent=2,
            )
        )
        return 0

    if args.mode == "score":
        candidates = read_records_csv(args.candidates_csv, DesignedCandidateRecord)
        if args.targets:
            wanted = set(args.targets)
            candidates = [c for c in candidates if c.target_id in wanted]
        jobs = _load_jobs(plan_path)
        evaluated, all_conf_rows = score_completed_jobs(
            jobs,
            candidates,
            out_dir / "results",
            manifest,
            targets_dir=args.targets_dir,
        )
        write_records_csv(evaluated, eval_csv, EVALUATED_CANDIDATE_COLUMNS)
        if all_conf_rows:
            write_records_csv(all_conf_rows, all_conf_csv, ALL_CONFORMER_SCORE_COLUMNS)
        print(
            json.dumps(
                {
                    "mode": "score",
                    "n_evaluated": len(evaluated),
                    "n_conformer_scores": len(all_conf_rows),
                    "evaluated_csv": str(eval_csv),
                },
                indent=2,
            )
        )
        return 0

    # mode == "rank-export"
    records = read_records_csv(eval_csv, EvaluatedCandidateRecord, EVALUATED_CANDIDATE_COLUMNS)
    if args.targets:
        wanted = set(args.targets)
        records = [r for r in records if r.target_id in wanted]
    ranked = select_ranked_portfolio(
        records,
        manifest,
        max_per_scaffold=args.max_per_scaffold,
        max_per_v_pair=args.max_per_v_pair,
    )
    sub_path, report = export_validated_submission(
        ranked,
        manifest,
        args.submission_out,
        evaluated_csv_path=eval_csv,
    )
    print(report.format_text())
    print(f"Submission written to: {sub_path}")
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
