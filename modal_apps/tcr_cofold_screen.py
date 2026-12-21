"""Thin Modal L40S wrapper for TCR-pMHC co-folding screens using Boltz-2 and Protenix.

Reuses the persistent `matchmakers-weights` (`/weights/boltz`, `/weights/protenix`) and
`matchmakers-runs` (`/runs`) volumes from `modal_apps/common.py`. Includes an explicit
`--max-candidates-per-target` guardrail (defaulting to the manifest smoke-test limit of 30)
and a hard `$17.0` estimated GPU-cost cap so Modal runs never overrun budget.

Run from repository root:
    modal run modal_apps/tcr_cofold_screen.py \
      --candidates-csv experiments/tcr_design/designed_candidates.csv \
      --run-name 20261220-tcr-cofold-smoke \
      --max-candidates-per-target 30
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from matchmakers_tcr.pipelines.cofold_screen import (
    ENGINE_BOLTZ_CONFIGS,
    build_boltz2_cli_command,
    build_protenix_cli_command,
    prepare_cofold_jobs,
)
from matchmakers_tcr.pipelines.schemas import (
    DesignedCandidateRecord,
    load_design_manifest,
    read_records_csv,
)
from modal_apps.common import (
    GPU_FOLD,
    RUNS_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    get_runs_volume,
    get_weights_volume,
    standard_volumes,
    with_matchmakers_context,
)
from modal_apps.pmhc_targets import MODAL_GPU_RATE_PER_SEC

app = modal.App("matchmakers-tcr-cofold-screen")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

BOLTZ_CACHE_DIR = f"{WEIGHTS_MOUNT_PATH}/boltz"
PROTENIX_ROOT = f"{WEIGHTS_MOUNT_PATH}/protenix"
DEFAULT_PROTENIX_MODEL = "protenix_base_default_v1.0.0"
DEFAULT_BUDGET_USD = 17.0

# Conservative per-job wall-clock estimates on L40S (seconds) for pre-flight budget checks.
ESTIMATED_SEC_PER_JOB: dict[str, float] = {
    "boltz2_xray": 45.0,
    "boltz2_md": 45.0,
    "protenix": 60.0,
}

boltz2_image = with_matchmakers_context(
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "PATH": (
                "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            ),
        }
    )
    .apt_install("git", "wget", "curl", "build-essential")
    .pip_install("boltz[cuda]", "gemmi", "biopython", "pyyaml")
)

protenix_image = with_matchmakers_context(
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "PATH": (
                "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            ),
            "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",
        }
    )
    .apt_install("git", "wget", "curl", "build-essential", "clang", "ninja-build")
    .pip_install("protenix", "gemmi", index_url="https://pypi.org/simple")
)


def estimate_batch_cost_usd(
    job_counts_by_engine: dict[str, int],
    *,
    gpu_tier: str = GPU_FOLD,
) -> float:
    """Estimate total Modal GPU cost (USD) before dispatching co-folding jobs."""
    rate = MODAL_GPU_RATE_PER_SEC[gpu_tier]
    total_sec = sum(
        count * ESTIMATED_SEC_PER_JOB.get(engine, 60.0)
        for engine, count in job_counts_by_engine.items()
    )
    return round(total_sec * rate, 4)


@app.function(
    image=boltz2_image,
    gpu=GPU_FOLD,
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_boltz2_cofold_batch(
    run_name: str,
    engine: str,
    job_payloads: list[dict[str, Any]],
    *,
    seed: int = 101,
    diffusion_samples: int = 1,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    use_msa_server: bool = False,
) -> dict[str, Any]:
    """Run a batch of Boltz-2 TCR-pMHC co-folding jobs on L40S using cached weights."""
    if engine not in ENGINE_BOLTZ_CONFIGS:
        raise ValueError(f"Unsupported Boltz-2 engine: {engine!r}")
    t0 = time.perf_counter()
    Path(BOLTZ_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    weights_precached = (Path(BOLTZ_CACHE_DIR) / "boltz2_conf.ckpt").exists()

    work_root = Path(f"/tmp/boltz2_cofold_{engine}")
    shutil.rmtree(work_root, ignore_errors=True)
    yaml_dir = work_root / "yamls"
    yaml_dir.mkdir(parents=True, exist_ok=True)

    run_root = Path(RUNS_MOUNT_PATH) / run_name / "results" / engine
    pending: list[str] = []
    for item in job_payloads:
        job_id = str(item["job_id"])
        dest_dir = run_root / job_id
        if dest_dir.is_dir() and any(dest_dir.glob("*_model_*.cif")):
            continue
        (yaml_dir / f"{job_id}.yaml").write_text(str(item["yaml_text"]), encoding="utf-8")
        pending.append(job_id)

    if pending:
        out_tmp = work_root / "out"
        out_tmp.mkdir(parents=True, exist_ok=True)
        cmd = build_boltz2_cli_command(
            yaml_dir,
            out_tmp,
            BOLTZ_CACHE_DIR,
            engine=engine,
            diffusion_samples=diffusion_samples,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            seed=seed,
            use_msa_server=use_msa_server,
        )
        env = os.environ.copy()
        env["BOLTZ_CACHE"] = BOLTZ_CACHE_DIR
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Boltz-2 batch {engine} failed (rc={proc.returncode}): {proc.stderr[-2000:]}"
            )
        for job_id in pending:
            pred_dirs = list(out_tmp.glob(f"boltz_results_*/predictions/{job_id}"))
            if not pred_dirs:
                continue
            dest_dir = run_root / job_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            for art in pred_dirs[0].iterdir():
                if art.is_file():
                    shutil.copy2(art, dest_dir / art.name)
        weights_vol.commit()
        runs_vol.commit()

    elapsed = round(time.perf_counter() - t0, 2)
    cost = round(elapsed * MODAL_GPU_RATE_PER_SEC[GPU_FOLD], 4)
    return {
        "engine": engine,
        "gpu_tier": GPU_FOLD,
        "weights_precached": weights_precached,
        "n_requested": len(job_payloads),
        "n_executed": len(pending),
        "n_skipped_cached": len(job_payloads) - len(pending),
        "elapsed_sec": elapsed,
        "estimated_cost_usd": cost,
    }


@app.function(
    image=protenix_image,
    gpu=GPU_FOLD,
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_protenix_cofold_batch(
    run_name: str,
    job_payloads: list[dict[str, Any]],
    *,
    model_name: str = DEFAULT_PROTENIX_MODEL,
    seed: int = 101,
    n_sample: int = 1,
) -> dict[str, Any]:
    """Run a batch of Protenix TCR-pMHC co-folding jobs on L40S using cached weights."""
    t0 = time.perf_counter()
    Path(PROTENIX_ROOT).mkdir(parents=True, exist_ok=True)
    weights_precached = (Path(PROTENIX_ROOT) / "checkpoint" / f"{model_name}.pt").exists()

    work_root = Path("/tmp/protenix_cofold")
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    run_root = Path(RUNS_MOUNT_PATH) / run_name / "results" / "protenix"
    pending_jobs: list[dict[str, Any]] = []
    for item in job_payloads:
        job_id = str(item["job_id"])
        dest_dir = run_root / job_id
        if dest_dir.is_dir() and any(dest_dir.glob("*sample_0.cif")):
            continue
        pending_jobs.append(item["job_json"])

    if pending_jobs:
        input_json = work_root / "inputs.json"
        input_json.write_text(json.dumps(pending_jobs, indent=2), encoding="utf-8")
        out_tmp = work_root / "out"
        out_tmp.mkdir(parents=True, exist_ok=True)
        cmd = build_protenix_cli_command(
            input_json,
            out_tmp,
            model_name=model_name,
            seeds=(seed,),
            n_sample=n_sample,
            use_msa=True,
        )
        env = os.environ.copy()
        env["PROTENIX_ROOT_DIR"] = PROTENIX_ROOT
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Protenix batch failed (rc={proc.returncode}): {proc.stderr[-2000:]}"
            )
        for job_obj in pending_jobs:
            job_id = str(job_obj["name"])
            pred_dir = out_tmp / job_id / f"seed_{seed}" / "predictions"
            if not pred_dir.is_dir():
                continue
            dest_dir = run_root / job_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            for art in pred_dir.iterdir():
                if art.is_file():
                    shutil.copy2(art, dest_dir / art.name)
        weights_vol.commit()
        runs_vol.commit()

    elapsed = round(time.perf_counter() - t0, 2)
    cost = round(elapsed * MODAL_GPU_RATE_PER_SEC[GPU_FOLD], 4)
    return {
        "engine": "protenix",
        "gpu_tier": GPU_FOLD,
        "weights_precached": weights_precached,
        "n_requested": len(job_payloads),
        "n_executed": len(pending_jobs),
        "n_skipped_cached": len(job_payloads) - len(pending_jobs),
        "elapsed_sec": elapsed,
        "estimated_cost_usd": cost,
    }


@app.local_entrypoint()
def main(
    candidates_csv: str = "experiments/tcr_design/designed_candidates.csv",
    run_name: str = "20261220-tcr-cofold-smoke",
    manifest_path: str = "configs/tcr_design_manifest.json",
    engines: str = "boltz2_xray,boltz2_md",
    max_candidates_per_target: int = -1,
    include_decoys: bool = False,
    groove_only: bool = False,
    msa_dir: str = "",
    use_msa_server: bool = True,
    budget_usd: float = DEFAULT_BUDGET_USD,
    allow_over_budget: bool = False,
    dry_run: bool = False,
) -> None:
    """Prepare jobs locally, enforce smoke-test + USD budget guardrails, and launch on L40S."""
    manifest = load_design_manifest(manifest_path)
    default_cap = manifest.budget_guardrails.modal_smoke_max_candidates_per_target
    cap = default_cap if max_candidates_per_target <= 0 else max_candidates_per_target
    effective_msa_dir = msa_dir.strip() or None
    effective_use_msa_server = use_msa_server

    candidates = read_records_csv(candidates_csv, DesignedCandidateRecord)
    engine_list = [e.strip() for e in engines.split(",") if e.strip()]
    local_stage = Path(manifest.local_cache_dir) / "modal_cofold_staging" / run_name
    jobs = prepare_cofold_jobs(
        candidates,
        manifest,
        local_stage,
        engines=engine_list,
        include_decoys=include_decoys,
        groove_only=groove_only,
        msa_dir=effective_msa_dir,
        use_msa_server=effective_use_msa_server,
        max_candidates_per_target=cap,
    )

    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.engine] = counts.get(j.engine, 0) + 1
    est_cost = estimate_batch_cost_usd(counts, gpu_tier=GPU_FOLD)
    plan_summary = {
        "run_name": run_name,
        "max_candidates_per_target": cap,
        "msa_dir": effective_msa_dir,
        "use_msa_server": effective_use_msa_server,
        "job_counts": counts,
        "estimated_cost_usd": est_cost,
        "budget_usd": budget_usd,
        "dry_run": dry_run,
    }
    print(json.dumps(plan_summary, indent=2))

    if est_cost > budget_usd and not allow_over_budget:
        raise RuntimeError(
            f"Estimated cost ${est_cost:.2f} exceeds budget guardrail ${budget_usd:.2f}. "
            "Reduce --max-candidates-per-target / engines or pass --allow-over-budget=true."
        )
    if dry_run:
        return

    results: list[dict[str, Any]] = []
    for eng in engine_list:
        eng_jobs = [j for j in jobs if j.engine == eng]
        if not eng_jobs:
            continue
        if eng in ENGINE_BOLTZ_CONFIGS:
            payloads = [
                {"job_id": j.job_id, "yaml_text": Path(j.input_path).read_text(encoding="utf-8")}
                for j in eng_jobs
            ]
            results.append(
                run_boltz2_cofold_batch.remote(
                    run_name,
                    eng,
                    payloads,
                    use_msa_server=effective_use_msa_server,
                )
            )
        else:
            payloads = [
                {
                    "job_id": j.job_id,
                    "job_json": json.loads(Path(j.input_path).read_text(encoding="utf-8"))[0],
                }
                for j in eng_jobs
            ]
            results.append(run_protenix_cofold_batch.remote(run_name, payloads))

    total_actual = round(sum(r["estimated_cost_usd"] for r in results), 4)
    print(
        json.dumps(
            {"actual_estimated_cost_usd": total_actual, "batches": results},
            indent=2,
        )
    )
