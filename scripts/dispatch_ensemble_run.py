"""Deployed Modal FunctionCall dispatcher for multi-target Stage 1 + Stage 2 pMHC ensembles.

Dispatches 4 structure predictors in parallel across deployed Modal apps:
  - `boltz2_xray` (`matchmakers-ensemble-boltz2`: x-ray diffraction, step_scale=1.5)
  - `boltz2_md`   (`matchmakers-ensemble-boltz2`: md conditioning, step_scale=1.2)
  - `protenix`    (`matchmakers-ensemble-protenix`: full + subsampled-512 MSAs)
  - `esmfold2`    (`matchmakers-ensemble-esmfold2`: biohub/ESMFold2.1 on L4)
and follows up with standardized Stage 2 OpenMM implicit-solvent minimization
(`matchmakers-openmm-relax:minimize_implicit_batch`).

Example:
    python3 scripts/dispatch_ensemble_run.py --stage1-spawn --stage1-wait --timeout-sec 480
    python3 scripts/dispatch_ensemble_run.py --stage1-collect
    python3 scripts/dispatch_ensemble_run.py --stage2-spawn --stage2-wait --timeout-sec 480
    python3 scripts/dispatch_ensemble_run.py --stage2-collect
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modal_apps.pmhc_targets import select_targets  # noqa: E402

LOCAL_MSA_DIR = Path("results/20261212-pMHC-prediction-tests/msas")
EMPIRICAL_SRC_DIR = Path("results/20261213-pMHC-ensemble-smoke-test/empirical_pdbs")
TOOLS_4 = ("boltz2_xray", "boltz2_md", "protenix", "esmfold2")


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _upload_to_volume(local_path: Path, remote_path: str) -> None:
    subprocess.run(
        ["modal", "volume", "put", "-f", "matchmakers-runs", str(local_path), remote_path],
        check=True,
    )


def stage_empirical_pdbs(targets: list[dict[str, Any]], run_name: str) -> None:
    """Copy empirical CIFs for control targets into the run directory and sync to Modal."""
    emp_dir = Path("results") / run_name / "empirical_pdbs"
    emp_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for t in targets:
        pdb_id = t.get("pdb_id")
        if not pdb_id:
            continue
        src = EMPIRICAL_SRC_DIR / f"{pdb_id}.cif"
        if not src.is_file():
            raise FileNotFoundError(f"Missing empirical CIF for control {pdb_id}: {src}")
        dst = emp_dir / f"{pdb_id}.cif"
        shutil.copy2(src, dst)
        copied.append(pdb_id)
    if copied:
        _upload_to_volume(emp_dir, f"{run_name}/")
        print(f"[Setup] Staged & uploaded empirical CIFs: {copied}", flush=True)


def _chunk_list(items: list[Any], n_chunks: int) -> list[list[Any]]:
    k = max(1, min(n_chunks, len(items)))
    out: list[list[Any]] = [[] for _ in range(k)]
    for idx, val in enumerate(items):
        out[idx % k].append(val)
    return [c for c in out if c]


def spawn_stage1(
    targets: list[dict[str, Any]],
    run_name: str,
    spawn_path: Path,
    *,
    tools: tuple[str, ...] = TOOLS_4,
    n_seeds: int = 10,
    n_samples: int = 2,
) -> list[dict[str, Any]]:
    """Spawn sharded Stage 1 workers across the selected predictors."""
    stage_empirical_pdbs(targets, run_name)
    active_tools = set(tools)
    invalid = active_tools - set(TOOLS_4)
    if invalid:
        raise ValueError(f"Unknown tool(s): {sorted(invalid)}. Valid: {TOOLS_4}")

    msa_files = {
        fn: (LOCAL_MSA_DIR / fn).read_text(encoding="utf-8")
        for fn in ["heavy_unpaired.a3m", "heavy_paired.a3m", "b2m_unpaired.a3m", "b2m_paired.a3m"]
    }

    existing: list[dict[str, Any]] = _load_json(spawn_path, [])
    existing_ids = {r["shard_id"] for r in existing}

    fn_boltz = (
        modal.Function.from_name("matchmakers-ensemble-boltz2", "run_boltz2_ensemble")
        if active_tools & {"boltz2_xray", "boltz2_md"}
        else None
    )
    fn_prot = (
        modal.Function.from_name("matchmakers-ensemble-protenix", "run_protenix_ensemble")
        if "protenix" in active_tools
        else None
    )
    fn_esm = (
        modal.Function.from_name("matchmakers-ensemble-esmfold2", "run_esmfold2_ensemble")
        if "esmfold2" in active_tools
        else None
    )

    xray_seeds = list(range(101, 101 + n_seeds))
    md_seeds = list(range(201, 201 + n_seeds))
    n_full = n_seeds // 2
    prot_full_seeds = list(range(101, 101 + n_full))
    prot_sub_seeds = list(range(101 + n_full, 101 + n_seeds))
    esm_seeds = list(range(n_seeds))

    shard_specs: list[tuple[str, str, Any]] = []
    n_boltz_workers = 1 if len(targets) == 1 else 2
    n_prot_sub_workers = 1 if len(targets) == 1 else 2
    n_esm_workers = 1 if len(targets) == 1 else 3

    if "boltz2_xray" in active_tools:
        assert fn_boltz is not None
        for w_i, sc in enumerate(_chunk_list(xray_seeds, n_boltz_workers)):
            shard_specs.append(
                (
                    f"boltz2_xray_w{w_i}",
                    "boltz2_xray",
                    lambda sc=sc: fn_boltz.spawn(
                        targets,
                        msa_files,
                        run_name,
                        sc,
                        [],
                        n_samples,
                        3,
                        200,
                        ["boltz2_xray"],
                        False,
                    ),
                )
            )
    if "boltz2_md" in active_tools:
        assert fn_boltz is not None
        for w_i, sc in enumerate(_chunk_list(md_seeds, n_boltz_workers)):
            shard_specs.append(
                (
                    f"boltz2_md_w{w_i}",
                    "boltz2_md",
                    lambda sc=sc: fn_boltz.spawn(
                        targets,
                        msa_files,
                        run_name,
                        [],
                        sc,
                        n_samples,
                        3,
                        200,
                        ["boltz2_md"],
                        False,
                    ),
                )
            )

    if "protenix" in active_tools:
        assert fn_prot is not None
        shard_specs.append(
            (
                "protenix_full_w0",
                "protenix",
                lambda: fn_prot.spawn(
                    targets,
                    msa_files,
                    run_name,
                    "protenix_base_default_v1.0.0",
                    prot_full_seeds,
                    [],
                    n_samples,
                    False,
                ),
            )
        )
        for w_i, sc in enumerate(_chunk_list(prot_sub_seeds, n_prot_sub_workers)):
            shard_specs.append(
                (
                    f"protenix_sub_w{w_i}",
                    "protenix",
                    lambda sc=sc: fn_prot.spawn(
                        targets,
                        msa_files,
                        run_name,
                        "protenix_base_default_v1.0.0",
                        [],
                        sc,
                        n_samples,
                        False,
                    ),
                )
            )

    if "esmfold2" in active_tools:
        assert fn_esm is not None
        for w_i, sc in enumerate(_chunk_list(esm_seeds, n_esm_workers)):
            shard_specs.append(
                (
                    f"esmfold2_w{w_i}",
                    "esmfold2",
                    lambda sc=sc: fn_esm.spawn(
                        targets,
                        run_name,
                        sc,
                        20,
                        200,
                        n_samples,
                        False,
                    ),
                )
            )

    newly = 0
    for shard_id, tool, launcher in shard_specs:
        if shard_id in existing_ids:
            continue
        fc = launcher()
        existing.append({"shard_id": shard_id, "tool": tool, "fc_id": fc.object_id})
        existing_ids.add(shard_id)
        newly += 1
        print(f"[Stage 1 Spawn] {shard_id:18s} ({tool}) -> {fc.object_id}", flush=True)

    _save_json(spawn_path, existing)
    print(f"[Stage 1 Spawn] Newly spawned: {newly} | Total tracked: {len(existing)}", flush=True)
    return existing


def wait_for_shards(
    spawn_path: Path,
    cache_path: Path,
    *,
    label: str,
    timeout_sec: float = 480.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Wait on spawned FunctionCalls without busy polling, caching completed results."""
    spawns: list[dict[str, Any]] = _load_json(spawn_path, [])
    cache: dict[str, Any] = _load_json(cache_path, {})
    deadline = time.monotonic() + float(timeout_sec)

    def _log_done(sid: str, res: dict[str, Any]) -> None:
        if "modes" in res:
            mode_k = next(iter(res["modes"]))
            m = res["modes"][mode_k]
            print(
                f"[{label}] Completed {sid}: wall={m.get('elapsed_sec')}s "
                f"cost=${m.get('estimated_cost_usd')}",
                flush=True,
            )
        else:
            print(
                f"[{label}] Completed {sid}: wall={res.get('elapsed_sec')}s "
                f"cost=${res.get('estimated_cost_usd')}",
                flush=True,
            )

    pending: list[dict[str, Any]] = []
    for rec in spawns:
        sid = rec["shard_id"]
        if sid in cache:
            continue
        fc = modal.FunctionCall.from_id(rec["fc_id"])
        try:
            cache[sid] = fc.get(timeout=0.5)
            _save_json(cache_path, cache)
            _log_done(sid, cache[sid])
        except (TimeoutError, modal.exception.TimeoutError):
            pending.append(rec)

    while pending and time.monotonic() < deadline:
        next_rec = pending.pop(0)
        sid = next_rec["shard_id"]
        fc = modal.FunctionCall.from_id(next_rec["fc_id"])
        rem = max(1.0, deadline - time.monotonic())
        try:
            cache[sid] = fc.get(timeout=rem)
            _save_json(cache_path, cache)
            _log_done(sid, cache[sid])
        except (TimeoutError, modal.exception.TimeoutError):
            pending.append(next_rec)
            break

        still: list[dict[str, Any]] = []
        for rem_rec in pending:
            rsid = rem_rec["shard_id"]
            rfc = modal.FunctionCall.from_id(rem_rec["fc_id"])
            try:
                cache[rsid] = rfc.get(timeout=0.5)
                _save_json(cache_path, cache)
                _log_done(rsid, cache[rsid])
            except (TimeoutError, modal.exception.TimeoutError):
                still.append(rem_rec)
        pending = still

    status = {
        "total_spawned": len(spawns),
        "completed": len(cache),
        "pending": [r["shard_id"] for r in pending],
    }
    print(f"[{label}] Status: {json.dumps(status)}", flush=True)
    return cache, pending


def collect_stage1(
    targets: list[dict[str, Any]],
    run_name: str,
    spawn_path: Path,
    cache_path: Path,
    jobs_out_path: Path,
    *,
    tools: tuple[str, ...] = TOOLS_4,
) -> None:
    """Merge Stage 1 metadata across workers, upload to Modal, and generate Stage 2 manifest."""
    spawns: list[dict[str, Any]] = _load_json(spawn_path, [])
    cache, pending = wait_for_shards(spawn_path, cache_path, label="Stage 1 Collect", timeout_sec=5)
    if pending:
        raise RuntimeError(f"Cannot collect Stage 1; pending: {[p['shard_id'] for p in pending]}")

    by_tool: dict[str, list[dict[str, Any]]] = {t: [] for t in tools}
    for rec in spawns:
        tool = rec["tool"]
        if tool not in by_tool:
            continue
        res = cache[rec["shard_id"]]
        if "modes" in res:
            by_tool[tool].append(res["modes"][tool])
        else:
            by_tool[tool].append(res)

    stage2_jobs: list[dict[str, Any]] = []
    stage1_cost_total = 0.0
    for tool in tools:
        chunks = by_tool[tool]
        if not chunks:
            raise RuntimeError(f"No shards found for tool {tool}")
        merged = dict(chunks[0])
        merged["n_workers"] = len(chunks)
        merged["elapsed_sec"] = round(sum(float(c["elapsed_sec"]) for c in chunks), 2)
        merged["max_worker_sec"] = round(max(float(c["elapsed_sec"]) for c in chunks), 2)
        merged["estimated_cost_usd"] = round(sum(float(c["estimated_cost_usd"]) for c in chunks), 4)
        stage1_cost_total += merged["estimated_cost_usd"]
        if "inference_sec" in chunks[0]:
            merged["inference_sec"] = round(sum(float(c["inference_sec"]) for c in chunks), 2)
        if "model_load_sec" in chunks[0]:
            merged["model_load_sec"] = round(max(float(c["model_load_sec"]) for c in chunks), 2)
        if "peak_vram_gb" in chunks[0]:
            merged["peak_vram_gb"] = round(max(float(c["peak_vram_gb"]) for c in chunks), 2)
        if "seeds" in chunks[0]:
            merged["seeds"] = sorted({int(s) for c in chunks for s in c["seeds"]})
        if "full_seeds" in chunks[0]:
            merged["full_seeds"] = sorted({int(s) for c in chunks for s in c["full_seeds"]})
        if "subsampled_seeds" in chunks[0]:
            merged["subsampled_seeds"] = sorted(
                {int(s) for c in chunks for s in c["subsampled_seeds"]}
            )

        merged_targets: dict[str, Any] = {}
        for t in targets:
            tid = t["id"]
            all_s = [s for c in chunks for s in c["targets"][tid]["samples"]]
            all_s.sort(key=lambda x: (int(x["seed"]), int(x["sample_idx"])))
            merged_targets[tid] = {
                "peptide": t["peptide"],
                "n_samples": len(all_s),
                "samples": all_s,
            }
            for s in all_s:
                sid = s["sample_id"]
                stage2_jobs.append(
                    {
                        "tool": tool,
                        "target_id": tid,
                        "sample_id": sid,
                        "raw_cif": f"/runs/{run_name}/raw/{tool}/{tid}/{s['file']}",
                        "min_cif": f"/runs/{run_name}/minimized_dry/{tool}/{tid}/{s['file']}",
                        "rebuild_ca_peptide": False,
                        "is_groove_only": False,
                    }
                )
        merged["targets"] = merged_targets

        meta_path = Path("results") / run_name / "raw" / tool / "metadata.json"
        _save_json(meta_path, merged)
        _upload_to_volume(meta_path, f"{run_name}/raw/{tool}/metadata.json")
        counts = {tid: merged_targets[tid]["n_samples"] for tid in merged_targets}
        print(
            f"[Stage 1 Collect] {tool:12s}: samples={counts} | "
            f"sum_gpu={merged['elapsed_sec']}s | max_wall={merged['max_worker_sec']}s | "
            f"cost=${merged['estimated_cost_usd']:.4f}",
            flush=True,
        )

    _save_json(jobs_out_path, stage2_jobs)
    print(
        f"[Stage 1 Collect] Total Stage 1 cost=${stage1_cost_total:.4f} | "
        f"Wrote {len(stage2_jobs)} Stage 2 OpenMM jobs to {jobs_out_path}",
        flush=True,
    )


def spawn_stage2(
    jobs_path: Path,
    spawn_path: Path,
    *,
    batch_size: int = 40,
) -> list[dict[str, Any]]:
    """Spawn deployed Stage 2 OpenMM implicit minimization workers on L4 GPUs."""
    jobs: list[dict[str, Any]] = _load_json(jobs_path, [])
    if not jobs:
        raise FileNotFoundError(f"Missing or empty Stage 2 manifest: {jobs_path}")
    existing: list[dict[str, Any]] = _load_json(spawn_path, [])
    existing_ids = {r["shard_id"] for r in existing}

    fn_min = modal.Function.from_name("matchmakers-openmm-relax", "minimize_implicit_batch")
    chunks = [jobs[i : i + batch_size] for i in range(0, len(jobs), batch_size)]
    newly = 0
    for idx, chunk in enumerate(chunks):
        sid = f"openmm_min_w{idx}"
        if sid in existing_ids:
            continue
        fc = fn_min.spawn(chunk)
        existing.append({"shard_id": sid, "tool": "openmm_implicit", "fc_id": fc.object_id})
        existing_ids.add(sid)
        newly += 1
        print(f"[Stage 2 Spawn] {sid:14s} ({len(chunk)} structures) -> {fc.object_id}", flush=True)

    _save_json(spawn_path, existing)
    print(f"[Stage 2 Spawn] Newly spawned: {newly} | Total tracked: {len(existing)}", flush=True)
    return existing


def collect_stage2(
    run_name: str,
    spawn_path: Path,
    cache_path: Path,
    out_qc_path: Path,
) -> None:
    """Collect Stage 2 OpenMM implicit minimization results and upload QC JSON."""
    spawns: list[dict[str, Any]] = _load_json(spawn_path, [])
    cache, pending = wait_for_shards(spawn_path, cache_path, label="Stage 2 Collect", timeout_sec=5)
    if pending:
        raise RuntimeError(f"Cannot collect Stage 2; pending: {[p['shard_id'] for p in pending]}")

    all_rows: list[dict[str, Any]] = []
    total_cost = 0.0
    max_wall = 0.0
    sum_wall = 0.0
    for rec in spawns:
        co = cache[rec["shard_id"]]
        all_rows.extend(co["results"])
        total_cost += float(co["estimated_cost_usd"])
        sum_wall += float(co["elapsed_sec"])
        max_wall = max(max_wall, float(co["elapsed_sec"]))

    payload = {
        "stage": "stage2_implicit_qc",
        "n_structures": len(all_rows),
        "n_workers": len(spawns),
        "max_worker_sec": round(max_wall, 2),
        "sum_gpu_sec": round(sum_wall, 2),
        "estimated_cost_usd": round(total_cost, 4),
        "rows": all_rows,
    }
    _save_json(out_qc_path, payload)
    _upload_to_volume(out_qc_path, f"{run_name}/metrics/stage2_implicit_qc.json")
    pre20 = sum(1 for r in all_rows if r.get("clashes_pre_2p0", 0) > 0)
    post20 = sum(1 for r in all_rows if r.get("clashes_post_2p0", 0) > 0)
    bad_ss = sum(1 for r in all_rows if r.get("disulfide_bonds", 0) < 3)
    print(
        f"[Stage 2 Collect] {len(all_rows)} structures | wall={max_wall:.1f}s | "
        f"sum_gpu={sum_wall:.1f}s | cost=${total_cost:.4f} | "
        f"clashes_pre2.0>0={pre20} | clashes_post2.0>0={post20} | bad_ss={bad_ss}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch Stage 1 + Stage 2 pMHC ensemble runs")
    parser.add_argument("--run-name", default="20261214-pMHC-ensemble-run")
    parser.add_argument("--target-ids", default="21EX,27EV,YLS,AID")
    parser.add_argument(
        "--tools",
        default=",".join(TOOLS_4),
        help="Comma-separated predictor subset (e.g. boltz2_xray,boltz2_md,protenix).",
    )
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument("--stage2-batch-size", type=int, default=40)
    parser.add_argument("--timeout-sec", type=float, default=480.0)
    parser.add_argument("--stage1-spawn", action="store_true")
    parser.add_argument("--stage1-wait", action="store_true")
    parser.add_argument("--stage1-collect", action="store_true")
    parser.add_argument("--stage2-spawn", action="store_true")
    parser.add_argument("--stage2-wait", action="store_true")
    parser.add_argument("--stage2-collect", action="store_true")
    args = parser.parse_args()

    targets = select_targets(args.target_ids.split(","))
    tools = tuple(t.strip() for t in args.tools.split(",") if t.strip())
    mdir = Path("results") / args.run_name / "metrics"
    s1_spawn = mdir / "stage1_spawn_ids.json"
    s1_cache = mdir / "stage1_completed_cache.json"
    s2_jobs = mdir / "stage2_implicit_jobs.json"
    s2_spawn = mdir / "stage2_spawn_ids.json"
    s2_cache = mdir / "stage2_completed_cache.json"
    s2_qc = mdir / "stage2_implicit_qc.json"

    if args.stage1_spawn:
        spawn_stage1(
            targets,
            args.run_name,
            s1_spawn,
            tools=tools,
            n_seeds=args.n_seeds,
            n_samples=args.n_samples,
        )
    if args.stage1_wait:
        wait_for_shards(s1_spawn, s1_cache, label="Stage 1 Wait", timeout_sec=args.timeout_sec)
    if args.stage1_collect:
        collect_stage1(targets, args.run_name, s1_spawn, s1_cache, s2_jobs, tools=tools)
    if args.stage2_spawn:
        spawn_stage2(s2_jobs, s2_spawn, batch_size=args.stage2_batch_size)
    if args.stage2_wait:
        wait_for_shards(s2_spawn, s2_cache, label="Stage 2 Wait", timeout_sec=args.timeout_sec)
    if args.stage2_collect:
        collect_stage2(args.run_name, s2_spawn, s2_cache, s2_qc)


if __name__ == "__main__":
    main()
