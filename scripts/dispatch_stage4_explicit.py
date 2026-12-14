"""Deployed Modal FunctionCall dispatcher for Stage 4 explicit GCMC + 5 ns NPT MD.

Supports canary-first spawning, bounded non-polling waits via FunctionCall.get(),
and final summary assembly without holding open a >10-minute client stream.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "matchmakers-openmm-relax"
FUNC_NAME = "relax_explicit_gcmc_5ns"


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def spawn_jobs(
    manifest_path: Path,
    spawn_path: Path,
    *,
    canary_only: bool = False,
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = _load_json(manifest_path, [])
    if not manifest:
        raise FileNotFoundError(f"Empty or missing Stage 4 manifest: {manifest_path}")

    existing: list[dict[str, Any]] = _load_json(spawn_path, [])
    spawned_ids = {row["medoid_id"] for row in existing}

    fn = modal.Function.from_name(APP_NAME, FUNC_NAME)
    newly_spawned: list[dict[str, Any]] = []
    for job in manifest:
        mid = job["medoid_id"]
        if mid in spawned_ids:
            continue
        is_canary = job.get("tool") == "crystal_dry_ctrl" or "crystal_dry_ctrl" in mid
        if canary_only and not is_canary:
            continue
        if (not canary_only) and is_canary:
            continue
        fc = fn.spawn(job)
        rec = {
            "medoid_id": mid,
            "tool": job["tool"],
            "medoid_tag": job.get("medoid_tag", ""),
            "fc_id": fc.object_id,
        }
        existing.append(rec)
        newly_spawned.append(rec)
        spawned_ids.add(mid)
        print(f"[Stage 4 Dispatch] Spawned {mid} -> {fc.object_id}", flush=True)

    _save_json(spawn_path, existing)
    print(
        f"[Stage 4 Dispatch] Newly spawned: {len(newly_spawned)} | Total tracked: {len(existing)}"
    )
    return existing


def wait_for_spawns(
    spawn_path: Path,
    cache_path: Path,
    *,
    timeout_sec: float = 450.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spawns: list[dict[str, Any]] = _load_json(spawn_path, [])
    cache: dict[str, Any] = _load_json(cache_path, {})
    deadline = time.monotonic() + float(timeout_sec)

    # First pass: collect anything already completed without waiting
    pending: list[dict[str, Any]] = []
    for rec in spawns:
        mid = rec["medoid_id"]
        if mid in cache:
            continue
        fc = modal.FunctionCall.from_id(rec["fc_id"])
        try:
            cache[mid] = fc.get(timeout=0.5)
            _save_json(cache_path, cache)
            s = cache[mid]
            print(
                f"[Stage 4 Wait] Completed {mid}: wall={s.get('modal_wall_sec')}s "
                f"cost=${s.get('estimated_cost_usd')} "
                f"clashes_post={s.get('post_md_clashes_2p0')}",
                flush=True,
            )
        except (TimeoutError, modal.exception.TimeoutError):
            pending.append(rec)

    # Second pass: block sequentially up to remaining budget on pending calls
    while pending and time.monotonic() < deadline:
        next_rec = pending.pop(0)
        mid = next_rec["medoid_id"]
        fc = modal.FunctionCall.from_id(next_rec["fc_id"])
        rem = max(1.0, deadline - time.monotonic())
        try:
            cache[mid] = fc.get(timeout=rem)
            _save_json(cache_path, cache)
            s = cache[mid]
            print(
                f"[Stage 4 Wait] Completed {mid}: wall={s.get('modal_wall_sec')}s "
                f"cost=${s.get('estimated_cost_usd')} "
                f"clashes_post={s.get('post_md_clashes_2p0')}",
                flush=True,
            )
        except (TimeoutError, modal.exception.TimeoutError):
            pending.append(next_rec)
            break

        # Sweep any other pending jobs that finished while waiting
        still_pending: list[dict[str, Any]] = []
        for rem_rec in pending:
            rmid = rem_rec["medoid_id"]
            rfc = modal.FunctionCall.from_id(rem_rec["fc_id"])
            try:
                cache[rmid] = rfc.get(timeout=0.5)
                _save_json(cache_path, cache)
                rs = cache[rmid]
                print(
                    f"[Stage 4 Wait] Completed {rmid}: wall={rs.get('modal_wall_sec')}s "
                    f"cost=${rs.get('estimated_cost_usd')} "
                    f"clashes_post={rs.get('post_md_clashes_2p0')}",
                    flush=True,
                )
            except (TimeoutError, modal.exception.TimeoutError):
                still_pending.append(rem_rec)
        pending = still_pending

    status = {
        "total_spawned": len(spawns),
        "completed": len(cache),
        "pending": [r["medoid_id"] for r in pending],
    }
    print(f"[Stage 4 Wait] Status: {json.dumps(status)}", flush=True)
    return cache, pending


def collect_summaries(
    manifest_path: Path,
    spawn_path: Path,
    cache_path: Path,
    out_summary_path: Path,
    *,
    target_id: str = "9X7U",
) -> None:
    manifest: list[dict[str, Any]] = _load_json(manifest_path, [])
    cache, pending = wait_for_spawns(spawn_path, cache_path, timeout_sec=5.0)
    if pending:
        raise RuntimeError(f"Cannot collect; still pending: {[p['medoid_id'] for p in pending]}")

    ordered_summaries: list[dict[str, Any]] = []
    for job in manifest:
        mid = job["medoid_id"]
        if mid not in cache:
            raise KeyError(f"Missing summary for medoid {mid} in cache {cache_path}")
        ordered_summaries.append(cache[mid])

    total_cost = sum(float(s["estimated_cost_usd"]) for s in ordered_summaries)
    sum_gpu_sec = sum(float(s["modal_wall_sec"]) for s in ordered_summaries)
    max_wall = max((float(s["modal_wall_sec"]) for s in ordered_summaries), default=0.0)
    payload = {
        "stage": "stage4_explicit_gcmc_5ns",
        "target_id": target_id,
        "n_medoids": len(ordered_summaries),
        "max_worker_sec": round(max_wall, 2),
        "sum_gpu_sec": round(sum_gpu_sec, 2),
        "estimated_cost_usd": round(total_cost, 4),
        "summaries": ordered_summaries,
    }
    _save_json(out_summary_path, payload)
    print(
        f"[Stage 4 Collect] Wrote {len(ordered_summaries)} summaries to {out_summary_path} | "
        f"max_wall={max_wall:.1f}s | total_cost=${total_cost:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch & collect deployed Stage 4 GCMC+MD jobs")
    parser.add_argument("--run-name", default="20261213-pMHC-ensemble-smoke-test")
    parser.add_argument("--target-id", default="9X7U")
    parser.add_argument("--spawn-canary", action="store_true")
    parser.add_argument("--spawn-remaining", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--timeout-sec", type=float, default=450.0)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()

    metrics_dir = Path("results") / args.run_name / "metrics"
    manifest_path = metrics_dir / "stage4_medoid_manifest.json"
    spawn_path = metrics_dir / "stage4_spawn_ids.json"
    cache_path = metrics_dir / "stage4_completed_cache.json"
    summary_path = metrics_dir / "stage4_explicit_summaries.json"

    if args.spawn_canary:
        spawn_jobs(manifest_path, spawn_path, canary_only=True)
    if args.spawn_remaining:
        spawn_jobs(manifest_path, spawn_path, canary_only=False)
    if args.wait:
        wait_for_spawns(spawn_path, cache_path, timeout_sec=args.timeout_sec)
    if args.collect:
        collect_summaries(
            manifest_path, spawn_path, cache_path, summary_path, target_id=args.target_id
        )


if __name__ == "__main__":
    main()
