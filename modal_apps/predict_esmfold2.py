"""Modal workflow for pMHC (HLA-A*02:01 + B2M + peptide) structure prediction with ESMFold2.1.

Run from repository root:
    modal run modal_apps/predict_esmfold2.py
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from modal_apps.common import (
    GPU_HEAVY,
    RUNS_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    get_runs_volume,
    get_weights_volume,
    standard_volumes,
    with_matchmakers_context,
)
from modal_apps.pmhc_targets import (
    HLA_A0201_HEAVY,
    HUMAN_B2M,
    MODAL_GPU_RATE_PER_SEC,
    PMHC_TARGETS,
    RUN_NAME,
)

app = modal.App("matchmakers-esmfold2")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

esmfold2_image = with_matchmakers_context(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "curl", "build-essential")
    .pip_install("esm>=3.5.0")
)

HF_CACHE_DIR = f"{WEIGHTS_MOUNT_PATH}/hf_cache"
REMOTE_RUN_DIR = f"{RUNS_MOUNT_PATH}/{RUN_NAME}/esmfold2"
LOCAL_OUT_DIR = Path(f"results/{RUN_NAME}/predictions/esmfold2")
MODEL_ID = "biohub/ESMFold2.1"


@app.function(
    image=esmfold2_image,
    gpu=GPU_HEAVY,  # A100-80GB (7B weights + 5 diffusion samples with zero OOM risk)
    cpu=4.0,
    memory=32768,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_esmfold2(
    targets: list[dict[str, Any]],
    num_loops: int = 20,
    num_sampling_steps: int = 200,
    num_diffusion_samples: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Run biohub/ESMFold2.1 single-sequence folding on all 9 pMHC complexes."""
    t_total_start = time.perf_counter()
    os.environ["HF_HOME"] = HF_CACHE_DIR
    os.environ["HF_HUB_CACHE"] = f"{HF_CACHE_DIR}/hub"
    Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    out_dir = Path(REMOTE_RUN_DIR) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    cache_marker = Path(HF_CACHE_DIR) / "hub" / f"models--{MODEL_ID.replace('/', '--')}"
    weights_precached = cache_marker.exists()

    import torch
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        ProteinInput,
        StructurePredictionInput,
    )

    t_load_start = time.perf_counter()
    print(
        f"[ESMFold2.1] Loading {MODEL_ID} on {gpu_info} (precached={weights_precached})...",
        flush=True,
    )
    model = EsmFold2Model.from_pretrained(MODEL_ID, device="cuda").eval()
    try:
        model.set_kernel_backend("fused")
        kernel_backend = "fused"
    except Exception as exc:
        print(
            f"[ESMFold2.1] Fused backend unavailable ({exc}); falling back to default.", flush=True
        )
        kernel_backend = "default"
    t_load_elapsed = time.perf_counter() - t_load_start
    weights_vol.commit()

    builder = ESMFold2InputBuilder()
    results: dict[str, Any] = {}
    files_payload: dict[str, str] = {}
    per_target_timings: dict[str, float] = {}

    t_infer_start = time.perf_counter()
    for t in targets:
        tid = t["id"]
        pep = t["peptide"]
        t_one = time.perf_counter()
        spi = StructurePredictionInput(
            sequences=[
                ProteinInput(id="A", sequence=HLA_A0201_HEAVY),
                ProteinInput(id="B", sequence=HUMAN_B2M),
                ProteinInput(id="C", sequence=pep),
            ]
        )
        with torch.inference_mode():
            fold_out = builder.fold(
                model,
                spi,
                num_loops=num_loops,
                num_sampling_steps=num_sampling_steps,
                num_diffusion_samples=num_diffusion_samples,
                seed=seed,
                complex_id=tid,
            )
        samples = fold_out if isinstance(fold_out, list) else [fold_out]

        sample_records = []
        best_idx = 0
        best_rank = -1.0
        for idx, s in enumerate(samples):
            ptm = float(s.ptm) if s.ptm is not None else 0.0
            iptm = float(s.iptm) if s.iptm is not None else 0.0
            plddt_arr = s.plddt.float().cpu().numpy() if hasattr(s.plddt, "cpu") else s.plddt
            plddt_mean = float(plddt_arr.mean())
            rank_score = 0.8 * iptm + 0.2 * ptm
            sample_records.append(
                {
                    "sample_idx": idx,
                    "ranking_score": round(rank_score, 4),
                    "ptm": round(ptm, 4),
                    "iptm": round(iptm, 4),
                    "plddt_mean": round(plddt_mean, 4),
                }
            )
            if rank_score > best_rank:
                best_rank = rank_score
                best_idx = idx

        best = samples[best_idx]
        cif_str = best.complex.to_mmcif()
        (out_dir / f"{tid}.cif").write_text(cif_str, encoding="utf-8")
        files_payload[f"{tid}.cif"] = cif_str
        elapsed_one = time.perf_counter() - t_one
        per_target_timings[tid] = round(elapsed_one, 2)
        results[tid] = {
            "top_cif": f"{tid}.cif",
            "best_sample_idx": best_idx,
            "elapsed_sec": round(elapsed_one, 2),
            "top_confidence": sample_records[best_idx],
            "all_samples": sample_records,
        }
        print(
            f"[ESMFold2.1] {tid} ({pep}): {elapsed_one:.1f}s | "
            f"best={best_idx} rank={sample_records[best_idx]['ranking_score']:.3f} "
            f"ipTM={sample_records[best_idx]['iptm']:.3f} "
            f"pLDDT={sample_records[best_idx]['plddt_mean']:.3f}",
            flush=True,
        )

    t_infer_elapsed = time.perf_counter() - t_infer_start
    t_total = time.perf_counter() - t_total_start
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_HEAVY]

    meta = {
        "tool": "ESMFold2.1",
        "model_name": MODEL_ID,
        "training_cutoff": "2021-09-30",
        "includes_b2m": True,
        "uses_msa": False,
        "kernel_backend": kernel_backend,
        "num_loops": num_loops,
        "num_sampling_steps": num_sampling_steps,
        "num_diffusion_samples": num_diffusion_samples,
        "seed": seed,
        "gpu": gpu_info,
        "gpu_tier": GPU_HEAVY,
        "peak_vram_gb": peak_vram_gb,
        "gpu_rate_usd_per_sec": gpu_rate,
        "weights_precached": weights_precached,
        "model_load_and_download_sec": round(t_load_elapsed, 2),
        "inference_sec": round(t_infer_elapsed, 2),
        "total_gpu_container_sec": round(t_total, 2),
        "avg_inference_sec_per_target": round(t_infer_elapsed / len(targets), 2),
        "per_target_sec": per_target_timings,
        "estimated_inference_cost_usd": round(t_infer_elapsed * gpu_rate, 4),
        "estimated_total_gpu_cost_usd": round(t_total * gpu_rate, 4),
        "targets": results,
    }
    (Path(REMOTE_RUN_DIR) / "metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    runs_vol.commit()
    return {"metadata": meta, "files": files_payload}


@app.local_entrypoint()
def main() -> None:
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = run_esmfold2.remote(
        PMHC_TARGETS,
        num_loops=20,
        num_sampling_steps=200,
        num_diffusion_samples=5,
        seed=0,
    )
    meta = out["metadata"]
    for fname, content in out["files"].items():
        (LOCAL_OUT_DIR / fname).write_text(content, encoding="utf-8")
    (LOCAL_OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Local] Saved {len(out['files'])} ESMFold2.1 structures to {LOCAL_OUT_DIR}")
    print(json.dumps({k: v for k, v in meta.items() if k != "targets"}, indent=2))
