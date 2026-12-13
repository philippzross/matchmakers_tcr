"""Modal workflow for pMHC (HLA-A*02:01 + B2M + peptide) structure prediction with Protenix.

Note on checkpoint availability (verified Dec 12, 2026):
  ByteDance's `protenix-v2.pt` upstream URL returns HTTP 403 Forbidden (GitHub issues #295/#296:
  weights pulled under internal review and marked proprietary/non-open-source). Therefore this
  workflow defaults to ByteDance's official Apache-2.0 `protenix_base_default_v1.0.0` (368.5M
  parameters, same 2021-09-30 training cutoff as Protenix-v2 and ESMFold2.1) running on the
  Protenix v2.0.0 codebase with real paired/unpaired ColabFold MSAs for HLA-A*02:01 and B2M.

Run from repository root:
    modal run modal_apps/predict_protenix.py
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
    GPU_FOLD,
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

app = modal.App("matchmakers-protenix")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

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
    .pip_install("protenix", index_url="https://pypi.org/simple")
)

PROTENIX_ROOT = f"{WEIGHTS_MOUNT_PATH}/protenix"
DEFAULT_MODEL_NAME = "protenix_base_default_v1.0.0"
REMOTE_RUN_DIR = f"{RUNS_MOUNT_PATH}/{RUN_NAME}/protenix"
LOCAL_MSA_DIR = Path(f"results/{RUN_NAME}/msas")
LOCAL_OUT_DIR = Path(f"results/{RUN_NAME}/predictions/protenix")


@app.function(
    image=protenix_image,
    gpu=GPU_FOLD,  # L40S 48GB
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_protenix(
    targets: list[dict[str, Any]],
    msa_files: dict[str, str],
    model_name: str = DEFAULT_MODEL_NAME,
    seeds: str = "101",
    n_sample: int = 5,
) -> dict[str, Any]:
    """Run Protenix inference on L40S GPU using precomputed ColabFold MSAs."""
    t_total_start = time.perf_counter()
    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = PROTENIX_ROOT
    env["PYTHONUNBUFFERED"] = "1"
    Path(PROTENIX_ROOT).mkdir(parents=True, exist_ok=True)

    run_dir = Path(REMOTE_RUN_DIR)
    msa_dir = run_dir / "msas_clean"
    out_dir = run_dir / f"outputs_{model_name}"
    msa_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    # Stage real paired & unpaired MSAs for Heavy chain and B2M
    for fname, content in msa_files.items():
        (msa_dir / fname).write_text(content, encoding="utf-8")

    # Build Protenix input JSON with real MSAs for Heavy/B2M and single-seq for 9-mer peptides
    # (avoids Protenix's built-in MMseqs2 client failing with KeyError:'status' on 9-aa peptides)
    jobs = []
    for t in targets:
        tid = t["id"]
        pep = t["peptide"]
        pep_a3m = msa_dir / f"pep_{tid}.a3m"
        pep_a3m.write_text(f">query\n{pep}\n", encoding="utf-8")
        jobs.append(
            {
                "name": tid,
                "sequences": [
                    {
                        "proteinChain": {
                            "sequence": HLA_A0201_HEAVY,
                            "count": 1,
                            "id": ["A"],
                            "unpairedMsaPath": str(msa_dir / "heavy_unpaired.a3m"),
                            "pairedMsaPath": str(msa_dir / "heavy_paired.a3m"),
                        }
                    },
                    {
                        "proteinChain": {
                            "sequence": HUMAN_B2M,
                            "count": 1,
                            "id": ["B"],
                            "unpairedMsaPath": str(msa_dir / "b2m_unpaired.a3m"),
                            "pairedMsaPath": str(msa_dir / "b2m_paired.a3m"),
                        }
                    },
                    {
                        "proteinChain": {
                            "sequence": pep,
                            "count": 1,
                            "id": ["C"],
                            "unpairedMsaPath": str(pep_a3m),
                            "pairedMsaPath": str(pep_a3m),
                        }
                    },
                ],
            }
        )
    input_json = run_dir / "inputs_with_real_msa.json"
    input_json.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

    ckpt_path = Path(PROTENIX_ROOT) / "checkpoint" / f"{model_name}.pt"
    weights_precached = ckpt_path.exists()

    # Pre-download cache separately to time weight download vs inference cleanly
    t_dl_start = time.perf_counter()
    if not weights_precached:
        dl_code = (
            "from configs.configs_base import configs as cb; "
            "from configs.configs_data import data_configs; "
            "from configs.configs_inference import inference_configs; "
            "from protenix.config.config import parse_configs; "
            "from runner.inference import download_inference_cache; "
            f"cfg = parse_configs(configs={{**cb, **data_configs, **inference_configs}}, "
            f"arg_str='--model_name {model_name} --input_json_path {input_json}', "
            "fill_required_with_null=True); "
            "download_inference_cache(cfg)"
        )
        print(f"[Protenix] Downloading {model_name} checkpoint and CCD cache...", flush=True)
        dl_proc = subprocess.run(
            ["python3", "-c", dl_code], env=env, capture_output=True, text=True
        )
        print(dl_proc.stdout[-1200:], flush=True)
        if dl_proc.returncode != 0:
            print("[Protenix] Pre-download stderr:", dl_proc.stderr[-1000:], flush=True)
        weights_vol.commit()
    t_dl_elapsed = time.perf_counter() - t_dl_start

    cmd = [
        "protenix",
        "pred",
        "-i",
        str(input_json),
        "-o",
        str(out_dir),
        "-n",
        model_name,
        "-s",
        seeds,
        "-e",
        str(n_sample),
        "--use_msa",
        "true",
        "--use_default_params",
        "true",
        "--dtype",
        "bf16",
        "--trimul_kernel",
        "cuequivariance",
        "--triatt_kernel",
        "cuequivariance",
    ]
    print(f"[Protenix] Running {model_name} on {gpu_info}: {' '.join(cmd)}", flush=True)
    t_infer_start = time.perf_counter()
    log_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        log_lines.append(line)
        print(line, end="", flush=True)
    rc = proc.wait()
    t_infer_elapsed = time.perf_counter() - t_infer_start

    (run_dir / f"{model_name}.log").write_text("".join(log_lines), encoding="utf-8")
    if rc != 0:
        runs_vol.commit()
        weights_vol.commit()
        raise RuntimeError(f"protenix pred failed with exit code {rc}")

    # Collect top-ranked structure and summary confidence for each target
    results: dict[str, Any] = {}
    files_payload: dict[str, str] = {}
    seed_dir_name = f"seed_{seeds.split(',')[0]}"
    for t in targets:
        tid = t["id"]
        pred_dir = out_dir / tid / seed_dir_name / "predictions"
        if pred_dir.exists():
            cifs = sorted(pred_dir.glob("*sample_0.cif"))
            confs = sorted(pred_dir.glob("*summary_confidence_sample_0.json"))
        else:
            cifs = sorted(out_dir.rglob(f"{tid}*sample_0.cif"))
            confs = sorted(out_dir.rglob(f"{tid}*summary_confidence_sample_0.json"))
        if not cifs:
            raise FileNotFoundError(f"No sample_0.cif found for {tid} in {out_dir}")

        cif_path = cifs[0]
        files_payload[f"{tid}.cif"] = cif_path.read_text(encoding="utf-8")
        conf_data = json.loads(confs[0].read_text(encoding="utf-8")) if confs else {}

        all_confs = []
        for cf in sorted(cif_path.parent.glob("*summary_confidence_sample_*.json")):
            c = json.loads(cf.read_text(encoding="utf-8"))
            all_confs.append(
                {
                    "file": cf.name,
                    "ranking_score": c.get("ranking_score"),
                    "ptm": c.get("ptm"),
                    "iptm": c.get("iptm"),
                    "plddt": c.get("plddt"),
                    "chain_ptm": c.get("chain_ptm"),
                    "chain_pair_iptm": c.get("chain_pair_iptm"),
                }
            )
        results[tid] = {
            "top_cif": f"{tid}.cif",
            "top_confidence": {
                "ranking_score": conf_data.get("ranking_score"),
                "ptm": conf_data.get("ptm"),
                "iptm": conf_data.get("iptm"),
                "plddt": conf_data.get("plddt"),
                "chain_ptm": conf_data.get("chain_ptm"),
                "chain_pair_iptm": conf_data.get("chain_pair_iptm"),
            },
            "all_samples": all_confs,
        }

    t_total = time.perf_counter() - t_total_start
    gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_FOLD]
    msa_depths = {
        k: sum(1 for ln in v.splitlines() if ln.startswith(">")) for k, v in msa_files.items()
    }
    meta = {
        "tool": "Protenix-v1 (protenix-v2 weights HTTP 403 upstream)",
        "model_name": model_name,
        "requested_model": "protenix-v2",
        "checkpoint_note": (
            "Upstream ByteDance protenix-v2.pt returns HTTP 403 Forbidden (issues #295/#296; "
            "marked proprietary/under internal review). Used official Apache-2.0 "
            "protenix_base_default_v1.0.0 (368.5M params, identical 2021-09-30 training cutoff) "
            "on the Protenix v2.0.0 codebase."
        ),
        "training_cutoff": "2021-09-30",
        "includes_b2m": True,
        "uses_msa": True,
        "msa_depths": msa_depths,
        "seeds": seeds,
        "n_sample": n_sample,
        "gpu": gpu_info,
        "gpu_tier": GPU_FOLD,
        "gpu_rate_usd_per_sec": gpu_rate,
        "weights_precached": weights_precached,
        "weight_download_sec": round(t_dl_elapsed, 2),
        "inference_sec": round(t_infer_elapsed, 2),
        "total_gpu_container_sec": round(t_total, 2),
        "avg_inference_sec_per_target": round(t_infer_elapsed / len(targets), 2),
        "estimated_inference_cost_usd": round(t_infer_elapsed * gpu_rate, 4),
        "estimated_total_gpu_cost_usd": round(t_total * gpu_rate, 4),
        "targets": results,
    }
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    weights_vol.commit()
    runs_vol.commit()
    return {"metadata": meta, "files": files_payload}


@app.local_entrypoint()
def main(model_name: str = DEFAULT_MODEL_NAME) -> None:
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    msa_files = {
        fn: (LOCAL_MSA_DIR / fn).read_text(encoding="utf-8")
        for fn in ["heavy_unpaired.a3m", "heavy_paired.a3m", "b2m_unpaired.a3m", "b2m_paired.a3m"]
    }
    out = run_protenix.remote(
        PMHC_TARGETS,
        msa_files=msa_files,
        model_name=model_name,
        seeds="101",
        n_sample=5,
    )
    meta = out["metadata"]
    for fname, content in out["files"].items():
        (LOCAL_OUT_DIR / fname).write_text(content, encoding="utf-8")
    (LOCAL_OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[Local] Saved {len(out['files'])} Protenix ({model_name}) structures to {LOCAL_OUT_DIR}"
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "targets"}, indent=2))
