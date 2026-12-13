"""Modal workflow for pMHC structure prediction with PMGen (soedinglab/PMGen).

Note: PMGen's MHC-I pipeline (mhc_type=1) models Heavy chain (A) + Peptide (P) only
and explicitly excludes B2M (light chain). We run upstream PMGen faithfully with
`--initial_guess --benchmark --benchmark_exclude_ids` so empirical control PDBs are
excluded from PANDORA template selection, and record all template provenance logs.

Run from repository root:
    modal run modal_apps/predict_pmgen.py
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from modal_apps.common import (
    RUNS_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    get_runs_volume,
    get_weights_volume,
    standard_volumes,
    with_matchmakers_context,
)
from modal_apps.pmhc_targets import (
    HLA_A0201_HEAVY,
    MODAL_GPU_RATE_PER_SEC,
    PMHC_TARGETS,
    RUN_NAME,
)

app = modal.App("matchmakers-pmgen")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

# Use CUDA 11.2 + cuDNN 8 devel image (provides ptxas + libcudnn8 for jaxlib 0.1.75+cuda11.cudnn805)
# and keep Modal's own Python 3.12 separate from PMGen's micromamba Python 3.9 env.
GPU_PMGEN = "A100-40GB"  # Ampere SM80 — natively supported by CUDA 11.2 / cuDNN 8.05

pmgen_image = with_matchmakers_context(
    modal.Image.from_registry(
        "nvidia/cuda:11.2.2-cudnn8-devel-ubuntu20.04",
        add_python="3.12",
    )
    .env(
        {
            "DEBIAN_FRONTEND": "noninteractive",
            "KEY_MODELLER": "NOMODELLERKEY",
            "CONDA_OVERRIDE_CUDA": "11.2",
            "MAMBA_ROOT_PREFIX": "/opt/micromamba",
            "PATH": (
                "/usr/local/cuda/bin:/opt/micromamba/bin:"
                "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            ),
        }
    )
    .apt_install("git", "wget", "curl", "unzip", "bzip2", "ca-certificates", "libglib2.0-0")
    .run_commands(
        # Install micromamba
        (
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest "
            "| tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba"
        ),
        # Clone PMGen
        "git clone --depth 1 https://github.com/soedinglab/PMGen.git /opt/PMGen",
        # Strip modeller, hdf5-1107, and salilab channel (--initial_guess needs no Modeller)
        "sed -i '/- modeller/d; /- hdf5-1107/d; /- salilab/d' /opt/PMGen/PMGen.yml",
        # Create PMGen env using micromamba (CONDA_OVERRIDE_CUDA satisfies __cuda at build time)
        "CONDA_OVERRIDE_CUDA=11.2 micromamba create -y -f /opt/PMGen/PMGen.yml -r /opt/micromamba",
        # Install PANDORA editable inside PMGen env
        "cd /opt/PMGen/PANDORA && /opt/micromamba/envs/PMGen/bin/pip install --no-deps -e .",
        # Clone ProteinMPNN (expected by PMGen imports/checks)
        "git clone --depth 1 https://github.com/dauparas/ProteinMPNN.git /opt/PMGen/ProteinMPNN",
        # Verify jax & cuda visibility (CPU check at build time)
        (
            "LD_LIBRARY_PATH=/opt/micromamba/envs/PMGen/lib:$LD_LIBRARY_PATH "
            "/opt/micromamba/envs/PMGen/bin/python -c "
            '\'import jax, PANDORA, Bio, pandas; print("PMGen env OK:", PANDORA.PANDORA_data)\''
        ),
    )
)

PMGEN_WEIGHTS_DIR = f"{WEIGHTS_MOUNT_PATH}/pmgen"
REMOTE_RUN_DIR = f"{RUNS_MOUNT_PATH}/{RUN_NAME}/pmgen"
LOCAL_OUT_DIR = Path(f"results/{RUN_NAME}/predictions/pmgen")
PMGEN_PYTHON = "/opt/micromamba/envs/PMGen/bin/python"

AFFINE_ZIP_URL = "https://owncloud.gwdg.de/index.php/s/M1YQOgKxLbVjO0G/download"
PANDORA_DB_URL = "https://owncloud.gwdg.de/index.php/s/gebWa9TN3VNHy31/download"


def _ensure_pmgen_weights() -> tuple[bool, float]:
    """Download and cache AFfine params and PANDORA database into /weights/pmgen."""
    t0 = time.perf_counter()
    wdir = Path(PMGEN_WEIGHTS_DIR)
    af_params_dir = wdir / "af_params"
    pandora_db_dir = wdir / "pandora_db"
    wdir.mkdir(parents=True, exist_ok=True)

    precached = (af_params_dir / "params_original").is_dir() and (
        pandora_db_dir / "PANDORA_database.pkl"
    ).is_file()

    if not (af_params_dir / "params_original").is_dir():
        print("[PMGen] Downloading AFfine AlphaFold2 params...", flush=True)
        zip_path = Path("/tmp/AFfine.zip")
        subprocess.run(["wget", "-q", "-O", str(zip_path), AFFINE_ZIP_URL], check=True)
        subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(wdir)], check=True)
        zip_path.unlink(missing_ok=True)
        weights_vol.commit()

    if not (pandora_db_dir / "PANDORA_database.pkl").is_file():
        print("[PMGen] Downloading PANDORA database...", flush=True)
        pandora_db_dir.mkdir(parents=True, exist_ok=True)
        zip_path = Path("/tmp/pandora_db.zip")
        subprocess.run(["wget", "-q", "-O", str(zip_path), PANDORA_DB_URL], check=True)
        subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(pandora_db_dir)], check=True)
        zip_path.unlink(missing_ok=True)
        weights_vol.commit()

    # Symlink cached weights into /opt/PMGen and PANDORA_data directory
    target_af = Path("/opt/PMGen/AFfine/af_params")
    if target_af.is_symlink() or target_af.exists():
        if target_af.is_symlink():
            target_af.unlink()
        else:
            shutil.rmtree(target_af)
    target_af.symlink_to(af_params_dir)

    pandora_data_path = subprocess.check_output(
        [PMGEN_PYTHON, "-c", "import PANDORA; print(PANDORA.PANDORA_data)"],
        text=True,
    ).strip()
    p_data = Path(pandora_data_path)
    if p_data.is_symlink():
        p_data.unlink()
    elif p_data.exists():
        shutil.rmtree(p_data)
    p_data.parent.mkdir(parents=True, exist_ok=True)
    p_data.symlink_to(pandora_db_dir)

    return precached, time.perf_counter() - t0


@app.function(
    image=pmgen_image,
    gpu=GPU_PMGEN,
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_pmgen(
    targets: list[dict[str, Any]],
    num_templates: int = 4,
    num_recycles: int = 3,
    models: list[str] | None = None,
) -> dict[str, Any]:
    """Run PMGen --initial_guess --benchmark --benchmark_exclude_ids for all 9 pMHC targets."""
    t_total_start = time.perf_counter()
    models = models or ["model_2_ptm"]
    out_dir = Path(REMOTE_RUN_DIR) / "outputs"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    precached, t_dl_elapsed = _ensure_pmgen_weights()

    # Verify JAX sees GPU inside PMGen env
    env = os.environ.copy()
    env["PATH"] = f"/opt/micromamba/envs/PMGen/bin:/usr/local/cuda/bin:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = (
        f"/opt/micromamba/envs/PMGen/lib:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    )
    env["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir=/usr/local/cuda"
    jax_check = subprocess.run(
        [PMGEN_PYTHON, "-c", "import jax; print('JAX devices:', jax.devices())"],
        env=env,
        capture_output=True,
        text=True,
    )
    print(jax_check.stdout, jax_check.stderr, flush=True)

    # Write input TSV
    input_tsv = Path(REMOTE_RUN_DIR) / "input.tsv"
    lines = ["peptide\tmhc_seq\tmhc_type\tanchors\tid"]
    for t in targets:
        lines.append(f"{t['peptide']}\t{HLA_A0201_HEAVY}\t1\t{t['anchors']}\t{t['id']}")
    input_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Inspect which empirical PDBs exist in PANDORA's template database (leakage reporting)
    db_check = (
        subprocess.check_output(
            [
                PMGEN_PYTHON,
                "-c",
                (
                    "import json; from PANDORA import Database; db = Database.load(); "
                    "keys = set(db.MHCI_data.keys()); "
                    "pdbs = ['7ZUC','3REW','1QEW','3I6G','6EWC','9X7U']; "
                    "print(json.dumps({p: (p in keys) for p in pdbs}))"
                ),
            ],
            env=env,
            cwd="/opt/PMGen",
            text=True,
        )
        .strip()
        .splitlines()[-1]
    )
    pandora_db_presence = json.loads(db_check)
    print(f"[PMGen] Empirical PDBs in PANDORA DB: {pandora_db_presence}", flush=True)

    cmd = [
        PMGEN_PYTHON,
        "run_PMGen.py",
        "--mode",
        "wrapper",
        "--run",
        "single",
        "--df",
        str(input_tsv),
        "--output_dir",
        str(out_dir),
        "--initial_guess",
        "--benchmark",
        "--benchmark_exclude_ids",
        "--num_templates",
        str(num_templates),
        "--num_recycles",
        str(num_recycles),
        "--models",
        *models,
        "--best_structures",
    ]
    print(f"[PMGen] Running on {gpu_info}: {' '.join(cmd)}", flush=True)
    t_infer_start = time.perf_counter()
    log_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd="/opt/PMGen",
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

    log_file = Path(REMOTE_RUN_DIR) / "pmgen.log"
    log_file.write_text("".join(log_lines), encoding="utf-8")
    if rc != 0:
        runs_vol.commit()
        raise RuntimeError(f"run_PMGen.py failed with exit code {rc}")

    # Collect predicted PDBs and template provenance for each target
    results: dict[str, Any] = {}
    files_payload: dict[str, str] = {}
    for t in targets:
        tid = t["id"]
        # Check alphafold/<tid>/ or best_structures/
        af_dir = out_dir / "alphafold" / tid
        pdbs = sorted(af_dir.glob("*model_*.pdb")) if af_dir.exists() else []
        if not pdbs:
            pdbs = sorted((out_dir / "alphafold").rglob(f"*{tid}*model_*.pdb"))
        if not pdbs:
            raise FileNotFoundError(f"No PMGen output PDB found for {tid} in {out_dir}")

        # Prefer split two-chain PDB if created, else raw model PDB
        chosen_pdb = pdbs[0]
        for p in pdbs:
            if "split" in p.name or "best" in p.name:
                chosen_pdb = p
                break
        files_payload[f"{tid}.pdb"] = chosen_pdb.read_text(encoding="utf-8")

        # Read template provenance from PANDORA no_modelling_output_dict.json
        tmpl_json = out_dir / "pandora" / tid / "no_modelling_output_dict.json"
        templates_used: list[str] = []
        if tmpl_json.exists():
            tdata = json.loads(tmpl_json.read_text(encoding="utf-8"))
            templates_used = list(tdata.get("template_id") or [])

        # Extract mean B-factor (pLDDT in AF2 PDBs) per chain/overall
        bfactors = []
        for line in files_payload[f"{tid}.pdb"].splitlines():
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                with contextlib.suppress(ValueError):
                    bfactors.append(float(line[60:66]))
        pep_plddt = sum(bfactors[-9:]) / 9.0 if len(bfactors) >= 9 else None
        all_plddt = sum(bfactors) / len(bfactors) if bfactors else None

        results[tid] = {
            "top_pdb": f"{tid}.pdb",
            "source_filename": chosen_pdb.name,
            "templates_used": templates_used,
            "ca_count": len(bfactors),
            "mean_plddt_all": round(all_plddt, 2) if all_plddt is not None else None,
            "mean_plddt_peptide": round(pep_plddt, 2) if pep_plddt is not None else None,
        }

    t_total = time.perf_counter() - t_total_start
    gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_PMGEN]
    meta = {
        "tool": "PMGen",
        "model_name": f"PMGen-initial_guess ({','.join(models)})",
        "training_cutoff": (
            "AlphaFold2 monomer_ptm (2018-04-30) + PANDORA template DB "
            "(self-PDB excluded via --benchmark_exclude_ids)"
        ),
        "includes_b2m": False,
        "b2m_note": (
            "PMGen hard-codes MHC-I as Heavy chain + Peptide only "
            "(asserts no '/' in mhc_seq for mhc_type=1) and drops B2M from templates."
        ),
        "uses_msa": False,
        "num_templates": num_templates,
        "num_recycles": num_recycles,
        "models": models,
        "pandora_db_presence_of_controls": pandora_db_presence,
        "gpu": gpu_info,
        "gpu_tier": GPU_PMGEN,
        "gpu_rate_usd_per_sec": gpu_rate,
        "weights_precached": precached,
        "weight_download_sec": round(t_dl_elapsed, 2),
        "inference_sec": round(t_infer_elapsed, 2),
        "total_gpu_container_sec": round(t_total, 2),
        "avg_inference_sec_per_target": round(t_infer_elapsed / len(targets), 2),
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
    out = run_pmgen.remote(PMHC_TARGETS, num_templates=4, num_recycles=3, models=["model_2_ptm"])
    meta = out["metadata"]
    for fname, content in out["files"].items():
        (LOCAL_OUT_DIR / fname).write_text(content, encoding="utf-8")
    (LOCAL_OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Local] Saved {len(out['files'])} PMGen structures to {LOCAL_OUT_DIR}")
    print(json.dumps({k: v for k, v in meta.items() if k != "targets"}, indent=2))
