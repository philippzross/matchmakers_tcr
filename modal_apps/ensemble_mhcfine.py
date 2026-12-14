"""Modal workflow for stochastic pMHC ensemble generation using MHC-Fine (costbio/mhc-fine).

Note: MHC-Fine models the MHC-I alpha1-alpha2 peptide-binding groove (180 aa) + peptide only
(no alpha3 domain, no B2M light chain). Ensemble diversity across 50 passes is induced by
activating inference-time AF2 dropout (`model.train()` under `torch.no_grad()`) and per-pass
random MSA cluster sampling (`sample_msa`) across 50 random seeds (`0..49`), alongside 1
deterministic `.eval()` reference pass (`eval_ref`).

Run from repository root:
    modal run modal_apps/ensemble_mhcfine.py --run-name 20261213-pMHC-ensemble-smoke-test \
      --target-ids 9X7U
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

from modal_apps.common import (
    GPU_FAST,
    RUNS_MOUNT_PATH,
    WEIGHTS_MOUNT_PATH,
    get_runs_volume,
    get_weights_volume,
    standard_volumes,
    with_matchmakers_context,
)
from modal_apps.pmhc_targets import (
    ENSEMBLE_SMOKE_RUN_NAME,
    HLA_A0201_HEAVY,
    MODAL_GPU_RATE_PER_SEC,
    select_targets,
)
from modal_apps.structure_utils import a3m_to_aligned_a3m_slice, normalize_pmhc_cif_str

app = modal.App("matchmakers-ensemble-mhcfine")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

mhcfine_image = with_matchmakers_context(
    modal.Image.debian_slim(python_version="3.11")
    .env({"DEBIAN_FRONTEND": "noninteractive", "MAMBA_ROOT_PREFIX": "/opt/micromamba"})
    .apt_install("git", "wget", "curl", "bzip2", "ca-certificates", "build-essential")
    .run_commands(
        # Install micromamba purely to provide kalign3=3.4 cleanly on PATH
        (
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest "
            "| tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba"
        ),
        (
            "micromamba create -y -p /opt/kalign_env -c conda-forge -c bioconda "
            "kalign3=3.4 && ln -sf /opt/kalign_env/bin/kalign /usr/local/bin/kalign"
        ),
        "git clone --depth 1 https://github.com/costbio/mhc-fine.git /opt/mhc-fine",
        "kalign --help >/dev/null 2>&1 || true",
    )
    .pip_install(
        "torch==2.4.1",
        "biopython>=1.81",
        "scipy",
        "pandas",
        "absl-py",
        "gdown",
        "gemmi",
        "numpy<2",
    )
)

MHCFINE_WEIGHTS_PATH = f"{WEIGHTS_MOUNT_PATH}/mhcfine/mhc_fine_weights.pt"
MHCFINE_GDRIVE_ID = "1gz8uF8DKE0CzyX_WeDGOX7xP69LjpaZT"
LOCAL_MSA_DIR = Path("results/20261212-pMHC-prediction-tests/msas")


def _ca_rmsd_pair(pdb_a: str, pdb_b: str, n_pep: int = 9) -> float:
    import gemmi
    import numpy as np

    def _pep_ca(txt: str) -> np.ndarray:
        st = gemmi.cif.read_string(txt)
        m = gemmi.make_structure_from_block(st.sole_block())[0]
        coords = []
        for r in m["C"]:
            ca = r.find_atom("CA", "*")
            if ca is not None:
                coords.append([ca.pos.x, ca.pos.y, ca.pos.z])
        return np.asarray(coords, dtype=np.float64)

    a = _pep_ca(pdb_a)
    b = _pep_ca(pdb_b)
    if len(a) != n_pep or len(b) != n_pep:
        return 0.0
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def _run_single_mhcfine_pass(
    net: Any,
    features: dict[str, Any],
    modules: Any,
    constants: Any,
    pep: str,
    asym_id_1d: Any,
    mhc_idx: Any,
    pep_idx: Any,
    pep_mask_np: Any,
    pass_seed: int,
    train_mode: bool,
) -> tuple[str, dict[str, Any]]:
    import numpy as np
    import torch

    torch.manual_seed(pass_seed)
    random.seed(pass_seed)
    np.random.seed(pass_seed)
    if train_mode:
        net.train()
    else:
        net.eval()
    with torch.no_grad():
        output, _ = net(features)
        output["predicted_aligned_error"]["asym_id"] = features["asym_id"][0]
        confidences = modules.get_confidence_metrics(output, True)

    plddt_t = confidences["plddt"].detach().cpu().numpy()
    plddt_1d = plddt_t[0] if plddt_t.ndim == 2 else plddt_t
    plddt_b_factors = np.repeat(plddt_t[..., None], constants.atom_type_num, axis=-1)
    if plddt_b_factors.ndim == 3:
        plddt_b_factors = plddt_b_factors[0]

    pdb_str = modules.protein_to_pdb(
        features["aatype"][0].cpu().numpy(),
        output["final_all_atom"].detach().cpu().numpy(),
        features["residue_index"][0].cpu().numpy() + 1,
        features["asym_id"][0].cpu().numpy(),
        output["final_atom_mask"].cpu().numpy(),
        plddt_b_factors,
        chain_ids_list=constants.temp_chains,
    )
    norm_cif, norm_info = normalize_pmhc_cif_str(
        pdb_str, pep, fmt="pdb", copy_index=0, allow_groove_only=True
    )
    pae_mat = confidences.get("predicted_aligned_error")
    pae_pep_mhc = None
    if pae_mat is not None:
        pae_np = pae_mat.detach().cpu().numpy()
        if pae_np.ndim == 3:
            pae_np = pae_np[0]
        if pae_np.shape[0] == len(asym_id_1d):
            pae_pep_mhc = round(
                float(
                    0.5 * (pae_np[pep_idx][:, mhc_idx].mean() + pae_np[mhc_idx][:, pep_idx].mean())
                ),
                4,
            )

    ptm = float(confidences["ptm"].detach().cpu().item()) if "ptm" in confidences else 0.0
    iptm = float(confidences["iptm"].detach().cpu().item()) if "iptm" in confidences else 0.0
    rank = (
        float(confidences["ranking_confidence"].detach().cpu().item())
        if "ranking_confidence" in confidences
        else (0.8 * iptm + 0.2 * ptm)
    )
    pep_plddt = float(plddt_1d[pep_mask_np].mean())
    all_plddt = float(plddt_1d.mean())
    if all_plddt <= 1.5:
        pep_plddt *= 100.0
        all_plddt *= 100.0

    rec = {
        "ranking_score": round(rank, 4),
        "ptm": round(ptm, 4),
        "iptm": round(iptm, 4),
        "global_plddt": norm_info["ca_bfactor_all"] or round(all_plddt, 3),
        "peptide_plddt": norm_info["ca_bfactor_pep"] or round(pep_plddt, 3),
        "pae_pep_mhc": pae_pep_mhc,
        "heavy_len": norm_info["heavy_len"],
        "has_b2m": norm_info["has_b2m"],
    }
    return norm_cif, rec


@app.function(
    image=mhcfine_image,
    gpu=GPU_FAST,  # L4 24GB
    cpu=4.0,
    memory=24576,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_mhcfine_ensemble(
    targets: list[dict[str, Any]],
    heavy_unpaired_a3m: str,
    run_name: str = ENSEMBLE_SMOKE_RUN_NAME,
    n_macro_seeds: int = 10,
    samples_per_macro: int = 5,
    macro_seeds: list[int] | None = None,
    run_eval_ref: bool = True,
    write_metadata: bool = True,
) -> dict[str, Any]:
    """Run MHC-Fine 50 stochastic draws (dropout + MSA subsampling) + 1 eval reference."""
    import gdown
    import torch

    t_total_start = time.perf_counter()
    Path(MHCFINE_WEIGHTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    weights_precached = Path(MHCFINE_WEIGHTS_PATH).is_file()
    t_dl_start = time.perf_counter()
    if not weights_precached:
        print("[MHC-Fine] Downloading pretrained checkpoint from Google Drive...", flush=True)
        gdown.download(
            f"https://drive.google.com/uc?id={MHCFINE_GDRIVE_ID}",
            MHCFINE_WEIGHTS_PATH,
            quiet=False,
        )
        if not Path(MHCFINE_WEIGHTS_PATH).is_file():
            raise RuntimeError("Failed to download MHC-Fine weights via gdown")
        weights_vol.commit()
    t_dl_sec = time.perf_counter() - t_dl_start

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    # Stage 180-aa groove A3M cleanly inside /tmp and chdir into /opt/mhc-fine
    groove_seq = HLA_A0201_HEAVY[:180]
    groove_a3m_str, kept_rows = a3m_to_aligned_a3m_slice(heavy_unpaired_a3m, prefix_len=180)
    msa_dir = Path("/tmp/mhcfine_msa")
    msa_dir.mkdir(parents=True, exist_ok=True)
    groove_a3m_path = msa_dir / "groove_180.a3m"
    groove_a3m_path.write_text(groove_a3m_str, encoding="utf-8")
    print(f"[MHC-Fine] Built 180-aa groove MSA with {kept_rows} unique rows.", flush=True)

    os.chdir("/opt/mhc-fine")
    sys.path.insert(0, "/opt/mhc-fine")
    from src.model import Model

    from src import constants, modules, preprocess

    constants.path_saved_state_dict = MHCFINE_WEIGHTS_PATH
    constants.DIR_OUTPUT = "/tmp/mhcfine_out"
    os.makedirs(constants.DIR_OUTPUT, exist_ok=True)

    t_load_start = time.perf_counter()
    mhc_model = Model(model_path=MHCFINE_WEIGHTS_PATH)
    net = mhc_model.model
    t_load_sec = time.perf_counter() - t_load_start

    targets_meta: dict[str, Any] = {}
    t_infer_start = time.perf_counter()

    for t in targets:
        tid = t["id"]
        pep = t["peptide"]
        raw_tdir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "mhcfine" / tid
        raw_tdir.mkdir(parents=True, exist_ok=True)

        np_sample = preprocess.preprocess_for_inference(groove_seq, pep, str(groove_a3m_path))
        if np_sample is None:
            raise RuntimeError(f"MHC-Fine preprocessing returned None for {tid}")
        features = mhc_model.get_feature(np_sample)
        pep_mask_np = features["loss_mask"].detach().cpu().numpy()[0].astype(bool)
        asym_id_1d = features["asym_id"][0].detach().cpu().numpy()
        mhc_idx = asym_id_1d == 1
        pep_idx = asym_id_1d == 2

        eval_rec: dict[str, Any] | None = None
        if run_eval_ref:
            eval_cif, eval_rec = _run_single_mhcfine_pass(
                net,
                features,
                modules,
                constants,
                pep,
                asym_id_1d,
                mhc_idx,
                pep_idx,
                pep_mask_np,
                0,
                train_mode=False,
            )
            (raw_tdir / "eval_ref.cif").write_text(eval_cif, encoding="utf-8")
            eval_rec["sample_id"] = "eval_ref"
            eval_rec["file"] = "eval_ref.cif"

        selected_macro_seeds = list(range(n_macro_seeds)) if macro_seeds is None else macro_seeds
        samples_meta: list[dict[str, Any]] = []
        first_five_cifs: list[str] = []
        for g in selected_macro_seeds:
            t_g = time.perf_counter()
            for k in range(samples_per_macro):
                seed = g * samples_per_macro + k
                norm_cif, rec = _run_single_mhcfine_pass(
                    net,
                    features,
                    modules,
                    constants,
                    pep,
                    asym_id_1d,
                    mhc_idx,
                    pep_idx,
                    pep_mask_np,
                    seed,
                    train_mode=True,
                )
                out_name = f"seed{g}_sample{k}.cif"
                (raw_tdir / out_name).write_text(norm_cif, encoding="utf-8")
                if len(first_five_cifs) < 5:
                    first_five_cifs.append(norm_cif)
                samples_meta.append(
                    {
                        "sample_id": f"seed{g}_sample{k}",
                        "file": out_name,
                        "seed": seed,
                        "macro_seed": g,
                        "sample_idx": k,
                        "mode": "train_dropout_msa_subsample",
                        **rec,
                    }
                )
            if g == 0:
                pw = [
                    _ca_rmsd_pair(first_five_cifs[i], first_five_cifs[j], len(pep))
                    for i in range(len(first_five_cifs))
                    for j in range(i + 1, len(first_five_cifs))
                ]
                mean_pw = sum(pw) / max(1, len(pw))
                print(
                    f"[MHC-Fine] {tid} first-5 pairwise peptide CA RMSD mean={mean_pw:.4f} A "
                    f"(min={min(pw):.4f}, max={max(pw):.4f})",
                    flush=True,
                )
                if mean_pw <= 1e-4:
                    raise RuntimeError(
                        "MHC-Fine stochastic draws collapsed to zero diversity!"
                    )
            print(
                f"[MHC-Fine] {tid} macro_seed={g} ({samples_per_macro} draws) in "
                f"{time.perf_counter() - t_g:.1f}s",
                flush=True,
            )

        targets_meta[tid] = {
            "peptide": pep,
            "n_samples": len(samples_meta),
            "eval_reference": eval_rec,
            "samples": samples_meta,
        }

    t_infer_elapsed = time.perf_counter() - t_infer_start
    t_total = time.perf_counter() - t_total_start
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_FAST]

    tool_dir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "mhcfine"
    meta = {
        "tool": "mhcfine",
        "model_name": "costbio/mhc-fine",
        "training_cutoff": "2023-06-01",
        "includes_b2m": False,
        "heavy_residues_modeled": 180,
        "uses_msa": True,
        "groove_msa_rows": kept_rows,
        "n_macro_seeds": n_macro_seeds,
        "samples_per_macro": samples_per_macro,
        "gpu": gpu_info,
        "gpu_tier": GPU_FAST,
        "peak_vram_gb": peak_vram_gb,
        "gpu_rate_usd_per_sec": gpu_rate,
        "weights_precached": weights_precached,
        "weight_download_sec": round(t_dl_sec, 2),
        "model_load_sec": round(t_load_sec, 2),
        "inference_sec": round(t_infer_elapsed, 2),
        "elapsed_sec": round(t_total, 2),
        "estimated_cost_usd": round(t_total * gpu_rate, 4),
        "targets": targets_meta,
    }
    if write_metadata:
        (tool_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    runs_vol.commit()
    return meta


@app.local_entrypoint()
def main(
    run_name: str = ENSEMBLE_SMOKE_RUN_NAME,
    target_ids: str = "9X7U",
) -> None:
    targets = select_targets(target_ids.split(","))
    heavy_a3m = (LOCAL_MSA_DIR / "heavy_unpaired.a3m").read_text(encoding="utf-8")
    chunks = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    chunk_args = [
        (targets, heavy_a3m, run_name, 10, 5, mc, i == 0, False) for i, mc in enumerate(chunks)
    ]
    chunk_metas = list(run_mhcfine_ensemble.starmap(chunk_args))
    merged = dict(chunk_metas[0])
    merged["weight_download_sec"] = round(max(m["weight_download_sec"] for m in chunk_metas), 2)
    merged["model_load_sec"] = round(max(m["model_load_sec"] for m in chunk_metas), 2)
    merged["peak_vram_gb"] = round(max(m["peak_vram_gb"] for m in chunk_metas), 2)
    merged["inference_sec"] = round(sum(m["inference_sec"] for m in chunk_metas), 2)
    merged["elapsed_sec"] = round(sum(m["elapsed_sec"] for m in chunk_metas), 2)
    merged["estimated_cost_usd"] = round(sum(m["estimated_cost_usd"] for m in chunk_metas), 4)
    merged["n_workers"] = len(chunk_metas)
    merged_targets: dict[str, Any] = {}
    for t in targets:
        tid = t["id"]
        all_samples = [s for m in chunk_metas for s in m["targets"][tid]["samples"]]
        all_samples.sort(key=lambda x: (int(x["macro_seed"]), int(x["sample_idx"])))
        eval_ref = next(
            (
                m["targets"][tid]["eval_reference"]
                for m in chunk_metas
                if m["targets"][tid]["eval_reference"] is not None
            ),
            None,
        )
        merged_targets[tid] = {
            "peptide": t["peptide"],
            "n_samples": len(all_samples),
            "eval_reference": eval_ref,
            "samples": all_samples,
        }
    merged["targets"] = merged_targets

    out_local = Path(f"results/{run_name}/raw/mhcfine")
    out_local.mkdir(parents=True, exist_ok=True)
    meta_path = out_local / "metadata.json"
    meta_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    subprocess.run(
        [
            "modal",
            "volume",
            "put",
            "-f",
            "matchmakers-runs",
            str(meta_path),
            f"{run_name}/raw/mhcfine/metadata.json",
        ],
        check=True,
    )
    print(json.dumps({k: v for k, v in merged.items() if k != "targets"}, indent=2))
