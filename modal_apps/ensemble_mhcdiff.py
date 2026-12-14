"""Modal workflow for SE(3)-equivariant diffusion peptide ensemble generation with MHC-Diff.

Generates 100 peptide C-alpha backbone draws per target (10 batches x 10 samples) using
X-lab-3D/MHC-Diff (`checkpoints/100k`, Apache-2.0) conditioned on the complete pre-2021
canonical HLA-A*02:01 + B2M template (PDB 3I6G, residues 1-178 G-domain C-alpha pocket;
full 275-aa Heavy + 99-aa B2M retained cleanly without missing alpha3 loops).

Reconstructs exact rigid pocket alignment (`pocket_align_rmsd < 1e-3 A`), embeds sampled
C-alpha peptides back into the complete 3I6G scaffold, and logs per-sample geometric QC
(adjacent CA-CA distances and groove COM displacement).

Run from repository root:
    modal run modal_apps/ensemble_mhcdiff.py --run-name 20261213-pMHC-ensemble-smoke-test \
      --target-ids 9X7U
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from argparse import Namespace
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
    HUMAN_B2M,
    MODAL_GPU_RATE_PER_SEC,
    select_targets,
)

app = modal.App("matchmakers-ensemble-mhcdiff")
weights_vol = get_weights_volume()
runs_vol = get_runs_volume()

mhcdiff_image = with_matchmakers_context(
    modal.Image.from_registry(
        "nvidia/cuda:12.1.1-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("git", "wget", "curl", "build-essential")
    .pip_install(
        "torch==2.4.0+cu121",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .run_commands(
        "pip install --no-cache-dir torch_scatter==2.1.2+pt24cu121 "
        "-f https://data.pyg.org/whl/torch-2.4.0+cu121.html",
        "git clone --depth 1 https://github.com/X-lab-3D/MHC-Diff.git /opt/mhc-diff",
    )
    .pip_install(
        "pytorch-lightning==1.9.5",
        "torch_geometric>=2.3,<2.6",
        "matplotlib",
        "pyyaml",
        "numpy<2",
        "biopython>=1.79",
        "gemmi",
        "pandas",
        "h5py",
        "wandb",
    )
)

MHCDIFF_WEIGHTS_DIR = f"{WEIGHTS_MOUNT_PATH}/mhcdiff"
TEMPLATE_CIF_DEFAULT = Path("results/20261213-pMHC-ensemble-smoke-test/empirical_pdbs/3I6G.cif")
AA3_MAP = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}


def _kabsch_align(mobile: Any, target: Any) -> tuple[Any, Any, float]:
    import numpy as np

    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    h = (mobile - c_m).T @ (target - c_t)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = c_t - c_m @ r.T
    aligned = mobile @ r.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return r, t, rmsd


def _build_template_with_ca_peptide(
    template_st: Any, pep_seq: str, pep_ca_coords: Any
) -> str:
    """Create canonical mmCIF (Chain A 275 Heavy, Chain B 99 B2M, Chain C CA-only Peptide)."""
    import gemmi

    m_in = template_st[0]
    out_st = gemmi.Structure()
    out_st.name = "mhcdiff_sample"
    out_m = gemmi.Model("1")

    def _copy_poly(chain_id_in: str, chain_id_out: str, start_slice: int, target_seq: str) -> None:
        ch = gemmi.Chain(chain_id_out)
        poly = list(m_in[chain_id_in].get_polymer())[start_slice:]
        if len(poly) != len(target_seq):
            raise ValueError(
                f"Template {chain_id_in}[{start_slice}:] len {len(poly)} != {len(target_seq)}"
            )
        for idx, r in enumerate(poly, 1):
            nr = gemmi.Residue()
            nr.name = r.name
            nr.seqid = gemmi.SeqId(str(idx))
            nr.entity_type = gemmi.EntityType.Polymer
            seen = set()
            for a in r:
                if a.name in seen or a.altloc not in ("\x00", " ", "A", ""):
                    continue
                seen.add(a.name)
                ca = a.clone()
                ca.altloc = "\x00"
                nr.add_atom(ca)
            ch.add_residue(nr)
        out_m.add_chain(ch)

    # 3I6G Copy 1: A has exact 275 aa; B has M0 + exact 99 aa B2M
    _copy_poly("A", "A", 0, HLA_A0201_HEAVY)
    _copy_poly("B", "B", 1, HUMAN_B2M)

    ch_c = gemmi.Chain("C")
    for idx, aa in enumerate(pep_seq):
        nr = gemmi.Residue()
        nr.name = AA3_MAP.get(aa, "ALA")
        nr.seqid = gemmi.SeqId(str(idx + 1))
        nr.entity_type = gemmi.EntityType.Polymer
        atom = gemmi.Atom()
        atom.name = "CA"
        atom.element = gemmi.Element("C")
        atom.pos = gemmi.Position(
            float(pep_ca_coords[idx, 0]),
            float(pep_ca_coords[idx, 1]),
            float(pep_ca_coords[idx, 2]),
        )
        atom.occ = 1.0
        atom.b_iso = 50.0
        nr.add_atom(atom)
        ch_c.add_residue(nr)
    out_m.add_chain(ch_c)

    out_st.add_model(out_m)
    out_st.setup_entities()
    return out_st.make_mmcif_document().as_string()


@app.function(
    image=mhcdiff_image,
    gpu=GPU_FAST,  # L4 24GB
    cpu=4.0,
    memory=16384,
    volumes=standard_volumes(),
    timeout=3600,
)
def run_mhcdiff_ensemble(
    targets: list[dict[str, Any]],
    template_cif_str: str,
    run_name: str = ENSEMBLE_SMOKE_RUN_NAME,
    checkpoint_rel: str = "checkpoints/100k/checkpoints/best-model-epoch=epoch=999.ckpt",
    config_rel: str = "configs/new_config_100k.yml",
    n_batches: int = 10,
    samples_per_batch: int = 10,
) -> dict[str, Any]:
    """Run 100 MHC-Diff C-alpha peptide diffusion draws per target on L4 GPU."""
    import gemmi
    import numpy as np
    import torch
    import yaml

    t_total_start = time.perf_counter()
    os.chdir("/opt/mhc-diff")
    sys.path.insert(0, "/opt/mhc-diff")

    from dataset_100k_xray import one_hot_encode_sequence  # noqa: E402
    from model.lightning_module import Structure_Prediction_Model  # noqa: E402

    # Cache checkpoint into persistent weights volume
    Path(MHCDIFF_WEIGHTS_DIR).mkdir(parents=True, exist_ok=True)
    src_ckpt = Path("/opt/mhc-diff") / checkpoint_rel
    cached_ckpt = Path(MHCDIFF_WEIGHTS_DIR) / Path(checkpoint_rel).name
    weights_precached = cached_ckpt.is_file()
    if not weights_precached:
        cached_ckpt.write_bytes(src_ckpt.read_bytes())
        weights_vol.commit()

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    with open(config_rel, encoding="utf-8") as f:
        cfg_raw = yaml.safe_load(f)
    cfg = Namespace()
    for k, v in cfg_raw.items():
        setattr(cfg, k, Namespace(**v) if isinstance(v, dict) else v)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_load_start = time.perf_counter()
    lightning_model = Structure_Prediction_Model.load_from_checkpoint(
        str(cached_ckpt),
        dataset=cfg.dataset,
        data_dir=cfg.data_dir,
        dataset_params=cfg.dataset_params,
        task_params=cfg.task_params,
        generative_model=cfg.generative_model,
        generative_model_params=cfg.generative_model_params,
        architecture=cfg.architecture,
        network_params=cfg.network_params,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        num_workers=0,
        device=device,
        map_location=device,
    ).to(device)
    lightning_model.eval()
    lightning_model.model.safe_pdbs = lambda *args, **kwargs: None
    t_load_sec = time.perf_counter() - t_load_start

    # Parse canonical 3I6G template & extract 178-aa pocket CA coords + reference peptide COM
    doc = gemmi.cif.read_string(template_cif_str)
    tmpl_st = gemmi.make_structure_from_block(doc.sole_block())
    tmpl_m = tmpl_st[0]
    pocket_res = list(tmpl_m["A"].get_polymer())[:178]
    pocket_ca = np.array(
        [[r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z] for r in pocket_res],
        dtype=np.float32,
    )
    pocket_seq = "".join(
        gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in pocket_res
    )
    pocket_onehot = one_hot_encode_sequence(pocket_seq)
    ref_pep_ca = np.array(
        [
            [r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z]
            for r in tmpl_m["C"].get_polymer()
        ],
        dtype=np.float32,
    )
    ref_pep_com = ref_pep_ca.mean(axis=0)
    pocket_com = pocket_ca.mean(axis=0)

    targets_meta: dict[str, Any] = {}
    t_infer_start = time.perf_counter()

    for t in targets:
        tid = t["id"]
        pep = t["peptide"]
        n_pep = len(pep)
        pep_onehot = one_hot_encode_sequence(pep)
        # Seed dummy peptide coords cleanly at pocket COM (unused beyond shape & target COM)
        dummy_pep_pos = torch.tensor(
            np.repeat(pocket_com[None, :], n_pep, axis=0), dtype=torch.float32
        )

        raw_tdir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "mhcdiff" / tid
        raw_tdir.mkdir(parents=True, exist_ok=True)
        samples_meta: list[dict[str, Any]] = []

        for b in range(n_batches):
            torch.manual_seed(b)
            np.random.seed(b)
            # Build batch of `samples_per_batch` identical queries
            batch_dict = {
                "graph_name": [f"{tid}_b{b}_{k}" for k in range(samples_per_batch)],
                "peptide_idx": torch.cat(
                    [i * torch.ones(n_pep, dtype=torch.long) for i in range(samples_per_batch)],
                    dim=0,
                ),
                "peptide_positions": torch.cat([dummy_pep_pos] * samples_per_batch, dim=0),
                "peptide_features": torch.cat([pep_onehot] * samples_per_batch, dim=0),
                "num_peptide_residues": torch.tensor([n_pep] * samples_per_batch, dtype=torch.long),
                "protein_pocket_idx": torch.cat(
                    [i * torch.ones(178, dtype=torch.long) for i in range(samples_per_batch)],
                    dim=0,
                ),
                "protein_pocket_positions": torch.cat(
                    [torch.tensor(pocket_ca, dtype=torch.float32)] * samples_per_batch, dim=0
                ),
                "protein_pocket_features": torch.cat([pocket_onehot] * samples_per_batch, dim=0),
                "num_protein_pocket_residues": torch.tensor(
                    [178] * samples_per_batch, dtype=torch.long
                ),
                "pos_in_seq": torch.cat([torch.arange(n_pep) + 1] * samples_per_batch, dim=0),
            }

            molecule, protein_pocket = lightning_model.get_molecule_and_protein(batch_dict)
            with torch.no_grad():
                xh_mol_final, xh_pro_final, _ = lightning_model.model.sample_structure(
                    samples_per_batch,
                    molecule,
                    protein_pocket,
                    cfg.sampling_without_noise,
                    cfg.data_dir,
                    cfg.run_name,
                )

            mol_xyz = (
                xh_mol_final[:, :3].detach().cpu().numpy().reshape(samples_per_batch, n_pep, 3)
            )
            pro_xyz = (
                xh_pro_final[:, :3].detach().cpu().numpy().reshape(samples_per_batch, 178, 3)
            )

            for k in range(samples_per_batch):
                global_idx = b * samples_per_batch + k
                r_mat, t_vec, pocket_rmsd = _kabsch_align(pro_xyz[k], pocket_ca.astype(np.float64))
                if pocket_rmsd >= 1e-3:
                    raise AssertionError(
                        f"Pocket alignment error {pocket_rmsd:.6f} >= 1e-3 A "
                        f"for sample {global_idx}"
                    )
                pep_aligned = mol_xyz[k].astype(np.float64) @ r_mat.T + t_vec

                steps = np.linalg.norm(np.diff(pep_aligned, axis=0), axis=1)
                min_ca_step = float(np.min(steps))
                max_ca_step = float(np.max(steps))
                com_dist_to_cleft = float(np.linalg.norm(pep_aligned.mean(axis=0) - ref_pep_com))
                divergent_com = com_dist_to_cleft > 10.0
                broken_ca_chain = (min_ca_step < 2.5) or (max_ca_step > 5.0)

                cif_str = _build_template_with_ca_peptide(tmpl_st, pep, pep_aligned)
                out_name = f"sample_{global_idx:03d}.cif"
                (raw_tdir / out_name).write_text(cif_str, encoding="utf-8")

                samples_meta.append(
                    {
                        "sample_id": f"sample_{global_idx:03d}",
                        "file": out_name,
                        "seed": b,
                        "batch_idx": b,
                        "sample_idx": k,
                        "pocket_align_rmsd": round(pocket_rmsd, 6),
                        "min_ca_step_A": round(min_ca_step, 3),
                        "max_ca_step_A": round(max_ca_step, 3),
                        "com_dist_to_3i6g_cleft_A": round(com_dist_to_cleft, 3),
                        "divergent_com_gt10A": divergent_com,
                        "broken_ca_chain": broken_ca_chain,
                        "valid_geometry": (not divergent_com) and (not broken_ca_chain),
                    }
                )
            print(
                f"[MHC-Diff] {tid} batch {b + 1}/{n_batches} ({len(samples_meta)} total draws)",
                flush=True,
            )

        n_valid = sum(1 for s in samples_meta if s["valid_geometry"])
        n_div = sum(1 for s in samples_meta if s["divergent_com_gt10A"])
        n_broken = sum(1 for s in samples_meta if s["broken_ca_chain"])
        print(
            f"[MHC-Diff] {tid} QC summary: valid={n_valid}/{len(samples_meta)}, "
            f"divergent_COM(>10A)={n_div}, broken_CA={n_broken}",
            flush=True,
        )
        targets_meta[tid] = {
            "peptide": pep,
            "n_samples": len(samples_meta),
            "n_valid": n_valid,
            "n_divergent_com_gt10A": n_div,
            "n_broken_ca": n_broken,
            "samples": samples_meta,
        }

    t_infer_elapsed = time.perf_counter() - t_infer_start
    t_total = time.perf_counter() - t_total_start
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    gpu_rate = MODAL_GPU_RATE_PER_SEC[GPU_FAST]

    tool_dir = Path(RUNS_MOUNT_PATH) / run_name / "raw" / "mhcdiff"
    meta = {
        "tool": "mhcdiff",
        "model_name": "X-lab-3D/MHC-Diff (100k)",
        "checkpoint": checkpoint_rel,
        "template_pdb": "3I6G",
        "template_release_date": "2010-06-16",
        "includes_b2m": True,
        "uses_msa": False,
        "ca_only_peptide": True,
        "n_batches": n_batches,
        "samples_per_batch": samples_per_batch,
        "gpu": gpu_info,
        "gpu_tier": GPU_FAST,
        "peak_vram_gb": peak_vram_gb,
        "gpu_rate_usd_per_sec": gpu_rate,
        "weights_precached": weights_precached,
        "model_load_sec": round(t_load_sec, 2),
        "inference_sec": round(t_infer_elapsed, 2),
        "elapsed_sec": round(t_total, 2),
        "estimated_cost_usd": round(t_total * gpu_rate, 4),
        "targets": targets_meta,
    }
    (tool_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    runs_vol.commit()
    return meta


@app.local_entrypoint()
def main(
    run_name: str = ENSEMBLE_SMOKE_RUN_NAME,
    target_ids: str = "9X7U",
) -> None:
    targets = select_targets(target_ids.split(","))
    tmpl_str = TEMPLATE_CIF_DEFAULT.read_text(encoding="utf-8")
    meta = run_mhcdiff_ensemble.remote(
        targets=targets, template_cif_str=tmpl_str, run_name=run_name
    )
    out_local = Path(f"results/{run_name}/raw/mhcdiff")
    out_local.mkdir(parents=True, exist_ok=True)
    (out_local / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "targets"}, indent=2))
