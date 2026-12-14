"""Joint specificity analysis comparing neoantigen AID (AIDAALTFV) vs WT AID_WT (AIDAALTSV).

Loads the 80 Stage 2 OpenMM-minimized models of AID from `--aid-run` and the 80 minimized
models of AID_WT from `--wt-run` across all 4 predictors (`boltz2_xray`, `boltz2_md`,
`protenix`, `esmfold2`), aligns all 160 complexes onto a common HLA-A*02:01 alpha1-alpha2
groove frame, and quantifies:
  1. Joint 160x160 backbone (CA) and non-mutated shared heavy-atom conformational landscapes.
  2. Mutant-selectivity of AID backbone basins (C0, C1, C2) vs AID_WT populations.
  3. Per-residue CA shift, CA/heavy RMSF, and TCR-facing bulge protrusion height differences.
  4. Direct P8 microenvironment (Phe aromatic ring vs Ser hydroxyl protrusion & HLA contacts).
  5. Per-tool confidence/PAE shifts, Stage 2 OpenMM QC, and measured Modal cost accounting.

Generates quantitative CSV/JSON metrics, 4 publication figures, 2 three-view ray-traced PyMOL
alignments, and pre-aligned UCSF ChimeraX `.cxc` inspection scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import MDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_ensemble_run import (  # noqa: E402
    PYMOL_COLORS,
    TOOL_COLORS,
    TOOL_LABELS,
    TOOL_MARKERS,
    TOOLS,
    PMHCModel,
    _capture_3view_pymol,
    _hex_to_rgb255,
    _write_aligned_cif,
    apply_transform,
    ca_rmsd,
    compute_groove_floor_heights,
    extract_groove_aligned_peptide_heavy,
    gromos_cluster,
    load_structure,
    pairwise_matrices,
)

AID_SEQ = "AIDAALTFV"
WT_SEQ = "AIDAALTSV"
SHARED_P8_ATOMS = {"N", "CA", "C", "O", "CB"}


def _load_target_ensemble(
    run_dir: Path, target_id: str, peptide_seq: str
) -> tuple[list[PMHCModel], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    raw_dir = run_dir / "raw"
    min_dir = run_dir / "minimized_dry"
    metrics_dir = run_dir / "metrics"

    tool_metas = {
        t: json.loads((raw_dir / t / "metadata.json").read_text(encoding="utf-8")) for t in TOOLS
    }
    s2_qc = json.loads((metrics_dir / "stage2_implicit_qc.json").read_text(encoding="utf-8"))
    qc_by_key = {(r["tool"], r["target_id"], r["sample_id"]): r for r in s2_qc["rows"]}

    min_models: list[PMHCModel] = []
    records: list[dict[str, Any]] = []
    for tool in TOOLS:
        for s in tool_metas[tool]["targets"][target_id]["samples"]:
            sid = s["sample_id"]
            min_p = min_dir / tool / target_id / s["file"]
            mm = load_structure(min_p, tool, target_id, peptide_seq, "minimized", sid)
            min_models.append(mm)
            qc = qc_by_key.get((tool, target_id, sid), {})
            records.append(
                {
                    "target_id": target_id,
                    "peptide": peptide_seq,
                    "tool": tool,
                    "sample_id": sid,
                    "file": s["file"],
                    "seed": s.get("seed"),
                    "sample_idx": s.get("sample_idx"),
                    "ranking_score": s.get("ranking_score"),
                    "ptm": s.get("ptm"),
                    "iptm": s.get("iptm"),
                    "global_plddt": s.get("global_plddt"),
                    "peptide_plddt": s.get("peptide_plddt"),
                    "pae_pep_mhc": s.get("pae_pep_mhc"),
                    "clashes_pre_2p2": qc.get("clashes_pre_2p2", 0),
                    "clashes_post_2p2": qc.get("clashes_post_2p2", 0),
                    "clashes_pre_2p0": qc.get("clashes_pre_2p0", 0),
                    "clashes_post_2p0": qc.get("clashes_post_2p0", 0),
                    "min_inter_dist_pre_A": qc.get("min_inter_dist_pre_A"),
                    "min_inter_dist_post_A": qc.get("min_inter_dist_post_A"),
                    "shift_pep_ca_A": qc.get("shift_pep_ca_A"),
                    "shift_pep_heavy_A": qc.get("shift_pep_heavy_A"),
                    "delta_energy_kj": qc.get("delta_energy_kj"),
                    "energy_final_kj": qc.get("energy_final_kj"),
                    "disulfide_bonds": qc.get("disulfide_bonds", 3),
                }
            )
    return min_models, records, tool_metas, s2_qc


def _compute_p8_microenvironment(model: PMHCModel, ref_groove_ca: np.ndarray) -> dict[str, float]:
    """Quantify P8 side-chain protrusion toward TCR and heavy-atom contacts with HLA."""
    import gemmi

    r_mat, t_vec, pep_ca_al, h_dict = extract_groove_aligned_peptide_heavy(model, ref_groove_ca)
    a1a2_ca = ref_groove_ca[:180]
    floor_ca = a1a2_ca[np.r_[3:12, 20:29, 93:103, 111:120]]
    helix_ca = a1a2_ca[np.r_[56:84, 137:175]]
    origin = np.nanmean(floor_ca, axis=0)
    z_vec = np.nanmean(helix_ca, axis=0) - origin
    z_vec /= np.linalg.norm(z_vec)

    p8_atoms = [xyz for (pos, an), xyz in h_dict.items() if pos == 8]
    p8_sc_atoms = [
        xyz for (pos, an), xyz in h_dict.items() if pos == 8 and an not in {"N", "CA", "C", "O"}
    ]
    p8_ca_z = float((pep_ca_al[7] - origin) @ z_vec)
    p8_max_z = float(max((xyz - origin) @ z_vec for xyz in p8_atoms))
    p8_sc_mean_z = (
        float(np.mean([(xyz - origin) @ z_vec for xyz in p8_sc_atoms])) if p8_sc_atoms else p8_ca_z
    )

    # Count heavy-atom contacts (< 4.2 A) between P8 and HLA heavy chain A
    st = gemmi.read_structure(str(model.path))
    m0 = st[0]
    hla_xyz = []
    hla_res_ids = []
    p8_raw_xyz = []
    for ch in m0:
        if ch.name == "A":
            for r in ch.get_polymer():
                rnum = int(r.seqid.num)
                for a in r:
                    if not a.is_hydrogen():
                        hla_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        hla_res_ids.append(rnum)
        elif ch.name == "C":
            for r in ch.get_polymer():
                if int(r.seqid.num) == 8:
                    for a in r:
                        if not a.is_hydrogen():
                            p8_raw_xyz.append([a.pos.x, a.pos.y, a.pos.z])

    hla_arr = np.asarray(hla_xyz, dtype=np.float64)
    p8_arr = np.asarray(p8_raw_xyz, dtype=np.float64)
    dists = np.linalg.norm(p8_arr[:, None, :] - hla_arr[None, :, :], axis=2)
    n_atom_contacts_4p2 = int(np.sum(dists < 4.2))
    contact_res = {hla_res_ids[j] for j in np.where(np.any(dists < 4.2, axis=0))[0]}
    min_hla_dist = float(np.min(dists))

    # Measure key pocket-rim HLA CA positions in aligned frame (T73, V76, K146, W147, V152, Q155)
    h_al = apply_transform(model.heavy_ca, r_mat, t_vec)
    return {
        "p8_ca_height_A": round(p8_ca_z, 3),
        "p8_sc_mean_height_A": round(p8_sc_mean_z, 3),
        "p8_tip_max_height_A": round(p8_max_z, 3),
        "p8_protrusion_above_ca_A": round(p8_max_z - p8_ca_z, 3),
        "p8_hla_atom_contacts_4p2A": n_atom_contacts_4p2,
        "p8_hla_res_contacts_4p2A": len(contact_res),
        "p8_hla_min_dist_A": round(min_hla_dist, 3),
        "hla_pocket_ca_73_155_norm": round(float(np.linalg.norm(h_al[72] - h_al[154])), 3),
    }


def _shared_heavy_matrix(
    heavy_dicts: list[dict[tuple[int, str], np.ndarray]],
) -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Pairwise heavy-atom RMSD across all non-mutated atoms (P1-P7, P9 + P8 backbone/CB)."""
    all_common = sorted(
        k
        for k in set.intersection(*(set(d.keys()) for d in heavy_dicts))
        if (k[0] != 8) or (k[1] in SHARED_P8_ATOMS)
    )
    arr = np.array([[d[k] for k in all_common] for d in heavy_dicts], dtype=np.float64)
    n = len(heavy_dicts)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        diff = arr[i + 1 :] - arr[i : i + 1]
        d = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=1))
        mat[i, i + 1 :] = d
        mat[i + 1 :, i] = d
    return mat, all_common


def _per_pos_rmsf_ca(ca_al: np.ndarray) -> np.ndarray:
    mean_xyz = ca_al.mean(axis=0, keepdims=True)
    return np.sqrt(np.mean(np.sum((ca_al - mean_xyz) ** 2, axis=2), axis=0))


def _per_pos_rmsf_shared_heavy(
    heavy_dicts: list[dict[tuple[int, str], np.ndarray]], shared_keys: list[tuple[int, str]]
) -> np.ndarray:
    out = np.zeros(9, dtype=np.float64)
    for pos in range(1, 10):
        pkeys = [k for k in shared_keys if k[0] == pos]
        pts = np.array([[d[k] for k in pkeys] for d in heavy_dicts], dtype=np.float64)
        mean_p = pts.mean(axis=0, keepdims=True)
        out[pos - 1] = float(np.sqrt(np.mean(np.sum((pts - mean_p) ** 2, axis=2))))
    return out


def _per_pos_cross_ca_rmsd(ca_a: np.ndarray, ca_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-position mean and SD Euclidean CA distance between two ensembles."""
    # ca_a: [Na, 9, 3], ca_b: [Nb, 9, 3]
    diff = ca_a[:, None, :, :] - ca_b[None, :, :, :]
    d = np.linalg.norm(diff, axis=3)  # [Na, Nb, 9]
    return d.mean(axis=(0, 1)), d.std(axis=(0, 1))


def run_specificity_analysis(aid_run: str, wt_run: str) -> None:
    aid_dir = Path("results") / aid_run
    wt_dir = Path("results") / wt_run
    metrics_dir = wt_dir / "metrics"
    fig_dir = wt_dir / "figures"
    align_dir = wt_dir / "alignments_png"
    chx_dir = wt_dir / "chimerax"
    chx_struct_dir = chx_dir / "aligned_structures"
    for d in (metrics_dir, fig_dir, align_dir, chx_dir, chx_struct_dir):
        d.mkdir(parents=True, exist_ok=True)

    aid_models, aid_recs, aid_metas, aid_s2 = _load_target_ensemble(aid_dir, "AID", AID_SEQ)
    wt_models, wt_recs, wt_metas, wt_s2 = _load_target_ensemble(wt_dir, "AID_WT", WT_SEQ)

    n_aid = len(aid_models)
    n_wt = len(wt_models)
    assert n_aid == 80 and n_wt == 80, f"Expected 80+80 models, got {n_aid}+{n_wt}"

    # Common HLA-A*02:01 groove coordinate frame (identical to 20261214 AID canonical groove)
    ref_groove_ca = aid_models[0].heavy_ca

    joint_models = aid_models + wt_models
    joint_recs = aid_recs + wt_recs

    # Align all 160 structures onto common groove frame
    joint_ca_al = np.zeros((n_aid + n_wt, 9, 3), dtype=np.float64)
    joint_h_dicts: list[dict[tuple[int, str], np.ndarray]] = []
    joint_heights = np.zeros((n_aid + n_wt, 9), dtype=np.float64)

    for i, m in enumerate(joint_models):
        _, _, pca, hd = extract_groove_aligned_peptide_heavy(m, ref_groove_ca)
        joint_ca_al[i] = pca
        joint_h_dicts.append(hd)
        joint_heights[i] = compute_groove_floor_heights(ref_groove_ca, pca)
        p8_info = _compute_p8_microenvironment(m, ref_groove_ca)
        joint_recs[i].update(p8_info)

    # Joint 160x160 CA matrix and Shared-Heavy matrix
    joint_ca_mat = np.zeros((160, 160), dtype=np.float64)
    for i in range(160):
        diff = joint_ca_al[i + 1 :] - joint_ca_al[i : i + 1]
        d = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=1))
        joint_ca_mat[i, i + 1 :] = d
        joint_ca_mat[i + 1 :, i] = d

    joint_sh_mat, shared_keys = _shared_heavy_matrix(joint_h_dicts)

    # Standalone AID and AID_WT matrices (including full all-heavy within each peptide)
    aid_ca_mat, aid_h_mat, aid_ca_al, aid_h_dicts = pairwise_matrices(aid_models, ref_groove_ca)
    wt_ca_mat, wt_h_mat, wt_ca_al, wt_h_dicts = pairwise_matrices(wt_models, ref_groove_ca)

    # Joint clustering (160 models)
    joint_g_ca075 = gromos_cluster(joint_ca_mat, 0.75)
    joint_g_ca050 = gromos_cluster(joint_ca_mat, 0.50)
    joint_g_sh100 = gromos_cluster(joint_sh_mat, 1.00)

    # Standalone pooled clustering (80 AID, 80 AID_WT)
    aid_g_ca075 = gromos_cluster(aid_ca_mat, 0.75)
    wt_g_ca075 = gromos_cluster(wt_ca_mat, 0.75)
    wt_g_h100 = gromos_cluster(wt_h_mat, 1.00)

    # Cross-ensemble nearest-neighbor CA distance (conformational selectivity score)
    cross_ca = joint_ca_mat[:80, 80:]  # [80 AID, 80 WT]
    cross_sh = joint_sh_mat[:80, 80:]
    aid_nn_wt_ca = cross_ca.min(axis=1)
    wt_nn_aid_ca = cross_ca.min(axis=0)
    aid_nn_wt_sh = cross_sh.min(axis=1)
    wt_nn_aid_sh = cross_sh.min(axis=0)

    # Distance of all 160 models to AID's 3 multi-sample backbone basins (C0, C1, C2)
    aid_basins = [c for c in aid_g_ca075["clusters"] if c["size"] >= 2][:3]
    for i in range(160):
        joint_recs[i]["joint_cluster_ca075"] = joint_g_ca075["labels"][i]
        joint_recs[i]["joint_cluster_ca050"] = joint_g_ca050["labels"][i]
        joint_recs[i]["joint_cluster_sh100"] = joint_g_sh100["labels"][i]
        joint_recs[i]["nn_opposite_ca_A"] = round(
            float(aid_nn_wt_ca[i] if i < 80 else wt_nn_aid_ca[i - 80]), 4
        )
        joint_recs[i]["nn_opposite_sh_A"] = round(
            float(aid_nn_wt_sh[i] if i < 80 else wt_nn_aid_sh[i - 80]), 4
        )
        for bi, bcl in enumerate(aid_basins):
            mi = bcl["medoid_idx"]
            joint_recs[i][f"dist_to_AID_C{bi}_ca_A"] = round(float(joint_ca_mat[i, mi]), 4)
        for pos in range(1, 10):
            joint_recs[i][f"height_P{pos}_A"] = round(float(joint_heights[i, pos - 1]), 3)

    df_joint = pd.DataFrame(joint_recs)
    df_joint.to_csv(metrics_dir / "joint_160_samples_metrics.csv", index=False)

    # Joint MDS (160 models in CA and Shared-Heavy space)
    mds_ca = MDS(
        n_components=2,
        metric="precomputed",
        init="classical_mds",
        n_init=1,
        random_state=42,
    ).fit_transform(joint_ca_mat)
    mds_sh = MDS(
        n_components=2,
        metric="precomputed",
        init="classical_mds",
        n_init=1,
        random_state=42,
    ).fit_transform(joint_sh_mat)

    # Per-tool summary for AID_WT AND direct AID vs AID_WT comparison per tool
    tool_comp_rows: list[dict[str, Any]] = []
    wt_summary_rows: list[dict[str, Any]] = []
    tool_med0_idx: dict[tuple[str, str], int] = {}

    for tool in TOOLS:
        aid_idxs = [i for i in range(80) if joint_recs[i]["tool"] == tool]
        wt_idxs = [i for i in range(80, 160) if joint_recs[i]["tool"] == tool]
        wt_local = [i - 80 for i in wt_idxs]

        # Standalone clusters for AID and WT
        ca_aid_t = aid_ca_mat[np.ix_(aid_idxs, aid_idxs)]
        ca_wt_t = wt_ca_mat[np.ix_(wt_local, wt_local)]
        h_wt_t = wt_h_mat[np.ix_(wt_local, wt_local)]

        g_aid_t = gromos_cluster(ca_aid_t, 0.75)
        g_wt_ca050 = gromos_cluster(ca_wt_t, 0.50)
        g_wt_ca075 = gromos_cluster(ca_wt_t, 0.75)
        g_wt_h100 = gromos_cluster(h_wt_t, 1.00)
        g_wt_h125 = gromos_cluster(h_wt_t, 1.25)

        aid_med_g = aid_idxs[g_aid_t["clusters"][0]["medoid_idx"]]
        wt_med_g = wt_idxs[g_wt_ca075["clusters"][0]["medoid_idx"]]
        tool_med0_idx[("AID", tool)] = aid_med_g
        tool_med0_idx[("AID_WT", tool)] = wt_med_g

        med_ca_d, med_per_pos = ca_rmsd(joint_ca_al[aid_med_g], joint_ca_al[wt_med_g])
        med_sh_d = float(joint_sh_mat[aid_med_g, wt_med_g])
        cross_t_ca = joint_ca_mat[np.ix_(aid_idxs, wt_idxs)]
        cross_t_sh = joint_sh_mat[np.ix_(aid_idxs, wt_idxs)]

        rmsf_wt_ca = _per_pos_rmsf_ca(joint_ca_al[wt_idxs])
        rmsf_aid_ca = _per_pos_rmsf_ca(joint_ca_al[aid_idxs])
        tri_wt = np.triu_indices(len(wt_local), k=1)

        wt_summary_rows.append(
            {
                "target_id": "AID_WT",
                "tool": tool,
                "n_models": len(wt_local),
                "mean_pair_ca_A": round(float(ca_wt_t[tri_wt].mean()), 4),
                "max_pair_ca_A": round(float(ca_wt_t[tri_wt].max()), 4),
                "mean_pair_heavy_A": round(float(h_wt_t[tri_wt].mean()), 4),
                "max_pair_heavy_A": round(float(h_wt_t[tri_wt].max()), 4),
                "mean_pep_rmsf_ca_A": round(float(rmsf_wt_ca.mean()), 4),
                "max_pep_rmsf_ca_A": round(float(rmsf_wt_ca.max()), 4),
                "peak_rmsf_pos": f"P{int(np.argmax(rmsf_wt_ca)) + 1}",
                "n_cl_ca_0p50": g_wt_ca050["n_clusters"],
                "n_cl_ca_0p75": g_wt_ca075["n_clusters"],
                "top1_frac_ca_0p75": g_wt_ca075["top1_frac"],
                "n_cl_h_1p00": g_wt_h100["n_clusters"],
                "n_cl_h_1p25": g_wt_h125["n_clusters"],
                "entropy_h_1p00": g_wt_h100["entropy"],
                "medoid_c0_sample": joint_recs[wt_med_g]["sample_id"],
            }
        )

        sub_aid = df_joint[(df_joint["target_id"] == "AID") & (df_joint["tool"] == tool)]
        sub_wt = df_joint[(df_joint["target_id"] == "AID_WT") & (df_joint["tool"] == tool)]
        tool_comp_rows.append(
            {
                "tool": tool,
                "aid_medoid_c0": joint_recs[aid_med_g]["sample_id"],
                "wt_medoid_c0": joint_recs[wt_med_g]["sample_id"],
                "medoid_vs_medoid_ca_A": round(float(med_ca_d), 4),
                "medoid_vs_medoid_shared_heavy_A": round(med_sh_d, 4),
                "cross_ens_mean_ca_A": round(float(cross_t_ca.mean()), 4),
                "cross_ens_min_ca_A": round(float(cross_t_ca.min()), 4),
                "cross_ens_mean_shared_heavy_A": round(float(cross_t_sh.mean()), 4),
                "aid_max_rmsf_ca_A": round(float(rmsf_aid_ca.max()), 4),
                "wt_max_rmsf_ca_A": round(float(rmsf_wt_ca.max()), 4),
                "aid_mean_plddt": round(float(sub_aid["peptide_plddt"].dropna().mean()), 2),
                "wt_mean_plddt": round(float(sub_wt["peptide_plddt"].dropna().mean()), 2),
                "aid_mean_iptm": round(float(sub_aid["iptm"].dropna().mean()), 4),
                "wt_mean_iptm": round(float(sub_wt["iptm"].dropna().mean()), 4),
                "aid_p8_tip_height_A": round(float(sub_aid["p8_tip_max_height_A"].mean()), 3),
                "wt_p8_tip_height_A": round(float(sub_wt["p8_tip_max_height_A"].mean()), 3),
                "aid_p8_hla_contacts": round(float(sub_aid["p8_hla_atom_contacts_4p2A"].mean()), 2),
                "wt_p8_hla_contacts": round(float(sub_wt["p8_hla_atom_contacts_4p2A"].mean()), 2),
                "medoid_per_pos_ca_A": json.dumps([round(float(x), 3) for x in med_per_pos]),
            }
        )

    df_wt_sum = pd.DataFrame(wt_summary_rows)
    df_wt_sum.to_csv(metrics_dir / "aid_wt_heterogeneity_by_tool.csv", index=False)
    df_tool_comp = pd.DataFrame(tool_comp_rows)
    df_tool_comp.to_csv(metrics_dir / "aid_vs_aidwt_by_tool.csv", index=False)

    # Joint 0.75 A CA clusters breakdown (AID vs AID_WT enrichment)
    joint_cl_rows: list[dict[str, Any]] = []
    for cl in joint_g_ca075["clusters"]:
        members = cl["members"]
        aid_m = [i for i in members if i < 80]
        wt_m = [i for i in members if i >= 80]
        mi = cl["medoid_idx"]
        row: dict[str, Any] = {
            "joint_cluster_id": cl["cluster_id"],
            "total_n": cl["size"],
            "aid_n": len(aid_m),
            "aid_pct": round(100.0 * len(aid_m) / 80.0, 2),
            "wt_n": len(wt_m),
            "wt_pct": round(100.0 * len(wt_m) / 80.0, 2),
            "aid_enrichment_diff_pct": round(100.0 * (len(aid_m) - len(wt_m)) / 80.0, 2),
            "medoid_target": joint_recs[mi]["target_id"],
            "medoid_tool": joint_recs[mi]["tool"],
            "medoid_sample": joint_recs[mi]["sample_id"],
            "mean_intra_ca_A": cl["mean_intra_rmsd"],
            "p5_height_A": round(float(joint_heights[mi, 4]), 2),
            "p6_height_A": round(float(joint_heights[mi, 5]), 2),
            "p7_height_A": round(float(joint_heights[mi, 6]), 2),
            "p8_height_A": round(float(joint_heights[mi, 7]), 2),
        }
        for t in TOOLS:
            row[f"aid_{t}_n"] = sum(1 for i in aid_m if joint_recs[i]["tool"] == t)
            row[f"wt_{t}_n"] = sum(1 for i in wt_m if joint_recs[i]["tool"] == t)
        joint_cl_rows.append(row)
    df_joint_cl = pd.DataFrame(joint_cl_rows)
    df_joint_cl.to_csv(metrics_dir / "joint_clusters_ca075.csv", index=False)

    # Joint 1.00 A Shared-Heavy clusters breakdown
    joint_sh_rows: list[dict[str, Any]] = []
    for cl in joint_g_sh100["clusters"]:
        members = cl["members"]
        aid_m = [i for i in members if i < 80]
        wt_m = [i for i in members if i >= 80]
        mi = cl["medoid_idx"]
        joint_sh_rows.append(
            {
                "joint_sh_cluster_id": cl["cluster_id"],
                "total_n": cl["size"],
                "aid_n": len(aid_m),
                "aid_pct": round(100.0 * len(aid_m) / 80.0, 2),
                "wt_n": len(wt_m),
                "wt_pct": round(100.0 * len(wt_m) / 80.0, 2),
                "medoid_target": joint_recs[mi]["target_id"],
                "medoid_tool": joint_recs[mi]["tool"],
                "medoid_sample": joint_recs[mi]["sample_id"],
                "mean_intra_sh_A": cl["mean_intra_rmsd"],
            }
        )
    df_joint_sh = pd.DataFrame(joint_sh_rows)
    df_joint_sh.to_csv(metrics_dir / "joint_clusters_shared_heavy_1p00.csv", index=False)

    # Projection of AID_WT models onto AID's 3 backbone basins (C0, C1, C2)
    basin_proj_rows: list[dict[str, Any]] = []
    for bi, bcl in enumerate(aid_basins):
        mi = bcl["medoid_idx"]
        aid_in = int(np.sum(joint_ca_mat[:80, mi] <= 0.75))
        wt_in = int(np.sum(joint_ca_mat[80:, mi] <= 0.75))
        aid_in05 = int(np.sum(joint_ca_mat[:80, mi] <= 0.50))
        wt_in05 = int(np.sum(joint_ca_mat[80:, mi] <= 0.50))
        basin_proj_rows.append(
            {
                "aid_basin_id": f"C{bi}",
                "aid_cluster_size": bcl["size"],
                "medoid_tool": joint_recs[mi]["tool"],
                "medoid_sample": joint_recs[mi]["sample_id"],
                "aid_within_0p75A_n": aid_in,
                "wt_within_0p75A_n": wt_in,
                "aid_within_0p50A_n": aid_in05,
                "wt_within_0p50A_n": wt_in05,
                "wt_min_dist_A": round(float(joint_ca_mat[80:, mi].min()), 4),
                "wt_median_dist_A": round(float(np.median(joint_ca_mat[80:, mi])), 4),
                "aid_median_dist_A": round(float(np.median(joint_ca_mat[:80, mi])), 4),
                "p5_height_A": round(float(joint_heights[mi, 4]), 2),
                "p6_height_A": round(float(joint_heights[mi, 5]), 2),
                "p7_height_A": round(float(joint_heights[mi, 6]), 2),
            }
        )
    df_basin_proj = pd.DataFrame(basin_proj_rows)
    df_basin_proj.to_csv(metrics_dir / "aid_basin_projection_vs_wt.csv", index=False)

    # Per-residue summary table (P1-P9)
    rmsf_aid_ca_pool = _per_pos_rmsf_ca(joint_ca_al[:80])
    rmsf_wt_ca_pool = _per_pos_rmsf_ca(joint_ca_al[80:])
    rmsf_aid_sh_pool = _per_pos_rmsf_shared_heavy(joint_h_dicts[:80], shared_keys)
    rmsf_wt_sh_pool = _per_pos_rmsf_shared_heavy(joint_h_dicts[80:], shared_keys)
    cross_pos_mean, cross_pos_sd = _per_pos_cross_ca_rmsd(joint_ca_al[:80], joint_ca_al[80:])
    aid_h_mean = joint_heights[:80].mean(axis=0)
    aid_h_sd = joint_heights[:80].std(axis=0)
    wt_h_mean = joint_heights[80:].mean(axis=0)
    wt_h_sd = joint_heights[80:].std(axis=0)

    per_pos_rows = []
    for p in range(9):
        per_pos_rows.append(
            {
                "pos": p + 1,
                "aid_aa": AID_SEQ[p],
                "wt_aa": WT_SEQ[p],
                "is_mutated": AID_SEQ[p] != WT_SEQ[p],
                "cross_ca_mean_A": round(float(cross_pos_mean[p]), 3),
                "cross_ca_sd_A": round(float(cross_pos_sd[p]), 3),
                "aid_ca_rmsf_A": round(float(rmsf_aid_ca_pool[p]), 3),
                "wt_ca_rmsf_A": round(float(rmsf_wt_ca_pool[p]), 3),
                "aid_shared_heavy_rmsf_A": round(float(rmsf_aid_sh_pool[p]), 3),
                "wt_shared_heavy_rmsf_A": round(float(rmsf_wt_sh_pool[p]), 3),
                "aid_height_mean_A": round(float(aid_h_mean[p]), 3),
                "aid_height_sd_A": round(float(aid_h_sd[p]), 3),
                "wt_height_mean_A": round(float(wt_h_mean[p]), 3),
                "wt_height_sd_A": round(float(wt_h_sd[p]), 3),
                "delta_height_aid_minus_wt_A": round(float(aid_h_mean[p] - wt_h_mean[p]), 3),
            }
        )
    df_per_pos = pd.DataFrame(per_pos_rows)
    df_per_pos.to_csv(metrics_dir / "per_residue_aid_vs_wt.csv", index=False)

    # Cost and runtime summary for the AID_WT run
    s1_cost_sum: dict[str, Any] = {}
    s1_total_usd = 0.0
    s1_max_wall = 0.0
    for t in TOOLS:
        m = wt_metas[t]
        cost_t = float(m.get("estimated_cost_usd", 0.0))
        sum_g = float(m.get("elapsed_sec", 0.0))
        max_w = float(m.get("max_worker_sec", sum_g))
        s1_cost_sum[t] = {
            "n_workers": int(m.get("n_workers", 1)),
            "sum_gpu_sec": round(sum_g, 2),
            "max_worker_sec": round(max_w, 2),
            "cost_usd": round(cost_t, 4),
        }
        s1_total_usd += cost_t
        s1_max_wall = max(s1_max_wall, max_w)
    s2_cost = float(wt_s2.get("estimated_cost_usd", 0.0))
    cost_payload = {
        "run_name": wt_run,
        "target_id": "AID_WT",
        "n_raw_models": 80,
        "n_min_models": 80,
        "stage1_by_tool": s1_cost_sum,
        "stage1_total_cost_usd": round(s1_total_usd, 4),
        "stage1_parallel_wall_sec": round(s1_max_wall, 2),
        "stage2_openmm": {
            "n_workers": wt_s2.get("n_workers"),
            "sum_gpu_sec": wt_s2.get("sum_gpu_sec"),
            "max_worker_sec": wt_s2.get("max_worker_sec"),
            "cost_usd": round(s2_cost, 4),
        },
        "grand_total_cost_usd": round(s1_total_usd + s2_cost, 4),
    }
    (metrics_dir / "cost_and_runtime_summary.json").write_text(
        json.dumps(cost_payload, indent=2), encoding="utf-8"
    )

    # =========================================================================
    # FIGURE 1: JOINT 160-MODEL LANDSCAPE & CLUSTER ENRICHMENT (AID vs AID_WT)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)
    for col_i, (xy, title_s) in enumerate(
        [
            (mds_ca, "A. Joint Backbone Landscape (160 Models, Cα MDS)"),
            (mds_sh, "B. Joint Non-Mutated Surface (Shared Heavy MDS)"),
        ]
    ):
        ax = axes[col_i]
        for tool in TOOLS:
            c = TOOL_COLORS[tool]
            mk = TOOL_MARKERS[tool]
            a_idx = [i for i in range(80) if joint_recs[i]["tool"] == tool]
            w_idx = [i for i in range(80, 160) if joint_recs[i]["tool"] == tool]
            ax.scatter(
                xy[a_idx, 0],
                xy[a_idx, 1],
                color=c,
                marker=mk,
                s=52,
                alpha=0.88,
                edgecolors="#111827",
                linewidths=0.5,
                label=f"{TOOL_LABELS[tool]} — AID (P8-F)",
                zorder=4,
            )
            ax.scatter(
                xy[w_idx, 0],
                xy[w_idx, 1],
                facecolors="white",
                edgecolors=c,
                marker=mk,
                s=56,
                alpha=0.92,
                linewidths=1.5,
                label=f"{TOOL_LABELS[tool]} — AID_WT (P8-S)",
                zorder=3,
            )
        # Annotate top joint CA basins on panel A
        if col_i == 0:
            for cl in joint_g_ca075["clusters"][:5]:
                if cl["size"] < 3:
                    continue
                mi = cl["medoid_idx"]
                a_n = sum(1 for m in cl["members"] if m < 80)
                w_n = sum(1 for m in cl["members"] if m >= 80)
                ax.scatter(
                    [xy[mi, 0]],
                    [xy[mi, 1]],
                    marker="*",
                    s=270,
                    color="#FACC15",
                    edgecolors="#111827",
                    linewidths=1.1,
                    zorder=9,
                )
                ax.annotate(
                    f"J{cl['cluster_id']}\n(AID:{a_n}, WT:{w_n})",
                    (xy[mi, 0], xy[mi, 1]),
                    xytext=(6, 6),
                    textcoords="offset points",
                    fontsize=7.6,
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "fc": "white",
                        "ec": "#374151",
                        "alpha": 0.9,
                    },
                    zorder=10,
                )
        ax.set_xlabel("MDS Coordinate 1 (Å)")
        ax.set_ylabel("MDS Coordinate 2 (Å)")
        ax.set_title(title_s)
        if col_i == 0:
            x0, x1 = ax.get_xlim()
            ax.set_xlim(x0, x1 + 0.22 * (x1 - x0))
            ax.legend(fontsize=6.7, loc="best", ncol=1, framealpha=0.92)
        ax.grid(alpha=0.25)

    # Panel C: Joint 0.75 A CA cluster populations (AID vs AID_WT side-by-side)
    ax2 = axes[2]
    top_jc = df_joint_cl.head(6)
    jx = np.arange(len(top_jc))
    bw = 0.36
    b_aid = ax2.bar(
        jx - bw / 2,
        top_jc["aid_n"],
        width=bw,
        color="#DC2626",
        edgecolor="#111827",
        linewidth=0.7,
        label="AID Mutant (P8-Phe, n=80)",
    )
    b_wt = ax2.bar(
        jx + bw / 2,
        top_jc["wt_n"],
        width=bw,
        color="#64748B",
        edgecolor="#111827",
        linewidth=0.7,
        label="AID_WT Self (P8-Ser, n=80)",
    )
    for bar in b_aid:
        h = int(bar.get_height())
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.9,
            f"{h}\n({100 * h / 80:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#991B1B",
            fontweight="bold",
        )
    for bar in b_wt:
        h = int(bar.get_height())
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.9,
            f"{h}\n({100 * h / 80:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#334155",
            fontweight="bold",
        )
    ax2.set_xticks(jx)
    ax2.set_xticklabels([f"J{int(c)}" for c in top_jc["joint_cluster_id"]], fontsize=9)
    ax2.set_xlabel("Joint 0.75 Å Cα Conformational Basin")
    ax2.set_ylabel("# Models in Basin (out of 80 per peptide)")
    ax2.set_title("C. Conformational Basin Occupancy: AID vs AID_WT")
    ax2.set_ylim(0, max(float(top_jc["aid_n"].max()), float(top_jc["wt_n"].max())) * 1.24 + 4)
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Figure 1. Joint Conformational Landscape & Basin Occupancy: Mutant AID (AIDAALTFV) "
        "vs Wild-Type AID_WT (AIDAALTSV)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "fig01_aid_vs_aidwt_joint_landscape.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: PER-RESIDUE CA SHIFT, RMSF COMPARISON, AND TCR-FACING BULGE
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=300)
    pos_x = np.arange(1, 10)
    pos_lbls = [
        f"P{i}\n{AID_SEQ[i - 1]}/{WT_SEQ[i - 1]}"
        if AID_SEQ[i - 1] != WT_SEQ[i - 1]
        else f"P{i}\n{AID_SEQ[i - 1]}"
        for i in range(1, 10)
    ]

    # Panel A: Per-residue AID vs AID_WT medoid CA shift per tool + pooled cross-mean
    ax0 = axes[0]
    for row in tool_comp_rows:
        t = row["tool"]
        per_p = json.loads(row["medoid_per_pos_ca_A"])
        ax0.plot(
            pos_x,
            per_p,
            color=TOOL_COLORS[t],
            marker=TOOL_MARKERS[t],
            lw=2.1,
            ms=6.0,
            label=f"{TOOL_LABELS[t]} c0 vs c0",
        )
    ax0.plot(
        pos_x,
        cross_pos_mean,
        color="#111827",
        ls="--",
        lw=2.0,
        marker="o",
        ms=4.5,
        label="All-pairs mean (80×80)",
    )
    ax0.axvspan(7.55, 8.45, color="#FEE2E2", alpha=0.55, zorder=0, label="Mutated P8 (F vs S)")
    ax0.set_xticks(pos_x)
    ax0.set_xticklabels(pos_lbls, fontsize=8.3)
    ax0.set_ylabel("AID vs AID_WT Cα Displacement (Å)")
    ax0.set_title("A. Per-Residue Backbone Shift (AID vs AID_WT)")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=7.3, loc="upper left")

    # Panel B: Per-residue RMSF (CA and Shared-Heavy) comparing AID vs AID_WT
    ax1 = axes[1]
    ax1.plot(
        pos_x,
        rmsf_aid_ca_pool,
        color="#DC2626",
        marker="o",
        lw=2.3,
        ms=6.0,
        label="AID Cα RMSF (n=80)",
    )
    ax1.plot(
        pos_x,
        rmsf_wt_ca_pool,
        color="#475569",
        marker="s",
        ls="--",
        lw=2.2,
        ms=5.8,
        label="AID_WT Cα RMSF (n=80)",
    )
    ax1.plot(
        pos_x,
        rmsf_aid_sh_pool,
        color="#F97316",
        marker="^",
        lw=1.9,
        ms=5.5,
        alpha=0.88,
        label="AID Shared-Heavy RMSF",
    )
    ax1.plot(
        pos_x,
        rmsf_wt_sh_pool,
        color="#0284C7",
        marker="v",
        ls=":",
        lw=2.0,
        ms=5.5,
        alpha=0.88,
        label="AID_WT Shared-Heavy RMSF",
    )
    ax1.axvspan(7.55, 8.45, color="#FEE2E2", alpha=0.45, zorder=0)
    ax1.set_xticks(pos_x)
    ax1.set_xticklabels(pos_lbls, fontsize=8.3)
    ax1.set_ylabel("Pooled Ensemble RMSF (Å)")
    ax1.set_title("B. Conformational Plasticity: AID vs AID_WT")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.4, loc="upper left")

    # Panel C: TCR-facing protrusion height above groove floor (CA + P8 side-chain tip!)
    ax2 = axes[2]
    ax2.plot(
        pos_x,
        aid_h_mean,
        color="#DC2626",
        marker="o",
        lw=2.3,
        ms=6.0,
        label="AID Cα Height (mean ± SD)",
    )
    ax2.fill_between(
        pos_x, aid_h_mean - aid_h_sd, aid_h_mean + aid_h_sd, color="#DC2626", alpha=0.14
    )
    ax2.plot(
        pos_x,
        wt_h_mean,
        color="#475569",
        marker="s",
        ls="--",
        lw=2.2,
        ms=5.6,
        label="AID_WT Cα Height (mean ± SD)",
    )
    ax2.fill_between(pos_x, wt_h_mean - wt_h_sd, wt_h_mean + wt_h_sd, color="#475569", alpha=0.12)
    # Overlay P8 side-chain max tip protrusion!
    aid_p8_tip = float(df_joint[df_joint["target_id"] == "AID"]["p8_tip_max_height_A"].mean())
    aid_p8_tip_sd = float(df_joint[df_joint["target_id"] == "AID"]["p8_tip_max_height_A"].std())
    wt_p8_tip = float(df_joint[df_joint["target_id"] == "AID_WT"]["p8_tip_max_height_A"].mean())
    wt_p8_tip_sd = float(df_joint[df_joint["target_id"] == "AID_WT"]["p8_tip_max_height_A"].std())
    ax2.errorbar(
        [7.92],
        [aid_p8_tip],
        yerr=[aid_p8_tip_sd],
        fmt="*",
        ms=13,
        color="#B91C1C",
        ecolor="#B91C1C",
        capsize=4,
        label=f"AID P8-Phe Tip ({aid_p8_tip:.1f} Å)",
        zorder=8,
    )
    ax2.errorbar(
        [8.08],
        [wt_p8_tip],
        yerr=[wt_p8_tip_sd],
        fmt="P",
        ms=9.5,
        color="#1E293B",
        ecolor="#1E293B",
        capsize=4,
        label=f"AID_WT P8-Ser Tip ({wt_p8_tip:.1f} Å)",
        zorder=8,
    )
    ax2.axvspan(7.55, 8.45, color="#FEE2E2", alpha=0.45, zorder=0)
    ax2.set_xticks(pos_x)
    ax2.set_xticklabels(pos_lbls, fontsize=8.3)
    ax2.set_ylabel("Height Above HLA β-Sheet Floor Toward TCR (Å)")
    ax2.set_title("C. TCR-Facing Elevation Profile & P8 Side-Chain Tip")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.2, loc="lower left")

    fig.suptitle(
        "Figure 2. Per-Residue Backbone Shifts, Plasticity (RMSF), and TCR-Facing Geometry "
        "(AID vs AID_WT)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "fig02_per_residue_shift_rmsf_and_bulge.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: BASIN SELECTIVITY, MEDOID DIVERGENCE HEATMAP & P8 MICROENVIRONMENT
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)

    # Panel A: Projection onto AID basins C0, C1, C2 (distance distributions)
    ax0 = axes[0]
    bx = np.arange(len(aid_basins))
    for bi in range(len(aid_basins)):
        col_k = f"dist_to_AID_C{bi}_ca_A"
        v_aid = df_joint[df_joint["target_id"] == "AID"][col_k].to_numpy(dtype=float)
        v_wt = df_joint[df_joint["target_id"] == "AID_WT"][col_k].to_numpy(dtype=float)
        parts_a = ax0.violinplot([v_aid], positions=[bi - 0.18], widths=0.32, showmedians=True)
        for pc in parts_a["bodies"]:
            pc.set_facecolor("#DC2626")
            pc.set_alpha(0.60)
        parts_a["cmedians"].set_color("#7F1D1D")
        parts_w = ax0.violinplot([v_wt], positions=[bi + 0.18], widths=0.32, showmedians=True)
        for pc in parts_w["bodies"]:
            pc.set_facecolor("#64748B")
            pc.set_alpha(0.60)
        parts_w["cmedians"].set_color("#0F172A")
        n_a_hit = int(np.sum(v_aid <= 0.75))
        n_w_hit = int(np.sum(v_wt <= 0.75))
        ax0.text(
            bi,
            max(float(v_aid.max()), float(v_wt.max())) + 0.08,
            f"≤0.75Å:\nAID {n_a_hit}/80 | WT {n_w_hit}/80",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )
    ax0.axhline(0.75, color="#0F172A", ls="--", lw=1.2, label="Basin Cutoff (0.75 Å Cα)")
    ax0.plot([], [], color="#DC2626", lw=6, alpha=0.6, label="AID (P8-Phe)")
    ax0.plot([], [], color="#64748B", lw=6, alpha=0.6, label="AID_WT (P8-Ser)")
    ax0.set_xticks(bx)
    ax0.set_xticklabels(
        [f"AID C{i}\n({aid_basins[i]['size']}/80)" for i in range(len(aid_basins))], fontsize=8.5
    )
    ax0.set_ylabel("Peptide Cα RMSD to AID Basin Medoid (Å)")
    ax0.set_title("A. Do AID_WT Models Populate AID Basins C0/C1/C2?")
    ax0.set_ylim(0, ax0.get_ylim()[1] * 1.16)
    ax0.legend(fontsize=7.6, loc="lower right")
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: 8x8 Pairwise CA RMSD heatmap across all 4 tools' AID c0 & AID_WT c0 medoids
    ax1 = axes[1]
    short_lbl = {
        "boltz2_xray": "B2-Xray",
        "boltz2_md": "B2-MD",
        "protenix": "Protenix",
        "esmfold2": "ESMFold2",
    }
    rep_idxs = [tool_med0_idx[("AID", t)] for t in TOOLS] + [
        tool_med0_idx[("AID_WT", t)] for t in TOOLS
    ]
    rep_lbls = [f"AID {short_lbl[t]}" for t in TOOLS] + [f"WT {short_lbl[t]}" for t in TOOLS]
    d_sub = joint_ca_mat[np.ix_(rep_idxs, rep_idxs)]
    vmax_hm = max(1.5, float(np.max(d_sub)))
    im = ax1.imshow(d_sub, cmap="YlOrRd", vmin=0.0, vmax=vmax_hm)
    for r_i in range(len(rep_idxs)):
        for c_i in range(len(rep_idxs)):
            v = d_sub[r_i, c_i]
            ax1.text(
                c_i,
                r_i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7.8,
                color="white" if v > 0.55 * vmax_hm else "#111827",
                fontweight="bold" if r_i != c_i else "normal",
            )
    ax1.axhline(3.5, color="#111827", lw=1.6)
    ax1.axvline(3.5, color="#111827", lw=1.6)
    ax1.set_xticks(np.arange(len(rep_lbls)))
    ax1.set_xticklabels(rep_lbls, rotation=32, ha="right", fontsize=8.0)
    ax1.set_yticks(np.arange(len(rep_lbls)))
    ax1.set_yticklabels(rep_lbls, fontsize=8.0)
    ax1.set_title("B. Per-Tool Medoid Cα RMSD Matrix (AID vs AID_WT, Å)")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Peptide Cα RMSD (Å)")

    # Panel C: Direct P8-Phe vs P8-Ser biophysical signature (tip protrusion vs HLA contacts)
    ax2 = axes[2]
    for tool in TOOLS:
        col = TOOL_COLORS[tool]
        mk = TOOL_MARKERS[tool]
        sa = df_joint[(df_joint["target_id"] == "AID") & (df_joint["tool"] == tool)]
        sw = df_joint[(df_joint["target_id"] == "AID_WT") & (df_joint["tool"] == tool)]
        ax2.scatter(
            sa["p8_hla_atom_contacts_4p2A"],
            sa["p8_tip_max_height_A"],
            color=col,
            marker=mk,
            s=48,
            alpha=0.88,
            edgecolors="#111827",
            linewidths=0.5,
            label=f"{short_lbl[tool]} (AID)",
        )
        ax2.scatter(
            sw["p8_hla_atom_contacts_4p2A"],
            sw["p8_tip_max_height_A"],
            facecolors="white",
            edgecolors=col,
            marker=mk,
            s=52,
            alpha=0.92,
            linewidths=1.4,
            label=f"{short_lbl[tool]} (WT)",
        )
    ax2.axhline(14.6, color="#991B1B", ls=":", lw=1.1, alpha=0.75)
    ax2.set_xlabel("P8 ↔ HLA Heavy-Atom Contacts (< 4.2 Å)")
    ax2.set_ylabel("P8 Side-Chain Max Tip Height Toward TCR (Å)")
    ax2.set_title("C. Direct P8 Neoantigen Epitope Signature (Phe vs Ser)")
    ax2.set_ylim(12.45, 16.15)
    ax2.grid(alpha=0.25)
    ax2.legend(
        fontsize=6.9, loc="center right", bbox_to_anchor=(0.99, 0.54), ncol=2, framealpha=0.92
    )

    fig.suptitle(
        "Figure 3. Conformational Selectivity Across AID Basins, Medoid Divergence, "
        "and Direct P8 Microenvironment",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(fig_dir / "fig03_basin_selectivity_and_p8_microenv.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: AID_WT STANDALONE HETEROGENEITY, STAGE 2 QC, AND MODAL COST
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300)
    tx = np.arange(len(TOOLS))
    # Panel A: Intra-tool heterogeneity AID vs AID_WT (mean pairwise CA & heavy)
    aid_pair_ca = []
    wt_pair_ca = []
    for t in TOOLS:
        ai = [i for i in range(80) if joint_recs[i]["tool"] == t]
        wi = [i - 80 for i in range(80, 160) if joint_recs[i]["tool"] == t]
        tri = np.triu_indices(20, k=1)
        aid_pair_ca.append(float(aid_ca_mat[np.ix_(ai, ai)][tri].mean()))
        wt_pair_ca.append(float(wt_ca_mat[np.ix_(wi, wi)][tri].mean()))
    axes[0].bar(
        tx - 0.18,
        aid_pair_ca,
        width=0.35,
        color="#DC2626",
        edgecolor="#111827",
        label="AID Mean Pair Cα",
    )
    axes[0].bar(
        tx + 0.18,
        wt_pair_ca,
        width=0.35,
        color="#64748B",
        edgecolor="#111827",
        label="AID_WT Mean Pair Cα",
    )
    for i_b, (va, vw) in enumerate(zip(aid_pair_ca, wt_pair_ca, strict=True)):
        axes[0].text(i_b - 0.18, va + 0.02, f"{va:.2f}", ha="center", va="bottom", fontsize=7.6)
        axes[0].text(i_b + 0.18, vw + 0.02, f"{vw:.2f}", ha="center", va="bottom", fontsize=7.6)
    axes[0].set_xticks(tx)
    axes[0].set_xticklabels([TOOL_LABELS[t] for t in TOOLS], rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Mean Intra-Tool Pairwise Peptide Cα RMSD (Å)")
    axes[0].set_title("A. Ensemble Spread by Predictor (AID vs AID_WT)")
    axes[0].set_ylim(0, max(aid_pair_ca + wt_pair_ca) * 1.25)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Stage 2 OpenMM QC on AID_WT (80 models)
    df_wt_only = df_joint[df_joint["target_id"] == "AID_WT"]
    for t in TOOLS:
        sub = df_wt_only[df_wt_only["tool"] == t]
        axes[1].scatter(
            sub["shift_pep_heavy_A"],
            sub["delta_energy_kj"] / 1000.0,
            color=TOOL_COLORS[t],
            marker=TOOL_MARKERS[t],
            s=45,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.4,
            label=f"{TOOL_LABELS[t]} (post2.2={int(sub['clashes_post_2p2'].sum())})",
        )
    axes[1].axvline(0.75, color="#991B1B", ls=":", lw=1.1, label="Shift Flag (0.75 Å)")
    axes[1].set_xlabel("Peptide All-Heavy Shift Raw → Min (Å)")
    axes[1].set_ylabel("OpenMM ΔPotential Energy (10³ kJ/mol)")
    axes[1].set_title("B. AID_WT Stage 2 OpenMM Minimization QC (80 Models)")
    axes[1].legend(fontsize=7.4, loc="lower right")
    axes[1].grid(alpha=0.25)

    # Panel C: Measured Modal Cost for AID_WT
    c_lbls = [TOOL_LABELS[t] for t in TOOLS] + ["Stage 2\nOpenMM (80)"]
    c_cols = [TOOL_COLORS[t] for t in TOOLS] + ["#4B5563"]
    c_usd = [s1_cost_sum[t]["cost_usd"] for t in TOOLS] + [s2_cost]
    cx = np.arange(len(c_lbls))
    bars = axes[2].bar(cx, c_usd, color=c_cols, edgecolor="#111827", linewidth=0.7)
    for b in bars:
        axes[2].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.008,
            f"${b.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels(c_lbls, rotation=20, ha="right", fontsize=8.3)
    axes[2].set_ylabel("Measured Modal Compute Cost (USD)")
    axes[2].set_title(f"C. AID_WT Run Spend (Total = ${s1_total_usd + s2_cost:.2f} USD)")
    axes[2].set_ylim(0, max(c_usd) * 1.28)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_aidwt_heterogeneity_qc_and_cost.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # 3D PYMOL ALIGNMENT & UCSF CHIMERAX SCRIPTS
    # =========================================================================
    # Align key representative structures into chimerax/aligned_structures/
    # 1) All 4 tool c0 medoids for AID and AID_WT + top joint basins + AID C0/C1/C2
    aligned_paths: dict[str, Path] = {}

    def _stage_rep(key: str, global_idx: int) -> Path:
        out_p = chx_struct_dir / f"{key}.cif"
        _write_aligned_cif(
            joint_models[global_idx].path, ref_groove_ca, joint_models[global_idx], out_p
        )
        aligned_paths[key] = out_p
        return out_p

    for bi, bcl in enumerate(aid_basins):
        _stage_rep(f"AID_C{bi}", bcl["medoid_idx"])
    wt_basins = [c for c in wt_g_ca075["clusters"] if c["size"] >= 2][:3]
    for bi, bcl in enumerate(wt_basins):
        _stage_rep(f"AID_WT_C{bi}", 80 + bcl["medoid_idx"])
    for t in TOOLS:
        _stage_rep(f"AID_{t}_c0", tool_med0_idx[("AID", t)])
        _stage_rep(f"AID_WT_{t}_c0", tool_med0_idx[("AID_WT", t)])

    # Render 1: Consensus & Alternate Basins (AID C0/C1/C2 vs AID_WT C0/C1)
    # Distinct colors: AID C0 = Crimson (#DC2626), AID C1 = Cyan (#06B6D4), AID C2 = Amber (#D97706)
    # AID_WT C0 = Slate Navy (#1E293B), AID_WT C1 = Teal-Green (#16A34A)
    basin_specs = [
        ("AID_C0", f"AID C0 ({aid_basins[0]['size']}/80, P8-Phe)", "#DC2626", [0.86, 0.15, 0.15]),
        (
            "AID_WT_C0",
            f"AID_WT C0 ({wt_basins[0]['size']}/80, P8-Ser)",
            "#1E293B",
            [0.12, 0.16, 0.23],
        ),
    ]
    if len(aid_basins) > 1:
        basin_specs.append(
            ("AID_C1", f"AID C1 ({aid_basins[1]['size']}/80, P6-up)", "#06B6D4", [0.02, 0.71, 0.83])
        )
    if len(aid_basins) > 2:
        basin_specs.append(
            (
                "AID_C2",
                f"AID C2 ({aid_basins[2]['size']}/80, P5-flat)",
                "#D97706",
                [0.85, 0.47, 0.02],
            )
        )
    if len(wt_basins) > 1:
        basin_specs.append(
            (
                "AID_WT_C1",
                f"AID_WT C1 ({wt_basins[1]['size']}/80)",
                "#16A34A",
                [0.09, 0.64, 0.29],
            )
        )

    def _setup_basin_scene(cmd: Any, view_idx: int) -> None:
        cmd.load(str(aligned_paths["AID_C0"]), "ref_mhc")
        cmd.hide("everything", "all")
        cmd.show("cartoon", "ref_mhc and chain A+B")
        cmd.color("gray85", "ref_mhc and chain A")
        cmd.color("gray70", "ref_mhc and chain B")
        cmd.set("cartoon_transparency", 0.35 if view_idx < 2 else 0.0, "ref_mhc")
        cmd.select("pep_ref", "ref_mhc and chain C")

        for obj_key, _, _, rgb in basin_specs:
            cmd.load(str(aligned_paths[obj_key]), obj_key)
            cmd.hide("everything", obj_key)
            cname = f"col_{obj_key}"
            cmd.set_color(cname, rgb)
            cmd.show("cartoon", f"{obj_key} and chain C")
            cmd.show("sticks", f"{obj_key} and chain C")
            cmd.color(cname, f"{obj_key} and chain C")
            cmd.set("stick_radius", 0.20 if obj_key in ("AID_C0", "AID_WT_C0") else 0.14, obj_key)
            # Emphasize mutated P8 side chain slightly thicker
            cmd.set("stick_radius", 0.28, f"{obj_key} and chain C and resi 8")

    _capture_3view_pymol(
        align_dir / "align_AID_vs_AID_WT_basins_3d.png",
        "AID (AIDAALTFV, P8-Phe) vs AID_WT (AIDAALTSV, P8-Ser) - Pooled Conformational Basins",
        [(lbl, _hex_to_rgb255(hx)) for _, lbl, hx, _ in basin_specs],
        _setup_basin_scene,
        align_dir,
    )

    # Render 2: Per-Tool c0 Medoids (AID opaque thick sticks vs AID_WT lighter sticks)
    def _setup_bytool_scene(cmd: Any, view_idx: int) -> None:
        cmd.load(str(aligned_paths["AID_boltz2_xray_c0"]), "ref_mhc")
        cmd.hide("everything", "all")
        cmd.show("cartoon", "ref_mhc and chain A+B")
        cmd.color("gray85", "ref_mhc and chain A")
        cmd.color("gray70", "ref_mhc and chain B")
        cmd.set("cartoon_transparency", 0.35 if view_idx < 2 else 0.0, "ref_mhc")
        cmd.select("pep_ref", "ref_mhc and chain C")

        for t in TOOLS:
            rgb = PYMOL_COLORS[t]
            rgb_wt = [min(1.0, c * 0.55 + 0.40) for c in rgb]
            ka = f"AID_{t}_c0"
            kw = f"AID_WT_{t}_c0"
            cmd.load(str(aligned_paths[ka]), ka)
            cmd.load(str(aligned_paths[kw]), kw)
            cmd.hide("everything", f"{ka} or {kw}")
            cmd.set_color(f"col_{ka}", rgb)
            cmd.set_color(f"col_{kw}", rgb_wt)
            cmd.show("cartoon", f"{ka} and chain C")
            cmd.show("sticks", f"{ka} and chain C")
            cmd.color(f"col_{ka}", f"{ka} and chain C")
            cmd.set("stick_radius", 0.21, ka)
            cmd.show("sticks", f"{kw} and chain C")
            cmd.color(f"col_{kw}", f"{kw} and chain C")
            cmd.set("stick_radius", 0.11, kw)

    _capture_3view_pymol(
        align_dir / "align_AID_vs_AID_WT_by_tool_3d.png",
        "AID (thick saturated) vs AID_WT (thin pastel) - Per-Method Cluster-0 Medoids",
        [(TOOL_LABELS[t], _hex_to_rgb255(TOOL_COLORS[t])) for t in TOOLS],
        _setup_bytool_scene,
        align_dir,
    )

    # Write UCSF ChimeraX .cxc script for interactive visual inspection
    cxc_lines = [
        "# UCSF ChimeraX interactive specificity comparison: AID (AIDAALTFV) vs AID_WT (AIDAALTSV)",
        "# Pre-aligned on HLA-A*02:01 alpha1-alpha2 groove (residues 1-180).",
        "set bgColor white",
    ]
    for idx_m, (obj_key, _, hx, _) in enumerate(basin_specs, 1):
        cxc_lines.append(f"open aligned_structures/{obj_key}.cif")
        if idx_m == 1:
            cxc_lines.append("hide #1 atoms")
            cxc_lines.append("show #1/A,B cartoons")
            cxc_lines.append("color #1/A #d1d5db cartoons")
            cxc_lines.append("color #1/B #9ca3af cartoons")
            cxc_lines.append("transparency #1/A,B 35 cartoons")
        else:
            cxc_lines.append(f"hide #{idx_m} cartoons")
            cxc_lines.append(f"hide #{idx_m} atoms")
        cxc_lines.append(f"show #{idx_m}/C cartoons")
        cxc_lines.append(f"show #{idx_m}/C atoms")
        cxc_lines.append(f"style #{idx_m}/C stick")
        cxc_lines.append(f"color #{idx_m}/C {hx}")
    cxc_lines.extend(
        [
            "view #1/C pad 0.25",
            "lighting soft",
        ]
    )
    (chx_dir / "align_AID_vs_AID_WT.cxc").write_text("\n".join(cxc_lines) + "\n", encoding="utf-8")

    # Print key console summary for verification
    print("=== AID vs AID_WT SPECIFICITY SUMMARY ===", flush=True)
    print(
        df_joint_cl[
            [
                "joint_cluster_id",
                "total_n",
                "aid_n",
                "wt_n",
                "medoid_target",
                "medoid_tool",
                "p5_height_A",
                "p6_height_A",
                "p7_height_A",
            ]
        ].to_string(index=False)
    )
    print("\n=== AID BASIN PROJECTION vs AID_WT ===", flush=True)
    print(df_basin_proj.to_string(index=False))
    print("\n=== AID vs AID_WT BY TOOL ===", flush=True)
    print(df_tool_comp.drop(columns=["medoid_per_pos_ca_A"]).to_string(index=False))
    print("\n=== PER-RESIDUE SUMMARY ===", flush=True)
    print(df_per_pos.to_string(index=False))
    print(
        f"\n[Done] AID_WT total cost=${cost_payload['grand_total_cost_usd']:.4f} | "
        f"AID_WT standalone CA0.75 clusters={wt_g_ca075['n_clusters']} "
        f"(top1={wt_g_ca075['top1_frac']:.3f}), Heavy1.00 clusters={wt_g_h100['n_clusters']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze AID vs AID_WT ensemble specificity")
    parser.add_argument("--aid-run", default="20261214-pMHC-ensemble-run")
    parser.add_argument("--wt-run", default="20261214-pMHC-AID_WT-specificity")
    args = parser.parse_args()
    run_specificity_analysis(args.aid_run, args.wt_run)


if __name__ == "__main__":
    main()
