"""Joint specificity analysis comparing Target #1 YLS (YLSGLNYLV) vs WT YLS_WT (YLSGLNNLV).

Loads the 60 Stage 2 OpenMM-minimized models of YLS (YLS_M) from `--yls-run` and the 60 minimized
models of YLS_WT from `--wt-run` across our 3-tool pipeline (`boltz2_xray`, `boltz2_md`,
`protenix`), aligns all 120 complexes onto a common HLA-A*02:01 alpha1-alpha2 groove frame, and
performs:
  1. Symmetry-corrected heavy-atom RMSD (handling 180-deg aromatic/carboxylate flips such as
     P7-Tyr CD1/CD2 & CE1/CE2) for both intra-peptide and cross-peptide comparisons.
  2. Two-Track Hierarchical Average-Linkage clustering on both YLS and YLS_WT:
       - Track A (Static: boltz2_xray + protenix, n=40): P4-P8 symm-heavy d=0.85 A, n>=4, seeds>=2
       - Track B (Dynamic: boltz2_md, n=20): P4-P8 symm-heavy d=0.90 A, n>=4, seeds>=4 + novelty
         vs Track A medoids and cross-method echoes.
  3. Joint 120x120 CA and non-mutated shared heavy-atom conformational landscapes (P1-P6, P8-P9
     all heavy + P7 shared N/CA/C/O/CB/CG).
  4. Direct P7 N->Y microenvironment analysis: side-chain tip protrusion toward TCR, chi1/chi2
     rotamers, HLA heavy-atom contacts (<4.2 A), and polar H-bond network (HLA + intra-peptide).
  5. Per-tool presentation parity (ipTM, pLDDT, PAE), Stage 2 OpenMM QC, and Modal cost summary.

Generates CSV/JSON metrics, 4 publication figures, 2 three-view ray-traced PyMOL alignments,
and a self-contained UCSF ChimeraX `.cxc` + `.zip` bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.manifold import MDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_ensemble_run import (  # noqa: E402
    PYMOL_COLORS,
    TOOL_COLORS,
    TOOL_LABELS,
    TOOL_MARKERS,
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
)

TOOLS_3 = ("boltz2_xray", "boltz2_md", "protenix")
YLS_SEQ = "YLSGLNYLV"
WT_SEQ = "YLSGLNNLV"
SHARED_P7_ATOMS = {"N", "CA", "C", "O", "CB", "CG"}

# 180-degree symmetry-equivalent heavy-atom pairs on standard amino acids.
SYMM_SWAPS: dict[str, list[tuple[str, str]]] = {
    "PHE": [("CD1", "CD2"), ("CE1", "CE2")],
    "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
    "ASP": [("OD1", "OD2")],
    "GLU": [("OE1", "OE2")],
    "ARG": [("NH1", "NH2")],
}

AA1_TO_3 = {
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


def _load_target_ensemble(
    run_dir: Path, target_id: str, peptide_seq: str, tools: tuple[str, ...] = TOOLS_3
) -> tuple[list[PMHCModel], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    raw_dir = run_dir / "raw"
    min_dir = run_dir / "minimized_dry"
    metrics_dir = run_dir / "metrics"

    tool_metas = {
        t: json.loads((raw_dir / t / "metadata.json").read_text(encoding="utf-8")) for t in tools
    }
    s2_qc = json.loads((metrics_dir / "stage2_implicit_qc.json").read_text(encoding="utf-8"))
    qc_by_key = {(r["tool"], r["target_id"], r["sample_id"]): r for r in s2_qc["rows"]}

    min_models: list[PMHCModel] = []
    records: list[dict[str, Any]] = []
    for tool in tools:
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


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm < 1e-8:
        return float("nan")
    b1 = b1 / b1_norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _compute_p7_dihedrals(h_dict: dict[tuple[int, str], np.ndarray]) -> tuple[float, float]:
    """Compute P7 chi1 (N-CA-CB-CG) and chi2 (CA-CB-CG-CD1/OD1) in degrees."""
    needed_c1 = [(7, a) for a in ("N", "CA", "CB", "CG")]
    chi1 = (
        _dihedral_deg(*(h_dict[k] for k in needed_c1))
        if all(k in h_dict for k in needed_c1)
        else float("nan")
    )
    chi2 = float("nan")
    for d_atom in ("CD1", "OD1"):
        needed_c2 = [(7, a) for a in ("CA", "CB", "CG", d_atom)]
        if all(k in h_dict for k in needed_c2):
            chi2 = _dihedral_deg(*(h_dict[k] for k in needed_c2))
            break
    return round(chi1, 1), round(chi2, 1)


def _compute_p7_microenvironment(
    model: PMHCModel, ref_groove_ca: np.ndarray
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Quantify P7 protrusion toward TCR, HLA contacts, polar H-bonds, and chi1/chi2."""
    r_mat, t_vec, pep_ca_al, h_dict = extract_groove_aligned_peptide_heavy(model, ref_groove_ca)
    a1a2_ca = ref_groove_ca[:180]
    floor_ca = a1a2_ca[np.r_[3:12, 20:29, 93:103, 111:120]]
    helix_ca = a1a2_ca[np.r_[56:84, 137:175]]
    origin = np.nanmean(floor_ca, axis=0)
    z_vec = np.nanmean(helix_ca, axis=0) - origin
    z_vec /= np.linalg.norm(z_vec)

    p7_atoms = [xyz for (pos, _), xyz in h_dict.items() if pos == 7]
    p7_sc_atoms = [
        xyz for (pos, an), xyz in h_dict.items() if pos == 7 and an not in {"N", "CA", "C", "O"}
    ]
    p7_ca_z = float((pep_ca_al[6] - origin) @ z_vec)
    p7_max_z = float(max((xyz - origin) @ z_vec for xyz in p7_atoms))
    p7_sc_mean_z = (
        float(np.mean([(xyz - origin) @ z_vec for xyz in p7_sc_atoms])) if p7_sc_atoms else p7_ca_z
    )
    # Polar tip z: OH for Tyr, max(OD1, ND2) for Asn
    polar_tips = [
        float((h_dict[(7, an)] - origin) @ z_vec)
        for an in ("OH", "OD1", "ND2")
        if (7, an) in h_dict
    ]
    p7_polar_tip_z = max(polar_tips) if polar_tips else p7_max_z
    chi1, chi2 = _compute_p7_dihedrals(h_dict)

    st = gemmi.read_structure(str(model.path))
    m0 = st[0]
    hla_xyz: list[list[float]] = []
    hla_meta: list[tuple[int, str, str, bool]] = []
    pep_other_xyz: list[list[float]] = []
    pep_other_meta: list[tuple[int, str, str, bool]] = []
    p7_raw_xyz: list[list[float]] = []
    p7_raw_meta: list[tuple[str, bool, bool]] = []  # (atom_name, is_polar, is_sc)

    for ch in m0:
        if ch.name == "A":
            for r in ch.get_polymer():
                rnum = int(r.seqid.num)
                for a in r:
                    if not a.is_hydrogen():
                        hla_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        hla_meta.append((rnum, r.name, a.name, a.element.name in {"N", "O"}))
        elif ch.name == "C":
            for r in ch.get_polymer():
                pnum = int(r.seqid.num)
                for a in r:
                    if a.is_hydrogen():
                        continue
                    if pnum == 7:
                        p7_raw_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        p7_raw_meta.append(
                            (
                                a.name,
                                a.element.name in {"N", "O"},
                                a.name not in {"N", "CA", "C", "O"},
                            )
                        )
                    else:
                        pep_other_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        pep_other_meta.append((pnum, r.name, a.name, a.element.name in {"N", "O"}))

    hla_arr = np.asarray(hla_xyz, dtype=np.float64)
    p7_arr = np.asarray(p7_raw_xyz, dtype=np.float64)
    dists = np.linalg.norm(p7_arr[:, None, :] - hla_arr[None, :, :], axis=2)

    n_atom_contacts_4p2 = int(np.sum(dists < 4.2))
    contact_res = {hla_meta[j][0] for j in np.where(np.any(dists < 4.2, axis=0))[0]}
    min_hla_dist = float(np.min(dists))

    # Side-chain specific HLA contacts & polar H-bonds (<= 3.5 A)
    sc_mask = np.array([m[2] for m in p7_raw_meta], dtype=bool)
    sc_polar_mask = np.array([m[1] and m[2] for m in p7_raw_meta], dtype=bool)
    hla_polar_mask = np.array([m[3] for m in hla_meta], dtype=bool)
    n_sc_hla_contacts = int(np.sum(dists[sc_mask] < 4.2)) if np.any(sc_mask) else 0

    hla_hbond_partners: list[str] = []
    if np.any(sc_polar_mask):
        sub_d = dists[np.ix_(sc_polar_mask, hla_polar_mask)]
        min_sc_hla_polar = float(np.min(sub_d))
        p_idx, h_idx = np.where(sub_d <= 3.5)
        hla_polar_indices = np.where(hla_polar_mask)[0]
        seen_h: set[str] = set()
        for j in h_idx:
            rnum, rname, _, _ = hla_meta[int(hla_polar_indices[j])]
            tag = f"{rname}{rnum}"
            if tag not in seen_h:
                seen_h.add(tag)
                hla_hbond_partners.append(tag)
    else:
        min_sc_hla_polar = float("nan")

    # Intra-peptide side-chain polar H-bonds (<= 3.5 A to non-P7 peptide N/O)
    intra_hbond_partners: list[str] = []
    if np.any(sc_polar_mask) and pep_other_xyz:
        po_arr = np.asarray(pep_other_xyz, dtype=np.float64)
        po_polar_mask = np.array([m[3] for m in pep_other_meta], dtype=bool)
        d_po = np.linalg.norm(
            p7_arr[sc_polar_mask][:, None, :] - po_arr[po_polar_mask][None, :, :], axis=2
        )
        min_sc_intra_polar = float(np.min(d_po))
        _, po_idx = np.where(d_po <= 3.5)
        po_polar_indices = np.where(po_polar_mask)[0]
        seen_p: set[str] = set()
        for j in po_idx:
            pnum, rname, aname, _ = pep_other_meta[int(po_polar_indices[j])]
            tag = f"P{pnum}-{rname}:{aname}"
            if tag not in seen_p:
                seen_p.add(tag)
                intra_hbond_partners.append(tag)
    else:
        min_sc_intra_polar = float("nan")

    h_al = apply_transform(model.heavy_ca, r_mat, t_vec)
    metrics = {
        "p7_ca_height_A": round(p7_ca_z, 3),
        "p7_sc_mean_height_A": round(p7_sc_mean_z, 3),
        "p7_tip_max_height_A": round(p7_max_z, 3),
        "p7_polar_tip_height_A": round(p7_polar_tip_z, 3),
        "p7_protrusion_above_ca_A": round(p7_max_z - p7_ca_z, 3),
        "p7_chi1_deg": chi1,
        "p7_chi2_deg": chi2,
        "p7_hla_atom_contacts_4p2A": n_atom_contacts_4p2,
        "p7_sc_hla_contacts_4p2A": n_sc_hla_contacts,
        "p7_hla_res_contacts_4p2A": len(contact_res),
        "p7_hla_min_dist_A": round(min_hla_dist, 3),
        "p7_sc_hla_polar_min_dist_A": round(min_sc_hla_polar, 3),
        "p7_sc_hla_hbonds_3p5A": len(hla_hbond_partners),
        "p7_sc_intra_polar_min_dist_A": round(min_sc_intra_polar, 3),
        "p7_sc_intra_hbonds_3p5A": len(intra_hbond_partners),
        "p7_hla_hbond_partners": ";".join(sorted(hla_hbond_partners)),
        "p7_intra_hbond_partners": ";".join(sorted(intra_hbond_partners)),
        "hla_pocket_ca_73_155_norm": round(float(np.linalg.norm(h_al[72] - h_al[154])), 3),
    }
    return metrics, hla_hbond_partners, intra_hbond_partners


def _symm_heavy_matrix(
    heavy_dicts: list[dict[tuple[int, str], np.ndarray]],
    seq: str,
    positions: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9),
    allowed_atoms_by_pos: dict[int, set[str]] | None = None,
) -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Symmetry-corrected pairwise heavy-atom RMSD matrix across selected peptide positions."""
    n = len(heavy_dicts)
    common_keys = set.intersection(*(set(d.keys()) for d in heavy_dicts))
    keys_by_pos: dict[int, list[str]] = {}
    all_keys: list[tuple[int, str]] = []
    for p in positions:
        ks = sorted(
            an
            for (pos, an) in common_keys
            if pos == p
            and (
                allowed_atoms_by_pos is None
                or p not in allowed_atoms_by_pos
                or an in allowed_atoms_by_pos[p]
            )
        )
        keys_by_pos[p] = ks
        all_keys.extend((p, an) for an in ks)

    total_atoms = len(all_keys)
    sq_sum_mat = np.zeros((n, n), dtype=np.float64)

    for p in positions:
        ks = keys_by_pos[p]
        if not ks:
            continue
        arr = np.array(
            [[d[(p, an)] for an in ks] for d in heavy_dicts], dtype=np.float64
        )  # [n, M, 3]
        # Raw sum of squared distances per pair
        diff = arr[:, None, :, :] - arr[None, :, :, :]  # [n, n, M, 3]
        raw_sq = np.sum(diff**2, axis=(2, 3))

        rname = AA1_TO_3.get(seq[p - 1], "")
        swaps = SYMM_SWAPS.get(rname, [])
        if swaps and all(a in ks and b in ks for a, b in swaps):
            perm = list(range(len(ks)))
            for a, b in swaps:
                ia, ib = ks.index(a), ks.index(b)
                perm[ia], perm[ib] = perm[ib], perm[ia]
            arr_sw = arr[:, perm, :]
            diff_sw = arr[:, None, :, :] - arr_sw[None, :, :, :]
            sw_sq = np.sum(diff_sw**2, axis=(2, 3))
            sq_sum_mat += np.minimum(raw_sq, sw_sq)
        else:
            sq_sum_mat += raw_sq

    mat = np.sqrt(np.maximum(sq_sum_mat, 0.0) / float(total_atoms))
    np.fill_diagonal(mat, 0.0)
    return mat, all_keys


def _per_pos_cross_symm_heavy(
    h_a: list[dict[tuple[int, str], np.ndarray]],
    h_b: list[dict[tuple[int, str], np.ndarray]],
    seq_shared: str,
    allowed_by_pos: dict[int, set[str]],
) -> np.ndarray:
    """Mean cross-ensemble symmetry-corrected heavy-atom RMSD at each position P1..P9."""
    out = np.zeros(9, dtype=np.float64)
    all_h = h_a + h_b
    na = len(h_a)
    for p in range(1, 10):
        mat, _ = _symm_heavy_matrix(
            all_h, seq_shared, positions=(p,), allowed_atoms_by_pos=allowed_by_pos
        )
        out[p - 1] = float(mat[:na, na:].mean())
    return out


def _per_pos_rmsf_ca(ca_al: np.ndarray) -> np.ndarray:
    mean_xyz = ca_al.mean(axis=0, keepdims=True)
    return np.sqrt(np.mean(np.sum((ca_al - mean_xyz) ** 2, axis=2), axis=0))


def _per_pos_rmsf_symm_heavy(
    h_dicts: list[dict[tuple[int, str], np.ndarray]],
    seq: str,
    allowed_by_pos: dict[int, set[str]] | None = None,
) -> np.ndarray:
    """Per-position symmetry-corrected spread (RMS pairwise distance / sqrt(2))."""
    out = np.zeros(9, dtype=np.float64)
    n = len(h_dicts)
    tri = np.triu_indices(n, k=1)
    for p in range(1, 10):
        mat, _ = _symm_heavy_matrix(
            h_dicts, seq, positions=(p,), allowed_atoms_by_pos=allowed_by_pos
        )
        # RMSF relates to pairwise RMSD via sqrt(mean(d_ij^2) / 2)
        out[p - 1] = float(np.sqrt(np.mean(mat[tri] ** 2) / 2.0))
    return out


def _per_pos_cross_ca_rmsd(ca_a: np.ndarray, ca_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = ca_a[:, None, :, :] - ca_b[None, :, :, :]
    d = np.linalg.norm(diff, axis=3)
    return d.mean(axis=(0, 1)), d.std(axis=(0, 1))


def _hierarchical_track_clusters(
    dmat: np.ndarray,
    subset_indices: list[int],
    records: list[dict[str, Any]],
    cutoff: float,
    min_size: int,
    min_seeds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run average-linkage hierarchical clustering with size and seed noise filtering."""
    sub_d = dmat[np.ix_(subset_indices, subset_indices)]
    Z = linkage(squareform(sub_d, checks=False), method="average")
    labels = fcluster(Z, t=cutoff, criterion="distance")

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for cl_id in sorted(set(labels)):
        local_m = [i for i, lbl in enumerate(labels) if lbl == cl_id]
        global_m = [subset_indices[i] for i in local_m]
        seeds = sorted({int(records[g]["seed"]) for g in global_m})
        tools_cnt = Counter(records[g]["tool"] for g in global_m)
        sub_m = dmat[np.ix_(global_m, global_m)]
        med_local = int(np.argmin(sub_m.mean(axis=1)))
        med_global = global_m[med_local]
        tri = np.triu_indices(len(global_m), k=1)
        mean_intra = float(sub_m[tri].mean()) if len(global_m) > 1 else 0.0
        diam = float(sub_m[tri].max()) if len(global_m) > 1 else 0.0
        entry = {
            "size": len(global_m),
            "pct_track": round(100.0 * len(global_m) / float(len(subset_indices)), 2),
            "n_unique_seeds": len(seeds),
            "tools": dict(tools_cnt),
            "medoid_idx": med_global,
            "medoid_tool": records[med_global]["tool"],
            "medoid_sample": records[med_global]["sample_id"],
            "mean_intra_A": round(mean_intra, 3),
            "diameter_A": round(diam, 3),
            "members": global_m,
        }
        if len(global_m) >= min_size and len(seeds) >= min_seeds:
            kept.append(entry)
        else:
            dropped.append(entry)

    kept.sort(key=lambda x: (-x["size"], x["mean_intra_A"]))
    dropped.sort(key=lambda x: (-x["size"], x["mean_intra_A"]))
    return kept, dropped


def _select_two_track_conformers(
    target_id: str,
    dmat_p48_symm: np.ndarray,
    records: list[dict[str, Any]],
    *,
    d_static: float = 0.85,
    d_md: float = 0.90,
    md_novelty_min: float = 0.80,
) -> dict[str, Any]:
    """Run Two-Track symmetry-corrected clustering: Track A (static) + Track B (boltz2_md)."""
    st_idx = [i for i, r in enumerate(records) if r["tool"] in ("boltz2_xray", "protenix")]
    md_idx = [i for i, r in enumerate(records) if r["tool"] == "boltz2_md"]

    track_a, drop_a = _hierarchical_track_clusters(
        dmat_p48_symm, st_idx, records, cutoff=d_static, min_size=4, min_seeds=2
    )
    track_b_all, drop_b = _hierarchical_track_clusters(
        dmat_p48_symm, md_idx, records, cutoff=d_md, min_size=4, min_seeds=4
    )

    # Annotate Track A with labels S0, S1, ...
    for bi, cl in enumerate(track_a):
        cl["conformer_id"] = f"S{bi}"
        cl["track"] = "TrackA_Static"
        cl["target_id"] = target_id
        cl["min_dist_to_static_A"] = 0.0
        cl["nearest_static"] = f"S{bi}"
        cl["is_novel_md"] = False

    # Annotate Track B with novelty vs Track A and cross-method echoes
    novel_b: list[dict[str, Any]] = []
    for bi, cl in enumerate(track_b_all):
        mi = cl["medoid_idx"]
        if track_a:
            dists_a = [
                (float(dmat_p48_symm[mi, a["medoid_idx"]]), a["conformer_id"]) for a in track_a
            ]
            d_min, near_a = min(dists_a)
        else:
            d_min, near_a = 9.99, "none"
        # Check cross-method echo: nearest static model (even if dropped!)
        st_dists = [(float(dmat_p48_symm[mi, si]), si) for si in st_idx]
        echo_d, echo_i = min(st_dists)
        cl["track"] = "TrackB_Boltz2MD"
        cl["target_id"] = target_id
        cl["min_dist_to_static_A"] = round(d_min, 3)
        cl["nearest_static"] = near_a
        cl["nearest_static_echo"] = (
            f"{records[echo_i]['tool']}/{records[echo_i]['sample_id']} ({echo_d:.2f}A)"
        )
        cl["is_novel_md"] = d_min >= md_novelty_min
        cl["conformer_id"] = f"MD{bi}"
        if cl["is_novel_md"]:
            novel_b.append(cl)

    return {
        "target_id": target_id,
        "track_a": track_a,
        "track_a_dropped": drop_a,
        "track_b_all": track_b_all,
        "track_b_novel": novel_b,
        "track_b_dropped": drop_b,
        "selected": track_a + novel_b,
    }


def run_specificity_analysis(yls_run: str, wt_run: str) -> None:
    yls_dir = Path("results") / yls_run
    wt_dir = Path("results") / wt_run
    metrics_dir = wt_dir / "metrics"
    fig_dir = wt_dir / "figures"
    align_dir = wt_dir / "alignments_png"
    chx_dir = wt_dir / "chimerax"
    chx_struct_dir = chx_dir / "aligned_structures"
    for d in (metrics_dir, fig_dir, align_dir, chx_dir, chx_struct_dir):
        d.mkdir(parents=True, exist_ok=True)

    yls_models, yls_recs, yls_metas, yls_s2 = _load_target_ensemble(
        yls_dir, "YLS", YLS_SEQ, TOOLS_3
    )
    wt_models, wt_recs, wt_metas, wt_s2 = _load_target_ensemble(wt_dir, "YLS_WT", WT_SEQ, TOOLS_3)

    n_yls = len(yls_models)
    n_wt = len(wt_models)
    assert n_yls == 60 and n_wt == 60, f"Expected 60+60 3-tool models, got {n_yls}+{n_wt}"

    # Common HLA-A*02:01 groove reference frame
    ref_groove_ca = yls_models[0].heavy_ca

    joint_models = yls_models + wt_models
    joint_recs = yls_recs + wt_recs
    n_tot = n_yls + n_wt

    joint_ca_al = np.zeros((n_tot, 9, 3), dtype=np.float64)
    joint_h_dicts: list[dict[tuple[int, str], np.ndarray]] = []
    joint_heights = np.zeros((n_tot, 9), dtype=np.float64)
    hla_hb_counts: dict[str, Counter[str]] = {"YLS": Counter(), "YLS_WT": Counter()}
    intra_hb_counts: dict[str, Counter[str]] = {"YLS": Counter(), "YLS_WT": Counter()}

    for i, m in enumerate(joint_models):
        _, _, pca, hd = extract_groove_aligned_peptide_heavy(m, ref_groove_ca)
        joint_ca_al[i] = pca
        joint_h_dicts.append(hd)
        joint_heights[i] = compute_groove_floor_heights(ref_groove_ca, pca)
        p7_info, h_partners, p_partners = _compute_p7_microenvironment(m, ref_groove_ca)
        joint_recs[i].update(p7_info)
        tid = joint_recs[i]["target_id"]
        for tag in h_partners:
            hla_hb_counts[tid][tag] += 1
        for tag in p_partners:
            intra_hb_counts[tid][tag] += 1

    # Joint 120x120 CA matrix
    joint_ca_mat = np.zeros((n_tot, n_tot), dtype=np.float64)
    for i in range(n_tot):
        diff = joint_ca_al[i + 1 :] - joint_ca_al[i : i + 1]
        d = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=1))
        joint_ca_mat[i, i + 1 :] = d
        joint_ca_mat[i + 1 :, i] = d

    # Joint 120x120 symmetry-corrected shared heavy-atom matrices (full P1-P9 & TCR-facing P4-P8)
    shared_allowed = {7: SHARED_P7_ATOMS}
    joint_sh_mat, shared_keys = _symm_heavy_matrix(
        joint_h_dicts,
        WT_SEQ,
        positions=(1, 2, 3, 4, 5, 6, 7, 8, 9),
        allowed_atoms_by_pos=shared_allowed,
    )
    joint_sh48_mat, _ = _symm_heavy_matrix(
        joint_h_dicts, WT_SEQ, positions=(4, 5, 6, 7, 8), allowed_atoms_by_pos=shared_allowed
    )

    # Standalone symmetry-corrected heavy-atom matrices (full P1-P9 and P4-P8) within each peptide
    wt_ca_mat = joint_ca_mat[n_yls:, n_yls:]
    yls_h_symm, _ = _symm_heavy_matrix(
        joint_h_dicts[:n_yls], YLS_SEQ, positions=(1, 2, 3, 4, 5, 6, 7, 8, 9)
    )
    wt_h_symm, _ = _symm_heavy_matrix(
        joint_h_dicts[n_yls:], WT_SEQ, positions=(1, 2, 3, 4, 5, 6, 7, 8, 9)
    )
    yls_p48_symm, _ = _symm_heavy_matrix(joint_h_dicts[:n_yls], YLS_SEQ, positions=(4, 5, 6, 7, 8))
    wt_p48_symm, _ = _symm_heavy_matrix(joint_h_dicts[n_yls:], WT_SEQ, positions=(4, 5, 6, 7, 8))

    # Two-Track symmetry-corrected clustering on YLS (n=60) and YLS_WT (n=60)
    yls_2t = _select_two_track_conformers(
        "YLS", yls_p48_symm, joint_recs[:n_yls], d_static=0.85, d_md=0.90
    )
    wt_2t = _select_two_track_conformers(
        "YLS_WT", wt_p48_symm, joint_recs[n_yls:], d_static=0.85, d_md=0.90
    )

    # Joint GROMOS clusters (for direct comparison with AID vs AID_WT report)
    joint_g_ca075 = gromos_cluster(joint_ca_mat, 0.75)
    joint_g_ca050 = gromos_cluster(joint_ca_mat, 0.50)
    joint_g_sh100 = gromos_cluster(joint_sh_mat, 1.00)

    # Cross-ensemble nearest-neighbor distances
    cross_ca = joint_ca_mat[:n_yls, n_yls:]
    cross_sh = joint_sh_mat[:n_yls, n_yls:]
    cross_sh48 = joint_sh48_mat[:n_yls, n_yls:]
    yls_nn_wt_ca = cross_ca.min(axis=1)
    wt_nn_yls_ca = cross_ca.min(axis=0)
    yls_nn_wt_sh = cross_sh.min(axis=1)
    wt_nn_yls_sh = cross_sh.min(axis=0)
    yls_nn_wt_sh48 = cross_sh48.min(axis=1)
    wt_nn_yls_sh48 = cross_sh48.min(axis=0)

    for i in range(n_tot):
        joint_recs[i]["joint_cluster_ca075"] = joint_g_ca075["labels"][i]
        joint_recs[i]["joint_cluster_ca050"] = joint_g_ca050["labels"][i]
        joint_recs[i]["joint_cluster_sh100"] = joint_g_sh100["labels"][i]
        joint_recs[i]["nn_opposite_ca_A"] = round(
            float(yls_nn_wt_ca[i] if i < n_yls else wt_nn_yls_ca[i - n_yls]), 4
        )
        joint_recs[i]["nn_opposite_sh_A"] = round(
            float(yls_nn_wt_sh[i] if i < n_yls else wt_nn_yls_sh[i - n_yls]), 4
        )
        joint_recs[i]["nn_opposite_sh48_A"] = round(
            float(yls_nn_wt_sh48[i] if i < n_yls else wt_nn_yls_sh48[i - n_yls]), 4
        )
        for pos in range(1, 10):
            joint_recs[i][f"height_P{pos}_A"] = round(float(joint_heights[i, pos - 1]), 3)

    df_joint = pd.DataFrame(joint_recs)
    df_joint.to_csv(metrics_dir / "joint_120_samples_metrics.csv", index=False)

    # Joint MDS (120 models in CA and symmetry-corrected Shared-Heavy space)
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

    # Conformer catalog & specificity scorecard (Two-Track YLS + Two-Track YLS_WT)
    wt_mean_p7_tip = float(
        df_joint[df_joint["target_id"] == "YLS_WT"]["p7_tip_max_height_A"].mean()
    )
    wt_mean_p7_polar = float(
        df_joint[df_joint["target_id"] == "YLS_WT"]["p7_polar_tip_height_A"].mean()
    )
    # Build WT P7 all-sidechain atom cloud to measure 3D steric novelty of YLS P7-OH
    wt_p7_pts = np.concatenate(
        [
            np.array(
                [
                    xyz
                    for (pos, an), xyz in d.items()
                    if pos == 7 and an not in {"N", "CA", "C", "O"}
                ],
                dtype=np.float64,
            )
            for d in joint_h_dicts[n_yls:]
        ],
        axis=0,
    )

    conformer_rows: list[dict[str, Any]] = []
    for pack, offset in ((yls_2t, 0), (wt_2t, n_yls)):
        tid = pack["target_id"]
        opp_slice = slice(n_yls, n_tot) if tid == "YLS" else slice(0, n_yls)
        for cl in pack["track_a"] + pack["track_b_all"]:
            gi = offset + cl["medoid_idx"]
            rec = joint_recs[gi]
            opp_ca = joint_ca_mat[gi, opp_slice]
            opp_sh = joint_sh_mat[gi, opp_slice]
            opp_sh48 = joint_sh48_mat[gi, opp_slice]
            oh_dist_to_wt_p7 = float("nan")
            if tid == "YLS" and (7, "OH") in joint_h_dicts[gi]:
                oh_xyz = joint_h_dicts[gi][(7, "OH")]
                oh_dist_to_wt_p7 = float(
                    np.min(np.linalg.norm(wt_p7_pts - oh_xyz[None, :], axis=1))
                )
            conformer_rows.append(
                {
                    "target_id": tid,
                    "track": cl["track"],
                    "conformer_id": cl["conformer_id"],
                    "selected_for_panel": (cl["track"] == "TrackA_Static") or cl["is_novel_md"],
                    "size": cl["size"],
                    "pct_track": cl["pct_track"],
                    "n_unique_seeds": cl["n_unique_seeds"],
                    "tools_json": json.dumps(cl["tools"]),
                    "medoid_tool": cl["medoid_tool"],
                    "medoid_sample": cl["medoid_sample"],
                    "mean_intra_p48_symm_A": cl["mean_intra_A"],
                    "min_dist_to_static_A": cl["min_dist_to_static_A"],
                    "nearest_static_echo": cl.get("nearest_static_echo", ""),
                    "p7_chi1_deg": rec["p7_chi1_deg"],
                    "p7_chi2_deg": rec["p7_chi2_deg"],
                    "p7_ca_height_A": rec["p7_ca_height_A"],
                    "p7_tip_max_height_A": rec["p7_tip_max_height_A"],
                    "p7_polar_tip_height_A": rec["p7_polar_tip_height_A"],
                    "delta_p7_tip_vs_wt_A": round(rec["p7_tip_max_height_A"] - wt_mean_p7_tip, 3),
                    "delta_p7_polar_vs_wt_A": round(
                        rec["p7_polar_tip_height_A"] - wt_mean_p7_polar, 3
                    ),
                    "p7_oh_min_dist_to_wt_sc_A": round(oh_dist_to_wt_p7, 3)
                    if not np.isnan(oh_dist_to_wt_p7)
                    else np.nan,
                    "nn_opp_ca_A": round(float(opp_ca.min()), 3),
                    "med_opp_ca_A": round(float(np.median(opp_ca)), 3),
                    "nn_opp_sh_A": round(float(opp_sh.min()), 3),
                    "med_opp_sh_A": round(float(np.median(opp_sh)), 3),
                    "nn_opp_sh48_A": round(float(opp_sh48.min()), 3),
                    "opp_within_0p75_ca_n": int(np.sum(opp_ca <= 0.75)),
                    "opp_within_1p00_sh_n": int(np.sum(opp_sh <= 1.00)),
                    "p7_hla_contacts": rec["p7_hla_atom_contacts_4p2A"],
                    "p7_hla_hbonds": rec["p7_hla_hbond_partners"],
                    "p7_intra_hbonds": rec["p7_intra_hbond_partners"],
                }
            )
    df_conf = pd.DataFrame(conformer_rows)
    df_conf.to_csv(metrics_dir / "two_track_conformers_and_specificity.csv", index=False)

    # Per-tool summary for YLS_WT and direct YLS vs YLS_WT per-tool comparison
    wt_summary_rows: list[dict[str, Any]] = []
    tool_comp_rows: list[dict[str, Any]] = []
    tool_med0_idx: dict[tuple[str, str], int] = {}

    for tool in TOOLS_3:
        yls_idxs = [i for i in range(n_yls) if joint_recs[i]["tool"] == tool]
        wt_idxs = [i for i in range(n_yls, n_tot) if joint_recs[i]["tool"] == tool]
        wt_local = [i - n_yls for i in wt_idxs]

        ca_wt_t = wt_ca_mat[np.ix_(wt_local, wt_local)]
        h_wt_t = wt_h_symm[np.ix_(wt_local, wt_local)]
        p48_yls_t = yls_p48_symm[np.ix_(yls_idxs, yls_idxs)]
        p48_wt_t = wt_p48_symm[np.ix_(wt_local, wt_local)]

        g_yls_t = gromos_cluster(p48_yls_t, 0.90)
        g_wt_ca050 = gromos_cluster(ca_wt_t, 0.50)
        g_wt_ca075 = gromos_cluster(ca_wt_t, 0.75)
        g_wt_h100 = gromos_cluster(h_wt_t, 1.00)
        g_wt_p48 = gromos_cluster(p48_wt_t, 0.90)

        yls_med_g = yls_idxs[g_yls_t["clusters"][0]["medoid_idx"]]
        wt_med_g = wt_idxs[g_wt_p48["clusters"][0]["medoid_idx"]]
        tool_med0_idx[("YLS", tool)] = yls_med_g
        tool_med0_idx[("YLS_WT", tool)] = wt_med_g

        med_ca_d, med_per_pos = ca_rmsd(joint_ca_al[yls_med_g], joint_ca_al[wt_med_g])
        med_sh_d = float(joint_sh_mat[yls_med_g, wt_med_g])
        cross_t_ca = joint_ca_mat[np.ix_(yls_idxs, wt_idxs)]
        cross_t_sh = joint_sh_mat[np.ix_(yls_idxs, wt_idxs)]

        rmsf_wt_ca = _per_pos_rmsf_ca(joint_ca_al[wt_idxs])
        rmsf_yls_ca = _per_pos_rmsf_ca(joint_ca_al[yls_idxs])
        tri = np.triu_indices(len(wt_local), k=1)

        wt_summary_rows.append(
            {
                "target_id": "YLS_WT",
                "tool": tool,
                "n_models": len(wt_local),
                "mean_pair_ca_A": round(float(ca_wt_t[tri].mean()), 4),
                "max_pair_ca_A": round(float(ca_wt_t[tri].max()), 4),
                "mean_pair_heavy_symm_A": round(float(h_wt_t[tri].mean()), 4),
                "mean_pair_p48_symm_A": round(float(p48_wt_t[tri].mean()), 4),
                "max_pair_p48_symm_A": round(float(p48_wt_t[tri].max()), 4),
                "mean_pep_rmsf_ca_A": round(float(rmsf_wt_ca.mean()), 4),
                "max_pep_rmsf_ca_A": round(float(rmsf_wt_ca.max()), 4),
                "peak_rmsf_pos": f"P{int(np.argmax(rmsf_wt_ca)) + 1}",
                "n_cl_ca_0p50": g_wt_ca050["n_clusters"],
                "n_cl_ca_0p75": g_wt_ca075["n_clusters"],
                "top1_frac_ca_0p75": g_wt_ca075["top1_frac"],
                "n_cl_h_symm_1p00": g_wt_h100["n_clusters"],
                "n_cl_p48_symm_0p90": g_wt_p48["n_clusters"],
                "medoid_p48_sample": joint_recs[wt_med_g]["sample_id"],
            }
        )

        sub_yls = df_joint[(df_joint["target_id"] == "YLS") & (df_joint["tool"] == tool)]
        sub_wt = df_joint[(df_joint["target_id"] == "YLS_WT") & (df_joint["tool"] == tool)]
        tool_comp_rows.append(
            {
                "tool": tool,
                "yls_medoid": joint_recs[yls_med_g]["sample_id"],
                "wt_medoid": joint_recs[wt_med_g]["sample_id"],
                "medoid_vs_medoid_ca_A": round(float(med_ca_d), 4),
                "medoid_vs_medoid_sh_A": round(med_sh_d, 4),
                "cross_ens_mean_ca_A": round(float(cross_t_ca.mean()), 4),
                "cross_ens_mean_sh_A": round(float(cross_t_sh.mean()), 4),
                "yls_mean_pair_p48_symm_A": round(float(p48_yls_t[tri].mean()), 4),
                "wt_mean_pair_p48_symm_A": round(float(p48_wt_t[tri].mean()), 4),
                "yls_max_rmsf_ca_A": round(float(rmsf_yls_ca.max()), 4),
                "wt_max_rmsf_ca_A": round(float(rmsf_wt_ca.max()), 4),
                "yls_mean_plddt": round(float(sub_yls["peptide_plddt"].dropna().mean()), 2),
                "wt_mean_plddt": round(float(sub_wt["peptide_plddt"].dropna().mean()), 2),
                "yls_mean_iptm": round(float(sub_yls["iptm"].dropna().mean()), 4),
                "wt_mean_iptm": round(float(sub_wt["iptm"].dropna().mean()), 4),
                "yls_mean_pae": round(float(sub_yls["pae_pep_mhc"].dropna().mean()), 2),
                "wt_mean_pae": round(float(sub_wt["pae_pep_mhc"].dropna().mean()), 2),
                "yls_p7_tip_height_A": round(float(sub_yls["p7_tip_max_height_A"].mean()), 3),
                "wt_p7_tip_height_A": round(float(sub_wt["p7_tip_max_height_A"].mean()), 3),
                "yls_p7_hla_contacts": round(float(sub_yls["p7_hla_atom_contacts_4p2A"].mean()), 2),
                "wt_p7_hla_contacts": round(float(sub_wt["p7_hla_atom_contacts_4p2A"].mean()), 2),
                "medoid_per_pos_ca_A": json.dumps([round(float(x), 3) for x in med_per_pos]),
            }
        )

    df_wt_sum = pd.DataFrame(wt_summary_rows)
    df_wt_sum.to_csv(metrics_dir / "yls_wt_heterogeneity_by_tool.csv", index=False)
    df_tool_comp = pd.DataFrame(tool_comp_rows)
    df_tool_comp.to_csv(metrics_dir / "yls_vs_ylswt_by_tool.csv", index=False)

    # Joint cluster tables
    joint_cl_rows = []
    for cl in joint_g_ca075["clusters"]:
        members = cl["members"]
        ym = [i for i in members if i < n_yls]
        wm = [i for i in members if i >= n_yls]
        mi = cl["medoid_idx"]
        joint_cl_rows.append(
            {
                "joint_cluster_id": cl["cluster_id"],
                "total_n": cl["size"],
                "yls_n": len(ym),
                "yls_pct": round(100.0 * len(ym) / float(n_yls), 2),
                "wt_n": len(wm),
                "wt_pct": round(100.0 * len(wm) / float(n_wt), 2),
                "medoid_target": joint_recs[mi]["target_id"],
                "medoid_tool": joint_recs[mi]["tool"],
                "medoid_sample": joint_recs[mi]["sample_id"],
                "mean_intra_ca_A": cl["mean_intra_rmsd"],
            }
        )
    df_joint_cl = pd.DataFrame(joint_cl_rows)
    df_joint_cl.to_csv(metrics_dir / "joint_clusters_ca075.csv", index=False)

    joint_sh_rows = []
    for cl in joint_g_sh100["clusters"]:
        members = cl["members"]
        ym = [i for i in members if i < n_yls]
        wm = [i for i in members if i >= n_yls]
        mi = cl["medoid_idx"]
        joint_sh_rows.append(
            {
                "joint_sh_cluster_id": cl["cluster_id"],
                "total_n": cl["size"],
                "yls_n": len(ym),
                "yls_pct": round(100.0 * len(ym) / float(n_yls), 2),
                "wt_n": len(wm),
                "wt_pct": round(100.0 * len(wm) / float(n_wt), 2),
                "medoid_target": joint_recs[mi]["target_id"],
                "medoid_tool": joint_recs[mi]["tool"],
                "medoid_sample": joint_recs[mi]["sample_id"],
                "mean_intra_sh_A": cl["mean_intra_rmsd"],
            }
        )
    df_joint_sh = pd.DataFrame(joint_sh_rows)
    df_joint_sh.to_csv(metrics_dir / "joint_clusters_shared_heavy_1p00.csv", index=False)

    # Per-residue summary (P1..P9)
    rmsf_yls_ca = _per_pos_rmsf_ca(joint_ca_al[:n_yls])
    rmsf_wt_ca = _per_pos_rmsf_ca(joint_ca_al[n_yls:])
    rmsf_yls_sh = _per_pos_rmsf_symm_heavy(joint_h_dicts[:n_yls], WT_SEQ, shared_allowed)
    rmsf_wt_sh = _per_pos_rmsf_symm_heavy(joint_h_dicts[n_yls:], WT_SEQ, shared_allowed)
    rmsf_yls_full = _per_pos_rmsf_symm_heavy(joint_h_dicts[:n_yls], YLS_SEQ, None)
    rmsf_wt_full = _per_pos_rmsf_symm_heavy(joint_h_dicts[n_yls:], WT_SEQ, None)
    cross_pos_mean, cross_pos_sd = _per_pos_cross_ca_rmsd(joint_ca_al[:n_yls], joint_ca_al[n_yls:])
    cross_pos_sh = _per_pos_cross_symm_heavy(
        joint_h_dicts[:n_yls], joint_h_dicts[n_yls:], WT_SEQ, shared_allowed
    )

    per_pos_rows = []
    for p_idx in range(9):
        h_yls = float(joint_heights[:n_yls, p_idx].mean())
        h_wt = float(joint_heights[n_yls:, p_idx].mean())
        per_pos_rows.append(
            {
                "pos": f"P{p_idx + 1}",
                "yls_aa": YLS_SEQ[p_idx],
                "wt_aa": WT_SEQ[p_idx],
                "is_mutated": p_idx == 6,
                "cross_mean_ca_shift_A": round(float(cross_pos_mean[p_idx]), 4),
                "cross_sd_ca_shift_A": round(float(cross_pos_sd[p_idx]), 4),
                "cross_mean_sh_shift_A": round(float(cross_pos_sh[p_idx]), 4),
                "yls_rmsf_ca_A": round(float(rmsf_yls_ca[p_idx]), 4),
                "wt_rmsf_ca_A": round(float(rmsf_wt_ca[p_idx]), 4),
                "rmsf_ca_ratio_yls_over_wt": round(
                    float(rmsf_yls_ca[p_idx] / max(rmsf_wt_ca[p_idx], 1e-6)), 2
                ),
                "yls_rmsf_sh_A": round(float(rmsf_yls_sh[p_idx]), 4),
                "wt_rmsf_sh_A": round(float(rmsf_wt_sh[p_idx]), 4),
                "yls_rmsf_full_heavy_A": round(float(rmsf_yls_full[p_idx]), 4),
                "wt_rmsf_full_heavy_A": round(float(rmsf_wt_full[p_idx]), 4),
                "yls_mean_height_A": round(h_yls, 3),
                "wt_mean_height_A": round(h_wt, 3),
                "delta_height_yls_minus_wt_A": round(h_yls - h_wt, 3),
            }
        )
    df_per_pos = pd.DataFrame(per_pos_rows)
    df_per_pos.to_csv(metrics_dir / "per_residue_yls_vs_wt.csv", index=False)

    # Save H-bond summary JSON
    hbond_summary = {
        "YLS_hla_hbonds_out_of_60": dict(hla_hb_counts["YLS"].most_common()),
        "YLS_WT_hla_hbonds_out_of_60": dict(hla_hb_counts["YLS_WT"].most_common()),
        "YLS_intra_hbonds_out_of_60": dict(intra_hb_counts["YLS"].most_common()),
        "YLS_WT_intra_hbonds_out_of_60": dict(intra_hb_counts["YLS_WT"].most_common()),
    }
    (metrics_dir / "p7_hbond_network_summary.json").write_text(
        json.dumps(hbond_summary, indent=2), encoding="utf-8"
    )

    # Cost and runtime accounting for YLS_WT run
    s1_cost_sum = {}
    s1_total_usd = 0.0
    s1_max_wall = 0.0
    for t in TOOLS_3:
        m = wt_metas[t]
        c = float(m.get("estimated_cost_usd", 0.0))
        s1_total_usd += c
        s1_max_wall = max(s1_max_wall, float(m.get("max_worker_sec", m.get("elapsed_sec", 0.0))))
        s1_cost_sum[t] = {
            "n_workers": int(m.get("n_workers", 1)),
            "sum_gpu_sec": round(float(m.get("elapsed_sec", 0.0)), 2),
            "max_worker_sec": round(float(m.get("max_worker_sec", m.get("elapsed_sec", 0.0))), 2),
            "cost_usd": round(c, 4),
        }
    s2_cost = float(wt_s2.get("estimated_cost_usd", 0.0))
    cost_payload = {
        "run_name": wt_run,
        "target_id": "YLS_WT",
        "tools": list(TOOLS_3),
        "n_raw_models": n_wt,
        "n_min_models": n_wt,
        "stage1_by_tool": s1_cost_sum,
        "stage1_total_cost_usd": round(s1_total_usd, 4),
        "stage1_parallel_wall_sec": round(s1_max_wall, 2),
        "stage2_openmm": {
            "n_workers": int(wt_s2.get("n_workers", 1)),
            "sum_gpu_sec": round(float(wt_s2.get("sum_gpu_sec", 0.0)), 2),
            "max_worker_sec": round(float(wt_s2.get("max_worker_sec", 0.0)), 2),
            "cost_usd": round(s2_cost, 4),
        },
        "grand_total_cost_usd": round(s1_total_usd + s2_cost, 4),
    }
    (metrics_dir / "cost_and_runtime_summary.json").write_text(
        json.dumps(cost_payload, indent=2), encoding="utf-8"
    )

    short_lbl = {
        "boltz2_xray": "B2-Xray",
        "boltz2_md": "B2-MD",
        "protenix": "Protenix",
    }

    # =========================================================================
    # FIGURE 1: JOINT 120-MODEL CONFORMATIONAL LANDSCAPE & TWO-TRACK MEDOIDS
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), dpi=300)
    for ax, coords, title in (
        (axes[0], mds_ca, "A. Joint 120-Model Backbone (Cα) Landscape"),
        (axes[1], mds_sh, "B. Joint 120-Model Symmetry-Corrected Shared-Heavy Landscape"),
    ):
        for tool in TOOLS_3:
            col = TOOL_COLORS[tool]
            mk = TOOL_MARKERS[tool]
            yi = [i for i in range(n_yls) if joint_recs[i]["tool"] == tool]
            wi = [i for i in range(n_yls, n_tot) if joint_recs[i]["tool"] == tool]
            ax.scatter(
                coords[yi, 0],
                coords[yi, 1],
                color=col,
                marker=mk,
                s=52,
                alpha=0.88,
                edgecolors="#111827",
                linewidths=0.5,
                label=f"{short_lbl[tool]} (YLS)",
            )
            ax.scatter(
                coords[wi, 0],
                coords[wi, 1],
                facecolors="white",
                edgecolors=col,
                marker=mk,
                s=58,
                alpha=0.92,
                linewidths=1.45,
                label=f"{short_lbl[tool]} (YLS_WT)",
            )
        # Star selected Two-Track medoids
        for cl in yls_2t["selected"]:
            gi = cl["medoid_idx"]
            ax.scatter(
                coords[gi, 0],
                coords[gi, 1],
                marker="*",
                s=220,
                color="#DC2626",
                edgecolors="black",
                linewidths=0.9,
                zorder=10,
            )
            ax.annotate(
                f"YLS {cl['conformer_id']}",
                (coords[gi, 0], coords[gi, 1]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                color="#991B1B",
            )
        for cl in wt_2t["selected"]:
            gi = n_yls + cl["medoid_idx"]
            ax.scatter(
                coords[gi, 0],
                coords[gi, 1],
                marker="D",
                s=85,
                color="#0F172A",
                edgecolors="white",
                linewidths=0.9,
                zorder=10,
            )
            ax.annotate(
                f"WT {cl['conformer_id']}",
                (coords[gi, 0], coords[gi, 1]),
                xytext=(5, -10),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )
        ax.set_xlabel("MDS Dimension 1 (Å)")
        ax.set_ylabel("MDS Dimension 2 (Å)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.2, loc="best", ncol=2, framealpha=0.9)

    # Panel C: Intra-peptide P4-P8 symm MDS for YLS (showing S0, S1, S2, MD_YLS)
    mds_yls_p48 = MDS(
        n_components=2,
        metric="precomputed",
        init="classical_mds",
        n_init=1,
        random_state=42,
    ).fit_transform(yls_p48_symm)
    ax2 = axes[2]
    for tool in TOOLS_3:
        yi = [i for i in range(n_yls) if joint_recs[i]["tool"] == tool]
        ax2.scatter(
            mds_yls_p48[yi, 0],
            mds_yls_p48[yi, 1],
            color=TOOL_COLORS[tool],
            marker=TOOL_MARKERS[tool],
            s=56,
            alpha=0.88,
            edgecolors="#111827",
            linewidths=0.5,
            label=TOOL_LABELS[tool],
        )
    for cl in yls_2t["selected"]:
        mi = cl["medoid_idx"]
        ax2.scatter(
            mds_yls_p48[mi, 0],
            mds_yls_p48[mi, 1],
            marker="*",
            s=250,
            color="#FACC15",
            edgecolors="#111827",
            linewidths=1.0,
            zorder=10,
        )
        ax2.annotate(
            f"{cl['conformer_id']} (n={cl['size']})",
            (mds_yls_p48[mi, 0], mds_yls_p48[mi, 1]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#111827",
        )
    ax2.set_xlabel("MDS Dimension 1 (Å)")
    ax2.set_ylabel("MDS Dimension 2 (Å)")
    ax2.set_title("C. YLS Standalone P4–P8 Symm-Heavy (Two-Track Medoids)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.6, loc="best", framealpha=0.9)

    fig.suptitle(
        "Figure 1. Joint YLS (YLSGLNYLV) vs YLS_WT (YLSGLNNLV) Conformational Landscape "
        "(120 Models, 3 Predictors)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(fig_dir / "fig01_yls_vs_ylswt_joint_landscape.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: PER-RESIDUE SHIFT, RMSF PLASTICITY, AND BULGE PROFILES
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.1), dpi=300)
    xs = np.arange(9)
    xlbls = [
        f"P{i + 1}\n{YLS_SEQ[i]}/{WT_SEQ[i]}" if i == 6 else f"P{i + 1}\n{YLS_SEQ[i]}"
        for i in range(9)
    ]

    # Panel A: Cross-ensemble per-residue CA and shared-heavy shift
    w = 0.36
    axes[0].bar(
        xs - w / 2,
        df_per_pos["cross_mean_ca_shift_A"],
        width=w,
        color="#2563EB",
        edgecolor="#111827",
        label="Mean Cross Cα Shift",
    )
    axes[0].bar(
        xs + w / 2,
        df_per_pos["cross_mean_sh_shift_A"],
        width=w,
        color="#DC2626",
        edgecolor="#111827",
        label="Mean Cross Shared-Heavy Shift",
    )
    axes[0].axvspan(5.5, 6.5, color="#FEF3C7", alpha=0.65, zorder=0, label="Mutated P7 (N→Y)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(xlbls, fontsize=8.4)
    axes[0].set_ylabel("Mean Pairwise Shift YLS ↔ YLS_WT (Å)")
    axes[0].set_title("A. Per-Residue Structural Divergence (YLS vs YLS_WT)")
    axes[0].legend(fontsize=7.8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Plasticity (RMSF) YLS vs YLS_WT (CA and Full Heavy)
    axes[1].plot(
        xs,
        df_per_pos["yls_rmsf_ca_A"],
        "-o",
        color="#DC2626",
        lw=2.1,
        ms=6,
        label="YLS Cα RMSF",
    )
    axes[1].plot(
        xs,
        df_per_pos["wt_rmsf_ca_A"],
        "--s",
        color="#334155",
        lw=2.0,
        ms=5.5,
        label="YLS_WT Cα RMSF",
    )
    axes[1].plot(
        xs,
        df_per_pos["yls_rmsf_full_heavy_A"],
        "-^",
        color="#F97316",
        lw=1.8,
        ms=5.5,
        label="YLS Full-Heavy Spread",
    )
    axes[1].plot(
        xs,
        df_per_pos["wt_rmsf_full_heavy_A"],
        ":v",
        color="#64748B",
        lw=1.8,
        ms=5.5,
        label="YLS_WT Full-Heavy Spread",
    )
    axes[1].axvspan(5.5, 6.5, color="#FEF3C7", alpha=0.65, zorder=0)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(xlbls, fontsize=8.4)
    axes[1].set_ylabel("Ensemble Fluctuation / Spread (Å)")
    axes[1].set_title("B. Peptide Plasticity Profile (YLS vs YLS_WT)")
    axes[1].legend(fontsize=7.6, loc="upper left")
    axes[1].grid(alpha=0.25)

    # Panel C: Groove-floor Cα height profiles of YLS conformers vs YLS_WT envelope
    wt_h_mean = joint_heights[n_yls:].mean(axis=0)
    wt_h_sd = joint_heights[n_yls:].std(axis=0)
    axes[2].fill_between(
        xs,
        wt_h_mean - wt_h_sd,
        wt_h_mean + wt_h_sd,
        color="#94A3B8",
        alpha=0.35,
        label="YLS_WT ±1 SD",
    )
    axes[2].plot(xs, wt_h_mean, "--s", color="#0F172A", lw=2.2, ms=5.5, label="YLS_WT Mean")
    conf_palette = ["#DC2626", "#06B6D4", "#D97706", "#7C3AED", "#16A34A"]
    for idx_c, cl in enumerate(yls_2t["selected"]):
        gi = cl["medoid_idx"]
        axes[2].plot(
            xs,
            joint_heights[gi],
            "-o",
            color=conf_palette[idx_c % len(conf_palette)],
            lw=2.0,
            ms=5.5,
            label=f"YLS {cl['conformer_id']} ({short_lbl[cl['medoid_tool']]}, n={cl['size']})",
        )
    axes[2].axvspan(5.5, 6.5, color="#FEF3C7", alpha=0.65, zorder=0)
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(xlbls, fontsize=8.4)
    axes[2].set_ylabel("Cα Height Above HLA Groove Floor (Å)")
    axes[2].set_title("C. TCR-Facing Bulge Profile (YLS Conformers vs YLS_WT)")
    axes[2].legend(fontsize=7.3, loc="lower center", ncol=2)
    axes[2].grid(alpha=0.25)

    fig.suptitle(
        "Figure 2. Per-Residue Divergence, Conformational Plasticity, and Bulge Geometry "
        "(YLS vs YLS_WT)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(fig_dir / "fig02_per_residue_shift_rmsf_and_bulge.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: P7 MICROENVIRONMENT (N->Y), ROTAMERS, AND SELECTIVITY SCORECARD
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.2), dpi=300)

    # Panel A: P7 side-chain tip max height vs P7<->HLA heavy contacts
    ax0 = axes[0]
    for tool in TOOLS_3:
        col = TOOL_COLORS[tool]
        mk = TOOL_MARKERS[tool]
        sy = df_joint[(df_joint["target_id"] == "YLS") & (df_joint["tool"] == tool)]
        sw = df_joint[(df_joint["target_id"] == "YLS_WT") & (df_joint["tool"] == tool)]
        ax0.scatter(
            sy["p7_hla_atom_contacts_4p2A"],
            sy["p7_tip_max_height_A"],
            color=col,
            marker=mk,
            s=52,
            alpha=0.88,
            edgecolors="#111827",
            linewidths=0.5,
            label=f"{short_lbl[tool]} (YLS: P7-Tyr)",
        )
        ax0.scatter(
            sw["p7_hla_atom_contacts_4p2A"],
            sw["p7_tip_max_height_A"],
            facecolors="white",
            edgecolors=col,
            marker=mk,
            s=56,
            alpha=0.92,
            linewidths=1.45,
            label=f"{short_lbl[tool]} (WT: P7-Asn)",
        )
    ax0.set_xlabel("P7 ↔ HLA Heavy-Atom Contacts (< 4.2 Å)")
    ax0.set_ylabel("P7 Side-Chain Max Tip Height Toward TCR (Å)")
    ax0.set_title("A. Direct P7 Neoantigen Signature (Tyr vs Asn)")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=7.0, loc="best", ncol=1, framealpha=0.9)

    # Panel B: P7 chi1 rotamer vs P7 polar tip height (UP vs DOWN P7-Tyr vs P7-Asn)
    ax1 = axes[1]
    for tool in TOOLS_3:
        col = TOOL_COLORS[tool]
        mk = TOOL_MARKERS[tool]
        sy = df_joint[(df_joint["target_id"] == "YLS") & (df_joint["tool"] == tool)]
        sw = df_joint[(df_joint["target_id"] == "YLS_WT") & (df_joint["tool"] == tool)]
        ax1.scatter(
            sy["p7_chi1_deg"],
            sy["p7_polar_tip_height_A"],
            color=col,
            marker=mk,
            s=52,
            alpha=0.88,
            edgecolors="#111827",
            linewidths=0.5,
        )
        ax1.scatter(
            sw["p7_chi1_deg"],
            sw["p7_polar_tip_height_A"],
            facecolors="white",
            edgecolors=col,
            marker=mk,
            s=56,
            alpha=0.92,
            linewidths=1.45,
        )
    for cl in yls_2t["selected"]:
        gi = cl["medoid_idx"]
        ax1.annotate(
            f"YLS {cl['conformer_id']}",
            (joint_recs[gi]["p7_chi1_deg"], joint_recs[gi]["p7_polar_tip_height_A"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#991B1B",
        )
    ax1.set_xlim(-185, 185)
    ax1.set_ylim(8.8, 19.7)
    ax1.set_xlabel("P7 Side-Chain χ1 Dihedral Angle (deg)")
    ax1.set_ylabel("P7 Polar Tip Height (Tyr-OH vs Asn-OD1/ND2, Å)")
    ax1.set_title("B. P7 χ1 Rotamer Switch vs Solvent-Facing Polar Tip")
    ax1.grid(alpha=0.25)

    # Panel C: Conformer-level specificity scorecard for YLS selected conformers
    ax2 = axes[2]
    sel_yls_df = df_conf[
        (df_conf["target_id"] == "YLS") & (df_conf["selected_for_panel"])
    ].reset_index(drop=True)
    cx = np.arange(len(sel_yls_df))
    bw = 0.25
    b1 = ax2.bar(
        cx - bw,
        sel_yls_df["delta_p7_tip_vs_wt_A"],
        width=bw,
        color="#DC2626",
        edgecolor="#111827",
        label="ΔP7 Max Tip Height vs WT (Å)",
    )
    b2 = ax2.bar(
        cx,
        sel_yls_df["p7_oh_min_dist_to_wt_sc_A"],
        width=bw,
        color="#2563EB",
        edgecolor="#111827",
        label="P7-OH Min Dist to WT P7-Asn (Å)",
    )
    b3 = ax2.bar(
        cx + bw,
        sel_yls_df["med_opp_sh_A"],
        width=bw,
        color="#10B981",
        edgecolor="#111827",
        label="Median Shared-Heavy Shift vs WT (Å)",
    )
    for bars in (b1, b2, b3):
        for b in bars:
            val = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                val + (0.08 if val >= 0 else -0.25),
                f"{val:+.2f}" if bars is b1 else f"{val:.2f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=7.3,
                fontweight="bold",
            )
    ax2.axhline(0.0, color="#111827", lw=0.9)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(
        [
            f"{r['conformer_id']}\n({short_lbl[r['medoid_tool']]}, n={r['size']})"
            for _, r in sel_yls_df.iterrows()
        ],
        fontsize=8.2,
    )
    ax2.set_ylabel("Distance / Protrusion Delta (Å)")
    ax2.set_title("C. YLS Conformer Specificity Scorecard vs YLS_WT")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.2, loc="best")

    fig.suptitle(
        "Figure 3. P7 (N→Y) Microenvironment, Rotamer Coupling, and Conformer Specificity",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(fig_dir / "fig03_p7_microenv_rotamers_and_selectivity.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: ENSEMBLE SPREAD, STAGE 2 OPENMM QC, AND MODAL COST
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=300)
    tx = np.arange(len(TOOLS_3))
    yls_spread = [
        float(df_tool_comp[df_tool_comp["tool"] == t]["yls_mean_pair_p48_symm_A"].iloc[0])
        for t in TOOLS_3
    ]
    wt_spread = [
        float(df_tool_comp[df_tool_comp["tool"] == t]["wt_mean_pair_p48_symm_A"].iloc[0])
        for t in TOOLS_3
    ]
    axes[0].bar(
        tx - 0.18,
        yls_spread,
        width=0.35,
        color="#DC2626",
        edgecolor="#111827",
        label="YLS (P7-Tyr)",
    )
    axes[0].bar(
        tx + 0.18,
        wt_spread,
        width=0.35,
        color="#64748B",
        edgecolor="#111827",
        label="YLS_WT (P7-Asn)",
    )
    for ib, (vy, vw) in enumerate(zip(yls_spread, wt_spread, strict=True)):
        axes[0].text(ib - 0.18, vy + 0.02, f"{vy:.2f}", ha="center", va="bottom", fontsize=8.0)
        axes[0].text(ib + 0.18, vw + 0.02, f"{vw:.2f}", ha="center", va="bottom", fontsize=8.0)
    axes[0].set_xticks(tx)
    axes[0].set_xticklabels([TOOL_LABELS[t] for t in TOOLS_3], fontsize=8.5)
    axes[0].set_ylabel("Mean Intra-Tool Pairwise P4–P8 Symm-Heavy RMSD (Å)")
    axes[0].set_title("A. Ensemble Spread by Predictor (YLS vs YLS_WT)")
    axes[0].set_ylim(0, max(yls_spread + wt_spread) * 1.25)
    axes[0].legend(fontsize=8.0)
    axes[0].grid(axis="y", alpha=0.25)

    df_wt_only = df_joint[df_joint["target_id"] == "YLS_WT"]
    for t in TOOLS_3:
        sub = df_wt_only[df_wt_only["tool"] == t]
        axes[1].scatter(
            sub["shift_pep_heavy_A"],
            sub["delta_energy_kj"] / 1000.0,
            color=TOOL_COLORS[t],
            marker=TOOL_MARKERS[t],
            s=48,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.4,
            label=f"{TOOL_LABELS[t]} (post2.2={int(sub['clashes_post_2p2'].sum())})",
        )
    sing = df_wt_only[df_wt_only["clashes_post_2p0"] > 0]
    for _, sr in sing.iterrows():
        axes[1].annotate(
            f"Quarantined GBn2 singularity\n({sr['tool']}/{sr['sample_id']})",
            (sr["shift_pep_heavy_A"], sr["delta_energy_kj"] / 1000.0),
            xytext=(14, 18),
            textcoords="offset points",
            fontsize=7.3,
            color="#991B1B",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 0.9},
        )
    axes[1].axvline(0.75, color="#991B1B", ls=":", lw=1.1, label="Shift Flag (0.75 Å)")
    axes[1].set_xlabel("Peptide All-Heavy Shift Raw → Min (Å)")
    axes[1].set_ylabel("OpenMM ΔPotential Energy (10³ kJ/mol)")
    axes[1].set_title("B. YLS_WT Stage 2 OpenMM Minimization QC (60 Models)")
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].grid(alpha=0.25)

    c_lbls = [TOOL_LABELS[t] for t in TOOLS_3] + ["Stage 2\nOpenMM (60)"]
    c_cols = [TOOL_COLORS[t] for t in TOOLS_3] + ["#4B5563"]
    c_usd = [s1_cost_sum[t]["cost_usd"] for t in TOOLS_3] + [s2_cost]
    cx_c = np.arange(len(c_lbls))
    bars = axes[2].bar(cx_c, c_usd, color=c_cols, edgecolor="#111827", linewidth=0.7)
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
    axes[2].set_xticks(cx_c)
    axes[2].set_xticklabels(c_lbls, rotation=15, ha="right", fontsize=8.3)
    axes[2].set_ylabel("Measured Modal Compute Cost (USD)")
    axes[2].set_title(f"C. YLS_WT 3-Tool Run Spend (Total = ${s1_total_usd + s2_cost:.2f} USD)")
    axes[2].set_ylim(0, max(c_usd) * 1.28)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_ylswt_heterogeneity_qc_and_cost.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # 3D PYMOL ALIGNMENT & UCSF CHIMERAX BUNDLE (.cxc + .zip)
    # =========================================================================
    # Clean stale aligned CIFs before writing fresh set
    for old_f in chx_struct_dir.glob("*.cif"):
        old_f.unlink()

    aligned_paths: dict[str, Path] = {}

    def _stage_rep(key: str, global_idx: int) -> Path:
        out_p = chx_struct_dir / f"{key}.cif"
        _write_aligned_cif(
            joint_models[global_idx].path, ref_groove_ca, joint_models[global_idx], out_p
        )
        aligned_paths[key] = out_p
        return out_p

    # Stage selected Two-Track conformers for YLS and YLS_WT
    yls_hex_rgb = [
        ("#DC2626", [0.86, 0.15, 0.15]),
        ("#06B6D4", [0.02, 0.71, 0.83]),
        ("#D97706", [0.85, 0.47, 0.02]),
        ("#7C3AED", [0.49, 0.23, 0.93]),
    ]
    wt_hex_rgb = [
        ("#1E293B", [0.12, 0.16, 0.23]),
        ("#16A34A", [0.09, 0.64, 0.29]),
        ("#64748B", [0.39, 0.45, 0.55]),
    ]
    basin_specs: list[tuple[str, str, str, list[float], bool]] = []  # (key, lbl, hex, rgb, is_wt)

    for idx_c, cl in enumerate(yls_2t["selected"]):
        key = f"YLS_{cl['conformer_id']}_{cl['medoid_tool']}_{cl['medoid_sample']}"
        _stage_rep(key, cl["medoid_idx"])
        hx, rgb = yls_hex_rgb[idx_c % len(yls_hex_rgb)]
        lbl = f"YLS {cl['conformer_id']} ({short_lbl[cl['medoid_tool']]}, n={cl['size']}, P7-Tyr)"
        basin_specs.append((key, lbl, hx, rgb, False))

    for idx_c, cl in enumerate(wt_2t["selected"]):
        key = f"YLS_WT_{cl['conformer_id']}_{cl['medoid_tool']}_{cl['medoid_sample']}"
        _stage_rep(key, n_yls + cl["medoid_idx"])
        hx, rgb = wt_hex_rgb[idx_c % len(wt_hex_rgb)]
        lbl = (
            f"YLS_WT {cl['conformer_id']} ({short_lbl[cl['medoid_tool']]}, n={cl['size']}, P7-Asn)"
        )
        basin_specs.append((key, lbl, hx, rgb, True))

    for t in TOOLS_3:
        _stage_rep(f"YLS_{t}_c0", tool_med0_idx[("YLS", t)])
        _stage_rep(f"YLS_WT_{t}_c0", tool_med0_idx[("YLS_WT", t)])

    def _setup_conformer_scene(cmd: Any, view_idx: int) -> None:
        ref_key = basin_specs[0][0]
        cmd.load(str(aligned_paths[ref_key]), "ref_mhc")
        cmd.hide("everything", "all")
        cmd.show("cartoon", "ref_mhc and chain A+B")
        cmd.color("gray85", "ref_mhc and chain A")
        cmd.color("gray70", "ref_mhc and chain B")
        cmd.set("cartoon_transparency", 0.35 if view_idx < 2 else 0.0, "ref_mhc")
        cmd.select("pep_ref", "ref_mhc and chain C")

        for obj_key, _, _, rgb, is_wt in basin_specs:
            cmd.load(str(aligned_paths[obj_key]), obj_key)
            cmd.hide("everything", obj_key)
            cname = f"col_{obj_key}"
            cmd.set_color(cname, rgb)
            cmd.show("cartoon", f"{obj_key} and chain C")
            cmd.show("sticks", f"{obj_key} and chain C")
            cmd.color(cname, f"{obj_key} and chain C")
            cmd.set("stick_radius", 0.18 if is_wt else 0.15, obj_key)
            # Highlight mutated P7 side chain prominently
            cmd.set("stick_radius", 0.28, f"{obj_key} and chain C and resi 7")

    _capture_3view_pymol(
        align_dir / "align_YLS_vs_YLS_WT_conformers_3d.png",
        "YLS (YLSGLNYLV, P7-Tyr) vs YLS_WT (YLSGLNNLV, P7-Asn) - Two-Track Conformers",
        [(lbl, _hex_to_rgb255(hx)) for _, lbl, hx, _, _ in basin_specs],
        _setup_conformer_scene,
        align_dir,
    )

    def _setup_bytool_scene(cmd: Any, view_idx: int) -> None:
        cmd.load(str(aligned_paths["YLS_boltz2_xray_c0"]), "ref_mhc")
        cmd.hide("everything", "all")
        cmd.show("cartoon", "ref_mhc and chain A+B")
        cmd.color("gray85", "ref_mhc and chain A")
        cmd.color("gray70", "ref_mhc and chain B")
        cmd.set("cartoon_transparency", 0.35 if view_idx < 2 else 0.0, "ref_mhc")
        cmd.select("pep_ref", "ref_mhc and chain C")

        for t in TOOLS_3:
            rgb = PYMOL_COLORS[t]
            rgb_wt = [min(1.0, c * 0.50 + 0.45) for c in rgb]
            ky = f"YLS_{t}_c0"
            kw = f"YLS_WT_{t}_c0"
            cmd.load(str(aligned_paths[ky]), ky)
            cmd.load(str(aligned_paths[kw]), kw)
            cmd.hide("everything", f"{ky} or {kw}")
            cmd.set_color(f"col_{ky}", rgb)
            cmd.set_color(f"col_{kw}", rgb_wt)
            cmd.show("cartoon", f"{ky} and chain C")
            cmd.show("sticks", f"{ky} and chain C")
            cmd.color(f"col_{ky}", f"{ky} and chain C")
            cmd.set("stick_radius", 0.21, ky)
            cmd.show("sticks", f"{kw} and chain C")
            cmd.color(f"col_{kw}", f"{kw} and chain C")
            cmd.set("stick_radius", 0.11, kw)

    _capture_3view_pymol(
        align_dir / "align_YLS_vs_YLS_WT_by_tool_3d.png",
        "YLS (thick saturated) vs YLS_WT (thin pastel) - Per-Method Medoids (3 Tools)",
        [(TOOL_LABELS[t], _hex_to_rgb255(TOOL_COLORS[t])) for t in TOOLS_3],
        _setup_bytool_scene,
        align_dir,
    )

    # Write ChimeraX .cxc script + README and zip bundle
    cxc_lines = [
        "# UCSF ChimeraX specificity view: YLS (YLSGLNYLV, P7-Tyr) vs YLS_WT (YLSGLNNLV, P7-Asn)",
        "# Pre-aligned on HLA-A*02:01 alpha1-alpha2 groove (residues 1-180).",
        "set bgColor white",
    ]
    for idx_m, (obj_key, lbl, hx, _, _) in enumerate(basin_specs, 1):
        cxc_lines.append(f"# Model #{idx_m}: {lbl}")
        cxc_lines.append(f"open aligned_structures/{obj_key}.cif")
        if idx_m == 1:
            cxc_lines.append("hide #1 atoms")
            cxc_lines.append("show #1/A,B cartoons")
            cxc_lines.append("color #1/A #d1d5db cartoons")
            cxc_lines.append("color #1/B #9ca3af cartoons")
            cxc_lines.append("transparency #1/A,B 35 cartoons")
            # Show key HLA groove contacts around P7 (W147, V152, Q155, R97, Y116)
            cxc_lines.append("show #1/A:97,116,147,152,155 atoms")
            cxc_lines.append("style #1/A:97,116,147,152,155 stick")
            cxc_lines.append("color #1/A:97,116,147,152,155 #94a3b8")
        else:
            cxc_lines.append(f"hide #{idx_m} cartoons")
            cxc_lines.append(f"hide #{idx_m} atoms")
        cxc_lines.append(f"show #{idx_m}/C cartoons")
        cxc_lines.append(f"show #{idx_m}/C atoms")
        cxc_lines.append(f"style #{idx_m}/C stick")
        cxc_lines.append(f"color #{idx_m}/C {hx}")
    cxc_lines.extend(["view #1/C pad 0.25", "lighting soft"])
    cxc_path = chx_dir / "align_YLS_vs_YLS_WT_conformers.cxc"
    cxc_path.write_text("\n".join(cxc_lines) + "\n", encoding="utf-8")

    readme_lines = [
        "UCSF ChimeraX Inspection Bundle: YLS (YLSGLNYLV) vs YLS_WT (YLSGLNNLV)",
        "======================================================================",
        "1. Unzip this archive into a local folder.",
        "2. Open UCSF ChimeraX and run: open align_YLS_vs_YLS_WT_conformers.cxc",
        "   (or double-click align_YLS_vs_YLS_WT_conformers.cxc).",
        "",
        "Loaded Models (all pre-aligned on HLA-A*02:01 alpha1/alpha2 groove 1-180):",
    ]
    for idx_m, (obj_key, lbl, hx, _, _) in enumerate(basin_specs, 1):
        readme_lines.append(f"  #{idx_m}: {lbl}  [{hx}]  -> aligned_structures/{obj_key}.cif")
    readme_lines.append(
        "\nHLA groove reference sticks shown on #1/A: Arg97, Tyr116, Trp147, Val152, Gln155."
    )
    readme_path = chx_dir / "README.txt"
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    zip_path = wt_dir / "chimerax_YLS_vs_YLS_WT_conformers.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(cxc_path, "align_YLS_vs_YLS_WT_conformers.cxc")
        zf.write(readme_path, "README.txt")
        for obj_key, _, _, _, _ in basin_specs:
            p = aligned_paths[obj_key]
            zf.write(p, f"aligned_structures/{p.name}")

    # Console summary
    print("=== TWO-TRACK SYMM-CORRECTED CONFORMERS & SPECIFICITY ===", flush=True)
    print(
        df_conf[
            [
                "target_id",
                "track",
                "conformer_id",
                "selected_for_panel",
                "size",
                "n_unique_seeds",
                "medoid_tool",
                "medoid_sample",
                "p7_chi1_deg",
                "p7_tip_max_height_A",
                "delta_p7_tip_vs_wt_A",
                "p7_oh_min_dist_to_wt_sc_A",
                "nn_opp_ca_A",
                "nn_opp_sh_A",
                "p7_hla_hbonds",
                "p7_intra_hbonds",
            ]
        ].to_string(index=False)
    )
    print("\n=== YLS vs YLS_WT BY TOOL ===", flush=True)
    print(df_tool_comp.drop(columns=["medoid_per_pos_ca_A"]).to_string(index=False))
    print("\n=== PER-RESIDUE YLS vs YLS_WT ===", flush=True)
    print(df_per_pos.to_string(index=False))
    print("\n=== P7 POLAR H-BOND NETWORK (OUT OF 60 MODELS EACH) ===", flush=True)
    print(json.dumps(hbond_summary, indent=2))
    print(
        f"\n[Done] YLS_WT 3-tool total cost=${cost_payload['grand_total_cost_usd']:.4f} | "
        f"ChimeraX zip: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze YLS vs YLS_WT ensemble specificity")
    parser.add_argument("--yls-run", default="20261214-pMHC-ensemble-run")
    parser.add_argument("--wt-run", default="20261214-pMHC-YLS_WT-specificity")
    args = parser.parse_args()
    run_specificity_analysis(args.yls_run, args.wt_run)


if __name__ == "__main__":
    main()
