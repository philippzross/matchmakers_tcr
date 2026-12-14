"""Analysis, clustering, anomaly triage, visualization, and ChimeraX generation
for 20261213-pMHC-ensemble-smoke-test (9X7U).

Usage:
    python3 scripts/analyze_ensemble_smoke_test.py --phase A --step mhcdiff_cluster
    python3 scripts/analyze_ensemble_smoke_test.py --phase A --step full_cluster
    python3 scripts/analyze_ensemble_smoke_test.py --phase B
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gemmi
import matplotlib
import numpy as np
import pandas as pd
from Bio import Align
from PIL import Image, ImageDraw, ImageFont
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modal_apps.pmhc_targets import (
    ENSEMBLE_SMOKE_RUN_NAME,
    HLA_A0201_HEAVY,
    HUMAN_B2M,
    MODAL_GPU_RATE_PER_SEC,
)

RESULTS_DIR = Path(f"results/{ENSEMBLE_SMOKE_RUN_NAME}")
EMPIRICAL_DIR = RESULTS_DIR / "empirical_pdbs"
RAW_DIR = RESULTS_DIR / "raw"
MIN_DIR = RESULTS_DIR / "minimized_dry"
EXP_HYD_DIR = RESULTS_DIR / "medoids_explicit_hydrated"
EXP_DRY_DIR = RESULTS_DIR / "medoids_explicit_dry"
METRICS_DIR = RESULTS_DIR / "metrics"
FIG_DIR = RESULTS_DIR / "figures"
ALIGN_PNG_DIR = RESULTS_DIR / "alignments_png"
CHIMERAX_DIR = RESULTS_DIR / "chimerax"
CHIMERAX_STRUCT_DIR = CHIMERAX_DIR / "aligned_structures"

REMOTE_RUNS_ROOT = f"/runs/{ENSEMBLE_SMOKE_RUN_NAME}"

ALL_ATOM_TOOLS = ["boltz2_xray", "boltz2_md", "protenix", "esmfold2", "mhcfine"]
FULL_COMPLEX_TOOLS = ["boltz2_xray", "boltz2_md", "protenix", "esmfold2", "mhcdiff_medoids"]

TOOL_LABELS = {
    "boltz2_xray": "Boltz-2 (X-ray)",
    "boltz2_md": "Boltz-2 (MD)",
    "protenix": "Protenix (v1.0.0)",
    "esmfold2": "ESMFold2.1 (L4)",
    "mhcfine": "MHC-Fine (Groove)",
    "mhcdiff": "MHC-Diff (100k CA)",
    "mhcdiff_medoids": "MHC-Diff (Rebuilt)",
    "crystal_dry_ctrl": "9X7U Dry Crystal Ctrl",
}

TOOL_COLORS = {
    "boltz2_xray": "#1d4ed8",  # Deep royal blue
    "boltz2_md": "#0891b2",  # Cyan/teal
    "protenix": "#7c3aed",  # Violet
    "esmfold2": "#ea580c",  # Burnt orange
    "mhcfine": "#db2777",  # Magenta/rose
    "mhcdiff": "#059669",  # Emerald green
    "mhcdiff_medoids": "#059669",  # Emerald green
    "crystal_dry_ctrl": "#374151",  # Charcoal
    "crystal": "#111827",
    "crystal_asu2": "#6b7280",
}

PYMOL_COLORS = {
    "crystal": [0.22, 0.22, 0.22],
    "crystal_dry_ctrl": [0.45, 0.45, 0.45],
    "boltz2_xray": [0.11, 0.31, 0.85],
    "boltz2_md": [0.03, 0.57, 0.70],
    "protenix": [0.49, 0.23, 0.93],
    "esmfold2": [0.92, 0.35, 0.05],
    "mhcfine": [0.86, 0.15, 0.47],
    "mhcdiff_medoids": [0.02, 0.59, 0.41],
}

_ALIGNER = Align.PairwiseAligner()
_ALIGNER.mode = "global"
_ALIGNER.match_score = 2.0
_ALIGNER.mismatch_score = -5.0
_ALIGNER.open_gap_score = -10.0
_ALIGNER.extend_gap_score = -1.0

TARGET_PEPTIDE = "AMDLGIHKV"
_PYMOL_STARTED = False


@dataclass
class PMHCModel:
    sample_id: str
    tool: str
    stage: str
    heavy_ca: np.ndarray  # [275, 3] NaN where unmodeled
    b2m_ca: np.ndarray | None  # [99, 3] or None
    pep_ca: np.ndarray  # [9, 3]
    pep_res: dict[int, gemmi.Residue] = field(default_factory=dict)
    heavy_atoms_all: np.ndarray | None = None
    pep_atoms_all: np.ndarray | None = None
    waters_xyz: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    waters_occ: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    path: Path | None = None


def _extract_poly_residues(ch: gemmi.Chain) -> list[tuple[gemmi.Residue, str]]:
    out = []
    for r in ch.get_polymer():
        if r.find_atom("CA", "*") is None:
            continue
        info = gemmi.find_tabulated_residue(r.name)
        aa = info.one_letter_code.upper() if info.one_letter_code else "X"
        if aa == " ":
            aa = "X"
        out.append((r, aa))
    return out


def _align_to_canonical(
    residues: list[tuple[gemmi.Residue, str]], canon_seq: str
) -> tuple[np.ndarray, dict[int, gemmi.Residue]]:
    obs_seq = "".join(aa for _, aa in residues)
    aln = _ALIGNER.align(canon_seq, obs_seq)[0]
    q_blocks, t_blocks = aln.aligned
    ca_arr = np.full((len(canon_seq), 3), np.nan, dtype=np.float64)
    res_map: dict[int, gemmi.Residue] = {}
    for (qs, qe), (ts, te) in zip(q_blocks, t_blocks, strict=False):
        for qi, ti in zip(range(qs, qe), range(ts, te), strict=False):
            if canon_seq[qi] == obs_seq[ti]:
                r = residues[ti][0]
                ca = r.find_atom("CA", "*")
                if ca is not None:
                    ca_arr[qi] = [ca.pos.x, ca.pos.y, ca.pos.z]
                res_map[qi + 1] = r
    return ca_arr, res_map


def load_structure(
    path: Path,
    tool: str,
    stage: str,
    sample_id: str,
    copy_index: int = 0,
) -> PMHCModel:
    st = gemmi.read_structure(str(path))
    m = st[0]
    heavy_cands: list[list[tuple[gemmi.Residue, str]]] = []
    b2m_cands: list[list[tuple[gemmi.Residue, str]]] = []
    pep_cands: list[list[tuple[gemmi.Residue, str]]] = []
    wat_xyz = []
    wat_occ = []

    for ch in m:
        res = _extract_poly_residues(ch)
        if res:
            seq = "".join(aa for _, aa in res)
            if len(res) >= 170 and ("GSHSM" in seq or "SHSMR" in seq):
                heavy_cands.append(res)
            elif 90 <= len(res) <= 110 and ("IQRTP" in seq or "QRTPK" in seq):
                b2m_cands.append(res)
            elif len(res) == len(TARGET_PEPTIDE):
                pep_cands.append(res)
        for r in ch:
            if r.name in ("HOH", "WAT"):
                for a in r:
                    if a.element.name == "O":
                        wat_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        wat_occ.append(a.occ)

    if copy_index >= len(heavy_cands) or copy_index >= len(pep_cands):
        raise ValueError(f"Missing Heavy/Peptide copy {copy_index} in {path}")

    h_res = heavy_cands[copy_index]
    p_res = pep_cands[copy_index]
    b_res = b2m_cands[copy_index] if copy_index < len(b2m_cands) else None

    heavy_ca, _ = _align_to_canonical(h_res, HLA_A0201_HEAVY)
    pep_ca, pep_map = _align_to_canonical(p_res, TARGET_PEPTIDE)
    b2m_ca = _align_to_canonical(b_res, HUMAN_B2M)[0] if b_res is not None else None

    return PMHCModel(
        sample_id=sample_id,
        tool=tool,
        stage=stage,
        heavy_ca=heavy_ca,
        b2m_ca=b2m_ca,
        pep_ca=pep_ca,
        pep_res=pep_map,
        waters_xyz=(
            np.asarray(wat_xyz, dtype=np.float64) if wat_xyz else np.empty((0, 3), dtype=np.float64)
        ),
        waters_occ=(
            np.asarray(wat_occ, dtype=np.float64) if wat_occ else np.empty((0,), dtype=np.float64)
        ),
        path=path,
    )


def kabsch_transform(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(mobile).all(axis=1) & np.isfinite(ref).all(axis=1)
    p_pts = mobile[mask]
    q_pts = ref[mask]
    cp, cq = p_pts.mean(axis=0), q_pts.mean(axis=0)
    h_mat = (p_pts - cp).T @ (q_pts - cq)
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    r_mat = vt_mat.T @ u_mat.T
    if np.linalg.det(r_mat) < 0:
        vt_mat[-1, :] *= -1.0
        r_mat = vt_mat.T @ u_mat.T
    t_vec = cq - cp @ r_mat.T
    return r_mat, t_vec


def apply_transform(pts: np.ndarray, r_mat: np.ndarray, t_vec: np.ndarray) -> np.ndarray:
    return pts @ r_mat.T + t_vec


def ca_rmsd(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    dists = np.linalg.norm(a - b, axis=1)
    valid = np.isfinite(dists)
    if not np.any(valid):
        return float("nan"), dists
    return float(np.sqrt(np.mean(dists[valid] ** 2))), dists


def extract_groove_aligned_peptide_heavy(
    model: PMHCModel, ref_groove_ca: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, str], np.ndarray]]:
    """Superpose model onto ref_groove_ca ([:180]) and return aligned CA + heavy atom dict."""
    r_mat, t_vec = kabsch_transform(model.heavy_ca[:180], ref_groove_ca[:180])
    pep_ca_al = apply_transform(model.pep_ca, r_mat, t_vec)
    heavy_dict: dict[tuple[int, str], np.ndarray] = {}
    for pos in range(1, 10):
        res = model.pep_res.get(pos)
        if res is None:
            continue
        for a in res:
            if not a.is_hydrogen() and a.altloc in ("\x00", " ", "A", ""):
                key = (pos, a.name)
                if key not in heavy_dict:
                    xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    heavy_dict[key] = xyz @ r_mat.T + t_vec
    return r_mat, t_vec, pep_ca_al, heavy_dict


def aligned_heavy_rmsd(
    h1: dict[tuple[int, str], np.ndarray],
    h2: dict[tuple[int, str], np.ndarray],
) -> float:
    keys = sorted(set(h1) & set(h2))
    if not keys:
        return float("nan")
    arr1 = np.array([h1[k] for k in keys], dtype=np.float64)
    arr2 = np.array([h2[k] for k in keys], dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum((arr1 - arr2) ** 2, axis=1))))


def evaluate_vs_crystal(model: PMHCModel, cryst_ref: PMHCModel) -> dict[str, Any]:
    """Compute per-chain RMSD of `model` against `cryst_ref` in alpha1-alpha2 groove frame."""
    r_mat, t_vec = kabsch_transform(model.heavy_ca[:180], cryst_ref.heavy_ca[:180])
    h_al = apply_transform(model.heavy_ca, r_mat, t_vec)
    p_al = apply_transform(model.pep_ca, r_mat, t_vec)

    heavy_full_rmsd, _ = ca_rmsd(h_al, cryst_ref.heavy_ca)
    groove_rmsd, _ = ca_rmsd(h_al[:180], cryst_ref.heavy_ca[:180])
    alpha3_rmsd, _ = ca_rmsd(h_al[180:], cryst_ref.heavy_ca[180:])

    b2m_grv_rmsd = b2m_self_rmsd = float("nan")
    if model.b2m_ca is not None and cryst_ref.b2m_ca is not None:
        b_al = apply_transform(model.b2m_ca, r_mat, t_vec)
        b2m_grv_rmsd, _ = ca_rmsd(b_al, cryst_ref.b2m_ca)
        rb, tb = kabsch_transform(model.b2m_ca, cryst_ref.b2m_ca)
        b2m_self_rmsd, _ = ca_rmsd(apply_transform(model.b2m_ca, rb, tb), cryst_ref.b2m_ca)

    pep_ca_rmsd, pep_per_pos = ca_rmsd(p_al, cryst_ref.pep_ca)
    bulge_ca_rmsd, _ = ca_rmsd(p_al[3:8], cryst_ref.pep_ca[3:8])

    _, _, _, mob_h = extract_groove_aligned_peptide_heavy(model, cryst_ref.heavy_ca)
    _, _, _, ref_h = extract_groove_aligned_peptide_heavy(cryst_ref, cryst_ref.heavy_ca)
    pep_heavy_rmsd = aligned_heavy_rmsd(mob_h, ref_h)

    return {
        "heavy_full_ca_rmsd": round(heavy_full_rmsd, 4) if math.isfinite(heavy_full_rmsd) else None,
        "groove_ca_rmsd": round(groove_rmsd, 4),
        "alpha3_ca_rmsd": round(alpha3_rmsd, 4) if math.isfinite(alpha3_rmsd) else None,
        "b2m_grv_ca_rmsd": round(b2m_grv_rmsd, 4) if math.isfinite(b2m_grv_rmsd) else None,
        "b2m_self_ca_rmsd": round(b2m_self_rmsd, 4) if math.isfinite(b2m_self_rmsd) else None,
        "pep_ca_rmsd": round(pep_ca_rmsd, 4),
        "pep_bulge_ca_rmsd": round(bulge_ca_rmsd, 4),
        "pep_heavy_rmsd": round(pep_heavy_rmsd, 4) if math.isfinite(pep_heavy_rmsd) else None,
        "pep_per_pos_ca": [round(float(x), 3) for x in pep_per_pos],
    }


def gromos_cluster(dist_mat: np.ndarray, cutoff: float) -> dict[str, Any]:
    """Daura/GROMOS neighbor-radius clustering selecting exact cluster medoids."""
    n = dist_mat.shape[0]
    unassigned = set(range(n))
    labels = [-1] * n
    clusters: list[dict[str, Any]] = []
    cid = 0
    while unassigned:
        idx_list = sorted(unassigned)
        best_center = None
        best_members: list[int] = []
        for i in idx_list:
            nbrs = [j for j in idx_list if dist_mat[i, j] <= cutoff]
            if len(nbrs) > len(best_members):
                best_center = i
                best_members = nbrs
        assert best_center is not None
        sub = dist_mat[np.ix_(best_members, best_members)]
        medoid_local = int(np.argmin(sub.mean(axis=1)))
        medoid_idx = best_members[medoid_local]
        for m in best_members:
            labels[m] = cid
            unassigned.discard(m)
        mean_intra = (
            float(sub[np.triu_indices(len(best_members), k=1)].mean())
            if len(best_members) > 1
            else 0.0
        )
        clusters.append(
            {
                "cluster_id": cid,
                "size": len(best_members),
                "fraction": round(len(best_members) / float(n), 4),
                "gromos_seed_idx": best_center,
                "medoid_idx": medoid_idx,
                "member_indices": best_members,
                "mean_intra_rmsd": round(mean_intra, 4),
            }
        )
        cid += 1

    probs = np.array([c["size"] / float(n) for c in clusters], dtype=np.float64)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    return {
        "cutoff": cutoff,
        "n_clusters": len(clusters),
        "top1_fraction": clusters[0]["fraction"] if clusters else 0.0,
        "shannon_entropy": round(entropy, 4),
        "labels": labels,
        "clusters": clusters,
    }


def hierarchical_cluster(dist_mat: np.ndarray, cutoff: float) -> list[int]:
    n = dist_mat.shape[0]
    if n <= 1:
        return [0] * n
    z = linkage(squareform(dist_mat, checks=False), method="average")
    labs = fcluster(z, t=cutoff, criterion="distance")
    return [int(x - 1) for x in labs]


def pairwise_ca_matrix(ca_list: list[np.ndarray]) -> np.ndarray:
    n = len(ca_list)
    arr = np.stack(ca_list, axis=0)  # [N, 9, 3]
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        diff = arr - arr[i : i + 1]
        mat[i] = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=1))
    return mat


def pairwise_heavy_matrix(heavy_dicts: list[dict[tuple[int, str], np.ndarray]]) -> np.ndarray:
    n = len(heavy_dicts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    common_keys = sorted(set.intersection(*(set(d.keys()) for d in heavy_dicts)))
    arr = np.array([[d[k] for k in common_keys] for d in heavy_dicts], dtype=np.float64)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        diff = arr - arr[i : i + 1]
        mat[i] = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=1))
    return mat


def classical_mds_2d(dist_mat: np.ndarray) -> np.ndarray:
    n = dist_mat.shape[0]
    if n < 3:
        return np.zeros((n, 2), dtype=np.float64)
    d2 = dist_mat**2
    j_mat = np.eye(n) - np.ones((n, n)) / float(n)
    b_mat = -0.5 * (j_mat @ d2 @ j_mat)
    evals, evecs = np.linalg.eigh(b_mat)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    pos_evals = np.maximum(evals[:2], 0.0)
    return evecs[:, :2] * np.sqrt(pos_evals)[None, :]


def run_phase_a_mhcdiff_cluster() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    cryst_ref = load_structure(EMPIRICAL_DIR / "9X7U.cif", "crystal", "empirical", "9X7U_copy1", 0)
    meta = json.loads((RAW_DIR / "mhcdiff" / "metadata.json").read_text(encoding="utf-8"))
    samples_meta = meta["targets"]["9X7U"]["samples"]

    valid_models: list[PMHCModel] = []
    valid_meta: list[dict[str, Any]] = []
    valid_pep_ca: list[np.ndarray] = []
    all_ca_rmsds: list[float] = []

    for rec in samples_meta:
        p = RAW_DIR / "mhcdiff" / "9X7U" / rec["file"]
        mod = load_structure(p, "mhcdiff", "raw", rec["sample_id"], 0)
        ev = evaluate_vs_crystal(mod, cryst_ref)
        all_ca_rmsds.append(ev["pep_ca_rmsd"])
        if rec["valid_geometry"]:
            valid_models.append(mod)
            valid_meta.append({**rec, **ev})
            _, _, pep_al, _ = extract_groove_aligned_peptide_heavy(mod, cryst_ref.heavy_ca)
            valid_pep_ca.append(pep_al)

    print(
        f"[MHC-Diff Cluster] Total={len(samples_meta)}, Valid={len(valid_models)} "
        f"({100 * len(valid_models) / max(1, len(samples_meta)):.1f}%), "
        f"all CA mean={np.mean(all_ca_rmsds):.3f} A, min={np.min(all_ca_rmsds):.3f} A",
        flush=True,
    )
    if not valid_models:
        raise RuntimeError("No valid MHC-Diff geometries found for clustering!")

    pw_ca = pairwise_ca_matrix(valid_pep_ca)
    g075 = gromos_cluster(pw_ca, cutoff=0.75)
    g050 = gromos_cluster(pw_ca, cutoff=0.50)
    h075 = hierarchical_cluster(pw_ca, cutoff=0.75)
    ari = adjusted_rand_score(g075["labels"], h075)

    # Pick top clusters covering >= 90% valid population, bounded between 1 and 5 medoids
    selected_clusters = []
    cum = 0.0
    for c in g075["clusters"]:
        if len(selected_clusters) >= 5:
            break
        selected_clusters.append(c)
        cum += c["fraction"]
        if cum >= 0.90 and len(selected_clusters) >= 2:
            break
        if len(selected_clusters) == 1 and c["fraction"] >= 0.90:
            break

    rebuild_jobs = []
    medoid_records = []
    for c in selected_clusters:
        m_idx = c["medoid_idx"]
        rec = valid_meta[m_idx]
        med_id = f"mhcdiff_c{c['cluster_id']}_{rec['sample_id']}"
        medoid_records.append(
            {
                "medoid_id": med_id,
                "cluster_id": c["cluster_id"],
                "cluster_size": c["size"],
                "cluster_fraction": c["fraction"],
                "sample_id": rec["sample_id"],
                "file": rec["file"],
                "pep_ca_rmsd": rec["pep_ca_rmsd"],
                "pep_bulge_ca_rmsd": rec["pep_bulge_ca_rmsd"],
            }
        )
        rebuild_jobs.append(
            {
                "tool": "mhcdiff_medoids",
                "target_id": "9X7U",
                "sample_id": med_id,
                "raw_cif": f"{REMOTE_RUNS_ROOT}/raw/mhcdiff/9X7U/{rec['file']}",
                "rebuilt_raw_cif": f"{REMOTE_RUNS_ROOT}/raw/mhcdiff_medoids/9X7U/{med_id}.cif",
                "min_cif": f"{REMOTE_RUNS_ROOT}/minimized_dry/mhcdiff_medoids/9X7U/{med_id}.cif",
                "rebuild_ca_peptide": True,
                "is_groove_only": False,
            }
        )

    out_summary = {
        "n_total": len(samples_meta),
        "n_valid": len(valid_models),
        "n_divergent_gt10A": sum(1 for r in samples_meta if r["divergent_com_gt10A"]),
        "n_broken_ca": sum(1 for r in samples_meta if r["broken_ca_chain"]),
        "valid_ca_mean": round(float(np.mean([r["pep_ca_rmsd"] for r in valid_meta])), 4),
        "valid_ca_median": round(float(np.median([r["pep_ca_rmsd"] for r in valid_meta])), 4),
        "valid_ca_min": round(float(np.min([r["pep_ca_rmsd"] for r in valid_meta])), 4),
        "gromos_0p75_n_clusters": g075["n_clusters"],
        "gromos_0p75_top1_frac": g075["top1_fraction"],
        "gromos_0p75_entropy": g075["shannon_entropy"],
        "gromos_0p50_n_clusters": g050["n_clusters"],
        "gromos_vs_hier_0p75_ari": round(float(ari), 4),
        "selected_medoids": medoid_records,
    }
    (METRICS_DIR / "mhcdiff_ca_clustering.json").write_text(
        json.dumps(out_summary, indent=2), encoding="utf-8"
    )
    (METRICS_DIR / "mhcdiff_rebuild_jobs.json").write_text(
        json.dumps(rebuild_jobs, indent=2), encoding="utf-8"
    )
    print(json.dumps(out_summary, indent=2))


def run_phase_a_full_cluster() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    cryst1 = load_structure(EMPIRICAL_DIR / "9X7U.cif", "crystal", "empirical", "9X7U_copy1", 0)
    cryst2 = load_structure(
        EMPIRICAL_DIR / "9X7U.cif", "crystal_asu2", "empirical", "9X7U_copy2", 1
    )
    asu2_eval = evaluate_vs_crystal(cryst2, cryst1)

    # Load Stage 2 QC metrics
    qc_map: dict[tuple[str, str], dict[str, Any]] = {}
    for qc_file in ["stage2_implicit_qc.json", "stage2_mhcdiff_rebuild_qc.json"]:
        p = METRICS_DIR / qc_file
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            for row in data["rows"]:
                qc_map[(row["tool"], row["sample_id"])] = row

    # Load confidence metadata per tool
    conf_map: dict[tuple[str, str], dict[str, Any]] = {}
    for tool in ALL_ATOM_TOOLS + ["mhcdiff"]:
        mp = RAW_DIR / tool / "metadata.json"
        if mp.is_file():
            m = json.loads(mp.read_text(encoding="utf-8"))
            for s in m["targets"]["9X7U"]["samples"]:
                conf_map[(tool, s["sample_id"])] = s

    sample_rows: list[dict[str, Any]] = []
    tool_summary_rows: list[dict[str, Any]] = []
    medoid_rows: list[dict[str, Any]] = []
    anomaly_rows: list[dict[str, Any]] = []
    stage4_manifest: list[dict[str, Any]] = []

    pooled_models: list[PMHCModel] = []
    pooled_pep_ca: list[np.ndarray] = []
    pooled_pep_heavy: list[dict[tuple[int, str], np.ndarray]] = []
    pooled_meta: list[dict[str, Any]] = []

    mhcdiff_ca_summary = json.loads((METRICS_DIR / "mhcdiff_ca_clustering.json").read_text())

    # Evaluate each of the 5 all-atom tools (raw vs minimized) + rebuilt mhcdiff_medoids
    tools_to_process = ALL_ATOM_TOOLS + ["mhcdiff_medoids"]
    for tool in tools_to_process:
        if tool == "mhcdiff_medoids":
            files = sorted((MIN_DIR / tool / "9X7U").glob("*.cif"))
            sample_ids = [f.stem for f in files]
        else:
            meta_samples = json.loads((RAW_DIR / tool / "metadata.json").read_text())["targets"][
                "9X7U"
            ]["samples"]
            sample_ids = [s["sample_id"] for s in meta_samples]

        raw_mods: list[PMHCModel] = []
        min_mods: list[PMHCModel] = []
        raw_ca_al, min_ca_al = [], []
        raw_h_al, min_h_al = [], []
        raw_evals, min_evals = [], []

        for sid in sample_ids:
            rp = RAW_DIR / tool / "9X7U" / f"{sid}.cif"
            mp = MIN_DIR / tool / "9X7U" / f"{sid}.cif"
            rmod = load_structure(rp, tool, "raw", sid, 0)
            mmod = load_structure(mp, tool, "minimized_dry", sid, 0)
            raw_mods.append(rmod)
            min_mods.append(mmod)
            _, _, rca, rh = extract_groove_aligned_peptide_heavy(rmod, cryst1.heavy_ca)
            _, _, mca, mh = extract_groove_aligned_peptide_heavy(mmod, cryst1.heavy_ca)
            raw_ca_al.append(rca)
            min_ca_al.append(mca)
            raw_h_al.append(rh)
            min_h_al.append(mh)
            raw_evals.append(evaluate_vs_crystal(rmod, cryst1))
            min_evals.append(evaluate_vs_crystal(mmod, cryst1))

        # Pairwise RMSDs (CA and heavy) on both raw and minimized ensembles
        pw_raw_ca = pairwise_ca_matrix(raw_ca_al)
        pw_min_ca = pairwise_ca_matrix(min_ca_al)
        pw_raw_h = pairwise_heavy_matrix(raw_h_al)
        pw_min_h = pairwise_heavy_matrix(min_h_al)

        raw_g_ca_075 = gromos_cluster(pw_raw_ca, 0.75)
        raw_g_ca_050 = gromos_cluster(pw_raw_ca, 0.50)
        min_g_ca_075 = gromos_cluster(pw_min_ca, 0.75)
        min_g_ca_050 = gromos_cluster(pw_min_ca, 0.50)

        raw_g_h_100 = gromos_cluster(pw_raw_h, 1.00)
        raw_g_h_125 = gromos_cluster(pw_raw_h, 1.25)
        min_g_h_100 = gromos_cluster(pw_min_h, 1.00)
        min_g_h_125 = gromos_cluster(pw_min_h, 1.25)

        hier_min_h = hierarchical_cluster(pw_min_h, 1.00)
        ari_h = adjusted_rand_score(min_g_h_100["labels"], hier_min_h)
        nmi_h = normalized_mutual_info_score(min_g_h_100["labels"], hier_min_h)
        ari_raw_min = adjusted_rand_score(raw_g_h_100["labels"], min_g_h_100["labels"])

        # Per-residue peptide RMSF in minimized ensemble
        mca_stack = np.stack(min_ca_al, axis=0)
        min_rmsf = np.sqrt(
            np.mean(np.sum((mca_stack - mca_stack.mean(0, keepdims=True)) ** 2, axis=2), axis=0)
        )
        mean_pw_ca = (
            float(pw_min_ca[np.triu_indices(len(min_mods), k=1)].mean())
            if len(min_mods) > 1
            else 0.0
        )
        mean_pw_h = (
            float(pw_min_h[np.triu_indices(len(min_mods), k=1)].mean())
            if len(min_mods) > 1
            else 0.0
        )

        # Identify top-1 confidence sample index (on ranking_score if available, else peptide_plddt)
        best_conf_idx = 0
        if tool != "mhcdiff_medoids":
            scores = [
                (
                    conf_map.get((tool, sid), {}).get("ranking_score")
                    or conf_map.get((tool, sid), {}).get("peptide_plddt")
                    or 0.0
                )
                for sid in sample_ids
            ]
            best_conf_idx = int(np.argmax(scores))

        largest_med_idx = min_g_h_100["clusters"][0]["medoid_idx"]
        oracle_ca_idx = int(np.argmin([e["pep_ca_rmsd"] for e in min_evals]))
        oracle_h_idx = int(np.argmin([e["pep_heavy_rmsd"] for e in min_evals]))

        for idx, sid in enumerate(sample_ids):
            c_info = conf_map.get((tool, sid), {})
            qc = qc_map.get((tool, sid), {})
            ev_r = raw_evals[idx]
            ev_m = min_evals[idx]
            raw_cid = raw_g_h_100["labels"][idx]
            min_cid = min_g_h_100["labels"][idx]
            flags = []
            if qc.get("shift_pep_ca_A", 0.0) > 0.35:
                flags.append("high_ca_shift")
            if qc.get("shift_pep_heavy_A", 0.0) > 0.75:
                flags.append("high_heavy_shift")
            if qc.get("clashes_pre_2p0", 0) > 0:
                flags.append("pre_clash_lt2A")
            if qc.get("clashes_post_2p0", 0) > 0:
                flags.append("post_clash_lt2A")
            if qc.get("cis_omega_pre", 0) > 0 or qc.get("cis_short_ca_pre", 0) > 0:
                flags.append("cis_peptide_pre")
            if ari_raw_min < 0.999 and raw_cid != min_cid:
                flags.append("cluster_reassign")

            row_rec = {
                "tool": tool,
                "sample_id": sid,
                "seed": c_info.get("seed"),
                "sub_group": c_info.get("msa_mode") or c_info.get("method") or tool,
                "ranking_score": c_info.get("ranking_score"),
                "iptm": c_info.get("iptm"),
                "global_plddt": c_info.get("global_plddt"),
                "peptide_plddt": c_info.get("peptide_plddt"),
                "pae_pep_mhc": c_info.get("pae_pep_mhc") or c_info.get("pep_mhc_iptm"),
                "raw_pep_ca_rmsd": ev_r["pep_ca_rmsd"],
                "raw_pep_bulge_ca_rmsd": ev_r["pep_bulge_ca_rmsd"],
                "raw_pep_heavy_rmsd": ev_r["pep_heavy_rmsd"],
                "min_pep_ca_rmsd": ev_m["pep_ca_rmsd"],
                "min_pep_bulge_ca_rmsd": ev_m["pep_bulge_ca_rmsd"],
                "min_pep_heavy_rmsd": ev_m["pep_heavy_rmsd"],
                "min_groove_ca_rmsd": ev_m["groove_ca_rmsd"],
                "min_b2m_grv_ca_rmsd": ev_m["b2m_grv_ca_rmsd"],
                "min_b2m_self_ca_rmsd": ev_m["b2m_self_ca_rmsd"],
                "raw_cluster_h100": raw_cid,
                "min_cluster_h100": min_cid,
                "raw_cluster_ca075": raw_g_ca_075["labels"][idx],
                "min_cluster_ca075": min_g_ca_075["labels"][idx],
                "is_top1_conf": idx == best_conf_idx,
                "is_largest_medoid": idx == largest_med_idx,
                **{
                    k: qc.get(k)
                    for k in [
                        "energy_initial_kj",
                        "energy_final_kj",
                        "delta_energy_kj",
                        "shift_pep_ca_A",
                        "shift_pep_heavy_A",
                        "clashes_pre_2p2",
                        "clashes_post_2p2",
                        "clashes_pre_2p0",
                        "clashes_post_2p0",
                        "min_inter_dist_pre_A",
                        "min_inter_dist_post_A",
                        "cis_short_ca_pre",
                        "cis_short_ca_post",
                        "cis_omega_pre",
                        "cis_omega_post",
                    ]
                },
                "anomaly_flags": ";".join(flags),
            }
            sample_rows.append(row_rec)
            if flags:
                anomaly_rows.append(row_rec)

            # Pool into cross-tool landscape
            pooled_models.append(min_mods[idx])
            pooled_pep_ca.append(min_ca_al[idx])
            pooled_pep_heavy.append(min_h_al[idx])
            pooled_meta.append(
                {
                    "tool": tool,
                    "sample_id": sid,
                    "min_pep_ca_rmsd": ev_m["pep_ca_rmsd"],
                    "min_pep_heavy_rmsd": ev_m["pep_heavy_rmsd"],
                    "min_cluster_h100": min_cid,
                    "is_largest_medoid": idx == largest_med_idx,
                    "is_top1_conf": idx == best_conf_idx,
                }
            )

        tool_summary_rows.append(
            {
                "tool": tool,
                "n_samples": len(sample_ids),
                "raw_n_cl_ca_0p50": raw_g_ca_050["n_clusters"],
                "raw_n_cl_ca_0p75": raw_g_ca_075["n_clusters"],
                "min_n_cl_ca_0p50": min_g_ca_050["n_clusters"],
                "min_n_cl_ca_0p75": min_g_ca_075["n_clusters"],
                "raw_n_cl_h_1p00": raw_g_h_100["n_clusters"],
                "min_n_cl_h_1p00": min_g_h_100["n_clusters"],
                "raw_n_cl_h_1p25": raw_g_h_125["n_clusters"],
                "min_n_cl_h_1p25": min_g_h_125["n_clusters"],
                "min_top1_frac_h100": min_g_h_100["top1_fraction"],
                "min_entropy_h100": min_g_h_100["shannon_entropy"],
                "ari_gromos_vs_hier_h100": round(float(ari_h), 4),
                "nmi_gromos_vs_hier_h100": round(float(nmi_h), 4),
                "ari_raw_vs_min_h100": round(float(ari_raw_min), 4),
                "mean_pw_pep_ca_A": round(mean_pw_ca, 4),
                "mean_pw_pep_heavy_A": round(mean_pw_h, 4),
                "mean_pep_ca_rmsd": round(float(np.mean([e["pep_ca_rmsd"] for e in min_evals])), 4),
                "median_pep_ca_rmsd": round(
                    float(np.median([e["pep_ca_rmsd"] for e in min_evals])), 4
                ),
                "top1_conf_pep_ca_rmsd": min_evals[best_conf_idx]["pep_ca_rmsd"],
                "top1_conf_pep_heavy_rmsd": min_evals[best_conf_idx]["pep_heavy_rmsd"],
                "medoid0_pep_ca_rmsd": min_evals[largest_med_idx]["pep_ca_rmsd"],
                "medoid0_pep_heavy_rmsd": min_evals[largest_med_idx]["pep_heavy_rmsd"],
                "oracle_pep_ca_rmsd": min_evals[oracle_ca_idx]["pep_ca_rmsd"],
                "oracle_pep_heavy_rmsd": min_evals[oracle_h_idx]["pep_heavy_rmsd"],
                "n_anomalies": sum(1 for r in anomaly_rows if r["tool"] == tool),
                "pep_rmsf_P1_P9": [round(float(x), 3) for x in min_rmsf],
            }
        )

        # Select backbone-first cluster medoids from min_g_ca_075 & deduplicate top1conf
        chosen_indices: list[tuple[int, str, int, float]] = []
        chosen_cids: set[int] = set()
        cum_frac = 0.0
        for cl in min_g_ca_075["clusters"]:
            if len(chosen_indices) >= 3:
                break
            if cum_frac >= 0.90 and cl["size"] < 2:
                break
            chosen_indices.append(
                (cl["medoid_idx"], f"c{cl['cluster_id']}", cl["size"], cl["fraction"])
            )
            chosen_cids.add(int(cl["cluster_id"]))
            cum_frac += cl["fraction"]
        best_ca_cid = int(min_g_ca_075["labels"][best_conf_idx])
        if (
            best_ca_cid not in chosen_cids
            and best_conf_idx not in [x[0] for x in chosen_indices]
            and tool != "mhcdiff_medoids"
        ):
            cl_obj = min_g_ca_075["clusters"][best_ca_cid]
            chosen_indices.append(
                (best_conf_idx, f"top1conf_c{best_ca_cid}", cl_obj["size"], cl_obj["fraction"])
            )

        for m_idx, tag, cl_sz, cl_fr in chosen_indices:
            sid = sample_ids[m_idx]
            medoid_rows.append(
                {
                    "tool": tool,
                    "medoid_tag": tag,
                    "sample_id": sid,
                    "cluster_size": cl_sz,
                    "cluster_fraction": cl_fr,
                    "min_pep_ca_rmsd": min_evals[m_idx]["pep_ca_rmsd"],
                    "min_pep_bulge_ca_rmsd": min_evals[m_idx]["pep_bulge_ca_rmsd"],
                    "min_pep_heavy_rmsd": min_evals[m_idx]["pep_heavy_rmsd"],
                    "is_top1_conf": m_idx == best_conf_idx,
                }
            )
            if tool in FULL_COMPLEX_TOOLS:
                med_id = f"{tool}_{tag}_{sid}"
                stage4_manifest.append(
                    {
                        "medoid_id": med_id,
                        "tool": tool,
                        "medoid_tag": tag,
                        "sample_id": sid,
                        "target_id": "9X7U",
                        "cluster_size": cl_sz,
                        "cluster_fraction": cl_fr,
                        "input_cif": f"{REMOTE_RUNS_ROOT}/minimized_dry/{tool}/9X7U/{sid}.cif",
                        "crystal_cif": (
                            f"{REMOTE_RUNS_ROOT}/empirical_pdbs/9X7U_copy1_with_waters.cif"
                        ),
                        "out_hydrated_cif": (
                            f"{REMOTE_RUNS_ROOT}/medoids_explicit_hydrated/"
                            f"{tool}/9X7U/{med_id}_hydrated.cif"
                        ),
                        "out_dry_cif": (
                            f"{REMOTE_RUNS_ROOT}/medoids_explicit_dry/{tool}/9X7U/{med_id}_dry.cif"
                        ),
                        "out_summary_json": (
                            f"{REMOTE_RUNS_ROOT}/medoids_explicit_hydrated/"
                            f"{tool}/9X7U/{med_id}_summary.json"
                        ),
                        "out_xtc": (
                            f"{REMOTE_RUNS_ROOT}/medoids_explicit_hydrated/"
                            f"{tool}/9X7U/{med_id}_heavy.xtc"
                        ),
                        "prod_ns": 5.0,
                        "temperature_k": 300.0,
                    }
                )

    # Append 9X7U dry crystal positive control to Stage 4 manifest
    stage4_manifest.append(
        {
            "medoid_id": "crystal_dry_ctrl_9X7U",
            "tool": "crystal_dry_ctrl",
            "medoid_tag": "positive_ctrl",
            "sample_id": "9X7U_dry_ctrl",
            "target_id": "9X7U",
            "cluster_size": 1,
            "cluster_fraction": 1.0,
            "input_cif": f"{REMOTE_RUNS_ROOT}/empirical_pdbs/9X7U_dry_ctrl.cif",
            "crystal_cif": f"{REMOTE_RUNS_ROOT}/empirical_pdbs/9X7U_copy1_with_waters.cif",
            "out_hydrated_cif": (
                f"{REMOTE_RUNS_ROOT}/medoids_explicit_hydrated/"
                "crystal_dry_ctrl/9X7U/crystal_dry_ctrl_9X7U_hydrated.cif"
            ),
            "out_dry_cif": (
                f"{REMOTE_RUNS_ROOT}/medoids_explicit_dry/"
                "crystal_dry_ctrl/9X7U/crystal_dry_ctrl_9X7U_dry.cif"
            ),
            "out_summary_json": (
                f"{REMOTE_RUNS_ROOT}/medoids_explicit_hydrated/"
                "crystal_dry_ctrl/9X7U/crystal_dry_ctrl_9X7U_summary.json"
            ),
            "out_xtc": (
                f"{REMOTE_RUNS_ROOT}/medoids_explicit_hydrated/"
                "crystal_dry_ctrl/9X7U/crystal_dry_ctrl_9X7U_heavy.xtc"
            ),
            "prod_ns": 5.0,
            "temperature_k": 300.0,
        }
    )

    # Pooled clustering + 2D MDS (including Crystal Copy 1 & Copy 2!)
    _, _, c1_ca, c1_h = extract_groove_aligned_peptide_heavy(cryst1, cryst1.heavy_ca)
    _, _, c2_ca, c2_h = extract_groove_aligned_peptide_heavy(cryst2, cryst1.heavy_ca)
    pooled_ca_all = pooled_pep_ca + [c1_ca, c2_ca]
    pooled_h_all = pooled_pep_heavy + [c1_h, c2_h]
    pw_pool_ca = pairwise_ca_matrix(pooled_ca_all)
    pw_pool_h = pairwise_heavy_matrix(pooled_h_all)

    pool_cl_ca = gromos_cluster(pw_pool_ca[:-2, :-2], 0.75)
    pool_cl_h = gromos_cluster(pw_pool_h[:-2, :-2], 1.00)
    mds_ca = classical_mds_2d(pw_pool_ca)
    mds_h = classical_mds_2d(pw_pool_h)

    mds_rows = []
    for i, pm in enumerate(pooled_meta):
        mds_rows.append(
            {
                **pm,
                "pooled_cluster_ca075": pool_cl_ca["labels"][i],
                "pooled_cluster_h100": pool_cl_h["labels"][i],
                "mds_ca_x": round(float(mds_ca[i, 0]), 4),
                "mds_ca_y": round(float(mds_ca[i, 1]), 4),
                "mds_heavy_x": round(float(mds_h[i, 0]), 4),
                "mds_heavy_y": round(float(mds_h[i, 1]), 4),
            }
        )
    for offset, (cname, rmsd_c) in enumerate(
        [("9X7U_copy1", 0.0), ("9X7U_copy2", asu2_eval["pep_ca_rmsd"])]
    ):
        idx = len(pooled_meta) + offset
        mds_rows.append(
            {
                "tool": "crystal" if offset == 0 else "crystal_asu2",
                "sample_id": cname,
                "min_pep_ca_rmsd": rmsd_c,
                "min_pep_heavy_rmsd": 0.0 if offset == 0 else asu2_eval["pep_heavy_rmsd"],
                "min_cluster_h100": -1,
                "is_largest_medoid": False,
                "is_top1_conf": False,
                "pooled_cluster_ca075": -1,
                "pooled_cluster_h100": -1,
                "mds_ca_x": round(float(mds_ca[idx, 0]), 4),
                "mds_ca_y": round(float(mds_ca[idx, 1]), 4),
                "mds_heavy_x": round(float(mds_h[idx, 0]), 4),
                "mds_heavy_y": round(float(mds_h[idx, 1]), 4),
            }
        )

    pool_cluster_rows = []
    for cl in pool_cl_h["clusters"]:
        mems = [pooled_meta[i] for i in cl["member_indices"]]
        by_tool: dict[str, int] = {}
        for m in mems:
            by_tool[m["tool"]] = by_tool.get(m["tool"], 0) + 1
        med = pooled_meta[cl["medoid_idx"]]
        pool_cluster_rows.append(
            {
                "pooled_cluster_id": cl["cluster_id"],
                "size": cl["size"],
                "fraction": cl["fraction"],
                "medoid_tool": med["tool"],
                "medoid_sample_id": med["sample_id"],
                "medoid_pep_ca_rmsd": med["min_pep_ca_rmsd"],
                "medoid_pep_heavy_rmsd": med["min_pep_heavy_rmsd"],
                "tool_composition": json.dumps(by_tool, sort_keys=True),
            }
        )

    pd.DataFrame(sample_rows).to_csv(METRICS_DIR / "stage1_2_all_samples_metrics.csv", index=False)
    pd.DataFrame(tool_summary_rows).to_csv(
        METRICS_DIR / "ensemble_summary_by_tool.csv", index=False
    )
    pd.DataFrame(medoid_rows).to_csv(METRICS_DIR / "cluster_medoids_summary.csv", index=False)
    pd.DataFrame(anomaly_rows).to_csv(METRICS_DIR / "anomaly_flags.csv", index=False)
    pd.DataFrame(mds_rows).to_csv(METRICS_DIR / "pooled_mds_coords.csv", index=False)
    pd.DataFrame(pool_cluster_rows).to_csv(
        METRICS_DIR / "pooled_cross_tool_clusters.csv", index=False
    )
    (METRICS_DIR / "crystal_asu2_baseline.json").write_text(
        json.dumps(asu2_eval, indent=2), encoding="utf-8"
    )
    (METRICS_DIR / "stage4_medoid_manifest.json").write_text(
        json.dumps(stage4_manifest, indent=2), encoding="utf-8"
    )
    print(
        f"[Phase A Full Cluster] Saved metrics CSVs and Stage 4 manifest "
        f"({len(stage4_manifest)} explicit 5ns MD jobs; "
        f"raw MHC-Diff valid={mhcdiff_ca_summary['n_valid']}/{mhcdiff_ca_summary['n_total']})",
        flush=True,
    )


def _start_pymol() -> Any:
    global _PYMOL_STARTED
    import pymol
    from pymol import cmd

    if not _PYMOL_STARTED:
        pymol.finish_launching(["pymol", "-cq"])
        _PYMOL_STARTED = True
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("stick_radius", 0.22)
    cmd.set("sphere_scale", 0.35)
    return cmd


def _render_medoids_and_waters_pymol(
    cryst_hyd_path: Path,
    manifest: list[dict[str, Any]],
) -> None:
    ALIGN_PNG_DIR.mkdir(parents=True, exist_ok=True)
    CHIMERAX_STRUCT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = _start_pymol()

    cryst_obj = load_structure(cryst_hyd_path, "crystal", "empirical", "9X7U_copy1", 0)
    (CHIMERAX_STRUCT_DIR / "9X7U_crystal_with_waters.cif").write_text(
        cryst_hyd_path.read_text(encoding="utf-8"), encoding="utf-8"
    )

    # Save aligned copies of ALL 8 manifest medoids and collect display reps
    reps: list[tuple[str, Path, str, str, list[float], str]] = []
    seen_rep_keys: set[str] = set()
    for item in manifest:
        tool = item["tool"]
        mid = item["medoid_id"]
        p_hyd = EXP_HYD_DIR / tool / "9X7U" / f"{mid}_hydrated.cif"
        mod = load_structure(p_hyd, tool, "explicit_hyd", mid, 0)
        r_mat, t_vec = kabsch_transform(mod.heavy_ca[:180], cryst_obj.heavy_ca[:180])
        st = gemmi.make_structure_from_block(gemmi.cif.read_file(str(p_hyd)).sole_block())
        tr = gemmi.Transform(
            gemmi.Mat33(r_mat.tolist()),
            gemmi.Vec3(float(t_vec[0]), float(t_vec[1]), float(t_vec[2])),
        )
        for ch in st[0]:
            for r in ch:
                for a in r:
                    a.pos = gemmi.Position(tr.apply(a.pos))
        (CHIMERAX_STRUCT_DIR / f"{mid}_hydrated.cif").write_text(
            st.make_mmcif_document().as_string(), encoding="utf-8"
        )

        is_bmd_c1 = mid.startswith("boltz2_md_c1")
        if item["medoid_tag"] in ("c0", "positive_ctrl") or is_bmd_c1:
            rep_key = "boltz2_md_c1" if is_bmd_c1 else tool
            if rep_key in seen_rep_keys:
                continue
            seen_rep_keys.add(rep_key)
            if is_bmd_c1:
                lbl = "Boltz2-MD (c1 native)"
                rgb = [0.06, 0.72, 0.50]
                hcol = "#10b981"
            else:
                lbl = TOOL_LABELS.get(tool, tool)
                rgb = PYMOL_COLORS.get(tool, [0.5, 0.5, 0.5])
                hcol = TOOL_COLORS.get(tool, "#666666")
            reps.append((rep_key, p_hyd, mid, lbl, rgb, hcol))

    def _get_font(size: int) -> Any:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    def _capture_3view(
        out_png: Path,
        title: str,
        swatches: list[tuple[str, tuple[int, int, int]]],
        setup_fn: Any,
    ) -> None:
        views = [
            ("Top TCR View", lambda: cmd.zoom("pep_ref", 4.5)),
            (
                "Side Groove View",
                lambda: (
                    cmd.zoom("pep_ref", 4.5),
                    cmd.turn("x", 90),
                    cmd.clip("slab", 18, "pep_ref"),
                ),
            ),
            ("Full pMHC+B2M Complex", lambda: (cmd.orient("cryst"), cmd.zoom("cryst", 1.0))),
        ]
        sub_imgs = []
        vfont = _get_font(15)
        for idx, (vlabel, vfn) in enumerate(views):
            cmd.reinitialize()
            cmd.bg_color("white")
            cmd.set("ray_opaque_background", 1)
            cmd.set("antialias", 1)
            cmd.set("ray_shadows", 0)
            cmd.set("cartoon_fancy_helices", 1)
            cmd.set("cartoon_smooth_loops", 1)
            setup_fn(idx)
            vfn()
            tmp_p = ALIGN_PNG_DIR / f"_tmp_v{idx}.png"
            cmd.png(str(tmp_p), width=960, height=740, dpi=200, ray=1)
            im = Image.open(tmp_p).convert("RGB")
            draw = ImageDraw.Draw(im)
            draw.rectangle([10, 10, 270, 40], fill=(245, 247, 250), outline=(200, 205, 215))
            draw.text((20, 17), vlabel, fill=(20, 20, 20), font=vfont)
            sub_imgs.append(im)
            tmp_p.unlink(missing_ok=True)
        canvas = Image.new("RGB", (2880, 830), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        tfont = _get_font(20)
        sfont = _get_font(14)
        draw.text((28, 14), title, fill=(17, 24, 39), font=tfont)
        x_cur = 28
        for s_lbl, s_rgb in swatches:
            draw.rectangle(
                [x_cur, 52, x_cur + 18, 68], fill=s_rgb, outline=(60, 60, 60)
            )
            draw.text((x_cur + 24, 52), s_lbl, fill=(31, 41, 55), font=sfont)
            x_cur += 36 + max(80, len(s_lbl) * 9)
        for idx, im in enumerate(sub_imgs):
            canvas.paste(im, (idx * 960, 90))
        canvas.save(out_png)

    def _setup_medoids(view_idx: int) -> None:
        cmd.load(str(CHIMERAX_STRUCT_DIR / "9X7U_crystal_with_waters.cif"), "cryst")
        cmd.select("pep_ref", "cryst and chain C")
        cmd.hide("everything", "cryst")
        cmd.show("cartoon", "cryst and (chain A or chain B)")
        cmd.color("gray75", "cryst and (chain A or chain B)")
        cmd.set(
            "cartoon_transparency",
            0.35 if view_idx < 2 else 0.15,
            "cryst and (chain A or chain B)",
        )
        cmd.show("sticks", "cryst and chain C")
        cmd.color("gray15", "cryst and chain C")
        cmd.set("stick_radius", 0.25, "cryst and chain C")
        for idx, (rep_key, _, med_id, _, rgb, _) in enumerate(reps):
            obj = f"m_{idx}"
            cmd.load(str(CHIMERAX_STRUCT_DIR / f"{med_id}_hydrated.cif"), obj)
            cmd.hide("everything", obj)
            cmd.show("sticks", f"{obj} and chain C")
            cmd.set("stick_radius", 0.20, f"{obj} and chain C")
            cname = f"col_{rep_key}"
            cmd.set_color(cname, rgb)
            cmd.color(cname, f"{obj} and chain C")

    medoid_swatches: list[tuple[str, tuple[int, int, int]]] = [
        ("9X7U Crystal", (38, 38, 38)),
    ] + [
        (lbl, (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)))
        for _, _, _, lbl, rgb, _ in reps
    ]
    _capture_3view(
        ALIGN_PNG_DIR / "align_9X7U_medoids_3d.png",
        "9X7U (AMDLGIHKV) Explicit-Solvent Medoids vs 1.59 A Crystal Structure",
        medoid_swatches,
        _setup_medoids,
    )

    # Render Panel 2: Crystal Waters vs GCMC+5ns MD Bridging Waters
    water_targets = [
        ("crystal_dry_ctrl", "Dry Ctrl (46.2% recall)", [0.05, 0.65, 0.85]),
        ("boltz2_md", "Boltz2-MD c0 (61.5% recall)", [0.15, 0.45, 0.95]),
        ("boltz2_md_c1", "Boltz2-MD c1 native", [0.06, 0.72, 0.50]),
    ]
    rep_map = {rep_key: med_id for rep_key, _, med_id, _, _, _ in reps}

    def _setup_waters(_view_idx: int) -> None:
        cmd.load(str(CHIMERAX_STRUCT_DIR / "9X7U_crystal_with_waters.cif"), "cryst")
        cmd.select("pep_ref", "cryst and chain C")
        cmd.hide("everything", "cryst")
        cmd.show("cartoon", "cryst and chain A")
        cmd.color("gray80", "cryst and chain A")
        cmd.set("cartoon_transparency", 0.45, "cryst and chain A")
        cmd.show("sticks", "cryst and chain C")
        cmd.color("gray25", "cryst and chain C")
        cmd.set("stick_radius", 0.22, "cryst and chain C")
        cmd.select("cryst_w_near", "(cryst and chain W) within 4.2 of (cryst and chain C)")
        cmd.show("spheres", "cryst_w_near")
        cmd.set("sphere_scale", 0.42, "cryst_w_near")
        cmd.color("red", "cryst_w_near")

        for k, (rkey, _lbl, rgb) in enumerate(water_targets):
            if rkey not in rep_map:
                continue
            fn = f"{rep_map[rkey]}_hydrated.cif"
            obj = f"wobj_{k}"
            cmd.load(str(CHIMERAX_STRUCT_DIR / fn), obj)
            cmd.hide("everything", obj)
            cmd.show("sticks", f"{obj} and chain C")
            cmd.set_color(f"wc_{k}", rgb)
            cmd.color(f"wc_{k}", obj)
            cmd.set("stick_radius", 0.16, f"{obj} and chain C")
            cmd.show("spheres", f"{obj} and chain W")
            cmd.set("sphere_scale", 0.36, f"{obj} and chain W")

    water_swatches: list[tuple[str, tuple[int, int, int]]] = [
        ("9X7U Crystal Waters (<=4.2 A)", (220, 38, 38)),
    ] + [
        (lbl, (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)))
        for rkey, lbl, rgb in water_targets
        if rkey in rep_map
    ]
    _capture_3view(
        ALIGN_PNG_DIR / "align_9X7U_gcmc_waters_3d.png",
        "9X7U Bridging Waters: Crystal (Red) vs GCMC+5ns MD Conserved Sites",
        water_swatches,
        _setup_waters,
    )

    # Write UCSF ChimeraX .cxc scripts (pre-aligned!)
    cxc_medoids = [
        "# UCSF ChimeraX script: 9X7U Explicit-Solvent Medoids vs Crystal",
        "close all",
        "set bgColor white",
        "lighting soft",
        "graphics silhouettes true",
        "open aligned_structures/9X7U_crystal_with_waters.cif",
        "color #1 #cccccc",
        "color #1/C #222222",
        "hide #1 atoms",
        "cartoon #1/A,B",
        "transparency #1/A,B 45 cartoons",
        "show #1/C atoms",
        "style #1/C stick",
    ]
    for i, (_, _, med_id, _, _, hcol) in enumerate(reps, start=2):
        cxc_medoids.extend(
            [
                f"open aligned_structures/{med_id}_hydrated.cif",
                f"color #{i} {hcol}",
                f"hide #{i} atoms",
                f"hide #{i} cartoons",
                f"show #{i}/C atoms",
                f"style #{i}/C stick",
                f"show #{i}/W atoms",
                f"style #{i}/W sphere",
                f"size #{i}/W atomRadius 0.45",
            ]
        )
    cxc_medoids.append("view #1/C")
    cxc_medoids.append("zoom 0.6")
    (CHIMERAX_DIR / "align_9X7U_explicit_medoids.cxc").write_text(
        "\n".join(cxc_medoids) + "\n", encoding="utf-8"
    )

    cxc_waters = [
        "# UCSF ChimeraX script: 9X7U Crystal Bridging Waters vs GCMC+5ns MD Waters",
        "close all",
        "set bgColor white",
        "lighting soft",
        "graphics silhouettes true",
        "open aligned_structures/9X7U_crystal_with_waters.cif",
        "color #1 #cccccc",
        "color #1/C #222222",
        "hide #1 atoms",
        "cartoon #1/A,B",
        "transparency #1/A,B 65 cartoons",
        "show #1/C atoms",
        "style #1/C stick",
        "select #1/W & (#1/C :<4.2)",
        "show sel atoms",
        "color sel #dc2626",
        "style sel sphere",
        "size sel atomRadius 0.55",
    ]
    cxc_water_hex = {
        "crystal_dry_ctrl": "#0891b2",
        "boltz2_md": "#2563eb",
        "boltz2_md_c1": "#10b981",
    }
    w_idx = 2
    for rkey, _, _ in water_targets:
        if rkey not in rep_map:
            continue
        whex = cxc_water_hex[rkey]
        cxc_waters.extend(
            [
                f"open aligned_structures/{rep_map[rkey]}_hydrated.cif",
                f"color #{w_idx}/C {whex}",
                f"hide #{w_idx}/A,B atoms",
                f"hide #{w_idx}/A,B cartoons",
                f"show #{w_idx}/C,#{w_idx}/W atoms",
                f"style #{w_idx}/C stick",
                f"style #{w_idx}/W sphere",
                f"color #{w_idx}/W {whex}",
                f"size #{w_idx}/W atomRadius 0.48",
            ]
        )
        w_idx += 1
    cxc_waters.extend(["view #1/C", "zoom 0.65"])
    (CHIMERAX_DIR / "align_9X7U_gcmc_waters.cxc").write_text(
        "\n".join(cxc_waters) + "\n", encoding="utf-8"
    )
    (CHIMERAX_DIR / "README.txt").write_text(
        "UCSF ChimeraX Inspection Bundle for 20261213-pMHC-ensemble-smoke-test (9X7U)\n"
        "============================================================================\n"
        "Open align_9X7U_explicit_medoids.cxc or align_9X7U_gcmc_waters.cxc directly\n"
        "in UCSF ChimeraX (File -> Open). All structures are pre-aligned onto 9X7U\n"
        "Heavy chain alpha1/alpha2 groove (residues 2-180).\n",
        encoding="utf-8",
    )


def run_phase_b() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    CHIMERAX_DIR.mkdir(parents=True, exist_ok=True)

    cryst_hyd_path = EMPIRICAL_DIR / "9X7U_copy1_with_waters.cif"
    cryst1 = load_structure(cryst_hyd_path, "crystal", "empirical", "9X7U_copy1", 0)
    asu2 = json.loads((METRICS_DIR / "crystal_asu2_baseline.json").read_text())
    df_all = pd.read_csv(METRICS_DIR / "stage1_2_all_samples_metrics.csv")
    df_sum = pd.read_csv(METRICS_DIR / "ensemble_summary_by_tool.csv")
    df_anom = pd.read_csv(METRICS_DIR / "anomaly_flags.csv")
    df_mds = pd.read_csv(METRICS_DIR / "pooled_mds_coords.csv")
    manifest = json.loads((METRICS_DIR / "stage4_medoid_manifest.json").read_text())
    stage4_data = json.loads((METRICS_DIR / "stage4_explicit_summaries.json").read_text())
    s4_by_id = {s["medoid_id"]: s for s in stage4_data["summaries"]}

    # Build Stage 4 comparison table (Tier 2 Min Dry -> Tier 3/4 Explicit Hydrated/Dry vs 9X7U)
    s4_rows = []
    water_rows = []
    for item in manifest:
        mid = item["medoid_id"]
        tool = item["tool"]
        s4 = s4_by_id[mid]
        p_dry = EXP_DRY_DIR / tool / "9X7U" / f"{mid}_dry.cif"
        p_hyd = EXP_HYD_DIR / tool / "9X7U" / f"{mid}_hydrated.cif"
        m_dry = load_structure(p_dry, tool, "explicit_dry", mid, 0)
        ev_post = evaluate_vs_crystal(m_dry, cryst1)

        pre_ca = pre_bulge = pre_h = None
        if tool == "crystal_dry_ctrl":
            pre_ca = pre_bulge = pre_h = 0.0
        else:
            sub = df_all[(df_all["tool"] == tool) & (df_all["sample_id"] == item["sample_id"])]
            if len(sub) > 0:
                pre_ca = float(sub.iloc[0]["min_pep_ca_rmsd"])
                pre_bulge = float(sub.iloc[0]["min_pep_bulge_ca_rmsd"])
                pre_h = float(sub.iloc[0]["min_pep_heavy_rmsd"])

        s4_rows.append(
            {
                "medoid_id": mid,
                "tool": tool,
                "medoid_tag": item["medoid_tag"],
                "cluster_fraction": item["cluster_fraction"],
                "pre_md_pep_ca_rmsd": pre_ca,
                "pre_md_pep_bulge_ca_rmsd": pre_bulge,
                "pre_md_pep_heavy_rmsd": pre_h,
                "post_md_pep_ca_rmsd": ev_post["pep_ca_rmsd"],
                "post_md_pep_bulge_ca_rmsd": ev_post["pep_bulge_ca_rmsd"],
                "post_md_pep_heavy_rmsd": ev_post["pep_heavy_rmsd"],
                "post_md_groove_ca_rmsd": ev_post["groove_ca_rmsd"],
                "post_md_b2m_grv_ca_rmsd": ev_post["b2m_grv_ca_rmsd"],
                "md_drift_vs_start_ca_A": s4["pep_ca_rmsd_vs_start_medoid"],
                "polish_ca_shift_A": s4["polish_pep_ca_shift_A"],
                "post_md_clashes_2p0": s4["post_md_clashes_2p0"],
                "uvt1_waters": s4["uvt1_final_n_waters"],
                "uvt1_accept_pct": round(100.0 * s4["uvt1_acceptance"], 2),
                "uvt2_waters": s4["uvt2_final_n_waters"],
                "uvt2_accept_pct": round(100.0 * s4["uvt2_acceptance"], 2),
                "n_sites_ge40pct": s4["n_hydration_sites_ge40pct"],
                "n_bridging_sites": s4["n_bridging_sites_ge40pct"],
                "crystal_bridge_recall_1p0A": s4["crystal_bridge_recall_1p0A"],
                "crystal_bridge_recall_1p5A": s4["crystal_bridge_recall_1p5A"],
                "modal_wall_sec": s4["modal_wall_sec"],
                "estimated_cost_usd": s4["estimated_cost_usd"],
                "has_hydrated_cif": p_hyd.is_file(),
                "has_dry_cif": p_dry.is_file(),
            }
        )
        for ws in s4["hydration_sites"]:
            water_rows.append({"medoid_id": mid, "tool": tool, **ws})

    df_s4 = pd.DataFrame(s4_rows)
    df_wat = pd.DataFrame(water_rows)
    df_s4.to_csv(METRICS_DIR / "stage4_explicit_medoids_table.csv", index=False)
    df_wat.to_csv(METRICS_DIR / "gcmc_bridging_waters_comparison.csv", index=False)

    # Render PyMOL 3D panels + ChimeraX scripts
    _render_medoids_and_waters_pymol(cryst_hyd_path, manifest)

    # Extract 9X7U crystal per-residue CA B-factors (Chain C) and groove Z profile
    cryst_st = gemmi.make_structure_from_block(
        gemmi.cif.read_file(str(cryst_hyd_path)).sole_block()
    )[0]
    cryst_pep_b = np.array(
        [r["CA"][0].b_iso for r in cryst_st["C"].get_polymer()], dtype=np.float64
    )

    # =========================================================================
    # FIGURE 1: Ensemble Peptide CA, Bulge, and Heavy-Atom RMSD Distributions
    # =========================================================================
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300)
    tools_f1 = ALL_ATOM_TOOLS + ["mhcdiff_medoids"]
    mhcdiff_ca_info = json.loads((METRICS_DIR / "mhcdiff_ca_clustering.json").read_text())

    metrics_f1 = [
        ("min_pep_ca_rmsd", "Peptide Cα RMSD (P1–P9, Å)", asu2["pep_ca_rmsd"]),
        ("min_pep_bulge_ca_rmsd", "Central Bulge Cα RMSD (P4–P8, Å)", asu2["pep_bulge_ca_rmsd"]),
        ("min_pep_heavy_rmsd", "Peptide All-Heavy-Atom RMSD (Å)", asu2["pep_heavy_rmsd"]),
    ]
    for ax, (col, ylabel, asu_val) in zip(axes, metrics_f1, strict=False):
        x_pos = np.arange(len(tools_f1))
        for i, tool in enumerate(tools_f1):
            sub = df_all[df_all["tool"] == tool]
            vals = sub[col].dropna().to_numpy(dtype=float)
            c = TOOL_COLORS[tool]
            if len(vals) > 3:
                parts = ax.violinplot(
                    [vals], positions=[i], widths=0.55, showmedians=True, showextrema=False
                )
                for pc in parts["bodies"]:
                    pc.set_facecolor(c)
                    pc.set_alpha(0.32)
                    pc.set_edgecolor(c)
                parts["cmedians"].set_color(c)
                parts["cmedians"].set_linewidth(2.0)
            rng = np.random.default_rng(42 + i)
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                np.full_like(vals, i) + jitter, vals, s=16, color=c, alpha=0.65, edgecolors="none"
            )

            med_row = sub[sub["is_largest_medoid"]]
            if len(med_row) > 0 and pd.notna(med_row.iloc[0][col]):
                ax.scatter(
                    [i],
                    [med_row.iloc[0][col]],
                    marker="*",
                    s=180,
                    color="gold",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=10,
                    label="Cluster-0 Medoid" if i == 0 and ax is axes[0] else None,
                )
            top1_row = sub[sub["is_top1_conf"]]
            if len(top1_row) > 0 and tool != "mhcdiff_medoids" and pd.notna(top1_row.iloc[0][col]):
                ax.scatter(
                    [i],
                    [top1_row.iloc[0][col]],
                    marker="D",
                    s=45,
                    color="white",
                    edgecolors="black",
                    linewidths=1.2,
                    zorder=9,
                    label="Top-1 Confidence" if i == 0 and ax is axes[0] else None,
                )
        ax.axhline(
            asu_val,
            color="#374151",
            ls="--",
            lw=1.2,
            label=f"ASU Copy 2 ({asu_val:.2f} Å)" if ax is axes[0] else None,
        )
        ax.axhline(0.5, color="#9ca3af", ls=":", lw=1.0)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([TOOL_LABELS[t] for t in tools_f1], rotation=28, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(2.8, float(df_all[col].max()) * 1.12))
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle(
        "Figure 1. 9X7U (AMDLGIHKV) Minimized Ensemble Accuracy Across 5 Tools "
        f"(Raw MHC-Diff 100-draw valid CA mean={mhcdiff_ca_info['valid_ca_mean']:.2f} Å, "
        f"min={mhcdiff_ca_info['valid_ca_min']:.2f} Å)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig01_ensemble_rmsd_distributions.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Confidence Calibration & Conformational Heterogeneity
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=300)
    ax_a, ax_b, ax_c = axes

    for tool in ALL_ATOM_TOOLS:
        sub = df_all[df_all["tool"] == tool]
        ax_a.scatter(
            sub["peptide_plddt"],
            sub["min_pep_ca_rmsd"],
            s=32,
            alpha=0.72,
            color=TOOL_COLORS[tool],
            label=TOOL_LABELS[tool],
            edgecolors="white",
            linewidths=0.4,
        )
    ax_a.axhline(asu2["pep_ca_rmsd"], color="#374151", ls="--", lw=1.1)
    ax_a.set_xlabel("Peptide-Only Mean pLDDT")
    ax_a.set_ylabel("Minimized Peptide Cα RMSD vs 9X7U (Å)")
    ax_a.set_title("A. Peptide pLDDT vs True Error (Overconfidence Test)")
    ax_a.legend(fontsize=8, loc="upper left", frameon=True)
    ax_a.grid(alpha=0.25)

    pos_x = np.arange(1, 10)
    for _, srow in df_sum[df_sum["tool"].isin(ALL_ATOM_TOOLS)].iterrows():
        t = srow["tool"]
        rmsf_vals = srow["pep_rmsf_P1_P9"]
        if isinstance(rmsf_vals, str):
            rmsf_vals = json.loads(rmsf_vals)
        ax_b.plot(pos_x, rmsf_vals, marker="o", lw=1.8, color=TOOL_COLORS[t], label=TOOL_LABELS[t])
    ax_b_r = ax_b.twinx()
    ax_b_r.bar(
        pos_x, cryst_pep_b, width=0.35, alpha=0.18, color="#374151", label="9X7U Crystal B-factor"
    )
    ax_b_r.set_ylabel("9X7U Crystal Cα B-factor (Å²)", color="#4b5563")
    ax_b.set_xticks(pos_x)
    ax_b.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(TARGET_PEPTIDE, 1)], fontsize=8.5)
    ax_b.set_ylabel("Ensemble Per-Residue Cα RMSF (Å)")
    ax_b.set_title("B. Ensemble RMSF vs Crystal Thermal B-Factors")
    ax_b.legend(fontsize=7.5, loc="upper left", frameon=True)

    # Panel C: Cluster counts & Shannon entropy
    t_names = ALL_ATOM_TOOLS
    x_c = np.arange(len(t_names))
    n_cl = [float(df_sum[df_sum["tool"] == t].iloc[0]["min_n_cl_h_1p00"]) for t in t_names]
    ent = [float(df_sum[df_sum["tool"] == t].iloc[0]["min_entropy_h100"]) for t in t_names]
    bars = ax_c.bar(
        x_c - 0.18,
        n_cl,
        width=0.34,
        color=[TOOL_COLORS[t] for t in t_names],
        alpha=0.85,
        label="# Clusters (1.0 Å Heavy)",
    )
    ax_c2 = ax_c.twinx()
    ax_c2.bar(x_c + 0.18, ent, width=0.34, color="#6b7280", alpha=0.65, label="Shannon Entropy H")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([TOOL_LABELS[t] for t in t_names], rotation=28, ha="right", fontsize=8.5)
    ax_c.set_ylabel("# GROMOS Clusters (1.0 Å)")
    ax_c2.set_ylabel("Cluster Shannon Entropy (nats)")
    ax_c.set_title("C. Conformational Diversity by Tool")
    for b in bars:
        ax_c.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.1,
            f"{int(b.get_height())}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_confidence_and_heterogeneity.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Pre- vs Post-Minimization Coordinate Shifts, Clashes, & Energy
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)
    ax1, ax2, ax3 = axes
    for i, tool in enumerate(tools_f1):
        sub = df_all[df_all["tool"] == tool]
        v_ca = sub["shift_pep_ca_A"].dropna().to_numpy(dtype=float)
        v_h = sub["shift_pep_heavy_A"].dropna().to_numpy(dtype=float)
        ax1.bar(
            i - 0.16,
            np.mean(v_ca),
            yerr=np.std(v_ca),
            width=0.3,
            color=TOOL_COLORS[tool],
            alpha=0.85,
            capsize=3,
        )
        ax1.bar(
            i + 0.16,
            np.mean(v_h),
            yerr=np.std(v_h),
            width=0.3,
            color=TOOL_COLORS[tool],
            alpha=0.42,
            hatch="//",
            capsize=3,
        )
    ax1.axhline(0.35, color="#dc2626", ls="--", lw=1.0, label="Flag: ΔCα > 0.35 Å")
    ax1.axhline(0.75, color="#b91c1c", ls=":", lw=1.0, label="Flag: ΔHeavy > 0.75 Å")
    ax1.set_xticks(range(len(tools_f1)))
    ax1.set_xticklabels([TOOL_LABELS[t] for t in tools_f1], rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Raw → Minimized Shift (Å)")
    ax1.set_title("A. Minimization Displacement (Cα Solid / Heavy Hatched)")
    ax1.legend(fontsize=8)

    pre_cl22 = [df_all[df_all["tool"] == t]["clashes_pre_2p2"].sum() for t in tools_f1]
    post_cl22 = [df_all[df_all["tool"] == t]["clashes_post_2p2"].sum() for t in tools_f1]
    x_f3 = np.arange(len(tools_f1))
    ax2.bar(x_f3 - 0.18, pre_cl22, width=0.34, color="#ef4444", label="Pre-Min Clashes (<2.2 Å)")
    ax2.bar(x_f3 + 0.18, post_cl22, width=0.34, color="#10b981", label="Post-Min Clashes (<2.2 Å)")
    ax2.set_xticks(x_f3)
    ax2.set_xticklabels([TOOL_LABELS[t] for t in tools_f1], rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Total Inter-Chain Steric Clashes")
    ax2.set_title("B. Peptide–MHC Steric Clashes Before/After OpenMM")
    ax2.legend(fontsize=8)

    # Panel C: Delta E vs shift_pep_heavy
    for tool in ALL_ATOM_TOOLS:
        sub = df_all[df_all["tool"] == tool]
        ax3.scatter(
            sub["shift_pep_heavy_A"],
            sub["delta_energy_kj"] / 1000.0,
            s=28,
            color=TOOL_COLORS[tool],
            alpha=0.75,
            label=TOOL_LABELS[tool],
        )
    ax3.axvline(0.75, color="#b91c1c", ls=":", lw=1.0)
    ax3.set_xlabel("Peptide All-Heavy-Atom Shift (Raw → Min, Å)")
    ax3.set_ylabel("OpenMM ΔPotential Energy (10³ kJ/mol)")
    ax3.set_title(f"C. Strain Relaxation vs Shift ({len(df_anom)} Flagged Samples)")
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_minimization_shifts_and_qc.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Pooled Cross-Tool Conformational Landscape (2D MDS)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300)
    for ax, (xk, yk, title) in zip(
        axes,
        [
            ("mds_ca_x", "mds_ca_y", "A. Peptide Backbone Landscape (Cα MDS)"),
            ("mds_heavy_x", "mds_heavy_y", "B. Peptide All-Heavy-Atom Landscape (Heavy MDS)"),
        ],
        strict=False,
    ):
        for tool in ALL_ATOM_TOOLS + ["mhcdiff_medoids"]:
            sub = df_mds[df_mds["tool"] == tool]
            ax.scatter(
                sub[xk],
                sub[yk],
                s=28,
                alpha=0.72,
                color=TOOL_COLORS[tool],
                label=TOOL_LABELS[tool],
                edgecolors="white",
                linewidths=0.3,
            )
            meds = sub[sub["is_largest_medoid"]]
            if len(meds) > 0:
                ax.scatter(
                    meds[xk],
                    meds[yk],
                    marker="*",
                    s=190,
                    color=TOOL_COLORS[tool],
                    edgecolors="black",
                    linewidths=0.9,
                    zorder=10,
                )
        for ck, mk, sz, col, lbl in [
            ("crystal", "*", 280, "#111827", "9X7U Crystal Copy 1"),
            ("crystal_asu2", "P", 140, "#6b7280", "9X7U ASU Copy 2"),
        ]:
            cs = df_mds[df_mds["tool"] == ck]
            if len(cs) > 0:
                ax.scatter(
                    cs[xk],
                    cs[yk],
                    marker=mk,
                    s=sz,
                    color=col,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=12,
                    label=lbl,
                )
        ax.set_xlabel("MDS Coordinate 1 (Å)")
        ax.set_ylabel("MDS Coordinate 2 (Å)")
        ax.set_title(title)
        ax.grid(alpha=0.22)
    axes[0].legend(fontsize=8, loc="best", frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_pooled_conformational_landscape.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 5: Per-Residue P1-P9 Error & Vertical Groove Z-Profile Across Stages
    # =========================================================================
    # Compute groove vertical axis (pointing out toward TCR) from cryst1
    a1a2_ca = cryst1.heavy_ca[:180]
    floor_ca = a1a2_ca[np.r_[3:12, 20:29, 93:103, 111:120]]
    helix_ca = a1a2_ca[np.r_[56:84, 137:175]]
    z_vec = np.nanmean(helix_ca, axis=0) - np.nanmean(floor_ca, axis=0)
    z_vec /= np.linalg.norm(z_vec)
    cryst_z = (cryst1.pep_ca - np.nanmean(floor_ca, axis=0)) @ z_vec

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    ax_p1, ax_p2 = axes
    ax_p1.plot(pos_x, cryst_z, "k-o", lw=2.5, ms=7, label="9X7U Crystal (Copy 1)")

    # Plot Stage-2 medoids (c0 across tools + boltz2_md native c1) & post-MD medoids!
    for item in manifest:
        t = item["tool"]
        mtag = item["medoid_tag"]
        if not (mtag == "c0" or (t == "boltz2_md" and mtag == "c1")):
            continue
        p_s2 = MIN_DIR / t / "9X7U" / f"{item['sample_id']}.cif"
        m_s2 = load_structure(p_s2, t, "min", item["sample_id"], 0)
        _, _, pca_s2, _ = extract_groove_aligned_peptide_heavy(m_s2, cryst1.heavy_ca)
        z_s2 = (pca_s2 - np.nanmean(floor_ca, axis=0)) @ z_vec
        err_s2 = np.linalg.norm(pca_s2 - cryst1.pep_ca, axis=1)

        p_s4 = EXP_DRY_DIR / t / "9X7U" / f"{item['medoid_id']}_dry.cif"
        m_s4 = load_structure(p_s4, t, "exp", item["medoid_id"], 0)
        _, _, pca_s4, _ = extract_groove_aligned_peptide_heavy(m_s4, cryst1.heavy_ca)
        z_s4 = (pca_s4 - np.nanmean(floor_ca, axis=0)) @ z_vec
        err_s4 = np.linalg.norm(pca_s4 - cryst1.pep_ca, axis=1)

        col = "#9333ea" if (t == "boltz2_md" and mtag == "c1") else TOOL_COLORS[t]
        lbl_tag = f"{TOOL_LABELS[t]} ({mtag})" if t == "boltz2_md" else TOOL_LABELS[t]
        ax_p1.plot(
            pos_x, z_s2, ls="--", lw=1.4, color=col, alpha=0.75, label=f"{lbl_tag} Min"
        )
        ax_p1.plot(
            pos_x,
            z_s4,
            ls="-",
            marker="s" if mtag == "c0" else "D",
            ms=4,
            lw=2.0,
            color=col,
            label=f"{lbl_tag} 5ns MD",
        )
        ax_p2.plot(pos_x, err_s2, ls="--", lw=1.4, color=col, alpha=0.75)
        ax_p2.plot(
            pos_x,
            err_s4,
            ls="-",
            marker="s" if mtag == "c0" else "D",
            ms=4,
            lw=2.0,
            color=col,
            label=lbl_tag,
        )

    # Add crystal_dry_ctrl post-MD trace
    p_ctrl = EXP_DRY_DIR / "crystal_dry_ctrl" / "9X7U" / "crystal_dry_ctrl_9X7U_dry.cif"
    m_ctrl = load_structure(p_ctrl, "crystal_dry_ctrl", "exp", "crystal_dry_ctrl_9X7U", 0)
    _, _, pca_ctrl, _ = extract_groove_aligned_peptide_heavy(m_ctrl, cryst1.heavy_ca)
    ax_p1.plot(
        pos_x,
        (pca_ctrl - np.nanmean(floor_ca, axis=0)) @ z_vec,
        ls="-.",
        lw=1.8,
        color="#4b5563",
        label="Dry Crystal 5ns Ctrl",
    )
    ax_p2.plot(
        pos_x,
        np.linalg.norm(pca_ctrl - cryst1.pep_ca, axis=1),
        ls="-.",
        lw=1.8,
        color="#4b5563",
        label="Dry Crystal 5ns Ctrl",
    )

    for ax in (ax_p1, ax_p2):
        ax.set_xticks(pos_x)
        ax.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(TARGET_PEPTIDE, 1)])
        ax.grid(alpha=0.25)
    ax_p1.set_ylabel("Height Above Groove Floor Toward TCR (Å)")
    ax_p1.set_title("A. Central P5–P6 Bulge Height Profile (Min vs Post-5ns MD)")
    ax_p1.legend(fontsize=7.2, ncol=2, loc="lower center")
    ax_p2.set_ylabel("Groove-Aligned Cα Error vs 9X7U Crystal (Å)")
    ax_p2.set_title("B. Per-Residue Peptide Error (Dashed=Min, Solid=5ns MD)")
    ax_p2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_per_residue_profiles_and_bulge.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 6: 5 ns Explicit-Solvent MD Stability & GCMC Bridging-Water Recovery
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=300)
    ax_m1, ax_m2, ax_m3 = axes
    for item in manifest:
        mid = item["medoid_id"]
        t = item["tool"]
        s4 = s4_by_id[mid]
        ts = np.arange(1, len(s4["rmsd_vs_crystal_timeseries_A"]) + 1) * 0.02
        ls = "-" if item["medoid_tag"] in ("c0", "positive_ctrl") else ":"
        lw = 2.0 if item["medoid_tag"] in ("c0", "positive_ctrl") else 1.2
        lbl = (
            f"{TOOL_LABELS[t]} ({item['medoid_tag']})"
            if item["medoid_tag"] in ("c0", "positive_ctrl", "top1conf_c0") or len(ts) > 0
            else None
        )
        ax_m1.plot(
            ts,
            s4["rmsd_vs_crystal_timeseries_A"],
            ls=ls,
            lw=lw,
            color=TOOL_COLORS[t],
            alpha=0.85,
            label=f"{t}:{item['medoid_tag']}",
        )

    ax_m1.axhline(asu2["pep_ca_rmsd"], color="#374151", ls="--", lw=1.0)
    ax_m1.set_xlabel("Production NPT Time (ns)")
    ax_m1.set_ylabel("Peptide Cα RMSD vs 9X7U Crystal (Å)")
    ax_m1.set_title("A. 5 ns MD Conformational Stability Across Medoids")
    ax_m1.legend(fontsize=6.5, ncol=2, loc="best")
    ax_m1.grid(alpha=0.25)

    # Panel B: GCMC N_sphere convergence traces during UVT1 + UVT2
    div_x = None
    for item in manifest:
        is_bmd_c1 = item["medoid_id"].startswith("boltz2_md_c1")
        if item["medoid_tag"] not in ("c0", "positive_ctrl") and not is_bmd_c1:
            continue
        mid = item["medoid_id"]
        t = item["tool"]
        s4 = s4_by_id[mid]
        tr1 = list(s4["uvt1_n_trace"])
        tr2 = list(s4["uvt2_n_trace"])
        tr_all = tr1 + tr2
        if div_x is None:
            div_x = len(tr1) - 0.5
        col = "#10b981" if is_bmd_c1 else TOOL_COLORS[t]
        ls = "--" if is_bmd_c1 else "-"
        tag_s = " c1" if is_bmd_c1 else ""
        ax_m2.plot(
            np.arange(len(tr_all)),
            tr_all,
            lw=1.8,
            ls=ls,
            color=col,
            label=f"{TOOL_LABELS[t]}{tag_s} (N={tr2[-1]})",
        )
    if div_x is not None:
        ax_m2.axvline(div_x, color="#4b5563", ls=":", lw=1.3)
        y_top = ax_m2.get_ylim()[1]
        ax_m2.text(
            div_x + 1.0,
            y_top * 0.94,
            "150 ps NPT",
            fontsize=7.5,
            color="#374151",
            va="top",
        )
    ax_m2.set_xlabel("GCMC Cycle (UVT1: 0–20 | 150 ps NPT | UVT2: 21–71)")
    ax_m2.set_ylabel("Waters in 10 Å Groove Sphere")
    ax_m2.set_title("B. grand GCMC Groove Water Insertion Convergence")
    ax_m2.legend(fontsize=7.0, loc="lower right", ncol=1)
    ax_m2.grid(alpha=0.25)

    # Panel C: Crystal Bridging Water Recall @ 1.0 A & 1.5 A
    x_m3 = np.arange(len(df_s4))
    ax_m3.bar(
        x_m3 - 0.18,
        100.0 * df_s4["crystal_bridge_recall_1p0A"],
        width=0.35,
        color="#2563eb",
        label="Within 1.0 Å",
    )
    ax_m3.bar(
        x_m3 + 0.18,
        100.0 * df_s4["crystal_bridge_recall_1p5A"],
        width=0.35,
        color="#06b6d4",
        label="Within 1.5 Å",
    )
    ax_m3.set_xticks(x_m3)
    ax_m3.set_xticklabels(
        [f"{r['tool']}\n({r['medoid_tag']})" for _, r in df_s4.iterrows()],
        rotation=40,
        ha="right",
        fontsize=7.2,
    )
    ax_m3.set_ylabel("9X7U Crystal Bridging-Water Recall (%)")
    ax_m3.set_title("C. Recovery of 9X7U Ordered Groove Bridging Waters")
    ax_m3.set_ylim(0, 105)
    ax_m3.legend(fontsize=8)
    ax_m3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_explicit_md_stability_and_gcmc_waters.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 7: Measured Modal Cost & 13-Complex Scale-Up Projection
    # =========================================================================
    # Collect Stage 1, Stage 2, Stage 4 measured costs
    stage_costs: dict[str, dict[str, float]] = {}
    for t in ALL_ATOM_TOOLS + ["mhcdiff"]:
        m = json.loads((RAW_DIR / t / "metadata.json").read_text())
        key = "boltz2 (xray+md)" if t.startswith("boltz2") else t
        if key not in stage_costs:
            stage_costs[key] = {"wall_sec": 0.0, "cost_usd": 0.0}
        if t == "boltz2_md":
            # Same container run as boltz2_xray; add cleanly!
            stage_costs[key]["wall_sec"] += float(m["elapsed_sec"])
            stage_costs[key]["cost_usd"] += float(m["estimated_cost_usd"])
        elif t == "boltz2_xray":
            stage_costs[key]["wall_sec"] += float(m["elapsed_sec"])
            stage_costs[key]["cost_usd"] += float(m["estimated_cost_usd"])
        else:
            stage_costs[key]["wall_sec"] = float(m["elapsed_sec"])
            stage_costs[key]["cost_usd"] = float(m["estimated_cost_usd"])

    s2_qc = json.loads((METRICS_DIR / "stage2_implicit_qc.json").read_text())
    s2_reb = json.loads((METRICS_DIR / "stage2_mhcdiff_rebuild_qc.json").read_text())
    s2_cost = float(s2_qc["estimated_cost_usd"]) + float(s2_reb["estimated_cost_usd"])
    s4_cost = float(stage4_data["estimated_cost_usd"])

    labels_cost = list(stage_costs.keys()) + [
        "Stage 2: Implicit Min\n(200 + rebuilt)",
        "Stage 4: GCMC + 5ns MD\n(all medoids)",
    ]
    vals_1x = [stage_costs[k]["cost_usd"] for k in stage_costs] + [s2_cost, s4_cost]
    vals_13x = [v * 13.0 for v in vals_1x]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    x_c7 = np.arange(len(labels_cost))
    b1 = axes[0].bar(
        x_c7,
        vals_1x,
        color=["#1d4ed8", "#7c3aed", "#ea580c", "#db2777", "#059669", "#4b5563", "#0891b2"],
    )
    axes[0].set_xticks(x_c7)
    axes[0].set_xticklabels(labels_cost, rotation=28, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Measured Cost on 9X7U (USD)")
    axes[0].set_title(f"A. 9X7U Smoke-Test Cost Breakdown (Total = ${sum(vals_1x):.2f})")
    for b in b1:
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.02,
            f"${b.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[0].grid(axis="y", alpha=0.25)

    b2 = axes[1].bar(
        x_c7,
        vals_13x,
        color=["#1d4ed8", "#7c3aed", "#ea580c", "#db2777", "#059669", "#4b5563", "#0891b2"],
        alpha=0.85,
    )
    axes[1].set_xticks(x_c7)
    axes[1].set_xticklabels(labels_cost, rotation=28, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Projected 13-Complex Cost (USD)")
    axes[1].set_title(
        f"B. Full 13-Complex Scale-Up Projection (Linear Total = ${sum(vals_13x):.2f})"
    )
    for b in b2:
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.3,
            f"${b.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_runtime_cost_and_13complex_projection.png", dpi=300)
    plt.close(fig)

    cost_summary = {
        "stage1_tools": stage_costs,
        "stage2_implicit_cost_usd": round(s2_cost, 4),
        "stage4_explicit_cost_usd": round(s4_cost, 4),
        "total_smoke_test_usd": round(sum(vals_1x), 4),
        "projected_13_complex_usd": round(sum(vals_13x), 2),
        "gpu_rates_usd_per_sec": MODAL_GPU_RATE_PER_SEC,
    }
    (METRICS_DIR / "cost_and_runtime_summary.json").write_text(
        json.dumps(cost_summary, indent=2), encoding="utf-8"
    )
    print(
        "[Phase B] Generated all 7 figures, 2 PyMOL PNGs, ChimeraX scripts, "
        f"and cost summary (${sum(vals_1x):.2f})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 9X7U pMHC ensemble smoke test")
    parser.add_argument("--phase", choices=["A", "B"], required=True)
    parser.add_argument(
        "--step",
        choices=["mhcdiff_cluster", "full_cluster"],
        default="full_cluster",
        help="Sub-step within Phase A",
    )
    args = parser.parse_args()
    if args.phase == "A":
        if args.step == "mhcdiff_cluster":
            run_phase_a_mhcdiff_cluster()
        else:
            run_phase_a_full_cluster()
    else:
        run_phase_b()


if __name__ == "__main__":
    main()
