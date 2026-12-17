"""Local clustering comparison: k-Medoids (PAM) vs Hierarchical on P1-P9 and P4-P8 heavy atoms.

Compares non-greedy clustering algorithms (exact PAM / k-Medoids and Average-Linkage
Hierarchical clustering) against greedy GROMOS on Stage 2 OpenMM-minimized ensembles
(n=80/target across 4 predictors) for YLS, AID, and AID_WT.

Designed around fine-resolution state discovery followed by noise filtering:
  - Identifies finer candidate conformational states across full-peptide (P1-P9) and
    TCR-facing bulge (P4-P8) heavy-atom RMSD spaces.
  - Filters out small/single-seed noise clusters (`size < min_size` or
    `n_unique_seeds < min_seeds`) before selecting final cluster medoids.
  - Evaluates cross-tool support, backbone vs side-chain divergence, and AID vs AID_WT
    mutant-selectivity of every surviving medoid.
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_ensemble_run import (  # noqa: E402
    TOOL_COLORS,
    TOOL_LABELS,
    TOOL_MARKERS,
    TOOLS,
    PMHCModel,
    _capture_3view_pymol,
    _hex_to_rgb255,
    _write_aligned_cif,
    compute_groove_floor_heights,
    extract_groove_aligned_peptide_heavy,
    gromos_cluster,
    load_structure,
)

CONFORMER_HEX = [
    "#0072B2",  # Royal Blue
    "#D55E00",  # Vermilion
    "#16A34A",  # Emerald Green
    "#A21CAF",  # Magenta-Purple
    "#CA8A04",  # Gold-Amber
    "#0891B2",  # Cyan-Teal
    "#DC2626",  # Crimson
    "#4F46E5",  # Indigo
]
CONFORMER_RGB = [
    [0.00, 0.45, 0.70],
    [0.84, 0.37, 0.00],
    [0.09, 0.64, 0.29],
    [0.64, 0.11, 0.69],
    [0.79, 0.54, 0.02],
    [0.03, 0.57, 0.70],
    [0.86, 0.15, 0.15],
    [0.31, 0.27, 0.90],
]
SHARED_P8_ATOMS = {"N", "CA", "C", "O", "CB"}


def _load_target(
    run_dir: Path, target_id: str, peptide_seq: str
) -> tuple[list[PMHCModel], list[dict[str, Any]]]:
    raw_dir = run_dir / "raw"
    min_dir = run_dir / "minimized_dry"
    models: list[PMHCModel] = []
    recs: list[dict[str, Any]] = []
    for tool in TOOLS:
        meta = json.loads((raw_dir / tool / "metadata.json").read_text(encoding="utf-8"))
        for s in meta["targets"][target_id]["samples"]:
            sid = s["sample_id"]
            p = min_dir / tool / target_id / s["file"]
            models.append(load_structure(p, tool, target_id, peptide_seq, "minimized", sid))
            recs.append(
                {
                    "target_id": target_id,
                    "peptide": peptide_seq,
                    "tool": tool,
                    "sample_id": sid,
                    "seed": int(s["seed"]),
                    "sample_idx": int(s["sample_idx"]),
                    "seed_key": f"{tool}_s{s['seed']}",
                }
            )
    return models, recs


def _compute_distance_matrices(
    models: list[PMHCModel], ref_groove_ca: np.ndarray
) -> dict[str, Any]:
    """Compute CA (P1-P9), full heavy (P1-P9), and TCR-facing heavy (P4-P8) RMSD matrices."""
    n = len(models)
    ca_al = np.zeros((n, 9, 3), dtype=np.float64)
    h_dicts: list[dict[tuple[int, str], np.ndarray]] = []
    heights = np.zeros((n, 9), dtype=np.float64)
    for i, m in enumerate(models):
        _, _, pca, hd = extract_groove_aligned_peptide_heavy(m, ref_groove_ca)
        ca_al[i] = pca
        h_dicts.append(hd)
        heights[i] = compute_groove_floor_heights(ref_groove_ca, pca)

    common_all = sorted(set.intersection(*(set(d.keys()) for d in h_dicts)))
    common_p48 = [k for k in common_all if 4 <= k[0] <= 8]

    def _pdist(arr: np.ndarray) -> np.ndarray:
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            diff = arr[i + 1 :] - arr[i : i + 1]
            d = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=1))
            mat[i, i + 1 :] = d
            mat[i + 1 :, i] = d
        return mat

    arr_all = np.array([[d[k] for k in common_all] for d in h_dicts], dtype=np.float64)
    arr_p48 = np.array([[d[k] for k in common_p48] for d in h_dicts], dtype=np.float64)

    return {
        "ca": _pdist(ca_al),
        "heavy_p1_9": _pdist(arr_all),
        "heavy_p4_8": _pdist(arr_p48),
        "ca_al": ca_al,
        "h_dicts": h_dicts,
        "heights": heights,
        "n_atoms_p1_9": len(common_all),
        "n_atoms_p4_8": len(common_p48),
    }


def pam_kmedoids(dist_mat: np.ndarray, k: int, n_restarts: int = 25) -> tuple[list[int], list[int]]:
    """Exact Partitioning Around Medoids (PAM) with BUILD + multi-start SWAP convergence."""
    n = dist_mat.shape[0]
    if k <= 1:
        med = int(np.argmin(dist_mat.mean(axis=1)))
        return [0] * n, [med]
    if k >= n:
        return list(range(n)), list(range(n))

    rng = np.random.default_rng(42)
    best_cost = float("inf")
    best_meds: list[int] = []

    # Candidate 0: deterministic BUILD initialization (Kaufman & Rousseeuw)
    init_sets: list[list[int]] = []
    m0 = int(np.argmin(dist_mat.sum(axis=1)))
    build_meds = [m0]
    for _ in range(1, k):
        cur_d = dist_mat[:, build_meds].min(axis=1)
        gains = np.maximum(0.0, cur_d[:, None] - dist_mat).sum(axis=0)
        for m in build_meds:
            gains[m] = -1.0
        build_meds.append(int(np.argmax(gains)))
    init_sets.append(build_meds)

    # Additional farthest-point + random k-medoids++ style restarts
    for r_i in range(n_restarts):
        if r_i < 5:
            seed_m = [int(rng.integers(0, n))]
            while len(seed_m) < k:
                d_min = dist_mat[:, seed_m].min(axis=1)
                d_min[seed_m] = -1.0
                seed_m.append(int(np.argmax(d_min)))
            init_sets.append(seed_m)
        else:
            init_sets.append(rng.choice(n, size=k, replace=False).tolist())

    for meds in init_sets:
        meds = list(meds)
        while True:
            cur_cost = float(dist_mat[:, meds].min(axis=1).sum())
            best_swap = None
            best_swap_cost = cur_cost - 1e-12
            med_set = set(meds)
            for pos in range(k):
                for cand in range(n):
                    if cand in med_set:
                        continue
                    trial = list(meds)
                    trial[pos] = cand
                    tc = float(dist_mat[:, trial].min(axis=1).sum())
                    if tc < best_swap_cost:
                        best_swap_cost = tc
                        best_swap = (pos, cand)
            if best_swap is None:
                break
            meds[best_swap[0]] = best_swap[1]
        final_cost = float(dist_mat[:, meds].min(axis=1).sum())
        if final_cost < best_cost:
            best_cost = final_cost
            best_meds = sorted(meds)

    assign = np.argmin(dist_mat[:, best_meds], axis=1)
    # Sort clusters descending by size and recompute exact cluster medoid
    clusters = []
    for ci in range(k):
        members = np.where(assign == ci)[0].tolist()
        if not members:
            continue
        sub = dist_mat[np.ix_(members, members)]
        med = members[int(np.argmin(sub.mean(axis=1)))]
        clusters.append((len(members), med, members))
    clusters.sort(key=lambda x: (-x[0], x[1]))

    labels = [-1] * n
    ordered_meds = []
    for new_cid, (_, med, members) in enumerate(clusters):
        ordered_meds.append(med)
        for m in members:
            labels[m] = new_cid
    return labels, ordered_meds


def hierarchical_clusters(
    dist_mat: np.ndarray, cutoff: float, linkage_method: str = "average"
) -> tuple[list[int], list[int]]:
    """Hierarchical clustering on precomputed RMSD matrix with exact per-cluster medoids."""
    n = dist_mat.shape[0]
    z = linkage(squareform(dist_mat, checks=False), method=linkage_method)
    raw_lbl = fcluster(z, t=cutoff, criterion="distance")
    groups: dict[int, list[int]] = {}
    for idx, lab in enumerate(raw_lbl):
        groups.setdefault(int(lab), []).append(idx)

    clusters = []
    for members in groups.values():
        sub = dist_mat[np.ix_(members, members)]
        med = members[int(np.argmin(sub.mean(axis=1)))]
        clusters.append((len(members), med, members))
    clusters.sort(key=lambda x: (-x[0], x[1]))

    labels = [-1] * n
    meds = []
    for new_cid, (_, med, members) in enumerate(clusters):
        meds.append(med)
        for m in members:
            labels[m] = new_cid
    return labels, meds


def summarize_partition(
    dist_mat: np.ndarray,
    labels: list[int],
    meds: list[int],
    recs: list[dict[str, Any]],
    *,
    min_size: int = 5,
    min_seeds: int = 2,
) -> dict[str, Any]:
    """Evaluate a clustering partition and apply small-cluster / single-seed noise filtering."""
    n = len(labels)
    k = len(meds)
    sil = float(silhouette_score(dist_mat, labels, metric="precomputed")) if 2 <= k < n else 0.0

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for cid, med in enumerate(meds):
        members = [i for i, lab in enumerate(labels) if lab == cid]
        unique_seeds = sorted({recs[i]["seed_key"] for i in members})
        sub = dist_mat[np.ix_(members, members)]
        mean_intra = (
            float(sub[np.triu_indices(len(members), k=1)].mean()) if len(members) > 1 else 0.0
        )
        max_to_med = float(dist_mat[med, members].max()) if members else 0.0
        diameter = float(sub.max()) if len(members) > 1 else 0.0
        tool_votes = {t: sum(1 for i in members if recs[i]["tool"] == t) for t in TOOLS}
        entry = {
            "raw_cluster_id": cid,
            "medoid_idx": med,
            "size": len(members),
            "pct": round(100.0 * len(members) / n, 2),
            "n_unique_seeds": len(unique_seeds),
            "n_tools": sum(1 for v in tool_votes.values() if v > 0),
            "tool_votes": tool_votes,
            "members": members,
            "mean_intra_A": round(mean_intra, 3),
            "max_to_med_A": round(max_to_med, 3),
            "diameter_A": round(diameter, 3),
        }
        if len(members) >= min_size and len(unique_seeds) >= min_seeds:
            kept.append(entry)
        else:
            dropped.append(entry)

    kept_med_idxs = [c["medoid_idx"] for c in kept]
    if len(kept_med_idxs) >= 2:
        km_sub = dist_mat[np.ix_(kept_med_idxs, kept_med_idxs)]
        tri = np.triu_indices(len(kept_med_idxs), k=1)
        min_inter_med = float(km_sub[tri].min())
        mean_inter_med = float(km_sub[tri].mean())
    else:
        min_inter_med = 0.0
        mean_inter_med = 0.0

    kept_n = sum(c["size"] for c in kept)
    dropped_n = sum(c["size"] for c in dropped)
    # Silhouette restricted to kept members (measures clarity of kept states once noise is dropped)
    if len(kept) >= 2:
        k_idx = [i for c in kept for i in c["members"]]
        k_lab = [ci for ci, c in enumerate(kept) for _ in c["members"]]
        sil_kept = float(
            silhouette_score(dist_mat[np.ix_(k_idx, k_idx)], k_lab, metric="precomputed")
        )
    else:
        sil_kept = 0.0

    return {
        "n_total_clusters": k,
        "n_kept_clusters": len(kept),
        "n_dropped_clusters": len(dropped),
        "kept_models_n": kept_n,
        "kept_models_pct": round(100.0 * kept_n / n, 1),
        "dropped_models_n": dropped_n,
        "silhouette_all": round(sil, 4),
        "silhouette_kept": round(sil_kept, 4),
        "min_inter_medoid_A": round(min_inter_med, 3),
        "mean_inter_medoid_A": round(mean_inter_med, 3),
        "kept": kept,
        "dropped": dropped,
        "labels": labels,
    }


def _select_fine_pam(sweep: list[dict[str, Any]], *, min_sep_A: float) -> dict[str, Any]:
    """Lean toward finer unique states: maximize kept clusters with distinct medoids & good sil."""
    valid = [
        s
        for s in sweep
        if (s["n_kept_clusters"] == 1)
        or (s["n_kept_clusters"] >= 2 and s["min_inter_medoid_A"] >= min_sep_A)
    ]
    if not valid:
        # Unimodal ensemble where every split has medoids closer than min_sep_A -> stay minimal
        return sweep[0]
    strong_multi = [s for s in valid if s["n_kept_clusters"] >= 2 and s["silhouette_kept"] >= 0.32]
    if strong_multi:
        max_kept = max(s["n_kept_clusters"] for s in strong_multi)
        top_group = [s for s in strong_multi if s["n_kept_clusters"] == max_kept]
        return max(top_group, key=lambda s: (s["silhouette_kept"], -s["dropped_models_n"]))
    return max(valid, key=lambda s: (s["silhouette_all"], -s["n_total_clusters"]))


def _select_fine_hier(sweep: list[dict[str, Any]], *, min_sep_A: float) -> dict[str, Any]:
    """Select fine-resolution hierarchical cutoff preserving distinct, substantial basins."""
    valid = [
        s
        for s in sweep
        if (s["n_kept_clusters"] == 1 and s["kept_models_pct"] >= 80.0)
        or (
            s["n_kept_clusters"] >= 2
            and s["min_inter_medoid_A"] >= min_sep_A
            and s["kept_models_pct"] >= 80.0
        )
    ]
    if not valid:
        valid = [s for s in sweep if s["kept_models_pct"] >= 80.0] or sweep
    strong_multi = [s for s in valid if s["n_kept_clusters"] >= 2 and s["silhouette_kept"] >= 0.35]
    if strong_multi:
        max_kept = max(s["n_kept_clusters"] for s in strong_multi)
        top_group = [s for s in strong_multi if s["n_kept_clusters"] == max_kept]
        return max(top_group, key=lambda s: (s["silhouette_kept"], s["kept_models_pct"]))
    unimodal = [s for s in valid if s["n_kept_clusters"] == 1 and s["kept_models_pct"] >= 90.0]
    if unimodal:
        return min(unimodal, key=lambda s: s["param"])
    return max(valid, key=lambda s: (s["silhouette_all"], s["kept_models_pct"]))


def _compute_aid_vs_wt_min_dists(
    aid_bundle: dict[str, Any], wt_bundle: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """For each AID model, compute min CA and min shared-heavy distance to all 80 AID_WT models."""
    aid_ca = aid_bundle["ca_al"]
    wt_ca = wt_bundle["ca_al"]
    diff_ca = aid_ca[:, None, :, :] - wt_ca[None, :, :, :]
    ca_mat = np.sqrt(np.mean(np.sum(diff_ca**2, axis=3), axis=2))  # [80, 80]

    aid_hd = aid_bundle["h_dicts"]
    wt_hd = wt_bundle["h_dicts"]
    shared_keys = sorted(
        k
        for k in set.intersection(*(set(d.keys()) for d in aid_hd + wt_hd))
        if (k[0] != 8) or (k[1] in SHARED_P8_ATOMS)
    )
    a_arr = np.array([[d[k] for k in shared_keys] for d in aid_hd], dtype=np.float64)
    w_arr = np.array([[d[k] for k in shared_keys] for d in wt_hd], dtype=np.float64)
    diff_sh = a_arr[:, None, :, :] - w_arr[None, :, :, :]
    sh_mat = np.sqrt(np.mean(np.sum(diff_sh**2, axis=3), axis=2))
    return ca_mat.min(axis=1), sh_mat.min(axis=1)


def run_comparison(
    aid_run: str,
    wt_run: str,
    out_dir_name: str,
    *,
    min_size: int = 5,
    min_seeds: int = 2,
) -> None:
    aid_dir = Path("results") / aid_run
    wt_dir = Path("results") / wt_run
    out_dir = Path("results") / out_dir_name
    fig_dir = out_dir / "figures"
    metrics_dir = out_dir / "metrics"
    align_dir = out_dir / "alignments_png"
    chx_dir = out_dir / "chimerax"
    chx_struct_dir = chx_dir / "aligned_structures"
    for d in (fig_dir, metrics_dir, align_dir, chx_dir, chx_struct_dir):
        d.mkdir(parents=True, exist_ok=True)

    target_specs = [
        ("YLS", "YLSGLNYLV", aid_dir),
        ("AID", "AIDAALTFV", aid_dir),
        ("AID_WT", "AIDAALTSV", wt_dir),
    ]

    loaded: dict[str, tuple[list[PMHCModel], list[dict[str, Any]]]] = {}
    for tid, pep, rdir in target_specs:
        loaded[tid] = _load_target(rdir, tid, pep)

    # Share AID canonical groove frame across AID and AID_WT for direct specificity distance
    aid_ref_groove = loaded["AID"][0][0].heavy_ca
    bundles: dict[str, dict[str, Any]] = {}
    for tid, pep, _ in target_specs:
        models, recs = loaded[tid]
        ref_g = aid_ref_groove if tid in ("AID", "AID_WT") else models[0].heavy_ca
        dinfo = _compute_distance_matrices(models, ref_g)
        dinfo["models"] = models
        dinfo["recs"] = recs
        dinfo["peptide"] = pep
        dinfo["ref_groove_ca"] = ref_g
        for sp in ("heavy_p1_9", "heavy_p4_8"):
            dinfo[f"mds_{sp}"] = MDS(
                n_components=2,
                metric="precomputed",
                init="classical_mds",
                n_init=1,
                random_state=42,
                normalized_stress="auto",
            ).fit_transform(dinfo[sp])
        bundles[tid] = dinfo

    aid_nn_wt_ca, aid_nn_wt_sh = _compute_aid_vs_wt_min_dists(bundles["AID"], bundles["AID_WT"])

    # Sweep PAM (k=2..10), Hierarchical Average-Linkage (cutoffs), and GROMOS baseline
    spaces = [
        ("heavy_p1_9", "Full Peptide Heavy (P1–P9)", 0.80, [0.75, 0.90, 1.00, 1.15, 1.30, 1.50]),
        ("heavy_p4_8", "TCR-Facing Heavy (P4–P8)", 0.82, [0.85, 1.00, 1.15, 1.30, 1.50, 1.75]),
    ]

    sweep_rows: list[dict[str, Any]] = []
    selected_results: dict[tuple[str, str, str], dict[str, Any]] = {}
    catalog_rows: list[dict[str, Any]] = []
    sweep_cache: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for tid, pep, _ in target_specs:
        b = bundles[tid]
        recs = b["recs"]
        for sp_key, _sp_label, min_sep_a, hier_cuts in spaces:
            dmat = b[sp_key]

            # 1) PAM sweep (k = 2..10)
            pam_sweep: list[dict[str, Any]] = []
            for k in range(2, 11):
                lbls, meds = pam_kmedoids(dmat, k)
                sm = summarize_partition(
                    dmat, lbls, meds, recs, min_size=min_size, min_seeds=min_seeds
                )
                sm["param"] = k
                sm["param_label"] = f"k={k}"
                pam_sweep.append(sm)
                sweep_rows.append(
                    {
                        "target_id": tid,
                        "space": sp_key,
                        "method": "pam",
                        "param": k,
                        "n_total_clusters": sm["n_total_clusters"],
                        "n_kept_clusters": sm["n_kept_clusters"],
                        "n_dropped_clusters": sm["n_dropped_clusters"],
                        "kept_models_n": sm["kept_models_n"],
                        "kept_models_pct": sm["kept_models_pct"],
                        "silhouette_all": sm["silhouette_all"],
                        "silhouette_kept": sm["silhouette_kept"],
                        "min_inter_medoid_A": sm["min_inter_medoid_A"],
                        "kept_sizes": json.dumps([c["size"] for c in sm["kept"]]),
                    }
                )
            sweep_cache[(tid, sp_key, "pam")] = pam_sweep
            sel_pam = _select_fine_pam(pam_sweep, min_sep_A=min_sep_a)
            selected_results[(tid, sp_key, "pam")] = sel_pam

            # 2) Hierarchical Average-Linkage sweep
            hier_sweep: list[dict[str, Any]] = []
            for cut in hier_cuts:
                lbls, meds = hierarchical_clusters(dmat, cut, linkage_method="average")
                sm = summarize_partition(
                    dmat, lbls, meds, recs, min_size=min_size, min_seeds=min_seeds
                )
                sm["param"] = cut
                sm["param_label"] = f"d={cut:.2f}Å"
                hier_sweep.append(sm)
                sweep_rows.append(
                    {
                        "target_id": tid,
                        "space": sp_key,
                        "method": "hierarchical_avg",
                        "param": cut,
                        "n_total_clusters": sm["n_total_clusters"],
                        "n_kept_clusters": sm["n_kept_clusters"],
                        "n_dropped_clusters": sm["n_dropped_clusters"],
                        "kept_models_n": sm["kept_models_n"],
                        "kept_models_pct": sm["kept_models_pct"],
                        "silhouette_all": sm["silhouette_all"],
                        "silhouette_kept": sm["silhouette_kept"],
                        "min_inter_medoid_A": sm["min_inter_medoid_A"],
                        "kept_sizes": json.dumps([c["size"] for c in sm["kept"]]),
                    }
                )
            sweep_cache[(tid, sp_key, "hierarchical_avg")] = hier_sweep
            sel_hier = _select_fine_hier(hier_sweep, min_sep_A=min_sep_a)
            selected_results[(tid, sp_key, "hierarchical_avg")] = sel_hier

            # 3) Baseline GROMOS at reference cutoff (1.00 A P1-P9 / 1.15 A P4-P8)
            g_cut = 1.00 if sp_key == "heavy_p1_9" else 1.15
            g_res = gromos_cluster(dmat, g_cut)
            g_meds = [c["medoid_idx"] for c in g_res["clusters"]]
            g_sm = summarize_partition(
                dmat, g_res["labels"], g_meds, recs, min_size=min_size, min_seeds=min_seeds
            )
            g_sm["param"] = g_cut
            g_sm["param_label"] = f"r={g_cut:.2f}Å"
            selected_results[(tid, sp_key, "gromos")] = g_sm
            sweep_rows.append(
                {
                    "target_id": tid,
                    "space": sp_key,
                    "method": "gromos",
                    "param": g_cut,
                    "n_total_clusters": g_sm["n_total_clusters"],
                    "n_kept_clusters": g_sm["n_kept_clusters"],
                    "n_dropped_clusters": g_sm["n_dropped_clusters"],
                    "kept_models_n": g_sm["kept_models_n"],
                    "kept_models_pct": g_sm["kept_models_pct"],
                    "silhouette_all": g_sm["silhouette_all"],
                    "silhouette_kept": g_sm["silhouette_kept"],
                    "min_inter_medoid_A": g_sm["min_inter_medoid_A"],
                    "kept_sizes": json.dumps([c["size"] for c in g_sm["kept"]]),
                }
            )

            # Record detailed catalog of surviving medoids for PAM and Hierarchical
            for m_key, sm in [("pam", sel_pam), ("hierarchical_avg", sel_hier), ("gromos", g_sm)]:
                for ki, c in enumerate(sm["kept"]):
                    mi = c["medoid_idx"]
                    r = recs[mi]
                    tv = c["tool_votes"]
                    row: dict[str, Any] = {
                        "target_id": tid,
                        "peptide": pep,
                        "space": sp_key,
                        "method": m_key,
                        "setting": sm["param_label"],
                        "conformer_id": f"M{ki}",
                        "size": c["size"],
                        "pct": c["pct"],
                        "n_unique_seeds": c["n_unique_seeds"],
                        "n_tools": c["n_tools"],
                        "votes_xray_md_prot_esm": (
                            f"{tv['boltz2_xray']}/{tv['boltz2_md']}/"
                            f"{tv['protenix']}/{tv['esmfold2']}"
                        ),
                        "medoid_tool": r["tool"],
                        "medoid_sample": r["sample_id"],
                        "mean_intra_A": c["mean_intra_A"],
                        "max_to_med_A": c["max_to_med_A"],
                        "diameter_A": c["diameter_A"],
                        "p5_height_A": round(float(b["heights"][mi, 4]), 2),
                        "p6_height_A": round(float(b["heights"][mi, 5]), 2),
                        "p7_height_A": round(float(b["heights"][mi, 6]), 2),
                        "p8_height_A": round(float(b["heights"][mi, 7]), 2),
                    }
                    if tid == "AID":
                        row["min_dist_to_WT_ca_A"] = round(float(aid_nn_wt_ca[mi]), 3)
                        row["min_dist_to_WT_shared_heavy_A"] = round(float(aid_nn_wt_sh[mi]), 3)
                    else:
                        row["min_dist_to_WT_ca_A"] = None
                        row["min_dist_to_WT_shared_heavy_A"] = None
                    catalog_rows.append(row)

    df_sweep = pd.DataFrame(sweep_rows)
    df_cat = pd.DataFrame(catalog_rows)
    df_sweep.to_csv(metrics_dir / "clustering_sweep_metrics.csv", index=False)
    df_cat.to_csv(metrics_dir / "selected_conformers_catalog.csv", index=False)

    # =========================================================================
    # FIGURE 1: PARAMETER SWEEPS (TOTAL vs KEPT CLUSTERS & SILHOUETTE)
    # =========================================================================
    fig, axes = plt.subplots(3, 2, figsize=(15.2, 12.2), dpi=300)
    for row_i, (tid, pep, _) in enumerate(target_specs):
        # Left: PAM k=2..10 across P1-P9 and P4-P8
        ax0 = axes[row_i, 0]
        ax0_r = ax0.twinx()
        for sp_key, col, ls, lbl in [
            ("heavy_p1_9", "#0072B2", "-", "P1–P9 Heavy"),
            ("heavy_p4_8", "#D55E00", "--", "P4–P8 TCR-Facing"),
        ]:
            sw = sweep_cache[(tid, sp_key, "pam")]
            ks = [s["param"] for s in sw]
            n_kept = [s["n_kept_clusters"] for s in sw]
            sil_k = [s["silhouette_kept"] for s in sw]
            ax0.plot(ks, n_kept, color=col, ls=ls, marker="o", lw=2.1, ms=6, label=f"{lbl} Kept")
            sel = selected_results[(tid, sp_key, "pam")]
            ax0.scatter(
                [sel["param"]],
                [sel["n_kept_clusters"]],
                marker="*",
                s=220,
                color="#FACC15",
                edgecolors="#111827",
                linewidths=1.0,
                zorder=8,
            )
            ax0_r.plot(
                ks,
                sil_k,
                color=col,
                ls=":",
                marker="^",
                lw=1.5,
                ms=4.5,
                alpha=0.75,
                label=f"{lbl} Sil(kept)",
            )
        ax0.set_xticks(range(2, 11))
        ax0.set_xlabel("PAM k (Initial Partition Count)")
        ax0.set_ylabel(f"# Kept Clusters (n ≥ {min_size}, seeds ≥ {min_seeds})")
        ax0_r.set_ylabel("Silhouette Score (Kept Models)")
        ax0_r.set_ylim(-0.05, 0.85)
        ax0.set_ylim(0, 7.5)
        ax0.set_title(f"{tid} ({pep}): PAM Sweep — Kept Basins vs Silhouette")
        ax0.grid(alpha=0.25)
        if row_i == 0:
            h1, l1 = ax0.get_legend_handles_labels()
            h2, l2 = ax0_r.get_legend_handles_labels()
            ax0.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left", ncol=2)

        # Right: Hierarchical Average-Linkage cutoff sweep
        ax1 = axes[row_i, 1]
        for sp_key, col, ls, lbl in [
            ("heavy_p1_9", "#0072B2", "-", "P1–P9 Heavy"),
            ("heavy_p4_8", "#D55E00", "--", "P4–P8 TCR-Facing"),
        ]:
            sw = sweep_cache[(tid, sp_key, "hierarchical_avg")]
            cs = [s["param"] for s in sw]
            n_tot = [s["n_total_clusters"] for s in sw]
            n_kept = [s["n_kept_clusters"] for s in sw]
            ax1.plot(cs, n_kept, color=col, ls=ls, marker="s", lw=2.2, ms=6, label=f"{lbl} Kept")
            ax1.plot(
                cs,
                n_tot,
                color=col,
                ls=":",
                marker="x",
                lw=1.3,
                ms=5,
                alpha=0.55,
                label=f"{lbl} Total (incl. noise)",
            )
            sel = selected_results[(tid, sp_key, "hierarchical_avg")]
            ax1.scatter(
                [sel["param"]],
                [sel["n_kept_clusters"]],
                marker="*",
                s=220,
                color="#FACC15",
                edgecolors="#111827",
                linewidths=1.0,
                zorder=8,
            )
        ax1.set_xlabel("Hierarchical Average-Linkage Distance Cutoff (Å)")
        ax1.set_ylabel("# Clusters (Solid = Kept, Dotted = Total)")
        ax1.set_title(f"{tid} ({pep}): Hierarchical Cutoff Sweep & Noise Filtering")
        ax1.grid(alpha=0.25)
        if row_i == 0:
            ax1.legend(fontsize=7.5, loc="upper right", ncol=2)

    fig.suptitle(
        f"Figure 1. Fine-State Discovery & Noise Filtering (size ≥ {min_size}, "
        f"seeds ≥ {min_seeds}) — PAM vs Hierarchical Sweeps",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(fig_dir / "fig01_clustering_sweep_and_filtering.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 3x4 MDS GRID COMPARING PAM vs HIERARCHICAL ON P1-P9 & P4-P8
    # =========================================================================
    fig, axes = plt.subplots(3, 4, figsize=(20.0, 14.0), dpi=300)
    cols_spec = [
        ("heavy_p1_9", "pam", "P1–P9 Heavy: PAM"),
        ("heavy_p1_9", "hierarchical_avg", "P1–P9 Heavy: Hierarchical"),
        ("heavy_p4_8", "pam", "P4–P8 Bulge: PAM"),
        ("heavy_p4_8", "hierarchical_avg", "P4–P8 Bulge: Hierarchical"),
    ]
    for row_i, (tid, pep, _) in enumerate(target_specs):
        b = bundles[tid]
        recs = b["recs"]
        for col_i, (sp_key, m_key, col_title) in enumerate(cols_spec):
            ax = axes[row_i, col_i]
            xy = b[f"mds_{sp_key}"]
            sm = selected_results[(tid, sp_key, m_key)]
            # Plot dropped noise points first as muted gray X
            dropped_idxs = [i for c in sm["dropped"] for i in c["members"]]
            if dropped_idxs:
                ax.scatter(
                    xy[dropped_idxs, 0],
                    xy[dropped_idxs, 1],
                    color="#9CA3AF",
                    marker="x",
                    s=46,
                    linewidths=1.4,
                    alpha=0.85,
                    label=f"Filtered noise (n={len(dropped_idxs)})",
                    zorder=2,
                )
            # Plot kept clusters colored by cluster ID, marker shape by predictor!
            for ki, c in enumerate(sm["kept"]):
                col = CONFORMER_HEX[ki % len(CONFORMER_HEX)]
                for tool in TOOLS:
                    m_t = [i for i in c["members"] if recs[i]["tool"] == tool]
                    if not m_t:
                        continue
                    ax.scatter(
                        xy[m_t, 0],
                        xy[m_t, 1],
                        color=col,
                        marker=TOOL_MARKERS[tool],
                        s=50,
                        alpha=0.86,
                        edgecolors="white",
                        linewidths=0.5,
                        zorder=4,
                    )
                mi = c["medoid_idx"]
                ax.scatter(
                    [xy[mi, 0]],
                    [xy[mi, 1]],
                    marker="*",
                    s=260,
                    color="#FACC15",
                    edgecolors="#111827",
                    linewidths=1.1,
                    zorder=8,
                )
                ax.annotate(
                    f"M{ki} ({c['size']})",
                    (xy[mi, 0], xy[mi, 1]),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=7.8,
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "fc": "white",
                        "ec": col,
                        "lw": 1.1,
                        "alpha": 0.9,
                    },
                    zorder=9,
                )
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            ax.set_xlim(x0 - 0.05 * (x1 - x0), x1 + 0.16 * (x1 - x0))
            ax.set_ylim(y0 - 0.05 * (y1 - y0), y1 + 0.12 * (y1 - y0))
            ax.set_title(
                f"{tid}: {col_title} ({sm['param_label']})\n"
                f"Kept={sm['n_kept_clusters']} ({sm['kept_models_n']}/80), "
                f"Drop={sm['dropped_models_n']}, Sil={sm['silhouette_kept']:.2f}",
                fontsize=9.2,
            )
            ax.set_xlabel("MDS 1 (Å)", fontsize=8)
            if col_i == 0:
                ax.set_ylabel(f"{tid} ({pep})\nMDS 2 (Å)", fontsize=9, fontweight="bold")
            ax.grid(alpha=0.25)
            if dropped_idxs:
                ax.legend(fontsize=7.2, loc="lower right", framealpha=0.85)

    # Global shape legend at bottom explaining predictor shapes
    shape_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=TOOL_MARKERS[t],
            color="w",
            markerfacecolor="#374151",
            markersize=7.5,
            label=f"Shape = {TOOL_LABELS[t]}",
        )
        for t in TOOLS
    ] + [
        plt.Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="#FACC15",
            markeredgecolor="#111827",
            markersize=12,
            label="Kept Conformer Medoid (M0, M1, ...)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="x",
            color="#9CA3AF",
            linestyle="None",
            markersize=7.5,
            markeredgewidth=1.6,
            label=f"Filtered Small/Single-Seed Cluster (<{min_size} models or <{min_seeds} seeds)",
        ),
    ]
    fig.legend(
        handles=shape_handles,
        loc="lower center",
        ncol=3,
        fontsize=8.8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        "Figure 2. Side-by-Side Comparison of Fine-Resolution PAM vs Hierarchical Heavy-Atom "
        "Clustering (Colors = Kept Basins, Shapes = Predictors)",
        fontsize=13.0,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.97])
    fig.savefig(fig_dir / "fig02_pam_vs_hierarchical_mds_comparison.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: RECOMMENDED P4-P8 HIERARCHICAL/PAM MEDOIDS — VOTES & DIVERGENCE
    # =========================================================================
    # Use P4-P8 PAM (or Hierarchical) surviving conformers for YLS and AID to show exact
    # cross-tool support, inter-medoid P4-P8 heavy & CA divergence, and AID->WT selectivity!
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.6), dpi=300)
    for row_i, (tid, pep) in enumerate([("YLS", "YLSGLNYLV"), ("AID", "AIDAALTFV")]):
        b = bundles[tid]
        recs = b["recs"]
        sm = selected_results[(tid, "heavy_p4_8", "hierarchical_avg")]
        kept = sm["kept"]
        med_idxs = [c["medoid_idx"] for c in kept]

        # Col 0: Stacked cross-tool support per kept conformer
        ax0 = axes[row_i, 0]
        cx = np.arange(len(kept))
        bottom = np.zeros(len(kept))
        for t in TOOLS:
            vals = np.array([c["tool_votes"][t] for c in kept], dtype=float)
            ax0.bar(
                cx,
                vals,
                bottom=bottom,
                color=TOOL_COLORS[t],
                edgecolor="white",
                linewidth=0.7,
                label=TOOL_LABELS[t],
            )
            bottom += vals
        for i_b, (c, tot) in enumerate(zip(kept, bottom, strict=True)):
            ax0.text(
                i_b,
                tot + 0.8,
                f"{int(tot)} ({100 * tot / 80:.0f}%)\n{c['n_unique_seeds']} seeds",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        ax0.set_xticks(cx)
        ax0.set_xticklabels(
            [
                f"M{i}\n({recs[c['medoid_idx']]['tool'].replace('boltz2_', 'b2_')})"
                for i, c in enumerate(kept)
            ],
            fontsize=8.2,
        )
        ax0.set_ylabel("# Models in Kept Basin (out of 80)")
        ax0.set_ylim(0, max(bottom) * 1.28 + 3)
        ax0.set_title(
            f"{tid}: Kept P4–P8 Heavy Basins (Hierarchical {sm['param_label']})\n"
            f"Retained {sm['kept_models_n']}/80 | Filtered {sm['dropped_models_n']} noise"
        )
        ax0.grid(axis="y", alpha=0.25)
        ax0.legend(fontsize=7.4, loc="upper right")

        # Col 1: Pairwise P4-P8 Heavy-Atom RMSD heatmap across kept medoids
        ax1 = axes[row_i, 1]
        d_h = b["heavy_p4_8"][np.ix_(med_idxs, med_idxs)]
        d_ca = b["ca"][np.ix_(med_idxs, med_idxs)]
        vmax = max(2.0, float(d_h.max()))
        im = ax1.imshow(d_h, cmap="YlOrRd", vmin=0.0, vmax=vmax)
        for ri in range(len(med_idxs)):
            for ci in range(len(med_idxs)):
                vh = d_h[ri, ci]
                vc = d_ca[ri, ci]
                txt = "0.00" if ri == ci else f"{vh:.2f}Å\n(Cα:{vc:.2f})"
                ax1.text(
                    ci,
                    ri,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color="white" if vh > 0.55 * vmax else "#111827",
                    fontweight="bold" if ri != ci else "normal",
                )
        mlbls = [f"M{i} ({kept[i]['size']})" for i in range(len(kept))]
        ax1.set_xticks(np.arange(len(mlbls)))
        ax1.set_xticklabels(mlbls, fontsize=8.5)
        ax1.set_yticks(np.arange(len(mlbls)))
        ax1.set_yticklabels(mlbls, fontsize=8.5)
        ax1.set_title(f"{tid}: Inter-Medoid P4–P8 Heavy (& Cα) RMSD", fontsize=10.5)
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="P4–P8 Heavy RMSD (Å)")

        # Col 2: Bulge elevation profiles (P4-P8) of every kept medoid (+ WT selectivity for AID)
        ax2 = axes[row_i, 2]
        px = np.arange(1, 10)
        for ki, c in enumerate(kept):
            mi = c["medoid_idx"]
            lbl = f"M{ki} ({c['size']}/80, {TOOL_LABELS[recs[mi]['tool']]})"
            if tid == "AID":
                lbl += f" | WT:{aid_nn_wt_sh[mi]:.2f}Å"
            ax2.plot(
                px,
                b["heights"][mi],
                color=CONFORMER_HEX[ki % len(CONFORMER_HEX)],
                marker=["o", "s", "^", "D", "v", "P"][ki % 6],
                lw=2.2,
                ms=6.2,
                label=lbl,
            )
        ax2.set_xticks(px)
        ax2.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(pep, 1)], fontsize=8.3)
        ax2.set_ylabel("Height Above Groove Floor Toward TCR (Å)")
        ax2.set_title(
            f"{tid}: Bulge Profiles of Kept Medoids"
            + (" (WT = min heavy dist)" if tid == "AID" else ""),
            fontsize=10.5,
        )
        ax2.grid(alpha=0.25)
        ax2.legend(fontsize=7.3, loc="lower center")

    fig.suptitle(
        "Figure 3. Filtered TCR-Facing Heavy-Atom (P4–P8) Conformers for YLS and AID: "
        "Support, Divergence, and Bulge Geometry",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(fig_dir / "fig03_selected_medoids_divergence_and_composition.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # PYMOL 3D ALIGNMENTS & CHIMERAX SCRIPTS FOR FILTERED P4-P8 MEDOIDS
    # =========================================================================
    for tid, pep in [("YLS", "YLSGLNYLV"), ("AID", "AIDAALTFV")]:
        b = bundles[tid]
        recs = b["recs"]
        sm = selected_results[(tid, "heavy_p4_8", "hierarchical_avg")]
        kept = sm["kept"]
        staged: list[tuple[str, str, str, list[float], Path]] = []
        for ki, c in enumerate(kept):
            mi = c["medoid_idx"]
            r = recs[mi]
            key = f"{tid}_M{ki}_{r['tool']}_{r['sample_id']}"
            out_p = chx_struct_dir / f"{key}.cif"
            _write_aligned_cif(b["models"][mi].path, b["ref_groove_ca"], b["models"][mi], out_p)
            extra = f", WT:{aid_nn_wt_sh[mi]:.2f}A" if tid == "AID" else ""
            lbl = f"M{ki} ({c['size']}/80, {r['tool'].replace('boltz2_', 'B2-')}{extra})"
            staged.append(
                (
                    key,
                    lbl,
                    CONFORMER_HEX[ki % len(CONFORMER_HEX)],
                    CONFORMER_RGB[ki % len(CONFORMER_RGB)],
                    out_p,
                )
            )

        def _make_scene(st_list: list[tuple[str, str, str, list[float], Path]]) -> Any:
            def _setup(cmd: Any, view_idx: int) -> None:
                cmd.load(str(st_list[0][4]), "ref_mhc")
                cmd.hide("everything", "all")
                cmd.show("cartoon", "ref_mhc and chain A+B")
                cmd.color("gray85", "ref_mhc and chain A")
                cmd.color("gray70", "ref_mhc and chain B")
                cmd.set("cartoon_transparency", 0.35 if view_idx < 2 else 0.0, "ref_mhc")
                cmd.select("pep_ref", "ref_mhc and chain C")
                for obj_k, _, _, rgb, cpath in st_list:
                    cmd.load(str(cpath), obj_k)
                    cmd.hide("everything", obj_k)
                    cmd.set_color(f"col_{obj_k}", rgb)
                    cmd.show("cartoon", f"{obj_k} and chain C")
                    cmd.show("sticks", f"{obj_k} and chain C")
                    cmd.color(f"col_{obj_k}", f"{obj_k} and chain C")
                    cmd.set("stick_radius", 0.16, obj_k)

            return _setup

        p_lbl = sm["param_label"].replace("Å", "A")
        _capture_3view_pymol(
            align_dir / f"align_{tid}_filtered_p48_conformers_3d.png",
            f"{tid} ({pep}) - Filtered P4-P8 Heavy Conformers "
            f"(Hierarchical {p_lbl}, min n={min_size})",
            [(lbl, _hex_to_rgb255(hx)) for _, lbl, hx, _, _ in staged],
            _make_scene(staged),
            align_dir,
        )

        # ChimeraX .cxc script
        cxc = [
            f"# UCSF ChimeraX: Filtered P4-P8 heavy-atom conformer medoids for {tid} ({pep})",
            "set bgColor white",
        ]
        for idx_m, (obj_k, _, hx, _, _) in enumerate(staged, 1):
            cxc.append(f"open aligned_structures/{obj_k}.cif")
            if idx_m == 1:
                cxc.extend(
                    [
                        "hide #1 atoms",
                        "show #1/A,B cartoons",
                        "color #1/A #d1d5db cartoons",
                        "color #1/B #9ca3af cartoons",
                        "transparency #1/A,B 35 cartoons",
                    ]
                )
            else:
                cxc.extend([f"hide #{idx_m} cartoons", f"hide #{idx_m} atoms"])
            cxc.extend(
                [
                    f"show #{idx_m}/C cartoons",
                    f"show #{idx_m}/C atoms",
                    f"style #{idx_m}/C stick",
                    f"color #{idx_m}/C {hx}",
                ]
            )
        cxc.extend(["view #1/C pad 0.25", "lighting soft"])
        (chx_dir / f"align_{tid}_filtered_conformers.cxc").write_text(
            "\n".join(cxc) + "\n", encoding="utf-8"
        )

    # Print clear summary tables to stdout
    print(
        "=== SUMMARY OF SELECTED FINE-RESOLUTION PARTITIONS (FILTERED min_size=5, min_seeds=2) ==="
    )
    summary_lines = []
    for tid, _, _ in target_specs:
        for sp_key, _, _, _ in spaces:
            for m_key in ("gromos", "pam", "hierarchical_avg"):
                sm = selected_results[(tid, sp_key, m_key)]
                summary_lines.append(
                    {
                        "target": tid,
                        "space": sp_key,
                        "method": m_key,
                        "setting": sm["param_label"],
                        "total_cl": sm["n_total_clusters"],
                        "kept_cl": sm["n_kept_clusters"],
                        "kept_n": f"{sm['kept_models_n']}/80",
                        "dropped_n": sm["dropped_models_n"],
                        "sil_kept": sm["silhouette_kept"],
                        "min_med_sep": sm["min_inter_medoid_A"],
                        "kept_sizes": [c["size"] for c in sm["kept"]],
                    }
                )
    print(pd.DataFrame(summary_lines).to_string(index=False))

    print("\n=== SURVIVING CONFORMER CATALOG (PAM & HIERARCHICAL) ===")
    sub_cat = df_cat[df_cat["method"].isin(["pam", "hierarchical_avg"])]
    cols_show = [
        "target_id",
        "space",
        "method",
        "setting",
        "conformer_id",
        "size",
        "n_unique_seeds",
        "votes_xray_md_prot_esm",
        "medoid_tool",
        "medoid_sample",
        "diameter_A",
        "min_dist_to_WT_ca_A",
        "min_dist_to_WT_shared_heavy_A",
    ]
    print(sub_cat[cols_show].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PAM vs Hierarchical pMHC clustering")
    parser.add_argument("--aid-run", default="20261214-pMHC-ensemble-run")
    parser.add_argument("--wt-run", default="20261214-pMHC-AID_WT-specificity")
    parser.add_argument("--out-dir", default="20261214-pMHC-clustering-comparison")
    parser.add_argument("--min-size", type=int, default=5)
    parser.add_argument("--min-seeds", type=int, default=2)
    args = parser.parse_args()
    run_comparison(
        args.aid_run,
        args.wt_run,
        args.out_dir,
        min_size=args.min_size,
        min_seeds=args.min_seeds,
    )


if __name__ == "__main__":
    main()
