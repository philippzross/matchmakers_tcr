"""Validate Hierarchical Average-Linkage + noise filtering on 2026 crystal controls (21EX, 27EV).

Applies the exact same fine-resolution Hierarchical Average-Linkage heavy-atom clustering
(P1-P9 and TCR-facing P4-P8) and noise filtering (`size >= 5`, `n_unique_seeds >= 2`) used
for YLS/AID/AID_WT to the two zero-leakage 2026 empirical crystal structures:
  - 21EX (VVPYEPPEV, 2.02 A, released 2026-09-09)
  - 27EV (GLDNHTILL, 1.86 A, released 2026-11-11, crystallographic P5-His altlocs A/B)

Evaluates:
  1. Accuracy of every surviving medoid (M0, M1, ...) vs the empirical crystal structure
     (P1-P9 CA, P4-P8 CA, P1-P9 heavy, P4-P8 heavy; Altloc A, Altloc B, and bestAB for 27EV).
  2. Head-to-head comparison against old GROMOS CA 0.75 A medoids, GROMOS Heavy 1.00 A
     medoids, and per-tool top-1 confidence selections.
  3. Direct empirical validation of small-cluster/single-seed noise filtering: do filtered-out
     models actually have significantly worse crystal RMSD than kept models?
  4. 3D PyMOL alignments and UCSF ChimeraX `.cxc` scripts overlaying kept medoids on crystal.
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
from scipy.stats import mannwhitneyu
from sklearn.manifold import MDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_ensemble_run import (  # noqa: E402
    TOOL_LABELS,
    TOOL_MARKERS,
    TOOLS,
    PMHCModel,
    _capture_3view_pymol,
    _hex_to_rgb255,
    _write_aligned_cif,
    aligned_heavy_rmsd,
    ca_rmsd,
    extract_groove_aligned_peptide_heavy,
    gromos_cluster,
    load_structure,
)
from scripts.compare_clustering_methods import (  # noqa: E402
    CONFORMER_HEX,
    CONFORMER_RGB,
    _compute_distance_matrices,
    _select_fine_hier,
    hierarchical_clusters,
    summarize_partition,
)


def _load_control_ensemble(
    run_dir: Path, target_id: str, peptide_seq: str
) -> tuple[list[PMHCModel], list[dict[str, Any]], PMHCModel, PMHCModel | None]:
    raw_dir = run_dir / "raw"
    min_dir = run_dir / "minimized_dry"
    emp_path = run_dir / "empirical_pdbs" / f"{target_id}.cif"
    qc_path = run_dir / "metrics" / "stage2_implicit_qc.json"
    qc_rows = json.loads(qc_path.read_text(encoding="utf-8"))["rows"]
    qc_by_key = {(r["tool"], r["target_id"], r["sample_id"]): r for r in qc_rows}

    cryst_a = load_structure(
        emp_path, "crystal", target_id, peptide_seq, "empirical", f"{target_id}_A", altloc_pref="A"
    )
    cryst_b = (
        load_structure(
            emp_path,
            "crystal",
            target_id,
            peptide_seq,
            "empirical",
            f"{target_id}_B",
            altloc_pref="B",
        )
        if target_id == "27EV"
        else None
    )

    models: list[PMHCModel] = []
    recs: list[dict[str, Any]] = []
    for tool in TOOLS:
        meta = json.loads((raw_dir / tool / "metadata.json").read_text(encoding="utf-8"))
        for s in meta["targets"][target_id]["samples"]:
            sid = s["sample_id"]
            p = min_dir / tool / target_id / s["file"]
            models.append(load_structure(p, tool, target_id, peptide_seq, "minimized", sid))
            qc = qc_by_key.get((tool, target_id, sid), {})
            recs.append(
                {
                    "target_id": target_id,
                    "peptide": peptide_seq,
                    "tool": tool,
                    "sample_id": sid,
                    "seed": int(s["seed"]),
                    "sample_idx": int(s["sample_idx"]),
                    "seed_key": f"{tool}_s{s['seed']}",
                    "ranking_score": float(s.get("ranking_score") or 0.0),
                    "peptide_plddt": float(s.get("peptide_plddt") or 0.0),
                    "clashes_post_2p0": int(qc.get("clashes_post_2p0", 0)),
                    "energy_final_kj": float(qc.get("energy_final_kj") or -65000.0),
                }
            )
    return models, recs, cryst_a, cryst_b


def _eval_model_vs_crystal(
    ca_al: np.ndarray,
    h_dict: dict[tuple[int, str], np.ndarray],
    cryst_ca_a: np.ndarray,
    cryst_h_a: dict[tuple[int, str], np.ndarray],
    cryst_h_b: dict[tuple[int, str], np.ndarray] | None = None,
) -> dict[str, Any]:
    pep_ca, per_pos_ca = ca_rmsd(ca_al, cryst_ca_a)
    bulge_ca, _ = ca_rmsd(ca_al[3:8], cryst_ca_a[3:8])

    h_p19_a = aligned_heavy_rmsd(h_dict, cryst_h_a)
    h_p48_a = aligned_heavy_rmsd(
        {k: v for k, v in h_dict.items() if 4 <= k[0] <= 8},
        {k: v for k, v in cryst_h_a.items() if 4 <= k[0] <= 8},
    )

    if cryst_h_b is not None:
        h_p19_b = aligned_heavy_rmsd(h_dict, cryst_h_b)
        h_p48_b = aligned_heavy_rmsd(
            {k: v for k, v in h_dict.items() if 4 <= k[0] <= 8},
            {k: v for k, v in cryst_h_b.items() if 4 <= k[0] <= 8},
        )
        h_p19_best = min(h_p19_a, h_p19_b)
        h_p48_best = min(h_p48_a, h_p48_b)
        altloc_pref = "A" if h_p19_a <= h_p19_b else "B"
        best_ref_h = cryst_h_a if altloc_pref == "A" else cryst_h_b
    else:
        h_p19_b = None
        h_p48_b = None
        h_p19_best = h_p19_a
        h_p48_best = h_p48_a
        altloc_pref = "A"
        best_ref_h = cryst_h_a

    per_pos_h = []
    for pos in range(1, 10):
        k_pos = [k for k in sorted(set(h_dict) & set(best_ref_h)) if k[0] == pos]
        d_pos = float(np.sqrt(np.mean([np.sum((h_dict[k] - best_ref_h[k]) ** 2) for k in k_pos])))
        per_pos_h.append(round(d_pos, 3))

    return {
        "pep_ca_A": round(float(pep_ca), 4),
        "bulge_ca_A": round(float(bulge_ca), 4),
        "heavy_p1_9_A": round(float(h_p19_a), 4),
        "heavy_p1_9_B": round(float(h_p19_b), 4) if h_p19_b is not None else None,
        "heavy_p1_9_bestAB": round(float(h_p19_best), 4),
        "heavy_p4_8_A": round(float(h_p48_a), 4),
        "heavy_p4_8_B": round(float(h_p48_b), 4) if h_p48_b is not None else None,
        "heavy_p4_8_bestAB": round(float(h_p48_best), 4),
        "altloc_pref": altloc_pref,
        "per_pos_ca": [round(float(x), 3) for x in per_pos_ca],
        "per_pos_heavy": per_pos_h,
    }


def _mds_with_crystals(
    dmat_80: np.ndarray,
    h_dicts_80: list[dict[tuple[int, str], np.ndarray]],
    cryst_h_list: list[dict[tuple[int, str], np.ndarray]],
    pos_range: tuple[int, int],
) -> np.ndarray:
    n_m = len(h_dicts_80)
    n_c = len(cryst_h_list)
    ext = np.zeros((n_m + n_c, n_m + n_c), dtype=np.float64)
    ext[:n_m, :n_m] = dmat_80
    lo, hi = pos_range

    def filt(d: dict[tuple[int, str], np.ndarray]) -> dict[tuple[int, str], np.ndarray]:
        return {k: v for k, v in d.items() if lo <= k[0] <= hi}

    cf_list = [filt(cd) for cd in cryst_h_list]
    mf_list = [filt(md) for md in h_dicts_80]
    for ci in range(n_c):
        for mi in range(n_m):
            d = aligned_heavy_rmsd(mf_list[mi], cf_list[ci])
            ext[mi, n_m + ci] = ext[n_m + ci, mi] = d
        for cj in range(ci + 1, n_c):
            d = aligned_heavy_rmsd(cf_list[ci], cf_list[cj])
            ext[n_m + ci, n_m + cj] = ext[n_m + cj, n_m + ci] = d
    return MDS(
        n_components=2,
        metric="precomputed",
        init="classical_mds",
        n_init=1,
        random_state=42,
        normalized_stress="auto",
    ).fit_transform(ext)


def run_control_validation(
    run_name: str,
    out_dir_name: str,
    *,
    min_size: int = 5,
    min_seeds: int = 2,
) -> None:
    run_dir = Path("results") / run_name
    out_dir = Path("results") / out_dir_name / "controls_validation"
    fig_dir = out_dir / "figures"
    metrics_dir = out_dir / "metrics"
    align_dir = out_dir / "alignments_png"
    chx_dir = out_dir / "chimerax"
    chx_struct_dir = chx_dir / "aligned_structures"
    for d in (fig_dir, metrics_dir, align_dir, chx_dir, chx_struct_dir):
        d.mkdir(parents=True, exist_ok=True)

    control_specs = [
        ("21EX", "VVPYEPPEV", "2.02 Å, p53 WT"),
        ("27EV", "GLDNHTILL", "1.86 Å, BHA P5-His A/B"),
    ]
    spaces = [
        ("heavy_p1_9", "Full Peptide Heavy (P1–P9)", (1, 9), 0.80, [0.75, 0.90, 1.00, 1.15, 1.30]),
        ("heavy_p4_8", "TCR-Facing Heavy (P4–P8)", (4, 8), 0.82, [0.85, 1.00, 1.15, 1.30, 1.50]),
    ]

    sweep_rows: list[dict[str, Any]] = []
    medoid_rows: list[dict[str, Any]] = []
    noise_val_rows: list[dict[str, Any]] = []
    ctrl_bundles: dict[str, dict[str, Any]] = {}

    for tid, pep, desc in control_specs:
        models, recs, cryst_a, cryst_b = _load_control_ensemble(run_dir, tid, pep)
        ref_groove = cryst_a.heavy_ca
        dinfo = _compute_distance_matrices(models, ref_groove)

        # Align crystal A (and B for 27EV) onto the crystal groove frame
        _, _, cryst_ca_a, cryst_h_a = extract_groove_aligned_peptide_heavy(
            cryst_a, ref_groove, altloc_pref="A"
        )
        cryst_h_list = [cryst_h_a]
        cryst_h_b = None
        if cryst_b is not None:
            _, _, _, cryst_h_b = extract_groove_aligned_peptide_heavy(
                cryst_b, ref_groove, altloc_pref="B"
            )
            cryst_h_list.append(cryst_h_b)

        # Evaluate every single one of the 80 models vs empirical crystal
        evals = [
            _eval_model_vs_crystal(
                dinfo["ca_al"][i], dinfo["h_dicts"][i], cryst_ca_a, cryst_h_a, cryst_h_b
            )
            for i in range(len(models))
        ]
        for i, ev in enumerate(evals):
            recs[i].update(ev)

        # Baselines: Old GROMOS CA 0.75 A, Old GROMOS Heavy 1.00 A, Per-Tool Top-1 Conf, Best Oracle
        g_ca075 = gromos_cluster(dinfo["ca"], 0.75)
        g_h100 = gromos_cluster(dinfo["heavy_p1_9"], 1.00)
        old_c0_idx = g_ca075["clusters"][0]["medoid_idx"]
        old_h0_idx = g_h100["clusters"][0]["medoid_idx"]

        top1_idxs = []
        for t in TOOLS:
            t_idxs = [i for i, r in enumerate(recs) if r["tool"] == t]
            top1_idxs.append(max(t_idxs, key=lambda idx: recs[idx]["ranking_score"]))

        # Run Hierarchical Average-Linkage across both heavy-atom spaces
        sel_by_space: dict[str, dict[str, Any]] = {}
        mds_by_space: dict[str, np.ndarray] = {}

        for sp_key, _sp_lbl, pos_rng, min_sep_a, cuts in spaces:
            dmat = dinfo[sp_key]
            mds_by_space[sp_key] = _mds_with_crystals(dmat, dinfo["h_dicts"], cryst_h_list, pos_rng)

            sw: list[dict[str, Any]] = []
            for cut in cuts:
                lbls, meds = hierarchical_clusters(dmat, cut, linkage_method="average")
                sm = summarize_partition(
                    dmat, lbls, meds, recs, min_size=min_size, min_seeds=min_seeds
                )
                sm["param"] = cut
                sm["param_label"] = f"d={cut:.2f}Å"
                sw.append(sm)

                kept_idxs = [i for c in sm["kept"] for i in c["members"]]
                drop_idxs = [i for c in sm["dropped"] for i in c["members"]]
                kept_med_p48 = [recs[c["medoid_idx"]]["heavy_p4_8_bestAB"] for c in sm["kept"]]
                kept_med_ca = [recs[c["medoid_idx"]]["pep_ca_A"] for c in sm["kept"]]
                sweep_rows.append(
                    {
                        "control": tid,
                        "space": sp_key,
                        "cutoff_A": cut,
                        "n_total_cl": sm["n_total_clusters"],
                        "n_kept_cl": sm["n_kept_clusters"],
                        "kept_n": sm["kept_models_n"],
                        "dropped_n": sm["dropped_models_n"],
                        "sil_kept": sm["silhouette_kept"],
                        "min_inter_med_A": sm["min_inter_medoid_A"],
                        "kept_sizes": json.dumps([c["size"] for c in sm["kept"]]),
                        "M0_pep_ca_A": round(kept_med_ca[0], 3) if kept_med_ca else None,
                        "best_kept_med_ca_A": round(min(kept_med_ca), 3) if kept_med_ca else None,
                        "M0_heavy_p48_A": round(kept_med_p48[0], 3) if kept_med_p48 else None,
                        "best_kept_med_p48_A": round(min(kept_med_p48), 3)
                        if kept_med_p48
                        else None,
                        "mean_kept_p48_A": (
                            round(
                                float(np.mean([recs[i]["heavy_p4_8_bestAB"] for i in kept_idxs])), 3
                            )
                            if kept_idxs
                            else None
                        ),
                        "mean_dropped_p48_A": (
                            round(
                                float(np.mean([recs[i]["heavy_p4_8_bestAB"] for i in drop_idxs])), 3
                            )
                            if drop_idxs
                            else None
                        ),
                    }
                )

            # Lean toward finer unique states (allow higher noise drop on broad ensembles)
            fine_cands = [
                s
                for s in sw
                if s["n_kept_clusters"] >= 2
                and s["min_inter_medoid_A"] >= min_sep_a
                and s["silhouette_kept"] >= 0.38
                and s["kept_models_pct"] >= 60.0
            ]
            if fine_cands:
                sel = max(
                    fine_cands,
                    key=lambda s: (
                        s["n_kept_clusters"],
                        s["silhouette_kept"],
                        s["kept_models_pct"],
                    ),
                )
            else:
                sel = _select_fine_hier(sw, min_sep_A=min_sep_a)
            sel_by_space[sp_key] = sel

            # Record detailed kept medoids vs crystal
            for ki, c in enumerate(sel["kept"]):
                mi = c["medoid_idx"]
                r = recs[mi]
                tv = c["tool_votes"]
                medoid_rows.append(
                    {
                        "control": tid,
                        "space": sp_key,
                        "selection": f"Hier({sel['param_label']})_M{ki}",
                        "size": c["size"],
                        "pct": c["pct"],
                        "n_seeds": c["n_unique_seeds"],
                        "votes_xray_md_prot_esm": (
                            f"{tv['boltz2_xray']}/{tv['boltz2_md']}/"
                            f"{tv['protenix']}/{tv['esmfold2']}"
                        ),
                        "tool": r["tool"],
                        "sample_id": r["sample_id"],
                        "pep_ca_A": r["pep_ca_A"],
                        "bulge_ca_A": r["bulge_ca_A"],
                        "heavy_p1_9_A": r["heavy_p1_9_A"],
                        "heavy_p1_9_B": r["heavy_p1_9_B"],
                        "heavy_p1_9_bestAB": r["heavy_p1_9_bestAB"],
                        "heavy_p4_8_bestAB": r["heavy_p4_8_bestAB"],
                        "altloc_pref": r["altloc_pref"],
                        "quarantine_flag": r["clashes_post_2p0"] > 0
                        or r["energy_final_kj"] < -80000,
                    }
                )

            # Evaluate Kept vs Dropped Noise accuracy empirically!
            kept_idxs = [i for c in sel["kept"] for i in c["members"]]
            drop_idxs = [i for c in sel["dropped"] for i in c["members"]]
            k_ca = [recs[i]["pep_ca_A"] for i in kept_idxs]
            d_ca = [recs[i]["pep_ca_A"] for i in drop_idxs]
            k_p48 = [recs[i]["heavy_p4_8_bestAB"] for i in kept_idxs]
            d_p48 = [recs[i]["heavy_p4_8_bestAB"] for i in drop_idxs]
            k_p19 = [recs[i]["heavy_p1_9_bestAB"] for i in kept_idxs]
            d_p19 = [recs[i]["heavy_p1_9_bestAB"] for i in drop_idxs]
            p_p48 = (
                float(mannwhitneyu(d_p48, k_p48, alternative="greater").pvalue)
                if len(d_p48) >= 2 and len(k_p48) >= 2
                else None
            )
            p_ca = (
                float(mannwhitneyu(d_ca, k_ca, alternative="greater").pvalue)
                if len(d_ca) >= 2 and len(k_ca) >= 2
                else None
            )
            noise_val_rows.append(
                {
                    "control": tid,
                    "space": sp_key,
                    "setting": sel["param_label"],
                    "kept_n": len(kept_idxs),
                    "dropped_n": len(drop_idxs),
                    "kept_med_ca_A": round(float(np.median(k_ca)), 3),
                    "dropped_med_ca_A": round(float(np.median(d_ca)), 3) if d_ca else None,
                    "kept_mean_ca_A": round(float(np.mean(k_ca)), 3),
                    "dropped_mean_ca_A": round(float(np.mean(d_ca)), 3) if d_ca else None,
                    "mwu_p_ca": round(p_ca, 5) if p_ca is not None else None,
                    "kept_med_p48_A": round(float(np.median(k_p48)), 3),
                    "dropped_med_p48_A": round(float(np.median(d_p48)), 3) if d_p48 else None,
                    "kept_mean_p48_A": round(float(np.mean(k_p48)), 3),
                    "dropped_mean_p48_A": round(float(np.mean(d_p48)), 3) if d_p48 else None,
                    "mwu_p_p48": round(p_p48, 5) if p_p48 is not None else None,
                    "kept_mean_p19_A": round(float(np.mean(k_p19)), 3),
                    "dropped_mean_p19_A": round(float(np.mean(d_p19)), 3) if d_p19 else None,
                    "quarantined_in_dropped": sum(
                        1
                        for i in drop_idxs
                        if recs[i]["clashes_post_2p0"] > 0 or recs[i]["energy_final_kj"] < -80000
                    ),
                }
            )

        # Also log Old GROMOS C0, Old GROMOS H0, Per-Tool Top-1 Conf, and Ensemble Oracle
        for label_b, idx_b, sz_b in [
            ("Baseline_GROMOS_CA075_C0", old_c0_idx, g_ca075["clusters"][0]["size"]),
            ("Baseline_GROMOS_H100_H0", old_h0_idx, g_h100["clusters"][0]["size"]),
            ("Ensemble_Oracle_CA", int(np.argmin([r["pep_ca_A"] for r in recs])), 1),
            ("Ensemble_Oracle_HeavyP48", int(np.argmin([r["heavy_p4_8_bestAB"] for r in recs])), 1),
        ]:
            r = recs[idx_b]
            medoid_rows.append(
                {
                    "control": tid,
                    "space": "baseline",
                    "selection": label_b,
                    "size": sz_b,
                    "pct": round(100.0 * sz_b / 80.0, 1),
                    "n_seeds": None,
                    "votes_xray_md_prot_esm": "-",
                    "tool": r["tool"],
                    "sample_id": r["sample_id"],
                    "pep_ca_A": r["pep_ca_A"],
                    "bulge_ca_A": r["bulge_ca_A"],
                    "heavy_p1_9_A": r["heavy_p1_9_A"],
                    "heavy_p1_9_B": r["heavy_p1_9_B"],
                    "heavy_p1_9_bestAB": r["heavy_p1_9_bestAB"],
                    "heavy_p4_8_bestAB": r["heavy_p4_8_bestAB"],
                    "altloc_pref": r["altloc_pref"],
                    "quarantine_flag": r["clashes_post_2p0"] > 0 or r["energy_final_kj"] < -80000,
                }
            )

        ctrl_bundles[tid] = {
            "peptide": pep,
            "desc": desc,
            "models": models,
            "recs": recs,
            "cryst_a": cryst_a,
            "cryst_b": cryst_b,
            "ref_groove": ref_groove,
            "sel_by_space": sel_by_space,
            "mds_by_space": mds_by_space,
            "old_c0_idx": old_c0_idx,
            "old_h0_idx": old_h0_idx,
            "top1_idxs": top1_idxs,
        }

    df_sweep = pd.DataFrame(sweep_rows)
    df_med = pd.DataFrame(medoid_rows)
    df_noise = pd.DataFrame(noise_val_rows)
    df_sweep.to_csv(metrics_dir / "controls_hierarchical_sweep.csv", index=False)
    df_med.to_csv(metrics_dir / "controls_medoids_vs_crystal.csv", index=False)
    df_noise.to_csv(metrics_dir / "controls_kept_vs_dropped_rmsd.csv", index=False)

    # =========================================================================
    # FIGURE C1: 2x2 MDS GRID OF HIERARCHICAL CLUSTERS vs EMPIRICAL CRYSTALS
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.2), dpi=300)
    for row_i, (tid, pep, _desc) in enumerate(control_specs):
        b = ctrl_bundles[tid]
        recs = b["recs"]
        for col_i, (sp_key, sp_title) in enumerate(
            [
                ("heavy_p1_9", "Full Peptide Heavy (P1–P9)"),
                ("heavy_p4_8", "TCR-Facing Heavy (P4–P8)"),
            ]
        ):
            ax = axes[row_i, col_i]
            xy = b["mds_by_space"][sp_key]
            sm = b["sel_by_space"][sp_key]

            drop_idxs = [i for c in sm["dropped"] for i in c["members"]]
            if drop_idxs:
                ax.scatter(
                    xy[drop_idxs, 0],
                    xy[drop_idxs, 1],
                    color="#9CA3AF",
                    marker="x",
                    s=50,
                    linewidths=1.5,
                    alpha=0.9,
                    label=f"Filtered noise (n={len(drop_idxs)})",
                    zorder=2,
                )

            for ki, c in enumerate(sm["kept"]):
                col = CONFORMER_HEX[ki % len(CONFORMER_HEX)]
                for t in TOOLS:
                    mt = [i for i in c["members"] if recs[i]["tool"] == t]
                    if mt:
                        ax.scatter(
                            xy[mt, 0],
                            xy[mt, 1],
                            color=col,
                            marker=TOOL_MARKERS[t],
                            s=54,
                            alpha=0.86,
                            edgecolors="white",
                            linewidths=0.5,
                            zorder=4,
                        )
                mi = c["medoid_idx"]
                r = recs[mi]
                ax.scatter(
                    [xy[mi, 0]],
                    [xy[mi, 1]],
                    marker="*",
                    s=280,
                    color="#FACC15",
                    edgecolors="#111827",
                    linewidths=1.1,
                    zorder=8,
                )
                offsets = [(8, 10), (8, -28), (-105, 12), (-105, -28), (10, 26)]
                ox, oy = offsets[ki % len(offsets)]
                ann_txt = (
                    f"M{ki} ({c['size']})\n"
                    f"Cα:{r['pep_ca_A']:.2f}Å H48:{r['heavy_p4_8_bestAB']:.2f}Å"
                )
                ax.annotate(
                    ann_txt,
                    (xy[mi, 0], xy[mi, 1]),
                    xytext=(ox, oy),
                    textcoords="offset points",
                    fontsize=7.5,
                    fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.8},
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "fc": "white",
                        "ec": col,
                        "lw": 1.2,
                        "alpha": 0.92,
                    },
                    zorder=9,
                )

            # Plot empirical crystal(s) right on the MDS!
            ax.scatter(
                [xy[80, 0]],
                [xy[80, 1]],
                marker="*",
                s=340,
                color="#111827",
                edgecolors="white",
                linewidths=1.0,
                zorder=10,
                label="Crystal (Altloc A)" if tid == "27EV" else f"{tid} Crystal",
            )
            ax.annotate(
                "Crystal A" if tid == "27EV" else "Crystal",
                (xy[80, 0], xy[80, 1]),
                xytext=(-52, -16),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color="#111827",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "fc": "#F3F4F6",
                    "ec": "#111827",
                    "alpha": 0.92,
                },
                zorder=11,
            )
            if tid == "27EV":
                ax.scatter(
                    [xy[81, 0]],
                    [xy[81, 1]],
                    marker="P",
                    s=200,
                    color="#4B5563",
                    edgecolors="white",
                    linewidths=1.0,
                    zorder=10,
                    label="Crystal Altloc B (53%)",
                )
                ax.annotate(
                    "Crystal B",
                    (xy[81, 0], xy[81, 1]),
                    xytext=(7, -4),
                    textcoords="offset points",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#374151",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "fc": "#F3F4F6",
                        "ec": "#4B5563",
                        "alpha": 0.92,
                    },
                    zorder=11,
                )

            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            ax.set_xlim(x0 - 0.08 * (x1 - x0), x1 + 0.22 * (x1 - x0))
            ax.set_ylim(y0 - 0.10 * (y1 - y0), y1 + 0.15 * (y1 - y0))
            ax.set_title(
                f"{tid} ({pep}): {sp_title} — Hierarchical ({sm['param_label']})\n"
                f"Kept={sm['n_kept_clusters']} ({sm['kept_models_n']}/80), "
                f"Drop={sm['dropped_models_n']} noise, Sil={sm['silhouette_kept']:.2f}",
                fontsize=9.8,
            )
            ax.set_xlabel("MDS Coordinate 1 (Å)")
            ax.set_ylabel("MDS Coordinate 2 (Å)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.6, loc="lower right", framealpha=0.9)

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
    ]
    fig.legend(
        handles=shape_handles,
        loc="lower center",
        ncol=4,
        fontsize=8.8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.suptitle(
        "Control Validation Figure 1. Hierarchical Heavy-Atom Clusters & Filtered Noise vs. "
        "Empirical 2026 Crystals (21EX, 27EV)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 0.965])
    fig.savefig(fig_dir / "figC1_controls_hierarchical_mds_vs_crystal.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE C2: MEDOID ACCURACY COMPARISON, NOISE-FILTER PROOF & PER-RESIDUE ERROR
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.0), dpi=300)
    for row_i, (tid, pep, _desc) in enumerate(control_specs):
        b = ctrl_bundles[tid]
        recs = b["recs"]
        sm = b["sel_by_space"]["heavy_p4_8"]
        kept_med_idxs = [c["medoid_idx"] for c in sm["kept"]]
        best_hier_idx = min(kept_med_idxs, key=lambda idx: recs[idx]["heavy_p4_8_bestAB"])
        m0_idx = kept_med_idxs[0]
        old_c0 = b["old_c0_idx"]
        top1_ca = float(np.mean([recs[i]["pep_ca_A"] for i in b["top1_idxs"]]))
        top1_h48 = float(np.mean([recs[i]["heavy_p4_8_bestAB"] for i in b["top1_idxs"]]))
        top1_h19 = float(np.mean([recs[i]["heavy_p1_9_bestAB"] for i in b["top1_idxs"]]))

        # Col 0: Selection Strategy Comparison vs Crystal
        ax0 = axes[row_i, 0]
        cats = [
            f"New Hier M0\n({sm['kept'][0]['size']}/80)",
            f"Best of Kept\nHier ({len(kept_med_idxs)} states)",
            "Old GROMOS\nCα C0",
            "Mean Top-1\nConf (4 tools)",
        ]
        vals_ca = [
            recs[m0_idx]["pep_ca_A"],
            recs[best_hier_idx]["pep_ca_A"],
            recs[old_c0]["pep_ca_A"],
            top1_ca,
        ]
        vals_h48 = [
            recs[m0_idx]["heavy_p4_8_bestAB"],
            recs[best_hier_idx]["heavy_p4_8_bestAB"],
            recs[old_c0]["heavy_p4_8_bestAB"],
            top1_h48,
        ]
        vals_h19 = [
            recs[m0_idx]["heavy_p1_9_bestAB"],
            recs[best_hier_idx]["heavy_p1_9_bestAB"],
            recs[old_c0]["heavy_p1_9_bestAB"],
            top1_h19,
        ]
        cx = np.arange(len(cats))
        bw = 0.25
        b1 = ax0.bar(cx - bw, vals_ca, width=bw, color="#0072B2", label="Peptide Cα RMSD")
        b2 = ax0.bar(cx, vals_h48, width=bw, color="#D55E00", label="TCR Bulge P4–P8 Heavy")
        b3 = ax0.bar(cx + bw, vals_h19, width=bw, color="#16A34A", label="Full P1–P9 Heavy")
        for bars in (b1, b2, b3):
            for bar in bars:
                ax0.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.04,
                    f"{bar.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                )
        ax0.set_xticks(cx)
        ax0.set_xticklabels(cats, fontsize=8.0)
        ax0.set_ylabel("RMSD to Empirical Crystal (Å)")
        ax0.set_title(f"{tid}: New Hierarchical Medoids vs. Old Baselines")
        ax0.set_ylim(0, max(vals_h48 + vals_h19) * 1.25)
        ax0.legend(fontsize=7.5, loc="upper left")
        ax0.grid(axis="y", alpha=0.25)

        # Col 1: Kept vs Dropped Noise Models (Empirical Crystal RMSD Validation!)
        ax1 = axes[row_i, 1]
        kept_idxs = [i for c in sm["kept"] for i in c["members"]]
        drop_idxs = [i for c in sm["dropped"] for i in c["members"]]
        k_p48 = np.array([recs[i]["heavy_p4_8_bestAB"] for i in kept_idxs], dtype=float)
        d_p48 = np.array([recs[i]["heavy_p4_8_bestAB"] for i in drop_idxs], dtype=float)
        k_ca = np.array([recs[i]["pep_ca_A"] for i in kept_idxs], dtype=float)
        d_ca = np.array([recs[i]["pep_ca_A"] for i in drop_idxs], dtype=float)

        rng = np.random.default_rng(42)
        groups = [
            (0, k_p48, "#0072B2", f"Kept P4–P8\n(n={len(k_p48)})"),
            (1, d_p48, "#DC2626", f"Dropped P4–P8\n(n={len(d_p48)})"),
            (2.4, k_ca, "#16A34A", f"Kept Cα\n(n={len(k_ca)})"),
            (3.4, d_ca, "#991B1B", f"Dropped Cα\n(n={len(d_ca)})"),
        ]
        for xpos, arr, col, _ in groups:
            if len(arr) == 0:
                continue
            bp = ax1.boxplot(
                [arr],
                positions=[xpos],
                widths=0.52,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#111827", "lw": 2.0},
            )
            bp["boxes"][0].set_facecolor(col)
            bp["boxes"][0].set_alpha(0.35)
            jitter = rng.uniform(-0.14, 0.14, size=len(arr))
            ax1.scatter(xpos + jitter, arr, color=col, s=26, alpha=0.82, edgecolors="white", lw=0.4)
            ax1.text(
                xpos,
                float(arr.max()) + 0.08,
                f"med={np.median(arr):.2f}Å",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color=col,
            )
        p_txt = ""
        if len(d_p48) >= 2:
            pv = float(mannwhitneyu(d_p48, k_p48, alternative="greater").pvalue)
            p_txt = f" (MWU p={pv:.2e})" if pv < 0.01 else f" (MWU p={pv:.3f})"
        ax1.set_xticks([g[0] for g in groups])
        ax1.set_xticklabels([g[3] for g in groups], fontsize=8.0)
        ax1.set_ylabel("True RMSD to Empirical Crystal (Å)")
        ax1.set_title(
            f"{tid}: Do Filtered-Out Noise Models Have Higher Error?{p_txt}", fontsize=9.8
        )
        ax1.set_ylim(0, max(float(k_p48.max()), float(d_p48.max()) if len(d_p48) else 1.0) * 1.20)
        ax1.grid(axis="y", alpha=0.25)

        # Col 2: Per-Residue Heavy-Atom Error (P1-P9) of Every Kept Medoid vs Crystal
        ax2 = axes[row_i, 2]
        px = np.arange(1, 10)
        for ki, c in enumerate(sm["kept"]):
            mi = c["medoid_idx"]
            r = recs[mi]
            ax2.plot(
                px,
                r["per_pos_heavy"],
                color=CONFORMER_HEX[ki % len(CONFORMER_HEX)],
                marker=["o", "s", "^", "D"][ki % 4],
                lw=2.2,
                ms=6.0,
                label=(
                    f"M{ki} ({c['size']}/80, {r['tool'].replace('boltz2_', 'B2-')}, "
                    f"H48={r['heavy_p4_8_bestAB']:.2f}Å)"
                ),
            )
        ax2.plot(
            px,
            recs[old_c0]["per_pos_heavy"],
            color="#111827",
            ls="--",
            lw=1.6,
            marker="x",
            ms=5.5,
            label=f"Old GROMOS C0 (H48={recs[old_c0]['heavy_p4_8_bestAB']:.2f}Å)",
        )
        ax2.axvspan(3.55, 8.45, color="#FEF3C7", alpha=0.45, zorder=0)
        ax2.set_xticks(px)
        ax2.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(pep, 1)], fontsize=8.3)
        ax2.set_ylabel("Per-Residue Heavy-Atom RMSD vs. Crystal (Å)")
        ax2.set_title(f"{tid}: Per-Residue Heavy Error (P4–P8 Shaded)", fontsize=10.5)
        ax2.legend(fontsize=7.3, loc="upper left")
        ax2.grid(alpha=0.25)

    fig.suptitle(
        "Control Validation Figure 2. Empirical Accuracy of Hierarchical Medoids & Proof of "
        "Small-Cluster Noise Filtering (21EX, 27EV)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "figC2_controls_medoid_accuracy_and_noise_filter_validation.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # PYMOL 3D ALIGNMENTS & CHIMERAX SCRIPTS (KEPT MEDOIDS vs EMPIRICAL CRYSTAL)
    # =========================================================================
    for tid, pep, _ in control_specs:
        b = ctrl_bundles[tid]
        recs = b["recs"]
        sm = b["sel_by_space"]["heavy_p4_8"]
        cryst_dst = chx_struct_dir / f"{tid}_crystal.cif"
        _write_aligned_cif(b["cryst_a"].path, b["ref_groove"], b["cryst_a"], cryst_dst)

        staged: list[tuple[str, str, str, list[float], Path]] = []
        for ki, c in enumerate(sm["kept"]):
            mi = c["medoid_idx"]
            r = recs[mi]
            key = f"{tid}_HierM{ki}_{r['tool']}_{r['sample_id']}"
            out_p = chx_struct_dir / f"{key}.cif"
            _write_aligned_cif(b["models"][mi].path, b["ref_groove"], b["models"][mi], out_p)
            lbl = (
                f"M{ki} ({c['size']}/80, {r['tool'].replace('boltz2_', 'B2-')}, "
                f"CA={r['pep_ca_A']:.2f}A, H48={r['heavy_p4_8_bestAB']:.2f}A)"
            )
            staged.append(
                (
                    key,
                    lbl,
                    CONFORMER_HEX[ki % len(CONFORMER_HEX)],
                    CONFORMER_RGB[ki % len(CONFORMER_RGB)],
                    out_p,
                )
            )

        def _make_ctrl_scene(
            cryst_p: Path, st_list: list[tuple[str, str, str, list[float], Path]]
        ) -> Any:
            def _setup(cmd: Any, view_idx: int) -> None:
                cmd.load(str(cryst_p), "ref_mhc")
                cmd.hide("everything", "all")
                cmd.show("cartoon", "ref_mhc and chain A+B")
                cmd.color("gray85", "ref_mhc and chain A")
                cmd.color("gray70", "ref_mhc and chain B")
                cmd.set("cartoon_transparency", 0.35 if view_idx < 2 else 0.0, "ref_mhc")
                cmd.load(str(st_list[0][4]), "_anchor_ref")
                cmd.hide("everything", "_anchor_ref")
                cmd.select("pep_ref", "_anchor_ref and chain C")

                # Show empirical crystal peptide in crisp near-black sticks
                cmd.set_color("col_cryst", [0.10, 0.10, 0.10])
                # Identify exact crystal peptide chain via gemmi length==9
                import gemmi

                st_c = gemmi.read_structure(str(cryst_p))
                pep_ch = None
                for ch in st_c[0]:
                    poly = [r for r in ch.get_polymer() if r.find_atom("CA", "*") is not None]
                    if len(poly) == 9:
                        pep_ch = ch.name
                        break
                if pep_ch:
                    cmd.show("cartoon", f"ref_mhc and chain {pep_ch}")
                    cmd.show("sticks", f"ref_mhc and chain {pep_ch}")
                    cmd.color("col_cryst", f"ref_mhc and chain {pep_ch}")
                    cmd.set("stick_radius", 0.22, f"ref_mhc and chain {pep_ch}")

                for obj_k, _, _, rgb, cpath in st_list:
                    cmd.load(str(cpath), obj_k)
                    cmd.hide("everything", obj_k)
                    cmd.set_color(f"col_{obj_k}", rgb)
                    cmd.show("cartoon", f"{obj_k} and chain C")
                    cmd.show("sticks", f"{obj_k} and chain C")
                    cmd.color(f"col_{obj_k}", f"{obj_k} and chain C")
                    cmd.set("stick_radius", 0.14, obj_k)

            return _setup

        p_lbl = sm["param_label"].replace("Å", "A")
        swatches = [(f"{tid} Crystal", (25, 25, 25))] + [
            (lbl, _hex_to_rgb255(hx)) for _, lbl, hx, _, _ in staged
        ]
        _capture_3view_pymol(
            align_dir / f"align_{tid}_hier_medoids_vs_crystal_3d.png",
            f"{tid} ({pep}) - Filtered P4-P8 Hierarchical Medoids ({p_lbl}) vs Empirical Crystal",
            swatches,
            _make_ctrl_scene(cryst_dst, staged),
            align_dir,
        )

    # Console summary
    print("=== CONTROLS HIERARCHICAL SWEEP ===")
    print(df_sweep.to_string(index=False))
    print("\n=== KEPT MEDOIDS vs BASELINES AGAINST EMPIRICAL CRYSTALS ===")
    print(df_med.to_string(index=False))
    print("\n=== EMPIRICAL VALIDATION OF NOISE FILTERING (KEPT vs DROPPED) ===")
    print(df_noise.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate hierarchical clustering on 21EX & 27EV")
    parser.add_argument("--run-name", default="20261214-pMHC-ensemble-run")
    parser.add_argument("--out-dir", default="20261214-pMHC-clustering-comparison")
    parser.add_argument("--min-size", type=int, default=5)
    parser.add_argument("--min-seeds", type=int, default=2)
    args = parser.parse_args()
    run_control_validation(
        args.run_name, args.out_dir, min_size=args.min_size, min_seeds=args.min_seeds
    )


if __name__ == "__main__":
    main()
