#!/usr/bin/env python3
"""Pure-Python (stdlib-only) 4-engine Mol-1 verification analysis & audit report generator.

Joins all 100 Top-50 finalists (50 YLSGLNYLV + 50 AIDAALTFV) across:
  1. Boltz-2 X-ray (`boltz2_xray`)
  2. Boltz-2 MD (`boltz2_md`)
  3. Protenix-MSA (`protenix_msa`)
  4. Mol-1 (`mol1`, N_cycle=20, N_sample=5, flashpairformer + cuequivariance)

All metrics are strictly framed as computational proxies for predicted structure,
binding, target-over-WT selectivity, and agonist docking geometry — not empirical
binding affinity measurements.

Outputs (under experiments/tcr_design/20261223-mol1-verification/analysis/):
  - top50_four_engine_master.csv
  - four_engine_summary.json
  - mol1_rerank_preview.csv  (non-destructive audit preview; submission untouched)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_RANK_MAP = (
    REPO_ROOT / "experiments/tcr_design/20261223-mol1-verification/top50_rank_map.csv"
)
DEFAULT_SUBMISSION = REPO_ROOT / "submissions/pross-tfold.csv"
DEFAULT_MASTER_3ENG = (
    REPO_ROOT
    / "experiments/tcr_design/20261221-full-scale/analysis"
    / "final_400_master_metrics_with_protenix.csv"
)
DEFAULT_MOL1_EVAL = (
    REPO_ROOT
    / "experiments/tcr_design/20261223-mol1-verification/scope_d_wave/scored"
    / "evaluated_candidates.csv"
)
DEFAULT_MOL1_CONFS = (
    REPO_ROOT
    / "experiments/tcr_design/20261223-mol1-verification/scope_d_wave/scored"
    / "all_conformer_scores.csv"
)
DEFAULT_MOL1_PER_ENG = (
    REPO_ROOT
    / "experiments/tcr_design/20261223-mol1-verification/scope_d_wave/scored"
    / "per_engine_evaluated.json"
)
DEFAULT_MOL1_RESULTS = (
    REPO_ROOT / "experiments/tcr_design/20261223-mol1-verification/scope_d_wave/results/mol1"
)
DEFAULT_OUT_DIR = REPO_ROOT / "experiments/tcr_design/20261223-mol1-verification/analysis"


# ---------------------------------------------------------------------------
# Pure-stdlib statistics (exact quantile, tie-adjusted Spearman, two-sided p)
# ---------------------------------------------------------------------------


def quantile_linear(values: list[float], q: float) -> float | None:
    """Linear-interpolated quantile matching NumPy's default method."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return s[lo] + frac * (s[hi] - s[lo])


def summarize_numeric(values: list[float]) -> dict[str, float | int | None]:
    """Return n, median, q25, q75, iqr, mean, min, max for a numeric list."""
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return {
            "n": 0,
            "median": None,
            "q25": None,
            "q75": None,
            "mean": None,
            "min": None,
            "max": None,
        }
    return {
        "n": len(clean),
        "median": round(quantile_linear(clean, 0.5) or 0.0, 6),
        "q25": round(quantile_linear(clean, 0.25) or 0.0, 6),
        "q75": round(quantile_linear(clean, 0.75) or 0.0, 6),
        "mean": round(statistics.fmean(clean), 6),
        "min": round(min(clean), 6),
        "max": round(max(clean), 6),
    }


def average_ranks(values: list[float]) -> list[float]:
    """Assign 1-based ranks with average rank for ties."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta function (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def corr_p_value(r: float, n: int) -> float | None:
    """Two-sided p-value for correlation coefficient r with sample size n."""
    if n < 3:
        return None
    if abs(r) >= 1.0:
        return 0.0
    df = n - 2
    t_sq = (r * r * df) / (1.0 - r * r)
    x = df / (df + t_sq)
    return betainc(0.5 * df, 0.5, x)


def pearson_r(xs: list[float], ys: list[float]) -> tuple[float | None, float | None, int]:
    """Compute exact Pearson r and two-sided p-value on paired non-missing floats."""
    pairs = [
        (x, y)
        for x, y in zip(xs, ys, strict=True)
        if x is not None and y is not None and not math.isnan(x) and not math.isnan(y)
    ]
    n = len(pairs)
    if n < 3:
        return None, None, n
    mx = statistics.fmean(p[0] for p in pairs)
    my = statistics.fmean(p[1] for p in pairs)
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    if sxx == 0.0 or syy == 0.0:
        return None, None, n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    return r, corr_p_value(r, n), n


def spearman_rho(xs: list[float], ys: list[float]) -> tuple[float | None, float | None, int]:
    """Compute tie-adjusted Spearman rho and two-sided t-approximation p-value."""
    pairs = [
        (x, y)
        for x, y in zip(xs, ys, strict=True)
        if x is not None and y is not None and not math.isnan(x) and not math.isnan(y)
    ]
    n = len(pairs)
    if n < 3:
        return None, None, n
    rx = average_ranks([p[0] for p in pairs])
    ry = average_ranks([p[1] for p in pairs])
    return pearson_r(rx, ry)


def to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def to_bool(val: Any) -> bool | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def load_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv_dicts(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


# ---------------------------------------------------------------------------
# Gate helpers
# ---------------------------------------------------------------------------


def check_geom6(row: dict[str, Any], prefix: str = "mol1_") -> dict[str, bool | None]:
    pol = to_bool(row.get(f"{prefix}canonical_polarity"))
    cr = to_float(row.get(f"{prefix}crossing_angle_deg"))
    inc = to_float(row.get(f"{prefix}incident_angle_deg"))
    pf = to_float(row.get(f"{prefix}pep_contact_fraction"))
    cx = to_float(row.get(f"{prefix}tcr_com_x_A"))
    cz = to_float(row.get(f"{prefix}tcr_com_z_A"))
    g_pol = pol if pol is not None else None
    g_cr = (25.0 <= cr <= 85.0) if cr is not None else None
    g_inc = (inc <= 25.0) if inc is not None else None
    g_pf = (pf >= 0.25) if pf is not None else None
    g_cx = (cx >= -2.0) if cx is not None else None
    g_cz = (cz >= 15.0) if cz is not None else None
    all_vals = [g_pol, g_cr, g_inc, g_pf, g_cx, g_cz]
    g_all = all(v is True for v in all_vals) if all(v is not None for v in all_vals) else None
    return {
        "polarity": g_pol,
        "crossing": g_cr,
        "incident": g_inc,
        "pep_frac": g_pf,
        "com_x": g_cx,
        "com_z": g_cz,
        "geom6": g_all,
    }


def extract_pep_tcr_pair_iptm_from_summary(conf: dict[str, Any]) -> float | None:
    """Average chain_pair_iptm between peptide chain C (idx 2) and TCR chains D,E (idx 3,4)."""
    mat = conf.get("chain_pair_iptm")
    if not isinstance(mat, list) or len(mat) < 5:
        return None
    try:
        vals = [
            float(mat[2][3]),
            float(mat[3][2]),
            float(mat[2][4]),
            float(mat[4][2]),
        ]
        return statistics.fmean(vals)
    except (IndexError, TypeError, ValueError):
        return None


def audit_all_5_samples(results_dir: Path, candidate_ids: list[str]) -> dict[str, Any]:
    """Audit all 5 summary_confidence JSONs for every Target & WT job (200 * 5 = 1,000)."""
    per_cand: dict[str, dict[str, Any]] = {}
    total_jsons = 0
    total_clashes = 0
    tgt_ranges: list[float] = []
    wt_ranges: list[float] = []
    tgt_med_diffs: list[float] = []
    wt_med_diffs: list[float] = []
    missing_jobs = 0

    for cid in candidate_ids:
        entry: dict[str, Any] = {}
        for role in ("target", "wt"):
            jd = results_dir / f"{cid}__{role}__mol1"
            iptms: list[float] = []
            pair_iptms: list[float] = []
            ranking_scores: list[float] = []
            clashes = 0
            for k in range(5):
                p = jd / f"{cid}__{role}__mol1_summary_confidence_sample_{k}.json"
                if not p.is_file():
                    continue
                conf = json.loads(p.read_text(encoding="utf-8"))
                total_jsons += 1
                if conf.get("has_clash"):
                    clashes += 1
                    total_clashes += 1
                if conf.get("iptm") is not None:
                    iptms.append(float(conf["iptm"]))
                pi = extract_pep_tcr_pair_iptm_from_summary(conf)
                if pi is not None:
                    pair_iptms.append(pi)
                rs = conf.get("ranking_score")
                if rs is not None:
                    ranking_scores.append(float(rs))
            if len(iptms) == 0:
                missing_jobs += 1
            rng = (max(iptms) - min(iptms)) if len(iptms) >= 2 else 0.0
            med_iptm = statistics.median(iptms) if iptms else None
            s0_iptm = iptms[0] if iptms else None
            if role == "target":
                tgt_ranges.append(rng)
                if med_iptm is not None and s0_iptm is not None:
                    tgt_med_diffs.append(abs(s0_iptm - med_iptm))
            else:
                wt_ranges.append(rng)
                if med_iptm is not None and s0_iptm is not None:
                    wt_med_diffs.append(abs(s0_iptm - med_iptm))
            entry[f"{role}_n_samples"] = len(iptms)
            entry[f"{role}_iptm_med5"] = round(med_iptm, 6) if med_iptm is not None else None
            entry[f"{role}_iptm_s0"] = round(s0_iptm, 6) if s0_iptm is not None else None
            entry[f"{role}_iptm_range5"] = round(rng, 6)
            entry[f"{role}_pair_iptm_med5"] = (
                round(statistics.median(pair_iptms), 6) if pair_iptms else None
            )
            entry[f"{role}_ranking_med5"] = (
                round(statistics.median(ranking_scores), 6) if ranking_scores else None
            )
            entry[f"{role}_clashes"] = clashes
        t_m = entry["target_iptm_med5"]
        w_m = entry["wt_iptm_med5"]
        entry["delta_iptm_med5"] = (
            round(t_m - w_m, 4) if t_m is not None and w_m is not None else None
        )
        per_cand[cid] = entry

    return {
        "total_sample_jsons": total_jsons,
        "total_has_clash": total_clashes,
        "missing_jobs": missing_jobs,
        "target_iptm_range5": summarize_numeric(tgt_ranges),
        "wt_iptm_range5": summarize_numeric(wt_ranges),
        "target_abs_s0_minus_med5": summarize_numeric(tgt_med_diffs),
        "wt_abs_s0_minus_med5": summarize_numeric(wt_med_diffs),
        "per_candidate": per_cand,
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------


def build_joined_rows(
    rank_map_path: Path,
    submission_path: Path,
    master_3eng_path: Path,
    mol1_eval_path: Path,
    mol1_per_eng_path: Path,
    sample_audit: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rank_map = {r["candidate_id"]: r for r in load_csv_dicts(rank_map_path)}
    sub_by_key = {(r["Epitope"], int(r["Rank"])): r for r in load_csv_dicts(submission_path)}
    master_by_id = {r["candidate_id"]: r for r in load_csv_dicts(master_3eng_path)}
    mol1_by_id = {r["candidate_id"]: r for r in load_csv_dicts(mol1_eval_path)}

    per_eng_json = json.loads(mol1_per_eng_path.read_text(encoding="utf-8"))
    pe_rows = {r["candidate_id"]: r for r in per_eng_json.get("mol1", [])}

    assert len(rank_map) == 100, f"Expected 100 rank_map rows, got {len(rank_map)}"
    assert set(rank_map) == set(mol1_by_id), "rank_map and mol1_eval candidate sets differ!"
    assert set(rank_map).issubset(master_by_id), "Some rank_map IDs missing from master_3eng!"
    assert set(rank_map) == set(pe_rows), "per_engine_evaluated.json mol1 IDs differ!"

    joined: list[dict[str, Any]] = []
    sub_verified = 0
    for cid, rm in sorted(rank_map.items(), key=lambda kv: (kv[1]["Target"], int(kv[1]["Rank"]))):
        m = master_by_id[cid]
        e = mol1_by_id[cid]
        rank = int(rm["Rank"])
        epitope = rm["Epitope"]
        target = rm["Target"]
        assert rank == int(m["Rank"]), f"Rank mismatch for {cid}"
        sub = sub_by_key[(epitope, rank)]
        assert sub["Sample_id"] == rm["Sample_id"], f"Sample_id mismatch for {cid}"
        assert sub["CDR3_alpha"] == rm["CDR3_alpha"], f"CDR3_alpha mismatch for {cid}"
        assert sub["CDR3_beta"] == rm["CDR3_beta"], f"CDR3_beta mismatch for {cid}"
        sub_verified += 1

        row: dict[str, Any] = {
            "candidate_id": cid,
            "Sample_id": rm["Sample_id"],
            "target_id": target,
            "Epitope": epitope,
            "Rank": rank,
            "rank_stratum": "Top-10" if rank <= 10 else ("Top-11-25" if rank <= 25 else "R26-50"),
            "V_alpha": m["V_alpha"],
            "J_alpha": m["J_alpha"],
            "CDR3_alpha": m["CDR3_alpha"],
            "V_beta": m["V_beta"],
            "J_beta": m["J_beta"],
            "CDR3_beta": m["CDR3_beta"],
            "design_conformer_id": m["design_conformer_id"],
            "scaffold_id": m["scaffold_id"],
            "portfolio_tier": int(m["portfolio_tier"]),
            "integrated_score_boltz_only": to_float(m["integrated_score_boltz_only"]),
            "protenix_bonus": to_float(m["protenix_bonus"]),
            "integrated_score_with_protenix": to_float(m["integrated_score_with_protenix"]),
            # Boltz-2 X-ray
            "xray_tier": int(m["xray_tier"]),
            "xray_t0": int(m["xray_tier"]) == 0,
            "xray_iptm": to_float(m["xray_iptm"]),
            "xray_ipae": to_float(m["xray_ipae"]),
            "xray_dIPAE": to_float(m["xray_dIPAE"]),
            "xray_dIPTM": to_float(m["xray_dIPTM"]),
            "xray_crossing": to_float(m["xray_crossing"]),
            "xray_incident": to_float(m["xray_incident"]),
            "xray_pepf": to_float(m["xray_pepf"]),
            "xray_pep_contacts": to_float(m["xray_pep_contacts"]),
            "xray_p4_p8": to_float(m["xray_p4_p8"]),
            "xray_hMHC": to_float(m["xray_hMHC"]),
            "xray_R65": to_float(m["xray_R65"]),
            "xray_a1_frac": to_float(m["xray_a1_frac"]),
            "xray_comX": to_float(m["xray_comX"]),
            "xray_comZ": to_float(m["xray_comZ"]),
            "xray_hbonds": to_float(m["xray_hbonds"]),
            "xray_nearest_conf": m["xray_nearest_conf"],
            "xray_pep_rmsd": to_float(m["xray_pep_rmsd"]),
            # Boltz-2 MD
            "md_tier": int(m["md_tier"]),
            "md_t0": int(m["md_tier"]) == 0,
            "md_iptm": to_float(m["md_iptm"]),
            "md_ipae": to_float(m["md_ipae"]),
            "md_dIPAE": to_float(m["md_dIPAE"]),
            "md_dIPTM": to_float(m["md_dIPTM"]),
            "md_p4_p8": to_float(m["md_p4_p8"]),
            "md_hMHC": to_float(m["md_hMHC"]),
            "md_R65": to_float(m["md_R65"]),
            "md_comX": to_float(m["md_comX"]),
            "md_nearest_conf": m["md_nearest_conf"],
            "md_pep_rmsd": to_float(m["md_pep_rmsd"]),
            # Decoys & 7x templates
            "decoy_3rew_iptm": to_float(m["decoy_3rew_iptm"]),
            "decoy_7zuc_iptm": to_float(m["decoy_7zuc_iptm"]),
            "decoy_3rew_ipae": to_float(m["decoy_3rew_ipae"]),
            "decoy_7zuc_ipae": to_float(m["decoy_7zuc_ipae"]),
            "delta_decoy_ipae": to_float(m["delta_decoy_ipae"]),
            "delta_decoy_pair_iptm": to_float(m["delta_decoy_pair_iptm"]),
            "decoy_clean": (to_float(m["delta_decoy_ipae"]) or -999.0) > 0.0,
            "tmpl_min_mut_ipae": to_float(m["tmpl_min_mut_ipae"]),
            "tmpl_min_wt_ipae": to_float(m["tmpl_min_wt_ipae"]),
            "tmpl_delta_best_ipae": to_float(m["tmpl_delta_best_ipae"]),
            "tmpl_delta_best_iptm": to_float(m["tmpl_delta_best_iptm"]),
            "tmpl_clean": (
                m["tmpl_delta_best_ipae"] != ""
                and (to_float(m["tmpl_delta_best_ipae"]) or -999.0) > 0.0
            ),
            # Protenix-MSA
            "protenix_geom_pass": to_bool(m["protenix_geom_pass"]),
            "protenix_t0": to_bool(m["protenix_tier0"]),
            "triple_engine_t0": to_bool(m["triple_engine_t0"]),
            "quintuple_validated": to_bool(m["quintuple_validated"]),
            "protenix_iptm": to_float(m["protenix_iptm"]),
            "protenix_wt_iptm": to_float(m["protenix_wt_iptm"]),
            "protenix_ipae": to_float(m["protenix_ipae"]),
            "protenix_wt_ipae": to_float(m["protenix_wt_ipae"]),
            "protenix_dIPAE": to_float(m["protenix_dIPAE"]),
            "protenix_dIPTM": to_float(m["protenix_dIPTM"]),
            "protenix_crossing": to_float(m["protenix_crossing"]),
            "protenix_incident": to_float(m["protenix_incident"]),
            "protenix_pepf": to_float(m["protenix_pepf"]),
            "protenix_pep_contacts": to_float(m["protenix_pep_contacts"]),
            "protenix_p4_p8": to_float(m["protenix_p4_p8"]),
            "protenix_hMHC": to_float(m["protenix_hMHC"]),
            "protenix_R65": to_float(m["protenix_R65"]),
            "protenix_a1_frac": to_float(m["protenix_a1_frac"]),
            "protenix_comX": to_float(m["protenix_comX"]),
            "protenix_comZ": to_float(m["protenix_comZ"]),
            "protenix_hbonds": to_float(m["protenix_hbonds"]),
            "protenix_plddt": to_float(m["protenix_plddt"]),
            "protenix_nearest_conf": m["protenix_nearest_conf"],
            "protenix_pep_rmsd": to_float(m["protenix_pep_rmsd"]),
            # Mol-1 (canonical scored table)
            "mol1_n_diffusion_samples_scored": int(e["n_diffusion_samples"]),
            "mol1_target_iptm": to_float(e["target_iptm"]),
            "mol1_wt_iptm": to_float(e["wt_iptm"]),
            "mol1_delta_iptm": to_float(e["delta_iptm_target_minus_wt"]),
            "mol1_target_pep_tcr_iptm": to_float(e["target_pep_tcr_iptm"]),
            "mol1_wt_pep_tcr_iptm": to_float(e["wt_pep_tcr_iptm"]),
            "mol1_delta_pep_tcr_iptm": (
                round(
                    (to_float(e["target_pep_tcr_iptm"]) or 0.0)
                    - (to_float(e["wt_pep_tcr_iptm"]) or 0.0),
                    4,
                )
                if e["target_pep_tcr_iptm"] != "" and e["wt_pep_tcr_iptm"] != ""
                else None
            ),
            "mol1_target_cdr3_pep_ipae": to_float(e["target_cdr3_pep_ipae"]),
            "mol1_wt_cdr3_pep_ipae": to_float(e["wt_cdr3_pep_ipae"]),
            "mol1_delta_ipae": to_float(e["delta_ipae_wt_minus_target"]),
            "mol1_canonical_polarity": to_bool(e["canonical_polarity"]),
            "mol1_crossing_angle_deg": to_float(e["crossing_angle_deg"]),
            "mol1_incident_angle_deg": to_float(e["incident_angle_deg"]),
            "mol1_pep_contact_fraction": to_float(e["pep_contact_fraction"]),
            "mol1_pep_contacts": to_float(e["pep_contacts"]),
            "mol1_pep_contacts_p4_p8": to_float(e["pep_contacts_p4_p8"]),
            "mol1_pep_hbonds": to_float(e["pep_hbonds"]),
            "mol1_hydrophobic_mhc": to_float(e["hydrophobic_mhc"]),
            "mol1_contacts_hla_r65": to_float(e["contacts_hla_r65"]),
            "mol1_mhc_alpha1_fraction": to_float(e["mhc_alpha1_fraction"]),
            "mol1_tcr_com_x_A": to_float(e["tcr_com_x_A"]),
            "mol1_tcr_com_z_A": to_float(e["tcr_com_z_A"]),
            "mol1_cdr3b_hydrophobic_frac": to_float(e["cdr3b_hydrophobic_frac"]),
            "mol1_induced_fit_nearest_conformer": e["induced_fit_nearest_conformer"],
            "mol1_induced_fit_pep_rmsd": to_float(e["induced_fit_pep_rmsd"]),
        }

        # Mol-1 5-sample audit columns
        sa = sample_audit["per_candidate"][cid]
        row["mol1_target_iptm_med5"] = sa["target_iptm_med5"]
        row["mol1_wt_iptm_med5"] = sa["wt_iptm_med5"]
        row["mol1_delta_iptm_med5"] = sa["delta_iptm_med5"]
        row["mol1_target_pair_iptm_med5"] = sa["target_pair_iptm_med5"]
        row["mol1_wt_pair_iptm_med5"] = sa["wt_pair_iptm_med5"]
        row["mol1_target_iptm_range5"] = sa["target_iptm_range5"]
        row["mol1_wt_iptm_range5"] = sa["wt_iptm_range5"]
        row["mol1_has_clash_count"] = sa["target_clashes"] + sa["wt_clashes"]

        # Geometry & consensus flags
        gates = check_geom6(row, "mol1_")
        row["mol1_gate_polarity"] = gates["polarity"]
        row["mol1_gate_crossing"] = gates["crossing"]
        row["mol1_gate_incident"] = gates["incident"]
        row["mol1_gate_pep_frac"] = gates["pep_frac"]
        row["mol1_gate_com_x"] = gates["com_x"]
        row["mol1_gate_com_z"] = gates["com_z"]
        row["mol1_geom6"] = bool(gates["geom6"])

        d_ipae_pos = (row["mol1_delta_ipae"] or -999.0) > 0.0
        d_iptm_pos = (row["mol1_delta_iptm"] or -999.0) > 0.0
        d_iptm_med5_pos = (row["mol1_delta_iptm_med5"] or -999.0) > 0.0
        iptm_val = row["mol1_target_iptm"] or 0.0
        iptm_med5 = row["mol1_target_iptm_med5"] or 0.0

        row["mol1_sel_both_pos"] = d_ipae_pos and d_iptm_pos
        row["mol1_pass_any"] = row["mol1_geom6"] and d_ipae_pos and d_iptm_pos
        row["mol1_pass_070"] = row["mol1_pass_any"] and iptm_val >= 0.70
        row["mol1_pass_075"] = row["mol1_pass_any"] and iptm_val >= 0.75
        row["mol1_pass_any_med5"] = row["mol1_geom6"] and d_ipae_pos and d_iptm_med5_pos
        row["mol1_pass_070_med5"] = row["mol1_pass_any_med5"] and iptm_med5 >= 0.70
        row["mol1_pass_075_med5"] = row["mol1_pass_any_med5"] and iptm_med5 >= 0.75

        t3 = bool(row["triple_engine_t0"])
        qv = bool(row["quintuple_validated"])
        row["quad_any"] = t3 and row["mol1_pass_any"]
        row["quad_070"] = t3 and row["mol1_pass_070"]
        row["quad_075"] = t3 and row["mol1_pass_075"]
        row["sextuple_any"] = qv and row["mol1_pass_any"]
        row["sextuple_070"] = qv and row["mol1_pass_070"]
        row["sextuple_075"] = qv and row["mol1_pass_075"]
        row["quad_any_med5"] = t3 and row["mol1_pass_any_med5"]
        row["quad_075_med5"] = t3 and row["mol1_pass_075_med5"]
        row["sextuple_any_med5"] = qv and row["mol1_pass_any_med5"]
        row["sextuple_075_med5"] = qv and row["mol1_pass_075_med5"]

        # Exact Mol-1 tier assignment (mirroring Boltz-2 / Protenix tier hierarchy)
        if row["mol1_pass_075"]:
            row["mol1_tier"] = "T0_strict_075"
        elif row["mol1_pass_070"]:
            row["mol1_tier"] = "T0_070"
        elif row["mol1_pass_any"]:
            row["mol1_tier"] = "T0_low_iptm"
        elif row["mol1_geom6"]:
            row["mol1_tier"] = "T1_geom_only"
        else:
            row["mol1_tier"] = "T2_geom_fail"

        joined.append(row)

    checks = {
        "n_joined": len(joined),
        "submission_rows_verified": sub_verified,
        "scored_n_samples_counts": dict(
            Counter(r["mol1_n_diffusion_samples_scored"] for r in joined)
        ),
        "scored_n_samples_by_target": {
            f"{t}_{n}": c
            for (t, n), c in sorted(
                Counter(
                    (r["target_id"], r["mol1_n_diffusion_samples_scored"]) for r in joined
                ).items()
            )
        },
        "canonical_polarity_true": sum(1 for r in joined if r["mol1_canonical_polarity"]),
        "total_has_clash": sum(r["mol1_has_clash_count"] for r in joined),
    }
    return joined, checks


MOL1_METRICS = [
    "mol1_target_iptm",
    "mol1_wt_iptm",
    "mol1_delta_iptm",
    "mol1_target_pep_tcr_iptm",
    "mol1_wt_pep_tcr_iptm",
    "mol1_delta_pep_tcr_iptm",
    "mol1_target_cdr3_pep_ipae",
    "mol1_wt_cdr3_pep_ipae",
    "mol1_delta_ipae",
    "mol1_crossing_angle_deg",
    "mol1_incident_angle_deg",
    "mol1_pep_contact_fraction",
    "mol1_pep_contacts",
    "mol1_pep_contacts_p4_p8",
    "mol1_pep_hbonds",
    "mol1_hydrophobic_mhc",
    "mol1_contacts_hla_r65",
    "mol1_mhc_alpha1_fraction",
    "mol1_tcr_com_x_A",
    "mol1_tcr_com_z_A",
    "mol1_cdr3b_hydrophobic_frac",
    "mol1_induced_fit_pep_rmsd",
]


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    metrics = {m: summarize_numeric([r[m] for r in rows if r[m] is not None]) for m in MOL1_METRICS}
    gates = {
        g: sum(1 for r in rows if r[f"mol1_gate_{g}"])
        for g in ("polarity", "crossing", "incident", "pep_frac", "com_x", "com_z")
    }
    counts = {
        "geom6": sum(1 for r in rows if r["mol1_geom6"]),
        "iptm_ge_070": sum(1 for r in rows if (r["mol1_target_iptm"] or 0.0) >= 0.70),
        "iptm_ge_075": sum(1 for r in rows if (r["mol1_target_iptm"] or 0.0) >= 0.75),
        "iptm_ge_080": sum(1 for r in rows if (r["mol1_target_iptm"] or 0.0) >= 0.80),
        "ipae_lt_10": sum(1 for r in rows if (r["mol1_target_cdr3_pep_ipae"] or 999.0) < 10.0),
        "ipae_lt_15": sum(1 for r in rows if (r["mol1_target_cdr3_pep_ipae"] or 999.0) < 15.0),
        "dIPAE_gt_0": sum(1 for r in rows if (r["mol1_delta_ipae"] or -999.0) > 0.0),
        "dIPTM_gt_0": sum(1 for r in rows if (r["mol1_delta_iptm"] or -999.0) > 0.0),
        "sel_both_pos": sum(1 for r in rows if r["mol1_sel_both_pos"]),
        "if_rmsd_lt_1": sum(1 for r in rows if (r["mol1_induced_fit_pep_rmsd"] or 999.0) < 1.0),
        "if_rmsd_lt_2": sum(1 for r in rows if (r["mol1_induced_fit_pep_rmsd"] or 999.0) < 2.0),
        "mol1_pass_any": sum(1 for r in rows if r["mol1_pass_any"]),
        "mol1_pass_070": sum(1 for r in rows if r["mol1_pass_070"]),
        "mol1_pass_075": sum(1 for r in rows if r["mol1_pass_075"]),
        "mol1_pass_any_med5": sum(1 for r in rows if r["mol1_pass_any_med5"]),
        "mol1_pass_070_med5": sum(1 for r in rows if r["mol1_pass_070_med5"]),
        "mol1_pass_075_med5": sum(1 for r in rows if r["mol1_pass_075_med5"]),
        "triple_engine_t0": sum(1 for r in rows if r["triple_engine_t0"]),
        "quintuple_validated": sum(1 for r in rows if r["quintuple_validated"]),
        "quad_any": sum(1 for r in rows if r["quad_any"]),
        "quad_070": sum(1 for r in rows if r["quad_070"]),
        "quad_075": sum(1 for r in rows if r["quad_075"]),
        "sextuple_any": sum(1 for r in rows if r["sextuple_any"]),
        "sextuple_070": sum(1 for r in rows if r["sextuple_070"]),
        "sextuple_075": sum(1 for r in rows if r["sextuple_075"]),
        "decoy_clean": sum(1 for r in rows if r["decoy_clean"]),
        "tmpl_clean": sum(1 for r in rows if r["tmpl_clean"]),
        "mol1_pass_any_and_decoy_clean": sum(
            1 for r in rows if r["mol1_pass_any"] and r["decoy_clean"]
        ),
        "mol1_pass_any_and_tmpl_clean": sum(
            1 for r in rows if r["mol1_pass_any"] and r["tmpl_clean"]
        ),
        "tier_counts": dict(Counter(r["mol1_tier"] for r in rows)),
    }
    return {"n": n, "metrics": metrics, "gates": gates, "counts": counts}


def engine_calibration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Side-by-side calibration table across all 4 engines."""
    out: dict[str, Any] = {}
    for scope_name, sub in [
        ("ALL", rows),
        ("YLS", [r for r in rows if r["target_id"] == "YLS"]),
        ("AID", [r for r in rows if r["target_id"] == "AID"]),
    ]:
        n = len(sub)
        # Note: all Top-50 finalists have xray_tier in (0,1) and md_tier in (0,1),
        # so Boltz-2 geom6 is 100% by Stage 3A-2 selection.
        out[scope_name] = {
            "n": n,
            "boltz2_xray": {
                "target_iptm": summarize_numeric([r["xray_iptm"] for r in sub]),
                "target_cdr3_pep_ipae": summarize_numeric([r["xray_ipae"] for r in sub]),
                "delta_ipae": summarize_numeric([r["xray_dIPAE"] for r in sub]),
                "delta_iptm": summarize_numeric([r["xray_dIPTM"] for r in sub]),
                "geom6_pass": sum(1 for r in sub if r["xray_tier"] in (0, 1)),
                "t0_pass": sum(1 for r in sub if r["xray_t0"]),
                "induced_fit_pep_rmsd": summarize_numeric([r["xray_pep_rmsd"] for r in sub]),
            },
            "boltz2_md": {
                "target_iptm": summarize_numeric([r["md_iptm"] for r in sub]),
                "target_cdr3_pep_ipae": summarize_numeric([r["md_ipae"] for r in sub]),
                "delta_ipae": summarize_numeric([r["md_dIPAE"] for r in sub]),
                "delta_iptm": summarize_numeric([r["md_dIPTM"] for r in sub]),
                "geom6_pass": sum(1 for r in sub if r["md_tier"] in (0, 1)),
                "t0_pass": sum(1 for r in sub if r["md_t0"]),
                "induced_fit_pep_rmsd": summarize_numeric([r["md_pep_rmsd"] for r in sub]),
            },
            "protenix_msa": {
                "target_iptm": summarize_numeric([r["protenix_iptm"] for r in sub]),
                "target_cdr3_pep_ipae": summarize_numeric([r["protenix_ipae"] for r in sub]),
                "delta_ipae": summarize_numeric([r["protenix_dIPAE"] for r in sub]),
                "delta_iptm": summarize_numeric([r["protenix_dIPTM"] for r in sub]),
                "geom6_pass": sum(1 for r in sub if r["protenix_geom_pass"]),
                "t0_pass": sum(1 for r in sub if r["protenix_t0"]),
                "induced_fit_pep_rmsd": summarize_numeric([r["protenix_pep_rmsd"] for r in sub]),
            },
            "mol1": {
                "target_iptm": summarize_numeric([r["mol1_target_iptm"] for r in sub]),
                "target_cdr3_pep_ipae": summarize_numeric(
                    [r["mol1_target_cdr3_pep_ipae"] for r in sub]
                ),
                "delta_ipae": summarize_numeric([r["mol1_delta_ipae"] for r in sub]),
                "delta_iptm": summarize_numeric([r["mol1_delta_iptm"] for r in sub]),
                "geom6_pass": sum(1 for r in sub if r["mol1_geom6"]),
                "t0_any_pass": sum(1 for r in sub if r["mol1_pass_any"]),
                "t0_070_pass": sum(1 for r in sub if r["mol1_pass_070"]),
                "t0_075_pass": sum(1 for r in sub if r["mol1_pass_075"]),
                "induced_fit_pep_rmsd": summarize_numeric(
                    [r["mol1_induced_fit_pep_rmsd"] for r in sub]
                ),
            },
        }
    return out


def analyze_conformers(joined: list[dict[str, Any]], mol1_confs_path: Path) -> dict[str, Any]:
    """Compare Mol-1 induced-fit conformational basin consensus across all 4 engines."""
    crows = load_csv_dicts(mol1_confs_path)
    assert len(crows) == 700, f"Expected 700 conformer rows, got {len(crows)}"
    by_target_conf: dict[str, dict[str, list[float]]] = {
        "YLS": defaultdict(list),
        "AID": defaultdict(list),
    }
    by_cand: dict[str, list[tuple[str, bool, float]]] = defaultdict(list)
    for r in crows:
        t = r["target_id"]
        cid = r["candidate_id"]
        conf = r["eval_conformer_id"]
        is_wt = to_bool(r["is_wt"]) is True
        rmsd = float(r["cofold_pep_rmsd_to_conformer"])
        by_target_conf[t][conf].append(rmsd)
        by_cand[cid].append((conf, is_wt, rmsd))

    # Verify nearest-conformer counts across all 4 engines
    result: dict[str, Any] = {}
    for t in ("YLS", "AID"):
        sub = [r for r in joined if r["target_id"] == t]
        conf_rmsd_summary = {
            conf: summarize_numeric(vals) for conf, vals in sorted(by_target_conf[t].items())
        }
        nearest_counts = {
            "boltz2_xray": dict(Counter(r["xray_nearest_conf"] for r in sub).most_common()),
            "boltz2_md": dict(Counter(r["md_nearest_conf"] for r in sub).most_common()),
            "protenix_msa": dict(Counter(r["protenix_nearest_conf"] for r in sub).most_common()),
            "mol1": dict(
                Counter(r["mol1_induced_fit_nearest_conformer"] for r in sub).most_common()
            ),
        }
        # Also nearest across ALL 7 conformers (including WT) to measure mutant vs WT selectivity
        nearest_all7_counts: Counter[str] = Counter()
        mut_beats_wt = 0
        for r in sub:
            entries = by_cand[r["candidate_id"]]
            best_conf, best_is_wt, _ = min(entries, key=lambda x: x[2])
            nearest_all7_counts[best_conf] += 1
            if not best_is_wt:
                mut_beats_wt += 1

        # Design conformer match rate per engine
        design_match = {
            "boltz2_xray": sum(
                1 for r in sub if r["xray_nearest_conf"] == r["design_conformer_id"]
            ),
            "boltz2_md": sum(1 for r in sub if r["md_nearest_conf"] == r["design_conformer_id"]),
            "protenix_msa": sum(
                1 for r in sub if r["protenix_nearest_conf"] == r["design_conformer_id"]
            ),
            "mol1": sum(
                1
                for r in sub
                if r["mol1_induced_fit_nearest_conformer"] == r["design_conformer_id"]
            ),
        }
        # Pairwise nearest-conformer agreement with Mol-1
        mol1_agree = {
            "xray": sum(
                1 for r in sub if r["mol1_induced_fit_nearest_conformer"] == r["xray_nearest_conf"]
            ),
            "md": sum(
                1 for r in sub if r["mol1_induced_fit_nearest_conformer"] == r["md_nearest_conf"]
            ),
            "protenix": sum(
                1
                for r in sub
                if r["mol1_induced_fit_nearest_conformer"] == r["protenix_nearest_conf"]
            ),
        }
        # Breakdown by design basin
        by_basin: dict[str, dict[str, int]] = {}
        for basin in sorted({r["design_conformer_id"] for r in sub}):
            bsub = [r for r in sub if r["design_conformer_id"] == basin]
            by_basin[basin] = dict(
                Counter(r["mol1_induced_fit_nearest_conformer"] for r in bsub).most_common()
            )
        # Mutant-vs-WT mean RMSD gap per candidate
        gap_vals: list[float] = []
        for r in sub:
            entries = by_cand[r["candidate_id"]]
            min_mut = min(rmsd for _, is_wt, rmsd in entries if not is_wt)
            min_wt = min(rmsd for _, is_wt, rmsd in entries if is_wt)
            gap_vals.append(min_wt - min_mut)

        result[t] = {
            "n": len(sub),
            "rmsd_by_conformer": conf_rmsd_summary,
            "nearest_pos_conformer_counts": nearest_counts,
            "nearest_all7_counts_mol1": dict(nearest_all7_counts.most_common()),
            "mol1_nearest_is_mutant_over_wt": mut_beats_wt,
            "mol1_min_wt_minus_min_mut_rmsd": summarize_numeric(gap_vals),
            "design_conformer_exact_match": design_match,
            "mol1_exact_agreement_with_engine": mol1_agree,
            "mol1_nearest_by_design_basin": by_basin,
        }
    return result


def compute_correlations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Spearman rho and Pearson r between Mol-1 and each other engine + Rank."""
    metric_map = {
        "target_iptm": ("mol1_target_iptm", "xray_iptm", "md_iptm", "protenix_iptm"),
        "target_cdr3_pep_ipae": (
            "mol1_target_cdr3_pep_ipae",
            "xray_ipae",
            "md_ipae",
            "protenix_ipae",
        ),
        "delta_ipae": ("mol1_delta_ipae", "xray_dIPAE", "md_dIPAE", "protenix_dIPAE"),
        "delta_iptm": ("mol1_delta_iptm", "xray_dIPTM", "md_dIPTM", "protenix_dIPTM"),
        "crossing_angle_deg": (
            "mol1_crossing_angle_deg",
            "xray_crossing",
            None,
            "protenix_crossing",
        ),
        "tcr_com_x_A": ("mol1_tcr_com_x_A", "xray_comX", "md_comX", "protenix_comX"),
        "pep_contacts_p4_p8": (
            "mol1_pep_contacts_p4_p8",
            "xray_p4_p8",
            "md_p4_p8",
            "protenix_p4_p8",
        ),
        "hydrophobic_mhc": (
            "mol1_hydrophobic_mhc",
            "xray_hMHC",
            "md_hMHC",
            "protenix_hMHC",
        ),
    }

    out: dict[str, Any] = {}
    for scope_name, sub in [
        ("ALL", rows),
        ("YLS", [r for r in rows if r["target_id"] == "YLS"]),
        ("AID", [r for r in rows if r["target_id"] == "AID"]),
    ]:
        scope_res: dict[str, Any] = {"vs_engine": {}, "vs_rank": {}}
        for metric, (m_col, x_col, md_col, p_col) in metric_map.items():
            mx = [r[m_col] for r in sub]
            m_res: dict[str, Any] = {}
            for eng_name, col in (
                ("boltz2_xray", x_col),
                ("boltz2_md", md_col),
                ("protenix_msa", p_col),
            ):
                if col is None:
                    m_res[eng_name] = None
                    continue
                ys = [r[col] for r in sub]
                rho, p_rho, n = spearman_rho(mx, ys)
                pr, p_pr, _ = pearson_r(mx, ys)
                m_res[eng_name] = {
                    "n": n,
                    "spearman_rho": round(rho, 4) if rho is not None else None,
                    "spearman_p": round(p_rho, 6) if p_rho is not None else None,
                    "pearson_r": round(pr, 4) if pr is not None else None,
                    "pearson_p": round(p_pr, 6) if p_pr is not None else None,
                }
            scope_res["vs_engine"][metric] = m_res

        # Correlations with submitted Rank (note: lower Rank = better submitted design)
        ranks = [float(r["Rank"]) for r in sub]
        for col in (
            "mol1_target_iptm",
            "mol1_target_cdr3_pep_ipae",
            "mol1_delta_ipae",
            "mol1_delta_iptm",
            "mol1_target_pep_tcr_iptm",
            "mol1_pep_contacts_p4_p8",
            "mol1_hydrophobic_mhc",
            "mol1_tcr_com_x_A",
            "mol1_geom6",
            "mol1_pass_any",
            "mol1_pass_075",
        ):
            vals = [to_float(r[col]) for r in sub]
            rho, p_rho, n = spearman_rho(vals, ranks)
            pr, p_pr, _ = pearson_r(vals, ranks)
            scope_res["vs_rank"][col] = {
                "n": n,
                "spearman_rho": round(rho, 4) if rho is not None else None,
                "spearman_p": round(p_rho, 6) if p_rho is not None else None,
                "pearson_r": round(pr, 4) if pr is not None else None,
                "pearson_p": round(p_pr, 6) if p_pr is not None else None,
            }
        out[scope_name] = scope_res
    return out


def compute_rerank_preview(
    joined: list[dict[str, Any]], geom_fail_penalty: float = -3.0
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute a non-destructive Mol-1-augmented rerank preview within Ranks 1-50.

    Mirrors the exact structure of `protenix_bonus` in cofold_screen.py:
      term_iptm  = 3.0 * (mol1_target_iptm - 0.70)        # centered on Mol-1 median
      term_dipae = 0.45 * clamp(mol1_delta_ipae, -4, 6)
      term_diptm = 12.0 * clamp(mol1_delta_iptm, -0.08, 0.10)
      tier_bonus = +2.5 if quad_any else (
          +1.5 if mol1_pass_any else (geom_fail_penalty if not geom6 else 0.0)
      )
      preview_score = integrated_score_with_protenix + mol1_bonus
    """
    preview_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for t in ("YLS", "AID"):
        sub = [r for r in joined if r["target_id"] == t]
        scored = []
        for r in sub:
            m_iptm = r["mol1_target_iptm"] or 0.0
            m_dipae = r["mol1_delta_ipae"] or 0.0
            m_diptm = r["mol1_delta_iptm"] or 0.0
            term_iptm = 3.0 * (m_iptm - 0.70)
            term_dipae = 0.45 * clamp(m_dipae, -4.0, 6.0)
            term_diptm = 12.0 * clamp(m_diptm, -0.08, 0.10)

            if r["quad_any"]:
                tier_bonus_soft = 2.5
                tier_bonus_strict = 2.5
            elif r["mol1_pass_any"]:
                tier_bonus_soft = 1.5
                tier_bonus_strict = 1.5
            elif not r["mol1_geom6"]:
                tier_bonus_soft = geom_fail_penalty
                tier_bonus_strict = -12.0
            else:
                tier_bonus_soft = 0.0
                tier_bonus_strict = 0.0

            base = r["integrated_score_with_protenix"] or 0.0
            bonus_soft = round(term_iptm + term_dipae + term_diptm + tier_bonus_soft, 6)
            bonus_strict = round(term_iptm + term_dipae + term_diptm + tier_bonus_strict, 6)
            scored.append(
                {
                    "row": r,
                    "mol1_bonus_soft": bonus_soft,
                    "mol1_bonus_strict": bonus_strict,
                    "preview_score_soft": round(base + bonus_soft, 6),
                    "preview_score_strict": round(base + bonus_strict, 6),
                }
            )

        # Assign new preview ranks (soft and strict)
        soft_sorted = sorted(scored, key=lambda x: (-x["preview_score_soft"], x["row"]["Rank"]))
        strict_sorted = sorted(scored, key=lambda x: (-x["preview_score_strict"], x["row"]["Rank"]))
        soft_rank_map = {x["row"]["candidate_id"]: i + 1 for i, x in enumerate(soft_sorted)}
        strict_rank_map = {x["row"]["candidate_id"]: i + 1 for i, x in enumerate(strict_sorted)}

        abs_dr_soft = []
        abs_dr_strict = []
        old_top10 = set()
        new_top10_soft = set()
        new_top10_strict = set()
        promoted_from_11_50 = []
        demoted_from_top10 = []

        for item in soft_sorted:
            r = item["row"]
            cid = r["candidate_id"]
            old_rk = r["Rank"]
            new_rk_s = soft_rank_map[cid]
            new_rk_h = strict_rank_map[cid]
            dr_s = old_rk - new_rk_s  # positive = promoted
            dr_h = old_rk - new_rk_h
            abs_dr_soft.append(abs(dr_s))
            abs_dr_strict.append(abs(dr_h))
            if old_rk <= 10:
                old_top10.add(cid)
            if new_rk_s <= 10:
                new_top10_soft.add(cid)
            if new_rk_h <= 10:
                new_top10_strict.add(cid)
            if old_rk > 10 and new_rk_s <= 10:
                promoted_from_11_50.append(
                    {
                        "candidate_id": cid,
                        "old_Rank": old_rk,
                        "new_Rank_soft": new_rk_s,
                        "new_Rank_strict": new_rk_h,
                        "delta_Rank_soft": dr_s,
                        "mol1_tier": r["mol1_tier"],
                        "quad_any": r["quad_any"],
                        "quad_075": r["quad_075"],
                        "sextuple_any": r["sextuple_any"],
                        "mol1_target_iptm": r["mol1_target_iptm"],
                        "mol1_target_cdr3_pep_ipae": r["mol1_target_cdr3_pep_ipae"],
                        "mol1_delta_ipae": r["mol1_delta_ipae"],
                        "mol1_delta_iptm": r["mol1_delta_iptm"],
                        "mol1_geom6": r["mol1_geom6"],
                    }
                )
            if old_rk <= 10 and new_rk_s > 10:
                demoted_from_top10.append(
                    {
                        "candidate_id": cid,
                        "old_Rank": old_rk,
                        "new_Rank_soft": new_rk_s,
                        "new_Rank_strict": new_rk_h,
                        "delta_Rank_soft": dr_s,
                        "mol1_tier": r["mol1_tier"],
                        "mol1_target_iptm": r["mol1_target_iptm"],
                        "mol1_target_cdr3_pep_ipae": r["mol1_target_cdr3_pep_ipae"],
                        "mol1_delta_ipae": r["mol1_delta_ipae"],
                        "mol1_delta_iptm": r["mol1_delta_iptm"],
                        "mol1_geom6": r["mol1_geom6"],
                        "failed_gates": [
                            g
                            for g in (
                                "polarity",
                                "crossing",
                                "incident",
                                "pep_frac",
                                "com_x",
                                "com_z",
                            )
                            if not r[f"mol1_gate_{g}"]
                        ],
                    }
                )

            preview_rows.append(
                {
                    "target_id": t,
                    "Epitope": r["Epitope"],
                    "candidate_id": cid,
                    "Sample_id": r["Sample_id"],
                    "old_Rank": old_rk,
                    "new_Rank_soft": new_rk_s,
                    "delta_Rank_soft": dr_s,
                    "new_Rank_strict": new_rk_h,
                    "delta_Rank_strict": dr_h,
                    "integrated_score_with_protenix": r["integrated_score_with_protenix"],
                    "mol1_bonus_soft": item["mol1_bonus_soft"],
                    "preview_score_soft": item["preview_score_soft"],
                    "mol1_bonus_strict": item["mol1_bonus_strict"],
                    "preview_score_strict": item["preview_score_strict"],
                    "mol1_tier": r["mol1_tier"],
                    "mol1_geom6": r["mol1_geom6"],
                    "mol1_target_iptm": r["mol1_target_iptm"],
                    "mol1_target_cdr3_pep_ipae": r["mol1_target_cdr3_pep_ipae"],
                    "mol1_delta_ipae": r["mol1_delta_ipae"],
                    "mol1_delta_iptm": r["mol1_delta_iptm"],
                    "triple_engine_t0": r["triple_engine_t0"],
                    "quintuple_validated": r["quintuple_validated"],
                    "quad_any": r["quad_any"],
                    "quad_075": r["quad_075"],
                    "sextuple_any": r["sextuple_any"],
                    "sextuple_075": r["sextuple_075"],
                }
            )

        rho_s, p_s, n_s = spearman_rho(
            [float(x["row"]["Rank"]) for x in soft_sorted],
            [float(soft_rank_map[x["row"]["candidate_id"]]) for x in soft_sorted],
        )
        rho_h, p_h, n_h = spearman_rho(
            [float(x["row"]["Rank"]) for x in strict_sorted],
            [float(strict_rank_map[x["row"]["candidate_id"]]) for x in strict_sorted],
        )
        summary[t] = {
            "n": len(sub),
            "soft_penalty": geom_fail_penalty,
            "strict_penalty": -12.0,
            "soft": {
                "mean_abs_delta_rank": round(statistics.fmean(abs_dr_soft), 2),
                "median_abs_delta_rank": round(statistics.median(abs_dr_soft), 2),
                "max_abs_delta_rank": max(abs_dr_soft),
                "top10_retained": len(old_top10 & new_top10_soft),
                "top10_turnover": len(old_top10 - new_top10_soft),
                "rank_spearman_rho": round(rho_s, 4) if rho_s is not None else None,
                "rank_spearman_p": round(p_s, 6) if p_s is not None else None,
            },
            "strict": {
                "mean_abs_delta_rank": round(statistics.fmean(abs_dr_strict), 2),
                "median_abs_delta_rank": round(statistics.median(abs_dr_strict), 2),
                "max_abs_delta_rank": max(abs_dr_strict),
                "top10_retained": len(old_top10 & new_top10_strict),
                "top10_turnover": len(old_top10 - new_top10_strict),
                "rank_spearman_rho": round(rho_h, 4) if rho_h is not None else None,
                "rank_spearman_p": round(p_h, 6) if p_h is not None else None,
            },
            "promoted_from_11_50_soft": promoted_from_11_50,
            "demoted_from_top10_soft": demoted_from_top10,
            "top_risers_overall_soft": sorted(
                [
                    {
                        "candidate_id": r["candidate_id"],
                        "old_Rank": r["old_Rank"],
                        "new_Rank_soft": r["new_Rank_soft"],
                        "delta_Rank_soft": r["delta_Rank_soft"],
                        "mol1_tier": r["mol1_tier"],
                        "quad_any": r["quad_any"],
                        "sextuple_any": r["sextuple_any"],
                        "mol1_target_iptm": r["mol1_target_iptm"],
                        "mol1_delta_ipae": r["mol1_delta_ipae"],
                        "mol1_delta_iptm": r["mol1_delta_iptm"],
                    }
                    for r in preview_rows
                    if r["target_id"] == t
                ],
                key=lambda x: -x["delta_Rank_soft"],
            )[:5],
        }
    return preview_rows, summary


def build_consensus_lists(joined: list[dict[str, Any]]) -> dict[str, Any]:
    cols = [
        "target_id",
        "Rank",
        "Sample_id",
        "candidate_id",
        "design_conformer_id",
        "V_alpha",
        "J_alpha",
        "CDR3_alpha",
        "V_beta",
        "J_beta",
        "CDR3_beta",
        "xray_iptm",
        "xray_ipae",
        "xray_dIPAE",
        "xray_dIPTM",
        "md_iptm",
        "md_ipae",
        "md_dIPAE",
        "md_dIPTM",
        "protenix_iptm",
        "protenix_ipae",
        "protenix_dIPAE",
        "protenix_dIPTM",
        "mol1_target_iptm",
        "mol1_target_iptm_med5",
        "mol1_target_cdr3_pep_ipae",
        "mol1_target_pep_tcr_iptm",
        "mol1_delta_ipae",
        "mol1_delta_iptm",
        "mol1_delta_iptm_med5",
        "mol1_crossing_angle_deg",
        "mol1_incident_angle_deg",
        "mol1_pep_contact_fraction",
        "mol1_pep_contacts_p4_p8",
        "mol1_pep_hbonds",
        "mol1_hydrophobic_mhc",
        "mol1_contacts_hla_r65",
        "mol1_mhc_alpha1_fraction",
        "mol1_tcr_com_x_A",
        "mol1_tcr_com_z_A",
        "mol1_induced_fit_nearest_conformer",
        "mol1_induced_fit_pep_rmsd",
        "delta_decoy_ipae",
        "delta_decoy_pair_iptm",
        "tmpl_delta_best_ipae",
        "tmpl_delta_best_iptm",
        "decoy_clean",
        "tmpl_clean",
        "triple_engine_t0",
        "quintuple_validated",
        "mol1_geom6",
        "mol1_tier",
        "quad_any",
        "quad_070",
        "quad_075",
        "sextuple_any",
        "sextuple_070",
        "sextuple_075",
    ]
    pick = lambda r: {k: r[k] for k in cols}  # noqa: E731
    return {
        "quad_any": [pick(r) for r in joined if r["quad_any"]],
        "quad_070": [pick(r) for r in joined if r["quad_070"]],
        "quad_075": [pick(r) for r in joined if r["quad_075"]],
        "sextuple_any": [pick(r) for r in joined if r["sextuple_any"]],
        "sextuple_070": [pick(r) for r in joined if r["sextuple_070"]],
        "sextuple_075": [pick(r) for r in joined if r["sextuple_075"]],
        "top10_YLS": [pick(r) for r in joined if r["target_id"] == "YLS" and r["Rank"] <= 10],
        "top10_AID": [pick(r) for r in joined if r["target_id"] == "AID" and r["Rank"] <= 10],
        "mol1_pass_075_all": [pick(r) for r in joined if r["mol1_pass_075"]],
    }


def fmt_med_iqr(stats: dict[str, Any], ndigits: int = 3) -> str:
    if not stats or stats.get("n", 0) == 0:
        return "NA"
    return f"{stats['median']:.{ndigits}f} [{stats['q25']:.{ndigits}f}, {stats['q75']:.{ndigits}f}]"


def print_console_report(summary: dict[str, Any]) -> None:
    print("=== MOL-1 INDEPENDENT 4TH-ENGINE VERIFICATION SUMMARY (Scope D, n=100) ===")
    chk = summary["integrity_checks"]
    print(
        f"Joined={chk['n_joined']} | Submission verified={chk['submission_rows_verified']} | "
        f"Polarity={chk['canonical_polarity_true']}/100 | "
        f"1,000 sample JSON clashes={chk['total_has_clash']} | "
        f"Scored n_samples={chk['scored_n_samples_counts']}"
    )
    sa = summary["five_sample_audit"]
    print(
        f"5-sample convergence: Target ipTM range med={sa['target_iptm_range5']['median']:.4f} "
        f"[max={sa['target_iptm_range5']['max']:.4f}] | "
        f"WT range med={sa['wt_iptm_range5']['median']:.4f} "
        f"[max={sa['wt_iptm_range5']['max']:.4f}] | "
        f"|s0-med5| Target med={sa['target_abs_s0_minus_med5']['median']:.4f} "
        f"[max={sa['target_abs_s0_minus_med5']['max']:.4f}]"
    )

    print("\n--- Gate & Consensus Counts ---")
    for key in ("ALL", "YLS", "AID"):
        g = summary["groups"][key]
        c = g["counts"]
        print(
            f"{key:3s} (n={g['n']:3d}): geom6={c['geom6']:2d}, sel={c['sel_both_pos']:2d}, "
            f"mol1_any={c['mol1_pass_any']:2d}, mol1_070={c['mol1_pass_070']:2d}, "
            f"mol1_075={c['mol1_pass_075']:2d} | "
            f"triple_t0={c['triple_engine_t0']:2d}, quint={c['quintuple_validated']:2d} | "
            f"QUAD(any/070/075)={c['quad_any']}/{c['quad_070']}/{c['quad_075']} | "
            f"SEXT(any/070/075)={c['sextuple_any']}/{c['sextuple_070']}/{c['sextuple_075']}"
        )

    print("\n--- Stratification (mol1_pass_any / mol1_pass_075 / geom6 / med ipTM) ---")
    for key in (
        "Top-10",
        "Top-11-25",
        "R26-50",
        "YLS_Top-10",
        "YLS_Top-11-25",
        "YLS_R26-50",
        "AID_Top-10",
        "AID_Top-11-25",
        "AID_R26-50",
        "YLS_MD0",
        "YLS_S1",
        "AID_M0",
        "AID_M4",
    ):
        g = summary["groups"][key]
        c = g["counts"]
        print(
            f"{key:14s} (n={g['n']:2d}): ipTM={fmt_med_iqr(g['metrics']['mol1_target_iptm'], 3)} | "
            f"iPAE={fmt_med_iqr(g['metrics']['mol1_target_cdr3_pep_ipae'], 2)} | "
            f"geom6={c['geom6']:2d}/{g['n']:2d} | "
            f"pass(any/075)={c['mol1_pass_any']:2d}/{c['mol1_pass_075']:2d} | "
            f"quad(any/075)={c['quad_any']:2d}/{c['quad_075']:2d} | "
            f"sext(any/075)={c['sextuple_any']:2d}/{c['sextuple_075']:2d}"
        )

    print("\n--- 4-Engine Calibration (ALL n=100 medians) ---")
    cal = summary["calibration"]["ALL"]
    for eng in ("boltz2_xray", "boltz2_md", "protenix_msa", "mol1"):
        e = cal[eng]
        print(
            f"{eng:13s}: ipTM={fmt_med_iqr(e['target_iptm'], 3)} | "
            f"iPAE={fmt_med_iqr(e['target_cdr3_pep_ipae'], 2)} | "
            f"dIPAE={fmt_med_iqr(e['delta_ipae'], 2)} | "
            f"dIPTM={fmt_med_iqr(e['delta_iptm'], 4)} | "
            f"geom6={e['geom6_pass']}/100 | "
            f"IF_RMSD={fmt_med_iqr(e['induced_fit_pep_rmsd'], 3)}"
        )

    print("\n--- Conformer Consensus (Mol-1) ---")
    for t in ("YLS", "AID"):
        cc = summary["conformer_consensus"][t]
        print(
            f"{t}: pos_nearest={cc['nearest_pos_conformer_counts']['mol1']} | "
            f"all7_nearest={cc['nearest_all7_counts_mol1']} | "
            f"mut_beats_wt={cc['mol1_nearest_is_mutant_over_wt']}/50 | "
            f"design_match={cc['design_conformer_exact_match']['mol1']}/50 | "
            f"agree(x/m/p)={cc['mol1_exact_agreement_with_engine']}"
        )

    print("\n--- Quadruple-Engine Consensus Champions (n=14 any; *=0.75; **=SEXTUPLE) ---")
    for r in summary["consensus_lists"]["quad_any"]:
        mark = ""
        if r["sextuple_075"]:
            mark = " [SEXTUPLE 0.75]"
        elif r["sextuple_any"]:
            mark = " [SEXTUPLE any]"
        elif r["quad_075"]:
            mark = " [QUAD 0.75]"
        elif r["quad_070"]:
            mark = " [QUAD 0.70]"
        print(
            f"  {r['target_id']} #{r['Rank']:2d} {r['candidate_id']} ({r['design_conformer_id']}): "
            f"Mol-1 ipTM={r['mol1_target_iptm']:.4f}, iPAE={r['mol1_target_cdr3_pep_ipae']:.2f}, "
            f"dIPAE={r['mol1_delta_ipae']:+.2f}, dIPTM={r['mol1_delta_iptm']:+.4f}, "
            f"p4-p8={r['mol1_pep_contacts_p4_p8']:.0f}, hMHC={r['mol1_hydrophobic_mhc']:.0f}, "
            f"IF={r['mol1_induced_fit_nearest_conformer']}{mark}"
        )

    print("\n--- Retrospective Rank Sensitivity (Non-Destructive) ---")
    for t in ("YLS", "AID"):
        rs = summary["rerank_sensitivity"][t]
        print(
            f"{t} soft(-3): mean|dR|={rs['soft']['mean_abs_delta_rank']}, "
            f"med|dR|={rs['soft']['median_abs_delta_rank']}, "
            f"Top-10 retained={rs['soft']['top10_retained']}/10, "
            f"rho={rs['soft']['rank_spearman_rho']}"
        )
        print(
            f"{t} strict(-12): mean|dR|={rs['strict']['mean_abs_delta_rank']}, "
            f"med|dR|={rs['strict']['median_abs_delta_rank']}, "
            f"Top-10 retained={rs['strict']['top10_retained']}/10, "
            f"rho={rs['strict']['rank_spearman_rho']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-map", type=Path, default=DEFAULT_RANK_MAP)
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("--master-3eng", type=Path, default=DEFAULT_MASTER_3ENG)
    parser.add_argument("--mol1-eval", type=Path, default=DEFAULT_MOL1_EVAL)
    parser.add_argument("--mol1-confs", type=Path, default=DEFAULT_MOL1_CONFS)
    parser.add_argument("--mol1-per-eng", type=Path, default=DEFAULT_MOL1_PER_ENG)
    parser.add_argument("--mol1-results", type=Path, default=DEFAULT_MOL1_RESULTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    rank_map_rows = load_csv_dicts(args.rank_map)
    candidate_ids = [r["candidate_id"] for r in rank_map_rows]

    sample_audit = audit_all_5_samples(args.mol1_results, candidate_ids)
    joined, checks = build_joined_rows(
        args.rank_map,
        args.submission,
        args.master_3eng,
        args.mol1_eval,
        args.mol1_per_eng,
        sample_audit,
    )

    # Groups & stratifications
    groups = {
        "ALL": summarize_group(joined),
        "YLS": summarize_group([r for r in joined if r["target_id"] == "YLS"]),
        "AID": summarize_group([r for r in joined if r["target_id"] == "AID"]),
        "Top-10": summarize_group([r for r in joined if r["Rank"] <= 10]),
        "Top-11-25": summarize_group([r for r in joined if 11 <= r["Rank"] <= 25]),
        "Top-25": summarize_group([r for r in joined if r["Rank"] <= 25]),
        "R26-50": summarize_group([r for r in joined if r["Rank"] >= 26]),
        "YLS_Top-10": summarize_group(
            [r for r in joined if r["target_id"] == "YLS" and r["Rank"] <= 10]
        ),
        "YLS_Top-11-25": summarize_group(
            [r for r in joined if r["target_id"] == "YLS" and 11 <= r["Rank"] <= 25]
        ),
        "YLS_Top-25": summarize_group(
            [r for r in joined if r["target_id"] == "YLS" and r["Rank"] <= 25]
        ),
        "YLS_R26-50": summarize_group(
            [r for r in joined if r["target_id"] == "YLS" and r["Rank"] >= 26]
        ),
        "AID_Top-10": summarize_group(
            [r for r in joined if r["target_id"] == "AID" and r["Rank"] <= 10]
        ),
        "AID_Top-11-25": summarize_group(
            [r for r in joined if r["target_id"] == "AID" and 11 <= r["Rank"] <= 25]
        ),
        "AID_Top-25": summarize_group(
            [r for r in joined if r["target_id"] == "AID" and r["Rank"] <= 25]
        ),
        "AID_R26-50": summarize_group(
            [r for r in joined if r["target_id"] == "AID" and r["Rank"] >= 26]
        ),
    }
    for basin in ("YLS_MD0", "YLS_S1", "AID_M0", "AID_M4"):
        groups[basin] = summarize_group([r for r in joined if r["design_conformer_id"] == basin])

    # Pairwise tier-0 overlap matrix across all 4 engines
    overlap = {}
    for scope_name, sub in [
        ("ALL", joined),
        ("YLS", [r for r in joined if r["target_id"] == "YLS"]),
        ("AID", [r for r in joined if r["target_id"] == "AID"]),
    ]:
        overlap[scope_name] = {
            "n": len(sub),
            "xray_t0": sum(1 for r in sub if r["xray_t0"]),
            "md_t0": sum(1 for r in sub if r["md_t0"]),
            "protenix_t0": sum(1 for r in sub if r["protenix_t0"]),
            "mol1_pass_any": sum(1 for r in sub if r["mol1_pass_any"]),
            "mol1_pass_070": sum(1 for r in sub if r["mol1_pass_070"]),
            "mol1_pass_075": sum(1 for r in sub if r["mol1_pass_075"]),
            "xray_and_mol1_any": sum(1 for r in sub if r["xray_t0"] and r["mol1_pass_any"]),
            "md_and_mol1_any": sum(1 for r in sub if r["md_t0"] and r["mol1_pass_any"]),
            "protenix_and_mol1_any": sum(1 for r in sub if r["protenix_t0"] and r["mol1_pass_any"]),
            "dual_boltz_and_mol1_any": sum(
                1 for r in sub if r["xray_t0"] and r["md_t0"] and r["mol1_pass_any"]
            ),
            "triple_t0": sum(1 for r in sub if r["triple_engine_t0"]),
            "quad_any": sum(1 for r in sub if r["quad_any"]),
            "quad_070": sum(1 for r in sub if r["quad_070"]),
            "quad_075": sum(1 for r in sub if r["quad_075"]),
            "sextuple_any": sum(1 for r in sub if r["sextuple_any"]),
            "sextuple_070": sum(1 for r in sub if r["sextuple_070"]),
            "sextuple_075": sum(1 for r in sub if r["sextuple_075"]),
            "n_engines_passing_t0_any": dict(
                sorted(
                    Counter(
                        int(bool(r["xray_t0"]))
                        + int(bool(r["md_t0"]))
                        + int(bool(r["protenix_t0"]))
                        + int(bool(r["mol1_pass_any"]))
                        for r in sub
                    ).items()
                )
            ),
        }

    # Sensitivity: compare canonical evaluated_candidates.csv vs exact 5-sample median
    med5_changes = []
    for r in joined:
        if (
            r["mol1_pass_any"] != r["mol1_pass_any_med5"]
            or r["mol1_pass_075"] != r["mol1_pass_075_med5"]
        ):
            med5_changes.append(
                {
                    "candidate_id": r["candidate_id"],
                    "target_id": r["target_id"],
                    "Rank": r["Rank"],
                    "n_scored": r["mol1_n_diffusion_samples_scored"],
                    "eval_iptm": r["mol1_target_iptm"],
                    "med5_iptm": r["mol1_target_iptm_med5"],
                    "eval_diptm": r["mol1_delta_iptm"],
                    "med5_diptm": r["mol1_delta_iptm_med5"],
                    "pass_any_eval": r["mol1_pass_any"],
                    "pass_any_med5": r["mol1_pass_any_med5"],
                    "pass_075_eval": r["mol1_pass_075"],
                    "pass_075_med5": r["mol1_pass_075_med5"],
                    "quad_any_eval": r["quad_any"],
                    "quad_any_med5": r["quad_any_med5"],
                    "quad_075_eval": r["quad_075"],
                    "quad_075_med5": r["quad_075_med5"],
                }
            )

    calibration = engine_calibration(joined)
    conformer_consensus = analyze_conformers(joined, args.mol1_confs)
    correlations = compute_correlations(joined)
    preview_rows, rerank_summary = compute_rerank_preview(joined)
    consensus_lists = build_consensus_lists(joined)

    # Save CSVs and JSON
    args.out_dir.mkdir(parents=True, exist_ok=True)
    master_fields = list(joined[0].keys())
    write_csv_dicts(args.out_dir / "top50_four_engine_master.csv", joined, master_fields)

    preview_fields = list(preview_rows[0].keys())
    write_csv_dicts(args.out_dir / "mol1_rerank_preview.csv", preview_rows, preview_fields)

    summary = {
        "schema_version": "1.0.0",
        "scope": (
            "Scope D: Top-50 YLSGLNYLV + Top-50 AIDAALTFV "
            "(n=100, 200 paired Target+WT Mol-1 jobs)"
        ),
        "mol1_config": {
            "model": "molence/Mol-1 (mol-1-base.pt)",
            "n_cycle": 20,
            "n_sample": 5,
            "sample_diffusion_chunk_size": 5,
            "n_msa": 12360,
            "dtype": "bf16",
            "tf32": True,
            "kernels": (
                "flashpairformer (opt-core 0.5.228.0) + cuequivariance 0.10.0 "
                "+ Fast LayerNorm sm89"
            ),
            "seed": 101,
        },
        "spend_telemetry": {
            "pilot_jobs": 2,
            "pilot_gpu": "NVIDIA RTX 6000 Ada (Community)",
            "pilot_balance_before_usd": 18.2775,
            "pilot_balance_after_usd": 17.8244,
            "pilot_spend_usd": 0.4531,
            "wave_jobs": 200,
            "wave_pods": "3 x 48 GB Community (NVIDIA L40 + 2 x NVIDIA RTX 6000 Ada)",
            "wave_balance_before_settled_usd": 17.8244,
            "wave_balance_before_state_usd": 17.8030,
            "wave_balance_after_usd": 12.4197,
            "wave_spend_settled_usd": 5.4047,
            "wave_spend_window_usd": 5.3833,
            "total_mol1_spend_usd": 5.8578,
            "remaining_balance_usd": 12.4197,
            "active_pods": 0,
        },
        "integrity_checks": checks,
        "five_sample_audit": {k: v for k, v in sample_audit.items() if k != "per_candidate"},
        "med5_vs_eval_tier_changes": med5_changes,
        "groups": groups,
        "engine_overlap": overlap,
        "calibration": calibration,
        "conformer_consensus": conformer_consensus,
        "correlations": correlations,
        "consensus_lists": consensus_lists,
        "rerank_sensitivity": rerank_summary,
    }
    summary_path = args.out_dir / "four_engine_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print_console_report(summary)
    print(f"\nWrote: {args.out_dir / 'top50_four_engine_master.csv'}")
    print(f"Wrote: {args.out_dir / 'mol1_rerank_preview.csv'}")
    print(f"Wrote: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
