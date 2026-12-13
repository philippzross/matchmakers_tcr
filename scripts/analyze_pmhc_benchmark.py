"""Comprehensive structural evaluation, per-residue RMSD plotting, PyMOL alignment PNG
rendering, and ChimeraX script generation for 20261212-pMHC-prediction-tests.

Usage:
    python3 scripts/analyze_pmhc_benchmark.py
"""

from __future__ import annotations

import json
import math
import os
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modal_apps.pmhc_targets import HLA_A0201_HEAVY, HUMAN_B2M, PMHC_TARGETS, RUN_NAME

_PYMOL_STARTED = False

RESULTS_DIR = Path(f"results/{RUN_NAME}")
EMPIRICAL_DIR = RESULTS_DIR / "empirical_pdbs"
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = RESULTS_DIR / "figures"
ALIGN_PNG_DIR = RESULTS_DIR / "alignments_png"
CHIMERAX_DIR = RESULTS_DIR / "chimerax"
ALIGNED_CIF_DIR = CHIMERAX_DIR / "aligned_structures"
METRICS_DIR = RESULTS_DIR / "metrics"

METHODS = ["protenix", "esmfold2", "pmgen"]
METHOD_LABELS = {
    "protenix": "Protenix (v1.0.0)",
    "esmfold2": "ESMFold2.1",
    "pmgen": "PMGen",
    "crystal": "Crystal (PDB)",
    "crystal_asu2": "Crystal ASU Copy 2",
}
METHOD_COLORS = {
    "crystal": "#333333",
    "crystal_asu2": "#888888",
    "protenix": "#2563eb",  # Royal blue
    "esmfold2": "#ea580c",  # Warm orange
    "pmgen": "#059669",  # Emerald green
}
PYMOL_COLORS = {
    "crystal": [0.35, 0.35, 0.35],
    "protenix": [0.15, 0.39, 0.92],
    "esmfold2": [0.92, 0.35, 0.05],
    "pmgen": [0.02, 0.59, 0.41],
    "aid_wt": [0.75, 0.15, 0.65],
}

# Precomputed global aligner for mapping residues to canonical numbering
_ALIGNER = Align.PairwiseAligner()
_ALIGNER.mode = "global"
_ALIGNER.match_score = 2.0
_ALIGNER.mismatch_score = -5.0
_ALIGNER.open_gap_score = -10.0
_ALIGNER.extend_gap_score = -1.0


@dataclass
class PMHCModel:
    """Normalized pMHC structure mapped onto canonical Heavy (1-275), B2M (1-99), Peptide (1-9)."""

    target_id: str
    source: str  # crystal, crystal_asu2, protenix_v2, esmfold2, pmgen
    peptide_seq: str
    heavy_ca: np.ndarray  # [275, 3] float64 (NaN if missing)
    b2m_ca: np.ndarray | None  # [99, 3] or None
    pep_ca: np.ndarray  # [9, 3]
    heavy_res: dict[int, gemmi.Residue] = field(default_factory=dict)  # 1-indexed canonical
    b2m_res: dict[int, gemmi.Residue] = field(default_factory=dict)  # 1-indexed canonical
    pep_res: dict[int, gemmi.Residue] = field(default_factory=dict)  # 1-indexed canonical
    source_path: Path | None = None
    notes: list[str] = field(default_factory=list)


def _align_residues_to_canonical(
    residues: list[tuple[gemmi.Residue, str]],
    canon_seq: str,
) -> tuple[np.ndarray, dict[int, gemmi.Residue]]:
    """Map a list of (gemmi.Residue, 1-letter AA) onto canonical 1..len(canon_seq) indices."""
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


def _extract_polymer_residues(chain: gemmi.Chain) -> list[tuple[gemmi.Residue, str]]:
    poly = chain.get_polymer()
    out: list[tuple[gemmi.Residue, str]] = []
    for r in poly:
        ca = r.find_atom("CA", "*")
        if ca is None:
            continue
        info = gemmi.find_tabulated_residue(r.name)
        aa = info.one_letter_code.upper() if info.one_letter_code else "X"
        if aa == " ":
            aa = "X"
        out.append((r, aa))
    return out


def load_pmhc_structure(
    path: Path,
    target_id: str,
    source: str,
    peptide_seq: str,
    copy_index: int = 0,
) -> PMHCModel | None:
    """Parse any CIF or PDB pMHC structure and map chains to canonical Heavy/B2M/Peptide."""
    st = gemmi.read_structure(str(path))
    model = st[0]
    heavy_candidates: list[list[tuple[gemmi.Residue, str]]] = []
    b2m_candidates: list[list[tuple[gemmi.Residue, str]]] = []
    pep_candidates: list[list[tuple[gemmi.Residue, str]]] = []
    notes: list[str] = []

    for ch in model:
        res = _extract_polymer_residues(ch)
        if not res:
            continue
        seq = "".join(aa for _, aa in res)
        # Handle PMGen single-chain concatenation (Heavy + Peptide in one chain!)
        if len(res) == len(HLA_A0201_HEAVY) + len(peptide_seq) and seq.endswith(peptide_seq):
            heavy_candidates.append(res[: len(HLA_A0201_HEAVY)])
            pep_candidates.append(res[len(HLA_A0201_HEAVY) :])
            notes.append(f"Split single-chain {ch.name} ({len(res)} res) into Heavy+Peptide.")
            continue
        if len(res) >= 240 and ("GSHSM" in seq or "SHSMR" in seq):
            heavy_candidates.append(res)
        elif 90 <= len(res) <= 105 and "IQRTP" in seq:
            b2m_candidates.append(res)
        elif len(res) == len(peptide_seq) and seq == peptide_seq:
            pep_candidates.append(res)
        elif len(res) == len(peptide_seq):
            # Allow close match if modified residue e.g. MSE
            pep_candidates.append(res)

    if copy_index >= len(heavy_candidates) or copy_index >= len(pep_candidates):
        return None

    h_res_list = heavy_candidates[copy_index]
    p_res_list = pep_candidates[copy_index]
    b_res_list = b2m_candidates[copy_index] if copy_index < len(b2m_candidates) else None

    heavy_ca, heavy_map = _align_residues_to_canonical(h_res_list, HLA_A0201_HEAVY)
    pep_ca, pep_map = _align_residues_to_canonical(p_res_list, peptide_seq)
    if b_res_list is not None:
        b2m_ca, b2m_map = _align_residues_to_canonical(b_res_list, HUMAN_B2M)
    else:
        b2m_ca, b2m_map = None, {}

    return PMHCModel(
        target_id=target_id,
        source=source,
        peptide_seq=peptide_seq,
        heavy_ca=heavy_ca,
        b2m_ca=b2m_ca,
        pep_ca=pep_ca,
        heavy_res=heavy_map,
        b2m_res=b2m_map,
        pep_res=pep_map,
        source_path=path,
        notes=notes,
    )


def kabsch_transform(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal rigid transform (R, t) such that mobile @ R.T + t ≈ ref."""
    mask = np.isfinite(mobile).all(axis=1) & np.isfinite(ref).all(axis=1)
    P = mobile[mask]
    Q = ref[mask]
    if len(P) < 3:
        raise ValueError(f"Insufficient valid points for Kabsch alignment: {len(P)}")
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    H = (P - cP).T @ (Q - cQ)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cQ - cP @ R.T
    return R, t


def apply_transform(coords: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return coords @ R.T + t


def ca_rmsd(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (RMSD, per_residue_distance_array) over finite positions."""
    dists = np.linalg.norm(a - b, axis=1)
    valid = np.isfinite(dists)
    if not np.any(valid):
        return float("nan"), dists
    return float(np.sqrt(np.mean(dists[valid] ** 2))), dists


def self_aligned_ca_rmsd(mobile: np.ndarray, ref: np.ndarray) -> tuple[float, np.ndarray]:
    R, t = kabsch_transform(mobile, ref)
    return ca_rmsd(apply_transform(mobile, R, t), ref)


def peptide_heavy_atom_rmsd(
    mobile_res: dict[int, gemmi.Residue],
    ref_res: dict[int, gemmi.Residue],
    R: np.ndarray,
    t: np.ndarray,
) -> tuple[float, list[float]]:
    """Compute all-heavy-atom RMSD of peptide residues 1..9 in the groove-aligned frame."""
    all_sq: list[float] = []
    per_res: list[float] = []
    for pos in range(1, 10):
        rm = mobile_res.get(pos)
        rr = ref_res.get(pos)
        if rm is None or rr is None:
            per_res.append(float("nan"))
            continue
        # Match common non-H atom names (first altloc)
        atoms_m = {}
        for a in rm:
            if not a.is_hydrogen() and a.name not in atoms_m:
                atoms_m[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
        atoms_r = {}
        for a in rr:
            if not a.is_hydrogen() and a.name not in atoms_r:
                atoms_r[a.name] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
        common = sorted(set(atoms_m) & set(atoms_r))
        if not common:
            per_res.append(float("nan"))
            continue
        res_sq = []
        for name in common:
            pm = atoms_m[name] @ R.T + t
            pr = atoms_r[name]
            d2 = float(np.sum((pm - pr) ** 2))
            res_sq.append(d2)
            all_sq.append(d2)
        per_res.append(math.sqrt(sum(res_sq) / len(res_sq)))
    overall = math.sqrt(sum(all_sq) / len(all_sq)) if all_sq else float("nan")
    return overall, per_res


def write_normalized_aligned_cif(
    pmhc: PMHCModel,
    R: np.ndarray,
    t: np.ndarray,
    out_path: Path,
) -> None:
    """Write a clean, canonically numbered & groove-aligned mmCIF (Chains A, B, C)."""
    st = gemmi.Structure()
    st.name = f"{pmhc.target_id}_{pmhc.source}"
    model = gemmi.Model("1")

    def _add_chain(chain_id: str, res_map: dict[int, gemmi.Residue]) -> None:
        if not res_map:
            return
        ch = gemmi.Chain(chain_id)
        for num in sorted(res_map):
            orig = res_map[num]
            nr = gemmi.Residue()
            nr.name = orig.name
            nr.seqid = gemmi.SeqId(num, " ")
            nr.entity_type = gemmi.EntityType.Polymer
            seen_atoms: set[str] = set()
            for a in orig:
                if a.is_hydrogen() or a.name in seen_atoms:
                    continue
                seen_atoms.add(a.name)
                na = a.clone()
                na.altloc = "\0"
                p = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) @ R.T + t
                na.pos = gemmi.Position(float(p[0]), float(p[1]), float(p[2]))
                nr.add_atom(na)
            ch.add_residue(nr)
        model.add_chain(ch)

    _add_chain("A", pmhc.heavy_res)
    _add_chain("B", pmhc.b2m_res)
    _add_chain("C", pmhc.pep_res)
    st.add_model(model)
    st.setup_entities()
    st.assign_label_seq_id()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = st.make_mmcif_document()
    doc.write_file(str(out_path))


def geometry_sanity_checks(pmhc: PMHCModel) -> dict[str, Any]:
    """Check Cα-Cα peptide bond spacing, P1-P9 end-to-end span, and peptide-MHC steric clashes."""
    pep = pmhc.pep_ca
    ca_steps = [float(np.linalg.norm(pep[i + 1] - pep[i])) for i in range(8)]
    p1_p9_span = float(np.linalg.norm(pep[8] - pep[0]))

    # Check peptide-to-heavy-chain minimum heavy-atom distance (clashes < 2.0 Å)
    heavy_pts = []
    for r in pmhc.heavy_res.values():
        for a in r:
            if not a.is_hydrogen():
                heavy_pts.append([a.pos.x, a.pos.y, a.pos.z])
    heavy_arr = np.asarray(heavy_pts, dtype=np.float64)

    min_pep_mhc_dist = float("inf")
    n_clashes_20 = 0
    n_clashes_22 = 0
    for _pos, r in pmhc.pep_res.items():
        for a in r:
            if a.is_hydrogen():
                continue
            pt = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
            dists = np.linalg.norm(heavy_arr - pt, axis=1)
            dmin = float(dists.min())
            if dmin < min_pep_mhc_dist:
                min_pep_mhc_dist = dmin
            n_clashes_20 += int(np.sum(dists < 2.0))
            n_clashes_22 += int(np.sum(dists < 2.2))

    # Check P2 and P9 anchor distance to canonical pocket B (Tyr7, Met45) & pocket F (Tyr84, Thr143)
    p2_to_m45 = (
        float(np.linalg.norm(pep[1] - pmhc.heavy_ca[44]))
        if np.isfinite(pmhc.heavy_ca[44]).all()
        else float("nan")
    )
    p9_to_t143 = (
        float(np.linalg.norm(pep[8] - pmhc.heavy_ca[142]))
        if np.isfinite(pmhc.heavy_ca[142]).all()
        else float("nan")
    )

    bad_ca_steps = [(i + 1, round(d, 2)) for i, d in enumerate(ca_steps) if d < 2.7 or d > 4.2]

    return {
        "target_id": pmhc.target_id,
        "source": pmhc.source,
        "peptide": pmhc.peptide_seq,
        "p1_p9_ca_span_A": round(p1_p9_span, 2),
        "p2_to_M45_ca_A": round(p2_to_m45, 2),
        "p9_to_T143_ca_A": round(p9_to_t143, 2),
        "min_pep_mhc_heavy_dist_A": round(min_pep_mhc_dist, 2),
        "clashes_lt_2.0A": n_clashes_20,
        "clashes_lt_2.2A": n_clashes_22,
        "bad_pep_ca_steps": bad_ca_steps,
        "max_pep_ca_step_A": round(max(ca_steps), 2),
        "min_pep_ca_step_A": round(min(ca_steps), 2),
    }


def compare_pair(mobile: PMHCModel, ref: PMHCModel) -> dict[str, Any]:
    """Compare two pMHC models in groove-aligned (1-180) and per-chain self-aligned frames."""
    R_groove, t_groove = kabsch_transform(mobile.heavy_ca[:180], ref.heavy_ca[:180])

    h_mov_g = apply_transform(mobile.heavy_ca, R_groove, t_groove)
    p_mov_g = apply_transform(mobile.pep_ca, R_groove, t_groove)

    h_full_g_rmsd, h_full_g_per = ca_rmsd(h_mov_g, ref.heavy_ca)
    h_groove_rmsd, _ = ca_rmsd(h_mov_g[:180], ref.heavy_ca[:180])
    h_a3_g_rmsd, _ = ca_rmsd(h_mov_g[180:], ref.heavy_ca[180:])
    h_self_rmsd, h_self_per = self_aligned_ca_rmsd(mobile.heavy_ca, ref.heavy_ca)

    p_g_rmsd, p_g_per = ca_rmsd(p_mov_g, ref.pep_ca)
    p_p48_g_rmsd, _ = ca_rmsd(p_mov_g[3:8], ref.pep_ca[3:8])
    p_self_rmsd, p_self_per = self_aligned_ca_rmsd(mobile.pep_ca, ref.pep_ca)
    p_allatom_rmsd, p_allatom_per = peptide_heavy_atom_rmsd(
        mobile.pep_res, ref.pep_res, R_groove, t_groove
    )

    if mobile.b2m_ca is not None and ref.b2m_ca is not None:
        b_mov_g = apply_transform(mobile.b2m_ca, R_groove, t_groove)
        b_g_rmsd, b_g_per = ca_rmsd(b_mov_g, ref.b2m_ca)
        b_self_rmsd, b_self_per = self_aligned_ca_rmsd(mobile.b2m_ca, ref.b2m_ca)
    else:
        b_g_rmsd, b_g_per = float("nan"), np.full(99, np.nan)
        b_self_rmsd, b_self_per = float("nan"), np.full(99, np.nan)

    return {
        "R_groove": R_groove,
        "t_groove": t_groove,
        "heavy_full_groove_rmsd": h_full_g_rmsd,
        "heavy_self_rmsd": h_self_rmsd,
        "heavy_groove_1_180_rmsd": h_groove_rmsd,
        "heavy_alpha3_181_275_rmsd": h_a3_g_rmsd,
        "b2m_groove_rmsd": b_g_rmsd,
        "b2m_self_rmsd": b_self_rmsd,
        "peptide_groove_ca_rmsd": p_g_rmsd,
        "peptide_p4_p8_groove_ca_rmsd": p_p48_g_rmsd,
        "peptide_self_ca_rmsd": p_self_rmsd,
        "peptide_groove_heavy_atom_rmsd": p_allatom_rmsd,
        "per_res_heavy_groove": h_full_g_per,
        "per_res_heavy_self": h_self_per,
        "per_res_b2m_groove": b_g_per,
        "per_res_b2m_self": b_self_per,
        "per_res_pep_groove": p_g_per,
        "per_res_pep_self": p_self_per,
        "per_res_pep_heavy_atom": np.array(p_allatom_per, dtype=np.float64),
    }


def _plot_per_residue_triplet(
    title: str,
    peptide_seq: str,
    series: dict[str, dict[str, Any]],
    out_path: Path,
    subtitle: str = "",
    highlight_p8: bool = False,
) -> None:
    """3-panel per-residue Cα deviation figure: Heavy (1-275), B2M (1-99), Peptide (P1-P9)."""
    fig, axes = plt.subplots(
        1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [2.4, 1.35, 1.25]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: Heavy chain 1..275
    ax = axes[0]
    ax.axvspan(1, 90, color="#eef2ff", alpha=0.65, label="_nolegend_")
    ax.axvspan(91, 180, color="#f0fdf4", alpha=0.65, label="_nolegend_")
    ax.axvspan(181, 275, color="#fefce8", alpha=0.65, label="_nolegend_")
    ax.axvline(90.5, color="#cbd5e1", ls="--", lw=0.8)
    ax.axvline(180.5, color="#94a3b8", ls="--", lw=1.0)
    x_h = np.arange(1, 276)
    max_h = 1.0
    for key, s in series.items():
        y = s["per_res_heavy_groove"]
        max_h = max(max_h, float(np.nanmax(y)) if np.any(np.isfinite(y)) else 1.0)
        ls = "--" if "asu" in key else "-"
        lw = 1.3 if "asu" in key else 1.7
        ax.plot(x_h, y, label=s["label"], color=s["color"], ls=ls, lw=lw, alpha=0.9)
    ax.set_xlim(1, 275)
    ax.set_ylim(0, max(3.5, max_h * 1.15))
    ax.text(
        45,
        ax.get_ylim()[1] * 0.93,
        r"$\alpha_1$ (1–90)",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    ax.text(
        135,
        ax.get_ylim()[1] * 0.93,
        r"$\alpha_2$ (91–180)",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    ax.text(
        228,
        ax.get_ylim()[1] * 0.93,
        r"$\alpha_3$ (181–275)",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    ax.set_title("Heavy Chain (HLA-A*02:01, groove-aligned)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Residue Index (1–275)", fontsize=9.5)
    ax.set_ylabel("Cα Deviation (Å)", fontsize=9.5)
    ax.grid(True, alpha=0.25)

    # Panel B: B2M light chain 1..99
    ax = axes[1]
    x_b = np.arange(1, 100)
    max_b = 1.0
    has_any_b2m = False
    for key, s in series.items():
        y = s["per_res_b2m_groove"]
        if np.any(np.isfinite(y)):
            has_any_b2m = True
            max_b = max(max_b, float(np.nanmax(y)))
            ls = "--" if "asu" in key else "-"
            lw = 1.3 if "asu" in key else 1.7
            ax.plot(x_b, y, label=s["label"], color=s["color"], ls=ls, lw=lw, alpha=0.9)
    ax.set_xlim(1, 99)
    ax.set_ylim(0, max(3.5, max_b * 1.15))
    if not has_any_b2m:
        ax.text(50, 1.7, "B2M not modeled", ha="center", va="center", fontsize=10, color="#64748b")
    else:
        ax.text(
            0.03,
            0.94,
            "PMGen omits B2M (N/A)",
            transform=ax.transAxes,
            fontsize=8,
            color="#64748b",
            va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.85),
        )
    ax.set_title("Light Chain (B2M, groove-aligned)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Residue Index (1–99)", fontsize=9.5)
    ax.set_ylabel("Cα Deviation (Å)", fontsize=9.5)
    ax.grid(True, alpha=0.25)

    # Panel C: Peptide P1..P9
    ax = axes[2]
    x_p = np.arange(1, 10)
    ax.axvspan(3.6, 8.4, color="#fff7ed", alpha=0.8, label="_nolegend_")
    if highlight_p8:
        ax.axvspan(7.6, 8.4, color="#fce7f3", alpha=0.95, label="_nolegend_")
    max_p = 1.0
    for key, s in series.items():
        y = s["per_res_pep_groove"]
        max_p = max(max_p, float(np.nanmax(y)) if np.any(np.isfinite(y)) else 1.0)
        ls = "--" if "asu" in key else "-"
        lw = 1.5 if "asu" in key else 2.1
        mk = "s" if "asu" in key else "o"
        ax.plot(
            x_p, y, label=s["label"], color=s["color"], ls=ls, lw=lw, marker=mk, ms=5, alpha=0.92
        )
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0, max(2.0, max_p * 1.2))
    ax.set_xticks(x_p)
    xtick_labels = [f"P{i}\n{aa}" for i, aa in enumerate(peptide_seq, 1)]
    if highlight_p8:
        xtick_labels[7] = "P8\nF/S*"
    ax.set_xticklabels(xtick_labels, fontsize=8.5)
    ax.text(
        6.0, ax.get_ylim()[1] * 0.93, "TCR-facing (P4–P8)", ha="center", fontsize=8, color="#9a3412"
    )
    ax.set_title(f"Peptide ({peptide_seq}, groove-aligned)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Peptide Position", fontsize=9.5)
    ax.set_ylabel("Cα Deviation (Å)", fontsize=9.5)
    ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=min(4, len(labels)),
        frameon=True,
        fontsize=9,
    )
    fig.suptitle(
        f"{title}" + (f" — {subtitle}" if subtitle else ""), fontsize=12, fontweight="bold", y=1.06
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_pymol_alignment_panel(
    out_png: Path,
    title: str,
    entries: list[dict[str, Any]],  # [{"name", "cif", "color", "label", "is_ref"}]
    highlight_p8: bool = False,
) -> None:
    """Render a crisp 3-view ray-traced PyMOL structural alignment panel PNG."""
    global _PYMOL_STARTED
    import pymol
    from pymol import cmd

    if not _PYMOL_STARTED:
        pymol.finish_launching(["pymol", "-cq"])
        _PYMOL_STARTED = True

    tmp_dir = ALIGN_PNG_DIR / "_tmp_views"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    n_threads = max(2, min(8, os.cpu_count() or 4))

    def _setup_scene() -> None:
        cmd.reinitialize()
        cmd.set("max_threads", n_threads)
        cmd.bg_color("white")
        cmd.set("ray_opaque_background", 1)
        cmd.set("antialias", 1)
        cmd.set("ray_trace_mode", 1)
        cmd.set("ray_shadows", 0)
        cmd.set("transparency_mode", 2)
        cmd.set("cartoon_sampling", 7)
        cmd.set("stick_quality", 8)
        cmd.set("ambient", 0.35)
        cmd.set("direct", 0.65)
        cmd.set("specular", 0.15)
        cmd.set("cartoon_fancy_helices", 1)
        cmd.set("cartoon_smooth_loops", 1)
        cmd.set("stick_radius", 0.18)
        cmd.set("depth_cue", 0)

        for _i, ent in enumerate(entries):
            obj = ent["name"]
            cmd.load(str(ent["cif"]), obj)
            cname = f"col_{obj}"
            cmd.set_color(cname, ent["color"])
            cmd.hide("everything", obj)
            cmd.color(cname, obj)

    # View 1: Full pMHC complex (Heavy + B2M + Peptide)
    _setup_scene()
    for ent in entries:
        obj = ent["name"]
        cmd.show("cartoon", f"{obj} and (chain A or chain B)")
        cmd.set(
            "cartoon_transparency",
            0.25 if not ent.get("is_ref") else 0.0,
            f"{obj} and (chain A or chain B)",
        )
        cmd.show("sticks", f"{obj} and chain C")
        cmd.show("cartoon", f"{obj} and chain C")
    cmd.orient(f"{entries[0]['name']} and (chain A or chain B)")
    cmd.zoom("all", buffer=2.5)
    v1 = tmp_dir / f"{out_png.stem}_full.png"
    cmd.ray(720, 660)
    cmd.png(str(v1), dpi=200)

    # View 2: Top-down TCR-eye view of peptide-binding groove (α1/α2 helices + peptide sticks)
    _setup_scene()
    for i, ent in enumerate(entries):
        obj = ent["name"]
        if i == 0:
            cmd.show("cartoon", f"{obj} and chain A and resi 1-180")
            cmd.set("cartoon_transparency", 0.68, f"{obj} and chain A")
            cmd.color("gray80", f"{obj} and chain A")
        cmd.show("cartoon", f"{obj} and chain C")
        cmd.show("sticks", f"{obj} and chain C")
        cmd.color(f"col_{obj}", f"{obj} and chain C")
        if highlight_p8:
            cmd.set("stick_radius", 0.26, f"{obj} and chain C and resi 8")
    cmd.orient(f"{entries[0]['name']} and chain C")
    cmd.zoom(f"{entries[0]['name']} and chain C", buffer=5.5)
    v2 = tmp_dir / f"{out_png.stem}_top.png"
    cmd.ray(720, 660)
    cmd.png(str(v2), dpi=200)

    # View 3: Side-profile view along the peptide (90° rotation around X)
    cmd.turn("x", 90)
    cmd.zoom(f"{entries[0]['name']} and chain C", buffer=4.8)
    v3 = tmp_dir / f"{out_png.stem}_side.png"
    cmd.ray(720, 660)
    cmd.png(str(v3), dpi=200)

    # Compose 3 panels + header + color legend with PIL
    im1, im2, im3 = Image.open(v1), Image.open(v2), Image.open(v3)
    w, h = im1.size
    header_h = 105
    sub_h = 36
    canvas = Image.new("RGB", (w * 3, h + header_h + sub_h), "white")
    canvas.paste(im1, (0, header_h + sub_h))
    canvas.paste(im2, (w, header_h + sub_h))
    canvas.paste(im3, (w * 2, header_h + sub_h))

    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_leg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except Exception:
        font_title = font_sub = font_leg = ImageFont.load_default()

    draw.text((24, 14), title, fill=(20, 20, 20), font=font_title)

    # Draw color legend pills
    lx = 24
    ly = 60
    for ent in entries:
        rgb = tuple(int(c * 255) for c in ent["color"])
        draw.rectangle([lx, ly + 3, lx + 22, ly + 23], fill=rgb, outline=(50, 50, 50))
        lbl = ent["label"]
        draw.text((lx + 30, ly + 1), lbl, fill=(30, 30, 30), font=font_leg)
        bbox = draw.textbbox((0, 0), lbl, font=font_leg)
        lx += (bbox[2] - bbox[0]) + 56

    panel_titles = [
        "A. Full pMHC Complex (Heavy + B2M + Peptide)",
        "B. Peptide Groove View (α1/α2 + Peptide Sticks)",
        "C. Side Profile (90° — Bulge & Anchor Burial)",
    ]
    for idx, pt in enumerate(panel_titles):
        draw.text((idx * w + 20, header_h + 6), pt, fill=(55, 65, 81), font=font_sub)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"  [PyMOL] Rendered {out_png.name}", flush=True)


def write_chimerax_script(
    script_path: Path,
    entries: list[dict[str, Any]],  # [{"rel_cif", "hex", "label", "is_ref"}]
    highlight_p8: bool = False,
) -> None:
    """Write a self-contained ChimeraX .cxc script with relative paths and color styling."""
    lines = [
        "# ChimeraX alignment visualization script",
        "# Open directly in UCSF ChimeraX: File -> Open -> <this .cxc file>",
        "close all",
        "set bgColor white",
        "lighting soft",
        "graphics silhouettes true",
    ]
    for idx, ent in enumerate(entries, start=1):
        lines.append(f"open {ent['rel_cif']}")
        lines.append(f"color #{idx} {ent['hex']}")
        if idx > 1:
            # Models are already pre-superposed on canonical Heavy 1-180,
            # but we leave them in exact saved frame so visual matches quantitative RMSD.
            pass
        lines.append(f"hide #{idx} atoms")
        lines.append(f"cartoon #{idx}")
        if idx == 1:
            lines.append(f"transparency #{idx}/A,B 45 cartoons")
        else:
            lines.append(f"transparency #{idx}/A,B 65 cartoons")
        lines.append(f"show #{idx}/C atoms")
        lines.append(f"style #{idx}/C stick")
        if highlight_p8:
            lines.append(f"size #{idx}/C:8 stickRadius 0.28")
    lines.extend(
        [
            "view #1/C",
            "zoom 0.65",
            "# Tip: run 'view #1' to zoom out to full Heavy + B2M + Peptide complex.",
            "# Tip: run 'hide #2-4/A,B cartoons' to inspect peptide sticks in #1's groove.",
        ]
    )
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for d in (FIG_DIR, ALIGN_PNG_DIR, CHIMERAX_DIR, ALIGNED_CIF_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load all empirical PDBs and predicted models
    empirical: dict[str, PMHCModel] = {}
    empirical_asu2: dict[str, PMHCModel] = {}
    preds: dict[str, dict[str, PMHCModel]] = {m: {} for m in METHODS}

    for t in PMHC_TARGETS:
        tid = t["id"]
        pep = t["peptide"]
        if t["pdb_id"]:
            cif_path = EMPIRICAL_DIR / f"{t['pdb_id']}.cif"
            m1 = load_pmhc_structure(cif_path, tid, "crystal", pep, copy_index=0)
            assert m1 is not None, f"Failed to parse empirical {cif_path}"
            empirical[tid] = m1
            m2 = load_pmhc_structure(cif_path, tid, "crystal_asu2", pep, copy_index=1)
            if m2 is not None:
                empirical_asu2[tid] = m2

        for m in METHODS:
            ext = "pdb" if m == "pmgen" else "cif"
            p_path = PRED_DIR / m / f"{tid}.{ext}"
            if p_path.exists():
                pm = load_pmhc_structure(p_path, tid, m, pep, copy_index=0)
                if pm is not None:
                    preds[m][tid] = pm
                else:
                    print(f"[WARN] Could not parse {p_path}")
            else:
                print(f"[WARN] Missing prediction file: {p_path}")

    # Canonical reference frame: 7ZUC crystal Copy 1 (common visual orientation for all targets)
    global_ref = empirical["7ZUC"]

    # 2. Save geometry sanity checks across all models
    sanity_rows = []
    for m in empirical.values():
        sanity_rows.append(geometry_sanity_checks(m))
    for m in METHODS:
        for pm in preds[m].values():
            sanity_rows.append(geometry_sanity_checks(pm))
    sanity_df = pd.DataFrame(sanity_rows)
    sanity_df.to_csv(METRICS_DIR / "geometry_sanity_checks.csv", index=False)

    # 3. Empirical control comparisons (Controls vs Crystal)
    control_targets = [t for t in PMHC_TARGETS if t["category"] == "empirical_control"]
    control_rows: list[dict[str, Any]] = []
    per_res_control_records: list[dict[str, Any]] = []

    grid_data: dict[str, dict[str, Any]] = {}

    for t in control_targets:
        tid = t["id"]
        pep = t["peptide"]
        ref = empirical[tid]
        # Transform ref to global_ref frame for consistent visual orientation
        R_ref_glob, t_ref_glob = kabsch_transform(ref.heavy_ca[:180], global_ref.heavy_ca[:180])
        ref_cif_out = ALIGNED_CIF_DIR / tid / f"{tid}_crystal.cif"
        write_normalized_aligned_cif(ref, R_ref_glob, t_ref_glob, ref_cif_out)

        plot_series: dict[str, dict[str, Any]] = {}
        pymol_entries = [
            {
                "name": f"{tid}_crystal",
                "cif": ref_cif_out,
                "color": PYMOL_COLORS["crystal"],
                "hex": METHOD_COLORS["crystal"],
                "rel_cif": f"aligned_structures/{tid}/{tid}_crystal.cif",
                "label": f"Crystal ({tid}, {t['resolution_angstrom']} Å)",
                "is_ref": True,
            }
        ]

        # ASU Copy 2 baseline if present
        if tid in empirical_asu2:
            asu_cmp = compare_pair(empirical_asu2[tid], ref)
            control_rows.append(
                {
                    "target_id": tid,
                    "peptide": pep,
                    "release_date": t["release_date"],
                    "post_2021": t["release_date"] > "2021-09-30",
                    "resolution_A": t["resolution_angstrom"],
                    "method": "crystal_asu2",
                    "method_label": METHOD_LABELS["crystal_asu2"],
                    "heavy_full_groove_rmsd": round(asu_cmp["heavy_full_groove_rmsd"], 4),
                    "heavy_self_rmsd": round(asu_cmp["heavy_self_rmsd"], 4),
                    "heavy_groove_1_180_rmsd": round(asu_cmp["heavy_groove_1_180_rmsd"], 4),
                    "heavy_alpha3_181_275_rmsd": round(asu_cmp["heavy_alpha3_181_275_rmsd"], 4),
                    "b2m_groove_rmsd": round(asu_cmp["b2m_groove_rmsd"], 4),
                    "b2m_self_rmsd": round(asu_cmp["b2m_self_rmsd"], 4),
                    "peptide_groove_ca_rmsd": round(asu_cmp["peptide_groove_ca_rmsd"], 4),
                    "peptide_p4_p8_groove_ca_rmsd": round(
                        asu_cmp["peptide_p4_p8_groove_ca_rmsd"], 4
                    ),
                    "peptide_self_ca_rmsd": round(asu_cmp["peptide_self_ca_rmsd"], 4),
                    "peptide_groove_heavy_atom_rmsd": round(
                        asu_cmp["peptide_groove_heavy_atom_rmsd"], 4
                    ),
                }
            )
            plot_series["crystal_asu2"] = {
                "label": f"Crystal ASU Copy 2 (Pep {asu_cmp['peptide_groove_ca_rmsd']:.2f} Å)",
                "color": METHOD_COLORS["crystal_asu2"],
                **asu_cmp,
            }

        for m in METHODS:
            if tid not in preds[m]:
                continue
            pm = preds[m][tid]
            cmp_res = compare_pair(pm, ref)

            # Also check vs ASU Copy 2 if available; keep Copy 1 primary and record Copy 2 RMSD
            pep_rmsd_asu2 = float("nan")
            if tid in empirical_asu2:
                pep_rmsd_asu2 = compare_pair(pm, empirical_asu2[tid])["peptide_groove_ca_rmsd"]

            control_rows.append(
                {
                    "target_id": tid,
                    "peptide": pep,
                    "release_date": t["release_date"],
                    "post_2021": t["release_date"] > "2021-09-30",
                    "resolution_A": t["resolution_angstrom"],
                    "method": m,
                    "method_label": METHOD_LABELS[m],
                    "heavy_full_groove_rmsd": round(cmp_res["heavy_full_groove_rmsd"], 4),
                    "heavy_self_rmsd": round(cmp_res["heavy_self_rmsd"], 4),
                    "heavy_groove_1_180_rmsd": round(cmp_res["heavy_groove_1_180_rmsd"], 4),
                    "heavy_alpha3_181_275_rmsd": round(cmp_res["heavy_alpha3_181_275_rmsd"], 4),
                    "b2m_groove_rmsd": round(cmp_res["b2m_groove_rmsd"], 4)
                    if np.isfinite(cmp_res["b2m_groove_rmsd"])
                    else np.nan,
                    "b2m_self_rmsd": round(cmp_res["b2m_self_rmsd"], 4)
                    if np.isfinite(cmp_res["b2m_self_rmsd"])
                    else np.nan,
                    "peptide_groove_ca_rmsd": round(cmp_res["peptide_groove_ca_rmsd"], 4),
                    "peptide_groove_ca_rmsd_asu2": round(pep_rmsd_asu2, 4)
                    if np.isfinite(pep_rmsd_asu2)
                    else np.nan,
                    "peptide_p4_p8_groove_ca_rmsd": round(
                        cmp_res["peptide_p4_p8_groove_ca_rmsd"], 4
                    ),
                    "peptide_self_ca_rmsd": round(cmp_res["peptide_self_ca_rmsd"], 4),
                    "peptide_groove_heavy_atom_rmsd": round(
                        cmp_res["peptide_groove_heavy_atom_rmsd"], 4
                    ),
                }
            )

            # Save per-residue CSV rows
            for chain_name, arr in [
                ("Heavy", cmp_res["per_res_heavy_groove"]),
                ("B2M", cmp_res["per_res_b2m_groove"]),
                ("Peptide", cmp_res["per_res_pep_groove"]),
            ]:
                for r_idx, dist in enumerate(arr, 1):
                    if np.isfinite(dist):
                        per_res_control_records.append(
                            {
                                "target_id": tid,
                                "method": m,
                                "chain": chain_name,
                                "res_idx": r_idx,
                                "ca_dist_A": round(float(dist), 4),
                            }
                        )

            plot_series[m] = {
                "label": f"{METHOD_LABELS[m]} (Pep {cmp_res['peptide_groove_ca_rmsd']:.2f} Å)",
                "color": METHOD_COLORS[m],
                **cmp_res,
            }

            # Save aligned CIF in global_ref frame (pm -> ref -> global_ref)
            R_pm_glob = R_ref_glob @ cmp_res["R_groove"]
            t_pm_glob = cmp_res["t_groove"] @ R_ref_glob.T + t_ref_glob
            out_cif = ALIGNED_CIF_DIR / tid / f"{tid}_{m}.cif"
            write_normalized_aligned_cif(pm, R_pm_glob, t_pm_glob, out_cif)
            pymol_entries.append(
                {
                    "name": f"{tid}_{m}",
                    "cif": out_cif,
                    "color": PYMOL_COLORS[m],
                    "hex": METHOD_COLORS[m],
                    "rel_cif": f"aligned_structures/{tid}/{tid}_{m}.cif",
                    "label": f"{METHOD_LABELS[m]} ({cmp_res['peptide_groove_ca_rmsd']:.2f} Å)",
                    "is_ref": False,
                }
            )

        grid_data[tid] = {"peptide": pep, "meta": t, "series": plot_series}

        # Plot per-residue RMSD for this empirical control
        cutoff_tag = "POST-2021 CUTOFF" if t["release_date"] > "2021-09-30" else "pre-2021"
        _plot_per_residue_triplet(
            title=f"Empirical Control {tid} ({pep}) vs Predictions",
            subtitle=(
                f"{t['resolution_angstrom']} Å X-ray, "
                f"released {t['release_date']} [{cutoff_tag}]"
            ),
            peptide_seq=pep,
            series=plot_series,
            out_path=FIG_DIR / f"fig02_per_residue_control_{tid}.png",
        )

        # Render PyMOL 3-view alignment PNG + ChimeraX script
        render_pymol_alignment_panel(
            out_png=ALIGN_PNG_DIR / f"align_control_{tid}.png",
            title=f"Control {tid} ({pep}) — Crystal vs Predicted pMHC Alignments [{cutoff_tag}]",
            entries=pymol_entries,
        )
        write_chimerax_script(CHIMERAX_DIR / f"align_{tid}.cxc", pymol_entries)

    controls_df = pd.DataFrame(control_rows)
    controls_df.to_csv(METRICS_DIR / "controls_rmsd_summary.csv", index=False)
    pd.DataFrame(per_res_control_records).to_csv(
        METRICS_DIR / "controls_per_residue_ca.csv", index=False
    )

    # 4. Summary figure across all 6 empirical controls
    _plot_controls_summary(controls_df, FIG_DIR / "fig01_controls_summary_rmsd.png")
    _plot_controls_grid(grid_data, FIG_DIR / "fig03_per_residue_controls_grid.png")

    # 5. Targets (YLS, AID, AID_WT): align on global_ref, save ChimeraX, PyMOL, & cross-method RMSD
    unseen_ids = ["YLS", "AID", "AID_WT"]
    target_meta_map = {t["id"]: t for t in PMHC_TARGETS}
    cross_rows: list[dict[str, Any]] = []
    cross_plot_data: dict[str, dict[str, Any]] = {}

    for tid in unseen_ids:
        pep = target_meta_map[tid]["peptide"]
        pymol_entries = []
        for m in METHODS:
            if tid not in preds[m]:
                continue
            pm = preds[m][tid]
            R_g, t_g = kabsch_transform(pm.heavy_ca[:180], global_ref.heavy_ca[:180])
            out_cif = ALIGNED_CIF_DIR / tid / f"{tid}_{m}.cif"
            write_normalized_aligned_cif(pm, R_g, t_g, out_cif)
            pymol_entries.append(
                {
                    "name": f"{tid}_{m}",
                    "cif": out_cif,
                    "color": PYMOL_COLORS[m],
                    "hex": METHOD_COLORS[m],
                    "rel_cif": f"aligned_structures/{tid}/{tid}_{m}.cif",
                    "label": METHOD_LABELS[m],
                    "is_ref": (m == "protenix"),
                }
            )
        render_pymol_alignment_panel(
            out_png=ALIGN_PNG_DIR / f"align_target_{tid}.png",
            title=f"Target {tid} ({pep}) — Cross-Method pMHC Structural Alignment",
            entries=pymol_entries,
        )
        write_chimerax_script(CHIMERAX_DIR / f"align_{tid}.cxc", pymol_entries)

        # Pairwise cross-method comparisons
        pair_series: dict[str, dict[str, Any]] = {}
        pairs = [
            ("protenix", "esmfold2", "#7c3aed"),  # Purple
            ("protenix", "pmgen", "#0891b2"),  # Cyan
            ("esmfold2", "pmgen", "#d97706"),  # Amber
        ]
        for m1, m2, col in pairs:
            if tid not in preds[m1] or tid not in preds[m2]:
                continue
            c = compare_pair(preds[m2][tid], preds[m1][tid])
            pkey = f"{m1}_vs_{m2}"
            cross_rows.append(
                {
                    "target_id": tid,
                    "peptide": pep,
                    "pair": f"{METHOD_LABELS[m1]} vs {METHOD_LABELS[m2]}",
                    "heavy_full_groove_rmsd": round(c["heavy_full_groove_rmsd"], 4),
                    "heavy_groove_1_180_rmsd": round(c["heavy_groove_1_180_rmsd"], 4),
                    "heavy_alpha3_181_275_rmsd": round(c["heavy_alpha3_181_275_rmsd"], 4),
                    "b2m_groove_rmsd": round(c["b2m_groove_rmsd"], 4)
                    if np.isfinite(c["b2m_groove_rmsd"])
                    else np.nan,
                    "b2m_self_rmsd": round(c["b2m_self_rmsd"], 4)
                    if np.isfinite(c["b2m_self_rmsd"])
                    else np.nan,
                    "peptide_groove_ca_rmsd": round(c["peptide_groove_ca_rmsd"], 4),
                    "peptide_p4_p8_groove_ca_rmsd": round(c["peptide_p4_p8_groove_ca_rmsd"], 4),
                    "peptide_groove_heavy_atom_rmsd": round(c["peptide_groove_heavy_atom_rmsd"], 4),
                }
            )
            pair_series[pkey] = {
                "label": (
                    f"{METHOD_LABELS[m1]} vs {METHOD_LABELS[m2]} "
                    f"(Pep {c['peptide_groove_ca_rmsd']:.2f} Å)"
                ),
                "color": col,
                **c,
            }
        cross_plot_data[tid] = {"peptide": pep, "series": pair_series}
        _plot_per_residue_triplet(
            title=f"Cross-Method Structural Agreement — {tid} ({pep})",
            peptide_seq=pep,
            series=pair_series,
            out_path=FIG_DIR / f"fig05_cross_method_{tid}.png",
        )

    pd.DataFrame(cross_rows).to_csv(METRICS_DIR / "targets_cross_method_rmsd.csv", index=False)

    # 6. AID (AIDAALTFV) vs 1-substitution-away control AID_WT (AIDAALTSV)
    aid_wt_rows: list[dict[str, Any]] = []
    aid_wt_series: dict[str, dict[str, Any]] = {}
    for m in METHODS:
        if "AID" not in preds[m] or "AID_WT" not in preds[m]:
            continue
        pm_aid = preds[m]["AID"]
        pm_wt = preds[m]["AID_WT"]
        c = compare_pair(pm_wt, pm_aid)
        aid_wt_rows.append(
            {
                "method": m,
                "method_label": METHOD_LABELS[m],
                "heavy_full_groove_rmsd": round(c["heavy_full_groove_rmsd"], 4),
                "heavy_groove_1_180_rmsd": round(c["heavy_groove_1_180_rmsd"], 4),
                "heavy_alpha3_181_275_rmsd": round(c["heavy_alpha3_181_275_rmsd"], 4),
                "b2m_groove_rmsd": round(c["b2m_groove_rmsd"], 4)
                if np.isfinite(c["b2m_groove_rmsd"])
                else np.nan,
                "b2m_self_rmsd": round(c["b2m_self_rmsd"], 4)
                if np.isfinite(c["b2m_self_rmsd"])
                else np.nan,
                "peptide_groove_ca_rmsd": round(c["peptide_groove_ca_rmsd"], 4),
                "peptide_p4_p8_groove_ca_rmsd": round(c["peptide_p4_p8_groove_ca_rmsd"], 4),
                "p8_ca_shift_A": round(float(c["per_res_pep_groove"][7]), 4),
                "max_pep_ca_shift_A": round(float(np.nanmax(c["per_res_pep_groove"])), 4),
                "max_pep_shift_pos": int(np.nanargmax(c["per_res_pep_groove"])) + 1,
                "per_pos_pep_ca_A": [round(float(x), 3) for x in c["per_res_pep_groove"]],
            }
        )
        aid_wt_series[m] = {
            "label": (
                f"{METHOD_LABELS[m]} (Pep {c['peptide_groove_ca_rmsd']:.2f} Å, "
                f"P8={c['per_res_pep_groove'][7]:.2f} Å)"
            ),
            "color": METHOD_COLORS[m],
            **c,
        }

        # Per-method AID vs AID_WT PyMOL alignment PNG + ChimeraX script
        entries_pair = [
            {
                "name": f"AID_{m}",
                "cif": ALIGNED_CIF_DIR / "AID" / f"AID_{m}.cif",
                "color": PYMOL_COLORS[m],
                "hex": METHOD_COLORS[m],
                "rel_cif": f"aligned_structures/AID/AID_{m}.cif",
                "label": f"{METHOD_LABELS[m]} AID (AIDAALTFV, P8=Phe)",
                "is_ref": True,
            },
            {
                "name": f"AID_WT_{m}",
                "cif": ALIGNED_CIF_DIR / "AID_WT" / f"AID_WT_{m}.cif",
                "color": PYMOL_COLORS["aid_wt"],
                "hex": "#bf26a6",
                "rel_cif": f"aligned_structures/AID_WT/AID_WT_{m}.cif",
                "label": f"{METHOD_LABELS[m]} AID_WT (AIDAALTSV, P8=Ser)",
                "is_ref": False,
            },
        ]
        render_pymol_alignment_panel(
            out_png=ALIGN_PNG_DIR / f"align_AID_vs_AID_WT_{m}.png",
            title=f"AID (AIDAALTFV) vs NUP210 WT (AIDAALTSV) — {METHOD_LABELS[m]} [P8 Phe→Ser]",
            entries=entries_pair,
            highlight_p8=True,
        )
        write_chimerax_script(
            CHIMERAX_DIR / f"align_AID_vs_AID_WT_{m}.cxc", entries_pair, highlight_p8=True
        )

    pd.DataFrame(aid_wt_rows).to_csv(METRICS_DIR / "aid_vs_aid_wt_rmsd.csv", index=False)

    _plot_per_residue_triplet(
        title="Target AID (AIDAALTFV) vs 1-Substitution Control AID_WT (AIDAALTSV)",
        subtitle="NUP210 P8 F→S structural perturbation per residue across all 3 methods",
        peptide_seq="AIDAALTFV",
        series=aid_wt_series,
        out_path=FIG_DIR / "fig04_AID_vs_AID_WT_per_residue.png",
        highlight_p8=True,
    )

    # 7. Runtime & Cost comparison plot
    _plot_runtime_and_cost(controls_df, FIG_DIR / "fig06_runtime_cost_tradeoff.png")

    # 8. Write ChimeraX README
    (CHIMERAX_DIR / "README.txt").write_text(
        "UCSF ChimeraX Structural Alignment Files\n"
        "========================================\n\n"
        "All structures in `aligned_structures/` have been normalized to canonical chain IDs:\n"
        "  Chain A: HLA-A*02:01 heavy chain (residues 1-275)\n"
        "  Chain B: Human B2M light chain (residues 1-99; omitted by PMGen)\n"
        "  Chain C: 9-mer peptide ligand (residues 1-9)\n\n"
        "All models are pre-superposed onto the canonical HLA-A*02:01 peptide-binding groove\n"
        "(Heavy chain alpha1/alpha2, residues 1-180).\n\n"
        "How to inspect in ChimeraX:\n"
        "  Open any `.cxc` script directly from this directory (File -> Open -> align_*.cxc),\n"
        "  or from terminal: `chimerax align_9X7U.cxc`\n\n"
        "Color scheme:\n"
        "  Dark gray (#333333): Empirical Crystal Structure (PDB)\n"
        "  Blue      (#2563eb): Protenix (v1.0.0)\n"
        "  Orange    (#ea580c): ESMFold2.1\n"
        "  Green     (#059669): PMGen\n"
        "  Magenta   (#bf26a6): AID_WT (AIDAALTSV) in AID vs AID_WT comparisons\n",
        encoding="utf-8",
    )

    # Clean temp views
    tmp_dir = ALIGN_PNG_DIR / "_tmp_views"
    if tmp_dir.exists():
        for p in tmp_dir.glob("*.png"):
            p.unlink()
        tmp_dir.rmdir()

    print("Analysis complete! Summary outputs written to:", RESULTS_DIR)


def _plot_controls_summary(df: pd.DataFrame, out_path: Path) -> None:
    """Multi-panel benchmark summary plot across the 6 empirical controls."""
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.2))
    fig.patch.set_facecolor("white")

    # Order PDBs: pre-2021 first, then post-2021 (7ZUC, 9X7U) highlighted
    pdb_order = ["1QEW", "3I6G", "3REW", "6EWC", "7ZUC", "9X7U"]
    x = np.arange(len(pdb_order))
    width = 0.21

    panels = [
        ("heavy_full_groove_rmsd", "Heavy Chain (1–275)\nGroove-Aligned Cα RMSD (Å)"),
        ("b2m_groove_rmsd", "Light Chain (B2M, 1–99)\nGroove-Aligned Cα RMSD (Å)"),
        ("peptide_groove_ca_rmsd", "Peptide (P1–P9)\nGroove-Aligned Cα RMSD (Å)"),
        ("peptide_groove_heavy_atom_rmsd", "Peptide (P1–P9)\nAll Heavy-Atom RMSD (Å)"),
    ]

    method_list = ["protenix", "esmfold2", "pmgen", "crystal_asu2"]
    for ax, (col, title) in zip(axes, panels, strict=False):
        # Shade post-2021 cutoff columns (7ZUC, 9X7U)
        ax.axvspan(3.5, 5.6, color="#fef2f2", alpha=0.85, zorder=0)
        for idx, m in enumerate(method_list):
            vals = []
            for pdb in pdb_order:
                sub = df[(df["target_id"] == pdb) & (df["method"] == m)]
                vals.append(float(sub[col].iloc[0]) if len(sub) > 0 else np.nan)
            offset = (idx - 1.5) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=METHOD_COLORS[m],
                label=METHOD_LABELS[m],
                alpha=0.9 if m != "crystal_asu2" else 0.55,
                edgecolor="white",
                zorder=3,
            )
            for b, v in zip(bars, vals, strict=False):
                if np.isfinite(v):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        v + 0.04,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.3,
                        rotation=90,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                "1QEW\n(2003)",
                "3I6G\n(2010)",
                "3REW\n(2012)",
                "6EWC*\n(2018)",
                "7ZUC\n(2023)",
                "9X7U\n(2026)",
            ],
            fontsize=8.3,
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("RMSD (Å)", fontsize=9)
        ax.grid(axis="y", alpha=0.25, zorder=0)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.18)
        ax.text(
            4.5,
            ax.get_ylim()[1] * 0.93,
            "Post-2021\ncutoff",
            ha="center",
            va="top",
            fontsize=7.5,
            color="#b91c1c",
            fontweight="bold",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(
        "pMHC Empirical Benchmark: Per-Chain RMSD Across 6 HLA-A*02:01 Crystal Structures "
        "(*6EWC co-crystallized with LILRB1)",
        fontsize=12,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_controls_grid(grid_data: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Compact 6x3 master grid showing per-residue Cα deviation for all 6 controls."""
    pdb_order = ["1QEW", "3I6G", "3REW", "6EWC", "7ZUC", "9X7U"]
    fig, axes = plt.subplots(6, 3, figsize=(16, 17), gridspec_kw={"width_ratios": [2.4, 1.3, 1.3]})
    fig.patch.set_facecolor("white")

    for r_idx, pdb in enumerate(pdb_order):
        d = grid_data[pdb]
        pep = d["peptide"]
        rel = d["meta"]["release_date"]
        tag = "POST-2021" if rel > "2021-09-30" else "pre-2021"

        # Heavy
        ax = axes[r_idx, 0]
        ax.axvline(180.5, color="#94a3b8", ls="--", lw=0.8)
        for k, s in d["series"].items():
            ax.plot(
                np.arange(1, 276),
                s["per_res_heavy_groove"],
                color=s["color"],
                ls="--" if "asu" in k else "-",
                lw=1.2,
                label=METHOD_LABELS[k],
            )
        ax.set_xlim(1, 275)
        ax.set_ylabel(f"{pdb}\n({tag})\nCα (Å)", fontsize=8.5, fontweight="bold")
        ax.grid(True, alpha=0.2)
        if r_idx == 0:
            ax.set_title("Heavy Chain (1–275; α1/α2 | α3)", fontsize=10, fontweight="bold")

        # B2M
        ax = axes[r_idx, 1]
        for k, s in d["series"].items():
            if np.any(np.isfinite(s["per_res_b2m_groove"])):
                ax.plot(
                    np.arange(1, 100),
                    s["per_res_b2m_groove"],
                    color=s["color"],
                    ls="--" if "asu" in k else "-",
                    lw=1.2,
                )
        ax.set_xlim(1, 99)
        ax.grid(True, alpha=0.2)
        if r_idx == 0:
            ax.set_title("Light Chain B2M (1–99; PMGen N/A)", fontsize=10, fontweight="bold")

        # Peptide
        ax = axes[r_idx, 2]
        ax.axvspan(3.6, 8.4, color="#fff7ed", alpha=0.8)
        for k, s in d["series"].items():
            ax.plot(
                np.arange(1, 10),
                s["per_res_pep_groove"],
                color=s["color"],
                ls="--" if "asu" in k else "-",
                lw=1.6,
                marker="o",
                ms=3.5,
            )
        ax.set_xticks(np.arange(1, 10))
        ax.set_xticklabels([f"{i}{aa}" for i, aa in enumerate(pep, 1)], fontsize=7.5)
        ax.grid(True, alpha=0.2)
        if r_idx == 0:
            ax.set_title("Peptide (P1–P9, groove-aligned)", fontsize=10, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=True,
        fontsize=10,
    )
    fig.suptitle(
        "All 6 Empirical Controls — Per-Residue Cα Deviation Overview",
        fontsize=13,
        fontweight="bold",
        y=1.015,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_runtime_and_cost(controls_df: pd.DataFrame, out_path: Path) -> None:
    """Plot wall-clock inference time, Modal cost, and accuracy tradeoff across methods."""
    metas = {}
    for m in METHODS:
        mp = PRED_DIR / m / "metadata.json"
        if mp.exists():
            metas[m] = json.loads(mp.read_text(encoding="utf-8"))
    if not metas:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.patch.set_facecolor("white")

    m_list = [m for m in METHODS if m in metas]
    labels = [METHOD_LABELS[m] for m in m_list]
    colors = [METHOD_COLORS[m] for m in m_list]

    # Panel A: Per-target inference time (sec)
    ax = axes[0]
    sec_per_t = [metas[m]["avg_inference_sec_per_target"] for m in m_list]
    bars = ax.bar(labels, sec_per_t, color=colors, alpha=0.9)
    for b, v, m in zip(bars, sec_per_t, m_list, strict=False):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1,
            f"{v:.1f}s\n({metas[m]['gpu_tier']})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_title("Avg GPU Inference Time / Complex", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Seconds per pMHC Complex", fontsize=9.5)
    ax.set_ylim(0, max(sec_per_t) * 1.28)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Estimated Modal inference cost for 9 complexes (USD)
    # Include 1st-run cold-start weight downloads (Protenix ~460s CDN; PMGen ~220s OwnCloud)
    cold_extra_usd = {
        "protenix": 460.0 * metas["protenix"]["gpu_rate_usd_per_sec"]
        if "protenix" in metas
        else 0.0,
        "esmfold2": 0.0,  # already in metadata.estimated_total_gpu_cost_usd (precached=False)
        "pmgen": 220.0 * metas["pmgen"]["gpu_rate_usd_per_sec"] if "pmgen" in metas else 0.0,
    }
    ax = axes[1]
    inf_cost = [metas[m]["estimated_inference_cost_usd"] for m in m_list]
    tot_cost = [
        metas[m]["estimated_total_gpu_cost_usd"] + cold_extra_usd.get(m, 0.0) for m in m_list
    ]
    x = np.arange(len(m_list))
    w = 0.35
    b1 = ax.bar(
        x - w / 2, inf_cost, w, color=colors, alpha=0.95, label="Warm run (cached /weights)"
    )
    b2 = ax.bar(
        x + w / 2,
        tot_cost,
        w,
        color=colors,
        alpha=0.40,
        hatch="//",
        edgecolor="black",
        label="1st cold run (incl. GPU download)",
    )
    for b, v in zip(b1, inf_cost, strict=False):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.008,
            f"${v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for b, v in zip(b2, tot_cost, strict=False):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.008,
            f"${v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Estimated Modal Cost (9 Complexes)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("USD ($)", fontsize=9.5)
    ax.set_ylim(0, max(tot_cost) * 1.32)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Post-2021 Peptide Cα RMSD vs Cost per Complex
    ax = axes[2]
    offsets = {
        "esmfold2": (10, -28),
        "pmgen": (-22, 14),
        "protenix": (-65, -48),
    }
    xs, ys = [], []
    for m in m_list:
        sub_all = controls_df[controls_df["method"] == m]
        sub_post = sub_all[sub_all["post_2021"]]
        mean_post = float(sub_post["peptide_groove_ca_rmsd"].mean())
        mean_all = float(sub_all["peptide_groove_ca_rmsd"].mean())
        cost_per_c = (metas[m]["estimated_inference_cost_usd"] / 9.0) * 100.0
        xs.append(cost_per_c)
        ys.extend([mean_post, mean_all])
        ax.scatter(
            cost_per_c,
            mean_post,
            s=150,
            color=METHOD_COLORS[m],
            edgecolor="black",
            zorder=4,
            label=f"{METHOD_LABELS[m]}",
        )
        ax.scatter(
            cost_per_c, mean_all, s=80, color=METHOD_COLORS[m], marker="x", linewidths=2, zorder=4
        )
        dx, dy = offsets.get(m, (8, 4))
        ax.annotate(
            f"{METHOD_LABELS[m]}\npost21={mean_post:.2f}Å\nall6={mean_all:.2f}Å",
            (cost_per_c, mean_post),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
        )
    ax.set_xlim(min(xs) - 0.20, max(xs) + 0.35)
    ax.set_ylim(min(ys) - 0.12, max(ys) + 0.28)
    ax.set_title(
        "Accuracy vs Cost / Complex\n(● = Post-2021, × = All 6)", fontsize=10, fontweight="bold"
    )
    ax.set_xlabel("Warm Inference Cost per Complex (US cents ¢)", fontsize=9.5)
    ax.set_ylabel("Mean Peptide Cα RMSD (Å)", fontsize=9.5)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Modal Compute Runtime, Cost, and Post-Cutoff Accuracy Tradeoff",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
