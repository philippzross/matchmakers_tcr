"""Multi-target analysis, conformational clustering, and visualization for 4-method pMHC ensembles.

Evaluates 4 all-atom predictors (`boltz2_xray`, `boltz2_md`, `protenix`, `esmfold2`)
after Stage 2 OpenMM implicit-solvent minimization across empirical crystal controls
(e.g., 21EX, 27EV with P5-His altlocs A/B) and blinded competition targets (YLS, AID).

Generates quantitative CSV/JSON metrics, 8 high-contrast colorblind-safe figures,
PyMOL 3-view 3D structural alignments, and pre-aligned UCSF ChimeraX `.cxc` scripts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import Align
from PIL import Image, ImageDraw, ImageFont
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.manifold import MDS
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modal_apps.pmhc_targets import HLA_A0201_HEAVY, HUMAN_B2M, select_targets  # noqa: E402

TOOLS = ["boltz2_xray", "boltz2_md", "protenix", "esmfold2"]
TOOL_LABELS = {
    "boltz2_xray": "Boltz-2 (X-ray)",
    "boltz2_md": "Boltz-2 (MD)",
    "protenix": "Protenix (v1.0.0)",
    "esmfold2": "ESMFold2.1",
}

# High-contrast, easily distinguishable, colorblind-safe 4-method palette (~90 deg hue spacing)
TOOL_COLORS = {
    "boltz2_xray": "#0072B2",  # Royal Blue
    "boltz2_md": "#16A34A",  # Vivid Emerald Green
    "protenix": "#D55E00",  # Vermilion Red-Orange
    "esmfold2": "#A21CAF",  # Deep Magenta-Purple
    "crystal": "#111827",  # Near-Black
    "crystal_b": "#4B5563",  # Charcoal (27EV Altloc B)
}
TOOL_MARKERS = {
    "boltz2_xray": "s",
    "boltz2_md": "o",
    "protenix": "^",
    "esmfold2": "D",
}
PYMOL_COLORS = {
    "boltz2_xray": [0.00, 0.45, 0.70],
    "boltz2_md": [0.09, 0.64, 0.29],
    "protenix": [0.84, 0.37, 0.00],
    "esmfold2": [0.64, 0.11, 0.69],
    "crystal": [0.12, 0.12, 0.12],
}
# Distinct colors for pooled conformational cluster medoids (C0..C5) on target 3D & bulge figures
CLUSTER_PALETTE_HEX = ["#0072B2", "#16A34A", "#D55E00", "#A21CAF", "#CA8A04", "#0891B2"]
CLUSTER_PALETTE_RGB = [
    [0.00, 0.45, 0.70],
    [0.09, 0.64, 0.29],
    [0.84, 0.37, 0.00],
    [0.64, 0.11, 0.69],
    [0.79, 0.54, 0.02],
    [0.03, 0.57, 0.70],
]

_ALIGNER = Align.PairwiseAligner()
_ALIGNER.mode = "global"
_ALIGNER.match_score = 2.0
_ALIGNER.mismatch_score = -5.0
_ALIGNER.open_gap_score = -10.0
_ALIGNER.extend_gap_score = -1.0

_PYMOL_STARTED = False


@dataclass
class PMHCModel:
    sample_id: str
    tool: str
    target_id: str
    stage: str
    heavy_ca: np.ndarray  # [275, 3]
    b2m_ca: np.ndarray | None  # [99, 3] or None
    pep_ca: np.ndarray  # [9, 3]
    pep_res: dict[int, gemmi.Residue] = field(default_factory=dict)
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


def _pick_atom_for_altloc(
    res: gemmi.Residue, atom_name: str, altloc_pref: str = "A"
) -> gemmi.Atom | None:
    preferred = None
    fallback = None
    for a in res:
        if a.name != atom_name:
            continue
        if a.altloc in ("\x00", " ", ""):
            return a
        if a.altloc == altloc_pref:
            preferred = a
        elif fallback is None:
            fallback = a
    return preferred if preferred is not None else fallback


def _align_to_canonical(
    residues: list[tuple[gemmi.Residue, str]],
    canon_seq: str,
    altloc_pref: str = "A",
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
                ca = _pick_atom_for_altloc(r, "CA", altloc_pref=altloc_pref)
                if ca is not None:
                    ca_arr[qi] = [ca.pos.x, ca.pos.y, ca.pos.z]
                res_map[qi + 1] = r
    return ca_arr, res_map


def load_structure(
    path: Path,
    tool: str,
    target_id: str,
    peptide_seq: str,
    stage: str,
    sample_id: str,
    *,
    copy_index: int = 0,
    altloc_pref: str = "A",
) -> PMHCModel:
    st = gemmi.read_structure(str(path))
    m = st[0]
    heavy_cands: list[list[tuple[gemmi.Residue, str]]] = []
    b2m_cands: list[list[tuple[gemmi.Residue, str]]] = []
    pep_cands: list[list[tuple[gemmi.Residue, str]]] = []

    for ch in m:
        res = _extract_poly_residues(ch)
        if not res:
            continue
        seq = "".join(aa for _, aa in res)
        if len(res) >= 170 and ("GSHSM" in seq or "SHSMR" in seq):
            heavy_cands.append(res)
        elif 90 <= len(res) <= 110 and any(k in seq for k in ("IQRTP", "QRTPK", "RTPKI", "TPKIQ")):
            b2m_cands.append(res)
        elif len(res) == len(peptide_seq) and seq == peptide_seq:
            pep_cands.append(res)

    if copy_index >= len(heavy_cands) or copy_index >= len(pep_cands):
        raise ValueError(f"Missing Heavy/Peptide copy {copy_index} for {target_id} in {path}")

    heavy_ca, _ = _align_to_canonical(
        heavy_cands[copy_index], HLA_A0201_HEAVY, altloc_pref=altloc_pref
    )
    pep_ca, pep_map = _align_to_canonical(
        pep_cands[copy_index], peptide_seq, altloc_pref=altloc_pref
    )
    b2m_ca = (
        _align_to_canonical(b2m_cands[copy_index], HUMAN_B2M, altloc_pref=altloc_pref)[0]
        if copy_index < len(b2m_cands)
        else None
    )
    return PMHCModel(
        sample_id=sample_id,
        tool=tool,
        target_id=target_id,
        stage=stage,
        heavy_ca=heavy_ca,
        b2m_ca=b2m_ca,
        pep_ca=pep_ca,
        pep_res=pep_map,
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
    model: PMHCModel,
    ref_groove_ca: np.ndarray,
    *,
    altloc_pref: str = "A",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, str], np.ndarray]]:
    r_mat, t_vec = kabsch_transform(model.heavy_ca[:180], ref_groove_ca[:180])
    pep_ca_al = apply_transform(model.pep_ca, r_mat, t_vec)
    heavy_dict: dict[tuple[int, str], np.ndarray] = {}
    for pos in range(1, 10):
        res = model.pep_res.get(pos)
        if res is None:
            continue
        atom_names = []
        for a in res:
            if not a.is_hydrogen() and a.name not in atom_names:
                atom_names.append(a.name)
        for aname in atom_names:
            chosen = _pick_atom_for_altloc(res, aname, altloc_pref=altloc_pref)
            if chosen is not None:
                xyz = np.array([chosen.pos.x, chosen.pos.y, chosen.pos.z], dtype=np.float64)
                heavy_dict[(pos, aname)] = xyz @ r_mat.T + t_vec
    return r_mat, t_vec, pep_ca_al, heavy_dict


def aligned_heavy_rmsd(
    h1: dict[tuple[int, str], np.ndarray], h2: dict[tuple[int, str], np.ndarray]
) -> float:
    keys = sorted(set(h1) & set(h2))
    if not keys:
        return float("nan")
    arr1 = np.array([h1[k] for k in keys], dtype=np.float64)
    arr2 = np.array([h2[k] for k in keys], dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum((arr1 - arr2) ** 2, axis=1))))


def compute_groove_floor_heights(heavy_ca: np.ndarray, pep_ca: np.ndarray) -> np.ndarray:
    """Compute height (A) of each peptide CA above the HLA-A*02:01 beta-sheet floor toward TCR."""
    a1a2_ca = heavy_ca[:180]
    floor_ca = a1a2_ca[np.r_[3:12, 20:29, 93:103, 111:120]]
    helix_ca = a1a2_ca[np.r_[56:84, 137:175]]
    origin = np.nanmean(floor_ca, axis=0)
    z_vec = np.nanmean(helix_ca, axis=0) - origin
    z_vec /= np.linalg.norm(z_vec)
    return (pep_ca - origin[None, :]) @ z_vec


def evaluate_vs_crystal(
    model: PMHCModel,
    cryst_ref: PMHCModel,
    *,
    altloc_pref: str = "A",
) -> dict[str, Any]:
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
    _, _, _, ref_h = extract_groove_aligned_peptide_heavy(
        cryst_ref, cryst_ref.heavy_ca, altloc_pref=altloc_pref
    )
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
    """Daura/GROMOS neighbor-radius clustering returning exact cluster medoids."""
    n = dist_mat.shape[0]
    unassigned = set(range(n))
    labels = [-1] * n
    clusters: list[dict[str, Any]] = []
    cid = 0
    while unassigned:
        idx_list = sorted(unassigned)
        best_members: list[int] = []
        for i in idx_list:
            nbrs = [j for j in idx_list if dist_mat[i, j] <= cutoff]
            if len(nbrs) > len(best_members):
                best_members = nbrs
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
                "fraction": round(len(best_members) / n, 4),
                "medoid_idx": medoid_idx,
                "members": best_members,
                "mean_intra_rmsd": round(mean_intra, 4),
            }
        )
        cid += 1
    probs = np.array([c["size"] / n for c in clusters], dtype=np.float64)
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    return {
        "n_clusters": len(clusters),
        "top1_frac": clusters[0]["fraction"] if clusters else 0.0,
        "entropy": round(entropy, 4),
        "labels": labels,
        "clusters": clusters,
    }


def hierarchical_cluster(dist_mat: np.ndarray, cutoff: float) -> list[int]:
    if dist_mat.shape[0] <= 1:
        return [0] * dist_mat.shape[0]
    z = linkage(squareform(dist_mat, checks=False), method="average")
    return [int(x) - 1 for x in fcluster(z, t=cutoff, criterion="distance")]


def pairwise_matrices(
    models: list[PMHCModel], ref_groove_ca: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[tuple[int, str], np.ndarray]]]:
    """Compute aligned peptide CA coords + pairwise CA and heavy-atom RMSD matrices."""
    n = len(models)
    ca_aligned = np.zeros((n, 9, 3), dtype=np.float64)
    heavy_dicts: list[dict[tuple[int, str], np.ndarray]] = []
    for i, m in enumerate(models):
        _, _, pca, hd = extract_groove_aligned_peptide_heavy(m, ref_groove_ca)
        ca_aligned[i] = pca
        heavy_dicts.append(hd)

    ca_mat = np.zeros((n, n), dtype=np.float64)
    h_mat = np.zeros((n, n), dtype=np.float64)
    common_keys = sorted(set.intersection(*(set(d.keys()) for d in heavy_dicts)))
    h_arr = np.array([[d[k] for k in common_keys] for d in heavy_dicts], dtype=np.float64)

    for i in range(n):
        diff_ca = ca_aligned[i + 1 :] - ca_aligned[i : i + 1]
        d_ca = np.sqrt(np.mean(np.sum(diff_ca**2, axis=2), axis=1))
        ca_mat[i, i + 1 :] = d_ca
        ca_mat[i + 1 :, i] = d_ca

        diff_h = h_arr[i + 1 :] - h_arr[i : i + 1]
        d_h = np.sqrt(np.mean(np.sum(diff_h**2, axis=2), axis=1))
        h_mat[i, i + 1 :] = d_h
        h_mat[i + 1 :, i] = d_h

    return ca_mat, h_mat, ca_aligned, heavy_dicts


def _start_pymol() -> Any:
    global _PYMOL_STARTED
    import pymol
    from pymol import cmd

    if not _PYMOL_STARTED:
        pymol.finish_launching(["pymol", "-cq"])
        _PYMOL_STARTED = True
    cmd.reinitialize()
    return cmd


def _get_font(size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _write_aligned_cif(
    src_path: Path, ref_groove_ca: np.ndarray, mob_model: PMHCModel, dst_path: Path
) -> None:
    r_mat, t_vec = kabsch_transform(mob_model.heavy_ca[:180], ref_groove_ca[:180])
    st = gemmi.read_structure(str(src_path))
    tr = gemmi.Transform(
        gemmi.Mat33(r_mat.tolist()),
        gemmi.Vec3(float(t_vec[0]), float(t_vec[1]), float(t_vec[2])),
    )
    for ch in st[0]:
        for r in ch:
            for a in r:
                a.pos = gemmi.Position(tr.apply(a.pos))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(st.make_mmcif_document().as_string(), encoding="utf-8")


def _capture_3view_pymol(
    out_png: Path,
    title: str,
    swatches: list[tuple[str, tuple[int, int, int]]],
    setup_fn: Any,
    align_tmp_dir: Path,
) -> None:
    cmd = _start_pymol()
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
        ("Full pMHC+B2M Complex", lambda: (cmd.orient("ref_mhc"), cmd.zoom("ref_mhc", 1.0))),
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
        setup_fn(cmd, idx)
        vfn()
        tmp_p = align_tmp_dir / f"_tmp_v{idx}.png"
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
        draw.rectangle([x_cur, 52, x_cur + 18, 68], fill=s_rgb, outline=(60, 60, 60))
        draw.text((x_cur + 24, 52), s_lbl, fill=(31, 41, 55), font=sfont)
        x_cur += 38 + max(90, len(s_lbl) * 9)
    for idx, im in enumerate(sub_imgs):
        canvas.paste(im, (idx * 960, 90))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def _hex_to_rgb255(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def run_analysis(run_name: str, target_ids: list[str]) -> None:
    targets = select_targets(target_ids)
    run_dir = Path("results") / run_name
    raw_dir = run_dir / "raw"
    min_dir = run_dir / "minimized_dry"
    emp_dir = run_dir / "empirical_pdbs"
    metrics_dir = run_dir / "metrics"
    fig_dir = run_dir / "figures"
    align_dir = run_dir / "alignments_png"
    chx_dir = run_dir / "chimerax"
    chx_struct_dir = chx_dir / "aligned_structures"
    for d in (metrics_dir, fig_dir, align_dir, chx_dir, chx_struct_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load Stage 1 metadata & Stage 2 QC
    tool_metas = {
        t: json.loads((raw_dir / t / "metadata.json").read_text(encoding="utf-8")) for t in TOOLS
    }
    s2_qc = json.loads((metrics_dir / "stage2_implicit_qc.json").read_text(encoding="utf-8"))
    qc_by_key = {(r["tool"], r["target_id"], r["sample_id"]): r for r in s2_qc["rows"]}

    controls = [t for t in targets if t.get("pdb_id")]
    blind_targets = [t for t in targets if not t.get("pdb_id")]

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    pooled_cluster_rows: list[dict[str, Any]] = []
    target_bundles: dict[str, dict[str, Any]] = {}
    altloc_27ev_report: dict[str, Any] = {}

    for tinfo in targets:
        tid = tinfo["id"]
        pep = tinfo["peptide"]
        is_ctrl = bool(tinfo.get("pdb_id"))

        cryst_a: PMHCModel | None = None
        cryst_b: PMHCModel | None = None
        if is_ctrl:
            epath = emp_dir / f"{tinfo['pdb_id']}.cif"
            cryst_a = load_structure(
                epath, "crystal", tid, pep, "empirical", f"{tid}_A", copy_index=0, altloc_pref="A"
            )
            if tid == "27EV":
                cryst_b = load_structure(
                    epath,
                    "crystal",
                    tid,
                    pep,
                    "empirical",
                    f"{tid}_B",
                    copy_index=0,
                    altloc_pref="B",
                )
                _, _, p_ca_a, h_a = extract_groove_aligned_peptide_heavy(
                    cryst_a, cryst_a.heavy_ca, altloc_pref="A"
                )
                _, _, p_ca_b, h_b = extract_groove_aligned_peptide_heavy(
                    cryst_b, cryst_a.heavy_ca, altloc_pref="B"
                )
                ca_ab, _ = ca_rmsd(p_ca_a, p_ca_b)
                h_ab = aligned_heavy_rmsd(h_a, h_b)
                p5_keys = [k for k in sorted(set(h_a) & set(h_b)) if k[0] == 5]
                p5_ab = float(np.sqrt(np.mean([np.sum((h_a[k] - h_b[k]) ** 2) for k in p5_keys])))
                altloc_27ev_report["crystal_altloc_A_vs_B"] = {
                    "occ_A": 0.47,
                    "occ_B": 0.53,
                    "pep_ca_rmsd_A": round(ca_ab, 4),
                    "pep_heavy_rmsd_A": round(h_ab, 4),
                    "p5_his_heavy_rmsd_A": round(p5_ab, 4),
                }

        # Load all 80 raw + 80 minimized models for this target
        min_models: list[PMHCModel] = []
        raw_models: list[PMHCModel] = []
        sample_records: list[dict[str, Any]] = []

        for tool in TOOLS:
            s_list = tool_metas[tool]["targets"][tid]["samples"]
            for s in s_list:
                sid = s["sample_id"]
                raw_p = raw_dir / tool / tid / s["file"]
                min_p = min_dir / tool / tid / s["file"]
                rm = load_structure(raw_p, tool, tid, pep, "raw", sid)
                mm = load_structure(min_p, tool, tid, pep, "minimized", sid)
                raw_models.append(rm)
                min_models.append(mm)
                sample_records.append(
                    {
                        "tool": tool,
                        "target_id": tid,
                        "peptide": pep,
                        "is_control": is_ctrl,
                        "sample_id": sid,
                        "file": s["file"],
                        "seed": s.get("seed"),
                        "sample_idx": s.get("sample_idx"),
                        "msa_mode": s.get("msa_mode", s.get("method", "single_seq")),
                        "ranking_score": s.get("ranking_score"),
                        "ptm": s.get("ptm"),
                        "iptm": s.get("iptm"),
                        "global_plddt": s.get("global_plddt"),
                        "peptide_plddt": s.get("peptide_plddt"),
                        "pae_pep_mhc": s.get("pae_pep_mhc"),
                    }
                )

        # Reference groove coordinate frame: crystal if control, else boltz2_xray seed0 min model
        ref_groove_ca = cryst_a.heavy_ca if cryst_a is not None else min_models[0].heavy_ca

        # Compute pooled pairwise matrices across all 80 minimized models
        pool_ca_mat, pool_h_mat, pool_ca_al, pool_h_dicts = pairwise_matrices(
            min_models, ref_groove_ca
        )
        pool_g_ca050 = gromos_cluster(pool_ca_mat, 0.50)
        pool_g_ca075 = gromos_cluster(pool_ca_mat, 0.75)
        pool_g_h100 = gromos_cluster(pool_h_mat, 1.00)
        pool_g_h125 = gromos_cluster(pool_h_mat, 1.25)

        # MDS 2D embeddings (include crystal points for controls!)
        mds_ca_dist = pool_ca_mat
        mds_h_dist = pool_h_mat
        cryst_extra_labels: list[str] = []
        if cryst_a is not None:
            extra_c = [cryst_a] + ([cryst_b] if cryst_b is not None else [])
            cryst_extra_labels = ["crystal_A"] + (["crystal_B"] if cryst_b is not None else [])
            n_m = len(min_models)
            n_e = len(extra_c)
            ext_ca = np.zeros((n_m + n_e, n_m + n_e), dtype=np.float64)
            ext_h = np.zeros((n_m + n_e, n_m + n_e), dtype=np.float64)
            ext_ca[:n_m, :n_m] = pool_ca_mat
            ext_h[:n_m, :n_m] = pool_h_mat
            c_ca_list = []
            c_h_list = []
            for e_i, cm in enumerate(extra_c):
                ap = "B" if e_i == 1 else "A"
                _, _, pca, hd = extract_groove_aligned_peptide_heavy(
                    cm, ref_groove_ca, altloc_pref=ap
                )
                c_ca_list.append(pca)
                c_h_list.append(hd)
            for e_i in range(n_e):
                for m_i in range(n_m):
                    dca, _ = ca_rmsd(pool_ca_al[m_i], c_ca_list[e_i])
                    dh = aligned_heavy_rmsd(pool_h_dicts[m_i], c_h_list[e_i])
                    ext_ca[m_i, n_m + e_i] = ext_ca[n_m + e_i, m_i] = dca
                    ext_h[m_i, n_m + e_i] = ext_h[n_m + e_i, m_i] = dh
                for e_j in range(e_i + 1, n_e):
                    dca, _ = ca_rmsd(c_ca_list[e_i], c_ca_list[e_j])
                    dh = aligned_heavy_rmsd(c_h_list[e_i], c_h_list[e_j])
                    ext_ca[n_m + e_i, n_m + e_j] = ext_ca[n_m + e_j, n_m + e_i] = dca
                    ext_h[n_m + e_i, n_m + e_j] = ext_h[n_m + e_j, n_m + e_i] = dh
            mds_ca_dist = ext_ca
            mds_h_dist = ext_h

        mds_ca_xy = MDS(
            n_components=2,
            metric="precomputed",
            init="classical_mds",
            n_init=1,
            random_state=42,
            normalized_stress="auto",
        ).fit_transform(mds_ca_dist)
        mds_h_xy = MDS(
            n_components=2,
            metric="precomputed",
            init="classical_mds",
            n_init=1,
            random_state=42,
            normalized_stress="auto",
        ).fit_transform(mds_h_dist)

        # Per-tool clustering, RMSF, and crystal evaluation
        tool_to_indices = {
            t: [i for i, r in enumerate(sample_records) if r["tool"] == t] for t in TOOLS
        }
        tool_cluster_info: dict[str, dict[str, Any]] = {}
        per_sample_per_pos_err: list[list[float] | None] = [None] * len(min_models)
        per_sample_heights: list[np.ndarray] = [
            compute_groove_floor_heights(m.heavy_ca, m.pep_ca) for m in min_models
        ]

        # Track 27EV altloc preference per tool
        altloc_pref_counts: dict[str, dict[str, int]] = {
            t: {"prefers_A": 0, "prefers_B": 0} for t in TOOLS
        }

        for tool in TOOLS:
            idxs = tool_to_indices[tool]
            sub_ca = pool_ca_mat[np.ix_(idxs, idxs)]
            sub_h = pool_h_mat[np.ix_(idxs, idxs)]
            sub_raw_models = [raw_models[i] for i in idxs]
            raw_ca_mat, raw_h_mat, _, _ = pairwise_matrices(sub_raw_models, ref_groove_ca)

            g_ca050 = gromos_cluster(sub_ca, 0.50)
            g_ca075 = gromos_cluster(sub_ca, 0.75)
            g_h100 = gromos_cluster(sub_h, 1.00)
            g_h125 = gromos_cluster(sub_h, 1.25)
            h_ca075_labels = hierarchical_cluster(sub_ca, 0.75)
            raw_g_ca075 = gromos_cluster(raw_ca_mat, 0.75)
            ari_g_vs_h = float(adjusted_rand_score(g_ca075["labels"], h_ca075_labels))
            ari_raw_vs_min = float(adjusted_rand_score(raw_g_ca075["labels"], g_ca075["labels"]))

            sub_ca_al = pool_ca_al[idxs]
            mean_ca = sub_ca_al.mean(axis=0, keepdims=True)
            rmsf = np.sqrt(np.mean(np.sum((sub_ca_al - mean_ca) ** 2, axis=2), axis=0))

            tri = np.triu_indices(len(idxs), k=1)
            pw_ca_vals = sub_ca[tri]
            pw_h_vals = sub_h[tri]

            # Identify top-1 confidence sample within this tool
            scores = [
                (
                    float(sample_records[i]["ranking_score"])
                    if sample_records[i]["ranking_score"] is not None
                    else -1.0
                )
                for i in idxs
            ]
            top1_local = int(np.argmax(scores))
            top1_global = idxs[top1_local]
            med0_global = idxs[g_ca075["clusters"][0]["medoid_idx"]]

            tool_cluster_info[tool] = {
                "g_ca050": g_ca050,
                "g_ca075": g_ca075,
                "g_h100": g_h100,
                "g_h125": g_h125,
                "top1_global": top1_global,
                "med0_global": med0_global,
                "rmsf": rmsf,
                "pw_ca_vals": pw_ca_vals,
                "pw_h_vals": pw_h_vals,
            }

            min_ca_rmsds = []
            min_bulge_rmsds = []
            min_heavy_rmsds = []
            min_grv_rmsds = []
            min_b2m_rmsds = []
            tool_anomalies = 0

            for loc_i, glob_i in enumerate(idxs):
                rec = dict(sample_records[glob_i])
                qc = qc_by_key.get((tool, tid, rec["sample_id"]), {})
                rec.update(
                    {
                        "energy_initial_kj": qc.get("energy_initial_kj"),
                        "energy_final_kj": qc.get("energy_final_kj"),
                        "delta_energy_kj": qc.get("delta_energy_kj"),
                        "shift_groove_ca_A": qc.get("shift_groove_ca_A"),
                        "shift_pep_ca_A": qc.get("shift_pep_ca_A"),
                        "shift_pep_heavy_A": qc.get("shift_pep_heavy_A"),
                        "clashes_pre_2p2": qc.get("clashes_pre_2p2", 0),
                        "clashes_post_2p2": qc.get("clashes_post_2p2", 0),
                        "clashes_pre_2p0": qc.get("clashes_pre_2p0", 0),
                        "clashes_post_2p0": qc.get("clashes_post_2p0", 0),
                        "min_inter_dist_pre_A": qc.get("min_inter_dist_pre_A"),
                        "min_inter_dist_post_A": qc.get("min_inter_dist_post_A"),
                        "disulfide_bonds": qc.get("disulfide_bonds"),
                        "cis_omega_pre": qc.get("cis_omega_pre", 0),
                        "cis_omega_post": qc.get("cis_omega_post", 0),
                        "tool_cluster_ca050": g_ca050["labels"][loc_i],
                        "tool_cluster_ca075": g_ca075["labels"][loc_i],
                        "tool_cluster_h100": g_h100["labels"][loc_i],
                        "pooled_cluster_ca075": pool_g_ca075["labels"][glob_i],
                        "pooled_cluster_h100": pool_g_h100["labels"][glob_i],
                        "is_top1_conf": glob_i == top1_global,
                        "is_tool_medoid0": glob_i == med0_global,
                        "mds_ca_x": round(float(mds_ca_xy[glob_i, 0]), 4),
                        "mds_ca_y": round(float(mds_ca_xy[glob_i, 1]), 4),
                        "mds_h_x": round(float(mds_h_xy[glob_i, 0]), 4),
                        "mds_h_y": round(float(mds_h_xy[glob_i, 1]), 4),
                    }
                )

                flags = []
                if (rec["shift_pep_ca_A"] or 0.0) > 0.35:
                    flags.append("high_ca_shift")
                if (rec["shift_pep_heavy_A"] or 0.0) > 0.75:
                    flags.append("high_heavy_shift")
                if (rec["clashes_pre_2p0"] or 0) > 0:
                    flags.append("pre_clash_lt2A")
                if (rec["cis_omega_post"] or 0) > 0:
                    flags.append("cis_omega_post")
                rec["anomaly_flags"] = ";".join(flags)
                if flags:
                    tool_anomalies += 1

                if cryst_a is not None:
                    ev_raw = evaluate_vs_crystal(raw_models[glob_i], cryst_a, altloc_pref="A")
                    ev_min = evaluate_vs_crystal(min_models[glob_i], cryst_a, altloc_pref="A")
                    rec.update(
                        {
                            "raw_pep_ca_rmsd": ev_raw["pep_ca_rmsd"],
                            "raw_pep_bulge_ca_rmsd": ev_raw["pep_bulge_ca_rmsd"],
                            "raw_pep_heavy_rmsd": ev_raw["pep_heavy_rmsd"],
                            "min_heavy_full_ca_rmsd": ev_min["heavy_full_ca_rmsd"],
                            "min_groove_ca_rmsd": ev_min["groove_ca_rmsd"],
                            "min_b2m_grv_ca_rmsd": ev_min["b2m_grv_ca_rmsd"],
                            "min_b2m_self_ca_rmsd": ev_min["b2m_self_ca_rmsd"],
                            "min_pep_ca_rmsd": ev_min["pep_ca_rmsd"],
                            "min_pep_bulge_ca_rmsd": ev_min["pep_bulge_ca_rmsd"],
                            "min_pep_heavy_rmsd": ev_min["pep_heavy_rmsd"],
                            "min_pep_per_pos_ca": json.dumps(ev_min["pep_per_pos_ca"]),
                        }
                    )
                    per_sample_per_pos_err[glob_i] = ev_min["pep_per_pos_ca"]
                    if cryst_b is not None:
                        ev_b = evaluate_vs_crystal(min_models[glob_i], cryst_b, altloc_pref="B")
                        rec["min_pep_heavy_rmsd_altlocB"] = ev_b["pep_heavy_rmsd"]
                        rec["min_pep_heavy_rmsd_bestAB"] = min(
                            ev_min["pep_heavy_rmsd"], ev_b["pep_heavy_rmsd"]
                        )
                        if ev_b["pep_heavy_rmsd"] < ev_min["pep_heavy_rmsd"]:
                            altloc_pref_counts[tool]["prefers_B"] += 1
                        else:
                            altloc_pref_counts[tool]["prefers_A"] += 1
                    else:
                        rec["min_pep_heavy_rmsd_altlocB"] = None
                        rec["min_pep_heavy_rmsd_bestAB"] = ev_min["pep_heavy_rmsd"]

                    min_ca_rmsds.append(ev_min["pep_ca_rmsd"])
                    min_bulge_rmsds.append(ev_min["pep_bulge_ca_rmsd"])
                    min_heavy_rmsds.append(rec["min_pep_heavy_rmsd_bestAB"])
                    min_grv_rmsds.append(ev_min["groove_ca_rmsd"])
                    if ev_min["b2m_self_ca_rmsd"] is not None:
                        min_b2m_rmsds.append(ev_min["b2m_self_ca_rmsd"])

                all_rows.append(rec)

            # Build per-(target, tool) summary row
            srow: dict[str, Any] = {
                "target_id": tid,
                "peptide": pep,
                "is_control": is_ctrl,
                "tool": tool,
                "n_samples": len(idxs),
                "n_cl_ca_0p50": g_ca050["n_clusters"],
                "n_cl_ca_0p75": g_ca075["n_clusters"],
                "top1_frac_ca_0p75": g_ca075["top1_frac"],
                "entropy_ca_0p75": g_ca075["entropy"],
                "n_cl_h_1p00": g_h100["n_clusters"],
                "n_cl_h_1p25": g_h125["n_clusters"],
                "top1_frac_h_1p00": g_h100["top1_frac"],
                "entropy_h_1p00": g_h100["entropy"],
                "ari_gromos_vs_hier_ca075": round(ari_g_vs_h, 4),
                "ari_raw_vs_min_ca075": round(ari_raw_vs_min, 4),
                "mean_pw_pep_ca_A": round(float(np.mean(pw_ca_vals)), 4),
                "max_pw_pep_ca_A": round(float(np.max(pw_ca_vals)), 4),
                "mean_pw_pep_heavy_A": round(float(np.mean(pw_h_vals)), 4),
                "max_pw_pep_heavy_A": round(float(np.max(pw_h_vals)), 4),
                "mean_pep_rmsf_A": round(float(np.mean(rmsf)), 4),
                "max_pep_rmsf_A": round(float(np.max(rmsf)), 4),
                "pep_rmsf_P1_P9": json.dumps([round(float(x), 3) for x in rmsf]),
                "top1_conf_sample": sample_records[top1_global]["sample_id"],
                "medoid0_sample": sample_records[med0_global]["sample_id"],
                "n_anomalies": tool_anomalies,
            }
            if is_ctrl:
                by_sid = {
                    r["sample_id"]: r
                    for r in all_rows
                    if r["target_id"] == tid and r["tool"] == tool
                }
                t1_r = by_sid[sample_records[top1_global]["sample_id"]]
                m0_r = by_sid[sample_records[med0_global]["sample_id"]]
                srow.update(
                    {
                        "mean_groove_ca_rmsd": round(float(np.mean(min_grv_rmsds)), 4),
                        "mean_b2m_self_ca_rmsd": (
                            round(float(np.mean(min_b2m_rmsds)), 4) if min_b2m_rmsds else None
                        ),
                        "mean_pep_ca_rmsd": round(float(np.mean(min_ca_rmsds)), 4),
                        "median_pep_ca_rmsd": round(float(np.median(min_ca_rmsds)), 4),
                        "std_pep_ca_rmsd": round(float(np.std(min_ca_rmsds)), 4),
                        "oracle_pep_ca_rmsd": round(float(np.min(min_ca_rmsds)), 4),
                        "oracle_pep_bulge_ca_rmsd": round(float(np.min(min_bulge_rmsds)), 4),
                        "oracle_pep_heavy_rmsd": round(float(np.min(min_heavy_rmsds)), 4),
                        "top1_conf_pep_ca_rmsd": t1_r["min_pep_ca_rmsd"],
                        "top1_conf_pep_heavy_rmsd": t1_r["min_pep_heavy_rmsd_bestAB"],
                        "medoid0_pep_ca_rmsd": m0_r["min_pep_ca_rmsd"],
                        "medoid0_pep_heavy_rmsd": m0_r["min_pep_heavy_rmsd_bestAB"],
                        "frac_sub_1p0A_ca": round(float(np.mean(np.array(min_ca_rmsds) < 1.0)), 4),
                        "frac_sub_1p5A_ca": round(float(np.mean(np.array(min_ca_rmsds) < 1.5)), 4),
                    }
                )
            summary_rows.append(srow)

        if tid == "27EV":
            altloc_27ev_report["tool_altloc_preferences"] = altloc_pref_counts

        # Record pooled cross-tool Cα (0.75 A) cluster table for this target
        by_glob = [r for r in all_rows if r["target_id"] == tid]
        for cl in pool_g_ca075["clusters"]:
            comp: dict[str, int] = {}
            for mi in cl["members"]:
                tl = sample_records[mi]["tool"]
                comp[tl] = comp.get(tl, 0) + 1
            med_i = cl["medoid_idx"]
            med_rec = by_glob[med_i]
            pooled_cluster_rows.append(
                {
                    "target_id": tid,
                    "peptide": pep,
                    "is_control": is_ctrl,
                    "pooled_cluster_id": cl["cluster_id"],
                    "size": cl["size"],
                    "fraction": cl["fraction"],
                    "mean_intra_ca_rmsd": cl["mean_intra_rmsd"],
                    "medoid_tool": med_rec["tool"],
                    "medoid_sample_id": med_rec["sample_id"],
                    "medoid_pep_ca_rmsd": med_rec.get("min_pep_ca_rmsd"),
                    "medoid_pep_bulge_ca_rmsd": med_rec.get("min_pep_bulge_ca_rmsd"),
                    "medoid_pep_heavy_rmsd": med_rec.get("min_pep_heavy_rmsd_bestAB"),
                    "tool_composition": json.dumps(comp, sort_keys=True),
                    "boltz2_xray_n": comp.get("boltz2_xray", 0),
                    "boltz2_md_n": comp.get("boltz2_md", 0),
                    "protenix_n": comp.get("protenix", 0),
                    "esmfold2_n": comp.get("esmfold2", 0),
                    "medoid_bulge_heights": json.dumps(
                        [round(float(x), 2) for x in per_sample_heights[med_i]]
                    ),
                }
            )

        target_bundles[tid] = {
            "info": tinfo,
            "cryst_a": cryst_a,
            "cryst_b": cryst_b,
            "ref_groove_ca": ref_groove_ca,
            "min_models": min_models,
            "sample_records": sample_records,
            "pool_ca_mat": pool_ca_mat,
            "pool_h_mat": pool_h_mat,
            "pool_g_ca050": pool_g_ca050,
            "pool_g_ca075": pool_g_ca075,
            "pool_g_h100": pool_g_h100,
            "pool_g_h125": pool_g_h125,
            "mds_ca_xy": mds_ca_xy,
            "mds_h_xy": mds_h_xy,
            "cryst_extra_labels": cryst_extra_labels,
            "tool_cluster_info": tool_cluster_info,
            "per_sample_per_pos_err": per_sample_per_pos_err,
            "per_sample_heights": per_sample_heights,
        }

    df_all = pd.DataFrame(all_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_pool = pd.DataFrame(pooled_cluster_rows)
    df_all.to_csv(metrics_dir / "all_samples_metrics.csv", index=False)
    df_sum.to_csv(metrics_dir / "summary_by_target_and_tool.csv", index=False)
    df_pool.to_csv(metrics_dir / "pooled_clusters_summary.csv", index=False)
    if altloc_27ev_report:
        (metrics_dir / "controls_27EV_altloc_analysis.json").write_text(
            json.dumps(altloc_27ev_report, indent=2), encoding="utf-8"
        )

    # =========================================================================
    # COST & RUNTIME SUMMARY JSON
    # =========================================================================
    stage1_summary = {}
    for tool in TOOLS:
        m = tool_metas[tool]
        stage1_summary[tool] = {
            "gpu_tier": m.get("gpu_tier"),
            "n_workers": m.get("n_workers", 1),
            "sum_gpu_sec": float(m["elapsed_sec"]),
            "max_worker_sec": float(m.get("max_worker_sec", m["elapsed_sec"])),
            "cost_usd": float(m["estimated_cost_usd"]),
        }
    s1_total = sum(v["cost_usd"] for v in stage1_summary.values())
    s2_cost = float(s2_qc["estimated_cost_usd"])
    cost_payload = {
        "run_name": run_name,
        "targets": target_ids,
        "n_structures_total": len(df_all),
        "stage1_tools": stage1_summary,
        "stage1_total_cost_usd": round(s1_total, 4),
        "stage2_implicit": {
            "gpu_tier": "L4",
            "n_workers": s2_qc["n_workers"],
            "n_structures": s2_qc["n_structures"],
            "sum_gpu_sec": s2_qc["sum_gpu_sec"],
            "max_worker_sec": s2_qc["max_worker_sec"],
            "cost_usd": s2_cost,
        },
        "total_cost_usd": round(s1_total + s2_cost, 4),
    }
    (metrics_dir / "cost_and_runtime_summary.json").write_text(
        json.dumps(cost_payload, indent=2), encoding="utf-8"
    )

    # =========================================================================
    # FIGURE 1: CONTROLS ACCURACY DISTRIBUTIONS (21EX & 27EV)
    # =========================================================================
    if controls:
        fig, axes = plt.subplots(len(controls), 3, figsize=(15.5, 4.7 * len(controls)), dpi=300)
        if len(controls) == 1:
            axes = np.array([axes])
        metric_specs = [
            ("min_pep_ca_rmsd", "Peptide Cα RMSD (P1–P9, Å)"),
            ("min_pep_bulge_ca_rmsd", "Central Bulge Cα RMSD (P4–P8, Å)"),
            ("min_pep_heavy_rmsd_bestAB", "Peptide All-Heavy-Atom RMSD (Å)"),
        ]
        rng = np.random.default_rng(42)
        for row_i, tinfo in enumerate(controls):
            tid = tinfo["id"]
            pep = tinfo["peptide"]
            sub_t = df_all[df_all["target_id"] == tid]
            for col_i, (mcol, ylabel) in enumerate(metric_specs):
                ax = axes[row_i, col_i]
                positions = np.arange(len(TOOLS))
                for ti, tool in enumerate(TOOLS):
                    vals = sub_t[sub_t["tool"] == tool][mcol].dropna().to_numpy(dtype=float)
                    col = TOOL_COLORS[tool]
                    if len(vals) >= 2 and np.std(vals) > 1e-4:
                        vp = ax.violinplot(
                            [vals], positions=[ti], widths=0.58, showmeans=False, showextrema=False
                        )
                        for body in vp["bodies"]:
                            body.set_facecolor(col)
                            body.set_edgecolor(col)
                            body.set_alpha(0.28)
                            body.set_linewidth(1.2)
                    jitter = rng.uniform(-0.14, 0.14, size=len(vals))
                    ax.scatter(
                        np.full(len(vals), ti) + jitter,
                        vals,
                        color=col,
                        marker=TOOL_MARKERS[tool],
                        s=28,
                        alpha=0.82,
                        edgecolors="white",
                        linewidths=0.4,
                        zorder=3,
                    )
                    med0_val = sub_t[(sub_t["tool"] == tool) & (sub_t["is_tool_medoid0"])][mcol]
                    top1_val = sub_t[(sub_t["tool"] == tool) & (sub_t["is_top1_conf"])][mcol]
                    if len(med0_val):
                        ax.scatter(
                            [ti],
                            [float(med0_val.iloc[0])],
                            marker="*",
                            s=210,
                            color="#FACC15",
                            edgecolors="#111827",
                            linewidths=1.0,
                            zorder=5,
                            label="Cluster-0 Medoid"
                            if (row_i == 0 and col_i == 0 and ti == 0)
                            else None,
                        )
                    if len(top1_val):
                        ax.scatter(
                            [ti],
                            [float(top1_val.iloc[0])],
                            marker="D",
                            s=55,
                            color="white",
                            edgecolors="#111827",
                            linewidths=1.2,
                            zorder=6,
                            label="Top-1 Confidence"
                            if (row_i == 0 and col_i == 0 and ti == 0)
                            else None,
                        )
                ax.axhline(1.0, color="#6B7280", ls="--", lw=1.0, alpha=0.8)
                ax.set_xticks(positions)
                ax.set_xticklabels(
                    [TOOL_LABELS[t] for t in TOOLS], rotation=20, ha="right", fontsize=8.5
                )
                ax.set_ylabel(ylabel, fontsize=9)
                if col_i == 0:
                    ax.set_title(
                        (
                            f"{tid} ({pep}, {tinfo['resolution_angstrom']} Å) — "
                            f"{ylabel.split('(')[0].strip()}"
                        ),
                        fontsize=10,
                        fontweight="bold",
                    )
                else:
                    ax.set_title(f"{tid} — {ylabel.split('(')[0].strip()}", fontsize=10)
                ax.set_ylim(bottom=0.0)
                ax.grid(axis="y", alpha=0.25)
                if row_i == 0 and col_i == 0:
                    ax.legend(fontsize=8, loc="upper right", frameon=True)
        fig.suptitle(
            "Figure 1. Minimized Ensemble Accuracy on Zero-Leakage "
            "2026 Empirical Controls (n=20/tool)",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(fig_dir / "fig01_controls_accuracy_distributions.png", dpi=300)
        plt.close(fig)

    # =========================================================================
    # FIGURE 2: CONTROLS PER-RESIDUE ERROR, BULGE PROFILE & OVERCONFIDENCE TEST
    # =========================================================================
    if controls:
        fig, axes = plt.subplots(len(controls), 3, figsize=(16.0, 4.8 * len(controls)), dpi=300)
        if len(controls) == 1:
            axes = np.array([axes])
        pos_x = np.arange(1, 10)
        for row_i, tinfo in enumerate(controls):
            tid = tinfo["id"]
            pep = tinfo["peptide"]
            b = target_bundles[tid]
            cryst_a = b["cryst_a"]
            assert cryst_a is not None
            cryst_h = compute_groove_floor_heights(cryst_a.heavy_ca, cryst_a.pep_ca)
            sub_t = df_all[df_all["target_id"] == tid]

            # Col 0: Per-residue CA error (mean +/- SD + oracle dashed)
            ax0 = axes[row_i, 0]
            for tool in TOOLS:
                col = TOOL_COLORS[tool]
                idxs = [i for i, r in enumerate(b["sample_records"]) if r["tool"] == tool]
                errs = np.array([b["per_sample_per_pos_err"][i] for i in idxs], dtype=float)
                mean_e = errs.mean(axis=0)
                std_e = errs.std(axis=0)
                best_i = int(np.argmin(np.sqrt(np.mean(errs**2, axis=1))))
                ax0.plot(
                    pos_x,
                    mean_e,
                    color=col,
                    marker=TOOL_MARKERS[tool],
                    lw=2.0,
                    ms=5.5,
                    label=TOOL_LABELS[tool],
                )
                ax0.fill_between(
                    pos_x, np.maximum(0, mean_e - std_e), mean_e + std_e, color=col, alpha=0.14
                )
                ax0.plot(pos_x, errs[best_i], color=col, ls="--", lw=1.1, alpha=0.75)
            ax0.set_xticks(pos_x)
            ax0.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(pep, 1)], fontsize=8.5)
            ax0.set_ylabel("Groove-Aligned Cα Error vs Crystal (Å)")
            ax0.set_title(f"{tid} ({pep}): Per-Residue Error (Solid=Mean±SD, Dash=Best)")
            ax0.grid(alpha=0.25)
            ax0.legend(fontsize=7.5, loc="upper left")

            # Col 1: Bulge height profile vs Crystal
            ax1 = axes[row_i, 1]
            ax1.plot(
                pos_x,
                cryst_h,
                color=TOOL_COLORS["crystal"],
                marker="o",
                lw=2.8,
                ms=7,
                zorder=6,
                label=f"{tid} Crystal",
            )
            for tool in TOOLS:
                col = TOOL_COLORS[tool]
                tinfo_c = b["tool_cluster_info"][tool]
                m0_h = b["per_sample_heights"][tinfo_c["med0_global"]]
                ax1.plot(
                    pos_x,
                    m0_h,
                    color=col,
                    marker=TOOL_MARKERS[tool],
                    lw=1.9,
                    ms=5,
                    label=f"{TOOL_LABELS[tool]} c0",
                )
                # Also show secondary cluster c1 if fraction >= 0.15
                cl_list = tinfo_c["g_ca075"]["clusters"]
                if len(cl_list) >= 2 and cl_list[1]["fraction"] >= 0.15:
                    t_idxs = [i for i, r in enumerate(b["sample_records"]) if r["tool"] == tool]
                    m1_g = t_idxs[cl_list[1]["medoid_idx"]]
                    ax1.plot(
                        pos_x,
                        b["per_sample_heights"][m1_g],
                        color=col,
                        ls=":",
                        marker=TOOL_MARKERS[tool],
                        lw=1.6,
                        ms=4.5,
                        label=(
                            f"{TOOL_LABELS[tool]} c1 "
                            f"({int(round(100 * cl_list[1]['fraction']))}%)"
                        ),
                    )
            ax1.set_xticks(pos_x)
            ax1.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(pep, 1)], fontsize=8.5)
            ax1.set_ylabel("Height Above Groove Floor Toward TCR (Å)")
            ax1.set_title(f"{tid}: Peptide Bulge Profile (Crystal vs Medoids)")
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=7.0, ncol=2, loc="lower center")

            # Col 2: Peptide pLDDT vs Minimized CA RMSD (Overconfidence Test)
            ax2 = axes[row_i, 2]
            for tool in TOOLS:
                st_tool = sub_t[sub_t["tool"] == tool]
                ax2.scatter(
                    st_tool["peptide_plddt"],
                    st_tool["min_pep_ca_rmsd"],
                    color=TOOL_COLORS[tool],
                    marker=TOOL_MARKERS[tool],
                    s=44,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.5,
                    label=TOOL_LABELS[tool],
                )
            ax2.axhline(1.0, color="#6B7280", ls="--", lw=1.0)
            ax2.set_xlabel("Peptide-Only Mean pLDDT")
            ax2.set_ylabel("Minimized Peptide Cα RMSD vs Crystal (Å)")
            ax2.set_title(f"{tid}: Confidence Calibration (Overconfidence Test)")
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=7.8, loc="best")

        fig.suptitle(
            "Figure 2. Per-Residue Error, TCR-Facing Bulge Profiles, and "
            "Confidence Calibration on Controls",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(fig_dir / "fig02_controls_per_residue_and_confidence.png", dpi=300)
        plt.close(fig)

    # =========================================================================
    # FIGURE 3: CONTROLS POOLED CONFORMATIONAL LANDSCAPES (MDS)
    # =========================================================================
    if controls:
        fig, axes = plt.subplots(len(controls), 2, figsize=(13.5, 5.2 * len(controls)), dpi=300)
        if len(controls) == 1:
            axes = np.array([axes])
        for row_i, tinfo in enumerate(controls):
            tid = tinfo["id"]
            pep = tinfo["peptide"]
            b = target_bundles[tid]
            n_m = len(b["min_models"])
            for col_i, (xy, title_s) in enumerate(
                [
                    (b["mds_ca_xy"], f"{tid} ({pep}): Peptide Backbone Landscape (Cα MDS)"),
                    (b["mds_h_xy"], f"{tid} ({pep}): All-Heavy-Atom Landscape (Heavy MDS)"),
                ]
            ):
                ax = axes[row_i, col_i]
                for tool in TOOLS:
                    idxs = [i for i, r in enumerate(b["sample_records"]) if r["tool"] == tool]
                    ax.scatter(
                        xy[idxs, 0],
                        xy[idxs, 1],
                        color=TOOL_COLORS[tool],
                        marker=TOOL_MARKERS[tool],
                        s=48,
                        alpha=0.82,
                        edgecolors="white",
                        linewidths=0.5,
                        label=TOOL_LABELS[tool],
                    )
                    m0 = b["tool_cluster_info"][tool]["med0_global"]
                    ax.scatter(
                        [xy[m0, 0]],
                        [xy[m0, 1]],
                        color=TOOL_COLORS[tool],
                        marker="*",
                        s=240,
                        edgecolors="#111827",
                        linewidths=1.0,
                        zorder=6,
                    )
                # Plot crystal reference(s)
                ax.scatter(
                    [xy[n_m, 0]],
                    [xy[n_m, 1]],
                    color=TOOL_COLORS["crystal"],
                    marker="*",
                    s=320,
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=8,
                    label=f"{tid} Crystal (Altloc A)" if tid == "27EV" else f"{tid} Crystal",
                )
                if len(b["cryst_extra_labels"]) >= 2:
                    ax.scatter(
                        [xy[n_m + 1, 0]],
                        [xy[n_m + 1, 1]],
                        color=TOOL_COLORS["crystal_b"],
                        marker="P",
                        s=170,
                        edgecolors="white",
                        linewidths=0.8,
                        zorder=8,
                        label=f"{tid} Crystal (Altloc B, occ 0.53)",
                    )
                ax.set_xlabel("MDS Coordinate 1 (Å)")
                ax.set_ylabel("MDS Coordinate 2 (Å)")
                ax.set_title(title_s)
                ax.grid(alpha=0.25)
                if col_i == 0:
                    ax.legend(fontsize=7.8, loc="best", frameon=True)
        fig.suptitle(
            "Figure 3. Pooled Cross-Tool Conformational Landscapes on "
            "Empirical Controls (Stars = Tool Medoids)",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(fig_dir / "fig03_controls_conformational_landscapes.png", dpi=300)
        plt.close(fig)

    # =========================================================================
    # FIGURE 4: TARGETS (YLS & AID) HETEROGENEITY METRICS
    # =========================================================================
    if blind_targets:
        fig, axes = plt.subplots(
            len(blind_targets), 3, figsize=(16.0, 4.8 * len(blind_targets)), dpi=300
        )
        if len(blind_targets) == 1:
            axes = np.array([axes])
        pos_x = np.arange(1, 10)
        for row_i, tinfo in enumerate(blind_targets):
            tid = tinfo["id"]
            pep = tinfo["peptide"]
            b = target_bundles[tid]
            sub_s = df_sum[df_sum["target_id"] == tid]

            # Col 0: Pairwise RMSD spread within each tool (CA vs Heavy)
            ax0 = axes[row_i, 0]
            x = np.arange(len(TOOLS))
            w = 0.36
            for ti, tool in enumerate(TOOLS):
                col = TOOL_COLORS[tool]
                ca_v = b["tool_cluster_info"][tool]["pw_ca_vals"]
                h_v = b["tool_cluster_info"][tool]["pw_h_vals"]
                ax0.bar(
                    ti - w / 2,
                    float(np.mean(ca_v)),
                    width=w,
                    yerr=float(np.std(ca_v)),
                    color=col,
                    alpha=0.88,
                    capsize=3,
                    edgecolor="#111827",
                    linewidth=0.7,
                    label="Pairwise Cα RMSD" if ti == 0 else None,
                )
                ax0.bar(
                    ti + w / 2,
                    float(np.mean(h_v)),
                    width=w,
                    yerr=float(np.std(h_v)),
                    color=col,
                    alpha=0.40,
                    hatch="//",
                    capsize=3,
                    edgecolor="#111827",
                    linewidth=0.7,
                    label="Pairwise Heavy RMSD" if ti == 0 else None,
                )
            ax0.set_xticks(x)
            ax0.set_xticklabels(
                [TOOL_LABELS[t] for t in TOOLS], rotation=20, ha="right", fontsize=8.5
            )
            ax0.set_ylabel("Mean Intra-Tool Pairwise RMSD ± SD (Å)")
            ax0.set_title(f"{tid} ({pep}): Intra-Tool Structural Diversity")
            ax0.grid(axis="y", alpha=0.25)
            if row_i == 0:
                ax0.legend(fontsize=8, loc="upper right")

            # Col 1: Per-Residue Peptide CA RMSF (P1-P9)
            ax1 = axes[row_i, 1]
            for tool in TOOLS:
                rmsf = b["tool_cluster_info"][tool]["rmsf"]
                ax1.plot(
                    pos_x,
                    rmsf,
                    color=TOOL_COLORS[tool],
                    marker=TOOL_MARKERS[tool],
                    lw=2.2,
                    ms=6,
                    label=TOOL_LABELS[tool],
                )
            ax1.set_xticks(pos_x)
            ax1.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(pep, 1)], fontsize=8.5)
            ax1.set_ylabel("Ensemble Per-Residue Cα RMSF (Å)")
            ax1.set_title(f"{tid} ({pep}): Positional Flexibility Profile")
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=7.8, loc="upper left")

            # Col 2: GROMOS Cluster Counts (0.50 A CA, 0.75 A CA, 1.00 A Heavy) + Entropy
            ax2 = axes[row_i, 2]
            c050 = [int(sub_s[sub_s["tool"] == t]["n_cl_ca_0p50"].iloc[0]) for t in TOOLS]
            c075 = [int(sub_s[sub_s["tool"] == t]["n_cl_ca_0p75"].iloc[0]) for t in TOOLS]
            ch10 = [int(sub_s[sub_s["tool"] == t]["n_cl_h_1p00"].iloc[0]) for t in TOOLS]
            ent = [float(sub_s[sub_s["tool"] == t]["entropy_h_1p00"].iloc[0]) for t in TOOLS]
            bw = 0.25
            b1 = ax2.bar(x - bw, c050, width=bw, color="#1D4ED8", label="Cα ≤ 0.50 Å")
            b2 = ax2.bar(x, c075, width=bw, color="#16A34A", label="Cα ≤ 0.75 Å")
            b3 = ax2.bar(x + bw, ch10, width=bw, color="#D55E00", label="Heavy ≤ 1.00 Å")
            for bars in (b1, b2, b3):
                for bar in bars:
                    ax2.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.15,
                        str(int(bar.get_height())),
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
            ax2_r = ax2.twinx()
            ax2_r.plot(
                x, ent, color="#111827", marker="o", ls="--", lw=1.6, ms=5.5, label="Heavy Entropy"
            )
            ax2_r.set_ylabel("Heavy Cluster Shannon Entropy (nats)", fontsize=8.5)
            ax2_r.set_ylim(0, max(3.2, max(ent) * 1.25))
            ax2.set_xticks(x)
            ax2.set_xticklabels(
                [TOOL_LABELS[t] for t in TOOLS], rotation=20, ha="right", fontsize=8.5
            )
            ax2.set_ylabel("# GROMOS Conformational Clusters (of 20)")
            ax2.set_title(f"{tid}: Substate Count & Entropy by Method")
            ax2.set_ylim(0, max(c050 + c075 + ch10) * 1.22 + 1)
            ax2.grid(axis="y", alpha=0.25)
            h1_l, l1_l = ax2.get_legend_handles_labels()
            h2_l, l2_l = ax2_r.get_legend_handles_labels()
            ax2.legend(h1_l + h2_l, l1_l + l2_l, fontsize=7.2, loc="upper right")

        fig.suptitle(
            "Figure 4. Conformational Heterogeneity Across Competition Targets "
            "YLS and AID (n=20/tool)",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(fig_dir / "fig04_targets_heterogeneity_metrics.png", dpi=300)
        plt.close(fig)

    # =========================================================================
    # FIGURE 5: TARGETS POOLED LANDSCAPES & CROSS-TOOL CLUSTER COMPOSITIONS
    # =========================================================================
    if blind_targets:
        fig, axes = plt.subplots(
            len(blind_targets), 3, figsize=(16.5, 5.0 * len(blind_targets)), dpi=300
        )
        if len(blind_targets) == 1:
            axes = np.array([axes])
        for row_i, tinfo in enumerate(blind_targets):
            tid = tinfo["id"]
            pep = tinfo["peptide"]
            b = target_bundles[tid]
            for col_i, (xy, title_s, cls_list, cl_prefix) in enumerate(
                [
                    (
                        b["mds_ca_xy"],
                        f"{tid} ({pep}): Pooled Backbone Landscape (Cα MDS)",
                        b["pool_g_ca075"]["clusters"][:6],
                        "C",
                    ),
                    (
                        b["mds_h_xy"],
                        f"{tid} ({pep}): Pooled Heavy-Atom Landscape (1.0 Å Medoids)",
                        b["pool_g_h100"]["clusters"][:6],
                        "H",
                    ),
                ]
            ):
                ax = axes[row_i, col_i]
                for tool in TOOLS:
                    idxs = [i for i, r in enumerate(b["sample_records"]) if r["tool"] == tool]
                    ax.scatter(
                        xy[idxs, 0],
                        xy[idxs, 1],
                        color=TOOL_COLORS[tool],
                        marker=TOOL_MARKERS[tool],
                        s=50,
                        alpha=0.84,
                        edgecolors="white",
                        linewidths=0.5,
                        label=TOOL_LABELS[tool],
                    )
                for cl in cls_list:
                    if cl["size"] < 2:
                        continue
                    mi = cl["medoid_idx"]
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
                        f"{cl_prefix}{cl['cluster_id']} ({cl['size']})",
                        (xy[mi, 0], xy[mi, 1]),
                        xytext=(6, 6),
                        textcoords="offset points",
                        fontsize=8,
                        fontweight="bold",
                        bbox={
                            "boxstyle": "round,pad=0.2",
                            "fc": "white",
                            "ec": "#374151",
                            "alpha": 0.85,
                        },
                        zorder=9,
                    )
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                ax.set_xlim(x0 - 0.04 * (x1 - x0), x1 + 0.14 * (x1 - x0))
                ax.set_ylim(y0 - 0.04 * (y1 - y0), y1 + 0.10 * (y1 - y0))
                ax.set_xlabel("MDS Coordinate 1 (Å)")
                ax.set_ylabel("MDS Coordinate 2 (Å)")
                ax.set_title(title_s)
                ax.grid(alpha=0.25)
                if col_i == 0:
                    ax.legend(fontsize=7.8, loc="best")

            # Col 2: Stacked bar chart of pooled 0.75 A CA clusters by tool vote
            ax2 = axes[row_i, 2]
            sub_p = df_pool[df_pool["target_id"] == tid].head(8)
            cx = np.arange(len(sub_p))
            bottom = np.zeros(len(sub_p))
            for tool in TOOLS:
                vals = sub_p[f"{tool}_n"].to_numpy(dtype=float)
                ax2.bar(
                    cx,
                    vals,
                    bottom=bottom,
                    color=TOOL_COLORS[tool],
                    edgecolor="white",
                    linewidth=0.6,
                    label=TOOL_LABELS[tool],
                )
                bottom += vals
            for idx_b, tot_v in enumerate(bottom):
                pct = 100.0 * tot_v / 80.0
                ax2.text(
                    idx_b,
                    tot_v + 0.8,
                    f"{int(tot_v)}\n({pct:.0f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )
            ax2.set_xticks(cx)
            ax2.set_xticklabels([f"C{int(c)}" for c in sub_p["pooled_cluster_id"]], fontsize=8.5)
            ax2.set_ylabel("# Models in Pooled Basin (out of 80)")
            ax2.set_xlabel("Pooled 0.75 Å Cα Conformational Cluster")
            ax2.set_title(f"{tid}: Cross-Tool Basin Support (Top Clusters)")
            ax2.set_ylim(0, max(bottom) * 1.25 + 2)
            ax2.grid(axis="y", alpha=0.25)
            ax2.legend(fontsize=7.5, loc="upper right")

        fig.suptitle(
            "Figure 5. Pooled Multi-Method Conformational Basins for "
            "TCR Design Targets YLS and AID",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(fig_dir / "fig05_targets_pooled_landscapes_and_clusters.png", dpi=300)
        plt.close(fig)

    # =========================================================================
    # FIGURE 6: TARGETS BULGE PROFILES & PAIRWISE MEDOID DIVERGENCE HEATMAPS
    # =========================================================================
    if blind_targets:
        fig, axes = plt.subplots(
            len(blind_targets), 2, figsize=(14.5, 4.9 * len(blind_targets)), dpi=300
        )
        if len(blind_targets) == 1:
            axes = np.array([axes])
        pos_x = np.arange(1, 10)
        for row_i, tinfo in enumerate(blind_targets):
            tid = tinfo["id"]
            pep = tinfo["peptide"]
            b = target_bundles[tid]
            pool_cls = [c for c in b["pool_g_ca075"]["clusters"] if c["size"] >= 2][:6]
            if not pool_cls:
                pool_cls = b["pool_g_ca075"]["clusters"][:4]

            # Left: Bulge height profiles of top pooled cluster medoids vs per-tool c0
            ax0 = axes[row_i, 0]
            for ci, cl in enumerate(pool_cls):
                mi = cl["medoid_idx"]
                mt = b["sample_records"][mi]["tool"]
                ax0.plot(
                    pos_x,
                    b["per_sample_heights"][mi],
                    color=CLUSTER_PALETTE_HEX[ci % len(CLUSTER_PALETTE_HEX)],
                    marker=["o", "s", "^", "D", "v", "P"][ci % 6],
                    lw=2.3,
                    ms=6.5,
                    label=f"Pooled C{cl['cluster_id']} ({cl['size']}/80, {TOOL_LABELS[mt]})",
                )
            ax0.set_xticks(pos_x)
            ax0.set_xticklabels([f"P{i}\n{aa}" for i, aa in enumerate(pep, 1)], fontsize=8.5)
            ax0.set_ylabel("Height Above Groove Floor Toward TCR (Å)")
            ax0.set_title(f"{tid} ({pep}): TCR-Facing Bulge Profiles Across Pooled Basins")
            ax0.grid(alpha=0.25)
            ax0.legend(fontsize=7.6, loc="lower center", ncol=1)

            # Right: Pairwise CA RMSD matrix across per-tool c0 medoids + top pooled medoids
            ax1 = axes[row_i, 1]
            rep_indices: list[int] = []
            rep_labels: list[str] = []
            for tool in TOOLS:
                m0 = b["tool_cluster_info"][tool]["med0_global"]
                rep_indices.append(m0)
                rep_labels.append(f"{TOOL_LABELS[tool]}\nc0")
            for cl in pool_cls[:4]:
                mi = cl["medoid_idx"]
                if mi not in rep_indices:
                    rep_indices.append(mi)
                    rep_labels.append(f"Pooled C{cl['cluster_id']}\n({cl['size']}/80)")
            d_sub = b["pool_ca_mat"][np.ix_(rep_indices, rep_indices)]
            vmax_hm = max(2.0, float(np.max(d_sub)))
            im = ax1.imshow(d_sub, cmap="YlOrRd", vmin=0.0, vmax=vmax_hm)
            for r_i in range(len(rep_indices)):
                for c_i in range(len(rep_indices)):
                    v = d_sub[r_i, c_i]
                    ax1.text(
                        c_i,
                        r_i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="white" if v > 0.55 * vmax_hm else "#111827",
                        fontweight="bold" if r_i != c_i else "normal",
                    )
            ax1.set_xticks(np.arange(len(rep_labels)))
            ax1.set_xticklabels(rep_labels, rotation=28, ha="right", fontsize=8)
            ax1.set_yticks(np.arange(len(rep_labels)))
            ax1.set_yticklabels(rep_labels, fontsize=8)
            ax1.set_title(f"{tid}: Pairwise Peptide Cα RMSD Between Candidate Medoids (Å)")
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Peptide Cα RMSD (Å)")

        fig.suptitle(
            "Figure 6. Candidate Conformation Bulge Geometry and "
            "Inter-Basin Divergence for YLS & AID",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(fig_dir / "fig06_targets_bulge_profiles_and_medoid_divergence.png", dpi=300)
        plt.close(fig)

    # =========================================================================
    # FIGURE 7: STAGE 2 OPENMM CLEANUP QC (ALL 320 STRUCTURES)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), dpi=300)
    x = np.arange(len(TOOLS))
    # Panel A: Pre vs Post clashes (<2.2 A)
    pre22 = [int(df_all[df_all["tool"] == t]["clashes_pre_2p2"].sum()) for t in TOOLS]
    post22 = [int(df_all[df_all["tool"] == t]["clashes_post_2p2"].sum()) for t in TOOLS]
    pre20 = [int(df_all[df_all["tool"] == t]["clashes_pre_2p0"].sum()) for t in TOOLS]
    axes[0].bar(x - 0.18, pre22, width=0.35, color="#DC2626", label="Pre-Min Clashes (<2.2 Å)")
    axes[0].bar(x + 0.18, post22, width=0.35, color="#16A34A", label="Post-Min Clashes (<2.2 Å)")
    for i_b, (v22, v20) in enumerate(zip(pre22, pre20, strict=True)):
        axes[0].text(
            i_b - 0.18, v22 + 0.15, f"{v22}\n(<2Å:{v20})", ha="center", va="bottom", fontsize=7.5
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([TOOL_LABELS[t] for t in TOOLS], rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Total Inter-Chain Clashes (Across 80 Models)")
    axes[0].set_title("A. Peptide–MHC Steric Clashes Before/After OpenMM")
    axes[0].set_ylim(0, max(pre22 + [4]) * 1.35)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Coordinate shifts (CA solid / Heavy hatched)
    for ti, tool in enumerate(TOOLS):
        sub = df_all[df_all["tool"] == tool]
        v_ca = sub["shift_pep_ca_A"].dropna().to_numpy(dtype=float)
        v_h = sub["shift_pep_heavy_A"].dropna().to_numpy(dtype=float)
        col = TOOL_COLORS[tool]
        axes[1].bar(
            ti - 0.18,
            float(np.mean(v_ca)),
            width=0.34,
            yerr=float(np.std(v_ca)),
            color=col,
            alpha=0.9,
            capsize=3,
            edgecolor="#111827",
            linewidth=0.7,
        )
        axes[1].bar(
            ti + 0.18,
            float(np.mean(v_h)),
            width=0.34,
            yerr=float(np.std(v_h)),
            color=col,
            alpha=0.4,
            hatch="//",
            capsize=3,
            edgecolor="#111827",
            linewidth=0.7,
        )
    axes[1].axhline(0.35, color="#DC2626", ls="--", lw=1.1, label="Flag: ΔCα > 0.35 Å")
    axes[1].axhline(0.75, color="#991B1B", ls=":", lw=1.1, label="Flag: ΔHeavy > 0.75 Å")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([TOOL_LABELS[t] for t in TOOLS], rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Raw → Minimized Displacement ± SD (Å)")
    axes[1].set_title("B. Minimization Displacement (Cα Solid / Heavy Hatched)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Strain relaxation (Delta E) vs Heavy shift
    for tool in TOOLS:
        sub = df_all[df_all["tool"] == tool]
        axes[2].scatter(
            sub["shift_pep_heavy_A"],
            sub["delta_energy_kj"] / 1000.0,
            color=TOOL_COLORS[tool],
            marker=TOOL_MARKERS[tool],
            s=36,
            alpha=0.78,
            edgecolors="white",
            linewidths=0.4,
            label=TOOL_LABELS[tool],
        )
    axes[2].axvline(0.75, color="#991B1B", ls=":", lw=1.0)
    axes[2].set_xlabel("Peptide All-Heavy-Atom Shift (Raw → Min, Å)")
    axes[2].set_ylabel("OpenMM ΔPotential Energy (10³ kJ/mol)")
    axes[2].set_title(f"C. Energy Relaxation Across All {len(df_all)} Models")
    axes[2].legend(fontsize=7.8, loc="lower right")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig07_stage2_openmm_cleanup_qc.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 8: RUNTIME & COST BREAKDOWN
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=300)
    c_labels = [TOOL_LABELS[t] for t in TOOLS] + ["Stage 2: OpenMM\nImplicit Min (320)"]
    c_colors = [TOOL_COLORS[t] for t in TOOLS] + ["#4B5563"]
    c_usd = [stage1_summary[t]["cost_usd"] for t in TOOLS] + [s2_cost]
    c_gpu_min = [stage1_summary[t]["sum_gpu_sec"] / 60.0 for t in TOOLS] + [
        s2_qc["sum_gpu_sec"] / 60.0
    ]
    c_wall_min = [stage1_summary[t]["max_worker_sec"] / 60.0 for t in TOOLS] + [
        s2_qc["max_worker_sec"] / 60.0
    ]
    cx = np.arange(len(c_labels))

    bars_c = axes[0].bar(cx, c_usd, color=c_colors, edgecolor="#111827", linewidth=0.7)
    for bar in bars_c:
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"${bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[0].set_xticks(cx)
    axes[0].set_xticklabels(c_labels, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Measured Modal Cost (USD)")
    axes[0].set_title(
        f"A. Total Run Cost Across 4 Complexes = ${cost_payload['total_cost_usd']:.2f}"
    )
    axes[0].set_ylim(0, max(c_usd) * 1.25)
    axes[0].grid(axis="y", alpha=0.25)

    bw = 0.36
    b_g = axes[1].bar(
        cx - bw / 2, c_gpu_min, width=bw, color=c_colors, alpha=0.9, label="Total GPU-min"
    )
    b_w = axes[1].bar(
        cx + bw / 2,
        c_wall_min,
        width=bw,
        color=c_colors,
        alpha=0.4,
        hatch="//",
        edgecolor="#111827",
        linewidth=0.7,
        label="Parallel Wall-min",
    )
    for bar in list(b_g) + list(b_w):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(c_labels, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Minutes")
    axes[1].set_title("B. GPU Compute Time vs Parallel Wall-Clock Runtime")
    axes[1].set_ylim(0, max(c_gpu_min) * 1.22)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_runtime_and_cost_summary.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # PYMOL 3-VIEW 3D ALIGNMENTS + UCSF CHIMERAX SCRIPTS FOR ALL 4 TARGETS
    # =========================================================================
    for tinfo in targets:
        tid = tinfo["id"]
        pep = tinfo["peptide"]
        is_ctrl = bool(tinfo.get("pdb_id"))
        b = target_bundles[tid]
        ref_grv = b["ref_groove_ca"]

        if is_ctrl:
            cryst_p = emp_dir / f"{tinfo['pdb_id']}.cif"
            ref_cif = chx_struct_dir / f"{tid}_crystal.cif"
            ref_cif.write_text(cryst_p.read_text(encoding="utf-8"), encoding="utf-8")

            aligned_reps: list[tuple[str, str, Path, list[float], str]] = []
            for tool in TOOLS:
                m0_i = b["tool_cluster_info"][tool]["med0_global"]
                mm = b["min_models"][m0_i]
                assert mm.path is not None
                out_c = chx_struct_dir / f"{tid}_{tool}_c0_{mm.sample_id}.cif"
                _write_aligned_cif(mm.path, ref_grv, mm, out_c)
                aligned_reps.append(
                    (tool, f"{TOOL_LABELS[tool]} c0", out_c, PYMOL_COLORS[tool], TOOL_COLORS[tool])
                )

            def _setup_ctrl(
                cmd: Any, view_idx: int, rc: Path = ref_cif, reps: Any = aligned_reps
            ) -> None:
                cmd.load(str(rc), "ref_mhc")
                cmd.select("pep_ref", "ref_mhc and chain C")
                cmd.hide("everything", "ref_mhc")
                cmd.show("cartoon", "ref_mhc and (chain A or chain B)")
                cmd.color("gray75", "ref_mhc and (chain A or chain B)")
                cmd.set(
                    "cartoon_transparency",
                    0.35 if view_idx < 2 else 0.15,
                    "ref_mhc and (chain A or chain B)",
                )
                cmd.show("sticks", "ref_mhc and chain C")
                cmd.color("gray12", "ref_mhc and chain C")
                cmd.set("stick_radius", 0.25, "ref_mhc and chain C")
                for k_i, (tl, _lbl, cpath, rgb, _hc) in enumerate(reps):
                    obj = f"m_{k_i}"
                    cmd.load(str(cpath), obj)
                    cmd.hide("everything", obj)
                    cmd.show("sticks", f"{obj} and chain C")
                    cmd.set("stick_radius", 0.20, f"{obj} and chain C")
                    cmd.set_color(f"c_{tl}", rgb)
                    cmd.color(f"c_{tl}", f"{obj} and chain C")

            swatches = [(f"{tid} Crystal", _hex_to_rgb255(TOOL_COLORS["crystal"]))] + [
                (lbl, _hex_to_rgb255(hc)) for _, lbl, _, _, hc in aligned_reps
            ]
            _capture_3view_pymol(
                align_dir / f"align_{tid}_controls_3d.png",
                (
                    f"{tid} ({pep}) Minimized Cluster-0 Medoids vs "
                    f"{tinfo['resolution_angstrom']} A Crystal Structure"
                ),
                swatches,
                _setup_ctrl,
                align_dir,
            )

            cxc = [
                f"# UCSF ChimeraX script: {tid} ({pep}) Control Alignment",
                "close all",
                "set bgColor white",
                "lighting soft",
                "graphics silhouettes true",
                f"open aligned_structures/{ref_cif.name}",
                "color #1 #cccccc",
                "color #1/C #111111",
                "hide #1 atoms",
                "cartoon #1/A,B",
                "transparency #1/A,B 45 cartoons",
                "show #1/C atoms",
                "style #1/C stick",
            ]
            for idx_m, (_, _, cpath, _, hc) in enumerate(aligned_reps, start=2):
                cxc.extend(
                    [
                        f"open aligned_structures/{cpath.name}",
                        f"color #{idx_m} {hc}",
                        f"hide #{idx_m} atoms",
                        f"hide #{idx_m} cartoons",
                        f"show #{idx_m}/C atoms",
                        f"style #{idx_m}/C stick",
                    ]
                )
            cxc.extend(["view #1/C", "zoom 0.6"])
            (chx_dir / f"align_{tid}.cxc").write_text("\n".join(cxc) + "\n", encoding="utf-8")
        else:
            # Target: show MHC reference cartoon + top distinct pooled clusters (size>=2) + tool c0s
            pool_cls = [c for c in b["pool_g_ca075"]["clusters"] if c["size"] >= 2][:5]
            if not pool_cls:
                pool_cls = b["pool_g_ca075"]["clusters"][:4]
            ref_med_i = pool_cls[0]["medoid_idx"]
            ref_model = b["min_models"][ref_med_i]
            assert ref_model.path is not None
            ref_cif = chx_struct_dir / f"{tid}_pooled_C0_{ref_model.tool}_{ref_model.sample_id}.cif"
            _write_aligned_cif(ref_model.path, ref_grv, ref_model, ref_cif)

            # Display all 4 tool c0 medoids plus any distinct pooled basin C1+ not yet included
            target_reps: list[tuple[str, str, Path, list[float], str]] = []
            shown_idx: set[int] = set()
            for tool in TOOLS:
                m0_i = b["tool_cluster_info"][tool]["med0_global"]
                mm = b["min_models"][m0_i]
                assert mm.path is not None
                out_c = chx_struct_dir / f"{tid}_{tool}_c0_{mm.sample_id}.cif"
                _write_aligned_cif(mm.path, ref_grv, mm, out_c)
                shown_idx.add(m0_i)
                target_reps.append(
                    (tool, f"{TOOL_LABELS[tool]} c0", out_c, PYMOL_COLORS[tool], TOOL_COLORS[tool])
                )
            for ci, cl in enumerate(pool_cls):
                mi = cl["medoid_idx"]
                if mi in shown_idx:
                    continue
                mm = b["min_models"][mi]
                assert mm.path is not None
                out_c = (
                    chx_struct_dir
                    / f"{tid}_pooled_C{cl['cluster_id']}_{mm.tool}_{mm.sample_id}.cif"
                )
                _write_aligned_cif(mm.path, ref_grv, mm, out_c)
                shown_idx.add(mi)
                extra_rgb = [[0.79, 0.54, 0.02], [0.02, 0.71, 0.83], [0.86, 0.15, 0.15]]
                extra_hex = ["#CA8A04", "#06B6D4", "#DC2626"]
                target_reps.append(
                    (
                        f"pool_c{cl['cluster_id']}",
                        f"Pooled C{cl['cluster_id']} ({cl['size']}/80, {mm.tool})",
                        out_c,
                        extra_rgb[ci % len(extra_rgb)],
                        extra_hex[ci % len(extra_hex)],
                    )
                )

            def _setup_tgt(
                cmd: Any, view_idx: int, rc: Path = ref_cif, reps: Any = target_reps
            ) -> None:
                cmd.load(str(rc), "ref_mhc")
                cmd.select("pep_ref", "ref_mhc and chain C")
                cmd.hide("everything", "ref_mhc")
                cmd.show("cartoon", "ref_mhc and (chain A or chain B)")
                cmd.color("gray75", "ref_mhc and (chain A or chain B)")
                cmd.set(
                    "cartoon_transparency",
                    0.35 if view_idx < 2 else 0.15,
                    "ref_mhc and (chain A or chain B)",
                )
                for k_i, (rkey, _lbl, cpath, rgb, _hc) in enumerate(reps):
                    obj = f"t_{k_i}"
                    cmd.load(str(cpath), obj)
                    cmd.hide("everything", obj)
                    cmd.show("sticks", f"{obj} and chain C")
                    cmd.set("stick_radius", 0.21, f"{obj} and chain C")
                    cmd.set_color(f"tc_{rkey}", rgb)
                    cmd.color(f"tc_{rkey}", f"{obj} and chain C")

            swatches = [(lbl, _hex_to_rgb255(hc)) for _, lbl, _, _, hc in target_reps]
            _capture_3view_pymol(
                align_dir / f"align_{tid}_conformers_3d.png",
                (
                    f"{tid} ({pep}) Candidate Conformations Across 4 Methods "
                    "(Aligned on HLA-A*02:01 Groove)"
                ),
                swatches,
                _setup_tgt,
                align_dir,
            )

            cxc = [
                f"# UCSF ChimeraX script: {tid} ({pep}) Candidate Conformations for TCR Design",
                "close all",
                "set bgColor white",
                "lighting soft",
                "graphics silhouettes true",
                f"open aligned_structures/{ref_cif.name}",
                "color #1 #cccccc",
                "hide #1 atoms",
                "cartoon #1/A,B",
                "transparency #1/A,B 45 cartoons",
            ]
            for idx_m, (_, _, cpath, _, hc) in enumerate(target_reps, start=2):
                cxc.extend(
                    [
                        f"open aligned_structures/{cpath.name}",
                        f"color #{idx_m} {hc}",
                        f"hide #{idx_m} atoms",
                        f"hide #{idx_m} cartoons",
                        f"show #{idx_m}/C atoms",
                        f"style #{idx_m}/C stick",
                    ]
                )
            cxc.extend(["view #1/C", "zoom 0.6"])
            (chx_dir / f"align_{tid}_conformers.cxc").write_text(
                "\n".join(cxc) + "\n", encoding="utf-8"
            )

    print(
        f"[Analysis Complete] Run={run_name} | {len(df_all)} models across {target_ids} | "
        f"Total Cost=${cost_payload['total_cost_usd']:.2f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 4-method pMHC ensemble run")
    parser.add_argument("--run-name", default="20261214-pMHC-ensemble-run")
    parser.add_argument("--target-ids", default="21EX,27EV,YLS,AID")
    args = parser.parse_args()
    run_analysis(args.run_name, [t.strip() for t in args.target_ids.split(",") if t.strip()])


if __name__ == "__main__":
    main()
