#!/usr/bin/env python3
"""Prepare Scope D (Top-50 YLS + Top-50 AID) inputs and MSA cache for Mol-1 verification.

Extracts the exact 100 Top-50 finalists from ``submissions/pross-tfold.csv``, preserves their
original ``DesignedCandidateRecord`` rows and ``candidate_id`` values by joining through
``final_400_master_metrics_with_protenix.csv`` and ``designed_candidates.csv``, copies (never
symlinks) the required cached HLA/B2M/V-gene ``.a3m`` files into an isolated verification cache,
runs ``prepare_cofold_jobs(..., engines=("mol1",), include_decoys=False, template_matrix=False)``
for both the 1-candidate pilot (``YLS`` Rank #1) and full Scope D (100 candidates = 200 jobs),
and validates every generated Mol-1 JSON and referenced ``.a3m`` file.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matchmakers_tcr.assembly import assemble_alpha, assemble_beta  # noqa: E402
from matchmakers_tcr.pipelines.cofold_screen import (  # noqa: E402
    prepare_cofold_jobs,
    reference_for_manifest,
)
from matchmakers_tcr.pipelines.msa_cache import (  # noqa: E402
    aligned_col_count,
    parse_a3m_text,
    safe_gene_name,
)
from matchmakers_tcr.pipelines.schemas import (  # noqa: E402
    DESIGNED_CANDIDATE_COLUMNS,
    DesignedCandidateRecord,
    DesignManifest,
    load_design_manifest,
    read_records_csv,
    write_records_csv,
)
from matchmakers_tcr.reference import CompetitionReference  # noqa: E402

DEFAULT_SUBMISSION = Path("submissions/pross-tfold.csv")
DEFAULT_MASTER = Path(
    "experiments/tcr_design/20261221-full-scale/analysis/"
    "final_400_master_metrics_with_protenix.csv"
)
DEFAULT_DESIGNED = Path("experiments/tcr_design/20261221-full-scale/designed_candidates.csv")
DEFAULT_SOURCE_MSA_DIR = Path(
    "experiments/tcr_design/20261221-full-scale/cofold/stage3b_protenix_msa/msa_cache"
)
DEFAULT_MANIFEST = Path("configs/tcr_design_manifest.json")
DEFAULT_OUT_DIR = Path("experiments/tcr_design/20261223-mol1-verification")

RANK_MAP_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "Sample_id",
    "Target",
    "Epitope",
    "Rank",
    "V_alpha",
    "J_alpha",
    "CDR3_alpha",
    "V_beta",
    "J_beta",
    "CDR3_beta",
    "design_conformer_id",
    "scaffold_id",
)

EXPECTED_CHAINS: tuple[str, ...] = ("A", "B", "C", "D", "E")


def _candidate_key(row: dict[str, str]) -> tuple[str, str, str, str, str, str, str]:
    return (
        row["Epitope"].strip(),
        row["V_alpha"].strip(),
        row["J_alpha"].strip(),
        row["CDR3_alpha"].strip(),
        row["V_beta"].strip(),
        row["J_beta"].strip(),
        row["CDR3_beta"].strip(),
    )


def _dir_size_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
    return total


def _validate_a3m_file(path: Path, expected_seq: str) -> tuple[int, int]:
    """Validate an A3M file is a regular file matching ``expected_seq`` verbatim."""
    if path.is_symlink():
        raise ValueError(f"Expected regular file, found symlink: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing A3M file: {path}")
    recs = parse_a3m_text(path.read_text(encoding="utf-8"))
    if not recs:
        raise ValueError(f"Empty A3M file: {path}")
    first_seq = recs[0][1]
    if first_seq != expected_seq:
        raise ValueError(
            f"Query sequence mismatch in {path}: "
            f"got len={len(first_seq)} ({first_seq[:24]}...), "
            f"expected len={len(expected_seq)} ({expected_seq[:24]}...)"
        )
    exp_len = len(expected_seq)
    bad_cols = sum(1 for _, seq in recs if aligned_col_count(seq) != exp_len)
    if bad_cols:
        raise ValueError(
            f"A3M column mismatch in {path}: {bad_cols}/{len(recs)} rows != {exp_len}"
        )
    return len(recs), exp_len


def extract_top_k_finalists(
    submission_csv: Path,
    master_csv: Path,
    designed_csv: Path,
    manifest: DesignManifest,
    ref: CompetitionReference,
    top_k: int,
) -> tuple[list[DesignedCandidateRecord], list[dict[str, str]], DesignedCandidateRecord]:
    """Join Top-K submission rows per target back to exact ``DesignedCandidateRecord`` rows."""
    target_by_peptide = {spec.peptide: spec.target_id for spec in manifest.targets.values()}
    target_order = {
        spec.target_id: spec.epitope_number
        for spec in manifest.targets.values()
    }

    with submission_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        sub_rows = [r for r in csv.DictReader(fh) if int(r["Rank"]) <= top_k]

    expected_total = top_k * len(manifest.targets)
    if len(sub_rows) != expected_total:
        raise ValueError(
            f"Expected {expected_total} Top-{top_k} submission rows, found {len(sub_rows)}"
        )

    with master_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        master_by_key: dict[tuple[str, ...], list[dict[str, str]]] = {}
        for row in csv.DictReader(fh):
            master_by_key.setdefault(_candidate_key(row), []).append(row)

    designed_by_id = {
        rec.candidate_id: rec for rec in read_records_csv(designed_csv, DesignedCandidateRecord)
    }

    joined: list[tuple[int, int, DesignedCandidateRecord, dict[str, str]]] = []
    seen_cids: set[str] = set()
    seen_sids: set[str] = set()
    per_target_counts: dict[str, int] = {tid: 0 for tid in target_order}

    for sub in sub_rows:
        sid = sub["Sample_id"].strip()
        epi = sub["Epitope"].strip()
        rank = int(sub["Rank"])
        if epi not in target_by_peptide:
            raise ValueError(f"Unknown epitope {epi!r} for {sid}")
        target_id = target_by_peptide[epi]

        key = _candidate_key(sub)
        matches = master_by_key.get(key, [])
        if len(matches) != 1:
            raise ValueError(
                f"Expected unique master match for {sid} ({key}), found {len(matches)}"
            )
        m = matches[0]
        if int(m["Rank"]) != rank:
            raise ValueError(
                f"Rank mismatch for {sid}: submission={rank}, master={m['Rank']}"
            )
        if m["target_id"].strip() != target_id:
            raise ValueError(
                f"Target mismatch for {sid}: expected={target_id}, master={m['target_id']}"
            )

        cid = m["candidate_id"].strip()
        if cid in seen_cids or sid in seen_sids:
            raise ValueError(f"Duplicate finalist detected: {cid} / {sid}")
        seen_cids.add(cid)
        seen_sids.add(sid)

        if cid not in designed_by_id:
            raise KeyError(f"candidate_id {cid!r} missing from {designed_csv}")
        rec = designed_by_id[cid]

        if (
            rec.target_id != target_id
            or rec.Epitope != epi
            or rec.V_alpha != sub["V_alpha"].strip()
            or rec.J_alpha != sub["J_alpha"].strip()
            or rec.CDR3_alpha != sub["CDR3_alpha"].strip()
            or rec.V_beta != sub["V_beta"].strip()
            or rec.J_beta != sub["J_beta"].strip()
            or rec.CDR3_beta != sub["CDR3_beta"].strip()
        ):
            raise ValueError(f"DesignedCandidateRecord mismatch for {cid} vs {sid}")

        alpha_full = assemble_alpha(
            rec.V_alpha, rec.CDR3_alpha, rec.J_alpha, ref, include_constant=True
        )
        beta_full = assemble_beta(
            rec.V_beta, rec.CDR3_beta, rec.J_beta, ref, include_constant=True
        )
        if alpha_full != sub["Alpha Sequence"].strip():
            raise ValueError(f"Assembled alpha sequence mismatch for {sid} ({cid})")
        if beta_full != sub["Beta Sequence"].strip():
            raise ValueError(f"Assembled beta sequence mismatch for {sid} ({cid})")

        rank_map_row = {
            "candidate_id": cid,
            "Sample_id": sid,
            "Target": target_id,
            "Epitope": epi,
            "Rank": str(rank),
            "V_alpha": rec.V_alpha,
            "J_alpha": rec.J_alpha,
            "CDR3_alpha": rec.CDR3_alpha,
            "V_beta": rec.V_beta,
            "J_beta": rec.J_beta,
            "CDR3_beta": rec.CDR3_beta,
            "design_conformer_id": rec.design_conformer_id,
            "scaffold_id": rec.scaffold_id,
        }
        joined.append((target_order[target_id], rank, rec, rank_map_row))
        per_target_counts[target_id] += 1

    for tid, cnt in sorted(per_target_counts.items()):
        if cnt != top_k:
            raise ValueError(f"Expected {top_k} finalists for {tid}, got {cnt}")

    joined.sort(key=lambda item: (item[0], item[1]))
    records = [item[2] for item in joined]
    rank_map_rows = [item[3] for item in joined]

    pilots = [
        item[2]
        for item in joined
        if item[3]["Target"] == "YLS" and int(item[3]["Rank"]) == 1
    ]
    if len(pilots) != 1:
        raise ValueError(f"Expected exactly 1 YLS Rank #1 pilot candidate, found {len(pilots)}")

    return records, rank_map_rows, pilots[0]


def copy_and_verify_msa_cache(
    source_msa_dir: Path,
    dst_msa_dir: Path,
    candidates: list[DesignedCandidateRecord],
    manifest: DesignManifest,
    ref: CompetitionReference,
) -> dict[str, Any]:
    """Copy HLA, B2M, and required V-gene A3Ms as regular files and verify sequence integrity."""
    if dst_msa_dir.exists():
        shutil.rmtree(dst_msa_dir)
    dst_v_dir = dst_msa_dir / "v_genes"
    dst_v_dir.mkdir(parents=True, exist_ok=True)

    core_specs = (
        ("heavy_unpaired.a3m", manifest.hla_a0201_heavy_seq),
        ("heavy_paired.a3m", manifest.hla_a0201_heavy_seq),
        ("b2m_unpaired.a3m", manifest.human_b2m_seq),
        ("b2m_paired.a3m", manifest.human_b2m_seq),
    )
    core_stats: dict[str, dict[str, int]] = {}
    for fname, exp_seq in core_specs:
        src = source_msa_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing source core MSA: {src}")
        dst = dst_msa_dir / fname
        shutil.copy2(src, dst)
        depth, seq_len = _validate_a3m_file(dst, exp_seq)
        core_stats[fname] = {"depth": depth, "seq_len": seq_len}

    trav_genes = sorted({c.V_alpha for c in candidates})
    trbv_genes = sorted({c.V_beta for c in candidates})
    v_specs: list[tuple[str, str, str]] = [
        ("alpha", g, ref.trav[g]) for g in trav_genes
    ] + [("beta", g, ref.trbv[g]) for g in trbv_genes]

    v_depths: list[int] = []
    trav_depths: list[int] = []
    trbv_depths: list[int] = []
    v_gene_stats: dict[str, dict[str, Any]] = {}

    for chain, gene, exp_seq in v_specs:
        safe = safe_gene_name(gene)
        fname = f"{safe}_unpaired.a3m"
        src = source_msa_dir / "v_genes" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing source V-gene MSA for {gene}: {src}")
        dst = dst_v_dir / fname
        shutil.copy2(src, dst)
        depth, seq_len = _validate_a3m_file(dst, exp_seq)
        v_depths.append(depth)
        if chain == "alpha":
            trav_depths.append(depth)
        else:
            trbv_depths.append(depth)
        v_gene_stats[gene] = {"chain": chain, "depth": depth, "seq_len": seq_len, "file": fname}

    core_plus_v_bytes = _dir_size_bytes(dst_msa_dir)
    return {
        "core": core_stats,
        "n_trav": len(trav_genes),
        "n_trbv": len(trbv_genes),
        "n_v_genes": len(v_specs),
        "v_depth_min": min(v_depths),
        "v_depth_median": int(statistics.median(v_depths)),
        "v_depth_max": max(v_depths),
        "trav_depth_min": min(trav_depths),
        "trav_depth_median": int(statistics.median(trav_depths)),
        "trav_depth_max": max(trav_depths),
        "trbv_depth_min": min(trbv_depths),
        "trbv_depth_median": int(statistics.median(trbv_depths)),
        "trbv_depth_max": max(trbv_depths),
        "core_plus_v_mb": round(core_plus_v_bytes / (1024 * 1024), 2),
        "v_genes": v_gene_stats,
    }


def validate_prepared_mol1_dir(
    prepared_dir: Path,
    expected_job_count: int,
    *,
    a3m_cache: dict[str, tuple[str, int, int]] | None = None,
) -> dict[str, Any]:
    """Validate every generated Mol-1 JSON, chain sequence, and referenced A3M file."""
    plan_path = prepared_dir / "cofold_jobs.json"
    batch_path = prepared_dir / "inputs" / "mol1_batch.json"
    mol1_dir = prepared_dir / "inputs" / "mol1"

    plan_jobs = json.loads(plan_path.read_text(encoding="utf-8"))
    batch_jobs = json.loads(batch_path.read_text(encoding="utf-8"))
    indiv_files = sorted(mol1_dir.glob("*.json"))

    if len(plan_jobs) != expected_job_count:
        raise ValueError(
            f"{plan_path}: expected {expected_job_count} jobs, got {len(plan_jobs)}"
        )
    if len(batch_jobs) != expected_job_count:
        raise ValueError(
            f"{batch_path}: expected {expected_job_count} jobs, got {len(batch_jobs)}"
        )
    if len(indiv_files) != expected_job_count:
        raise ValueError(
            f"{mol1_dir}: expected {expected_job_count} JSON files, got {len(indiv_files)}"
        )

    memo: dict[str, tuple[str, int, int]] = a3m_cache if a3m_cache is not None else {}

    def _check_a3m(path_str: str, expected_seq: str, label: str) -> None:
        if path_str in memo:
            first_seq, depth, bad_cols = memo[path_str]
        else:
            p = Path(path_str)
            if p.is_symlink():
                raise ValueError(f"{label}: MSA path is a symlink: {p}")
            if not p.is_file():
                raise FileNotFoundError(f"{label}: MSA path does not exist: {p}")
            recs = parse_a3m_text(p.read_text(encoding="utf-8"))
            if not recs:
                raise ValueError(f"{label}: empty A3M file: {p}")
            first_seq = recs[0][1]
            depth = len(recs)
            exp_len = len(first_seq)
            bad_cols = sum(1 for _, s in recs if aligned_col_count(s) != exp_len)
            memo[path_str] = (first_seq, depth, bad_cols)
        if first_seq != expected_seq:
            raise ValueError(
                f"{label}: A3M query mismatch for {path_str}: "
                f"got len={len(first_seq)}, expected len={len(expected_seq)}"
            )
        if depth < 1 or bad_cols != 0:
            raise ValueError(
                f"{label}: invalid A3M {path_str}: depth={depth}, bad_cols={bad_cols}"
            )

    def _validate_payload(payload: dict[str, Any], source_label: str) -> int:
        job_name = payload["name"]
        seqs = payload["sequences"]
        chain_ids = tuple(entry["proteinChain"]["id"][0] for entry in seqs)
        if chain_ids != EXPECTED_CHAINS:
            raise ValueError(
                f"{source_label} ({job_name}): expected chains {EXPECTED_CHAINS}, got {chain_ids}"
            )
        tokens = 0
        for entry in seqs:
            block = entry["proteinChain"]
            cid = block["id"][0]
            seq = block["sequence"]
            tokens += len(seq)
            for key in ("unpairedMsaPath", "pairedMsaPath"):
                if key not in block or not block[key]:
                    raise ValueError(f"{source_label} ({job_name}) chain {cid}: missing {key}")
                _check_a3m(block[key], seq, f"{source_label}/{job_name}/chain_{cid}/{key}")
        return tokens

    batch_by_name: dict[str, dict[str, Any]] = {}
    token_counts: list[int] = []
    for payload in batch_jobs:
        tokens = _validate_payload(payload, str(batch_path))
        token_counts.append(tokens)
        batch_by_name[payload["name"]] = payload

    indiv_names: set[str] = set()
    for fpath in indiv_files:
        loaded = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or len(loaded) != 1:
            raise ValueError(f"{fpath}: expected single-element JSON list")
        payload = loaded[0]
        _validate_payload(payload, str(fpath))
        if batch_by_name.get(payload["name"]) != payload:
            raise ValueError(f"{fpath}: payload differs from entry in {batch_path}")
        indiv_names.add(payload["name"])

    plan_names = {j["job_id"] for j in plan_jobs}
    if indiv_names != plan_names or set(batch_by_name) != plan_names:
        raise ValueError(f"{prepared_dir}: job name mismatch across plan/batch/individual JSONs")

    condition_counts: dict[str, int] = {}
    target_cond_counts: dict[str, int] = {}
    for j in plan_jobs:
        cond = j["condition"]
        key = f"{j['target_id']}:{cond}"
        condition_counts[cond] = condition_counts.get(cond, 0) + 1
        target_cond_counts[key] = target_cond_counts.get(key, 0) + 1

    return {
        "job_count": len(plan_jobs),
        "condition_counts": dict(sorted(condition_counts.items())),
        "target_condition_counts": dict(sorted(target_cond_counts.items())),
        "tokens_min": min(token_counts),
        "tokens_median": float(statistics.median(token_counts)),
        "tokens_max": max(token_counts),
        "validated_unique_a3m_paths": len(memo),
    }


def _write_rank_map_csv(rows: list[dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(RANK_MAP_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--designed", type=Path, default=DEFAULT_DESIGNED)
    parser.add_argument("--source-msa-dir", type=Path, default=DEFAULT_SOURCE_MSA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-k", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_design_manifest(args.manifest)
    ref = reference_for_manifest(manifest)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract Top-K finalists per target and YLS Rank #1 pilot.
    top_records, rank_map_rows, pilot_record = extract_top_k_finalists(
        submission_csv=args.submission,
        master_csv=args.master,
        designed_csv=args.designed,
        manifest=manifest,
        ref=ref,
        top_k=args.top_k,
    )

    top50_csv = out_dir / "top50_candidates.csv"
    rank_map_csv = out_dir / "top50_rank_map.csv"
    pilot_csv = out_dir / "pilot_candidate.csv"
    write_records_csv(top_records, top50_csv, DESIGNED_CANDIDATE_COLUMNS)
    _write_rank_map_csv(rank_map_rows, rank_map_csv)
    write_records_csv([pilot_record], pilot_csv, DESIGNED_CANDIDATE_COLUMNS)

    # 2. Copy (not symlink) HLA, B2M, and required V-gene A3Ms and validate lengths/sequences.
    msa_cache_dir = out_dir / "msa_cache"
    msa_stats = copy_and_verify_msa_cache(
        source_msa_dir=args.source_msa_dir,
        dst_msa_dir=msa_cache_dir,
        candidates=top_records,
        manifest=manifest,
        ref=ref,
    )

    # 3. Prepare Mol-1 inputs cleanly (paired Target + WT, no decoys, no templates).
    pilot_dir = out_dir / "pilot_prepared"
    scope_d_dir = out_dir / "scope_d_prepared"
    for pdir in (pilot_dir, scope_d_dir):
        if pdir.exists():
            shutil.rmtree(pdir)

    prepare_cofold_jobs(
        [pilot_record],
        manifest,
        pilot_dir,
        ref=ref,
        engines=("mol1",),
        include_decoys=False,
        template_matrix=False,
        msa_dir=msa_cache_dir,
    )
    prepare_cofold_jobs(
        top_records,
        manifest,
        scope_d_dir,
        ref=ref,
        engines=("mol1",),
        include_decoys=False,
        template_matrix=False,
        msa_dir=msa_cache_dir,
    )

    # 4. Validate every generated Mol-1 JSON and referenced A3M file verbatim.
    a3m_memo: dict[str, tuple[str, int, int]] = {}
    pilot_val = validate_prepared_mol1_dir(pilot_dir, expected_job_count=2, a3m_cache=a3m_memo)
    scope_d_val = validate_prepared_mol1_dir(
        scope_d_dir,
        expected_job_count=len(top_records) * 2,
        a3m_cache=a3m_memo,
    )

    # Confirm pilot entries in pilot_prepared match scope_d_prepared identically.
    pilot_batch = {
        j["name"]: j
        for j in json.loads((pilot_dir / "inputs" / "mol1_batch.json").read_text(encoding="utf-8"))
    }
    scope_d_batch = {
        j["name"]: j
        for j in json.loads(
            (scope_d_dir / "inputs" / "mol1_batch.json").read_text(encoding="utf-8")
        )
    }
    for name, payload in pilot_batch.items():
        if name not in scope_d_batch:
            raise ValueError(f"Pilot job {name} missing from scope_d_prepared")
        p_copy = json.loads(json.dumps(payload))
        s_copy = json.loads(json.dumps(scope_d_batch[name]))
        for entry in p_copy["sequences"]:
            if entry["proteinChain"]["id"] == ["C"]:
                entry["proteinChain"].pop("unpairedMsaPath", None)
                entry["proteinChain"].pop("pairedMsaPath", None)
        for entry in s_copy["sequences"]:
            if entry["proteinChain"]["id"] == ["C"]:
                entry["proteinChain"].pop("unpairedMsaPath", None)
                entry["proteinChain"].pop("pairedMsaPath", None)
        if p_copy != s_copy:
            raise ValueError(f"Pilot job {name} differs from Scope D counterpart")

    # 5. Compute disk stats (including generated padded chains/) and write summary JSON.
    total_msa_bytes = _dir_size_bytes(msa_cache_dir)
    n_chain_files = len(list((msa_cache_dir / "chains").glob("*.a3m")))
    total_msa_mb = round(total_msa_bytes / (1024 * 1024), 2)
    summary: dict[str, Any] = {
        "top_k_per_target": args.top_k,
        "n_candidates": len(top_records),
        "pilot_candidate_id": pilot_record.candidate_id,
        "pilot_sample_id": next(
            r["Sample_id"]
            for r in rank_map_rows
            if r["Target"] == "YLS" and int(r["Rank"]) == 1
        ),
        "files": {
            "top50_candidates_csv": str(top50_csv),
            "top50_rank_map_csv": str(rank_map_csv),
            "pilot_candidate_csv": str(pilot_csv),
            "msa_cache_dir": str(msa_cache_dir),
            "pilot_prepared_dir": str(pilot_dir),
            "scope_d_prepared_dir": str(scope_d_dir),
        },
        "msa_cache": {
            "core": msa_stats["core"],
            "n_trav": msa_stats["n_trav"],
            "n_trbv": msa_stats["n_trbv"],
            "n_v_genes": msa_stats["n_v_genes"],
            "v_depth_min": msa_stats["v_depth_min"],
            "v_depth_median": msa_stats["v_depth_median"],
            "v_depth_max": msa_stats["v_depth_max"],
            "trav_depth_min": msa_stats["trav_depth_min"],
            "trav_depth_median": msa_stats["trav_depth_median"],
            "trav_depth_max": msa_stats["trav_depth_max"],
            "trbv_depth_min": msa_stats["trbv_depth_min"],
            "trbv_depth_median": msa_stats["trbv_depth_median"],
            "trbv_depth_max": msa_stats["trbv_depth_max"],
            "n_padded_chain_a3m_files": n_chain_files,
            "core_plus_v_mb": msa_stats["core_plus_v_mb"],
            "total_msa_cache_mb": total_msa_mb,
        },
        "pilot_validation": pilot_val,
        "scope_d_validation": scope_d_val,
    }
    summary_path = out_dir / "prep_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 6. Print concise summary report.
    print(f"Prepared Scope D Mol-1 verification staging under: {out_dir}")
    print(f"  Candidates: {len(top_records)} (pilot: {summary['pilot_sample_id']} / "
          f"{pilot_record.candidate_id})")
    print(f"  Pilot jobs validated: {pilot_val['job_count']} "
          f"({pilot_val['target_condition_counts']})")
    print(f"  Scope D jobs validated: {scope_d_val['job_count']} "
          f"({scope_d_val['target_condition_counts']})")
    print(f"  Tokens (A+B+C+D+E): pilot={pilot_val['tokens_min']}..{pilot_val['tokens_max']} "
          f"| scope_d min={scope_d_val['tokens_min']} "
          f"median={scope_d_val['tokens_median']:.1f} "
          f"max={scope_d_val['tokens_max']}")
    core = msa_stats["core"]
    print(
        f"  Core MSA depths: "
        f"HLA unpaired={core['heavy_unpaired.a3m']['depth']} "
        f"paired={core['heavy_paired.a3m']['depth']} | "
        f"B2M unpaired={core['b2m_unpaired.a3m']['depth']} "
        f"paired={core['b2m_paired.a3m']['depth']}"
    )
    print(
        f"  V-gene MSA depths ({msa_stats['n_v_genes']} total: "
        f"{msa_stats['n_trav']} TRAV + {msa_stats['n_trbv']} TRBV): "
        f"all min={msa_stats['v_depth_min']} "
        f"median={msa_stats['v_depth_median']} "
        f"max={msa_stats['v_depth_max']} | "
        f"TRAV {msa_stats['trav_depth_min']}/{msa_stats['trav_depth_median']}/"
        f"{msa_stats['trav_depth_max']} | "
        f"TRBV {msa_stats['trbv_depth_min']}/{msa_stats['trbv_depth_median']}/"
        f"{msa_stats['trbv_depth_max']}"
    )
    print(
        f"  MSA cache disk size: core+v_genes={msa_stats['core_plus_v_mb']:.2f} MB | "
        f"total (incl. {n_chain_files} padded chain A3Ms)={total_msa_mb:.2f} MB"
    )
    print(f"  Unique A3M files validated (verbatim query + exact columns): {len(a3m_memo)}")
    print(f"  Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
