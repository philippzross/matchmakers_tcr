"""Build and export competition-formatted submission CSV files."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from matchmakers_tcr.assembly import assemble_tcr
from matchmakers_tcr.reference import (
    SUBMISSION_COLUMNS,
    CompetitionReference,
    TargetEpitope,
    load_reference,
)


@dataclass(frozen=True)
class DesignCandidate:
    """Minimal specification of a single TCR design before full-chain assembly."""

    v_alpha: str
    v_beta: str
    cdr3_alpha: str
    cdr3_beta: str
    j_alpha: str
    j_beta: str
    epitope: str
    rank: int | None = None


def resolve_target(raw_epitope: str | int, ref: CompetitionReference) -> TargetEpitope:
    """Resolve an epitope peptide sequence or epitope number (1/2) to TargetEpitope."""
    key = str(raw_epitope).strip()
    if key in ref.target_by_peptide:
        return ref.target_by_peptide[key]
    if key.isdigit() and int(key) in ref.target_by_number:
        return ref.target_by_number[int(key)]
    valid = ", ".join(f"{t.epitope_number} ({t.peptide})" for t in ref.targets)
    raise ValueError(f"Unknown epitope {raw_epitope!r}. Expected one of: {valid}")


def build_submission_rows(
    candidates: Iterable[DesignCandidate],
    team_name: str,
    ref: CompetitionReference | None = None,
    *,
    auto_rank: bool = False,
) -> list[dict[str, str]]:
    """Assemble candidates into competition-schema submission rows sorted by (epitope, rank)."""
    reference = ref or load_reference()
    if not re.fullmatch(reference.team_name_pattern, team_name):
        raise ValueError(
            f"Invalid team_name {team_name!r}: must match {reference.team_name_pattern} "
            "(lowercase letters, digits, and hyphens only)."
        )

    counters: dict[int, int] = defaultdict(int)
    keyed_rows: list[tuple[int, int, dict[str, str]]] = []

    for idx, cand in enumerate(candidates, start=1):
        target = resolve_target(cand.epitope, reference)
        if auto_rank:
            counters[target.epitope_number] += 1
            rank = counters[target.epitope_number]
        else:
            if cand.rank is None:
                raise ValueError(
                    f"Candidate #{idx} is missing `rank`. "
                    "Provide explicit ranks or set auto_rank=True."
                )
            rank = int(cand.rank)

        assembled = assemble_tcr(
            v_alpha=cand.v_alpha.strip(),
            cdr3_alpha=cand.cdr3_alpha.strip(),
            j_alpha=cand.j_alpha.strip(),
            v_beta=cand.v_beta.strip(),
            cdr3_beta=cand.cdr3_beta.strip(),
            j_beta=cand.j_beta.strip(),
            ref=reference,
            strict=True,
        )

        row = {
            "Sample_id": f"{team_name}_{target.epitope_number}_{rank}",
            "V_alpha": assembled.v_alpha,
            "V_beta": assembled.v_beta,
            "CDR3_alpha": assembled.cdr3_alpha,
            "CDR3_beta": assembled.cdr3_beta,
            "J_alpha": assembled.j_alpha,
            "J_beta": assembled.j_beta,
            "Alpha Sequence": assembled.alpha_full,
            "Beta Sequence": assembled.beta_full,
            "Epitope": target.peptide,
            "Rank": str(rank),
        }
        keyed_rows.append((target.epitope_number, rank, row))

    keyed_rows.sort(key=lambda item: (item[0], item[1]))
    return [row for _, _, row in keyed_rows]


def read_candidates_csv(path: Path | str) -> list[DesignCandidate]:
    """Read design candidates from a CSV containing V/J/CDR3/Epitope (and optional Rank)."""
    required = {"V_alpha", "V_beta", "CDR3_alpha", "CDR3_beta", "J_alpha", "J_beta", "Epitope"}
    candidates: list[DesignCandidate] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Candidate CSV is empty: {path}")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"Candidate CSV is missing required columns: {missing}")

        for row_num, row in enumerate(reader, start=2):
            raw_rank = (row.get("Rank") or "").strip()
            rank: int | None
            if raw_rank == "":
                rank = None
            else:
                try:
                    rank = int(raw_rank)
                except ValueError as exc:
                    raise ValueError(
                        f"Row {row_num}: Rank {raw_rank!r} is not an integer."
                    ) from exc

            candidates.append(
                DesignCandidate(
                    v_alpha=(row["V_alpha"] or "").strip(),
                    v_beta=(row["V_beta"] or "").strip(),
                    cdr3_alpha=(row["CDR3_alpha"] or "").strip(),
                    cdr3_beta=(row["CDR3_beta"] or "").strip(),
                    j_alpha=(row["J_alpha"] or "").strip(),
                    j_beta=(row["J_beta"] or "").strip(),
                    epitope=(row["Epitope"] or "").strip(),
                    rank=rank,
                )
            )
    return candidates


def write_submission_csv(rows: Iterable[dict[str, str]], output_path: Path | str) -> Path:
    """Write submission rows to UTF-8 CSV (no BOM) using exact competition columns."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUBMISSION_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in SUBMISSION_COLUMNS})
    return out
