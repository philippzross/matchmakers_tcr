"""Reference data loader for the MATCHMAKERS TCR Design Challenge."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Literal

CANONICAL_AMINO_ACIDS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")

SUBMISSION_COLUMNS: tuple[str, ...] = (
    "Sample_id",
    "V_alpha",
    "V_beta",
    "CDR3_alpha",
    "CDR3_beta",
    "J_alpha",
    "J_beta",
    "Alpha Sequence",
    "Beta Sequence",
    "Epitope",
    "Rank",
)


@dataclass(frozen=True)
class TargetEpitope:
    """Single peptide-HLA competition target."""

    epitope_number: int
    peptide: str
    hla_allele: str


@dataclass(frozen=True)
class CompetitionReference:
    """Immutable container holding TCRAFT germline segments, constants, and targets."""

    trav: dict[str, str]
    traj: dict[str, str]
    trbv: dict[str, str]
    trbj: dict[str, str]
    trac: str
    trbc: str
    targets: tuple[TargetEpitope, ...]
    cdr3_min_length: int = 10
    cdr3_max_length: int = 18
    max_designs_per_target: int = 200
    guaranteed_tested_per_target: int = 100
    team_name_pattern: str = r"^[a-z0-9-]+$"
    submission_deadline_pst: str = "2026-12-22T10:00:00-08:00"

    @property
    def target_by_peptide(self) -> dict[str, TargetEpitope]:
        return {target.peptide: target for target in self.targets}

    @property
    def target_by_number(self) -> dict[int, TargetEpitope]:
        return {target.epitope_number: target for target in self.targets}

    @property
    def w_anchor_traj_genes(self) -> tuple[str, ...]:
        """Return TRAJ genes whose conserved J anchor residue is W instead of F."""
        return tuple(gene for gene, seq in self.traj.items() if seq.startswith("W"))

    def expected_v_anchor(self, chain: Literal["alpha", "beta"], v_gene: str) -> str:
        """Return the conserved N-terminal CDR3 residue contributed by the V gene ('C')."""
        genes = self.trav if chain == "alpha" else self.trbv
        return genes[v_gene][-1]

    def expected_j_anchor(self, chain: Literal["alpha", "beta"], j_gene: str) -> str:
        """Return the conserved C-terminal CDR3 residue contributed by the J gene ('F' or 'W')."""
        genes = self.traj if chain == "alpha" else self.trbj
        return genes[j_gene][0]


def default_reference_dir() -> Path:
    """Locate `data/reference` from environment variable or repository root."""
    env_dir = os.environ.get("MATCHMAKERS_REF_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "data" / "reference"


def _load_gene_csv(path: Path) -> dict[str, str]:
    genes: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            gene = row["gene"].strip()
            seq = row["sequence"].strip()
            if gene in genes:
                raise ValueError(f"Duplicate gene identifier {gene!r} in {path}")
            genes[gene] = seq
    return genes


@lru_cache(maxsize=4)
def _load_reference_cached(resolved_dir: Path) -> CompetitionReference:
    if not resolved_dir.is_dir():
        raise FileNotFoundError(
            f"Competition reference directory not found: {resolved_dir}. "
            "Run `python3 scripts/extract_reference.py` or set MATCHMAKERS_REF_DIR."
        )

    trav = _load_gene_csv(resolved_dir / "trav.csv")
    traj = _load_gene_csv(resolved_dir / "traj.csv")
    trbv = _load_gene_csv(resolved_dir / "trbv.csv")
    trbj = _load_gene_csv(resolved_dir / "trbj.csv")

    constants = json.loads((resolved_dir / "constant_regions.json").read_text(encoding="utf-8"))
    meta = json.loads((resolved_dir / "targets.json").read_text(encoding="utf-8"))
    constraints = meta["constraints"]
    targets = tuple(
        TargetEpitope(
            epitope_number=int(item["epitope_number"]),
            peptide=str(item["peptide"]),
            hla_allele=str(item["hla_allele"]),
        )
        for item in meta["targets"]
    )

    return CompetitionReference(
        trav=trav,
        traj=traj,
        trbv=trbv,
        trbj=trbj,
        trac=str(constants["TRAC"]),
        trbc=str(constants["TRBC"]),
        targets=targets,
        cdr3_min_length=int(constraints["cdr3_min_length"]),
        cdr3_max_length=int(constraints["cdr3_max_length"]),
        max_designs_per_target=int(constraints["max_designs_per_target"]),
        guaranteed_tested_per_target=int(constraints["guaranteed_tested_per_target"]),
        team_name_pattern=str(constraints["team_name_pattern"]),
        submission_deadline_pst=str(meta["timeline"]["submission_deadline_pst"]),
    )


def load_reference(reference_dir: Path | str | None = None) -> CompetitionReference:
    """Load the TCRAFT gene sets, constant regions, and competition target metadata."""
    resolved = Path(reference_dir).resolve() if reference_dir else default_reference_dir().resolve()
    return _load_reference_cached(resolved)


def reference_with_targets(
    ref: CompetitionReference,
    targets: Sequence[TargetEpitope],
    *,
    max_designs_per_target: int | None = None,
    guaranteed_tested_per_target: int | None = None,
) -> CompetitionReference:
    """Return a copy of ``ref`` scoped to custom ``targets`` and optional sizing caps."""
    return replace(
        ref,
        targets=tuple(targets),
        max_designs_per_target=(
            ref.max_designs_per_target
            if max_designs_per_target is None
            else int(max_designs_per_target)
        ),
        guaranteed_tested_per_target=(
            ref.guaranteed_tested_per_target
            if guaranteed_tested_per_target is None
            else int(guaranteed_tested_per_target)
        ),
    )
