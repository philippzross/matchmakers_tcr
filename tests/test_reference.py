"""Tests for TCRAFT competition reference loading and integrity."""

from __future__ import annotations

from matchmakers_tcr.reference import CANONICAL_AMINO_ACIDS, load_reference


def test_tcraft_gene_counts_and_anchors() -> None:
    ref = load_reference()

    assert len(ref.trav) == 45
    assert len(ref.traj) == 60
    assert len(ref.trbv) == 47
    assert len(ref.trbj) == 12

    # Every V gene ends with conserved C
    assert all(seq.endswith("C") for seq in ref.trav.values())
    assert all(seq.endswith("C") for seq in ref.trbv.values())

    # All TRBJ start with F; TRAJ33/38/55 start with W and all other TRAJ start with F
    assert all(seq.startswith("F") for seq in ref.trbj.values())
    assert set(ref.w_anchor_traj_genes) == {"TRAJ33", "TRAJ38", "TRAJ55"}
    for gene, seq in ref.traj.items():
        expected = "W" if gene in {"TRAJ33", "TRAJ38", "TRAJ55"} else "F"
        assert seq.startswith(expected), f"{gene} unexpectedly starts with {seq[0]!r}"

    # All sequences use canonical 20 amino acids only
    for table in (ref.trav, ref.traj, ref.trbv, ref.trbj):
        for seq in table.values():
            assert set(seq) <= CANONICAL_AMINO_ACIDS

    assert len(ref.trac) == 140
    assert len(ref.trbc) == 179
    assert set(ref.trac) <= CANONICAL_AMINO_ACIDS
    assert set(ref.trbc) <= CANONICAL_AMINO_ACIDS


def test_targets_and_constraints() -> None:
    ref = load_reference()

    assert ref.cdr3_min_length == 10
    assert ref.cdr3_max_length == 18
    assert ref.max_designs_per_target == 200
    assert ref.guaranteed_tested_per_target == 100

    assert len(ref.targets) == 2
    assert ref.target_by_number[1].peptide == "YLSGLNYLV"
    assert ref.target_by_number[1].hla_allele == "HLA-A*02:01"
    assert ref.target_by_number[2].peptide == "AIDAALTFV"
    assert ref.target_by_number[2].hla_allele == "HLA-A*02:01"
