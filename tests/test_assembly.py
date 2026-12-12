"""Tests for TCR alpha/beta sequence assembly."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from matchmakers_tcr.assembly import assemble_alpha, assemble_beta, assemble_tcr
from matchmakers_tcr.reference import default_reference_dir, load_reference


def test_matches_official_sample_submission_byte_for_byte() -> None:
    sample_path = Path(default_reference_dir()) / "sample_submission.csv"
    with sample_path.open("r", encoding="utf-8", newline="") as fh:
        row = next(csv.DictReader(fh))

    assembled = assemble_tcr(
        v_alpha=row["V_alpha"],
        cdr3_alpha=row["CDR3_alpha"],
        j_alpha=row["J_alpha"],
        v_beta=row["V_beta"],
        cdr3_beta=row["CDR3_beta"],
        j_beta=row["J_beta"],
    )

    assert assembled.alpha_full == row["Alpha Sequence"]
    assert assembled.beta_full == row["Beta Sequence"]
    assert assembled.alpha_full.startswith(assembled.alpha_variable)
    assert assembled.beta_full.startswith(assembled.beta_variable)


@pytest.mark.parametrize("j_gene", ["TRAJ33", "TRAJ38", "TRAJ55"])
def test_w_anchor_traj_assembly_no_duplication(j_gene: str) -> None:
    ref = load_reference()
    cdr3 = "CAVRDSNYQLIW"
    seq = assemble_alpha("TRAV1-2", cdr3, j_gene, ref, include_constant=False)

    # Confirm conserved C and conserved W are not duplicated at junctions
    expected = ref.trav["TRAV1-2"][:-1] + cdr3 + ref.traj[j_gene][1:]
    assert seq == expected
    assert "CCAV" not in seq
    assert "WW" not in seq


def test_w_anchor_traj_rejects_f_ending_cdr3() -> None:
    with pytest.raises(ValueError, match="must end with conserved 'W'"):
        assemble_alpha("TRAV1-2", "CAVRDSNYQLIF", "TRAJ33")


def test_rejects_length_out_of_bounds() -> None:
    with pytest.raises(ValueError, match="between 10 and 18"):
        assemble_beta("TRBV12-3", "CASSLGYTF", "TRBJ1-1")  # length 9

    with pytest.raises(ValueError, match="between 10 and 18"):
        assemble_beta("TRBV12-3", "CASSAAAAAAAAAAAAQYF", "TRBJ2-7")  # length 19


def test_rejects_unknown_gene() -> None:
    with pytest.raises(KeyError, match="Unknown TCRAFT V_beta"):
        assemble_beta("TRBV12-3*01", "CASSPSGWEQYF", "TRBJ2-7")
