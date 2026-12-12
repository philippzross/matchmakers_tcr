"""Tests for strict MATCHMAKERS submission validation rules."""

from __future__ import annotations

from matchmakers_tcr.reference import SUBMISSION_COLUMNS
from matchmakers_tcr.submission import DesignCandidate, build_submission_rows
from matchmakers_tcr.validation import validate_submission_rows


def _sample_valid_rows() -> list[dict[str, str]]:
    candidates = [
        DesignCandidate(
            v_alpha="TRAV21",
            v_beta="TRBV12-3",
            cdr3_alpha="CAVRSSNDYKLSF",
            cdr3_beta="CASSPSGWEQYF",
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="YLSGLNYLV",
            rank=1,
        ),
        DesignCandidate(
            v_alpha="TRAV1-2",
            v_beta="TRBV6-5",
            cdr3_alpha="CAVRDSNYQLIW",
            cdr3_beta="CASSLGQAYEQYF",
            j_alpha="TRAJ33",
            j_beta="TRBJ2-7",
            epitope="1",
            rank=2,
        ),
        DesignCandidate(
            v_alpha="TRAV12-2",
            v_beta="TRBV19",
            cdr3_alpha="CAVNDYKLSF",
            cdr3_beta="CASSIRSSYEQYF",
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="AIDAALTFV",
            rank=1,
        ),
    ]
    return build_submission_rows(candidates, team_name="my-model-1")


def test_valid_submission_passes_cleanly() -> None:
    rows = _sample_valid_rows()
    report = validate_submission_rows(
        rows, fieldnames=SUBMISSION_COLUMNS, expected_team="my-model-1"
    )

    assert report.is_valid
    assert report.errors == ()
    assert report.warnings == ()
    assert report.summary["total_rows"] == 3
    assert report.summary["designs_per_epitope"] == {"YLSGLNYLV": 2, "AIDAALTFV": 1}
    assert report.summary["teams"] == ["my-model-1"]


def test_catches_duplicated_anchor_in_assembled_sequence() -> None:
    rows = _sample_valid_rows()
    # Simulate user accidentally duplicating conserved C in Alpha Sequence
    rows[0]["Alpha Sequence"] = rows[0]["Alpha Sequence"].replace("TYLCAV", "TYLCCAV")
    report = validate_submission_rows(rows, fieldnames=SUBMISSION_COLUMNS)

    assert not report.is_valid
    assert any(err.code == "ALPHA_ASSEMBLY_MISMATCH" for err in report.errors)


def test_catches_invalid_team_name_and_mismatched_sample_id() -> None:
    rows = _sample_valid_rows()
    rows[0]["Sample_id"] = "BadTeam_2_1"
    report = validate_submission_rows(rows, fieldnames=SUBMISSION_COLUMNS)

    codes = {err.code for err in report.errors}
    assert "INVALID_TEAM_NAME" in codes
    assert "SAMPLE_ID_EPITOPE_MISMATCH" in codes


def test_catches_rank_gaps_and_ties() -> None:
    rows = _sample_valid_rows()
    rows[1]["Rank"] = "3"
    rows[1]["Sample_id"] = "my-model-1_1_3"
    report = validate_submission_rows(rows, fieldnames=SUBMISSION_COLUMNS)

    assert any(err.code == "NON_CONSECUTIVE_RANKS" for err in report.errors)

    rows_tie = _sample_valid_rows()
    rows_tie[1]["Rank"] = "1"
    rows_tie[1]["Sample_id"] = "my-model-1_1_1"
    report_tie = validate_submission_rows(rows_tie, fieldnames=SUBMISSION_COLUMNS)
    codes = {err.code for err in report_tie.errors}
    assert "DUPLICATE_RANK" in codes
    assert "DUPLICATE_SAMPLE_ID" in codes


def test_catches_duplicate_design_within_epitope_and_warns_across_epitopes() -> None:
    rows = _sample_valid_rows()
    dup = dict(rows[0])
    dup["Rank"] = "3"
    dup["Sample_id"] = "my-model-1_1_3"
    rows.append(dup)
    report = validate_submission_rows(rows, fieldnames=SUBMISSION_COLUMNS)
    assert any(err.code == "DUPLICATE_DESIGN" for err in report.errors)

    # Identical TCR across epitope 1 and epitope 2 -> warning (not error)
    cross = _sample_valid_rows()
    cross[2]["V_alpha"] = cross[0]["V_alpha"]
    cross[2]["V_beta"] = cross[0]["V_beta"]
    cross[2]["CDR3_alpha"] = cross[0]["CDR3_alpha"]
    cross[2]["CDR3_beta"] = cross[0]["CDR3_beta"]
    cross[2]["J_alpha"] = cross[0]["J_alpha"]
    cross[2]["J_beta"] = cross[0]["J_beta"]
    cross[2]["Alpha Sequence"] = cross[0]["Alpha Sequence"]
    cross[2]["Beta Sequence"] = cross[0]["Beta Sequence"]
    report_cross = validate_submission_rows(cross, fieldnames=SUBMISSION_COLUMNS)
    assert report_cross.is_valid
    assert any(w.code == "CROSS_EPITOPE_DUPLICATE" for w in report_cross.warnings)


def test_catches_exceeding_200_designs_per_epitope() -> None:
    base_candidates = [
        DesignCandidate(
            v_alpha="TRAV21",
            v_beta="TRBV12-3",
            cdr3_alpha=f"CAVR{aa1}{aa2}DYKLSF",
            cdr3_beta="CASSPSGWEQYF",
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="YLSGLNYLV",
        )
        for aa1 in "ADEFGHIKLMNPQRSTVWY"
        for aa2 in "ADEFGHIKLMNP"
    ][:201]
    rows = build_submission_rows(base_candidates, team_name="cap-test", auto_rank=True)
    report = validate_submission_rows(rows, fieldnames=SUBMISSION_COLUMNS)

    assert not report.is_valid
    assert any(err.code == "EXCEEDS_MAX_DESIGNS" for err in report.errors)


def test_developability_warnings_do_not_invalidate_submission() -> None:
    candidates = [
        DesignCandidate(
            v_alpha="TRAV21",
            v_beta="TRBV12-3",
            cdr3_alpha="CAVRCSSNDYKLSF",  # internal C
            cdr3_beta="CASSNSTGWEQYF",  # N-X-T glycosylation sequon
            j_alpha="TRAJ20",
            j_beta="TRBJ2-7",
            epitope="YLSGLNYLV",
            rank=1,
        )
    ]
    rows = build_submission_rows(candidates, team_name="dev-warn")
    report = validate_submission_rows(rows, fieldnames=SUBMISSION_COLUMNS)

    assert report.is_valid
    warn_codes = {w.code for w in report.warnings}
    assert "INTERNAL_CYSTEINE" in warn_codes
    assert "N_GLYCOSYLATION_MOTIF" in warn_codes


def test_catches_allele_suffix_and_wrong_header_order() -> None:
    rows = _sample_valid_rows()
    rows[0]["V_alpha"] = "TRAV21*01"
    report = validate_submission_rows(rows, fieldnames=list(reversed(SUBMISSION_COLUMNS)))
    codes = {err.code for err in report.errors}
    assert "INVALID_COLUMNS" in codes
    assert "INVALID_GENE" in codes
