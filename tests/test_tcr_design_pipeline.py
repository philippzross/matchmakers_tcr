"""Tests for the Contrastive Atlas-Guided TCR Design pipeline schemas, manifest, and stages."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from matchmakers_tcr.pipelines.schemas import (
    ALL_CONFORMER_SCORE_COLUMNS,
    CHAIN_B2M,
    CHAIN_HLA_HEAVY,
    CHAIN_PEPTIDE,
    CHAIN_TCR_ALPHA,
    CHAIN_TCR_BETA,
    DESIGNED_CANDIDATE_COLUMNS,
    DOCK_ATLAS_COLUMNS,
    EVALUATED_CANDIDATE_COLUMNS,
    AllConformerScoreRecord,
    DesignedCandidateRecord,
    EvaluatedCandidateRecord,
    ScaffoldRecord,
    load_design_manifest,
    read_records_csv,
    to_submission_candidates,
    write_records_csv,
)
from matchmakers_tcr.reference import load_reference


def test_load_design_manifest_matches_reference_and_conformers() -> None:
    manifest = load_design_manifest()
    ref = load_reference()

    assert manifest.team_slug == "pross-tfold"
    assert manifest.schema_version == "1.0.0"
    assert manifest.chain_convention == {
        "hla_heavy": CHAIN_HLA_HEAVY,
        "b2m": CHAIN_B2M,
        "peptide": CHAIN_PEPTIDE,
        "tcr_alpha": CHAIN_TCR_ALPHA,
        "tcr_beta": CHAIN_TCR_BETA,
    }
    assert set(manifest.targets.keys()) == {"YLS", "AID"}

    targets_json_path = Path(__file__).resolve().parents[1] / "data" / "reference" / "targets.json"
    targets_json = json.loads(targets_json_path.read_text(encoding="utf-8"))
    ref_by_ep = {int(t["epitope_number"]): t for t in targets_json["targets"]}

    assert manifest.budget_guardrails.target_submission_count_per_epitope == int(
        targets_json["constraints"]["max_designs_per_target"]
    )
    assert manifest.budget_guardrails.guaranteed_tested_per_epitope == int(
        targets_json["constraints"]["guaranteed_tested_per_target"]
    )

    yls = manifest.targets["YLS"]
    assert yls.epitope_number == 1
    assert yls.peptide == ref_by_ep[1]["peptide"] == ref.target_by_number[1].peptide
    assert yls.hla_allele == ref_by_ep[1]["hla_allele"] == ref.target_by_number[1].hla_allele
    assert yls.wt_peptide == "YLSGLNNLV"
    assert [c.conformer_id for c in yls.conformers] == [
        "YLS_MD0",
        "YLS_S1",
        "YLS_S0",
        "YLS_S2",
        "YLS_WT_S1",
        "YLS_WT_MD1",
        "YLS_WT_S0",
    ]
    assert [c.conformer_id for c in yls.positive_design_conformers] == ["YLS_MD0", "YLS_S1"]
    assert [c.conformer_id for c in yls.positive_eval_conformers] == [
        "YLS_MD0",
        "YLS_S1",
        "YLS_S0",
        "YLS_S2",
    ]
    assert [c.conformer_id for c in yls.negative_eval_conformers] == [
        "YLS_WT_S1",
        "YLS_WT_MD1",
        "YLS_WT_S0",
    ]
    assert math.isclose(sum(yls.portfolio_weights.values()), 1.0, rel_tol=1e-9)
    assert set(yls.portfolio_weights) == {c.conformer_id for c in yls.positive_design_conformers}
    assert all(c.peptide == yls.wt_peptide for c in yls.negative_eval_conformers)
    assert all(c.peptide == yls.peptide for c in yls.positive_eval_conformers)

    aid = manifest.targets["AID"]
    assert aid.epitope_number == 2
    assert aid.peptide == ref_by_ep[2]["peptide"] == ref.target_by_number[2].peptide
    assert aid.hla_allele == ref_by_ep[2]["hla_allele"] == ref.target_by_number[2].hla_allele
    assert aid.wt_peptide == "AIDAALTSV"
    assert [c.conformer_id for c in aid.conformers] == [
        "AID_M0",
        "AID_M4",
        "AID_M1",
        "AID_M2",
        "AID_M3",
        "AID_WT_M0",
        "AID_WT_M1",
    ]
    assert [c.conformer_id for c in aid.positive_design_conformers] == ["AID_M0", "AID_M4"]
    assert [c.conformer_id for c in aid.positive_eval_conformers] == [
        "AID_M0",
        "AID_M4",
        "AID_M1",
        "AID_M2",
        "AID_M3",
    ]
    assert [c.conformer_id for c in aid.negative_eval_conformers] == ["AID_WT_M0", "AID_WT_M1"]
    assert math.isclose(sum(aid.portfolio_weights.values()), 1.0, rel_tol=1e-9)
    assert set(aid.portfolio_weights) == {c.conformer_id for c in aid.positive_design_conformers}
    assert all(c.peptide == aid.wt_peptide for c in aid.negative_eval_conformers)
    assert all(c.peptide == aid.peptide for c in aid.positive_eval_conformers)

    assert yls.conformer_by_id("YLS_MD0").source_tool == "boltz2_md"
    with pytest.raises(KeyError, match="NOPE"):
        yls.conformer_by_id("NOPE")


def test_load_design_manifest_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "configs" / "tcr_design_manifest.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["team_slug"] = "override-team"
    custom = tmp_path / "manifest.json"
    custom.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setenv("MATCHMAKERS_MANIFEST_PATH", str(custom))
    loaded = load_design_manifest()
    assert loaded.team_slug == "override-team"


def test_scaffold_record_csv_roundtrip(tmp_path: Path) -> None:
    rec = ScaffoldRecord(
        scaffold_id="YLS_MD0_1AO7",
        target_id="YLS",
        positive_conformer_id="YLS_MD0",
        pdb_id="1AO7",
        v_alpha="TRAV12-2",
        j_alpha="TRAJ24",
        v_beta="TRBV6-5",
        j_beta="TRBJ2-7",
        template_cdr3_alpha="CAVTTDSWGKLQF",
        template_cdr3_beta="CASRPGLAGGRPEQYF",
        cdr3a_len=13,
        cdr3b_len=16,
        crossing_angle_deg=65.4,
        incident_angle_deg=12.3,
        canonical_polarity=True,
        germline_pep_clashes=0,
        germline_pep_contacts=14,
        germline_score=3.75,
        docked_target_cif="dock/YLS_MD0_1AO7_target.cif",
        docked_wt_cifs_json=json.dumps({"YLS_WT_S0": "dock/wt_s0.cif"}),
        docked_mhc_only_cif="dock/YLS_MD0_1AO7_mhc.cif",
    )
    csv_path = tmp_path / "dock_atlas_scaffolds.csv"
    write_records_csv([rec], csv_path, DOCK_ATLAS_COLUMNS)
    loaded = read_records_csv(csv_path, ScaffoldRecord, DOCK_ATLAS_COLUMNS)

    assert loaded == [rec]


def test_designed_candidate_record_csv_roundtrip(tmp_path: Path) -> None:
    rec_full = DesignedCandidateRecord(
        candidate_id="cand_001",
        target_id="YLS",
        Epitope="YLSGLNYLV",
        design_conformer_id="YLS_MD0",
        scaffold_id="YLS_MD0_1AO7",
        design_engine="ligandmpnn+hermes_proxy",
        V_alpha="TRAV12-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
        mpnn_target_ll=-1.23,
        mpnn_wt_ll=-2.45,
        mpnn_mhc_ll=-2.10,
        mpnn_contrast_score=1.325,
        hermes_target_score=0.85,
        hermes_wt_max_score=0.22,
        hermes_contrast_score=0.63,
        vdj_log_pgen=-8.4,
        dev_warnings_count=0,
        composite_gen_score=2.15,
    )
    rec_sparse = DesignedCandidateRecord(
        candidate_id="cand_002",
        target_id="AID",
        Epitope="AIDAALTFV",
        design_conformer_id="AID_M0",
        scaffold_id="AID_M0_3QEQ",
        design_engine="mock",
        V_alpha="TRAV21",
        J_alpha="TRAJ20",
        CDR3_alpha="CAVRSSNDYKLSF",
        V_beta="TRBV12-3",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSPSGWEQYF",
    )
    csv_path = tmp_path / "designed_candidates.csv"
    write_records_csv([rec_full, rec_sparse], csv_path, DESIGNED_CANDIDATE_COLUMNS)
    loaded = read_records_csv(csv_path, DesignedCandidateRecord, DESIGNED_CANDIDATE_COLUMNS)

    assert loaded == [rec_full, rec_sparse]


def test_all_conformer_score_record_csv_roundtrip(tmp_path: Path) -> None:
    rec_gen = AllConformerScoreRecord(
        candidate_id="cand_001",
        target_id="YLS",
        eval_conformer_id="YLS_WT_S0",
        is_wt=True,
        eval_stage="gen_fast_score",
        score_mpnn_ll=-2.31,
        score_hermes=0.12,
        score_clashes=2,
    )
    rec_cofold = AllConformerScoreRecord(
        candidate_id="cand_001",
        target_id="YLS",
        eval_conformer_id="YLS_MD0",
        is_wt=False,
        eval_stage="cofold_induced_fit",
        cofold_iptm=0.84,
        cofold_cdr3_pep_ipae=3.12,
        cofold_pep_rmsd_to_conformer=0.68,
    )
    csv_path = tmp_path / "all_conformer_scores.csv"
    write_records_csv([rec_gen, rec_cofold], csv_path, ALL_CONFORMER_SCORE_COLUMNS)
    loaded = read_records_csv(csv_path, AllConformerScoreRecord, ALL_CONFORMER_SCORE_COLUMNS)

    assert loaded == [rec_gen, rec_cofold]


def test_evaluated_candidate_record_csv_roundtrip_and_conversion(tmp_path: Path) -> None:
    rec = EvaluatedCandidateRecord(
        candidate_id="cand_001",
        target_id="YLS",
        Epitope="YLSGLNYLV",
        V_alpha="TRAV1-2",
        V_beta="TRBV6-5",
        CDR3_alpha="CAVRDSNYQLIW",
        CDR3_beta="CASSLGQAYEQYF",
        J_alpha="TRAJ33",
        J_beta="TRBJ2-7",
        design_conformer_id="YLS_MD0",
        scaffold_id="YLS_MD0_1AO7",
        target_iptm=0.86,
        target_cdr3_pep_ipae=2.95,
        wt_iptm=0.62,
        wt_cdr3_pep_ipae=7.4,
        delta_ipae_wt_minus_target=4.45,
        delta_iptm_target_minus_wt=0.24,
        decoy_max_iptm=0.31,
        crossing_angle_deg=66.2,
        incident_angle_deg=11.0,
        canonical_polarity=True,
        pep_contact_fraction=0.42,
        induced_fit_nearest_conformer="YLS_MD0",
        induced_fit_pep_rmsd=0.55,
        protenix_iptm=0.83,
        protenix_delta_ipae=3.9,
        final_score=1.92,
        Rank=1,
    )
    csv_path = tmp_path / "evaluated_candidates.csv"
    write_records_csv([rec], csv_path, EVALUATED_CANDIDATE_COLUMNS)
    loaded = read_records_csv(csv_path, EvaluatedCandidateRecord, EVALUATED_CANDIDATE_COLUMNS)

    assert loaded == [rec]

    sub_cands = to_submission_candidates(loaded)
    assert len(sub_cands) == 1
    assert sub_cands[0].v_alpha == "TRAV1-2"
    assert sub_cands[0].j_alpha == "TRAJ33"
    assert sub_cands[0].cdr3_alpha == "CAVRDSNYQLIW"
    assert sub_cands[0].epitope == "YLSGLNYLV"
    assert sub_cands[0].rank == 1


def test_read_records_csv_errors_on_empty_or_missing_columns(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        read_records_csv(empty, ScaffoldRecord, DOCK_ATLAS_COLUMNS)

    bad = tmp_path / "bad.csv"
    bad.write_text("scaffold_id,target_id\ns1,YLS\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        read_records_csv(bad, ScaffoldRecord, DOCK_ATLAS_COLUMNS)


# ---------------------------------------------------------------------------
# Stage 2: contrastive_design.py
# ---------------------------------------------------------------------------


def _const_row(val_map: dict[str, float], default: float = -3.0) -> list[float]:
    from matchmakers_tcr.pipelines.contrastive_design import AA_ALPHABET

    return [val_map.get(aa, default) for aa in AA_ALPHABET]


def test_contrastive_logits_exact_formula_and_wt_agg() -> None:
    from matchmakers_tcr.pipelines.contrastive_design import (
        AA_TO_IDX,
        compute_contrastive_logits,
    )

    target = [_const_row({"Y": 0.5, "A": -1.0, "C": 2.0})]
    wt1 = [_const_row({"Y": 0.2, "A": -0.5})]
    wt2 = [_const_row({"Y": -0.4, "A": 1.0})]
    mhc = [_const_row({"Y": -0.2, "A": 0.5})]
    prior = [_const_row({"Y": -1.2, "A": -0.8})]

    lam_wt, lam_mhc, gamma = 0.7, 0.4, 0.25

    res_max = compute_contrastive_logits(
        target,
        [wt1, wt2],
        mhc,
        prior,
        lambda_wt=lam_wt,
        lambda_mhc=lam_mhc,
        gamma_repertoire=gamma,
        wt_agg="max",
        disallow_internal_cys=True,
        normalize_inputs=False,
    )
    res_mean = compute_contrastive_logits(
        target,
        [wt1, wt2],
        mhc,
        prior,
        lambda_wt=lam_wt,
        lambda_mhc=lam_mhc,
        gamma_repertoire=gamma,
        wt_agg="mean",
        disallow_internal_cys=True,
        normalize_inputs=False,
    )

    y_idx = AA_TO_IDX["Y"]
    a_idx = AA_TO_IDX["A"]
    c_idx = AA_TO_IDX["C"]

    # Internal cysteine masked to -inf
    assert math.isinf(res_max[0][c_idx]) and res_max[0][c_idx] < 0
    assert math.isinf(res_mean[0][c_idx]) and res_mean[0][c_idx] < 0

    # Exact Target - lambda_wt * agg_wt(WT) - lambda_mhc * MHC + gamma * prior
    assert res_max[0][y_idx] == pytest.approx(0.5 - lam_wt * 0.2 - lam_mhc * (-0.2) + gamma * -1.2)
    assert res_max[0][a_idx] == pytest.approx(-1.0 - lam_wt * 1.0 - lam_mhc * 0.5 + gamma * -0.8)
    assert res_mean[0][y_idx] == pytest.approx(
        0.5 - lam_wt * ((0.2 - 0.4) / 2.0) - lam_mhc * (-0.2) + gamma * -1.2
    )
    assert res_mean[0][a_idx] == pytest.approx(
        -1.0 - lam_wt * ((-0.5 + 1.0) / 2.0) - lam_mhc * 0.5 + gamma * -0.8
    )

    # Multi-state positive averaging with weights (e.g. YLS_MD0 0.65 / YLS_S1 0.35)
    target_2 = [_const_row({"Y": 1.5, "A": -2.0})]
    res_multi = compute_contrastive_logits(
        [target, target_2],
        [wt1],
        mhc_log_probs=None,
        prior_log_probs=None,
        lambda_wt=lam_wt,
        lambda_mhc=lam_mhc,
        gamma_repertoire=gamma,
        target_weights=[0.65, 0.35],
        wt_agg="max",
        normalize_inputs=False,
    )
    expected_y = (0.65 * 0.5 + 0.35 * 1.5) - lam_wt * 0.2
    assert res_multi[0][y_idx] == pytest.approx(expected_y)


def test_contrastive_sampling_anchors_w_traj_length_and_determinism() -> None:
    from matchmakers_tcr.assembly import assemble_tcr
    from matchmakers_tcr.pipelines.contrastive_design import (
        filter_developability_and_tcraft,
        sample_contrastive_cdr3,
    )

    ref = load_reference()
    assert set(ref.w_anchor_traj_genes) == {"TRAJ33", "TRAJ38", "TRAJ55"}

    # Interior length 10 -> total length 12 (valid for 10..18)
    logits = [
        _const_row({"G": 1.0, "S": 0.9, "A": 0.8, "Y": 0.7, "R": 0.6, "D": 0.5}) for _ in range(10)
    ]

    for j_gene in ("TRAJ33", "TRAJ38", "TRAJ55"):
        j_anchor = ref.expected_j_anchor("alpha", j_gene)
        assert j_anchor == "W"
        s1 = sample_contrastive_cdr3(
            logits, 8, v_anchor="C", j_anchor=j_anchor, temperature=0.8, seed=123
        )
        s2 = sample_contrastive_cdr3(
            logits, 8, v_anchor="C", j_anchor=j_anchor, temperature=0.8, seed=123
        )
        assert s1 == s2
        assert len(s1) == 8
        for cdr3a in s1:
            assert len(cdr3a) == 12
            assert cdr3a[0] == "C"
            assert cdr3a[-1] == "W"
            assert "C" not in cdr3a[1:-1]
            chk = filter_developability_and_tcraft(
                cdr3a, chain="alpha", v_gene="TRAV1-2", j_gene=j_gene, ref=ref
            )
            assert chk.passes_clean
            # Strict assembly succeeds with W-anchor TRAJ gene
            assembled = assemble_tcr(
                "TRAV1-2", cdr3a, j_gene, "TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref=ref
            )
            assert assembled.alpha_full.endswith(ref.trac)

    # Length bounds: 10..18 inclusive (interior 8..16)
    ok_min = sample_contrastive_cdr3(
        [_const_row({"A": 1.0, "G": 0.9}) for _ in range(8)],
        3,
        v_anchor="C",
        j_anchor="F",
        temperature=0.9,
        seed=7,
    )
    assert all(len(s) == 10 for s in ok_min)
    ok_max = sample_contrastive_cdr3(
        [_const_row({"A": 1.0, "G": 0.9}) for _ in range(16)],
        3,
        v_anchor="C",
        j_anchor="F",
        temperature=0.9,
        seed=7,
    )
    assert all(len(s) == 18 for s in ok_max)

    with pytest.raises(ValueError, match="must be between 10 and 18"):
        sample_contrastive_cdr3([_const_row({"A": 1.0}) for _ in range(7)], 1)
    with pytest.raises(ValueError, match="must be between 10 and 18"):
        sample_contrastive_cdr3([_const_row({"A": 1.0}) for _ in range(17)], 1)


def test_developability_filter_catches_cys_nglyc_and_homopolymer() -> None:
    from matchmakers_tcr.pipelines.contrastive_design import filter_developability_and_tcraft

    c_chk = filter_developability_and_tcraft(
        "CAVRCSSDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert c_chk.has_internal_cys and "INTERNAL_CYSTEINE" in c_chk.warnings
    assert not c_chk.passes_clean

    n_chk = filter_developability_and_tcraft(
        "CAVRNSTDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert n_chk.has_nglyc and "N_GLYCOSYLATION_MOTIF" in n_chk.warnings
    assert not n_chk.passes_clean

    # Proline at X position blocks N-glycosylation sequon
    np_chk = filter_developability_and_tcraft(
        "CAVRNPSDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert not np_chk.has_nglyc
    assert np_chk.passes_clean

    h_chk = filter_developability_and_tcraft(
        "CAVGGGGDYKLSF", expected_v_anchor="C", expected_j_anchor="F"
    )
    assert h_chk.has_homopolymer and "HOMOPOLYMER_RUN" in h_chk.warnings
    assert not h_chk.passes_clean

    bad_anchor = filter_developability_and_tcraft(
        "CAVRDSNYQLIF", expected_v_anchor="C", expected_j_anchor="W"
    )
    assert not bad_anchor.is_valid_tcraft
    assert any("INVALID_J_ANCHOR" in e for e in bad_anchor.errors)


def test_contrastive_design_pipeline_all_7_conformers_and_determinism(tmp_path: Path) -> None:
    from matchmakers_tcr.pipelines.contrastive_design import (
        ContrastiveDesignConfig,
        HermesBackend,
        MockInverseFoldingBackend,
        VDJNativenessPrior,
        run_contrastive_design_pipeline,
    )

    manifest = load_design_manifest()
    scaffolds = [
        ScaffoldRecord(
            scaffold_id="YLS_MD0_TEST",
            target_id="YLS",
            positive_conformer_id="YLS_MD0",
            pdb_id="1AO7",
            v_alpha="TRAV1-2",
            j_alpha="TRAJ33",  # W-anchor!
            v_beta="TRBV6-5",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRDSNYQLIW",
            template_cdr3_beta="CASSLGQAYEQYF",
            cdr3a_len=12,
            cdr3b_len=13,
            crossing_angle_deg=66.0,
            incident_angle_deg=12.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=10,
            germline_score=3.0,
            docked_target_cif="nonexistent_yls_target.cif",
            docked_wt_cifs_json=json.dumps(
                {
                    c.conformer_id: f"{c.conformer_id}.cif"
                    for c in manifest.targets["YLS"].negative_eval_conformers
                }
            ),
            docked_mhc_only_cif="nonexistent_yls_mhc.cif",
        ),
        ScaffoldRecord(
            scaffold_id="AID_M0_TEST",
            target_id="AID",
            positive_conformer_id="AID_M0",
            pdb_id="3QEQ",
            v_alpha="TRAV21",
            j_alpha="TRAJ20",
            v_beta="TRBV12-3",
            j_beta="TRBJ2-7",
            template_cdr3_alpha="CAVRSSNDYKLSF",
            template_cdr3_beta="CASSPSGWEQYF",
            cdr3a_len=13,
            cdr3b_len=12,
            crossing_angle_deg=64.0,
            incident_angle_deg=14.0,
            canonical_polarity=True,
            germline_pep_clashes=0,
            germline_pep_contacts=9,
            germline_score=2.8,
            docked_target_cif="nonexistent_aid_target.cif",
            docked_wt_cifs_json=json.dumps(
                {
                    c.conformer_id: f"{c.conformer_id}.cif"
                    for c in manifest.targets["AID"].negative_eval_conformers
                }
            ),
            docked_mhc_only_cif="nonexistent_aid_mhc.cif",
        ),
    ]
    cfg = ContrastiveDesignConfig(
        n_samples_per_scaffold=4,
        temperature=0.6,
        seed=99,
        score_all_conformers=True,
    )
    r1 = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "run1",
        config=cfg,
        if_scorer=MockInverseFoldingBackend(seed=99),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )
    r2 = run_contrastive_design_pipeline(
        manifest,
        scaffolds,
        tmp_path / "run2",
        config=cfg,
        if_scorer=MockInverseFoldingBackend(seed=99),
        physics_scorer=HermesBackend(use_hermes=False),
        repertoire_prior=VDJNativenessPrior(use_olga=False),
    )

    assert len(r1.candidates) == 8  # 4 per scaffold × 2 targets
    assert [(c.CDR3_alpha, c.CDR3_beta) for c in r1.candidates] == [
        (c.CDR3_alpha, c.CDR3_beta) for c in r2.candidates
    ]
    yls_cands = [c for c in r1.candidates if c.target_id == "YLS"]
    assert all(c.CDR3_alpha.startswith("C") and c.CDR3_alpha.endswith("W") for c in yls_cands)

    # All-conformer matrix: 7 conformers per target × 4 candidates per target = 28 each, 56 total
    assert r1.all_conformer_scores_csv is not None and r1.all_conformer_scores_csv.exists()
    loaded_scores = read_records_csv(
        r1.all_conformer_scores_csv, AllConformerScoreRecord, ALL_CONFORMER_SCORE_COLUMNS
    )
    assert len(loaded_scores) == 56
    yls_confs = {s.eval_conformer_id for s in loaded_scores if s.target_id == "YLS"}
    aid_confs = {s.eval_conformer_id for s in loaded_scores if s.target_id == "AID"}
    assert yls_confs == {
        "YLS_MD0",
        "YLS_S1",
        "YLS_S0",
        "YLS_S2",
        "YLS_WT_S1",
        "YLS_WT_MD1",
        "YLS_WT_S0",
    }
    assert aid_confs == {"AID_M0", "AID_M4", "AID_M1", "AID_M2", "AID_M3", "AID_WT_M0", "AID_WT_M1"}
    assert all(s.eval_stage == "gen_fast_score" for s in loaded_scores)


# ---------------------------------------------------------------------------
# Stage 1: dock_atlas.py
# ---------------------------------------------------------------------------


def _make_residue(
    chain_id: str,
    seqid: int,
    resname: str,
    aa: str,
    ca_xyz: tuple[float, float, float],
) -> object:
    from matchmakers_tcr.pipelines.dock_atlas import AtomRecord, ResidueData

    x, y, z = ca_xyz
    return ResidueData(
        chain_id=chain_id,
        seqid=seqid,
        icode="",
        resname=resname,
        aa=aa,
        atoms=[
            AtomRecord(
                name="CA",
                element="C",
                resname=resname,
                seqid=seqid,
                icode="",
                chain_id=chain_id,
                x=x,
                y=y,
                z=z,
            )
        ],
    )


def _build_synthetic_tcr_pmhc(
    *,
    crossing_deg: float = 67.9,
    swap_polarity: bool = False,
    tilt_deg: float = 0.0,
    peptide_seq: str = "YLSGLNYLV",
) -> object:
    from matchmakers_tcr.pipelines.dock_atlas import (
        AA1_TO_3,
        HLA_ALPHA1_HELIX_RANGE,
        HLA_ALPHA2_HELIX_RANGE,
        HLA_FLOOR_RESIDUES,
        StructureData,
    )

    mhc_res = []
    # Build HLA-A*02:01 groove: floor at z=0, α1 helix at y=+7.5 z=8, α2 helix at y=-7.5 z=8.
    # Span 36 A along x (step 1.0) so variance(x) >> variance(y), matching real HLA grooves.
    for i in range(1, 181):
        if i in HLA_ALPHA1_HELIX_RANGE:
            x = -18.0 + 1.0 * (i - HLA_ALPHA1_HELIX_RANGE.start)
            ca = (x, 7.5, 8.0)
        elif i in HLA_ALPHA2_HELIX_RANGE:
            x = -18.0 + 1.0 * (i - HLA_ALPHA2_HELIX_RANGE.start)
            ca = (x, -7.5, 8.0)
        elif i in HLA_FLOOR_RESIDUES:
            x = -10.0 + 0.6 * (i % 30)
            ca = (x, 0.0, 0.0)
        else:
            ca = (-15.0 + 0.1 * i, 12.0 if i % 2 == 0 else -12.0, -2.0)
        mhc_res.append(_make_residue("A", i, "ALA", "A", ca))

    b2m_res = [
        _make_residue("B", i, "ALA", "A", (20.0 + 0.1 * i, 0.0, -10.0)) for i in range(1, 11)
    ]

    # Peptide runs N->C along +x at y=0, z=6.
    pep_res = [
        _make_residue("C", i + 1, AA1_TO_3[aa], aa, (-12.0 + 3.0 * i, 0.0, 6.0))
        for i, aa in enumerate(peptide_seq)
    ]

    # Place TCR Vα and Vβ centered above groove at z=24..34 tilted by tilt_deg toward +x.
    rad = math.radians(crossing_deg)
    dx = 8.0 * math.cos(rad)
    dy = 8.0 * math.sin(rad)
    tilt_rad = math.radians(tilt_deg)
    if swap_polarity:
        va_center = (dx, dy)
        vb_center = (-dx, -dy)
    else:
        va_center = (-dx, -dy)
        vb_center = (dx, dy)

    va_res = []
    vb_res = []
    for k in range(12):
        # z goes from 18 (CDR interface) to 40 (distal)
        dz = 2.0 * k
        x_shift = dz * math.sin(tilt_rad)
        z_pos = 18.0 + dz * math.cos(tilt_rad)
        va_res.append(
            _make_residue("D", k + 1, "GLY", "G", (va_center[0] + x_shift, va_center[1], z_pos))
        )
        vb_res.append(
            _make_residue("E", k + 1, "GLY", "G", (vb_center[0] + x_shift, vb_center[1], z_pos))
        )

    return StructureData(
        name="synthetic",
        chains={"A": mhc_res, "B": b2m_res, "C": pep_res, "D": va_res, "E": vb_res},
    )


def test_dock_atlas_gene_normalization_mapping_and_w_anchors() -> None:
    from matchmakers_tcr.pipelines.dock_atlas import (
        map_to_tcraft_gene,
        normalize_imgt_gene,
        score_v_pair_expression_prior,
        validate_cdr3_anchors,
    )

    ref = load_reference()
    assert normalize_imgt_gene("TRAV12-2*01") == "TRAV12-2"
    assert normalize_imgt_gene("HUMAN_TRBJ02-07*02") == "TRBJ2-7"
    assert normalize_imgt_gene("TRAV14DV4*01") == "TRAV14/DV4"

    assert map_to_tcraft_gene("TRAV12-2*01", "trav", ref) == "TRAV12-2"
    assert map_to_tcraft_gene("TRAV14", "trav", ref) == "TRAV14/DV4"
    assert map_to_tcraft_gene("TRAJ04*01", "traj", ref) == "TRAJ4"
    assert map_to_tcraft_gene("TRBV06-05*01", "trbv", ref) == "TRBV6-5"
    assert map_to_tcraft_gene("TRBJ2-7*01", "trbj", ref) == "TRBJ2-7"
    assert map_to_tcraft_gene("TRAV999*01", "trav", ref) is None

    # W-anchor genes (TRAJ33, TRAJ38, TRAJ55)
    for j_gene in ("TRAJ33", "TRAJ38", "TRAJ55"):
        ok, reason = validate_cdr3_anchors("CAVRDSNYQLIW", "alpha", "TRAV1-2", j_gene, ref)
        assert ok and reason == "ok"
        bad_ok, bad_reason = validate_cdr3_anchors("CAVRDSNYQLIF", "alpha", "TRAV1-2", j_gene, ref)
        assert not bad_ok and "bad_j_anchor" in bad_reason

    # Length & anchor errors
    assert not validate_cdr3_anchors("CAVRSDW", "alpha", "TRAV1-2", "TRAJ33", ref)[0]
    assert not validate_cdr3_anchors("C" + "A" * 18 + "F", "alpha", "TRAV21", "TRAJ20", ref)[0]
    assert not validate_cdr3_anchors("AAVRSSNDYKLSF", "alpha", "TRAV21", "TRAJ20", ref)[0]

    # Preferred V pair gets higher prior than unknown pair
    hi = score_v_pair_expression_prior("TRAV12-2", "TRBV6-5", ref=ref)
    lo = score_v_pair_expression_prior("TRAV41", "TRBV13", ref=ref)
    assert hi > lo > 0.0


def test_dock_atlas_kabsch_geometry_gates_and_germline_fit() -> None:
    from matchmakers_tcr.pipelines.dock_atlas import (
        apply_transform,
        compute_docking_geometry,
        kabsch_align,
        passes_geometry_gates,
        score_germline_fit,
    )
    from matchmakers_tcr.pipelines.schemas import GeometryGates

    # Proper 90° Z-rotation + translation recovery
    pts = [(1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0), (1.0, 1.0, 1.0)]
    target_pts = [(-y + 5.0, x - 3.0, z + 2.0) for x, y, z in pts]
    rot, trans, rmsd = kabsch_align(pts, target_pts)
    assert rmsd == pytest.approx(0.0, abs=1e-6)
    det = (
        rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
        - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
        + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0])
    )
    assert det == pytest.approx(1.0, abs=1e-6)
    aligned = apply_transform(pts, rot, trans)
    for a, t in zip(aligned, target_pts, strict=True):
        assert math.dist(a, t) < 1e-6

    gates = GeometryGates()
    canon = _build_synthetic_tcr_pmhc(crossing_deg=67.9, swap_polarity=False, tilt_deg=5.0)
    g_ok = compute_docking_geometry(canon)
    assert g_ok.canonical_polarity is True
    assert g_ok.crossing_angle_deg == pytest.approx(67.9, abs=0.5)
    assert g_ok.incident_angle_deg == pytest.approx(5.0, abs=0.5)
    assert passes_geometry_gates(
        g_ok.crossing_angle_deg, g_ok.incident_angle_deg, g_ok.canonical_polarity, gates
    )

    rev = _build_synthetic_tcr_pmhc(crossing_deg=67.9, swap_polarity=True, tilt_deg=5.0)
    g_rev = compute_docking_geometry(rev)
    assert g_rev.canonical_polarity is False
    assert not passes_geometry_gates(
        g_rev.crossing_angle_deg, g_rev.incident_angle_deg, g_rev.canonical_polarity, gates
    )

    tilted = _build_synthetic_tcr_pmhc(crossing_deg=67.9, swap_polarity=False, tilt_deg=45.0)
    g_tilt = compute_docking_geometry(tilted)
    assert g_tilt.incident_angle_deg > gates.incident_angle_max_deg
    assert not passes_geometry_gates(
        g_tilt.crossing_angle_deg, g_tilt.incident_angle_deg, g_tilt.canonical_polarity, gates
    )

    # Out-of-range crossing angle gate fail
    assert not passes_geometry_gates(15.0, 5.0, True, gates)
    assert not passes_geometry_gates(110.0, 5.0, True, gates)

    # Germline clash scoring strictly excludes CDR3 span
    pep = [_make_residue("C", 1, "TYR", "Y", (0.0, 0.0, 0.0))]
    tcr_a = [
        _make_residue("D", 1, "GLY", "G", (10.0, 0.0, 0.0)),  # far (non-CDR3)
        _make_residue("D", 2, "GLY", "G", (0.5, 0.0, 0.0)),  # deliberate clash inside CDR3
        _make_residue("D", 3, "GLY", "G", (3.5, 0.0, 0.0)),  # favorable germline contact
    ]
    tcr_b = [_make_residue("E", 1, "GLY", "G", (20.0, 0.0, 0.0))]
    fit_excl = score_germline_fit(tcr_a, tcr_b, pep, cdr3a_span=(1, 1), cdr3b_span=None)
    assert fit_excl.germline_pep_clashes == 0
    assert fit_excl.germline_pep_contacts == 1

    fit_incl = score_germline_fit(tcr_a, tcr_b, pep, cdr3a_span=None, cdr3b_span=None)
    assert fit_incl.germline_pep_clashes == 1
    assert fit_incl.germline_score < fit_excl.germline_score


def test_dock_atlas_build_docked_twins_and_scaffold_csv(tmp_path: Path) -> None:
    from matchmakers_tcr.assembly import assemble_alpha, assemble_beta
    from matchmakers_tcr.pipelines.dock_atlas import (
        AA1_TO_3,
        StcrdabEntry,
        StructureData,
        build_docked_twins,
        read_structure,
        write_mmcif,
    )

    manifest = load_design_manifest()
    ref = load_reference()
    yls = manifest.targets["YLS"]

    base_st = _build_synthetic_tcr_pmhc(crossing_deg=67.9, peptide_seq=yls.peptide)
    alpha_seq = assemble_alpha("TRAV1-2", "CAVRDSNYQLIW", "TRAJ33", ref, include_constant=False)
    beta_seq = assemble_beta("TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref, include_constant=False)

    # Give D and E real TCRAFT variable-domain sequences positioned at canonical Vα/Vβ locations.
    rad = math.radians(67.9)
    dx, dy = 8.0 * math.cos(rad), 8.0 * math.sin(rad)
    va_res = [
        _make_residue("D", idx + 1, AA1_TO_3[aa], aa, (-dx, -dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(alpha_seq)
    ]
    vb_res = [
        _make_residue("E", idx + 1, AA1_TO_3[aa], aa, (dx, dy, 18.0 + 0.2 * idx))
        for idx, aa in enumerate(beta_seq)
    ]
    target_st = StructureData(
        name="target_yls",
        chains={
            "A": base_st.chains["A"],
            "B": base_st.chains["B"],
            "C": base_st.chains["C"],
            "D": va_res,
            "E": vb_res,
        },
    )
    wt_structs = {
        c.conformer_id: _build_synthetic_tcr_pmhc(crossing_deg=67.9, peptide_seq=yls.wt_peptide)
        for c in yls.negative_eval_conformers
    }
    entry = StcrdabEntry(
        pdb_id="1AO7",
        v_alpha="TRAV1-2*01",
        j_alpha="TRAJ33*01",
        v_beta="TRBV6-5*01",
        j_beta="TRBJ2-7*01",
        cdr3_alpha="CAVRDSNYQLIW",
        cdr3_beta="CASSLGQAYEQYF",
    )

    for mode in ("remove_peptide", "poly_ala_p4_p8"):
        out_dir = tmp_path / f"twins_{mode}"
        res = build_docked_twins(
            template_st=target_st,
            target_pmhc_st=target_st,
            wt_pmhc_structures=wt_structs,
            scaffold_id=f"YLS_MD0_1AO7_{mode}",
            target_id="YLS",
            conformer_id="YLS_MD0",
            pdb_id="1AO7",
            out_dir=out_dir,
            template_chains={
                "mhc_chain": "A",
                "peptide_chain": "C",
                "alpha_chain": "D",
                "beta_chain": "E",
            },
            entry=entry,
            gates=manifest.geometry_gates,
            ref=ref,
            mhc_only_mode=mode,
        )
        assert res is not None
        rec, geom, _ = res
        assert geom.canonical_polarity is True
        assert rec.j_alpha == "TRAJ33"
        assert rec.template_cdr3_alpha.endswith("W")
        assert Path(rec.docked_target_cif).is_file()
        assert Path(rec.docked_mhc_only_cif).is_file()

        wt_map = json.loads(rec.docked_wt_cifs_json)
        assert set(wt_map.keys()) == {"YLS_WT_S1", "YLS_WT_MD1", "YLS_WT_S0"}
        assert all(Path(p).is_file() for p in wt_map.values())

        mhc_only = read_structure(rec.docked_mhc_only_cif)
        if mode == "remove_peptide":
            assert "C" not in mhc_only.chains
        else:
            assert mhc_only.chain_sequence("C")[3:8] == "AAAAA"

        # Round-trip ScaffoldRecord CSV
        csv_path = out_dir / "dock_atlas_scaffolds.csv"
        write_records_csv([rec], csv_path, DOCK_ATLAS_COLUMNS)
        reloaded = read_records_csv(csv_path, ScaffoldRecord, DOCK_ATLAS_COLUMNS)
        assert reloaded == [rec]

    # Verify synthetic structure round-trips through write_mmcif -> read_structure
    cif_path = tmp_path / "rt.cif"
    write_mmcif(target_st, cif_path)
    parsed = read_structure(cif_path)
    assert set(parsed.chains.keys()) == {"A", "B", "C", "D", "E"}
    assert parsed.chain_sequence("C") == yls.peptide


# ---------------------------------------------------------------------------
# Stage 3: cofold_screen.py & end-to-end submission validation
# ---------------------------------------------------------------------------


def test_cofold_input_builders_and_msa_plan() -> None:
    from matchmakers_tcr.assembly import assemble_alpha, assemble_beta
    from matchmakers_tcr.pipelines.cofold_screen import (
        build_boltz2_cli_command,
        build_boltz2_tcr_pmhc_yaml,
        build_protenix_cli_command,
        build_protenix_tcr_pmhc_json,
        build_v_gene_msa_cache_plan,
    )

    ref = load_reference()
    manifest = load_design_manifest()

    # Full 5-chain Boltz-2 YAML with W-anchor TRAJ33 and template conditioning
    yml = build_boltz2_tcr_pmhc_yaml(
        "YLSGLNYLV",
        "TRAV1-2",
        "CAVRDSNYQLIW",
        "TRAJ33",
        "TRBV6-5",
        "CASSLGQAYEQYF",
        "TRBJ2-7",
        ref=ref,
        manifest=manifest,
        hla_msa_path="msas/heavy.csv",
        b2m_msa_path="msas/b2m.csv",
        alpha_msa_path="msas/v_genes/TRAV1-2.csv",
        beta_msa_path="msas/v_genes/TRBV6-5.csv",
        template_cif_path="targets/YLS_MD0.cif",
        template_force=True,
        template_threshold=2.0,
    )
    assert "version: 1" in yml
    assert "id: A" in yml and "id: B" in yml and "id: C" in yml
    assert "id: D" in yml and "id: E" in yml
    assert "sequence: YLSGLNYLV\n      msa: empty" in yml
    assert assemble_alpha("TRAV1-2", "CAVRDSNYQLIW", "TRAJ33", ref, include_constant=False) in yml
    assert assemble_beta("TRBV6-5", "CASSLGQAYEQYF", "TRBJ2-7", ref, include_constant=False) in yml
    assert "templates:" in yml and "chain_id: [A, B, C]" in yml and "force: true" in yml

    # Groove-only 4-chain Boltz-2 YAML omits B2M chain B and truncates HLA to 180 aa
    yml_g = build_boltz2_tcr_pmhc_yaml(
        "AIDAALTFV",
        "TRAV21",
        "CAVRSSNDYKLSF",
        "TRAJ20",
        "TRBV12-3",
        "CASSPSGWEQYF",
        "TRBJ2-7",
        ref=ref,
        manifest=manifest,
        groove_only=True,
    )
    assert "id: B" not in yml_g
    assert manifest.hla_a0201_heavy_seq[:180] in yml_g
    assert manifest.hla_a0201_heavy_seq not in yml_g

    # Protenix JSON builder
    pj = build_protenix_tcr_pmhc_json(
        "job_yls",
        "YLSGLNYLV",
        "TRAV1-2",
        "CAVRDSNYQLIW",
        "TRAJ33",
        "TRBV6-5",
        "CASSLGQAYEQYF",
        "TRBJ2-7",
        ref=ref,
        manifest=manifest,
        peptide_msa_path="pep.a3m",
    )
    assert pj["name"] == "job_yls"
    chain_ids = [item["proteinChain"]["id"][0] for item in pj["sequences"]]
    assert chain_ids == ["A", "B", "C", "D", "E"]
    assert pj["sequences"][2]["proteinChain"]["sequence"] == "YLSGLNYLV"
    assert pj["sequences"][2]["proteinChain"]["unpairedMsaPath"] == "pep.a3m"

    # CLI command builders
    cmd_x = build_boltz2_cli_command("in.yaml", "out", "cache", engine="boltz2_xray")
    cmd_m = build_boltz2_cli_command("in.yaml", "out", "cache", engine="boltz2_md")
    assert "x-ray diffraction" in cmd_x and "md" in cmd_m
    cmd_p = build_protenix_cli_command("in.json", "out")
    assert cmd_p[:2] == ["protenix", "pred"]

    # MSA cache plan
    plan = build_v_gene_msa_cache_plan(["TRAV1-2", "TRAV14/DV4"], ["TRBV6-5"], ref=ref)
    assert plan["n_trav_genes"] == 2 and plan["n_trbv_genes"] == 1
    assert any("TRAV14_DV4" in e["unpaired_a3m"] for e in plan["v_genes"])


def test_cofold_ipae_contacts_and_wt_filtering() -> None:
    from matchmakers_tcr.pipelines.cofold_screen import (
        compute_docking_geometry_from_coords,
        compute_pep_contact_fraction_from_atoms,
        evaluate_cofold_pair,
        extract_cdr3_pep_ipae,
        passes_cofold_gates,
    )

    manifest = load_design_manifest()

    # Synthetic PAE: A=4, B=2, C=3 (pep 6..8), D=5 (cdr3a 1..3->10..12), E=5 (cdr3b 2..4->16..18)
    n = 19
    pae = [[15.0 for _ in range(n)] for _ in range(n)]
    for p in (6, 7, 8):
        for a in (10, 11):
            pae[p][a] = 2.0
            pae[a][p] = 4.0
        for b in (16, 17):
            pae[p][b] = 6.0
            pae[b][p] = 8.0
    ipae = extract_cdr3_pep_ipae(
        pae,
        {"A": 4, "B": 2, "C": 3, "D": 5, "E": 5},
        (1, 3),
        (2, 4),
    )
    assert ipae["cdr3a_pep_ipae"] == pytest.approx(3.0)
    assert ipae["cdr3b_pep_ipae"] == pytest.approx(7.0)
    assert ipae["cdr3_pep_ipae"] == pytest.approx(5.0)

    # Peptide contact fraction
    tcr_atoms = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
    pep_atoms = [(2.0, 0.0, 0.0)]  # 1 contact
    mhc_atoms = [(10.0, 2.0, 0.0), (10.0, -2.0, 0.0), (10.0, 0.0, 2.0)]  # 3 contacts
    pc, mc, tc, frac = compute_pep_contact_fraction_from_atoms(tcr_atoms, pep_atoms, mhc_atoms)
    assert (pc, mc, tc) == (1, 3, 4)
    assert frac == pytest.approx(0.25)

    # Geometry from coords (canonical vs swapped)
    a1 = [(0.0, 7.5, 0.0)]
    a2 = [(0.0, -7.5, 0.0)]
    pep = [(-5.0, 0.0, 0.0), (5.0, 0.0, 0.0)]
    rad = math.radians(67.9)
    va_c = [(-8.0 * math.cos(rad), -8.0 * math.sin(rad), 20.0)]
    vb_c = [(8.0 * math.cos(rad), 8.0 * math.sin(rad), 20.0)]
    cross, inc, canon = compute_docking_geometry_from_coords(a1, a2, pep, va_c, vb_c)
    assert (
        canon is True
        and cross == pytest.approx(67.9, abs=0.2)
        and inc == pytest.approx(0.0, abs=0.2)
    )
    _, _, swapped = compute_docking_geometry_from_coords(a1, a2, pep, vb_c, va_c)
    assert swapped is False

    # Pair evaluation and WT negative filtering
    cand = DesignedCandidateRecord(
        candidate_id="c1",
        target_id="YLS",
        Epitope="YLSGLNYLV",
        design_conformer_id="YLS_MD0",
        scaffold_id="s1",
        design_engine="mock",
        V_alpha="TRAV1-2",
        J_alpha="TRAJ33",
        CDR3_alpha="CAVRDSNYQLIW",
        V_beta="TRBV6-5",
        J_beta="TRBJ2-7",
        CDR3_beta="CASSLGQAYEQYF",
    )
    ev_good = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.85,
            "cdr3_pep_ipae": 3.0,
            "crossing_angle_deg": 67.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.35,
        },
        {"iptm": 0.55, "cdr3_pep_ipae": 8.0},
        decoy_metrics=[{"iptm": 0.30}, {"iptm": 0.42}],
        protenix_target_metrics={"iptm": 0.82, "cdr3_pep_ipae": 3.5},
        protenix_wt_metrics={"iptm": 0.60, "cdr3_pep_ipae": 7.5},
        gates=manifest.geometry_gates,
    )
    assert ev_good.delta_ipae_wt_minus_target == pytest.approx(5.0)
    assert ev_good.delta_iptm_target_minus_wt == pytest.approx(0.30)
    assert ev_good.decoy_max_iptm == pytest.approx(0.42)
    assert ev_good.protenix_delta_ipae == pytest.approx(4.0)
    assert passes_cofold_gates(ev_good, manifest.geometry_gates) == (True, [])

    ev_wt_bad = evaluate_cofold_pair(
        cand,
        {
            "iptm": 0.70,
            "cdr3_pep_ipae": 6.0,
            "crossing_angle_deg": 67.0,
            "incident_angle_deg": 10.0,
            "canonical_polarity": True,
            "pep_contact_fraction": 0.10,  # below 0.20 gate!
        },
        {"iptm": 0.75, "cdr3_pep_ipae": 4.5},  # WT stronger than target!
        gates=manifest.geometry_gates,
    )
    ok, reasons = passes_cofold_gates(ev_wt_bad, manifest.geometry_gates)
    assert not ok
    assert "wt_ipae_not_worse_than_target" in reasons
    assert "wt_iptm_ge_target" in reasons
    assert "low_pep_contact_fraction" in reasons
    assert ev_good.final_score > ev_wt_bad.final_score


def test_portfolio_200_slot_diversity_basin_weighting_and_validated_export(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from matchmakers_tcr.cli import main as cli_main
    from matchmakers_tcr.pipelines.cofold_screen import (
        export_validated_submission,
        select_ranked_portfolio,
    )
    from matchmakers_tcr.validation import validate_submission_csv

    manifest = load_design_manifest()
    ref = load_reference()

    # Build diverse valid TCRAFT V-gene pairs and unique clean CDR3s (no C, N-X-[ST], 4+ runs).
    alpha_aas = "ADEFGHKLMPQRTVWY"
    trav_pool = sorted(ref.trav)[:15]
    trbv_pool = sorted(ref.trbv)[:15]
    v_pairs = [(trav_pool[i], trbv_pool[i]) for i in range(15)] + [
        (trav_pool[i], trbv_pool[(i + 1) % 15]) for i in range(15)
    ]

    def _make_cdr3(idx: int, prefix: str, j_anchor: str) -> str:
        c1 = alpha_aas[idx % len(alpha_aas)]
        c2 = alpha_aas[(idx // len(alpha_aas)) % len(alpha_aas)]
        c3 = alpha_aas[(idx // (len(alpha_aas) ** 2)) % len(alpha_aas)]
        # Keep away from N, C, and S (none in alpha_aas) so no N-X-[ST], internal C, or 4+ runs.
        return f"C{prefix}{c1}{c2}{c3}GQL{j_anchor}"

    records: list[EvaluatedCandidateRecord] = []

    # YLS: 150 YLS_MD0 + 80 YLS_S1 (230 clean Tier 0) + 5 Tier 1 WT fallbacks + 1 exact duplicate
    for i in range(230):
        basin = "YLS_MD0" if i < 150 else "YLS_S1"
        va, vb = v_pairs[i % len(v_pairs)]
        ja = "TRAJ33" if (i % 5 == 0) else "TRAJ20"
        j_anchor = "W" if ja == "TRAJ33" else "F"
        records.append(
            EvaluatedCandidateRecord(
                candidate_id=f"yls_{i:03d}",
                target_id="YLS",
                Epitope="YLSGLNYLV",
                V_alpha=va,
                V_beta=vb,
                CDR3_alpha=_make_cdr3(i, "AVR", j_anchor),
                CDR3_beta=_make_cdr3(i + 3, "ASS", "F"),
                J_alpha=ja,
                J_beta="TRBJ2-7",
                design_conformer_id=basin,
                scaffold_id=f"{basin}_S{i % 30:02d}",
                target_iptm=0.88 - 0.0005 * i,
                target_cdr3_pep_ipae=2.5 + 0.01 * i,
                wt_iptm=0.50,
                wt_cdr3_pep_ipae=9.0,
                delta_ipae_wt_minus_target=6.5 - 0.01 * i,
                delta_iptm_target_minus_wt=0.38 - 0.0005 * i,
                decoy_max_iptm=0.30,
                crossing_angle_deg=67.0,
                incident_angle_deg=11.0,
                canonical_polarity=True,
                pep_contact_fraction=0.35,
            )
        )
    # Add 1 exact duplicate TCR with worse score -> must be deduplicated away
    dup = records[0]
    records.append(
        EvaluatedCandidateRecord(
            candidate_id="yls_dup_worse",
            target_id=dup.target_id,
            Epitope=dup.Epitope,
            V_alpha=dup.V_alpha,
            V_beta=dup.V_beta,
            CDR3_alpha=dup.CDR3_alpha,
            CDR3_beta=dup.CDR3_beta,
            J_alpha=dup.J_alpha,
            J_beta=dup.J_beta,
            design_conformer_id=dup.design_conformer_id,
            scaffold_id=dup.scaffold_id,
            target_iptm=0.60,
            target_cdr3_pep_ipae=5.0,
            wt_iptm=0.55,
            wt_cdr3_pep_ipae=6.0,
            delta_ipae_wt_minus_target=1.0,
            delta_iptm_target_minus_wt=0.05,
            crossing_angle_deg=67.0,
            incident_angle_deg=11.0,
            canonical_polarity=True,
            pep_contact_fraction=0.35,
        )
    )
    # Add Tier 1 WT fallback -> must NEVER appear in top 200 when 230 clean Tier 0 exist
    records.append(
        EvaluatedCandidateRecord(
            candidate_id="yls_wt_fallback",
            target_id="YLS",
            Epitope="YLSGLNYLV",
            V_alpha="TRAV1-2",
            V_beta="TRBV6-5",
            CDR3_alpha="CAVRDSNYQLIW",
            CDR3_beta="CASSLGQAYEQYF",
            J_alpha="TRAJ33",
            J_beta="TRBJ2-7",
            design_conformer_id="YLS_S1",
            scaffold_id="YLS_S1_FALLBACK",
            target_iptm=0.95,
            target_cdr3_pep_ipae=1.5,
            wt_iptm=0.96,  # stronger WT -> Tier 1 fallback
            wt_cdr3_pep_ipae=1.0,
            delta_ipae_wt_minus_target=-0.5,
            delta_iptm_target_minus_wt=-0.01,
            crossing_angle_deg=67.0,
            incident_angle_deg=10.0,
            canonical_polarity=True,
            pep_contact_fraction=0.40,
        )
    )

    # AID: 120 AID_M0 + 100 AID_M4 (220 clean Tier 0)
    for i in range(220):
        basin = "AID_M0" if i < 120 else "AID_M4"
        va, vb = v_pairs[i % len(v_pairs)]
        records.append(
            EvaluatedCandidateRecord(
                candidate_id=f"aid_{i:03d}",
                target_id="AID",
                Epitope="AIDAALTFV",
                V_alpha=va,
                V_beta=vb,
                CDR3_alpha=_make_cdr3(i, "AVS", "F"),
                CDR3_beta=_make_cdr3(i + 5, "ASR", "F"),
                J_alpha="TRAJ20",
                J_beta="TRBJ2-7",
                design_conformer_id=basin,
                scaffold_id=f"{basin}_S{i % 30:02d}",
                target_iptm=0.87 - 0.0005 * i,
                target_cdr3_pep_ipae=2.6 + 0.01 * i,
                wt_iptm=0.52,
                wt_cdr3_pep_ipae=8.5,
                delta_ipae_wt_minus_target=5.9 - 0.01 * i,
                delta_iptm_target_minus_wt=0.35 - 0.0005 * i,
                decoy_max_iptm=0.32,
                crossing_angle_deg=66.5,
                incident_angle_deg=12.0,
                canonical_polarity=True,
                pep_contact_fraction=0.33,
            )
        )

    ranked = select_ranked_portfolio(
        records,
        manifest,
        max_per_scaffold=8,
        max_per_v_pair=12,
    )
    yls_ranked = [r for r in ranked if r.target_id == "YLS"]
    aid_ranked = [r for r in ranked if r.target_id == "AID"]

    assert len(yls_ranked) == 200
    assert len(aid_ranked) == 200
    assert [r.Rank for r in yls_ranked] == list(range(1, 201))
    assert [r.Rank for r in aid_ranked] == list(range(1, 201))

    # No duplicate or WT fallback leaked in
    assert "yls_dup_worse" not in {r.candidate_id for r in yls_ranked}
    assert "yls_wt_fallback" not in {r.candidate_id for r in yls_ranked}

    # Guaranteed top-100 basin balance: YLS 65/35, AID 55/45
    yls_top100_md0 = sum(1 for r in yls_ranked[:100] if r.design_conformer_id == "YLS_MD0")
    yls_top100_s1 = sum(1 for r in yls_ranked[:100] if r.design_conformer_id == "YLS_S1")
    assert (yls_top100_md0, yls_top100_s1) == (65, 35)

    aid_top100_m0 = sum(1 for r in aid_ranked[:100] if r.design_conformer_id == "AID_M0")
    aid_top100_m4 = sum(1 for r in aid_ranked[:100] if r.design_conformer_id == "AID_M4")
    assert (aid_top100_m0, aid_top100_m4) == (55, 45)

    # Diversity caps respected
    from collections import Counter

    assert max(Counter(r.scaffold_id for r in yls_ranked).values()) <= 8
    assert max(Counter((r.V_alpha, r.V_beta) for r in yls_ranked).values()) <= 12

    # Full end-to-end validated export for team_slug="pross-tfold"
    sub_csv = tmp_path / "submissions" / "pross-tfold.csv"
    eval_csv = tmp_path / "evaluated_candidates.csv"
    out_path, report = export_validated_submission(
        ranked,
        manifest,
        sub_csv,
        evaluated_csv_path=eval_csv,
        ref=ref,
    )
    assert out_path == sub_csv
    assert out_path.exists() and eval_csv.exists()
    assert report.is_valid is True
    assert report.errors == ()
    assert report.warnings == ()

    # Double-check standalone validate_submission_csv
    recheck = validate_submission_csv(sub_csv, ref=ref, expected_team="pross-tfold")
    assert recheck.is_valid is True
    assert len(recheck.errors) == 0
    assert recheck.summary["total_rows"] == 400
    assert recheck.summary["designs_per_epitope"] == {"YLSGLNYLV": 200, "AIDAALTFV": 200}
    assert recheck.summary["teams"] == ["pross-tfold"]

    # Also verify `matchmakers-tcr validate` CLI exits 0 on the exported CSV
    capsys.readouterr()
    rc = cli_main(["validate", str(sub_csv), "--team", "pross-tfold", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_valid"] is True
    assert payload["errors"] == []
