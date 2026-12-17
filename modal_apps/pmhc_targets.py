"""Shared pMHC target manifest, canonical HLA-A*02:01 + B2M sequences, and Modal cost constants."""

from __future__ import annotations

from typing import Any

# Canonical mature ectodomain of HLA-A*02:01 heavy chain (275 aa, residues 1-275).
# Verified 100% sequence-identical across all 6 empirical crystal structures:
# 1QEW, 3I6G, 3REW (271 resolved), 6EWC (+C-term P), 7ZUC (+C-term P), 9X7U (missing G1).
HLA_A0201_HEAVY = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYW"
    "DGETRKVKAHSQTHRVDLGTLRGYYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDG"
    "KDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ"
    "RTDAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGT"
    "FQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWE"
)

# Canonical mature human beta-2-microglobulin (B2M, 99 aa, residues 1-99).
# Verified 100% sequence-identical across all 6 empirical crystal structures.
HUMAN_B2M = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDW"
    "SFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
)

RUN_NAME = "20261212-pMHC-prediction-tests"

# Modal public per-second compute rates (Dec 2026 reference, modal.com/pricing).
MODAL_GPU_RATE_PER_SEC: dict[str, float] = {
    "T4": 0.000164,
    "L4": 0.000222,
    "A10G": 0.000306,
    "L40S": 0.000542,
    "A100-40GB": 0.000583,
    "A100-80GB": 0.000694,
    "H100": 0.001097,
}
MODAL_CPU_CORE_RATE_PER_SEC = 0.0000131
MODAL_MEM_GIB_RATE_PER_SEC = 0.00000222

PMHC_TARGETS: list[dict[str, Any]] = [
    # 6 empirical HLA-A*02:01 9-mer crystal structures from data/reference/reference_peptides.csv
    {
        "id": "7ZUC",
        "peptide": "LLLGIGILV",
        "category": "empirical_control",
        "pdb_id": "7ZUC",
        "release_date": "2023-05-24",
        "resolution_angstrom": 1.89,
        "anchors": "2;9",
        "notes": "Post-2021 cutoff empirical control; closest PDB to YLS (4/9 identity).",
    },
    {
        "id": "3REW",
        "peptide": "CLGGLLTMV",
        "category": "empirical_control",
        "pdb_id": "3REW",
        "release_date": "2012-01-18",
        "resolution_angstrom": 1.90,
        "anchors": "2;9",
        "notes": "Pre-2021 cutoff empirical control (EBV LMP2A); shared template for YLS & AID.",
    },
    {
        "id": "1QEW",
        "peptide": "FLWGPRALV",
        "category": "empirical_control",
        "pdb_id": "1QEW",
        "release_date": "2003-11-18",
        "resolution_angstrom": 2.20,
        "anchors": "2;9",
        "notes": "Pre-2021 cutoff empirical control (MAGE-A3); legacy PDB header mislabels allele.",
    },
    {
        "id": "3I6G",
        "peptide": "GLMWLSYFV",
        "category": "empirical_control",
        "pdb_id": "3I6G",
        "release_date": "2010-06-16",
        "resolution_angstrom": 2.20,
        "anchors": "2;9",
        "notes": "Pre-2021 cutoff empirical control (SARS-CoV M protein Mn2).",
    },
    {
        "id": "6EWC",
        "peptide": "RLSSPLHFV",
        "category": "empirical_control",
        "pdb_id": "6EWC",
        "release_date": "2018-11-07",
        "resolution_angstrom": 3.20,
        "anchors": "2;9",
        "notes": "Pre-2021 cutoff empirical control; co-crystallized with LILRB1 chaperone.",
    },
    {
        "id": "9X7U",
        "peptide": "AMDLGIHKV",
        "category": "empirical_control",
        "pdb_id": "9X7U",
        "release_date": "2026-09-23",
        "resolution_angstrom": 1.59,
        "anchors": "2;9",
        "notes": (
            "Post-2021 & post-2025 cutoff empirical control (UTP20 D2661H); zero-leakage test."
        ),
    },
    # Wild-type NUP210 self-peptide control (1 substitution away from AID at P8: S vs F)
    {
        "id": "AID_WT",
        "peptide": "AIDAALTSV",
        "category": "specificity_control",
        "pdb_id": None,
        "release_date": None,
        "resolution_angstrom": None,
        "anchors": "2;9",
        "notes": "Wild-type human NUP210 420-428; differs from AID only at P8 (S vs F).",
    },
    # Wild-type self-peptide control for Target #1 YLS (1 substitution at P7: N vs Y)
    {
        "id": "YLS_WT",
        "peptide": "YLSGLNNLV",
        "category": "specificity_control",
        "pdb_id": None,
        "release_date": None,
        "resolution_angstrom": None,
        "anchors": "2;9",
        "notes": "Wild-type counterpart of YLS (YLSGLNYLV); differs only at P7 (N vs Y).",
    },
    # Competition targets
    {
        "id": "YLS",
        "peptide": "YLSGLNYLV",
        "category": "target",
        "pdb_id": None,
        "release_date": None,
        "resolution_angstrom": None,
        "anchors": "2;9",
        "notes": "MATCHMAKERS Competition Target #1 (Epitope 1).",
    },
    {
        "id": "AID",
        "peptide": "AIDAALTFV",
        "category": "target",
        "pdb_id": None,
        "release_date": None,
        "resolution_angstrom": None,
        "anchors": "2;9",
        "notes": "MATCHMAKERS Competition Target #2 (Epitope 2; NUP210 P8 S->F neoepitope).",
    },
]

ENSEMBLE_SMOKE_RUN_NAME = "20261213-pMHC-ensemble-smoke-test"
ENSEMBLE_FULL_RUN_NAME = "20261213-pMHC-ensemble-benchmark"

OPTION_A_2026_CONTROLS: list[dict[str, Any]] = [
    {
        "id": "21EX",
        "peptide": "VVPYEPPEV",
        "category": "empirical_control",
        "pdb_id": "21EX",
        "release_date": "2026-09-09",
        "resolution_angstrom": 2.02,
        "anchors": "2;9",
        "notes": (
            "Post-2025 cutoff empirical control (p53 WT, Acta Cryst D 2026); paired with 21GJ."
        ),
    },
    {
        "id": "21GJ",
        "peptide": "VVPDEPPEV",
        "category": "empirical_control",
        "pdb_id": "21GJ",
        "release_date": "2026-09-09",
        "resolution_angstrom": 1.83,
        "anchors": "2;9",
        "notes": (
            "Post-2025 cutoff empirical control (p53 Y220D neoantigen); "
            "single P4 Y->D causes 2.79 A P5 backbone switch vs 21EX."
        ),
    },
    {
        "id": "9XME",
        "peptide": "AMDLGIDKV",
        "category": "empirical_control",
        "pdb_id": "9XME",
        "release_date": "2026-09-23",
        "resolution_angstrom": 2.04,
        "anchors": "2;9",
        "notes": (
            "Post-2025 cutoff empirical control (UTP20 WT, J Struct Biol 2026); "
            "rigid single-sub pair with 9X7U (0.14 A shift)."
        ),
    },
    {
        "id": "27EV",
        "peptide": "GLDNHTILL",
        "category": "empirical_control",
        "pdb_id": "27EV",
        "release_date": "2026-11-11",
        "resolution_angstrom": 1.86,
        "anchors": "2;9",
        "notes": (
            "Post-2025 cutoff empirical control (BHA 543-551, J Immunol 2026); "
            "contains crystallographic P5-His altloc heterogeneity."
        ),
    },
]

PMHC_ENSEMBLE_TARGETS: list[dict[str, Any]] = PMHC_TARGETS + OPTION_A_2026_CONTROLS


def select_targets(target_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Return target dicts matching `target_ids` (defaulting to ['9X7U'])."""
    wanted = ["9X7U"] if target_ids is None else [t.strip() for t in target_ids if t.strip()]
    by_id = {t["id"]: t for t in PMHC_ENSEMBLE_TARGETS}
    missing = [tid for tid in wanted if tid not in by_id]
    if missing:
        raise ValueError(f"Unknown target_id(s): {missing}. Available: {list(by_id)}")
    return [by_id[tid] for tid in wanted]

