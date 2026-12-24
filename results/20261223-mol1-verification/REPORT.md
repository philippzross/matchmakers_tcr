# Mol-1 Independent 4th-Engine Verification Report (`20261223-mol1-verification`)

**Team:** `pross-tfold` (PRoss-Tfold)  
**Scope:** **Scope D** — All **100 Top-50 finalists** (`YLSGLNYLV` Ranks 1–50 + `AIDAALTFV` Ranks 1–50 from `submissions/pross-tfold.csv`), paired Target + WT = **200 / 200 Mol-1 jobs** (`0` errors, `0` OOM, `0 / 1,000` sample clashes)  
**Engine:** **Mol-1** (`molence/Mol-1`, `mol-1-base.pt`; `N_cycle=20`, `N_sample=5`, `sample_diffusion_chunk_size=5`, `N_msa=12,360`, `bf16`, TF32, `flashpairformer` via `opt-core==0.5.228.0` + `cuequivariance==0.10.0` + Fast LayerNorm `sm89`, seed `101`)  
**Total Mol-1 Spend:** **`$5.86`** (`$0.45` 2-job Community pilot + `$5.40` settled 200-job Community wave; `$5.38` wave-window delta; remaining RunPod balance **`$12.42`**)  
**Cloud & Submission Hygiene:** RunPod `pods: []` verified (`0` active pods); `submissions/pross-tfold.csv` **untouched** (`VALID`, `0` errors, `0` warnings)

> **Scientific Framing Notice:** All scores reported in this document — including Mol-1, Protenix-MSA, Boltz-2 X-ray, and Boltz-2 MD `ipTM`, `pep_tcr_iptm`, `cdr3_pep_iPAE`, `ΔiPAE`, `ΔipTM`, docking geometry angles, contact counts, and decoy/template margins — are **computational proxies for predicted structure, binding, target-over-WT selectivity, and agonist docking geometry**. None of these metrics are empirical binding affinity, TCR triggering, or autoreactivity measurements; experimental wet-lab validation remains required.

---

## 1. Executive Summary

We (Phil Ross, Gemini Neon, and Gemini Helium) executed an independent 4th-engine structural verification of all 100 Top-50 finalist designs from `submissions/pross-tfold.csv` using **Mol-1** (`molence/Mol-1`), a completely distinct co-folding model family, alongside our three prior engines (**Boltz-2 X-ray**, **Boltz-2 MD**, and **Protenix-MSA**). All 200 paired Target + WT predictions completed cleanly on RunPod Community Cloud with **zero failures, zero steric clashes across all 1,000 generated diffusion samples, and 95% canonical TCR docking polarity**.

### Key Outcomes

| Metric | `YLSGLNYLV` (`n = 50`) | `AIDAALTFV` (`n = 50`) | Combined (`n = 100`) |
|---|---:|---:|---:|
| Completed paired jobs / sample JSON clashes | 100 / 100 (`0 / 500`) | 100 / 100 (`0 / 500`) | **200 / 200 (`0 / 1,000`)** |
| Mol-1 canonical polarity | **49 / 50 (98.0%)** | **46 / 50 (92.0%)** | **95 / 100 (95.0%)** |
| Mol-1 `geom6` pass (all 6 empirical gates) | 29 / 50 (58.0%) | 31 / 50 (62.0%) | **60 / 100 (60.0%)** |
| Mol-1 `induced_fit_pep_rmsd < 1.0 Å` / `< 2.0 Å` | 50 / 50 (100%) | 50 / 50 (100%) | **100 / 100 (100%)** |
| Mol-1 median `target_iptm` [IQR] | 0.712 [0.675, 0.751] | 0.695 [0.665, 0.787] | **0.705 [0.670, 0.753]** |
| Mol-1 `target_iptm >= 0.70` / `>= 0.75` / `>= 0.80` | 28 / 13 / 2 | 24 / 14 / 11 | **52 / 27 / 13** |
| Mol-1 dual-positive selectivity (`ΔiPAE>0 ∧ ΔipTM>0`) | 27 / 50 (54.0%) | 26 / 50 (52.0%) | **53 / 100 (53.0%)** |
| Mol-1 pass (`geom6 ∧ ΔiPAE>0 ∧ ΔipTM>0`): **any / ≥0.70 / ≥0.75** | 16 / 12 / 6 | 16 / 12 / 8 | **32 / 24 / 14** |
| Prior **Triple-Engine T0** (`X-ray ∧ MD ∧ Protenix-MSA`) | 9 / 50 | 28 / 50 | **37 / 100** |
| **Quadruple-Engine T0** (`Triple-T0 ∧ Mol-1 pass`): **any / ≥0.70 / ≥0.75** | **5 / 4 / 1** | **9 / 8 / 6** | **14 / 12 / 7** |
| **SEXTUPLE-Validated** (`Quad-T0 ∧ decoy-clean ∧ tmpl-clean`): **any / ≥0.70 / ≥0.75** | 0 / 0 / 0 | **4 / 4 / 3** | **4 / 4 / 3** |
| Mol-1 Top-10 confirmation (`Quad-any` in submitted Ranks 1–10) | **5 / 10** (`#1, #5, #7, #8, #9`) | **4 / 10** (`#3, #5, #6, #8`) | **9 / 20 (45.0%)** |
| Induced-fit mutant-over-WT preference (all 7 conformers) | 25 / 50 (50.0%) | **47 / 50 (94.0%)** | **72 / 100 (72.0%)** |

### Core Scientific Takeaways

1. **Strong cross-engine structural & biophysical consensus, genuinely orthogonal selectivity:** Mol-1 correlates significantly with all three prior engines on global confidence (`target_iptm` Spearman `ρ = +0.327` to `+0.441`, `p <= 9.0e-4`), local interface error (`target_cdr3_pep_ipae` `ρ = +0.271` to `+0.392`, `p <= 6.3e-3`), TCR C-terminal footprint (`tcr_com_x_A` `ρ = +0.404` to `+0.454`, `p <= 3.1e-5`), and hydrophobic MHC contact count (`hydrophobic_mhc` `ρ = +0.426` to `+0.582`, `p <= 1.0e-5`). Target-over-WT selectivity margins (`ΔiPAE`, `ΔipTM`) are weakly positive vs. Boltz-2 (`ΔiPAE` vs. X-ray `ρ = +0.210, p = 0.036`) and orthogonal to Protenix-MSA (`ρ = -0.100, p = 0.321`), making 4-engine intersection genuinely discriminative rather than redundant.
2. **Mol-1 is substantially more conservative in confidence calibration:** Across the exact same 100 finalists, median `target_iptm` steps monotonically downward across engines (`0.946` Boltz-2 X-ray → `0.851` Boltz-2 MD → `0.816` Protenix-MSA → **`0.705` Mol-1**) and median `target_cdr3_pep_ipae` expands (`2.04` → `4.42` → `6.71` → **`17.28 Å`**), even though Mol-1 recovers **closer peptide backbone geometry** (`induced_fit_pep_rmsd` median **`0.341 Å`**, tighter than all three prior engines!). Applying Boltz-2/Protenix `0.80`–`0.90` cutoffs directly to Mol-1 would discard high-agreement designs; `geom6 ∧ ΔiPAE>0 ∧ ΔipTM>0` paired with Mol-1-calibrated `ipTM >= 0.70` (or strict `>= 0.75`) yields clean, interpretable tiers.
3. **High-conviction Quadruple- and Sextuple-validated champions:** All **14** Quadruple-Engine Consensus Champions reside within submitted **Ranks 1–20** (`9 / 20` in Top-10, `5 / 30` in Ranks 11–25, `0 / 50` in Ranks 26–50; note that `triple_engine_t0` itself is concentrated in Ranks 1–25). On `AIDAALTFV`, **three** designs pass the strictest **SEXTUPLE-0.75** bar (all 4 engines with Mol-1 `ipTM >= 0.75`, both unrelated decoys `3REW`/`7ZUC`, and 7-conformer template forcing): **`AID #6`** (`4MNQ_0013`), **`AID #12`** (`6VQO_0006`), and **`AID #14`** (`4MNQ_0016`), plus **`AID #8`** (`7PBC_0027`, **SEXTUPLE-0.70**).
4. **Actionable audit flags for wet-lab prioritization (submission untouched):** Mol-1 flags three genuine Top-10 docking failures — **`AID #1`** (`2PYE_0035`, detached TCR), **`AID #4`** (`8GOM_0000`, inverted polarity), and **`YLS #4`** (`5ISZ_0013`, tilted `122°`) — plus one strong WT-selectivity reversal (**`AID #2`**, `4MNQ_0008`, `ΔiPAE = -13.00`), while **`YLS #2`**, **`YLS #3`**, and **`AID #9`** narrowly miss the `[25°, 85°]` crossing-angle gate by only `1.1°–3.4°` (with `YLS #2` and `#3` strongly confirming positive WT selectivity).

---

## 2. Verification Cohort, Data Integrity & 5-Sample Convergence Audit

- **Cohort:** All 100 Top-50 finalists (`50 YLSGLNYLV` + `50 AIDAALTFV`) mapped via `experiments/tcr_design/20261223-mol1-verification/top50_rank_map.csv` and verified **100 / 100** exact match on `Sample_id`, `Rank`, `CDR3_alpha`, and `CDR3_beta` against `submissions/pross-tfold.csv`, `final_400_master_metrics_with_protenix.csv`, `evaluated_candidates.csv`, and `per_engine_evaluated.json`.
- **Artifact completeness:** `200 / 200` job directories present locally under `experiments/tcr_design/20261223-mol1-verification/scope_d_wave/results/mol1/`, each containing all **5** `*_sample_{0..4}.cif` files, all **5** `*_summary_confidence_sample_{0..4}.json` files, and `1` CRC-verified `pae_*.npz` (`647–718 KB`), with `0` leftover bulky `full_data_sample_*.json` files.
- **Clashes:** **`0 / 1,000`** sample JSONs reported `has_clash = true` (`0 / 500` Target, `0 / 500` WT).
- **Important scoring provenance & 5-sample convergence note:** During unified on-pod scoring on `p0`, `evaluated_candidates.csv` aggregated all 5 diffusion samples (`n_diffusion_samples = 5`, median) for the `34` candidates whose target job ran natively on `p0` (`17 YLS`, `17 AID`), and used `sample_0` (`n_diffusion_samples = 1`) for the `66` candidates synced from `p1`/`p2` (`33 YLS`, `33 AID`). Because all `1,000` sample JSONs (`200 × 5`) were pulled locally, our analysis script [`scripts/analyze_mol1_verification.py`](../../scripts/analyze_mol1_verification.py) independently audited all 5 samples across all 100 candidates:
  - **5-sample `ipTM` range (`max - min`):** Target median **`0.0024`** [IQR `0.0011, 0.0098`], max `0.0821`; WT median **`0.0026`** [IQR `0.0011, 0.0154`], max `0.0859`.
  - **`|sample_0 - 5-sample median|`:** Target median **`0.0006`** [IQR `0.0003, 0.0013`], max `0.0206`; WT median **`0.0007`** [IQR `0.0004, 0.0015`], max `0.0149`.
  - **Pass/fail invariance:** **99 / 100** candidates have **identical** `mol1_pass_any` and `mol1_pass_075` decisions under full 5-sample median vs. `evaluated_candidates.csv`, and **100 / 100** have identical `quad_*` and `sextuple_*` classifications. The sole borderline flip is `YLS #14` (`YLS_YLS_YLS_S1_7PDW_0000`, `target_iptm = 0.6736`), whose `ΔipTM` shifts from `-0.0059` (`s0`) to `+0.0024` (`med5`).

---

## 3. Calibration Differences Across All 4 Co-Folding Engines

All Top-50 finalists (`n = 100`) were evaluated under four independent structural prediction configurations (`boltz2_xray` and `boltz2_md` achieve `100 / 100` `geom6` pass by prior Stage 3A-2 selection):

| Scope | Engine | `target_iptm` Med [IQR] | `cdr3_pep_iPAE` (Å) Med [IQR] | `ΔiPAE` (Å) Med [IQR] | `ΔipTM` Med [IQR] | `geom6` Pass | `IF_RMSD` (Å) Med [IQR] |
|---|---|---:|---:|---:|---:|---:|---:|
| **ALL** (`n=100`) | Boltz-2 X-ray | 0.946 [0.935, 0.957] | 2.04 [1.71, 2.37] | +0.43 [+0.18, +0.86] | +0.0118 [+0.0061, +0.0222] | 100 / 100 | 0.474 [0.408, 0.540] |
| **ALL** (`n=100`) | Boltz-2 MD | 0.851 [0.836, 0.867] | 4.42 [3.67, 5.47] | +0.66 [+0.35, +1.24] | +0.0147 [+0.0050, +0.0272] | 100 / 100 | 0.520 [0.464, 0.610] |
| **ALL** (`n=100`) | Protenix-MSA | 0.816 [0.777, 0.864] | 6.71 [4.81, 8.67] | +0.11 [-0.79, +1.38] | +0.0006 [-0.0208, +0.0296] | 84 / 100 | 0.403 [0.353, 0.449] |
| **ALL** (`n=100`) | **Mol-1 (`N_cycle=20`)** | **0.705 [0.670, 0.753]** | **17.28 [12.45, 20.09]** | **+0.35 [-2.08, +2.55]** | **+0.0042 [-0.0268, +0.0271]** | **60 / 100** | **0.341 [0.290, 0.424]** |
| `YLS` (`n=50`) | Boltz-2 X-ray | 0.945 [0.934, 0.953] | 2.09 [1.78, 2.35] | +0.37 [+0.13, +0.61] | +0.0091 [+0.0033, +0.0150] | 50 / 50 | 0.523 [0.472, 0.565] |
| `YLS` (`n=50`) | Boltz-2 MD | 0.854 [0.842, 0.868] | 4.08 [3.64, 5.36] | +0.56 [+0.19, +0.84] | +0.0103 [+0.0012, +0.0194] | 50 / 50 | 0.554 [0.477, 0.647] |
| `YLS` (`n=50`) | Protenix-MSA | 0.801 [0.767, 0.854] | 7.58 [5.64, 9.31] | -0.22 [-0.80, +0.99] | -0.0077 [-0.0204, +0.0140] | 42 / 50 | 0.368 [0.329, 0.400] |
| `YLS` (`n=50`) | **Mol-1 (`N_cycle=20`)** | **0.712 [0.675, 0.751]** | **16.36 [12.71, 19.30]** | **+0.34 [-1.98, +2.76]** | **+0.0053 [-0.0255, +0.0273]** | **29 / 50** | **0.327 [0.299, 0.414]** |
| `AID` (`n=50`) | Boltz-2 X-ray | 0.948 [0.940, 0.957] | 2.01 [1.64, 2.37] | +0.55 [+0.24, +1.04] | +0.0136 [+0.0090, +0.0268] | 50 / 50 | 0.432 [0.389, 0.490] |
| `AID` (`n=50`) | Boltz-2 MD | 0.847 [0.833, 0.864] | 4.65 [4.12, 5.81] | +1.09 [+0.55, +1.92] | +0.0214 [+0.0117, +0.0348] | 50 / 50 | 0.498 [0.462, 0.583] |
| `AID` (`n=50`) | Protenix-MSA | 0.845 [0.781, 0.874] | 5.54 [4.53, 8.12] | +0.62 [-0.62, +2.06] | +0.0139 [-0.0204, +0.0439] | 42 / 50 | 0.443 [0.409, 0.482] |
| `AID` (`n=50`) | **Mol-1 (`N_cycle=20`)** | **0.695 [0.665, 0.787]** | **17.38 [9.91, 21.43]** | **+0.60 [-2.32, +2.35]** | **+0.0024 [-0.0277, +0.0255]** | **31 / 50** | **0.352 [0.282, 0.436]** |

**Recommended Mol-1 Tier Calibration:** Because Mol-1's confidence head assigns markedly lower `ipTM` (`-0.24` vs. Boltz-2 X-ray, `-0.11` vs. Protenix-MSA) and ~2.6×–8.5× higher `cdr3_pep_iPAE` despite tighter peptide backbone fidelity (`0.341 Å` vs. `0.403–0.520 Å`), Mol-1 cleanly separates into five tiers:

| Mol-1 Tier | Definition | `YLS` (`n=50`) | `AID` (`n=50`) | **ALL (`n=100`)** |
|---|---|---:|---:|---:|
| **`T0_strict_075`** | `geom6 ∧ ΔiPAE>0 ∧ ΔipTM>0 ∧ ipTM >= 0.75` | 6 | 8 | **14** |
| **`T0_070`** | `geom6 ∧ ΔiPAE>0 ∧ ΔipTM>0 ∧ 0.70 <= ipTM < 0.75` | 6 | 4 | **10** |
| **`T0_low_iptm`** | `geom6 ∧ ΔiPAE>0 ∧ ΔipTM>0 ∧ ipTM < 0.70` | 4 | 4 | **8** |
| `T1_geom_only` | `geom6`, fails selectivity (`ΔiPAE <= 0` or `ΔipTM <= 0`) | 13 | 15 | **28** |
| `T2_geom_fail` | Fails ≥1 of the 6 geometry/CoM/contact gates | 21 | 19 | **40** |

Note that **`ipTM >= 0.70`** captures 24/32 (75%) of Mol-1's `geom6`-clean dual-selective hits (including **12/14** Quadruple-Engine hits and **4/4** SEXTUPLE hits), whereas **`ipTM >= 0.75`** isolates an ultra-conservative core of 14 hits (`7` Quadruple, `3` SEXTUPLE).

---

## 4. Mol-1 Folding Quality & Empirical HLA-A\*02:01 Signaling Metrics

### 4.1 Full Distributions by Target and Design Basin (Median [IQR])

| Metric (Empirical Target Ideal) | ALL (`n=100`) | `YLS` (`n=50`) | `AID` (`n=50`) | `YLS_MD0` (`n=27`) | `YLS_S1` (`n=23`) | `AID_M0` (`n=29`) | `AID_M4` (`n=21`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `target_iptm` (higher) | 0.705 [0.670, 0.753] | 0.712 [0.675, 0.751] | 0.695 [0.665, 0.787] | 0.699 [0.678, 0.743] | 0.733 [0.676, 0.765] | 0.688 [0.656, 0.748] | 0.707 [0.666, 0.806] |
| `wt_iptm` | 0.711 [0.669, 0.769] | 0.711 [0.678, 0.741] | 0.713 [0.654, 0.777] | 0.698 [0.675, 0.737] | 0.723 [0.679, 0.762] | 0.704 [0.653, 0.774] | 0.723 [0.683, 0.777] |
| `delta_iptm` (`tgt - wt`, >0) | +0.0042 [-0.0268, +0.0271] | +0.0053 [-0.0255, +0.0273] | +0.0024 [-0.0277, +0.0255] | +0.0084 [-0.0158, +0.0227] | +0.0032 [-0.0266, +0.0323] | +0.0013 [-0.0216, +0.0226] | +0.0042 [-0.0290, +0.0310] |
| `target_pep_tcr_iptm` | 0.294 [0.212, 0.454] | 0.300 [0.225, 0.436] | 0.291 [0.177, 0.527] | 0.283 [0.222, 0.393] | 0.345 [0.235, 0.475] | 0.269 [0.171, 0.444] | 0.302 [0.221, 0.531] |
| `wt_pep_tcr_iptm` | 0.314 [0.209, 0.468] | 0.318 [0.219, 0.419] | 0.314 [0.175, 0.500] | 0.278 [0.208, 0.404] | 0.336 [0.229, 0.461] | 0.294 [0.139, 0.502] | 0.357 [0.243, 0.495] |
| `delta_pep_tcr_iptm` | +0.0004 [-0.0711, +0.0676] | -0.0053 [-0.0670, +0.0748] | +0.0074 [-0.0737, +0.0557] | +0.0138 [-0.0491, +0.0717] | -0.0087 [-0.0659, +0.0796] | +0.0047 [-0.0379, +0.0473] | +0.0187 [-0.0776, +0.0745] |
| `target_cdr3_pep_ipae` (Å, lower) | 17.28 [12.45, 20.09] | 16.36 [12.71, 19.30] | 17.38 [9.91, 21.43] | 18.10 [13.80, 19.67] | 14.83 [12.07, 19.14] | 17.70 [13.31, 21.48] | 16.94 [9.25, 20.51] |
| `wt_cdr3_pep_ipae` (Å) | 17.26 [12.16, 20.47] | 17.11 [13.20, 19.72] | 17.88 [11.20, 21.98] | 17.54 [14.66, 20.33] | 15.53 [12.38, 18.62] | 18.25 [11.64, 22.86] | 15.46 [10.72, 19.36] |
| `delta_ipae` (`wt - tgt`, >0) | +0.35 [-2.08, +2.55] | +0.34 [-1.98, +2.76] | +0.60 [-2.32, +2.35] | +0.82 [-1.64, +2.62] | +0.29 [-1.98, +2.66] | +0.69 [-2.25, +2.48] | +0.50 [-2.34, +1.98] |
| `crossing_angle_deg` (`25–85°`) | 66.01 [55.99, 73.39] | 68.09 [57.33, 76.96] | 64.75 [54.41, 71.57] | 70.01 [63.64, 80.68] | 63.96 [55.88, 72.61] | 61.27 [54.08, 70.65] | 66.50 [61.46, 71.92] |
| `incident_angle_deg` (`<=25°`) | 13.86 [8.31, 20.25] | 12.86 [8.12, 17.60] | 14.85 [9.53, 22.05] | 10.39 [7.54, 15.02] | 15.10 [8.99, 20.80] | 18.34 [7.32, 25.34] | 13.79 [11.50, 16.26] |
| `pep_contact_fraction` (`>=0.25`) | 0.322 [0.273, 0.383] | 0.342 [0.289, 0.408] | 0.312 [0.243, 0.347] | 0.360 [0.300, 0.404] | 0.331 [0.257, 0.414] | 0.296 [0.237, 0.346] | 0.330 [0.301, 0.347] |
| `pep_contacts` (~120 ideal) | 85.0 [70.8, 110.3] | 86.5 [71.3, 109.8] | 83.5 [69.5, 109.3] | 87.0 [69.0, 106.0] | 86.0 [78.5, 122.0] | 83.0 [61.0, 104.0] | 86.0 [73.0, 112.0] |
| `pep_contacts_p4_p8` (~80 ideal) | **77.0 [62.0, 95.3]** | 75.5 [62.0, 92.0] | 79.0 [63.5, 100.5] | 70.0 [62.0, 84.0] | 77.0 [60.5, 106.5] | 70.0 [54.0, 95.0] | **80.0 [73.0, 104.0]** |
| `pep_hbonds` (~5–7 ideal) | 4.5 [2.0, 6.0] | **6.0 [4.0, 7.0]** | 3.0 [1.0, 5.0] | 5.0 [4.0, 6.0] | 6.0 [4.5, 8.0] | 3.0 [1.0, 5.0] | 4.0 [1.0, 5.0] |
| `hydrophobic_mhc` (<25 clean) | **6.0 [3.0, 11.3]** | 5.0 [2.3, 8.8] | 6.0 [3.0, 12.8] | 5.0 [2.5, 7.5] | 5.0 [2.5, 10.5] | 8.0 [3.0, 14.0] | 5.0 [3.0, 8.0] |
| `contacts_hla_r65` (<25 clean) | 22.5 [14.0, 37.0] | 28.5 [16.3, 38.8] | 21.0 [12.3, 32.3] | 25.0 [17.5, 39.0] | 30.0 [13.5, 37.5] | 21.0 [14.0, 30.0] | 21.0 [12.0, 33.0] |
| `mhc_alpha1_fraction` (~0.45–0.55) | **0.469 [0.334, 0.577]** | 0.497 [0.394, 0.601] | 0.444 [0.309, 0.574] | 0.479 [0.371, 0.569] | 0.515 [0.399, 0.610] | 0.442 [0.309, 0.588] | 0.444 [0.316, 0.483] |
| `tcr_com_x_A` (`>= -2.0 Å`) | +1.53 [-0.74, +4.51] | +1.21 [-1.36, +2.86] | +2.49 [-0.09, +5.52] | +1.39 [+0.19, +2.82] | -0.26 [-2.77, +2.80] | +2.48 [-0.66, +6.69] | +2.51 [+0.64, +5.33] |
| `tcr_com_z_A` (`>= 15.0 Å`) | 32.31 [31.81, 32.89] | 32.72 [31.99, 33.31] | 32.10 [31.33, 32.48] | 33.15 [32.45, 33.50] | 32.32 [31.88, 32.83] | 32.00 [31.42, 32.29] | 32.32 [31.18, 32.53] |
| `cdr3b_hydrophobic_frac` (<=0.42) | 0.200 [0.154, 0.289] | 0.200 [0.167, 0.273] | 0.207 [0.093, 0.300] | 0.182 [0.160, 0.261] | 0.231 [0.167, 0.300] | 0.214 [0.154, 0.300] | 0.167 [0.091, 0.286] |
| `induced_fit_pep_rmsd` (Å) | **0.341 [0.290, 0.424]** | 0.327 [0.299, 0.414] | 0.352 [0.282, 0.436] | 0.326 [0.307, 0.397] | 0.328 [0.289, 0.449] | 0.350 [0.258, 0.445] | 0.354 [0.292, 0.393] |

### 4.2 Individual `geom6` Gate Pass Rates & Rank Stratification

| Group | `n` | Polarity | Cross `25–85°` | Tilt `<=25°` | `pep_frac >=0.25` | `CoM X >=-2Å` | `CoM Z >=15Å` | **`geom6`** | `pass_any` / `0.75` | `QUAD any` / `0.75` | `SEXT any` / `0.75` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | 100 | 95 | 82 | 83 | 80 | 83 | 95 | **60** | 32 / 14 | 14 / 7 | 4 / 3 |
| `YLS` | 50 | 49 | 41 | 44 | 44 | 42 | 49 | **29** | 16 / 6 | 5 / 1 | 0 / 0 |
| `AID` | 50 | 46 | 41 | 39 | 36 | 41 | 46 | **31** | 16 / 8 | 9 / 6 | 4 / 3 |
| `YLS_MD0` | 27 | 26 | 20 | 25 | 26 | 26 | 27 | 16 | 9 / 1 | 3 / 0 | 0 / 0 |
| `YLS_S1` | 23 | 23 | 21 | 19 | 18 | 16 | 22 | 13 | 7 / 5 | 2 / 1 | 0 / 0 |
| `AID_M0` | 29 | 25 | 22 | 21 | 18 | 23 | 27 | 14 | 7 / 4 | 4 / 3 | 2 / 1 |
| `AID_M4` | 21 | 21 | 19 | 18 | 18 | 18 | 19 | **17 (81%)** | 9 / 4 | 5 / 3 | 2 / 2 |
| **Top-10** (R1–10) | 20 | — | — | — | — | — | — | **14 (70%)** | **9 / 3** | **9 / 3** | 2 / 1 |
| **R11–25** | 30 | — | — | — | — | — | — | 17 (57%) | 8 / 4 | 5 / 4 | 2 / 2 |
| **R26–50** | 50 | — | — | — | — | — | — | 29 (58%) | 15 / 7 | 0 / 0 | 0 / 0 |

Notice **`AID_M4`** stands out structurally in Mol-1 (`81.0%` `geom6` pass rate, `100%` canonical polarity, median `p4–p8 = 80`, `hydrophobic_mhc = 5`), whereas **`YLS_S1`** achieved higher Mol-1 `target_iptm` (`0.733` vs. `0.699` for `YLS_MD0`) and more `T0_strict_075` passes (`5/23` vs. `1/27`).

---

## 5. Induced-Fit Conformational Basin Consensus (700 Conformer Scores)

Mol-1's predicted peptide backbones were compared against all 7 conformational states per epitope (`experiments/tcr_design/20261223-mol1-verification/scope_d_wave/scored/all_conformer_scores.csv`):

| Epitope | Conformer | Mol-1 Backbone RMSD (Å) Med [IQR] | Nearest (Pos-Only): Boltz-2 X-ray / MD / Protenix / **Mol-1** | Nearest (All 7, Mol-1) |
|---|---|---:|---|---|
| **`YLS`** (`n=50`) | `YLS_S1` (pos) | **0.337 [0.300, 0.464]** | 7 / 4 / 13 / **35** | **24** |
| | `YLS_MD0` (pos) | 0.429 [0.401, 0.500] | **33** / **40** / 3 / **14** | 0 |
| | `YLS_S0` (pos) | 0.477 [0.403, 0.536] | 1 / 4 / 15 / 0 | 0 |
| | `YLS_S2` (pos) | 0.529 [0.450, 0.597] | 9 / 2 / **19** / 1 | 1 |
| | `YLS_WT_S0` (WT) | 0.344 [0.276, 0.407] | — | **25** |
| | `YLS_WT_S1` (WT) | 0.476 [0.445, 0.526] | — | 0 |
| | `YLS_WT_MD1` (WT) | 0.574 [0.507, 0.616] | — | 0 |
| **`AID`** (`n=50`) | `AID_M0` (pos) | 0.598 [0.287, 0.997] | 2 / 3 / 2 / **20** | **18** |
| | `AID_M1` (pos) | **0.511 [0.341, 0.823]** | 1 / 4 / 0 / 6 | 5 |
| | `AID_M2` (pos) | 0.861 [0.564, 0.990] | **37** / **32** / **23** / **11** | 11 |
| | `AID_M3` (pos) | 0.567 [0.512, 0.734] | 7 / 5 / 8 / 4 | 4 |
| | `AID_M4` (pos) | 0.744 [0.589, 0.837] | 3 / 6 / **17** / **9** | 9 |
| | `AID_WT_M0` (WT) | 0.597 [0.309, 0.969] | — | 3 |
| | `AID_WT_M1` (WT) | 0.681 [0.576, 0.862] | — | 0 |

- **`AID` mutant-state preference is overwhelming (`47 / 50 = 94.0%`):** Nearly every AID design's Mol-1 peptide sits closer to a mutant AID conformer than to *either* WT NUP210 conformer (median `min_wt_RMSD - min_mut_RMSD = +0.079 Å [0.034, 0.411]`). While Boltz-2 and Protenix concentrated heavily in `AID_M2` (`37`, `32`, `23`), Mol-1 splits cleanly across **`AID_M0` (`20/50`), `AID_M2` (`11/50`), and `AID_M4` (`9/50`)** — matching `design_conformer_id` **`21 / 50`** (vs. `4` Boltz-2 X-ray, `4` MD, `8` Protenix-MSA). Notably, **4 / 4** SEXTUPLE AID champions land in mutant-enriched P6-Leu states (`#6` → `AID_M2`, `#12` → `AID_M4`, `#14` → `AID_M2`, `#8` → `AID_M3`).
- **`YLS` concentrates in `YLS_S1` (`35/50`) and `YLS_MD0` (`14/50`):** Exact design-basin match is **`23 / 50`** (matching Boltz-2 X-ray `23` and MD `22`, vs. Protenix `9`). Across all 7 conformers including WT, `25 / 50` sit closer to a mutant conformer (`24 YLS_S1`, `1 YLS_S2`) and `25 / 50` sit closer to `YLS_WT_S0` (`min_wt - min_mut = +0.008 Å [-0.147, +0.104]`), reflecting the subtle P7 `Y→N` mutation in YLS relative to AID's bulkier P8 `S→F` change.

---

## 6. Cross-Engine Correlations & Submitted Rank Enrichment

Pure-stdlib exact tie-adjusted **Spearman `ρ`** (with exact two-sided `p`) and **Pearson `r`** comparing **Mol-1** against each prior engine across all `n = 100` Top-50 finalists (per-target values in `four_engine_summary.json`):

| Metric | Mol-1 vs. Boltz-2 X-ray (`n=100`) | Mol-1 vs. Boltz-2 MD (`n=100`) | Mol-1 vs. Protenix-MSA (`n=100`) |
|---|---|---|---|
| `target_iptm` | **`ρ = +0.327` (`p=9.0e-4`), `r = +0.253`** | **`ρ = +0.441` (`p=4.0e-6`), `r = +0.437`** | **`ρ = +0.356` (`p=2.8e-4`), `r = +0.364`** |
| `target_cdr3_pep_ipae` | **`ρ = +0.271` (`p=6.3e-3`), `r = +0.239`** | **`ρ = +0.392` (`p=5.5e-5`), `r = +0.398`** | **`ρ = +0.345` (`p=4.3e-4`), `r = +0.358`** |
| `delta_ipae` | **`ρ = +0.210` (`p=0.036`), `r = +0.267`** | `ρ = +0.115` (`p=0.254`), `r = +0.130` | `ρ = -0.100` (`p=0.321`), `r = -0.119` |
| `delta_iptm` | `ρ = +0.167` (`p=0.096`), `r = +0.205` | `ρ = +0.143` (`p=0.156`), `r = +0.080` | `ρ = -0.010` (`p=0.922`), `r = -0.025` |
| `crossing_angle_deg` | `ρ = +0.125` (`p=0.216`), `r = -0.013` | NA | `ρ = +0.127` (`p=0.207`), `r = +0.089` |
| `tcr_com_x_A` | **`ρ = +0.429` (`p=8.0e-6`), `r = +0.152`** | **`ρ = +0.454` (`p=2.0e-6`), `r = +0.171`** | **`ρ = +0.404` (`p=3.1e-5`), `r = +0.050`** |
| `pep_contacts_p4_p8` | `ρ = +0.196` (`p=0.051`), `r = +0.187` | **`ρ = +0.265` (`p=7.7e-3`), `r = +0.279`** | `ρ = +0.183` (`p=0.068`), `r = +0.101` |
| `hydrophobic_mhc` | **`ρ = +0.465` (`p=1.0e-6`), `r = +0.274`** | **`ρ = +0.426` (`p=1.0e-5`), `r = +0.222`** | **`ρ = +0.582` (`p<1e-6`), `r = +0.296`** |

- **Per-target highlight:** On `YLS` (`n=50`), `target_iptm` correlates even more tightly with X-ray (`ρ = +0.431, p=0.0018`) and Protenix-MSA (`ρ = +0.439, p=0.0014`), and `hydrophobic_mhc` reaches `ρ = +0.596 (p=5.0e-6)` vs. Protenix-MSA. On `AID` (`n=50`), `target_iptm` correlates most strongly with Boltz-2 MD (`ρ = +0.465, p=6.7e-4, r = +0.521`), and `ΔiPAE` shows significant agreement with X-ray (`ρ = +0.290, p=0.041`) and borderline with MD (`ρ = +0.277, p=0.051, r = +0.360`).
- **Submitted `Rank` enrichment (negative `ρ` = better at top ranks):** Because Top-50 finalists are already a narrow, pre-selected slice (`xray_iptm` median `0.946`), global `mol1_target_iptm` is flat vs. `Rank` (`ALL ρ = -0.035, p=0.731`). However, **`AID` top ranks are significantly enriched for central/C-terminal TCR footprints in Mol-1** (`tcr_com_x_A` vs. Rank **`ρ = -0.369, p=0.0084`**) and trend favorably on `mol1_pass_075` (`ρ = -0.261, p=0.067`) and `mol1_geom6` (`ρ = -0.230, p=0.108`), while `YLS` trends favorably on `mol1_delta_iptm` (`ρ = -0.256, p=0.073`) and `mol1_delta_ipae` (`ρ = -0.240, p=0.093`).

**4-Engine T0 Pass-Count Distribution (`n = 100`, using `mol1_pass_any`):** `4 / 4` engines = **14** (`5 YLS, 9 AID`), `3 / 4` engines = **39** (`13 YLS, 26 AID`), `2 / 4` engines = **42** (`27 YLS, 15 AID`), `1 / 4` engines = **5** (`5 YLS, 0 AID`), `0 / 4` = **0**.

---

## 7. Submitted Top-10 Four-Engine Audit Tables

Format per engine: `ipTM / iPAE / ΔiPAE` (plus `ΔipTM` for Mol-1).

### 7.1 `YLSGLNYLV` Ranks 1–10 (`pross-tfold_1_1` .. `1_10`)

| Rank | `candidate_id` (Basin) | Boltz-2 X-ray | Boltz-2 MD | Protenix-MSA | Mol-1 (`N_cycle=20`) | Mol-1 `geom6` / Failed | Status |
|---:|---|---|---|---|---|---|---|
| **1** | `YLS_MD0_5HHM_0019` (`MD0`) | 0.948 / 1.83 / +0.06 | 0.857 / 4.13 / +0.79 | 0.932 / 2.03 / +6.35 | 0.745 / 13.82 / +1.69 / +0.023 | PASS | **`QUAD-0.70`** |
| 2 | `YLS_MD0_5HHM_0032` (`MD0`) | 0.943 / 2.22 / +0.88 | 0.867 / 3.94 / +1.41 | 0.821 / 6.92 / +6.80 | 0.781 / 11.92 / +5.11 / +0.062 | FAIL (`crossing=88.4°`) | `3E-T0` (borderline +3.4° cross, +Δ) |
| 3 | `YLS_MD0_7N6E_0037` (`MD0`) | 0.962 / 1.38 / +0.54 | 0.864 / 3.99 / +0.23 | 0.736 / 11.59 / +1.35 | 0.659 / 20.70 / +6.41 / +0.043 | FAIL (`crossing=86.1°`) | `3E-T0` (borderline +1.1° cross, +Δ) |
| 4 | `YLS_MD0_5ISZ_0013` (`MD0`) | 0.941 / 1.92 / +0.22 | 0.855 / 3.45 / +0.41 | 0.808 / 6.77 / +0.69 | 0.671 / 23.64 / -5.70 / -0.041 | FAIL (`incident=122.2°`) | **Flagged** (inverted tilt & -Δ) |
| **5** | `YLS_S1_8GOM_0020` (`S1`) | 0.953 / 1.75 / +0.09 | 0.827 / 6.00 / +1.66 | 0.791 / 8.55 / +0.86 | 0.739 / 13.82 / +2.87 / +0.046 | PASS | **`QUAD-0.70`** |
| 6 | `YLS_MD0_5ISZ_0017` (`MD0`) | 0.931 / 2.36 / +0.10 | 0.858 / 3.97 / +0.60 | 0.763 / 9.46 / +1.28 | 0.647 / 25.33 / -2.19 / -0.012 | PASS | `3E-T0` (`T1_geom_only`) |
| **7** | `YLS_MD0_1BD2_0018` (`MD0`) | 0.932 / 2.32 / +0.02 | 0.867 / 3.66 / +0.31 | 0.861 / 4.09 / +2.17 | 0.746 / 13.30 / +1.03 / +0.009 | PASS | **`QUAD-0.70`** |
| **8** | `YLS_MD0_5ISZ_0031` (`MD0`) | 0.936 / 2.11 / +0.09 | 0.852 / 3.90 / +0.56 | 0.787 / 8.04 / +0.71 | 0.697 / 18.10 / +2.96 / +0.018 | PASS | **`QUAD-any`** |
| **9** | `YLS_S1_20XF_0009` (`S1`) | 0.969 / 1.39 / +0.13 | 0.880 / 3.03 / +0.19 | 0.954 / 1.83 / +0.68 | 0.754 / 12.18 / +0.35 / +0.005 | PASS | **`QUAD-0.75`** |
| 10 | `YLS_S1_9WC2_0023` (`S1`) | 0.948 / 1.81 / +0.24 | 0.847 / 4.65 / +0.63 | 0.863 / 4.83 / -0.17 | 0.753 / 12.49 / -7.93 / -0.135 | PASS | `T1_geom_only` (`TRAJ33` W-anchor) |

### 7.2 `AIDAALTFV` Ranks 1–10 (`pross-tfold_2_1` .. `2_10`)

| Rank | `candidate_id` (Basin) | Boltz-2 X-ray | Boltz-2 MD | Protenix-MSA | Mol-1 (`N_cycle=20`) | Mol-1 `geom6` / Failed | Status |
|---:|---|---|---|---|---|---|---|
| 1 | `AID_M0_2PYE_0035` (`M0`) | 0.958 / 1.64 / +0.31 | 0.833 / 5.53 / +2.75 | 0.795 / 8.15 / +7.10 | 0.656 / 24.56 / +0.79 / +0.026 | FAIL (`inc, pf, comX=-39, comZ=-28`) | **Flagged** (detached TCR) |
| 2 | `AID_M0_4MNQ_0008` (`M0`) | 0.957 / 1.62 / +1.76 | 0.856 / 4.78 / +1.25 | 0.889 / 4.10 / +2.81 | 0.683 / 19.75 / -13.00 / -0.161 | PASS | `3E-T0` (strong -Δ reversal) |
| **3** | `AID_M4_5TEZ_0001` (`M4`) | 0.929 / 2.51 / +8.66 | 0.846 / 4.42 / +1.23 | 0.908 / 3.37 / +1.16 | 0.738 / 14.02 / +1.44 / +0.015 | PASS | **`QUAD-0.70`** |
| 4 | `AID_M0_8GOM_0000` (`M0`) | 0.959 / 1.58 / +1.88 | 0.833 / 6.84 / +4.39 | 0.781 / 8.02 / +0.06 | 0.672 / 17.70 / +7.17 / +0.051 | FAIL (`pol=F, cr=-6.7°, inc=45.7°`) | **Flagged** (inverted polarity) |
| **5** | `AID_M0_4MNQ_0036` (`M0`) | 0.948 / 2.18 / +0.58 | 0.900 / 2.60 / +2.39 | 0.858 / 4.93 / +3.95 | **0.885 / 3.72 / +0.33 / +0.004** | PASS | **`QUAD-0.75`** |
| **6** | `AID_M4_4MNQ_0013` (`M4`) | 0.963 / 1.58 / +0.86 | 0.848 / 4.79 / +1.84 | 0.905 / 3.45 / +1.78 | **0.883 / 4.73 / +6.69 / +0.105** | PASS | **`SEXTUPLE-0.75`** |
| 7 | `AID_M0_7PBC_0032` (`M0`) | 0.932 / 3.05 / +0.01 | 0.846 / 5.04 / +2.35 | 0.875 / 4.82 / +2.48 | 0.658 / 21.48 / -0.49 / -0.003 | PASS | `3E-T0` (`T1_geom_only`) |
| **8** | `AID_M0_7PBC_0027` (`M0`) | 0.949 / 2.05 / +0.48 | 0.847 / 4.90 / +0.32 | 0.846 / 5.76 / +3.59 | 0.706 / 17.39 / +1.09 / +0.018 | PASS | **`SEXTUPLE-0.70`** |
| 9 | `AID_M0_5TEZ_0037` (`M0`) | 0.906 / 3.53 / +2.51 | 0.877 / 3.52 / +3.99 | 0.828 / 5.95 / +1.17 | 0.638 / 22.75 / -3.47 / -0.027 | FAIL (`crossing=86.1°`) | `3E-T0` (borderline +1.1° cross, -Δ) |
| 10 | `AID_M0_5TEZ_0018` (`M0`) | 0.954 / 1.84 / +1.59 | 0.794 / 8.43 / +0.93 | 0.851 / 5.06 / +2.17 | 0.698 / 18.37 / -0.13 / -0.005 | PASS | `3E-T0` (`T1_geom_only`) |

*(Full candidate IDs carry the `YLS_YLS_` or `AID_AID_` prefix; full un-abbreviated IDs are stored in `top50_four_engine_master.csv`.)*

---

## 8. Quadruple-Engine & Sextuple-Validated Consensus Champions (`n = 14`)

Every design below passes **all 4 independent co-folding engines** (`boltz2_xray T0 ∧ boltz2_md T0 ∧ protenix_msa T0 ∧ mol1_geom6 ∧ mol1 ΔiPAE>0 ∧ mol1 ΔipTM>0`). Four `AIDAALTFV` designs additionally pass unrelated self-decoy specificity (`3REW` & `7ZUC`) and 7-conformer template forcing (**SEXTUPLE-validated**):

| Target / Rank (`Sample_id`) | `Vα/Jα` `CDR3α` \| `Vβ/Jβ` `CDR3β` | Mol-1 `ipTM` / `iPAE` / `ΔiPAE` / `ΔipTM` | `p4–p8` / `hMHC` / `IF_conf` | `Δdecoy` / `tmpl Δ` | Tier |
|---|---|---|---|---:|---|
| **`AID #6`** (`pross-tfold_2_6`) | `TRAV22/TRAJ40` `CGVESGLEAPFGYTF` \| `TRBV6-5/TRBJ1-1` `CSSSEGSGKLEF` | **0.883 / 4.73 / +6.69 / +0.1055** | 96 / 11 / `AID_M2` | +1.03 / +0.25 | **`SEXTUPLE-0.75`** |
| **`AID #12`** (`pross-tfold_2_12`) | `TRAV12-3/TRAJ12` `CAASYLQEDGSYKNKF` \| `TRBV27/TRBJ2-3` `CASSEEGGKSEGEF` | **0.812 / 8.14 / +7.06 / +0.0954** | 78 / 4 / `AID_M4` | +0.13 / +0.38 | **`SEXTUPLE-0.75`** |
| **`AID #14`** (`pross-tfold_2_14`) | `TRAV22/TRAJ40` `CGVTSAREPPLGYTF` \| `TRBV6-5/TRBJ1-1` `CSSSAGGGKLLF` | **0.891 / 3.83 / +6.76 / +0.1081** | 103 / 13 / `AID_M2` | +0.07 / +0.45 | **`SEXTUPLE-0.75`** |
| **`AID #8`** (`pross-tfold_2_8`) | `TRAV12-2/TRAJ5` `CAVVGSGDQYLRF` \| `TRBV6-2/TRBJ2-3` `CASARDQEPAF` | 0.706 / 17.39 / +1.09 / +0.0181 | 70 / 1 / `AID_M3` | +0.50 / +0.02 | **`SEXTUPLE-0.70`** |
| **`AID #5`** (`pross-tfold_2_5`) | `TRAV22/TRAJ40` `CAVESATEPPRGYTF` \| `TRBV6-5/TRBJ1-1` `CATSAGGGKMFF` | **0.885 / 3.72 / +0.33 / +0.0035** | 95 / 17 / `AID_M2` | +0.18 / -0.17 | **`QUAD-0.75`** |
| **`AID #16`** (`pross-tfold_2_16`) | `TRAV12-3/TRAJ12` `CSAKYLTEDGSYEPVF` \| `TRBV27/TRBJ2-3` `CASSEEGGKSRGEF` | **0.806 / 8.39 / +3.63 / +0.0409** | 73 / 3 / `AID_M4` | -0.06 / NA\* | **`QUAD-0.75`** |
| **`AID #20`** (`pross-tfold_2_20`) | `TRAV22/TRAJ40` `CGVESALSPPLGYTF` \| `TRBV6-5/TRBJ1-1` `CSSAAGGGRLEF` | **0.788 / 9.60 / +2.77 / +0.0204** | 94 / 14 / `AID_M2` | -0.71 / +0.11 | **`QUAD-0.75`** |
| **`YLS #9`** (`pross-tfold_1_9`) | `TRAV17/TRAJ27` `CGHDGGGKYTF` \| `TRBV12-4/TRBJ2-2` `CASRTGGGAVDF` | **0.754 / 12.18 / +0.35 / +0.0052** | 59 / 2 / `YLS_MD0` | +0.09 / NA\* | **`QUAD-0.75`** |
| `AID #3` (`pross-tfold_2_3`) | `TRAV13-1/TRAJ54` `CAASTVVNGRQRLQF` \| `TRBV27/TRBJ1-1` `CASSAQGGNTEYEF` | 0.739 / 14.02 / +1.44 / +0.0151 | 115 / 2 / `AID_M0` | -0.87 / +1.41 | `QUAD-0.70` |
| `YLS #1` (`pross-tfold_1_1`) | `TRAV27/TRAJ42` `CSGTGQDGRNVF` \| `TRBV19/TRBJ2-7` `CASAPGPSGPPTF` | 0.745 / 13.82 / +1.69 / +0.0228 | 52 / 5 / `YLS_S1` | +0.79 / -0.20 | `QUAD-0.70` |
| `YLS #5` (`pross-tfold_1_5`) | `TRAV38-2/DV8/TRAJ28` `CAMTGGQPYTF` \| `TRBV12-3/TRBJ2-3` `CASSTGASNKDDLSF` | 0.739 / 13.82 / +2.87 / +0.0458 | 110 / 1 / `YLS_MD0` | +0.07 / -0.50 | `QUAD-0.70` |
| `YLS #7` (`pross-tfold_1_7`) | `TRAV29/DV5/TRAJ54` `CAATEGQTRYTF` \| `TRBV6-5/TRBJ2-7` `CGSSDPRRGERDPEF` | 0.746 / 13.30 / +1.03 / +0.0091 | 79 / 12 / `YLS_MD0` | -0.33 / NA\* | `QUAD-0.70` |
| `AID #18` (`pross-tfold_2_18`) | `TRAV12-2/TRAJ5` `CAVVGDGDLYNRF` \| `TRBV6-2/TRBJ2-3` `CASSQMDVPEF` | 0.692 / 17.68 / +0.50 / +0.0042 | 65 / 7 / `AID_M2` | +0.83 / NA\* | `QUAD-any` |
| `YLS #8` (`pross-tfold_1_8`) | `TRAV24/TRAJ27` `CSYWGDDGRPTF` \| `TRBV19/TRBJ2-7` `CSSSPGGQGSRTF` | 0.697 / 18.10 / +2.96 / +0.0179 | 77 / 5 / `YLS_S1` | -0.51 / -0.62 | `QUAD-any` |

*\*`YLS #7` (`old_Rank=30`), `YLS #9` (`old_Rank=33`), `AID #16` (`old_Rank=50`), and `AID #18` (`old_Rank=26`) rose into Ranks 1–20 after Stage 3B Protenix-MSA reranking and were therefore not in the earlier Stage 3B Top-30 template matrix. Notably, `AID #12` (`6VQO_0006`, `R65=23, hMHC=4, hbonds=5`) and `AID #14` (`4MNQ_0016`, `R65=19, hMHC=13, hbonds=7`) represent two distinct germline scaffold families (`TRAV12-3/TRBV27` vs. `TRAV22/TRBV6-5`) with standout combined signaling and de-risking proxies (`AID #6` `4MNQ_0013` has higher `R65=67` contacts despite lower `hMHC=11` and strong `Δdecoy=+1.03`).*

---

## 9. Retrospective Rank Sensitivity (Non-Destructive Audit Preview)

To quantify how integrating Mol-1 would reorder Ranks 1–50 without altering `submissions/pross-tfold.csv`, we evaluated a transparent additive `mol1_bonus` mirroring `protenix_bonus` in `cofold_screen.py` (centered at Mol-1's `0.70` median `ipTM`: `3.0*(ipTM-0.70) + 0.45*clamp(ΔiPAE,-4,6) + 12.0*clamp(ΔipTM,-0.08,0.10) + tier_bonus`, where `tier_bonus = +2.5` `QUAD-any`, `+1.5` `mol1_pass_any`, and `-3.0` soft or `-12.0` strict on `geom6` failure). Full output: `experiments/tcr_design/20261223-mol1-verification/analysis/mol1_rerank_preview.csv`.

| Epitope | Variant | Mean `|ΔRank|` | Median `|ΔRank|` | Max `|ΔRank|` | Top-10 Retained | Top-10 Turnover | Rank Spearman `ρ` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`YLS`** (`n=50`) | Soft (`-3.0`) | 5.48 | 4.0 | 21 | **8 / 10** | 2 | **0.8582** |
| **`YLS`** (`n=50`) | Strict (`-12.0`) | 7.84 | 5.0 | 29 | 6 / 10 | 4 | 0.7497 |
| **`AID`** (`n=50`) | Soft (`-3.0`) | 7.60 | 5.5 | 24 | **5 / 10** | 5 | **0.7516** |
| **`AID`** (`n=50`) | Strict (`-12.0`) | 10.08 | 9.0 | 32 | 4 / 10 | 6 | 0.5978 |

- **Strongest promotions into Top-10 (soft):**
  - **`AID`:** **`#12 → #2`** (`6VQO_0006`, `SEXTUPLE-0.75`), **`#14 → #3`** (`4MNQ_0016`, `SEXTUPLE-0.75`), **`#16 → #7`** (`6VQO_0029`, `QUAD-0.75`), **`#20 → #8`** (`4MNQ_0003`, `QUAD-0.75`), **`#18 → #10`** (`7PDW_0033`, `QUAD-any`). Notable Ranks 26–50 risers: `AID #35 → #11` (`4MNQ_0005`, `T0_strict_075`, `ipTM=0.864, ΔiPAE=+6.60`), `AID #40 → #17` (`7N1E_0017`, `ipTM=0.748, ΔiPAE=+12.80`), `AID #41 → #19` (`6VRM_0013`, `ΔiPAE=+8.68`).
  - **`YLS`:** **`#17 → #8`** (`5NMG_0023`, `T0_070`, `ipTM=0.742, ΔiPAE=+3.53`), **`#30 → #9`** (`20XF_0018`, `T0_strict_075`, `ipTM=0.791, ΔiPAE=+2.95`), plus `#37 → #19` (`2VLJ_0017`, `T0_strict_075`, `ipTM=0.759, ΔiPAE=+2.85`).
- **Top-10 demotions (soft):**
  - **`YLS`:** `#4` (`5ISZ_0013` → `#22`, `incident` fail & `ΔiPAE=-5.70`) and `#10` (`9WC2_0023` → `#21`, `ΔiPAE=-7.93`).
  - **`AID`:** `#1` (`2PYE_0035` → `#14`, detached TCR), `#2` (`4MNQ_0008` → `#16`, `ΔiPAE=-13.00`), `#7` (`7PBC_0032` → `#12`, `ΔiPAE=-0.49`), `#9` (`5TEZ_0037` → `#33`, `crossing=86.1°`, `ΔiPAE=-3.47`), `#10` (`5TEZ_0018` → `#13`, `ΔiPAE=-0.13`).

**Decision & Submission Policy:** `submissions/pross-tfold.csv` remains **100% untouched** (`VALID`, `0` errors, `0` warnings). This analysis provides a clean, non-destructive tiering & wet-lab nomination lens highlighting **`AID #6, #12, #14, #8, #5, #16, #20`** and **`YLS #1, #5, #7, #8, #9`** (plus borderline-crossing `YLS #2, #3` and `T0_strict_075` risers `YLS #30`, `AID #35`) as top experimental-prioritization candidates.

---

## 10. Operational, Spend & Reproducibility Summary

| Phase | Hardware (Strictly RunPod Community) | Jobs | Balance Before → After | Spend ($) | Notes |
|---|---|---:|---|---:|---|
| Step 4 Pilot | `1 × NVIDIA RTX 6000 Ada` (48 GB, `$0.74/hr`) | 2 | `$18.2775 → $17.8244` | **`$0.4531`** | Verified `opt-core`, `cuequivariance`, Fast LayerNorm `sm89`, `22.4 GiB` peak VRAM |
| Step 5 Scope D Wave | `3 × 48 GB` (`1 × L40` `$0.69/hr`, `2 × RTX 6000 Ada` `$0.74/hr`) | **200** | `$17.8244 → $12.4197` (`$17.8030` wave-start) | **`$5.4047`** (`$5.3833` window) | `0` OOM, `0` retries, `0` errors; peak `38,979 MiB` reserved; `pods: []` verified |
| **Total Mol-1** | Community Cloud 48 GB | **202** | **`$18.2775 → $12.4197`** | **`$5.86`** | Remaining balance **`$12.42`**, **`pods: []`** |

- **Per-pod forward speed (median, `N_cycle=20, N_sample=5, chunk_size=25`):** `p0` (`L40`): `128.68 s`; `p1` (`RTX 6000 Ada`): `118.63 s`; `p2` (`RTX 6000 Ada`): `102.85 s`.
- **Reproducible outputs & commands:**
  - Script: `scripts/analyze_mol1_verification.py` (pure Python stdlib)
  - Merged table: `experiments/tcr_design/20261223-mol1-verification/analysis/top50_four_engine_master.csv` (`100` rows)
  - Machine summary: `experiments/tcr_design/20261223-mol1-verification/analysis/four_engine_summary.json`
  - Rerank preview: `experiments/tcr_design/20261223-mol1-verification/analysis/mol1_rerank_preview.csv` (`100` rows)
  - Re-run: `python3 scripts/analyze_mol1_verification.py && ruff check scripts/analyze_mol1_verification.py`
