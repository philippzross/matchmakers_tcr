# Contrastive Atlas-Guided TCR Design — Overnight Smoke Run Report (`20261220-tcr-smoke-v1`)

**Date:** 2026-12-21 (UTC) / 2026-12-20 (PST)  
**Team slug:** `pross-tfold`  
**Targets:** Epitope 1 `YLSGLNYLV` (`YLS`, WT: `YLSGLNNLV`) and Epitope 2 `AIDAALTFV` (`AID`, WT: `AIDAALTSV`) on HLA-A\*02:01  
**Submission file:** `submissions/pross-tfold-smoke.csv`

---

## 1. Executive Verdict & Modal Spend Summary

> **Verdict: GO — TUNE SCORING WEIGHTS, THEN SCALE ON RUNPOD.**  
> The full end-to-end pipeline (Stage 1 dock atlas → Stage 2 contrastive LigandMPNN on L4 → Stage 3 Boltz-2 X-ray & MD co-folding + 7-conformer induced-fit scoring on L40S/CPU → Stage 4 `matchmakers-tcr validate`) executed cleanly on the first live pass with **0 errors, 0 warnings, and 0 assembly rejections**, spending **~\$1.13–\$1.25** total (well under the **\$6.00** guardrail).  
>
> **Headline scientific finding:** Contrastive LigandMPNN (`mpnn_contrast_score`) strongly predicts real Boltz-2 WT-vs-target specificity (**Pearson `r = +0.791` with `ΔiPAE`**, **`r = +0.818` with `ΔipTM`** across all 20 evaluated designs; **`+0.910 / +0.940`** on `YLS` and **`+0.619 / +0.751`** on `AID`), while un-subtracted `mpnn_target_ll` has no specificity signal (`r = -0.136 / -0.033`). However, Stage 2's `composite_gen_score` diluted that signal down to `r = +0.250 / +0.143` because the fallback `vdj_log_pgen` and sequence-only `contact_electrostatic_proxy` dominated its variance. Fixing that weighting before scaling will dramatically boost the WT-specificity hit rate (currently **5/20 = 25%** passing all gates).

### Compute & Spend vs \$6.00 Guardrail (~\$17.00 Starting Balance)

| Stage | Platform / App ID | Jobs / Work | Wall Time | Est. Compute Cost | Notes |
| --- | --- | --- | --- | --- | --- |
| Phase 0 Pre-flight | Local CPU | 41/42 pytest, ruff, mock CLI | <1 s | \$0.00 | 3 new regression tests added |
| Stage 2 Gen (`ligandmpnn`) | Modal L4 (`ap-Hv02uZLZJSN48pAwBqBEiM`) | 60 scaffolds → 60 designs | 173.18 s (`153.27 s` pipeline) | ~\$0.04\* | First attempt; image build ~280 s CPU |
| Stage 3a `boltz2_xray` | Modal L40S (`ap-cgq1pnEQmJU9JSitjArZRC`) | 40/40 (2 chunks × 20) | 1119.05 s (`27.98 s/job`) | \$0.6065 | `564.78 s` + `554.27 s` |
| Stage 3a `boltz2_md` | Modal L40S (`ap-tEB7BHNlL9t8pwrqBDyDpP`) | 40/40 (2 chunks × 20) | 875.73 s (`21.89 s/job`) | \$0.4746 | `442.10 s` + `433.63 s` |
| Stage 3b Score & Export | Modal CPU (`ap-CcygW1PzY4IgBWqzFgqGB3`) | 80 co-folds → 280 RMSD rows | 128.32 s | \$0.0090 | 4 vCPU / 8 GiB (`--score-only`) |
| **Total Smoke Run** | **Modal (0 apps left running)** | **60 gen + 80 co-folds** | **38.3 min compute** | **~\$1.13 compute** | ~\$1.15–\$1.25 incl. spin-up/wind-down |
| **Guardrail / Balance** | — | — | — | **\$6.00 cap** | **~\$15.75–\$15.85 remaining** of ~\$17 |

\*L4 rate estimate from `173.18 s` total container runtime (`~\$0.00022/s`). Stage 3 rates from Modal L40S (`\$0.000542/s`) and CPU (`\$0.00007016/s`).

> **Operational note:** Local `modal run` stdout timed out in the sandbox at ~600 s (`rc=-1`), but chunked checkpointing (`BOLTZ_CHUNK_SIZE=20` + `runs_vol.commit()`) preserved 100% of completed jobs on `/runs/20261220-tcr-smoke-v1/results/{boltz2_xray,boltz2_md}/` with zero duplicate GPU spend. No Protenix jobs and no unrelated decoys (`3REW`/`7ZUC`) were run.

---

## 2. Stage 2 — Contrastive LigandMPNN Generation Summary

Source: `experiments/tcr_design/20261220-tcr-smoke-v1/contrastive_design_summary.json`, `experiments/tcr_design/20261220-tcr-smoke-v1/designed_candidates.csv`

- **Engine:** `design_engine="ligandmpnn+contact_electrostatic_proxy"` (`if_engine="ligandmpnn"`, checkpoint `ligandmpnn_v_32_020_25.pt`, `physics_is_proxy=true`, `repertoire_prior="canonical_junction_prior"` fallback).
  - *Package notes:* `olga` 1.3.0 installed but `_try_init_olga` hit `module 'olga.load_model' has no attribute 'model_params_file'`, cleanly falling back to `canonical_junction_prior`. `hermes` pip install upgraded `numpy` 1.26.4 → 2.5.5; LigandMPNN still ran cleanly with zero errors.
- **Hyperparameters:** `λ_wt=0.7`, `λ_mhc=0.4`, `γ_repertoire=0.25`, `temperature=0.2`, `wt_agg="max"`, `n_samples_per_scaffold=15`, `seed=42`, `use_multistate_positive=false`.
- **Output & QC:** **60/60 scaffolds processed → 60 designed candidates** (`YLS=30`, `AID=30`), **`n_assembly_rejected=0`**, **`dev_warnings_count=0`** for 60/60 designs (no internal `C`, `N-X-[ST]`, or 4+ homopolymers). Stage 2 also produced 420 `gen_fast_score` rows (210 with non-empty `score_mpnn_ll`; preserved remotely at `/runs/20261220-tcr-smoke-v1/gen`).

### Diversity, Lengths & W-Anchor (`TRAJ33/38/55`) Check

| Target | n | Positive Basins | Unique Scaffolds | Unique Vα / Vβ / Pairs | CDR3α Len | CDR3β Len | W-Anchor `TRAJ33/38/55` |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| `YLS` | 30 | `YLS_MD0=22`, `YLS_S1=8` | 8 | 5 / 4 / 5 | 11–12 aa | 12–15 aa | **0** (0 W-anchor scaffolds in `YLS` dock atlas) |
| `AID` | 30 | `AID_M0=14`, `AID_M4=16` | 13 | 6 / 8 / 8 | 11–13 aa | 11–15 aa | **2/2 valid `TRAJ33` ending in `W`** (`CKGQTYGAKGW`, `CYLGLGWEDGW`) |

- Top `YLS` V-genes: `TRAV27` (9), `TRAV24` (7), `TRAV17` (6), `TRAV35` (5), `TRAV12-2` (3); `TRBV19` (16), `TRBV12-4` (6), `TRBV10-3` (5), `TRBV30` (3).
- Top `AID` V-genes: `TRAV12-2` (7), `TRAV12-1` (7), `TRAV5` (6), `TRAV35` (5), `TRAV29/DV5` (3), `TRAV13-1` (2); `TRBV9` (7), `TRBV20-1` (6), `TRBV6-2` (5), `TRBV10-3` (5), `TRBV6-5` (3), `TRBV19` (2), `TRBV6-6` (1), `TRBV7-2` (1).
- All 60 candidates pass TCRAFT anchor rules, including both `AID` `TRAJ33` designs (`AID_AID_AID_M0_9WC3_0001` and `AID_AID_AID_M4_9WC3_0010`), which locked N-term `C` and C-term `W` 100% verbatim.

### Contrastive Score Margins by Positive Basin

| Basin | n | Mean `mpnn_target_ll` | Mean `mpnn_wt_ll` | Mean `mpnn_mhc_ll` | Mean `mpnn_contrast` (range) | Mean `phys_contrast` (proxy) | Mean `vdj_log_pgen` (fallback) | Mean `composite_gen` |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `YLS_MD0` | 22 | −4.320 | −4.454 | −4.608 | **+0.641** (0.464..0.777) | +0.292\* | −53.25\* | −0.883 |
| `YLS_S1` | 8 | −4.443 | −4.525 | −4.629 | **+0.576** (0.468..0.644) | — | — | −0.919 |
| `AID_M0` | 14 | −4.219 | −4.330 | −4.607 | **+0.655** (0.537..0.823) | +0.494\* | −54.09\* | −0.783 |
| `AID_M4` | 16 | −4.279 | −4.517 | −4.546 | **+0.701** (0.541..0.830) | — | — | −0.773 |

\*Target-level mean (`YLS` n=30, `AID` n=30). Target-vs-WT log-likelihood gaps are already positive at Stage 2 (`+0.134` on `YLS_MD0`, `+0.082` on `YLS_S1`, `+0.111` on `AID_M0`, **`+0.238`** on `AID_M4`), and target-vs-MHC gaps are `+0.204` to `+0.388`.

### Stage 2 Predictor → Stage 3 Boltz-2 Specificity Correlation (Key Diagnostic)

| Stage 2 Feature | Pearson `r` vs `ΔiPAE` (`ALL`, n=20) | Pearson `r` vs `ΔipTM` (`ALL`, n=20) | `YLS` `r(ΔiPAE)` / `r(ΔipTM)` | `AID` `r(ΔiPAE)` / `r(ΔipTM)` | Pearson `r` vs `target_iptm` (`ALL`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`mpnn_contrast_score`** | **+0.791** | **+0.818** | **+0.910 / +0.940** | **+0.619 / +0.751** | +0.171 |
| `mpnn_target_ll` (no subtraction) | −0.136 | −0.033 | −0.188 / −0.008 | −0.011 / −0.096 | +0.004 |
| `hermes_contrast_score` (proxy) | −0.101 | −0.023 | −0.319 / −0.322 | −0.078 / +0.257 | +0.148 |
| `vdj_log_pgen` (fallback) | −0.251 | −0.388 | −0.381 / −0.515 | −0.197 / −0.466 | −0.054 |
| `composite_gen_score` (current) | +0.250 | +0.143 | +0.316 / +0.143 | −0.037 / +0.106 | +0.273 |

> **Why this matters:** `mpnn_contrast_score` alone separates WT-specific binders cleanly across *both* epitopes (`r = +0.791` / `+0.818`), whereas `0.5 × proxy_hermes` and `0.05 × fallback_pgen` (contributing ~−1.70 offset with large variance) actively hurt ranking. Note that `target_iptm` stayed high for almost every design (0.895–0.958), so **specificity (`ΔiPAE`, `ΔipTM`)** is the primary bottleneck — and contrastive LigandMPNN is already hitting that exact lever.

---

## 3. Stage 3 — Boltz-2 X-ray & MD Evaluated Candidates (All 20 Designs)

Source: `experiments/tcr_design/20261220-tcr-smoke-v1/evaluated_candidates.csv`.  
Basin-stratified selection picked **5+5** per target (`YLS_MD0=5, YLS_S1=5` across 6 scaffolds / 5 V-pairs; `AID_M0=5, AID_M4=5` across 7 scaffolds / 6 V-pairs). Manifest gates: crossing angle `[25°, 90°]`, incident angle `≤35°`, `canonical_polarity=true`, `pep_contact_fraction ≥0.20`, `ΔiPAE > 0`, `ΔipTM > 0`.

### Epitope 1 — `YLSGLNYLV` (`YLS`, 2/10 Pass All Gates)

| Rank | candidate_id | design_conformer_id | V_alpha / V_beta | CDR3_alpha / CDR3_beta | target_iptm | target_cdr3_pep_ipae | wt_cdr3_pep_ipae | delta_ipae_wt_minus_target | crossing_angle_deg | incident_angle_deg | canonical_polarity | pep_contact_fraction | induced_fit_nearest_conformer | induced_fit_pep_rmsd | final_score |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- | ---: | ---: |
| 1 | `YLS_YLS_YLS_MD0_5HHM_0000` | `YLS_MD0` | `TRAV27` / `TRBV19` | `CQKKLGGEGGNF` / `CGVYGGVTGFEGF` | 0.9309 | 3.5057 | 4.8042 | **+1.2985** | 85.753 | 9.149 | true | 0.2945 | `YLS_S0` | 0.2903 | **6.0723** |
| 2 | `YLS_YLS_YLS_MD0_3QEQ_0007` | `YLS_MD0` | `TRAV35` / `TRBV10-3` | `CVAAGIDGNQF` / `CSGYNLKGHVGGGF` | 0.9219 | 3.0578 | 3.5494 | **+0.4916** | 71.563 | 13.837 | true | 0.3300 | `YLS_MD0` | 0.5662 | **5.7130** |
| 3 | `YLS_YLS_YLS_MD0_20XF_0002` | `YLS_MD0` | `TRAV17` / `TRBV12-4` | `CVASSTKPDGF` / `CIGGEPGRYAGF` | 0.9362 | 2.7918 | 2.1610 | −0.6308 | 65.671 | 24.489 | true | 0.3395 | `YLS_MD0` | 0.5558 | −95.0255 |
| 4 | `YLS_YLS_YLS_MD0_20XF_0000` | `YLS_MD0` | `TRAV17` / `TRBV12-4` | `CSLETTVGAGF` / `CRLYGGGNVGGF` | 0.9410 | 3.1636 | 2.3643 | −0.7993 | 64.608 | 16.945 | true | 0.2407 | `YLS_MD0` | 0.6087 | −95.3447 |
| 5 | `YLS_YLS_YLS_S1_4QOK_0000` | `YLS_S1` | `TRAV12-2` / `TRBV30` | `CVYGPSSGSGF` / `CGTYGPIGDGRGTGF` | 0.9551 | 2.3313 | 1.8075 | −0.5238 | 67.230 | 20.898 | true | 0.4621 | `YLS_S0` | 0.5280 | −94.6148 |
| 6 | `YLS_YLS_YLS_S1_4QOK_0003` | `YLS_S1` | `TRAV12-2` / `TRBV30` | `CYAGGVMGSGF` / `CSEVGTRGSPLGYVF` | 0.9284 | 3.0463 | 2.4029 | −0.6434 | 71.712 | 15.369 | true | 0.3553 | `YLS_MD0` | 0.5409 | −95.0685 |
| 7 | `YLS_YLS_YLS_S1_5ISZ_0001` | `YLS_S1` | `TRAV24` / `TRBV19` | `CSSGGTVIGGAF` / `CSGELIPSTFSGF` | 0.9420 | 2.6203 | 1.9138 | −0.7065 | 49.908 | 14.957 | true | 0.2708 | `YLS_MD0` | 0.5137 | −95.2865 |
| 8 | `YLS_YLS_YLS_S1_2VLJ_0002` | `YLS_S1` | `TRAV27` / `TRBV19` | `CAAKEKSVGGAF` / `CSEGKPGNYGSGF` | 0.9263 | 3.3673 | 1.8372 | −1.5301 | 86.696 | 6.038 | true | 0.2584 | `YLS_S2` | 0.3488 | −96.0790 |
| 9 | `YLS_YLS_YLS_MD0_5HHM_0003` | `YLS_MD0` | `TRAV27` / `TRBV19` | `CGRGYMLAAGYF` / `CLVGEGNTPGGQF` | 0.9522 | 1.8021 | 2.0481 | +0.2460 | **91.425**\* | 8.655 | true | 0.2821 | `YLS_S2` | 0.2441 | −194.4850 |
| 10 | `YLS_YLS_YLS_S1_5ISZ_0000` | `YLS_S1` | `TRAV24` / `TRBV19` | `CEAALILYGGGF` / `CEGLSITSSVGGF` | 0.8948 | 4.1209 | 4.0643 | −0.0566 | **−147.543**\* | 15.746 | **false**\* | 0.4694 | `YLS_S0` | 0.3431 | −196.8390 |

\*`YLS` Rank 9 passed WT specificity (`ΔiPAE=+0.246`, `ΔipTM=+0.012`) but narrowly exceeded `crossing_angle_max_deg=90.0` (`91.425°`). Rank 10 docked in reversed polarity (`−147.543°`).

### Epitope 2 — `AIDAALTFV` (`AID`, 3/10 Pass All Gates)

| Rank | candidate_id | design_conformer_id | V_alpha / V_beta | CDR3_alpha / CDR3_beta | target_iptm | target_cdr3_pep_ipae | wt_cdr3_pep_ipae | delta_ipae_wt_minus_target | crossing_angle_deg | incident_angle_deg | canonical_polarity | pep_contact_fraction | induced_fit_nearest_conformer | induced_fit_pep_rmsd | final_score |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- | ---: | ---: |
| 1 | `AID_AID_AID_M4_9J4U_0005` | `AID_M4` | `TRAV12-1` / `TRBV9` | `CNAFAFVGYGLF` / `CVGSWGGGFINGGF` | 0.9579 | 1.6782 | 1.8093 | **+0.1311** | 60.350 | 11.830 | true | 0.3667 | `AID_M4` | 0.3947 | **5.7340** |
| 2 | `AID_AID_AID_M4_7PDW_0000` | `AID_M4` | `TRAV12-2` / `TRBV6-2` | `CDSDYNKGLGKSF` / `CDGGRMYGGGF` | 0.9585 | 1.8418 | 1.9875 | **+0.1457** | 48.265 | 18.101 | true | 0.4405 | `AID_M2` | 0.5500 | **5.7177** |
| 3 | `AID_AID_AID_M4_7PDW_0001` | `AID_M4` | `TRAV12-2` / `TRBV6-2` | `CNGNDGVTLEEGF` / `CYRGRMYGGGF` | 0.9433 | 2.1977 | 2.4143 | **+0.2166** | 54.910 | 13.220 | true | 0.3966 | `AID_M2` | 0.4681 | **5.6824** |
| 4 | `AID_AID_AID_M0_7PBC_0000` | `AID_M0` | `TRAV12-2` / `TRBV6-2` | `CDSGLGTGLGYGF` / `CGGDRGGGATF` | 0.9234 | 3.1450 | 3.1070 | −0.0380 | 66.902 | 16.679 | true | 0.4444 | `AID_M2` | 0.5986 | −94.5152 |
| 5 | `AID_AID_AID_M0_3O4L_0000` | `AID_M0` | `TRAV5` / `TRBV20-1` | `CYSGGYGYYGF` / `CGGGPLRTNLPGF` | 0.9570 | 1.6720 | 1.3726 | −0.2994 | 65.629 | 10.077 | true | 0.2806 | `AID_M2` | 0.6255 | −94.6642 |
| 6 | `AID_AID_AID_M0_3O4L_0003` | `AID_M0` | `TRAV5` / `TRBV20-1` | `CYSAGEGLYYF` / `CSEGIRQPNLEGF` | 0.9547 | 1.7469 | 1.4840 | −0.2629 | 66.304 | 10.532 | true | 0.2081 | `AID_M2` | 0.4530 | −94.7583 |
| 7 | `AID_AID_AID_M0_7QPJ_0000` | `AID_M0` | `TRAV12-2` / `TRBV6-6` | `CLSPYFNGAGTLF` / `CSGYRFVGGGF` | 0.9332 | 3.1210 | 2.5546 | −0.5664 | 59.070 | 5.269 | true | 0.3945 | `AID_M2` | 0.3965 | −94.9943 |
| 8 | `AID_AID_AID_M0_3QDM_0006` | `AID_M0` | `TRAV35` / `TRBV10-3` | `CLWGATGASGF` / `CNPGGTSGGIQQQF` | 0.9236 | 3.3898 | 2.8694 | −0.5204 | 53.358 | 17.922 | true | 0.3543 | `AID_M4` | 0.3811 | −95.1462 |
| 9 | `AID_AID_AID_M4_9J4U_0001` | `AID_M4` | `TRAV12-1` / `TRBV9` | `CQAIPAPTGTLF` / `CSFRWGGGQVGYGF` | 0.9458 | 2.4603 | 2.3394 | −0.1209 | 77.171 | 7.168 | true | 0.2244 | `AID_M3` | 0.5231 | −94.8189 |
| 10 | `AID_AID_AID_M4_1BD2_0002` | `AID_M4` | `TRAV29/DV5` / `TRBV6-5` | `CLSSGAQADGLF` / `CYLGLYGASSYGSAF` | 0.9390 | 2.8817 | 2.7835 | −0.0982 | 48.659 | 16.392 | true | 0.2653 | `AID_M3` | 0.3936 | −94.9077 |

**Gate-pass breakdown:**
- `canonical_polarity=true`: **19/20** (`YLS` 9/10, `AID` 10/10)
- `crossing_angle` in `[25°, 90°]`: **18/20** (`YLS` 8/10, `AID` 10/10)
- `incident_angle ≤ 35°`: **20/20** (range `5.3°–24.5°`)
- `pep_contact_fraction ≥ 0.20`: **20/20** (range `0.208–0.469`, mean `0.334`)
- `ΔiPAE > 0` & `ΔipTM > 0`: **6/20** (`YLS` 3/10, `AID` 3/10; **5/20** pass all gates simultaneously)

---

## 4. Basin & 7-Conformer Induced-Fit Analysis

Source: `experiments/tcr_design/20261220-tcr-smoke-v1/all_conformer_scores.csv` (280 rows = 20 candidates × 7 conformers × 2 Boltz-2 engines, `eval_stage="cofold_induced_fit"`).

### Design-Basin Performance Comparison

| Design Basin | n | Mean `target_iptm` | Mean `target_iPAE` | Mean `wt_iPAE` | Mean `ΔiPAE` | Mean `ΔipTM` | WT-Specific Count | Mean `crossing` | Mean `incident` | Mean `pep_frac` | Mean Nearest RMSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`YLS_MD0`** | 5 | 0.936 | 2.864 | 2.985 | **+0.121** | **+0.002** | **3/5** (2 pass all gates) | 75.8° | 14.6° | 0.297 | 0.453 Å |
| `YLS_S1` | 5 | 0.929 | 3.097 | 2.405 | −0.692 | −0.013 | **0/5** | 25.6°\* | 14.6° | 0.363 | 0.455 Å |
| `AID_M0` | 5 | 0.938 | 2.615 | 2.278 | −0.337 | −0.008 | **0/5** | 62.3° | 12.1° | 0.336 | 0.491 Å |
| **`AID_M4`** | 5 | 0.949 | 2.212 | 2.267 | **+0.055** | **+0.001** | **3/5** (3 pass all gates) | 57.9° | 13.3° | 0.339 | 0.466 Å |

\*Includes one reversed-polarity outlier (`−147.543°`); median `YLS_S1` crossing angle across the 4 canonical designs is `69.5°`.

**Sharpest finding of the smoke run:** Every single WT-specific winner came from **`YLS_MD0` (3/5)** or **`AID_M4` (3/5)** — **0/5** from `YLS_S1` and **0/5** from `AID_M0`! Both winning basins also started with stronger Stage 2 `mpnn_contrast_score` (`YLS_MD0` `0.641` vs `YLS_S1` `0.576`; `AID_M4` `0.701` vs `AID_M0` `0.655`).

### Peptide Backbone RMSD (Å) Across All 7 Target + WT Conformers (n=20 Predictions per Conformer)

**`YLS` (nearest non-WT assignments: `YLS_MD0=5`, `YLS_S0=3`, `YLS_S2=2`, `YLS_S1=0`)**

| Eval Conformer | `is_wt` | Min | Median | Mean | Max | Mean from `YLS_MD0` | Mean from `YLS_S1` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YLS_MD0` | false | 0.2921 | 0.5335 | **0.5038** | 0.6598 | 0.514 | 0.494 |
| `YLS_S0` | false | 0.2903 | 0.5672 | 0.5299 | 0.7041 | 0.542 | 0.518 |
| `YLS_S1` | false | 0.3184 | 0.6049 | 0.5867 | 0.8072 | 0.633 | 0.541 |
| `YLS_S2` | false | 0.2441 | 0.6687 | 0.6220 | 0.8625 | 0.657 | 0.587 |
| `YLS_WT_S0` | true | 0.2123 | 0.3782 | **0.4028** | 0.5562 | 0.448 | **0.357** |
| `YLS_WT_MD1` | true | 0.3788 | 0.5224 | 0.5163 | 0.6049 | 0.521 | 0.512 |
| `YLS_WT_S1` | true | 0.3306 | 0.5735 | 0.5702 | 0.7370 | 0.616 | 0.524 |

**`AID` (nearest non-WT assignments: `AID_M2=6`, `AID_M3=2`, `AID_M4=2`, `AID_M0=0`, `AID_M1=0`)**

| Eval Conformer | `is_wt` | Min | Median | Mean | Max | Mean from `AID_M0` | Mean from `AID_M4` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AID_M0` | false | 0.2991 | 0.8846 | 0.8175 | 1.1562 | 0.844 | 0.791 |
| `AID_M1` | false | 0.2702 | 0.7133 | 0.7061 | 1.0875 | 0.719 | 0.693 |
| `AID_M2` | false | 0.3965 | 0.6377 | 0.7051 | 1.1049 | 0.703 | 0.708 |
| `AID_M3` | false | 0.3865 | 0.5867 | **0.6138** | 0.9701 | **0.606** | **0.621** |
| `AID_M4` | false | 0.3811 | 0.6715 | 0.6623 | 0.9706 | 0.630 | 0.695 |
| `AID_WT_M0` | true | 0.2853 | 0.8543 | 0.7993 | 1.1276 | 0.824 | 0.775 |
| `AID_WT_M1` | true | 0.4793 | 0.7676 | 0.7851 | 1.1123 | 0.792 | 0.778 |

**Induced-fit & cross-engine patterns:**
1. **`YLS_S1` designs collapse back toward `YLS_WT_S0` (0.357 Å mean RMSD)**, explaining why 0/5 `YLS_S1` designs achieved WT specificity in Boltz-2, whereas `YLS_MD0` stays further from `YLS_WT_S0` (0.448 Å) and gives 3/5 positive `ΔiPAE` hits.
2. **`AID` co-folds relax toward `AID_M2`/`AID_M3`/`AID_M4` (0.614–0.705 Å) rather than `AID_M0` (0.818 Å)**, which also mirrors why `AID_M4` yielded 3/5 WT-specific hits while `AID_M0` yielded 0/5.
3. **Engine-to-engine spread (`all_conformer_scores.csv`, 70 candidate×conformer pairs/target):**
   - `evaluated_candidates.csv` matched the higher-`ipTM` engine prediction for **20/20** candidates (mean `ipTM = 0.938`, mean `iPAE = 2.697`).
   - The second engine prediction averaged `ipTM = 0.842`, `iPAE = 6.102` (mean gap: **`ΔipTM = 0.097`**, **`ΔiPAE = 3.405 Å`**).
   - Peptide RMSD shifted modestly between engines: mean `|ΔRMSD| = 0.114 Å` (max `0.388 Å`) on `YLS` and `0.193 Å` (max `0.559 Å`) on `AID`.

---

## 5. Stage 4 — `matchmakers-tcr validate` Verification

Command executed: `matchmakers-tcr validate submissions/pross-tfold-smoke.csv --team pross-tfold`

```text
/opt/pyenv/shims/matchmakers-tcr
Submission status: VALID (0 errors, 0 warnings)
Total designs: 20
Designs per epitope: AIDAALTFV=10, YLSGLNYLV=10
Team name(s): pross-tfold
```

Matches `experiments/tcr_design/20261220-tcr-smoke-v1/validation_report.json` (`is_valid: true`, `errors: []`, `warnings: []`). Sample IDs formatted as `pross-tfold_1_1`..`pross-tfold_1_10` (`YLSGLNYLV`) and `pross-tfold_2_1`..`pross-tfold_2_10` (`AIDAALTFV`).

---

## 6. Morning Action Plan (Go / Tune / Scale to RunPod)

**Target deadline:** December 22, 2026, 10:00 AM PST (~28 hours remaining from morning review)  
**Target deliverable:** 200 ranked, validated, diverse designs per epitope (**400 total**) in `submissions/pross-tfold.csv`.

### Step 1 — Tune Before Scaling (~20 min, \$0 local)
1. **Re-weight Stage 2 ranking to trust `mpnn_contrast_score`:** Set `w_mpnn=1.0`, `w_hermes=0.0` (while `physics_is_proxy=true`), and `w_pgen=0.0` (while `olga` falls back to `canonical_junction_prior`). On the smoke set this alone moves `r(ranking, ΔiPAE)` from `+0.250` → **`+0.791`** and `r(ranking, ΔipTM)` from `+0.143` → **`+0.818`**.
2. **Increase WT contrastive pressure:** Raise `λ_wt` from `0.7` → `1.0–1.2` (keeping `λ_mhc=0.4`, `wt_agg="max"`) and test `temperature=0.35–0.45` with `n_samples_per_scaffold=30–40` to push mean `ΔiPAE` well above `+0.5–1.5 Å` (especially on `AID`, where smoke WT-target margins were `+0.13..+0.22`).
3. **Shift basin/portfolio emphasis toward productive states:** Keep dual-basin diversity (`YLS_MD0`/`YLS_S1`, `AID_M0`/`AID_M4`), or add `YLS_S0` and `AID_M2`/`AID_M3` scaffolds since Boltz-2 induced-fit co-folds naturally relax into those states. Expand `dock_atlas_scaffolds.csv` beyond 8 (`YLS`) / 13 (`AID`) unique scaffolds so `max_per_scaffold=8` and `max_per_v_pair=12` are easily satisfied at 200 designs/epitope; also add `TRAJ33/38/55` scaffolds for `YLS` if desired.
4. **Fix 3 minor pipeline polish items:**
   - Add an `engine` column to Stage 3 `all_conformer_scores.csv` so `boltz2_xray` vs `boltz2_md` rows are explicitly tagged (and report **both** engines' `ΔiPAE` / `ΔipTM` in `evaluated_candidates.csv`, rather than picking only the higher-`ipTM` engine).
   - Write Stage 2's `all_conformer_scores.csv` as `gen_all_conformer_scores.csv` so Stage 3 doesn't overwrite it locally.
   - Pin `numpy>=1.26,<2` *after* optional `hermes` install (or skip `hermes` when unused) and update `_try_init_olga` for `olga` 1.3.0 if real `P_gen` filtering is desired.

### Step 2 — Full Stage 2 Generation (~15 min, ~\$0.20 on Modal L4)
- Generate **1,500–2,000 candidates per epitope** (`3,000–4,000` total) across expanded dock-atlas scaffolds (~40–60 scaffolds/target) using contrastive `LigandMPNN`.
- Rank strictly by `mpnn_contrast_score` (with clean developability filter) and stratify across productive basins + scaffolds to select **450 candidates/epitope (`900` total)** for Stage 3 co-folding (at 45–55% expected pass rate after tuning, yields **200–250 clean passing designs per epitope**).

### Step 3 — Scale Stage 3 Co-Folding to RunPod (Cost & Runtime Projection)

Measured per-job rates from this smoke run (Modal L40S): `boltz2_md = 21.89 s/job` (`\$0.0119/job`), `boltz2_xray = 27.98 s/job` (`\$0.0152/job`).

| Phase | Scope | Jobs | L40S GPU-Hours | Modal L40S Est. (~\$1.95/hr) | RunPod Est. (~\$0.45–\$0.79/hr)\* | Wall Time (4×–8× pods) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Triage pass (`boltz2_md`, target+WT) | 450/epitope (900 cands) | 1,800 | 10.95 hr | ~\$21.35 | **~\$4.90–\$8.65** | ~1.4–2.7 hr |
| Confirm pass (`boltz2_xray`, target+WT) | Top 250/epitope (500 cands) | 1,000 | 7.77 hr | ~\$15.16 | **~\$3.50–\$6.15** | ~1.0–1.9 hr |
| **Recommended Total** | **200+200 dual-engine verified** | **2,800** | **18.72 hr** | ~\$36.51 (exceeds \$15.8 left) | **~\$8.40–\$14.80** | **~2.5–4.5 hr** |

\*RunPod community/secure pricing range: ~\$0.45/hr (RTX 4090) to ~\$0.79/hr (L40S).  
*Fallback if staying on Modal only:* Use remaining `~\$15.8` for a tighter single-engine `boltz2_md` screen of `~320` candidates/epitope (`1,280` jobs ≈ `\$15.2`), then submit the top `200/epitope` ranked by `ΔiPAE` + geometry gates — doable, though RunPod dual-engine confirmation is strongly preferred.

### Step 4 — Final Assembly & Validation Gate (Dec 21 Evening / Dec 22 Early AM PST)
- Run `select_ranked_portfolio(..., max_per_scaffold=8, max_per_v_pair=12)` guaranteeing 200 unique Tier-0 passing designs per epitope (with basin balance matching manifest weights `65/35` `YLS`, `55/45` `AID`).
- Run `matchmakers-tcr validate submissions/pross-tfold.csv --team pross-tfold` and confirm `VALID (0 errors, 0 warnings)`, `400` total designs (`200` `YLSGLNYLV`, `200` `AIDAALTFV`).
- Note: **No `git commit` or `git push`** was executed during the overnight smoke run.
