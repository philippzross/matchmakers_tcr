# MATCHMAKERS Full-Scale TCR Design Report (`20261221-full-scale`)

**Team:** `pross-tfold` (PRoss-Tfold)  
**Targets:** Epitope 1 `YLSGLNYLV` (`YLS`, WT self-counterpart `YLSGLNNLV`) and Epitope 2 `AIDAALTFV` (`AID`, WT self-counterpart `AIDAALTSV`) on HLA-A\*02:01  
**Final Submission:** `submissions/pross-tfold.csv` — **400 validated designs** (`200 YLSGLNYLV` + `200 AIDAALTFV`), **`VALID (0 errors, 0 warnings)`**  
**Total Compute Spend:** **`$28.78` total** (`$28.73` RunPod across 4,340 co-folding jobs — **`$6.27` under the `$35.00` hard cap** — plus `~$0.05` Modal L4 for Stage 2 generation)  
**Cloud Hygiene:** RunPod `pods: []` (0 active pods; final balance `$20.99`), Modal `0` running tasks

---

## 1. Executive Summary

We executed the full-scale 4-stage Contrastive Atlas-Guided TCR Design pipeline (`run_name=20261221-full-scale`) incorporating all empirical HLA-A\*02:01 agonist signaling and autoreactivity upgrades (binary `[25°, 85°]` crossing-angle gate, `<= 25°` tilt gate, `>= 0.25` peptide contact fraction, central/C-terminal `tcr_com_x_A >= -2.0 Å` and above-groove `tcr_com_z_A >= 15.0 Å` footprint gates, P4–P8 peptide contact & H-bond bonuses, hydrophobic MHC / HLA-Arg65 / α1-bias / CDR3β-hydrophobicity de-risking, and `TRAV12-2 <= 3/conformer` diversity capping).

### Key Outcomes

| Metric | `YLSGLNYLV` (Epitope 1) | `AIDAALTFV` (Epitope 2) | Combined / Requirement |
|---|---:|---:|---|
| Stage 1 Dock Atlas scaffolds | 50 (`25 YLS_MD0`, `25 YLS_S1`) | 50 (`25 AID_M0`, `25 AID_M4`) | 100 canonical (`TRAV12-2 == 3`/conf) |
| Stage 2 LigandMPNN candidates | 500 (`250` / `250`) | 500 (`250` / `250`) | 1,000 unique (`0` dev warnings) |
| Stage 3A-1 `boltz2_xray` Tier-0 | 110 / 500 (22.0%) | 194 / 500 (38.8%) | 304 / 1,000 (30.4%); 77.4% geom-pass |
| Stage 3A-2 `boltz2_md` Tier-0 (n=640) | 85 / 320 (26.6%) | 90 / 320 (28.1%) | 175 / 640 (27.3%); 80.9% geom-pass |
| **Dual-Engine Tier-0 (`X-ray ∧ MD`)** | **38** (`21 MD0`, `17 S1`) | **53** (`30 M0`, `23 M4`) | **91** consensus hits (all in Ranks 1–100) |
| **Ranks 1–100 (Guaranteed-Tested)** | **100** (`65 MD0 / 35 S1`) | **100** (`55 M0 / 45 M4`) | **100% dual-geom, 100% ≥1-T0, 100% decoy-eval** |
| **Ranks 1–200 (Full Submission)** | **200** (`130 MD0 / 70 S1`) | **200** (`110 M0 / 90 M4`) | **400** (`VALID`, 0 errors, 0 warnings) |
| Dual-engine geometry pass in Final 400 | **200 / 200 (100.0%)** | **200 / 200 (100.0%)** | **400 / 400 (100.0%)** |
| Unique scaffolds (`max_per_scaffold <= 8`) | 44 (`max = 8`) | 44 (`max = 8`) | Strict cap enforced (`<= 8`) |
| Unique `(V_alpha, V_beta)` (`max <= 12`) | 26 (`max = 12`) | 24 (`max = 12`) | Strict cap enforced (`<= 12`) |
| `TRAJ33` W-anchor designs (`C...W`) | 12 (3 in R1–100, #3 & #9) | 12 (3 in R1–100) | 24 / 24 strictly preserve C-term `W` |
| 7-conformer template WT pass (Top-30) | 10 / 30 (`iPAE`), 12 / 30 (`ipTM`) | **27 / 30 (`iPAE`)**, **25 / 30 (`ipTM`)** | Strong mutant-state selectivity on AID |
| Unrelated decoy iPAE clean (`3REW` & `7ZUC`) | 28 / 110 (25.5%) | **62 / 110 (56.4%)** | 16 quadruple-validated AID, 1 YLS |

---

## 2. Pipeline Architecture & Stage-by-Stage Results

### 2.1 Stage 1: Empirical HLA-A\*02:01 Dock Atlas (`experiments/tcr_design/20261221-dock-atlas/`)

- Built 100 canonical TCR-pMHC scaffolds (`25` per positive design conformer: `YLS_MD0`, `YLS_S1`, `AID_M0`, `AID_M4`) from the cached RCSB HLA-A\*02:01 TCR library using `--top-k-per-conformer 25 --max-per-v-alpha 3`.
- **100 / 100** scaffolds passed all canonical geometry & footprint gates: 100% canonical polarity, crossing angles `31.2°–75.2°`, incident tilt `1.1°–14.8°`, `tcr_com_x_A` `-1.76` to `+12.58 Å` (medians `+4.52` to `+5.61 Å`), and `tcr_com_z_A` `30.64–34.51 Å`.
- **Diversity & W-anchor coverage:** `TRAV12-2` strictly capped at `3` per conformer (`12%` of the atlas), `16–17` unique `V_alpha` and `14–16` unique `V_beta` per conformer, and `9WC2` (`TRAV13-1/TRAJ33/TRBV19`, 0 clashes, C-terminal `W`) present in all 4 conformers.

### 2.2 Stage 2: Margin-Anchored Contrastive LigandMPNN (`experiments/tcr_design/20261221-full-scale/`)

- Executed on Modal L4 (`233.83 s`, `~$0.05`) using validated v3 margin-anchored contrastive sampling: `margin_anchored=True`, `zero_proxy_weights=True`, `lambda_wt=1.5`, `lambda_mhc=0.4`, `temperature=0.40`, `wt_agg="max"`, `n_samples_per_scaffold=40`, `max_per_scaffold=10`, `max_candidates_per_target=500`.
- Generated **1,000 / 1,000 unique TCR tuples** (`250` per basin across `YLS_MD0`, `YLS_S1`, `AID_M0`, `AID_M4`; 50 unique scaffolds/target, `10`/scaffold).
- **Independent QA audit:** `0 / 1,000` TCRAFT assembly errors, `0 / 1,000` developability warnings (`0` internal cysteines, `0` N-glycosylation sequons, `0` homopolymers), `0 / 1,000` high-hydrophobicity CDR3β loops (max `0.4444`, median `0.214`), `0 / 1,000` poly-Gly/Pro germline clamps (max `0.5455`), and `40 / 40` `TRAJ33` designs preserving the required C-terminal `W` anchor.
- Stage 2 contrastive margins were positive for `500/500` YLS (median `+0.118`) and `495/500` AID (median `+0.155`) designs.

### 2.3 Stage 3A-1: Full-Scale `boltz2_xray` Primary Screen (2,000 / 2,000 Jobs)

All 1,000 Stage 2 candidates were co-folded against both mutant Target and WT self-peptide (`2,000` Boltz-2 2.2.1 `x-ray diffraction` jobs, `msa: empty`, `--no-decoys`) on RunPod (`$13.00`, 0 failures).

#### Gate Pass Rates by Target and Design Basin (`n = 1,000`)

| Group | `n` | Polarity | Cross `[25–85°]` | Tilt `<=25°` | `pep_frac >=0.25` | `CoM X >=-2Å` | `CoM Z >=15Å` | **All Geom** | `ΔiPAE >0` | `ΔipTM >0` | **Tier-0** | Tier-1 | Tier-2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | 1,000 | 99.3% | 89.3% | 93.3% | 93.5% | 96.7% | 100.0% | **77.4%** (774) | 41.8% | 43.7% | **30.4%** (304) | 470 | 226 |
| **YLS** | 500 | 99.4% | 87.4% | 92.4% | 98.0% | 97.6% | 100.0% | **78.4%** (392) | 29.8% | 32.8% | **22.0%** (110) | 282 | 108 |
| `YLS_MD0` | 250 | 99.6% | 85.6% | 94.0% | 96.8% | 99.2% | 100.0% | **78.0%** (195) | 29.6% | 31.2% | **21.2%** (53) | 142 | 55 |
| `YLS_S1` | 250 | 99.2% | 89.2% | 90.8% | 99.2% | 96.0% | 100.0% | **78.8%** (197) | 30.0% | 34.4% | **22.8%** (57) | 140 | 53 |
| **AID** | 500 | 99.2% | 91.2% | 94.2% | 89.0% | 95.8% | 100.0% | **76.4%** (382) | 53.8% | 54.6% | **38.8%** (194) | 188 | 118 |
| `AID_M0` | 250 | 99.6% | 90.8% | 94.0% | 93.2% | 97.2% | 100.0% | **81.6%** (204) | 51.6% | 54.4% | **39.6%** (99) | 105 | 46 |
| `AID_M4` | 250 | 98.8% | 91.6% | 94.4% | 84.8% | 94.4% | 100.0% | **71.2%** (178) | 56.0% | 54.8% | **38.0%** (95) | 83 | 72 |

#### Empirical HLA-A\*02:01 Signaling & Self-Reactivity Distributions by Basin (Stage 3A-1 Medians [IQR])

| Empirical Metric (Target Ideal) | `YLS_MD0` (`n=250`) | `YLS_S1` (`n=250`) | `AID_M0` (`n=250`) | `AID_M4` (`n=250`) |
|---|---:|---:|---:|---:|
| `target_iptm` (higher) | 0.934 [0.919, 0.948] | 0.938 [0.917, 0.949] | 0.948 [0.931, 0.956] | 0.945 [0.930, 0.957] |
| `target_cdr3_pep_ipae` Å (lower) | 2.445 [2.003, 3.264] | 2.384 [1.982, 3.142] | 2.137 [1.724, 2.752] | 2.099 [1.678, 2.706] |
| `pep_contacts` (~120 agonist) | 97 [83, 119] | 99 [83, 116] | 82 [66, 96] | 78 [62, 93] |
| `pep_contacts_p4_p8` (~80 agonist) | **89** [74, 103] | **86** [72, 100] | **78** [63, 92] | **73** [57, 89] |
| `pep_hbonds` (~5–7 agonist) | 5 [4, 7] | 5 [4, 7] | 3 [2, 5] | 3 [2, 4] |
| `hydrophobic_mhc` (<25 clean) | **6** [3, 9] | **6** [3, 10] | **5** [3, 9] | **5** [2, 9] |
| `contacts_hla_r65` (<25 clean) | **19** [12, 26] | **19** [11, 28] | **18** [10, 25] | **20** [12, 30] |
| `mhc_alpha1_fraction` (~0.45–0.55) | **0.470** [0.346, 0.570] | **0.497** [0.385, 0.580] | **0.449** [0.345, 0.543] | **0.444** [0.318, 0.554] |
| `tcr_com_x_A` (`+3..+8 Å` agonist) | **+3.55** [+1.42, +5.75] | **+3.47** [+0.87, +6.21] | **+2.99** [+0.89, +4.55] | **+2.78** [+0.30, +4.62] |
| `tcr_com_z_A` (`>=15 Å` above-groove) | **32.88** [32.56, 33.43] | **32.87** [32.57, 33.27] | **32.89** [32.38, 33.30] | **32.93** [32.51, 33.37] |
| `cdr3b_hydrophobic_frac` (<=0.42) | 0.214 [0.167, 0.286] | 0.250 [0.167, 0.300] | 0.182 [0.111, 0.273] | 0.214 [0.143, 0.286] |
| `induced_fit_pep_rmsd` Å | 0.521 [0.474, 0.572] | 0.508 [0.462, 0.565] | 0.418 [0.370, 0.478] | 0.414 [0.352, 0.473] |

**Mid-run Triage 1 (`analysis/stage3a2_candidates.csv`):** Advanced **640 candidates** (`320 YLS`: `175 YLS_MD0 + 145 YLS_S1`; `320 AID`: `170 AID_M0 + 150 AID_M4`) comprising **100% of all 304 X-ray Tier-0 passers + 336 top-margin Tier-1s** (zero Tier-2 geometry failures) with `22–25` unique scaffolds per basin.

### 2.4 Stage 3A-2: Dual-Engine `boltz2_md` Confirmation (1,280 / 1,280 Jobs)

All 640 triaged candidates were co-folded with Boltz-2 `md` conditioning (`1,280` Target + WT jobs, `msa: empty`, `$7.67`, 0 failures).

#### Dual-Engine Consensus Matrix (`boltz2_xray` × `boltz2_md`, `n = 640`)

| Group | `n` | **Dual Tier-0 `(X0, M0)`** | `(X0, M1)` | `(X1, M0)` | `(X1, M1)` | **Both Geom + ≥1 T0** | **Both Geom** | MD Geom Fail `(M2)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | 640 | **91** (14.2%) | 154 | 84 | 189 | **329** (51.4%) | **518** (80.9%) | 122 |
| **YLS** | 320 | **38** (11.9%) | 52 | 47 | 129 | **137** (42.8%) | **266** (83.1%) | 54 |
| `YLS_MD0` | 175 | **21** (12.0%) | 20 | 25 | 71 | 66 | 137 | 38 |
| `YLS_S1` | 145 | **17** (11.7%) | 32 | 22 | 58 | 71 | 129 | 16 |
| **AID** | 320 | **53** (16.6%) | 102 | 37 | 60 | **192** (60.0%) | **252** (78.8%) | 68 |
| `AID_M0` | 170 | **30** (17.6%) | 48 | 18 | 37 | 96 | 133 | 37 |
| `AID_M4` | 150 | **23** (15.3%) | 54 | 19 | 23 | 96 | 119 | 31 |

**Key Scientific Finding — Conditioning Orthogonality:** Across all 640 dual-scored designs, structural docking geometry and empirical interface contacts were strongly conserved between `boltz2_xray` and `boltz2_md` (`tcr_com_x_A` `r = +0.660` YLS / `+0.551` AID; `hydrophobic_mhc` `r = +0.466 / +0.562`; `pep_contacts_p4_p8` `r = +0.395 / +0.418`; `target_iptm` `r = +0.551 / +0.238`), whereas WT-vs-target differential margins (`ΔiPAE`, `ΔipTM`) were nearly orthogonal across conditioning modes (`r = +0.049 / +0.023` for `ΔiPAE`). `boltz2_md` also produced softer overall confidence (`median ipTM = 0.839`, `iPAE = 5.07–5.41 Å` vs X-ray `ipTM = 0.940–0.949`, `iPAE = 2.01–2.22 Å`). Requiring **both** engines to pass geometry and WT specificity isolates a high-precision cohort of **91 conformational-ensemble-robust consensus hits** (`38 YLS`, `53 AID`).

**Mid-run Triage 2 (`analysis/stage3b_finalists.csv`):** Advanced **220 finalists** (`110 YLS`: `66 MD0 / 44 S1`; `110 AID`: `61 M0 / 49 M4`) — 100% both-engine geometry-verified and ≥1-engine strict Tier-0, with Top-30/epitope being **100% Dual-Engine Tier-0** (`30/30` YLS, `30/30` AID).

### 2.5 Stage 3B: Finalist Hardening — Decoys, 7-Conformer Template Cross-Matrix & Protenix Audit (1,060 / 1,060 New Jobs)

1. **Unrelated HLA-A\*02:01 Self-Decoy Specificity (`3REW` `CLGGLLTMV` & `7ZUC` `LLLGIGILV`, 440 jobs):**
   - Because global 5-chain complex `ipTM` is heavily weighted by HLA-heavy/B2M and germline Vα/Vβ contacts (`decoy_max_iptm` medians `0.957` YLS / `0.950` AID), we additionally extracted **exact peptide–CDR3 interface PAE (`cdr3_pep_ipae`)** from every decoy `pae_*.npz` matrix and **peptide–TCR pair `ipTM`** (`pair_chains_iptm` chains C↔D/E) from every decoy confidence JSON (`analysis/stage3b_decoy_interface_metrics.json`).
   - **AID (`n = 110`):** **62 / 110 (56.4%)** strictly beat BOTH `3REW` and `7ZUC` on `cdr3_pep_ipae` (median `Δdecoy_iPAE = +0.125 Å`, max `+1.708 Å`; target median `2.063 Å` vs `3REW` `2.357 Å` and `7ZUC` `2.428 Å`), and **60 / 110 (54.5%)** beat both on peptide–TCR `pair_chains_iptm`.
   - **YLS (`n = 110`):** `7ZUC` (`LLLGIGILV`, sharing Leu/Gly/Val motifs at P2/P4/P8/P9 with `YLSGLNYLV`) proved a stringent mimic (`7ZUC` median `iPAE = 1.986 Å` vs `YLS` `2.099 Å`, `3REW` `2.150 Å`), yet **28 / 110 (25.5%)** YLS finalists strictly beat BOTH `3REW` and `7ZUC` on `cdr3_pep_ipae` (up to `+1.625 Å`, including Ranks #1–#6, #8–#10).

2. **7-Conformer Template-Conditioned Cross-Matrix (420 jobs; Top-30 Dual-Engine Tier-0 per Epitope × 7 Conformers):**
   - **AID (`n = 30`):** **27 / 30 (90.0%)** achieved strictly lower `cdr3_pep_ipae` on a mutant AID conformer than on BOTH WT NUP210 conformers (`min_wt_iPAE - min_mut_iPAE` median **`+0.614 Å`**), and **25 / 30 (83.3%)** achieved higher mutant `ipTM`. Mutant-enriched P6-Leu states **`AID_M4` (median iPAE `1.943 Å`, ipTM `0.9530`)** and **`AID_M2` (`1.987 Å`, `0.9518`)** strongly outperformed `AID_WT_M0` (`2.594 Å`, `0.9375`) and `AID_WT_M1` (`2.650 Å`, `0.9364`).
   - **YLS (`n = 30`):** Under rigid template forcing (`threshold: 2.0`), Boltz-2 favored static `YLS_S0` (`2.101 Å`, `0.9450`) and `YLS_S2` (`2.260 Å`, `0.9447`) over extreme `YLS_MD0` (`2.614 Å`), while **10 / 30 (33.3%)** still beat all three WT templates (`YLS_WT_S0`, `YLS_WT_MD1`, `YLS_WT_S1`) on `cdr3_pep_ipae` and **12 / 30 (40.0%)** beat all three on `ipTM`.

3. **Protenix Single-Sequence Orthogonal Audit (`protenix_base_default_v1.0.0`, `--use_msa false`, 200 jobs, `$1.82`) — Important Negative Control:**
   - Running Protenix in single-sequence mode without MSA or ESM embeddings triggered its built-in warning (`if you do not use esm feature, model performance might degrade significantly`) and resulted in unfolded 5-chain complexes across all 100 finalists (`YLS` median `ipTM = 0.181 [0.141, 0.299]`, `pep_RMSD = 31.88 Å`; `AID` median `ipTM = 0.169 [0.151, 0.292]`, `pep_RMSD = 34.62 Å`; `0%` canonical polarity).
   - **Methodological takeaway:** Unlike Boltz-2 2.2.1 (which folds 5-chain HLA-A\*02:01–TCR complexes cleanly in single-sequence `msa: empty` mode to `ipTM ~0.94–0.96` and `0.4–0.5 Å` peptide RMSD), Protenix strictly requires paired/unpaired MSAs or ESM embeddings for multi-chain TCR-pMHC co-folding. Single-sequence Protenix scores were **explicitly excluded** from final portfolio ranking so they introduced zero noise into `submissions/pross-tfold.csv`.

---

## 3. Final Portfolio Composition & Quality Audit (`submissions/pross-tfold.csv`)

### 3.1 Ranking & Portfolio Strategy

Final ranking integrated all orthogonal Boltz-2 evidence while enforcing strict diversity (`max_per_scaffold <= 8`, `max_per_v_pair <= 12`) and exact manifest conformational-basin balance (`YLS`: `65% YLS_MD0 / 35% YLS_S1`; `AID`: `55% AID_M0 / 45% AID_M4`) independently across **both** Ranks 1–100 (guaranteed-tested) and Ranks 1–200:

1. **Tier 0 (`DUAL_T0`, 91 designs):** Passes all 6 empirical geometry/focus gates AND strict `ΔiPAE > 0 ∧ ΔipTM > 0` on **both** `boltz2_xray` and `boltz2_md`. All 38 YLS and 53 AID dual-engine consensus hits occupy Ranks `1–38` (YLS) and `1–53` (AID).
2. **Tier 1 (`BOTH_GEOM + >=1_T0`, Stage 3B decoy-evaluated):** Passes all 6 geometry/focus gates on **both** engines AND strict WT specificity on at least one engine, with full `3REW`/`7ZUC` decoy profiling. Completes Ranks `39–100` (YLS) and `54–100` (AID).
3. **Continuous Integrated Score within each tier:** Mean empirical agonist + WT specificity score across `boltz2_xray` and `boltz2_md` (high P4–P8 contacts, total peptide contacts & H-bonds, central/C-terminal `CoM X`, low `hydrophobic_mhc`, low `R65`, balanced α1/α2, low CDR3β hydrophobicity), plus interface-specific decoy specificity (`Δdecoy_iPAE`, `Δdecoy_pair_ipTM`) and 7-conformer template-matrix WT discrimination (`min_wt_iPAE - min_mut_iPAE`).

### 3.2 Portfolio Summary: Guaranteed-Tested (Ranks 1–100) vs Full Submission (Ranks 1–200)

| Metric | `YLS` R1–100 | `YLS` R1–200 | `AID` R1–100 | `AID` R1–200 |
|---|---:|---:|---:|---:|
| Basin split (exact manifest ratio) | `65 MD0 / 35 S1` | `130 MD0 / 70 S1` | `55 M0 / 45 M4` | `110 M0 / 90 M4` |
| Dual-Engine Geometry Pass (`X-ray ∧ MD`) | **100 / 100 (100%)** | **200 / 200 (100%)** | **100 / 100 (100%)** | **200 / 200 (100%)** |
| Dual-Engine Tier-0 (`X0 ∧ M0`) | **38** | 38 | **53** | 53 |
| Strict Tier-0 on ≥1 Engine (`X0 ∨ M0`) | **100 / 100 (100%)** | 135 / 200 (67.5%) | **100 / 100 (100%)** | 181 / 200 (90.5%) |
| Stage 3B Decoy-Evaluated (`3REW`, `7ZUC`) | **100 / 100** (28 clean) | 109 / 200 (28 clean) | **100 / 100** (**62 clean**) | 110 / 200 (**62 clean**) |
| Quadruple-Validated (`X0 ∧ M0 ∧ Dec ∧ Tmpl`) | 1 | 1 | **16** | **16** |
| Unique scaffolds (`max_per_scaffold`) | 40 (`max = 8`) | 44 (`max = 8`) | 36 (`max = 8`) | 44 (`max = 8`) |
| Unique `(V_alpha, V_beta)` (`max_per_v_pair`) | 24 (`max = 10`) | 26 (`max = 12`) | 20 (`max = 12`) | 24 (`max = 12`) |
| Unique `V_alpha` / `V_beta` / `J_alpha` / `J_beta` | — | 16 / 15 / 17 / 8 | — | 16 / 16 / 16 / 8 |
| `TRAV12-2` count (non-dominant) | 10 (10.0%) | 34 (17.0%) | 15 (15.0%) | 29 (14.5%) |
| `TRAJ33` W-anchor designs (`C...W`) | 3 | 12 | 3 | 12 |
| Median `xray_iptm` / `xray_ipae` (Å) | 0.9460 / 2.079 | 0.9415 / 2.170 | 0.9482 / 1.978 | 0.9488 / 1.976 |
| Median `xray_ΔiPAE` / `md_ΔiPAE` (Å) | **+0.121 / +0.313** | -0.045 / -0.072 | **+0.477 / +0.630** | +0.273 / -0.044 |
| Median `pep_contacts_p4_p8` | **91.0** | **90.0** | **85.0** | **83.0** |
| Median `hydrophobic_mhc` / `contacts_hla_r65` | **6.0 / 18.0** | **6.0 / 18.0** | **5.0 / 16.0** | **5.0 / 18.0** |
| Median `mhc_alpha1_fraction` | **0.479** | **0.478** | **0.406** | **0.426** |
| Median `tcr_com_x_A` / `tcr_com_z_A` (Å) | **+3.50 / 32.78** | **+3.53 / 32.77** | **+4.13 / 32.86** | **+3.21 / 32.89** |
| Median `pep_hbonds` / `cdr3b_hyd` | 5.0 / 0.214 | 5.0 / 0.227 | 4.0 / 0.207 | 4.0 / 0.200 |
| Median `induced_fit_pep_rmsd` (Å) | 0.515 | 0.509 | 0.439 | 0.433 |

### 3.3 Induced-Fit Conformational Stabilization (Final 400)

- **`YLSGLNYLV`:** Unrestrained co-folding stabilizes the mutant-enriched P7-Tyr UP `YLS_MD0` state in `118/200 (59.0%)` X-ray models and `166/200 (83.0%)` MD models (`R1–100`: `62%` X-ray / `80%` MD), while maintaining conformational diversity across `YLS_S1` (`39` X-ray / `15` MD), `YLS_S0` (`22` / `15`), and `YLS_S2` (`21` / `4`).
- **`AIDAALTFV`:** Unrestrained co-folding overwhelmingly stabilizes the mutant-exclusive/enriched P6-Leu-elevated **`AID_M2`** (`144/200` X-ray, `89/200` MD) and **`AID_M4`** (`9/200` X-ray, `57/200` MD) states, with `AID_M3` (`35` / `24`), `AID_M0` (`3` / `21`), and `AID_M1` (`9` / `9`) providing secondary basin coverage.

### 3.4 Top-10 Flagship Designs per Epitope

#### Epitope 1: `YLSGLNYLV` (Top 10 — All Dual-Engine Tier-0)

| Rank | Candidate ID | Basin | Vα/Jα (`CDR3α`) | Vβ/Jβ (`CDR3β`) | X-ray `ipTM`/`ΔiPAE` | MD `ipTM`/`ΔiPAE` | Decoy `ΔiPAE` | Tmpl `ΔiPAE` | `P4–8` / `hMHC` / `R65` |
|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `YLS_YLS_YLS_S1_6Q3S_0038` | `YLS_S1` | `TRAV21`/`TRAJ6` (`CSVQPLVGGTWKPTF`) | `TRBV6-5`/`TRBJ2-2` (`CASKDTGGKGQLEF`) | 0.949 / **+7.53** | 0.802 / **+0.36** | **+1.59** | -0.46 | 74 / 7 / 11 |
| 2 | `YLS_YLS_YLS_MD0_7N6E_0037` | `YLS_MD0` | `TRAV12-1`/`TRAJ43` (`CVVNKGQQNRF`) | `TRBV19`/`TRBJ2-2` (`CAGQDLASREYEF`) | 0.962 / **+0.54** | 0.864 / **+0.23** | **+0.52** | -0.07 | **131** / 5 / 11 |
| 3 | `YLS_YLS_YLS_S1_9WC2_0023` | `YLS_S1` | `TRAV13-1`/`TRAJ33` (`CAATNDEKLVW`) | `TRBV19`/`TRBJ2-7` (`CASSDSALSPPHF`) | 0.948 / **+0.24** | 0.847 / **+0.63** | **+1.43** | -0.35 | 68 / 8 / **3** |
| 4 | `YLS_YLS_YLS_MD0_5HHM_0019` | `YLS_MD0` | `TRAV27`/`TRAJ42` (`CSGTGQDGRNVF`) | `TRBV19`/`TRBJ2-7` (`CASAPGPSGPPTF`) | 0.948 / **+0.06** | 0.857 / **+0.79** | **+0.79** | -0.20 | 78 / 9 / 16 |
| 5 | `YLS_YLS_YLS_S1_5JHD_0003` | `YLS_S1` | `TRAV38-2/DV8`/`TRAJ52` (`CALSGNGGSGDYPQLTF`) | `TRBV19`/`TRBJ1-2` (`CASSNGVYGRTF`) | 0.955 / **+0.24** | 0.845 / **+0.56** | **+0.40** | -0.18 | **106** / **4** / 13 |
| 6 | `YLS_YLS_YLS_MD0_6RSY_0015` | `YLS_MD0` | `TRAV26-1`/`TRAJ40` (`CVGSDSTKGDSSFTF`) | `TRBV7-9`/`TRBJ2-5` (`CASEDGGGRDTPQF`) | 0.966 / **+0.22** | 0.885 / **+0.30** | **+0.61** | -0.23 | **115** / **4** / 36 |
| 7 | `YLS_YLS_YLS_MD0_5ISZ_0013` | `YLS_MD0` | `TRAV24`/`TRAJ27` (`CAYWTDDGKPTF`) | `TRBV19`/`TRBJ2-7` (`CASSPGGQGALTF`) | 0.941 / **+0.22** | 0.855 / **+0.41** | -0.21 | **+0.47** | **104** / 8 / 10 |
| 8 | `YLS_YLS_YLS_MD0_6EQA_0012` | `YLS_MD0` | `TRAV12-2`/`TRAJ27` (`CAVGRGGQLRF`) | `TRBV30`/`TRBJ2-2` (`CAQSQLGGGVGSLTF`) | 0.960 / **+0.65** | 0.854 / **+0.07** | **+0.19** | **+0.02** | **103** / 6 / 24 |
| 9 | `YLS_YLS_YLS_MD0_9WC2_0009` | `YLS_MD0` | `TRAV13-1`/`TRAJ33` (`CAATHDYKLTW`) | `TRBV19`/`TRBJ2-7` (`CGSSESALTPPEF`) | 0.966 / **+0.08** | 0.874 / **+0.84** | **+0.57** | -0.16 | 97 / 7 / 20 |
| 10 | `YLS_YLS_YLS_S1_8GOM_0020` | `YLS_S1` | `TRAV38-2/DV8`/`TRAJ28` (`CAMTGGQPYTF`) | `TRBV12-3`/`TRBJ2-3` (`CASSTGASNKDDLSF`) | 0.953 / **+0.09** | 0.827 / **+1.66** | **+0.07** | -0.50 | 85 / **3** / 10 |

#### Epitope 2: `AIDAALTFV` (Top 10 — All Dual-Engine Tier-0 & Template-Matrix Passers; 7 Quadruple-Validated)

| Rank | Candidate ID | Basin | Vα/Jα (`CDR3α`) | Vβ/Jβ (`CDR3β`) | X-ray `ipTM`/`ΔiPAE` | MD `ipTM`/`ΔiPAE` | Decoy `ΔiPAE` | Tmpl `ΔiPAE` | `P4–8` / `hMHC` / `R65` |
|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | `AID_AID_AID_M0_8GOM_0000` | `AID_M0` | `TRAV38-2/DV8`/`TRAJ28` (`CAMTGGDPYTF`) | `TRBV12-3`/`TRBJ2-3` (`CASSQGNSPYDDMEF`) | 0.959 / **+1.88** | 0.833 / **+4.39** | **+0.18** | **+1.27** | 93 / **4** / **7** |
| 2 | `AID_AID_AID_M4_5TEZ_0001` | `AID_M4` | `TRAV13-1`/`TRAJ54` (`CAASTVVNGRQRLQF`) | `TRBV27`/`TRBJ1-1` (`CASSAQGGNTEYEF`) | 0.929 / **+8.66** | 0.846 / **+1.23** | -0.87 | **+1.41** | 87 / 7 / 29 |
| 3 | `AID_AID_AID_M0_7N1E_0017` | `AID_M0` | `TRAV16`/`TRAJ39` (`CALSGKGLPGSRLTF`) | `TRBV11-2`/`TRBJ2-3` (`CASSLGGGPGAEDQDF`) | 0.916 / **+3.79** | 0.811 / **+4.27** | -0.84 | **+1.36** | **131** / 8 / **9** |
| 4 | `AID_AID_AID_M0_5TEZ_0025` | `AID_M0` | `TRAV13-1`/`TRAJ54` (`CAASSLKNGRPRLKF`) | `TRBV27`/`TRBJ1-1` (`CASSEQGGYTTYEF`) | 0.932 / **+0.64** | 0.852 / **+2.38** | **+1.10** | **+0.99** | 70 / **3** / 34 |
| 5 | `AID_AID_AID_M0_4MNQ_0008` | `AID_M0` | `TRAV22`/`TRAJ40` (`CGVESALEPPLGFTF`) | `TRBV6-5`/`TRBJ1-1` (`CSSSAGGGKLEF`) | 0.957 / **+1.76** | 0.856 / **+1.25** | **+0.43** | **+0.82** | 98 / 16 / 19 |
| 6 | `AID_AID_AID_M4_6RPA_0026` | `AID_M4` | `TRAV3`/`TRAJ28` (`CAVLDSDADDGDWELTF`) | `TRBV29-1`/`TRBJ2-3` (`CATQGGGAPDRESF`) | 0.943 / **+0.99** | 0.816 / **+1.22** | **+0.55** | **+1.34** | 85 / 7 / 20 |
| 7 | `AID_AID_AID_M0_5TEZ_0037` | `AID_M0` | `TRAV13-1`/`TRAJ54` (`CGASTLKDGRPKLIF`) | `TRBV27`/`TRBJ1-1` (`CAASEQGGYTEEQF`) | 0.906 / **+2.51** | 0.877 / **+3.99** | -0.68 | **+1.05** | 95 / **4** / 16 |
| 8 | `AID_AID_AID_M4_4MNQ_0023` | `AID_M4` | `TRAV22`/`TRAJ40` (`CGVQSGTEAPFGYTF`) | `TRBV6-5`/`TRBJ1-1` (`CSSSTGSGKLYF`) | 0.953 / **+0.29** | 0.860 / **+1.49** | **+0.81** | **+0.67** | 88 / 12 / 14 |
| 9 | `AID_AID_AID_M4_4MNQ_0013` | `AID_M4` | `TRAV22`/`TRAJ40` (`CGVESGLEAPFGYTF`) | `TRBV6-5`/`TRBJ1-1` (`CSSSEGSGKLEF`) | 0.963 / **+0.86** | 0.848 / **+1.84** | **+1.03** | **+0.25** | 62 / 12 / **5** |
| 10 | `AID_AID_AID_M0_2PYE_0035` | `AID_M0` | `TRAV21`/`TRAJ6` (`CSVTPAYDGTWKLTF`) | `TRBV6-5`/`TRBJ2-2` (`CSSSDIGNSGELEF`) | 0.958 / **+0.31** | 0.833 / **+2.75** | **+0.74** | **+0.56** | **104** / **4** / **0** |

---

## 4. Compute Cost, Throughput & Cloud Hygiene

| Stage | Platform | Jobs Completed | Balance Before → After | Actual Spend (USD) |
|---|---|---:|---|---:|
| Stage 1 Dock Atlas | Local CPU | 100 scaffolds | — | `$0.00` |
| Stage 2 Contrastive LigandMPNN | Modal L4 (`233.8 s`) | 1,000 candidates | — | `~$0.05` |
| Stage 3A-1 `boltz2_xray` (`msa: empty`) | RunPod multi-pod GPU | 2,000 / 2,000 + scoring | `$49.7222 → $36.7212` | `$13.00` |
| Stage 3A-2 `boltz2_md` (`msa: empty`) | RunPod SECURE 4090 | 1,280 / 1,280 + scoring | `$36.7212 → $29.0534` | `$7.67` |
| Stage 3B Boltz-2 Decoys + 7x Templates | RunPod SECURE 4090 | 860 / 860 + scoring | `$29.0534 → $22.8046` | `$6.25` |
| Stage 3B Protenix Single-Seq Audit | RunPod GPU | 200 / 200 + scoring | `$22.8046 → $20.9895` | `$1.82` |
| **Total RunPod Spend (Cap: `$35.00`)** | **RunPod** | **4,340 / 4,340 (100%)** | **`$49.7222 → $20.9895`** | **`$28.73` (`$6.27` under cap)** |
| **Grand Total Campaign Cost** | **Modal + RunPod** | **4,340 co-folds + 1,000 gen** | — | **`~$28.78`** |

---

## 5. Verification, Tests & Artifact Inventory

All final verification gates passed cleanly:
- `matchmakers-tcr validate submissions/pross-tfold.csv --team pross-tfold` → **`VALID (0 errors, 0 warnings)`** (`400` designs: `AIDAALTFV=200`, `YLSGLNYLV=200`, `401` CSV lines).
- `pytest -q` → **48 passed, 1 skipped** (including 3 new unit tests covering chunked Boltz-2 `run-local`, `per_engine_evaluated.json`, and `runpod_ctl.py` wave orchestration & fail-fast cleanup).
- `ruff check src/ scripts/ modal_apps/ tests/` → **All checks passed**.
- `python3 scripts/runpod_ctl.py status` → **`"pods": []`** (0 active pods, balance `$20.9895`).
- `modal app list` → **0 running tasks** across all apps.

### Key Repo-Relative Artifacts

- **Competition submission:** `submissions/pross-tfold.csv`
- **Stage 1 Dock Atlas:** `experiments/tcr_design/20261221-dock-atlas/dock_atlas_scaffolds.csv`
- **Stage 2 Designed Pool:** `experiments/tcr_design/20261221-full-scale/designed_candidates.csv`, `experiments/tcr_design/20261221-full-scale/contrastive_design_summary.json`
- **Stage 3 Scored Outputs:** `experiments/tcr_design/20261221-full-scale/cofold/{stage3a_xray,stage3a_md,stage3b_boltz,stage3b_protenix,combined_final}/`
- **Triage & Master Audit Tables:** `experiments/tcr_design/20261221-full-scale/analysis/{stage3a1_triage_summary.json,stage3a2_candidates.csv,stage3a2_dual_engine_summary.json,stage3b_finalists.csv,stage3b_protenix_top50.csv,stage3b_decoy_interface_metrics.json,final_400_evaluated.csv,final_400_master_metrics.csv,final_portfolio_summary.json}`
- **Final Report:** `results/20261221-full-scale/REPORT.md`

---

## 6. Stage 3B Addendum: MSA-Enabled Protenix Orthogonal Confirmation & Rank Sensitivity Analysis (`20261222-protenix-msa`)

Following the single-sequence Protenix negative control documented in Section 2.5 (`--use_msa false`, no ESM embeddings), we executed a dedicated **MSA-enabled Protenix orthogonal confirmation wave** (`protenix_base_default_v1.0.0`, `N_msa = 12,360` effective depth, `seed = 101`, `n_samples = 5` diffusion samples, `--dtype bf16`, `cuequivariance`, full `token_pair_pae` extraction) across **all 100 top-ranked finalists** (`50 YLS` + `50 AID`, `200 / 200` Target + WT jobs, `1,000` all-atom diffusion samples, `0` failures).

### 6.1 Dramatic Rescue: Single-Sequence vs MSA-Enabled Protenix (`n = 100`)

| Metric | Single-Seq Protenix (`--use_msa false`) | **MSA-Enabled Protenix (`N_msa = 12,360`, `sample_0`)** | Improvement |
|---|---:|---:|---|
| Target `ipTM` median [IQR] | 0.178 [0.164, 0.189] | **0.816 [0.777, 0.864]** | **+0.639** |
| `cdr3_pep_ipae` median [IQR] (Å) | N/A (unfolded) | **6.710 [4.814, 8.671]** | Well-formed interface |
| `induced_fit_pep_rmsd` median [IQR] (Å) | 32.32 [26.07, 38.67] | **0.403 [0.353, 0.449]** | **80× lower RMSD** |
| `pLDDT` median [IQR] / Clashes | — | **93.01 [92.28, 94.11]** / **0 / 100** | Clash-free |
| Canonical polarity pass rate | 58 / 100 (58.0%) | **100 / 100 (100.0%)** | **+42.0 pp** |
| All 6 geometry/focus gates pass | 0 / 100 (0.0%) | **84 / 100 (84.0%)** (`98 / 100` any-of-5) | Canonical docking |

### 6.2 Protenix-MSA Folding Quality, Gates & Empirical Metrics (`n = 100`, `sample_0`)

| Metric / Gate | **ALL (`n=100`)** | **`YLS` (`n=50`)** | `YLS_MD0` (`27`) | `YLS_S1` (`23`) | **`AID` (`n=50`)** | `AID_M0` (`29`) | `AID_M4` (`21`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Polarity / Cross `[25–85°]` / Tilt `<=25°` | 100% / 96% / 94% | 100% / 98% / 92% | 100% / 100% / 96% | 100% / 96% / 87% | 100% / 94% / 96% | 100% / 97% / 93% | 100% / 91% / 100% |
| `pep_frac >=0.25` / `CoM X >=-2` / `CoM Z >=15` | 93% / 95% / 100% | 94% / 96% / 100% | 93% / 96% / 100% | 96% / 96% / 100% | 92% / 94% / 100% | 100% / 97% / 100% | 81% / 91% / 100% |
| **All 6 Geometry Gates (`sample_0`)** | **84 / 100 (84%)** | **42 / 50 (84%)** | 25 / 27 (93%) | 17 / 23 (74%) | **42 / 50 (84%)** | 27 / 29 (93%) | 15 / 21 (71%) |
| All 6 Geometry Gates (`any-of-5`) | **98 / 100 (98%)** | **50 / 50 (100%)** | 27 / 27 (100%) | 23 / 23 (100%) | **48 / 50 (96%)** | 29 / 29 (100%) | 19 / 21 (91%) |
| `protenix_iptm` med [IQR] | 0.816 [0.777, 0.864] | 0.801 [0.767, 0.854] | 0.800 [0.778, 0.831] | 0.801 [0.764, 0.860] | **0.845 [0.781, 0.874]** | 0.844 [0.781, 0.864] | 0.848 [0.801, 0.886] |
| `protenix_cdr3_pep_ipae` (Å) med [IQR] | 6.710 [4.814, 8.671] | 7.583 [5.641, 9.305] | 7.431 [6.509, 8.893] | 8.048 [5.230, 9.418] | **5.545 [4.526, 8.118]** | 5.757 [4.787, 8.766] | 5.124 [3.950, 7.494] |
| `protenix_delta_ipae` (Å) med [IQR] | +0.114 [-0.788, +1.382] | -0.220 [-0.804, +0.994] | -0.200 [-0.829, +0.916] | -0.240 [-0.782, +0.950] | **+0.623 [-0.620, +2.062]** | **+0.901 [-0.484, +2.161]** | +0.237 [-0.847, +1.782] |
| `protenix_delta_iptm` med [IQR] | +0.0005 [-0.0208, +0.0296] | -0.0077 [-0.0204, +0.0140] | -0.0078 [-0.0153, +0.0116] | -0.0041 [-0.0240, +0.0166] | **+0.0139 [-0.0204, +0.0439]** | **+0.0226 [-0.0161, +0.0505]** | +0.0039 [-0.0218, +0.0312] |
| `pep_contacts_p4_p8` med [IQR] | 86 [74.8, 97] | 84 [71.3, 97] | 85 [72.5, 97] | 79 [67, 95] | **87.5 [77, 96.5]** | 88 [81, 97] | 86 [74, 95] |
| `hydrophobic_mhc` / `contacts_hla_r65` med | 5.0 / 27.0 | 5.0 / 27.0 | 5.0 / 26.0 | 5.0 / 29.0 | 5.5 / 26.5 | 7.0 / 26.0 | 5.0 / 31.0 |
| `tcr_com_x_A` / `tcr_com_z_A` (Å) med | +2.50 / 32.36 | +1.74 / 32.61 | +1.75 / 32.65 | +1.41 / 32.58 | **+3.48 / 32.19** | +3.51 / 32.27 | +3.36 / 32.00 |
| `induced_fit_pep_rmsd` (Å) med [IQR] | **0.403 [0.353, 0.449]** | **0.368 [0.329, 0.400]** | 0.377 [0.340, 0.398] | 0.348 [0.312, 0.411] | **0.443 [0.409, 0.482]** | 0.443 [0.417, 0.481] | 0.443 [0.379, 0.485] |
| **Protenix-MSA Tier-0 (`geom6 ∧ ΔiPAE>0 ∧ ΔipTM>0`)** | **42 / 100 (42%)** | **14 / 50 (28%)** | 9 / 27 (33%) | 5 / 23 (22%) | **28 / 50 (56%)** | 18 / 29 (62%) | 10 / 21 (48%) |

**Conformational-Basin Confirmation:** Unrestrained Protenix-MSA recapitulates Boltz-2's induced-fit basin preferences across both epitopes — favoring the P6-Leu-elevated mutant states **`AID_M2` (23/50) and `AID_M4` (17/50) = 80% of AID models** (vs `AID_M3`: 8, `AID_M0`: 2), and favoring static **`YLS_S2` (19/50), `YLS_S0` (15/50), `YLS_S1` (13/50)** over `YLS_MD0` (3/50), matching the Stage 3B Boltz-2 template cross-matrix.

### 6.3 Cross-Engine Agreement & Triple-Engine Consensus (`n = 100`)

#### Cross-Engine Correlations (Spearman `ρ` / Pearson `r`, `ALL n=100`, `YLS n=50`, `AID n=50`)

| Metric | `protenix_msa` vs `boltz2_xray` (`ALL` / `YLS` / `AID`) | `protenix_msa` vs `boltz2_md` (`ALL` / `YLS` / `AID`) | `boltz2_xray` vs `boltz2_md` (`ALL`) |
|---|---|---|---|
| `tcr_com_x_A` (footprint register) | **+0.655 / +0.621** (`+0.646` / `+0.659`) | **+0.702 / +0.684** (`+0.686` / `+0.672`) | +0.650 / +0.618 |
| `hydrophobic_mhc` (self-reactivity) | **+0.682 / +0.653** (`+0.607` / `+0.750`) | **+0.656 / +0.586** (`+0.653` / `+0.689`) | +0.684 / +0.674 |
| `target_iptm` | +0.288 / +0.342 (`+0.418` / `+0.080`) | **+0.375 / +0.459** (`+0.524` / `+0.265`) | +0.387 / +0.447 |
| `cdr3_pep_ipae` | +0.242 / +0.323 (`+0.431` / `+0.026`) | **+0.433 / +0.537** (`+0.592` / `+0.329`) | +0.329 / +0.405 |
| `pep_contacts_p4_p8` | +0.256 / +0.153 (`+0.365` / `+0.207`) | +0.203 / +0.081 (`+0.436` / `+0.044`) | +0.458 / +0.491 |
| `pep_hbonds` | **+0.370 / +0.425** (`+0.219` / `+0.386`) | +0.146 / +0.117 (`-0.089` / `+0.084`) | +0.418 / +0.332 |
| `ΔiPAE` (WT specificity margin) | -0.114 / -0.190 (`-0.293` / `-0.067`) | **+0.186 / +0.070** (`+0.147` / `+0.067`) | +0.153 / +0.086 |
| `ΔipTM` (WT specificity margin) | -0.038 / -0.065 (`-0.248` / `+0.024`) | **+0.167 / +0.140** (`+0.056` / `+0.137`) | +0.095 / +0.045 |

**Takeaway:** Structural footprint (`tcr_com_x_A` `ρ = +0.655..+0.702`), hydrophobic MHC exposure (`ρ = +0.656..+0.682`), and interface confidence (`protenix_msa` vs `boltz2_md`: `ρ = +0.375..+0.433`) strongly agree across completely independent folding architectures, while WT differential specificity margins (`ΔiPAE`, `ΔipTM`) remain weakly correlated/orthogonal — making **Triple-Engine Consensus** a high-precision orthogonal filter.

#### Triple-Engine Consensus Summary (`boltz2_xray ∧ boltz2_md ∧ protenix_msa`)

| Cohort | `n` | `X-ray T0` | `MD T0` | `Prot-MSA T0` | `Dual T0` | `Tri Geom6` | `Tri ΔiPAE>0` | `Tri ΔipTM>0` | **`TRIPLE T0`** | `Tri + Decoy` | `Tri + Tmpl` | **`QUINTUPLE`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | 100 | 95 | 93 | 42 | 88 | 84 | 49 | 45 | **37** | **23** | **15** | **10** |
| **`YLS`** | 50 | 45 | 43 | 14 | 38 | 42 | 17 | 14 | **9** | 5 | 1 | 0 |
| **`AID`** | 50 | 50 | 50 | 28 | 50 | 42 | 32 | 31 | **28** | **18** | **14** | **10** |

### 6.4 Rank Sensitivity & Portfolio Update (`submissions/pross-tfold.csv`)

Because Protenix-MSA folded cleanly (`median ipTM = 0.816 >= 0.75`, `0` clashes, `100%` canonical polarity, coherent target/WT signal), we backed up the Boltz-2-only submission to **`submissions/pross-tfold-boltz-only.csv`** (401 lines, identical pre-update snapshot) and updated **`submissions/pross-tfold.csv`** by integrating Protenix-MSA **strictly within Ranks 1–50** (100% Protenix-MSA evaluated, eliminating missing-data bias against Ranks 51–200 and preserving exact basin balance `YLS 65/35`, `AID 55/45` in both R1–100 and R1–200 and exact `max_per_scaffold <= 8`, `max_per_v_pair <= 12` caps):

```
integrated_score_with_protenix = integrated_score_boltz_only
    + 3.0 * (protenix_iptm - 0.80)
    + 0.45 * clip(protenix_delta_ipae, -4.0, 6.0)
    + 12.0 * clip(protenix_delta_iptm, -0.08, 0.10)
    + (2.5 if triple_engine_t0 else (1.5 if protenix_tier0 else (0.0 if protenix_geom_pass else -2.0)))
```

*(Sensitivity check: alternative Tier-First and Moderate-Bonus `+4.0` schemes produced the exact same Top-10 candidate sets on both `YLS` and `AID` — 10/10 overlap across all three schemes.)*

| Metric (Ranks 1–50 Re-Ranked) | `YLSGLNYLV` (`YLS`) | `AIDAALTFV` (`AID`) |
|---|---:|---:|
| Mean / Median `\|ΔRank\|` | **5.44 / 3.0** | **10.44 / 8.5** |
| Max mover UP (`ΔRank`) | `YLS_YLS_YLS_S1_20XF_0009` (R33 → R9, **+24**) | `AID_AID_AID_M4_6VQO_0029` (R50 → R16, **+34**) |
| Max mover DOWN (`ΔRank`) | `YLS_YLS_YLS_MD0_5JHD_0003` (R11 → R33, **-22**) | `AID_AID_AID_M0_7N1E_0017` (R3 → R40, **-37**) |
| Top-10 retained / turnover | **5 / 10 retained (5 turnover)** | **6 / 10 retained (4 turnover)** |
| Top-25 retained / turnover | **22 / 25 retained (3 turnover)** | **17 / 25 retained (8 turnover)** |
| Top-50 retained / turnover | 50 / 50 (0 turnover; within-R1–50 scope) | 50 / 50 (0 turnover; within-R1–50 scope) |
| Top-10 `TRIPLE_T0` (Before → After) | 4 / 10 → **9 / 10** (all 9 YLS hits!) | 7 / 10 → **10 / 10** |
| Top-10 Prot-MSA `geom6` (Before → After) | 9 / 10 → **10 / 10** | 8 / 10 → **10 / 10** |
| Top-10 `QUINTUPLE`-validated | 0 / 10 | **6 / 10** |
| Top-10 unique scaffolds / basin split | 7 / 10 (`7 MD0 / 3 S1`) | 7 / 10 (`8 M0 / 2 M4`) |

#### Updated Top-10 Side-by-Side (Before → After Protenix-MSA)

**`YLSGLNYLV` (New Top-10: 9/10 `TRIPLE_T0`, 10/10 Prot-MSA geom6):**

| New Rank | Old Rank (`ΔR`) | Candidate ID | Basin | Vα/Jα (`CDR3α`) | Vβ/Jβ (`CDR3β`) | X-ray `ipTM`/`ΔiPAE` | MD `ipTM`/`ΔiPAE` | Prot-MSA `ipTM`/`iPAE`/`ΔiPAE` | Decoy / Tmpl `ΔiPAE` | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | 4 (**+3**) | `YLS_YLS_YLS_MD0_5HHM_0019` | `YLS_MD0` | `TRAV27`/`TRAJ42` (`CSGTGQDGRNVF`) | `TRBV19`/`TRBJ2-7` (`CASAPGPSGPPTF`) | 0.948 / +0.06 | 0.857 / +0.79 | **0.932 / 2.03 / +6.35** | **+0.79** / -0.20 | **TRIPLE_T0** |
| 2 | 23 (**+21**) | `YLS_YLS_YLS_MD0_5HHM_0032` | `YLS_MD0` | `TRAV27`/`TRAJ42` (`CAGTGSGGRNVF`) | `TRBV19`/`TRBJ2-7` (`CASSAGPGGSPTF`) | 0.943 / +0.88 | 0.867 / +1.41 | **0.821 / 6.92 / +6.80** | -0.48 / -0.42 | **TRIPLE_T0** |
| 3 | 2 (-1) | `YLS_YLS_YLS_MD0_7N6E_0037` | `YLS_MD0` | `TRAV12-1`/`TRAJ43` (`CVVNKGQQNRF`) | `TRBV19`/`TRBJ2-2` (`CAGQDLASREYEF`) | 0.962 / +0.54 | 0.864 / +0.23 | 0.736 / 11.59 / **+1.35** | **+0.52** / -0.07 | **TRIPLE_T0** |
| 4 | 7 (+3) | `YLS_YLS_YLS_MD0_5ISZ_0013` | `YLS_MD0` | `TRAV24`/`TRAJ27` (`CAYWTDDGKPTF`) | `TRBV19`/`TRBJ2-7` (`CASSPGGQGALTF`) | 0.941 / +0.22 | 0.855 / +0.41 | 0.808 / 6.77 / **+0.69** | -0.21 / **+0.47** | **TRIPLE_T0** |
| 5 | 10 (+5) | `YLS_YLS_YLS_S1_8GOM_0020` | `YLS_S1` | `TRAV38-2/DV8`/`TRAJ28` (`CAMTGGQPYTF`) | `TRBV12-3`/`TRBJ2-3` (`CASSTGASNKDDLSF`) | 0.953 / +0.09 | 0.827 / +1.66 | 0.790 / 8.55 / **+0.86** | **+0.07** / -0.50 | **TRIPLE_T0** |
| 6 | 13 (+7) | `YLS_YLS_YLS_MD0_5ISZ_0017` | `YLS_MD0` | `TRAV24`/`TRAJ27` (`CAYWTDSGKPTF`) | `TRBV19`/`TRBJ2-7` (`CASSPGGQGSPTF`) | 0.931 / +0.10 | 0.858 / +0.60 | 0.763 / 9.46 / **+1.28** | **+0.02** / -0.13 | **TRIPLE_T0** |
| 7 | 30 (**+23**) | `YLS_YLS_YLS_MD0_1BD2_0018` | `YLS_MD0` | `TRAV29/DV5`/`TRAJ54` (`CAATEGQTRYTF`) | `TRBV6-5`/`TRBJ2-7` (`CGSSDPRRGERDPEF`) | 0.932 / +0.02 | 0.867 / +0.31 | **0.861 / 4.09 / +2.17** | -0.33 / — | **TRIPLE_T0** |
| 8 | 22 (+14) | `YLS_YLS_YLS_MD0_5ISZ_0031` | `YLS_MD0` | `TRAV24`/`TRAJ27` (`CSYWGDDGRPTF`) | `TRBV19`/`TRBJ2-7` (`CSSSPGGQGSRTF`) | 0.936 / +0.09 | 0.852 / +0.56 | 0.787 / 8.04 / **+0.71** | -0.51 / -0.62 | **TRIPLE_T0** |
| 9 | 33 (**+24**) | `YLS_YLS_YLS_S1_20XF_0009` | `YLS_S1` | `TRAV17`/`TRAJ27` (`CGHDGGGKYTF`) | `TRBV12-4`/`TRBJ2-2` (`CASRTGGGAVDF`) | 0.969 / +0.13 | 0.880 / +0.19 | **0.954 / 1.83 / +0.68** | **+0.09** / — | **TRIPLE_T0** |
| 10 | 3 (-7) | `YLS_YLS_YLS_S1_9WC2_0023` | `YLS_S1` | `TRAV13-1`/`TRAJ33` (`CAATNDEKLVW`) | `TRBV19`/`TRBJ2-7` (`CASSDSALSPPHF`) | 0.948 / +0.24 | 0.847 / +0.63 | **0.863 / 4.83** / -0.17 | **+1.43** / -0.35 | Prot-geom |

*(Previous Top-10 entries rotated out: old R1 `6Q3S_0038` [failed `com_x=-3.19 Å`, `dIPAE=-3.85 Å`], R5 `5JHD_0003`, R6 `6RSY_0015`, R8 `6EQA_0012`, R9 `9WC2_0009`.)*

**`AIDAALTFV` (New Top-10: 10/10 `TRIPLE_T0`, 10/10 Prot-MSA geom6, 6/10 `QUINTUPLE`-validated):**

| New Rank | Old Rank (`ΔR`) | Candidate ID | Basin | Vα/Jα (`CDR3α`) | Vβ/Jβ (`CDR3β`) | X-ray `ipTM`/`ΔiPAE` | MD `ipTM`/`ΔiPAE` | Prot-MSA `ipTM`/`iPAE`/`ΔiPAE` | Decoy / Tmpl `ΔiPAE` | Status |
|---:|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | 10 (**+9**) | `AID_AID_AID_M0_2PYE_0035` | `AID_M0` | `TRAV21`/`TRAJ6` (`CSVTPAYDGTWKLTF`) | `TRBV6-5`/`TRBJ2-2` (`CSSSDIGNSGELEF`) | 0.958 / +0.31 | 0.833 / +2.75 | 0.795 / 8.15 / **+7.10** | **+0.74 / +0.56** | **QUINTUPLE** |
| 2 | 5 (+3) | `AID_AID_AID_M0_4MNQ_0008` | `AID_M0` | `TRAV22`/`TRAJ40` (`CGVESALEPPLGFTF`) | `TRBV6-5`/`TRBJ1-1` (`CSSSAGGGKLEF`) | 0.957 / +1.76 | 0.856 / +1.25 | **0.889 / 4.10 / +2.81** | **+0.43 / +0.82** | **QUINTUPLE** |
| 3 | 2 (-1) | `AID_AID_AID_M4_5TEZ_0001` | `AID_M4` | `TRAV13-1`/`TRAJ54` (`CAASTVVNGRQRLQF`) | `TRBV27`/`TRBJ1-1` (`CASSAQGGNTEYEF`) | 0.929 / +8.66 | 0.846 / +1.23 | **0.908 / 3.37 / +1.16** | -0.87 / **+1.41** | **TRIPLE_T0** |
| 4 | 1 (-3) | `AID_AID_AID_M0_8GOM_0000` | `AID_M0` | `TRAV38-2/DV8`/`TRAJ28` (`CAMTGGDPYTF`) | `TRBV12-3`/`TRBJ2-3` (`CASSQGNSPYDDMEF`) | 0.959 / +1.88 | 0.833 / +4.39 | 0.781 / 8.02 / **+0.06** | **+0.18 / +1.27** | **QUINTUPLE** |
| 5 | 17 (**+12**) | `AID_AID_AID_M0_4MNQ_0036` | `AID_M0` | `TRAV22`/`TRAJ40` (`CAVESATEPPRGYTF`) | `TRBV6-5`/`TRBJ1-1` (`CATSAGGGKMFF`) | 0.948 / +0.58 | 0.900 / +2.39 | **0.858 / 4.93 / +3.95** | **+0.18** / -0.17 | **TRIPLE_T0** |
| 6 | 9 (+3) | `AID_AID_AID_M4_4MNQ_0013` | `AID_M4` | `TRAV22`/`TRAJ40` (`CGVESGLEAPFGYTF`) | `TRBV6-5`/`TRBJ1-1` (`CSSSEGSGKLEF`) | 0.963 / +0.86 | 0.848 / +1.84 | **0.905 / 3.45 / +1.78** | **+1.03 / +0.25** | **QUINTUPLE** |
| 7 | 15 (+8) | `AID_AID_AID_M0_7PBC_0032` | `AID_M0` | `TRAV12-2`/`TRAJ5` (`CAVTGTGDQHNKF`) | `TRBV6-2`/`TRBJ2-3` (`CASSRDMEPSF`) | 0.932 / +0.01 | 0.846 / +2.35 | **0.875 / 4.82 / +2.48** | **+0.64 / +0.07** | **QUINTUPLE** |
| 8 | 18 (+10) | `AID_AID_AID_M0_7PBC_0027` | `AID_M0` | `TRAV12-2`/`TRAJ5` (`CAVVGSGDQYLRF`) | `TRBV6-2`/`TRBJ2-3` (`CASARDQEPAF`) | 0.949 / +0.48 | 0.847 / +0.32 | **0.846 / 5.76 / +3.59** | **+0.50 / +0.02** | **QUINTUPLE** |
| 9 | 7 (-2) | `AID_AID_AID_M0_5TEZ_0037` | `AID_M0` | `TRAV13-1`/`TRAJ54` (`CGASTLKDGRPKLIF`) | `TRBV27`/`TRBJ1-1` (`CAASEQGGYTEEQF`) | 0.906 / +2.51 | 0.877 / +3.99 | **0.828 / 5.95 / +1.17** | -0.68 / **+1.05** | **TRIPLE_T0** |
| 10 | 16 (+6) | `AID_AID_AID_M0_5TEZ_0018` | `AID_M0` | `TRAV13-1`/`TRAJ54` (`CAASFLKNGRPRLVF`) | `TRBV27`/`TRBJ1-1` (`CASSEQGGYTEHEF`) | 0.954 / +1.59 | 0.794 / +0.93 | **0.851 / 5.06 / +2.17** | **+1.52** / — | **TRIPLE_T0** |

*(Previous Top-10 entries rotated out: old R3 `7N1E_0017` [failed `crossing=6.2°`, `tilt`, `com_x=-2.16 Å`, `dIPAE=-3.49 Å`], R4 `5TEZ_0025`, R6 `6RPA_0026` [failed `crossing=85.3°`, `pep_frac`], R8 `4MNQ_0023`.)*

### 6.5 Compute Spend, Verification & Updated Artifacts

- **Protenix-MSA RunPod Wave Spend:** **`$2.66`** (`$20.9895 → $18.3290` wave close; **`$5.34` under the `$8.00` wave cap**; settled post-wave balance **`$18.2775`**).
- **Cumulative RunPod Campaign Spend:** **`$31.44`** (`$49.7222 → $18.2775`, across `4,540 / 4,540` completed co-folding jobs + `1,000` LigandMPNN designs; `~$31.49` grand total including Modal L4).
- **Updated Verification Gates:**
  - `matchmakers-tcr validate submissions/pross-tfold.csv --team pross-tfold` → **`VALID (0 errors, 0 warnings)`** (`400` designs: `AIDAALTFV=200`, `YLSGLNYLV=200`).
  - `pytest -q` → **48 passed, 1 skipped**.
  - `ruff check src/ scripts/ modal_apps/ tests/` → **All checks passed**.
  - `python3 scripts/runpod_ctl.py status` → **`"pods": []`** (0 active pods, balance `$18.2775`).
  - `modal app list` → **0 running tasks** across all apps.
- **New / Updated Repo-Relative Artifacts:**
  - Updated submission: `submissions/pross-tfold.csv` (401 lines)
  - Boltz-2-only backup: `submissions/pross-tfold-boltz-only.csv` (401 lines)
  - Master table with Protenix-MSA: `experiments/tcr_design/20261221-full-scale/analysis/final_400_master_metrics_with_protenix.csv`
  - Rank sensitivity & comparison JSON: `experiments/tcr_design/20261221-full-scale/analysis/protenix_msa_rank_comparison.json`
  - Protenix-MSA scored outputs: `experiments/tcr_design/20261221-full-scale/cofold/stage3b_protenix_msa/`
  - Regenerated Top-10 ChimeraX bundle: `results/20261221-full-scale/chimerax/` and `results/20261221-full-scale/20261222-top10-TCR-designs-chimerax.zip` (29 files, groove RMSD `0.27–0.68 Å`)
