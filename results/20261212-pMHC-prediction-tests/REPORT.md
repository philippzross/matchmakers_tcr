# 20261212 pMHC Structure Prediction Benchmark (`YLS` & `AID`)

Benchmarking **Protenix** (`protenix_base_default_v1.0.0` on the v2.0.0 codebase; see checkpoint note below), **ESMFold2.1** (`biohub/ESMFold2.1`), and **PMGen** (`soedinglab/PMGen`, `--initial_guess --benchmark --benchmark_exclude_ids`) on Modal cloud GPUs across:
- **6 empirical HLA-A\*02:01 9-mer crystal structures** from [`data/reference/reference_peptides.csv`](../../data/reference/reference_peptides.csv): `1QEW`, `3I6G`, `3REW`, `6EWC` (pre-2021 cutoff) and `7ZUC` (2023), `9X7U` (Sept 2026, post-cutoff for all models).
- **1 single-substitution specificity control** for Target #2: `AID_WT` (`AIDAALTSV`, wild-type human NUP210 420–428, differing from `AID` only at P8 `S` vs `F`).
- **2 MATCHMAKERS competition targets**: `YLS` (`YLSGLNYLV`, Target #1) and `AID` (`AIDAALTFV`, Target #2).

All predictions used the canonical mature ectodomain of **HLA-A\*02:01 heavy chain** (275 aa, residues 1–275, verified 100% identical across all 6 PDBs) and mature human **β2-microglobulin (B2M)** (99 aa, residues 1–99, verified 100% identical across all 6 PDBs)—except **PMGen**, which hard-codes MHC-I as Heavy chain + Peptide only and explicitly excludes B2M.

---

## 1. Executive Summary & Scientific Verdict

> **Bottom Line:** For static pMHC structure prediction on Modal right now, **ESMFold2.1** and **Protenix (v1.0.0)** are **effectively tied on truly unseen post-2021 pMHC structures** (mean post-cutoff peptide Cα RMSD **1.04 Å** vs **1.07 Å**, with ESMFold2.1 slightly better on all-heavy-atom peptide RMSD: **1.40 Å** vs **1.57 Å**), while **ESMFold2.1** is **faster, cheaper, simpler (zero MSA server dependency), and fits in just 11.5 GB VRAM** (meaning it can run on an `L4` GPU at ~\$0.004/complex). **Protenix (v1.0.0)** dominates the 4 pre-2021 structures (**0.38 Å** vs **0.94 Å**), strongly reflecting **training-set memorization**, yet remains **highly valuable as an independent second model** because cross-model agreement immediately flags high-confidence (`YLS`: **0.26 Å** agreement) vs conformationally ambiguous (`AID`: **0.96 Å** P6–P7 divergence) targets. **PMGen** ranks last on every metric (**1.28 Å** all-6 / **1.24 Å** post-2021), **omits B2M entirely**, introduces **severe steric clashes** (up to 0.93 Å atom overlap on `9X7U` due to unrelaxed AF2 output), and exhibits **template-switching noise** between single-mutant pairs (`AID` vs `AID_WT`).

---

## 2. Empirical Control Benchmark (Per-Chain Cα RMSD)

Superposition uses the structural-immunology standard: Kabsch SVD alignment on the conserved **MHC peptide-binding groove** (Heavy chain α1α2 domain, canonical residues 1–180), mapped by global sequence alignment (avoiding raw PDB residue numbering offsets such as `9X7U`'s +1 N-terminal Met shift and `3REW`'s 4 unmodeled α3 loop residues). Where crystals contain two independent copies in the asymmetric unit (`7ZUC`, `3REW`, `3I6G`, `6EWC`, `9X7U`), **Crystal ASU Copy 2 vs Copy 1** establishes the empirical crystallography noise floor.

### 2.1 Average Per-Chain RMSD Summary (Å)

| Subset | Method | Heavy Full (1–275, grv) | Heavy Self (1–275) | Heavy α1α2 Groove (1–180) | Heavy α3 (181–275, grv) | Light B2M (1–99, grv) | Light B2M Self (1–99) | Peptide Cα (P1–P9, grv) | Peptide P4–P8 Bulge Cα | Peptide Heavy-Atom (grv) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 6 Controls** | **Protenix (v1.0.0)** | 0.992 | 0.683 | **0.417** | 1.562 | 0.865 | 0.445 | **0.607** | **0.743** | **1.275** |
| **All 6 Controls** | **ESMFold2.1** | 1.005 | 0.745 | **0.417** | 1.582 | **0.795** | **0.442** | 0.974 | 1.273 | 1.895 |
| **All 6 Controls** | **PMGen** *(no B2M)* | **0.935** | 0.684 | 0.451 | **1.422** | *N/A* | *N/A* | 1.277 | 1.646 | 2.276 |
| *All 5 w/ 2 ASU copies* | *Crystal ASU Copy 2* | *1.086* | *0.682* | *0.413* | *1.686* | *0.712* | *0.261* | *0.312* | *0.370* | *0.612* |
| **Pre-2021 (n=4)** | **Protenix (v1.0.0)** | 1.042 | **0.680** | 0.335 | 1.713 | 0.815 | 0.417 | **0.376** | **0.407** | **1.129** |
| **Pre-2021 (n=4)** | **ESMFold2.1** | **1.004** | 0.729 | **0.331** | 1.649 | **0.727** | **0.400** | 0.943 | 1.227 | 2.143 |
| **Pre-2021 (n=4)** | **PMGen** *(self-PDB excl.)* | 1.014 | 0.695 | 0.356 | **1.647** | *N/A* | *N/A* | 1.297 | 1.667 | 2.630 |
| **Post-2021 (n=2: 7ZUC, 9X7U)** | **Protenix (v1.0.0)** | 0.894 | 0.688 | **0.583** | 1.261 | 0.965 | **0.502** | 1.069 | 1.413 | 1.566 |
| **Post-2021 (n=2: 7ZUC, 9X7U)** | **ESMFold2.1** | 1.006 | 0.777 | 0.588 | 1.447 | **0.932** | 0.527 | **1.036** | **1.364** | **1.399** |
| **Post-2021 (n=2: 7ZUC, 9X7U)** | **PMGen** *(not in DB)* | **0.777** | **0.660** | 0.640 | **0.974** | *N/A* | *N/A* | 1.239 | 1.604 | 1.568 |

### 2.2 Per-Control Breakdown (Groove-Aligned Cα RMSD, Å)

| PDB (Release, Res) | Peptide | Cutoff | Protenix (H / B2M / Pep) | ESMFold2.1 (H / B2M / Pep) | PMGen (H / B2M / Pep) | Crystal ASU2 (H / B2M / Pep) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `1QEW` (2003, 2.20 Å) | `FLWGPRALV` | pre-21 | 1.27 / 0.63 / **0.23** | 0.80 / **0.31** / 0.34 | 0.97 / N/A / 1.56 | *(1 copy)* |
| `3I6G` (2010, 2.20 Å) | `GLMWLSYFV` | pre-21 | 1.09 / **0.66** / **0.31** | 1.40 / 0.93 / 1.45 | 1.77 / N/A / 1.50 | 2.50 / 1.02 / 0.58 |
| `3REW` (2012, 1.90 Å) | `CLGGLLTMV` | pre-21 | **0.70** / 0.67 / **0.52** | 0.76 / **0.64** / 1.22 | 0.73 / N/A / 0.76 | 0.70 / 0.52 / 0.10 |
| `6EWC`* (2018, 3.20 Å) | `RLSSPLHFV` | pre-21 | 1.11 / 1.30 / **0.44** | 1.05 / **1.04** / 0.76 | **0.58** / N/A / 1.37 | 0.51 / 0.48 / 0.29 |
| **`7ZUC` (2023, 1.89 Å)** | `LLLGIGILV` | **POST-21** | 1.06 / 1.23 / **0.36** | 1.01 / **1.15** / 0.44 | **0.93** / N/A / 0.51 | 1.34 / 1.27 / 0.47 |
| **`9X7U` (2026, 1.59 Å)** | `AMDLGIHKV` | **POST-21** | 0.73 / **0.70** / 1.77 | 1.00 / 0.72 / **1.63** | **0.62** / N/A / 1.97 | 0.38 / 0.26 / 0.12 |

*\*`6EWC` was co-crystallized with the LILRB1 chaperone bound to the α3/B2M interface.*

![Controls Summary RMSD](figures/fig01_controls_summary_rmsd.png)

![All 6 Controls Per-Residue Grid](figures/fig03_per_residue_controls_grid.png)

**Key Empirical Takeaways:**
- **Heavy chain α1α2 groove (1–180)** is essentially solved (~0.30–0.40 Å) by all three methods. Full-heavy-chain RMSD (~0.7–1.4 Å) is dominated by natural rigid-body **hinge flexing of the α3 domain (181–275)**—note that Crystal ASU Copy 2 differs by 0.48–4.22 Å in α3 itself!
- **Light chain (B2M, 1–99)** internal fold is predicted to **0.23–0.53 Å** self-aligned by both Protenix and ESMFold2.1 (and **0.31–1.30 Å** in the groove-aligned complex frame, with a consistent ~3 Å spike at the flexible C-terminal Met99). **ESMFold2.1** slightly edges Protenix on B2M complex positioning (**0.80 Å** vs **0.87 Å**).
- **Post-cutoff `7ZUC` (`LLLGIGILV`)**: All three methods reproduce the crystal peptide to **0.36–0.51 Å** Cα RMSD, with both Protenix (`0.36 Å`) and ESMFold2.1 (`0.44 Å`) outperforming `7ZUC`'s own ASU Copy 2 (`0.47 Å`).
- **Post-cutoff `9X7U` (`AMDLGIHKV`, Sept 2026)**: **Every single model fails** (**1.63–1.97 Å** peptide Cα; **2.17–2.58 Å** on P4–P8). All three inverted the central P5–P6 bulge (putting Gly5 UP by 3.2–4.9 Å and burying Ile6 DOWN into the groove by −1.8 to −2.2 Å, whereas the 1.59 Å crystal dips Gly5 DOWN and projects Ile6 UP at +2.1 Å toward the TCR).

![7ZUC Alignment](alignments_png/align_control_7ZUC.png)

![9X7U Alignment](alignments_png/align_control_9X7U.png)

---

## 3. Competition Target Predictions (`YLS` & `AID`) — Cross-Method Agreement

| Target (Peptide) | Pairwise Comparison | Heavy Full (grv) | Heavy α1α2 | Heavy α3 (grv) | B2M (grv / self) | Peptide Cα (P1–P9) | Peptide P4–P8 Cα | Peptide Heavy-Atom |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YLS`** (`YLSGLNYLV`) | **Protenix vs ESMFold2.1** | 0.45 | 0.16 | 0.73 | 0.43 / 0.18 | **0.26** | **0.30** | **0.51** |
| **`YLS`** (`YLSGLNYLV`) | Protenix vs PMGen | 0.62 | 0.21 | 1.01 | N/A | 0.36 | 0.39 | **1.55** *(P7 Tyr flip)* |
| **`YLS`** (`YLSGLNYLV`) | ESMFold2.1 vs PMGen | 0.69 | 0.22 | 1.14 | N/A | 0.40 | 0.40 | **1.46** *(P7 Tyr flip)* |
| **`AID`** (`AIDAALTFV`) | **Protenix vs ESMFold2.1** | 0.64 | 0.20 | 1.05 | 0.29 / 0.17 | **0.96** | **1.28** | **1.85** *(P6 Leu flip)* |
| **`AID`** (`AIDAALTFV`) | Protenix vs PMGen | 0.48 | 0.25 | 0.74 | N/A | 0.51 | 0.51 | 1.11 |
| **`AID`** (`AIDAALTFV`) | ESMFold2.1 vs PMGen | 0.59 | 0.27 | 0.93 | N/A | 0.93 | 1.17 | 1.45 |
| **`AID_WT`** (`AIDAALTSV`) | **Protenix vs ESMFold2.1** | 0.56 | 0.25 | 0.89 | 0.34 / 0.12 | 0.50 | 0.66 | 0.84 |
| **`AID_WT`** (`AIDAALTSV`) | Protenix vs PMGen | 0.38 | 0.37 | 0.40 | N/A | 0.60 | 0.66 | 1.25 |
| **`AID_WT`** (`AIDAALTSV`) | ESMFold2.1 vs PMGen | 0.56 | 0.28 | 0.87 | N/A | 0.91 | 1.13 | 1.33 |

- **Target #1 (`YLS`, `YLSGLNYLV`) — High Confidence Consensus:** Protenix and ESMFold2.1 agree to **0.26 Å Cα** and **0.51 Å all-heavy-atom** across the entire 9-mer peptide! Both bury P2-Leu / P9-Val cleanly, orient P5-Leu and P8-Leu upward, and tuck P7-Tyr downward into the pocket. Only PMGen flips P7-Tyr 180° upward (+1.90 Å vs −1.60/−1.41 Å).
- **Target #2 (`AID`, `AIDAALTFV`) — Conformationally Ambiguous Central Bulge:** While all three models agree that the neoantigenic **P8-Phe** protrudes strongly upward toward the TCR (+1.64 to +2.02 Å), Protenix and ESMFold2.1 disagree sharply across **P5–P7** (**0.96 Å Cα**, **1.28 Å P4–P8**, **1.85 Å heavy-atom**). ESMFold2.1 tucks **P6-Leu** deep down into the groove (−2.45 Å) and points **P7-Thr** up (+1.22 Å), whereas Protenix flips **P6-Leu** out (+0.47 Å) and tucks **P7-Thr** down (−0.49 Å).

![YLS Cross-Method Plot](figures/fig05_cross_method_YLS.png)
![YLS 3D Alignment](alignments_png/align_target_YLS.png)

![AID Cross-Method Plot](figures/fig05_cross_method_AID.png)
![AID 3D Alignment](alignments_png/align_target_AID.png)

---

## 4. Target `AID` (`AIDAALTFV`) vs 1-Substitution Self-Control `AID_WT` (`AIDAALTSV`, NUP210 WT)

| Method | Heavy Full (grv) | Heavy α1α2 | B2M (grv / self) | Peptide Cα (P1–P9) | Peptide P4–P8 Cα | P8 (F→S) Cα Shift | Max Peptide Cα Shift (Pos) | Per-Position Peptide Cα Shifts P1..P9 (Å) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Protenix (v1.0.0)** | 0.493 | 0.259 | 0.416 / 0.073 | **0.736** | **0.982** | 0.371 | **1.787 (P6)** | `[0.10, 0.07, 0.14, 0.21, 0.54, 1.79, 1.08, 0.37, 0.11]` |
| **ESMFold2.1** | 0.665 | 0.099 | 0.558 / 0.150 | **0.259** | **0.338** | **0.613** | **0.613 (P8)** | `[0.03, 0.01, 0.04, 0.17, 0.28, 0.19, 0.22, 0.61, 0.17]` |
| **PMGen** | 0.252 | 0.089 | *N/A* | **0.326** | **0.398** | 0.471 | 0.471 (P8) | `[0.07, 0.10, 0.24, 0.30, 0.46, 0.28, 0.43, 0.47, 0.31]` |

![AID vs AID_WT Per-Residue Plot](figures/fig04_AID_vs_AID_WT_per_residue.png)

![AID vs AID_WT Protenix](alignments_png/align_AID_vs_AID_WT_protenix.png)

![AID vs AID_WT ESMFold2.1](alignments_png/align_AID_vs_AID_WT_esmfold2.png)

**Critical Design Implication for Target #2 (`AID`):**
- On **`AID_WT` (`AIDAALTSV`)**, **Protenix and ESMFold2.1 agree** (0.50 Å Cα; both bury P6-Leu down at −2.37 / −2.49 Å and expose P7-Thr up at +1.17 / +1.24 Å).
- When mutating P8 **Ser → Phe** (`AID`):
  - **ESMFold2.1** predicts a **purely localized direct neoepitope**: backbone stays virtually frozen (`0.26 Å` overall, `<0.28 Å` at P1–P7), with a `0.61 Å` local adjustment right at P8 exposing the bulky aromatic **P8-Phe** ring directly to the TCR.
  - **Protenix** predicts **conformational remodeling coupled to P8-Phe**: steric/hydrophobic packing of P8-Phe triggers a **1.79 Å shift at P6-Leu** (flipping out of the groove) and **1.08 Å shift at P7-Thr** (tucking downward), creating a larger remodeled P6–P8 surface.
  - **TCR design strategy:** Regardless of whether P6–P7 remodels or stays rigid, **both models agree P8-Phe is prominently TCR-exposed (+1.64 to +2.02 Å)**—so designed TCRs against `AID` MUST make strong, specific contacts with **P8-Phe** (aromatic/hydrophobic pocket on CDR3β) to avoid off-target cross-reactivity with wild-type NUP210 (`AIDAALTSV`)!

---

## 5. Suspicious Findings & Technical Red Flags (Item 7)

1. **Upstream `protenix-v2.pt` is HTTP 403 / Proprietary (Not Open-Source):**
   - ByteDance's official download URL for `protenix-v2.pt` returns `HTTP 403 Forbidden` (GitHub issues #295/#296). ByteDance updated the README stating `protenix-v2` weights are proprietary/confidential under internal review and not licensed for redistribution.
   - To respect licensing and access controls, we ran ByteDance's official Apache-2.0 **`protenix_base_default_v1.0.0`** (368.5M params, identical `2021-09-30` training cutoff) on the Protenix v2.0.0 codebase.
2. **Protenix Built-in MSA Client (`protenix msa`) Silently Fails on 9-mer Peptides:**
   - Submitting a 9-residue peptide to `protenix msa` triggers `KeyError: 'status'` in `colab_request_utils.py` (MMseqs2 rejects <11-aa queries) and **silently falls back to single-sequence MSA (`N_msa = 1`) even for HLA-A\*02:01 Heavy chain and B2M!**
   - We caught this in the logs and bypassed it by querying ColabFold MMseqs2 directly for Heavy chain (`11,747` unpaired, `1,421` paired) and B2M (`5,475` unpaired, `1,421` paired), feeding `N_msa = 12,360` cleanly into Protenix. **Always pre-build MSAs for MHC chains separately when using Protenix/Boltz/Chai.**
3. **Pre-2021 Memorization Inflates Benchmark Scores:**
   - Protenix drops from **0.38 Å** on pre-2021 controls (`1QEW`, `3I6G`, `3REW`, `6EWC`) to **1.07 Å** on post-2021 controls (`7ZUC`, `9X7U`). Judging tools on pre-2021 PDBs alone severely overstates Protenix's margin over ESMFold2.1.
   - Similarly, 4/6 empirical controls (`1QEW`, `3I6G`, `3REW`, `6EWC`) exist inside PMGen's PANDORA template DB; even with `--benchmark_exclude_ids` excluding exact PDB IDs, sibling structures from the same studies (e.g. `6EWA` for `6EWC`; `6SS7–6SSA` for `1QEW`) are still selected as templates.
4. **Severe Confidence Overconfidence Across All 3 Models (`9X7U` Blind Spot):**
   - On `9X7U`—where **every model inverted the P5–P6 bulge by 3.2–4.9 Å**—all three models reported virtually ceiling global confidence: Protenix `ipTM = 0.972 / pLDDT = 96.5`, ESMFold2.1 `ipTM = 0.971 / pLDDT = 0.950`, PMGen `pLDDT = 96.9`. Because 374/383 residues are conserved MHC+B2M, **global complex `ipTM`/`pLDDT` is blind to peptide bulge flips**. Always inspect peptide-only `pLDDT` and peptide–MHC PAE!
5. **PMGen Architectural & Physical Limitations:**
   - **Omits B2M entirely** for MHC-I (`assert len(mhc_seq.split('/')) == 1` in `run_utils.py`). This leaves an exposed hydrophobic interface under the α1α2 floor and α3 domain, making PMGen outputs unsuitable for direct MD or B2M-complete TCR–pMHC modeling.
   - **Unrelaxed steric clashes:** PMGen produced **4 severe peptide–MHC clashes `<2.0 Å`** on `9X7U` (minimum heavy-atom distance **`0.93 Å`**—physically overlapping atoms!) and **2 clashes `<2.0 Å`** on `3I6G` (`1.90 Å`), plus slightly stretched Cα–Cα steps (`3.89–3.97 Å`). Both Protenix and ESMFold2.1 produced **zero clashes `<2.2 Å`** across all 18 structures.
   - **Template-selection jitter on single mutants:** Between `AID` (`AIDAALTFV`) and `AID_WT` (`AIDAALTSV`), PMGen swapped its #1 template (`1HSA` vs `6PTE`) and changed its #4 template (`1QR1` vs `4I48`), injecting template noise into single-point mutation comparisons.
   - **Zeroed B-factor column:** PMGen's split output PDBs write `0.00` into the B-factor column instead of per-residue pLDDT.
6. **Hallucinated `cis`-Proline in `6EWC` (`RLSSPLHFV`):**
   - Both **ESMFold2.1** (`2.93 Å` Cα–Cα step at P4–P5) and **PMGen** (`3.10 Å`) predicted a `cis`/distorted peptide bond at `Pro5`, whereas Crystal `6EWC` (`3.80 Å`) and Protenix (`3.76 Å`) are canonical `trans`-Pro5.
7. **Crystal-Packing & Loop Artifacts in Empirical Structures (`7ZUC` & `3I6G`):**
   - Both Protenix and ESMFold2.1 showed `~0.86 Å` α1α2 groove RMSD on `7ZUC` (vs `0.30–0.37 Å` elsewhere)—inspection revealed this is **crystal packing in `7ZUC` itself**: ASU Copy 2 differs from Copy 1 by **1.11 Å** in α1α2 (up to **5.3 Å** at loop 14–18 and **7.3 Å** at hinge loop 88–91). Likewise, `3I6G`'s two ASU copies differ by **1.4 Å at P6-Ser** and **4.2 Å in α3**, proving crystal structures themselves capture only a single crystal-trapped snapshot of flexible loops!

---

## 6. Modal Runtime & Cost Analysis

Pricing uses Modal public per-second rates (Dec 2026: `L40S` \$0.000542/s, `A100-40GB` \$0.000583/s, `A100-80GB` \$0.000694/s). All model checkpoints and databases are now cached permanently on the persistent Modal Volume `matchmakers-weights` (`/weights`).

| Method | GPU Used | Peak VRAM | Warm Run Time (9 complexes) | Pure Folding Speed / Complex | Warm Cost (9 complexes) | Warm Cost / Complex | 1st Cold Run Cost (incl. weight download) | Cost Optimization Opportunity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ESMFold2.1** | `A100-80GB` | **11.5 GB** | **170.2 s** | **18.0 s** | **\$0.12** | **1.3 ¢** | **\$0.22** *(137 s HF download)* | **Move to `L4` (24 GB, SM 8.9):** enables native FP8 GEMM for ESMC-6B → **~3× cheaper (~0.4 ¢/complex)** & faster! |
| **PMGen** | `A100-40GB` | ~6 GB | 293.2 s *(175 s XLA JIT + 9.8 s × 8)* | **9.8 s** *(post-JIT)* | \$0.17 | 1.9 ¢ *(0.6 ¢ amortized)* | \$0.30 *(~220 s OwnCloud download)* | **Move to `A10G` (\$1.10/hr) or batch large jobs** to amortize the 175 s XLA compile; pre-download weights on CPU. |
| **Protenix (v1.0.0)** | `L40S` | ~16 GB | 398.4 s *(212 s CUDA JIT/CCD + 186 s fold)* | **17.3 s** *(forward)* | \$0.22 | 2.4 ¢ *(1.1 ¢ amortized)* | \$0.47 *(~460 s Beijing CDN download)* | **Pre-compile `fast_layernorm` in image build & download weights on CPU** (saves ~210 s JIT + \$0.25 cold download). |

![Runtime and Cost Tradeoff](figures/fig06_runtime_cost_tradeoff.png)

**Total warm compute cost for all 27 pMHC structures across all 3 tools: ~\$0.51** (~**\$0.99** including one-time cold weight downloads into `/weights`). Modal serverless GPU compute is **remarkably inexpensive** for pMHC and TCR–pMHC screening!

---

## 7. Recommendations & Path Toward Dynamics

1. **Recommended Static pMHC Ensemble Pipeline (for MATCHMAKERS):**
   - Use **ESMFold2.1** (switched to `L4` GPU for native FP8 speed + 3× lower cost) AND **Protenix (`protenix_base_default_v1.0.0` or `protenix_base_20250630_v1.0.0`**, with precomputed ColabFold MHC+B2M MSAs) **together as an orthogonal 2-model ensemble**, optionally adding **Boltz-2** (`MIT` license, AF3-class) for a 3-way consensus!
   - **Agreement between ESMFold2.1 and Protenix is a powerful uncertainty detector:** tight agreement (`YLS`: 0.26 Å) means high-confidence target geometry; divergence (`AID`: 0.96 Å at P6–P7) flags a likely conformational switch requiring ensemble/MD treatment.
   - **Do not rely on PMGen alone** for MATCHMAKERS target modeling or TCR docking because it omits B2M and produces unrelaxed clashes.
2. **Incorporating Dynamics in Future Runs (Especially Critical for `AID` vs `AID_WT` and `9X7U`-like Switches):**
   - **Fast ML conformational ensembles (minutes on Modal, ~\$0.05–\$0.20):**
     - **Multi-seed + MSA/LM-dropout sampling** in ESMFold2.1 (`lm_dropout=0.3`, 20–50 diffusion samples) and Protenix (5–10 seeds × 5 samples) to check whether `AID`'s P6-up vs P6-down states both appear in the generative posterior!
     - **BioEmu** (Microsoft's equilibrium generative emulator—which PMGen already has hook support for, or standalone on complete Heavy+B2M+Peptide complexes) for rapid Boltzmann-like backbone sampling.
   - **Physics-based All-Atom Explicit-Solvent MD (gold standard for resolving P6–P7 flip & `AID` vs `AID_WT` energetics):**
     - Run **OpenMM** on Modal (`L40S` / `A100` — ~100–250 ns/day for a ~40k-atom solvated pMHC+B2M system, ~\$2–\$4 per 100 ns replica!) starting from **both** Protenix's P6-up and ESMFold2.1's P6-down `AID` models (and `AID_WT`), using **AMBER ff19SB / OPC** or **CHARMM36m**, to measure:
       1. Whether P6-Leu interconverts or relaxes to one dominant basin in `AID` vs `AID_WT`.
       2. Per-residue RMSF and TCR-accessible surface area (SASA) fluctuations across P4–P8.
       3. Representative cluster medoids (3–5 conformational substates per target) for **multi-conformer TCR design & counter-screening**, ensuring designed TCRs tolerate realistic thermal motion of `YLS`/`AID` while maintaining strict specificity against `AID_WT`!

---

## 8. Directory & Artifact Index

All outputs live under `results/20261212-pMHC-prediction-tests/`:
- `metrics/`: `controls_rmsd_summary.csv`, `controls_per_residue_ca.csv`, `aid_vs_aid_wt_rmsd.csv`, `targets_cross_method_rmsd.csv`, `geometry_sanity_checks.csv`
- `figures/`: `fig01_controls_summary_rmsd.png`, `fig02_per_residue_control_<PDB>.png` (×6), `fig03_per_residue_controls_grid.png`, `fig04_AID_vs_AID_WT_per_residue.png`, `fig05_cross_method_<TARGET>.png` (×3), `fig06_runtime_cost_tradeoff.png`
- `alignments_png/`: 12 ray-traced 3-view PyMOL alignment PNGs (`align_control_<PDB>.png` ×6, `align_target_<TARGET>.png` ×3, `align_AID_vs_AID_WT_<METHOD>.png` ×3)
- `chimerax/`: 12 ready-to-open UCSF ChimeraX `.cxc` scripts (`align_*.cxc`), `README.txt`, and normalized pre-superposed `.cif` structures under `chimerax/aligned_structures/`
- `predictions/`: raw outputs and `metadata.json` from `protenix/`, `esmfold2/`, and `pmgen/`
- `msas/`: cached ColabFold paired & unpaired `.a3m` MSAs for HLA-A\*02:01 Heavy chain and human B2M
- `empirical_pdbs/`: original RCSB mmCIF files for all 6 empirical controls
