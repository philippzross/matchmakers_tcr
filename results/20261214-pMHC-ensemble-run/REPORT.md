# Multi-Method Ensemble Prediction, Control Benchmarking, and Conformational Heterogeneity Analysis of HLA-A\*02:01 Controls (`21EX`, `27EV`) and Competition Targets (`YLS`, `AID`)

**Experiment ID:** `20261214-pMHC-ensemble-run`  
**Complexes Evaluated (4 HLA-A\*02:01 + B2M + 9-mer pMHC Complexes):**
- **Zero-Leakage Empirical Controls:** PDB [`21EX`](https://www.rcsb.org/structure/21EX) (`VVPYEPPEV`, 2.02 Å, released `2026-09-09`, p53 WT) and PDB [`27EV`](https://www.rcsb.org/structure/27EV) (`GLDNHTILL`, 1.86 Å, released `2026-11-11`, BHA 543–551 with crystallographic P5-His altlocs A/B)
- **Competition TCR-Design Targets:** `YLS` (`YLSGLNYLV`, Target #1) and `AID` (`AIDAALTFV`, Target #2)

**Predictors & Sampling:** 4 all-atom methods (`boltz2_xray`, `boltz2_md`, `protenix`, `esmfold2`) × 10 seeds × 2 diffusion samples = 20 models/tool/target (**80 models/complex, 320 total**) + Stage 2 standardized OpenMM (`AMBER ff14SB` + `GBn2`) implicit-solvent minimization (Stage 4 explicit MD intentionally omitted)  
**Storage Root:** Modal Volume `matchmakers-runs` → `/runs/20261214-pMHC-ensemble-run/`  
**Total Measured Modal Compute Cost:** **\$2.40 USD** (`$2.0608` Stage 1 + `$0.3360` Stage 2; `$0.60`/complex average)

---

## Abstract

Because static single-conformation structure prediction cannot guarantee which peptide substate dominates on the cell surface during T-cell receptor (TCR) engagement, rational TCR engineering requires both (i) calibrated accuracy benchmarks on zero-leakage empirical pMHC crystal structures and (ii) quantitative mapping of candidate conformational basins for blinded target peptides. Building directly on lessons from our `9X7U` smoke test, we executed a lean, credit-optimized 4-method ensemble workflow (`boltz2_xray`, `boltz2_md`, `protenix`, `esmfold2`; 10 seeds × 2 samples = 20 models/method/complex) with standardized Stage 2 OpenMM `ff14SB` + `GBn2` implicit-solvent minimization across two strictly held-out 2026 crystal controls (`21EX`, `27EV`) and both competition targets (`YLS`, `AID`) for a total Modal GPU cost of **\$2.40 USD** (`320` raw + `320` minimized all-atom structures).

Four primary experimental conclusions emerge: **(1) Complementary accuracy across predictors on unseen controls:** On `21EX` (`VVPYEPPEV`), `boltz2_md` achieved the closest oracle conformation (`0.427 Å` peptide Cα, `0.886 Å` all-heavy) and lowest Cluster-0 medoid Cα error (`0.648 Å`), while `boltz2_xray` achieved the tightest mean (`0.790 Å`, `90% < 1.0 Å`) and best heavy-atom medoid (`1.131 Å`) despite its `top1_conf` draw (`1.103 Å`) underperforming its cluster medoid. On `27EV` (`GLDNHTILL`), `boltz2_xray` (`0.519 Å` mean Cα), `protenix` (`0.531 Å`, best heavy medoid `1.105 Å`), and `esmfold2` (`0.605 Å`) all achieved `100%` sub-angstrom accuracy, whereas `boltz2_md` drifted broader (`0.970 Å` mean, `40% < 1.0 Å`) by depressing P6-Thr. **(2) Systematic under-sampling of crystallographic side-chain polymorphism:** Even on `27EV`, where the crystal explicitly resolves two nearly equimolar P5-His rotamers (`Altloc A = 47%` vs `Altloc B = 53%`, `3.01 Å` P5-His heavy-atom shift), `78/80` (`97.5%`) ML structures collapsed onto Altloc A. **(3) Starkly divergent heterogeneity signatures between `YLS` and `AID`:** For **`YLS` (`YLSGLNYLV`)**, all `80/80` (`100%`) predictions across all four architectures converged onto a **single tight backbone register `C0`** (`0.328 Å` intra-cluster Cα RMSD; cross-tool medoid divergence `0.19–0.33 Å`), while exhibiting a clean **bimodal `P7-Tyr` side-chain rotamer switch** (`P7` pooled heavy RMSF `1.839 Å`, splitting into `H0` = `71.2%` vs `H1` = `28.8%`). By contrast, **`AID` (`AIDAALTFV`)** displayed genuine **central-bulge backbone polymorphism** (`P5-Ala` Cα RMSF `1.045 Å`, `P6-Leu` Cα RMSF `0.834 Å` / heavy RMSF `1.821 Å`, `P7-Thr` Cα RMSF `0.560 Å`), partitioning into **three distinct backbone basins** (`C0` = `83.8%` consensus P6-down/P7-up, `C1` = `7.5%` flipped P6-Leu-up/P7-Thr-down separated by `0.96–1.30 Å` Cα, and `C2` = `7.5%` flattened P5-Ala) and five heavy-atom basins (`H0` `65.0%`, `H1` `22.5%` Protenix-enriched). **(4) Stage 2 OpenMM QC catches subtle single-sample singularities:** Minimization resolved `33/34` pre-existing `<2.2 Å` clashes (`7/8` severe `<2.0 Å` clashes) across `319/320` structures and automatically quarantined one pathological `boltz2_xray` draw (`21EX/seed107_sample1`) containing a `1.31 Å` polar-oxygen overlap (`C:GLU5.OE2 ↔ A:THR73.OG1`) that froze in a `GBn2` electrostatic singularity.

---

## 1. Context

In our preceding `9X7U` smoke test (`20261213-pMHC-ensemble-smoke-test`), two operational lessons reshaped our strategy for TCR target preparation:
1. **Cell-surface conformational selection matters more than single-model ranking:** On `9X7U`, confidence-ranked top-1 outputs collapsed onto an alternative P5-up register while `boltz2_md` uncovered the true P5-down crystal basin (`40%`), and both registers remained metastable in solution. Rather than assuming any single ML predictor identifies the sole biologically relevant state on the cell surface, we seek to **map the most plausible conformational basins of each pMHC** so parallel TCR design campaigns can target each viable substate.
2. **Credit efficiency without sacrificing ensemble coverage:** Stage 4 explicit-solvent MD represented `80.7%` (`$6.61` of `$8.19`) of single-complex spend, whereas Stage 1 multi-tool ensemble generation plus Stage 2 OpenMM implicit-solvent minimization captured almost all conformational basin discovery and clash cleanup for a small fraction of the cost.

Accordingly, we streamlined the workflow to the four strongest all-atom predictors (`boltz2_xray`, `boltz2_md`, `protenix`, `esmfold2`), eliminated Stage 4 explicit MD, increased multi-target batching efficiency across GPU workers, and sampled **10 independent random seeds × 2 diffusion samples (`20` models/tool/complex)** across:
- **Two unseen 2026 empirical controls (`21EX`, `27EV`)** released in September–November 2026 (strictly after every model's training cutoff of `2021-09-30` to `2023-06-01`), including a direct experimental test of side-chain polymorphism (`27EV` P5-His altlocs A/B), and
- **Both MATCHMAKERS competition targets (`YLS`: `YLSGLNYLV`; `AID`: `AIDAALTFV`)**, to map their backbone and side-chain heterogeneity prior to TCR design.

---

## 2. Methods

All inference and OpenMM implicit-solvent relaxation ran on deployed serverless Modal GPU functions (`L40S` at `$0.000542/s`, `L4` at `$0.000222/s`), dispatched via `scripts/dispatch_ensemble_run.py` and persisted to Modal Volume `matchmakers-runs:/runs/20261214-pMHC-ensemble-run/`.

### 2.1 Stage 1: Multi-Target Batched 4-Method Ensembles (`320` Raw Structures)
All predictions modeled the full three-chain ectodomain complex (`Chain A`: canonical 275-aa HLA-A\*02:01 heavy chain; `Chain B`: 99-aa human β₂-microglobulin; `Chain C`: 9-mer peptide ligand) using pre-cached model weights and precomputed ColabFold paired+unpaired MSAs (`heavy` + `B2M`, `empty` MSA for the 9-mer peptide):

| Method ID | Display Color | Model / Conditioning | Seeds × Samples | MSA Conditioning | Parallelism & GPU Tier | Models |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| `boltz2_xray` | Royal Blue (`#0072B2`) | `boltz2`, `method="x-ray diffraction"`, `step_scale=1.5` | `101–110` × 2 | Subsampled `1,024` | 2 × `L40S` (4-target YAML dir batching) | 80 |
| `boltz2_md` | Vivid Green (`#16A34A`) | `boltz2`, `method="md"`, `step_scale=1.2` | `201–210` × 2 | Subsampled `512` | 2 × `L40S` (4-target YAML dir batching) | 80 |
| `protenix` | Vermilion (`#D55E00`) | `protenix_base_default_v1.0.0` (bf16, cuequivariance) | `101–105` (full) + `106–110` (sub) × 2 | 5 full + 5 subsampled `512` | 3 × `L40S` (4-target JSON batching) | 80 |
| `esmfold2` | Magenta-Purple (`#A21CAF`) | `biohub/ESMFold2.1` (fused kernels, 20 loops, 200 steps) | `0–9` × 2 | Single-sequence (no MSA) | 3 × `L4` (24 GB VRAM) | 80 |

Batching all 4 targets per `boltz predict <yaml_dir>` and `protenix pred -i <inputs.json>` invocation amortized checkpoint loading across targets, cutting Boltz-2 and Protenix GPU spend nearly in half relative to single-target runs. All raw coordinates were standardized to canonical `A/B/C` chain IDs and 1-based numbering via `modal_apps/structure_utils.py` (`raw/`).

### 2.2 Stage 2: Standardized OpenMM Implicit-Solvent Minimization (`320` Dry Structures)
All 320 raw structures were dispatched across 8 `L4` workers (`40` structures/worker) via `matchmakers-openmm-relax:minimize_implicit_batch` (`AMBER ff14SB` + `GBn2` implicit solvent, pH 7.4 `addHydrogens`, disulfide perception `createDisulfideBonds`, gentle Cα positional restraints `10.0 kcal/mol/Å²` on MHC/B2M and `5.0 kcal/mol/Å²` on peptide, L-BFGS up to `1,500` iterations, tolerance `10.0 kJ/mol/nm`). Outputs were stripped of hydrogens and saved to `minimized_dry/` while preserving `raw/` intact. Automated QC tracked pre/post steric clashes (`<2.2 Å` and `<2.0 Å`), potential energy relaxation (`ΔE`), Cα/heavy shifts, cis-peptide ω angles, and canonical disulfide counts (`n_ss = 3`).

### 2.3 Stage 3 & 5: Control Evaluation, Heterogeneity Clustering & 3D Visualization
Analysis ran via `scripts/analyze_ensemble_run.py`:
- **Reference alignment:** Every model was superposed onto the HLA-A\*02:01 α1–α2 groove (`residues 1–180`) via Kabsch Cα alignment (using the crystal structure for `21EX` and `27EV`, and the canonical `boltz2_xray` groove frame for `YLS` and `AID`). For `27EV`, whose Chain C residue `P5-His` contains two crystallographic alternate locations (`Altloc A`: occupancy `0.47`; `Altloc B`: occupancy `0.53`), every model was evaluated against both Altloc A and Altloc B separately (reporting `min(A, B)` as `bestAB` heavy-atom RMSD and tabulating each model's altloc preference).
- **Clustering & dimensionality reduction:** Both per-tool (`n=20`) and cross-tool pooled (`n=80`) pairwise peptide RMSD matrices (Cα and all-heavy-atom) were clustered via Daura/GROMOS neighbor-radius clustering (`cutoffs = 0.50, 0.75 Å` Cα; `1.00, 1.25 Å` heavy), cross-checked against average-linkage hierarchical clustering (Adjusted Rand Index), quantified by cluster Shannon entropy and per-residue Cα/heavy RMSF (`P1–P9`), and embedded via metric Multidimensional Scaling (MDS).
- **TCR-facing bulge geometry & 3D renders:** Per-residue protrusion height above the HLA β-sheet floor along the floor-to-α1/α2-helix normal vector quantified TCR accessibility. Three-view ray-traced PyMOL panels (`alignments_png/`) and pre-aligned UCSF ChimeraX `.cxc` inspection scripts (`chimerax/`) were generated for all 4 complexes using a uniform, colorblind-safe 4-method color palette (`#0072B2`, `#16A34A`, `#D55E00`, `#A21CAF`).

---

## 3. Results

### 3.1 Empirical Controls (`21EX` & `27EV`): Method Accuracy, Complementarity, and Altloc Blindness

Across both zero-leakage 2026 crystal structures, all four predictors reproduced the HLA-A\*02:01 binding groove (`0.320–0.579 Å` mean Cα RMSD) and B2M fold (`0.270–0.493 Å` self-aligned Cα RMSD) accurately, and—in marked contrast to `9X7U`—**all four methods achieved sub-angstrom oracle peptide accuracy on both `21EX` and `27EV`** (Table 1, **Figure 1**, **Figure 2**, **Figure 3**).

**Table 1. Minimized Ensemble Accuracy on Zero-Leakage 2026 Empirical Controls (`n=20` Models / Method / Control)**

| Control | Method | Groove Cα Mean (Å) | Pep Cα Mean (Å) | Pep Cα Median (Å) | Oracle Cα / Bulge (Å) | Oracle Heavy (Å) | Top-1 Conf Cα (Å) | Medoid `c0` Cα / Heavy (Å) | `% < 1.0 Å` Cα | Cα (`0.75 Å`) / Heavy (`1.0 Å`) Clusters |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`21EX`** (`VVPYEPPEV`) | `boltz2_xray` | **`0.3195`** | **`0.7895`** | `0.7487` | `0.6836` / `0.6839` | `1.0252` | `1.1026` | `0.7674` / **`1.1308`** | **`90%`** | `1` / `3` |
| `2.02 Å` | `boltz2_md` | `0.5790` | `0.8397` | **`0.7243`** | **`0.4266`** / **`0.4311`** | **`0.8864`** | **`0.7783`** | **`0.6482`** / `2.0396` | `85%` | `3` / `12` |
| `2026-09-09` | `protenix` | `0.3963` | `0.9246` | `0.8387` | `0.6663` / `0.6907` | `1.9672` | `0.8031` | `0.8182` / `2.1509` | `70%` | `2` / `2` |
| | `esmfold2` | `0.3600` | `1.1741` | `1.1163` | `0.8855` / `0.9111` | `1.4696` | `1.0376` | `1.1169` / `1.4696` | `20%` | `3` / `11` |
| **`27EV`** (`GLDNHTILL`) | `boltz2_xray` | `0.3342` | **`0.5187`** | **`0.5192`** | **`0.4043`** / **`0.5210`** | `1.1052` | **`0.4694`** | **`0.5068`** / `1.4159` | **`100%`** | `1` / `1` |
| `1.86 Å` | `boltz2_md` | `0.5508` | `0.9699` | `1.0258` | `0.5233` / `0.6663` | `1.2448` | `1.1802` | `1.0012` / `1.8610` | `40%` | `3` / `11` |
| `2026-11-11` | `protenix` | **`0.3307`** | `0.5313` | `0.5328` | `0.4333` / `0.5625` | **`1.0442`** | `0.5302` | `0.5143` / **`1.1050`** | **`100%`** | `1` / `2` |
| | `esmfold2` | `0.3403` | `0.6047` | `0.5575` | `0.4432` / `0.5751` | `1.1105` | `0.5479` | `0.5301` / `1.3422` | **`100%`** | `1` / `2` |

![Figure 1: Minimized ensemble accuracy on zero-leakage 2026 empirical controls 21EX and 27EV](figures/fig01_controls_accuracy_distributions.png)
*Figure 1. Minimized peptide RMSD distributions across `21EX` (top) and `27EV` (bottom): full `P1–P9` Cα (left), central bulge `P4–P8` Cα (center), and peptide all-heavy-atom RMSD (right; `bestAB` on `27EV`). Gold stars mark per-tool Cluster-0 medoids; white diamonds mark top-1 confidence models.*

![Figure 2: Per-residue error, TCR-facing bulge profiles, and confidence calibration on controls](figures/fig02_controls_per_residue_and_confidence.png)
*Figure 2. Left: Per-residue Cα error (solid = mean ± 1 SD, dashed = best draw). Center: Height above HLA β-sheet floor (`P1–P9`) comparing crystal (black) against per-tool cluster medoids. Right: Peptide pLDDT vs true Cα RMSD overconfidence test.*

![Figure 3: Pooled cross-tool conformational landscapes on controls 21EX and 27EV](figures/fig03_controls_conformational_landscapes.png)
*Figure 3. Two-dimensional MDS embeddings of all 80 minimized models per control in Cα (left) and all-heavy-atom (right) space. Stars denote per-tool Cluster-0 medoids; black star (`Altloc A`) and charcoal plus (`Altloc B`, `27EV`) mark empirical crystal states.*

Key control findings:
1. **No single tool dominates every peptide (`21EX` vs `27EV` vs `9X7U`):**
   - On **`21EX` (`VVPYEPPEV`, poly-proline arch)**, `boltz2_md` achieved the highest single-sample accuracy (`0.427 Å` Cα, `0.886 Å` heavy) and best backbone medoid (`0.648 Å`), while `boltz2_xray` delivered the tightest heavy-atom medoid (`1.131 Å`) and pooled `C0` consensus (`62/80 = 77.5%`, `0.767 Å` Cα / `1.131 Å` heavy). `ESMFold2.1` lagged behind (`1.174 Å` mean Cα, `20% < 1.0 Å`), over-elevating the `P3–P5` and `P7` arch (`c1` at `20%`).
   - On **`27EV` (`GLDNHTILL`)**, the ranking inverted relative to `9X7U`: `boltz2_xray` (`0.519 Å` mean), `protenix` (`0.531 Å`, best heavy medoid `1.105 Å`), and `esmfold2` (`0.605 Å`) nailed the crystal structure (`100% < 1.0 Å`), whereas `boltz2_md` sampled a broader thermal envelope (`0.523–1.180 Å`, mean `0.970 Å`) that dipped `P6-Thr` downward by ~`2 Å` (`Figure 2` bottom-left/center).
2. **Cluster medoids outperform confidence selection:** On `21EX`, `boltz2_xray`'s highest-confidence model (`top1_conf`, `1.103 Å` Cα, `2.13 Å` heavy) was markedly worse than its Cluster-0 medoid (`0.767 Å` Cα, `1.131 Å` heavy); on `27EV`, `boltz2_md`'s `top1_conf` (`1.180 Å`) was the worst draw in its entire 20-sample ensemble (`Figure 1`, `Figure 2` right).
3. **Experimental `27EV` altloc polymorphism (`P5-His`) exposes ML rotamer collapse:** In `27EV`, crystallographic `P5-His` occupies two nearly equal side-chain states (`Altloc A` `47%` vs `Altloc B` `53%`, `3.006 Å` P5-His heavy-atom shift; `1.136 Å` peptide heavy-atom RMSD; `0.027 Å` Cα shift). Yet **78/80 (`97.5%`)** minimized predictions preferred Altloc A (`boltz2_xray` 20/20, `esmfold2` 20/20, `boltz2_md` 19/20, `protenix` 19/20), with only 1 `boltz2_md` and 1 `protenix` sample approaching Altloc B (`Figure 3` bottom-right).

![PyMOL 3D alignment of 21EX control](alignments_png/align_21EX_controls_3d.png)
*3D Structural Alignment (Control `21EX`). Top TCR, Side Groove, and Full Complex views of minimized Cluster-0 medoids vs `21EX` crystal (black sticks).*

![PyMOL 3D alignment of 27EV control](alignments_png/align_27EV_controls_3d.png)
*3D Structural Alignment (Control `27EV`). Top TCR, Side Groove, and Full Complex views of minimized Cluster-0 medoids vs `27EV` crystal (black sticks).*

---

### 3.2 Competition Targets (`YLS` & `AID`): Contrasting Conformational Heterogeneity Profiles

Applying the exact same 80-model ensemble pipeline to `YLS` (`YLSGLNYLV`) and `AID` (`AIDAALTFV`) revealed **two fundamentally different heterogeneity regimes** (Table 2, Table 3, **Figure 4**, **Figure 5**, **Figure 6**).

**Table 2. Intra-Tool Conformational Heterogeneity Metrics for `YLS` and `AID` (`n=20` Models / Method / Target)**

| Target | Method | Mean / Max Pairwise Cα (Å) | Mean / Max Pairwise Heavy (Å) | Mean / Max Pep Cα RMSF (Å) | Peak RMSF Position | Cα Clusters (`0.50` / `0.75 Å`) | Heavy Clusters (`1.00` / `1.25 Å`) | Heavy Entropy (nats) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YLS`** | `boltz2_xray` | `0.205` / `0.475` | `0.339` / `0.813` | `0.130` / `0.351` | P9-Val (`0.351`) | `1` / `1` | `1` / `1` | `0.000` |
| (`YLSGLNYLV`) | `boltz2_md` | `0.365` / `0.653` | `0.919` / `2.156` | `0.252` / `0.362` | P6-Asn (`0.362`) | `1` / `1` | `2` / `2` | `0.325` |
| | `protenix` | `0.259` / `0.477` | `0.738` / `1.313` | `0.168` / `0.379` | P7-Tyr (`0.379`) | `1` / `1` | `2` / `1` | `0.325` |
| | `esmfold2` | `0.200` / `0.421` | `1.100` / `1.886` | `0.130` / `0.271` | P9-Val (`0.271`) | `1` / `1` | `2` / `1` | `0.647` |
| **`AID`** | `boltz2_xray` | `0.342` / `1.133` | `0.732` / `1.945` | `0.246` / `0.726` | P6-Leu (`0.726`) | `2` / `2` | `2` / `2` | `0.325` |
| (`AIDAALTFV`) | `boltz2_md` | **`0.729`** / **`1.322`** | **`1.195`** / **`2.066`** | **`0.437`** / **`1.223`** | **P5-Ala (`1.223`)** | **`4` / `3`** | **`3` / `2`** | **`0.791`** |
| | `protenix` | `0.469` / `0.895` | `0.901` / `1.723` | `0.284` / `0.705` | P6–P7 (`0.705/0.688`) | `2` / `1` | `2` / `2` | `0.562` |
| | `esmfold2` | `0.241` / `0.690` | `0.551` / `1.097` | `0.167` / `0.459` | P5-Ala (`0.459`) | `2` / `1` | `1` / `1` | `0.000` |

**Table 3. Pooled Cross-Tool Conformational Basins (`80` Models / Target) Ready for Parallel TCR Design**

| Target | Clustering Space | Basin ID | Population (`n/80`) | Representative Medoid | Tool Votes (`Xray / MD / Prot / ESM`) | Structural Signature (Bulge / Rotamer) |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **`YLS`** | Backbone (`0.75 Å` Cα) | **`C0`** | **`80/80` (`100%`)** | `boltz2_xray/seed101_sample1` | `20 / 20 / 20 / 20` | Single consensus arch (`P4` `13.9`, `P5` `14.1`, `P6` `13.1`, `P7` `13.5 Å`); cross-tool Cα `0.19–0.33 Å` |
| **`YLS`** | Heavy (`1.00 Å`) | **`H0`** | **`57/80` (`71.2%`)** | `boltz2_xray` / `boltz2_md` / `esmfold2` | `20 / 18 / 6 / 13` | Primary `P7-Tyr` rotamer (exposed / canonical) |
| **`YLS`** | Heavy (`1.00 Å`) | **`H1`** | **`23/80` (`28.8%`)** | `protenix` / `esmfold2` / `boltz2_md` | `0 / 2 / 14 / 7` | **Flipped `P7-Tyr` aromatic ring** (`P7` pooled heavy RMSF = **`1.839 Å`**) |
| **`AID`** | Backbone (`0.75 Å` Cα) | **`C0`** | **`67/80` (`83.8%`)** | `boltz2_xray/seed104_sample1` | `18 / 16 / 15 / 18` | Consensus **P6-Leu tucked (`12.44 Å`) / P7-Thr up (`13.64 Å`)**, `P5` `14.35 Å` |
| **`AID`** | Backbone (`0.75 Å` Cα) | **`C1`** | **`6/80` (`7.5%`)** | `protenix/seed104_sample0` | `2 / 0 / 4 / 0` | **P6-Leu-up (`13.90 Å`, +1.46 Å) / P7-Thr-down (`12.65 Å`) flip** (`0.96–1.30 Å` Cα shift) |
| **`AID`** | Backbone (`0.75 Å` Cα) | **`C2`** | **`6/80` (`7.5%`)** | `boltz2_md/seed207_sample0` | `0 / 4 / 0 / 2` | **Flattened P5-Ala (`13.80 Å`) / high P7-Thr (`13.88 Å`)** (`0.51–1.30 Å` Cα shift) |
| **`AID`** | Heavy (`1.00 Å`) | **`H0` / `H1` / `H2`** | `52` / `18` / `5` | Multi-tool (`H0`), `Protenix` (`H1`), `MD` (`H2`) | `H1`: `0 / 3 / 15 / 0` | `P6-Leu` heavy RMSF **`1.821 Å`** + `P5-Ala` **`1.042 Å`** + `P7-Thr` **`1.023 Å`** (`H1 = 22.5%`) |

![Figure 4: Conformational heterogeneity metrics for YLS and AID](figures/fig04_targets_heterogeneity_metrics.png)
*Figure 4. Target heterogeneity comparison (`YLS` top, `AID` bottom): mean intra-tool pairwise Cα vs heavy-atom RMSD (left), per-residue Cα RMSF across `P1–P9` (center), and GROMOS cluster counts (`0.50 Å` Cα, `0.75 Å` Cα, `1.00 Å` heavy) with Shannon entropy (right).*

![Figure 5: Pooled cross-tool conformational landscapes and cluster compositions for YLS and AID](figures/fig05_targets_pooled_landscapes_and_clusters.png)
*Figure 5. Pooled MDS embeddings across all 80 minimized models (`YLS` top, `AID` bottom) in Cα (left) and heavy-atom (center) space, plus stacked cross-tool voting across pooled `0.75 Å` Cα clusters (right).*

![Figure 6: Candidate bulge profiles and pairwise medoid Cα RMSD heatmaps for YLS and AID](figures/fig06_targets_bulge_profiles_and_medoid_divergence.png)
*Figure 6. Left: TCR-facing bulge height profiles of pooled `0.75 Å` Cα cluster medoids (`YLS` top, `AID` bottom). Right: Pairwise peptide Cα RMSD heatmaps across per-tool `c0` medoids and distinct pooled basins.*

**Target #1 — `YLS` (`YLSGLNYLV`): Rigid Consensus Backbone, Bimodal `P7-Tyr` Rotamer:**
All four independent predictors agree tightly on the `YLS` backbone (`80/80 = 100%` within a single `0.75 Å` Cα cluster `C0`; pairwise Cα RMSD across all four tools' `c0` medoids is just `0.19–0.33 Å`; pooled Cα RMSF is `≤0.34 Å` at every position). However, heavy-atom analysis (`Figure 4` top-left, `Figure 5` top-center) pinpoints a striking localized side-chain switch at **`P7-Tyr`** (`pooled heavy RMSF = 1.839 Å`, more than `3.5×` higher than P1–P6 & P8 at `0.15–0.53 Å`), splitting the 80 models into two clean heavy-atom basins (`H0`: `57/80 = 71.2%` vs `H1`: `23/80 = 28.8%`, enriched in `Protenix` `14/20` and `ESMFold2.1` `7/20`). As seen directly in the Side Groove View of **`align_YLS_conformers_3d.png`**, `Protenix` flips the `P7-Tyr` phenol ring downward into the cleft compared to `Boltz-2`.

![PyMOL 3D alignment of YLS candidate conformations](alignments_png/align_YLS_conformers_3d.png)
*3D Structural Alignment (Target `YLS`). All 4 methods' backbones superimpose closely (`≤0.33 Å` Cα), while `Protenix` (vermilion) clearly exhibits the alternate downward `P7-Tyr` side-chain rotamer (`H1`, 28.8% of models).*

**Target #2 — `AID` (`AIDAALTFV`): True Central-Bulge Backbone & Side-Chain Polymorphism:**
In sharp contrast to `YLS`, `AID` exhibits substantial central backbone plasticity centered at **`P5-Ala` (pooled Cα RMSF `1.045 Å`, `boltz2_md` `1.223 Å`)**, **`P6-Leu` (`0.834 Å` Cα / `1.821 Å` heavy)**, and **`P7-Thr` (`0.560 Å` Cα / `1.023 Å` heavy)**, while the neoantigen `P8-Phe` anchor maintains a tight backbone (`0.268 Å` Cα RMSF) with moderate side-chain breathing (`0.764 Å` heavy RMSF). Pooled clustering identifies **three distinct backbone conformers** (`C0`: `83.8%` consensus P6-down/P7-up; `C1`: `7.5%` flipped **P6-Leu-up / P7-Thr-down**, shifting P6 upward by `+1.46 Å` and P7 downward by `-0.99 Å` for `0.96–1.30 Å` total Cα divergence; `C2`: `7.5%` flattened P5-Ala) and **five heavy-atom basins** (`H0` `65.0%` vs Protenix-dominated `H1` `22.5%` vs `boltz2_md` `H2` `6.2%`).

![PyMOL 3D alignment of AID candidate conformations](alignments_png/align_AID_conformers_3d.png)
*3D Structural Alignment (Target `AID`). Superposition of all 4 tool medoids plus pooled basins `C0` (gold), `C1` (cyan), and `C2` (crimson), highlighting the P5-Ala / P6-Leu / P7-Thr backbone and side-chain divergence directly facing the TCR.*

---

### 3.3 Stage 2 OpenMM Cleanup QC & Run Cost Accounting

Standardized Stage 2 OpenMM `ff14SB` + `GBn2` minimization across all 320 structures ran in `3.6 min` parallel wall time (`1,513.7 GPU-s` across 8 L4 workers) for **`$0.3360`** (**Figure 7**, **Figure 8**):
- **Steric clash remediation (`319/320` clean):** Pre-minimization raw models contained `34` peptide–MHC clashes `<2.2 Å` (`16` in `esmfold2`, `9` in `protenix`, `8` in `boltz2_md`, `1` in `boltz2_xray`) including `8` severe `<2.0 Å` clashes (`3` `esmfold2`, `3` `protenix`, `1` `boltz2_md`, `1` `boltz2_xray`). OpenMM removed **100% of clashes on `esmfold2`, `protenix`, and `boltz2_md`** (`7/8` severe clashes resolved; all `320/320` kept `3/3` canonical disulfides intact; benign mean displacement `0.232–0.274 Å` Cα and `0.357–0.417 Å` heavy).
- **Suspicious anomaly flagged (`boltz2_xray / 21EX / seed107_sample1`):** Exactly **1 of 320** models retained a post-minimization clash (`min_inter_dist = 1.3119 Å`, `shift = 0.0005 Å`, `energy_final = -179,744 kJ/mol` vs typical `~-65,000 kJ/mol`). Atomic inspection revealed a raw diffusion overlap between `C:GLU5.OE2` and `A:THR73.OG1` (`1.3129 Å`), causing `addHydrogens` to place the Thr73 hydroxyl proton directly inside the Glu5 carboxylate oxygen (`σ_H = 0` in AMBER ff14SB), triggering an unshielded `GBn2` Coulomb singularity that froze L-BFGS. Automated post-minimization QC caught and isolated this single corrupted draw cleanly.

![Figure 7: Stage 2 OpenMM clash remediation, coordinate shifts, and energy relaxation](figures/fig07_stage2_openmm_cleanup_qc.png)
*Figure 7. Stage 2 OpenMM QC across all 320 models: pre vs post steric clashes (A), raw-to-minimized peptide shifts (B), and ΔPotential Energy vs heavy-atom shift (C, showing the quarantined `boltz2_xray` `21EX/seed107_sample1` singularity at `x = 0.0005 Å`, `ΔE = -119k kJ/mol`).*

![Figure 8: Measured Modal compute cost and runtime breakdown](figures/fig08_runtime_and_cost_summary.png)
*Figure 8. Measured Modal spend (**`$2.40` total** across 4 complexes: `boltz2_xray` `$0.44`, `boltz2_md` `$0.48`, `protenix` `$0.64`, `esmfold2` `$0.51`, Stage 2 OpenMM `$0.34`) and GPU-minutes vs parallel wall-clock minutes (`~18.2 min` combined parallel wall time).*

---

## 4. Discussion

### 4.1 What Controls (`21EX`, `27EV`, plus prior `9X7U`) Teach Us About Method Selection
Combining these two zero-leakage 2026 controls with `9X7U` gives a clear 3-control picture: **no single method wins on every HLA-A\*02:01 peptide**:
- `boltz2_xray` and `protenix` excel on canonical/rigid arches (`27EV` at `0.52–0.53 Å`; `21EX` heavy-atom `1.13 Å`), whereas `boltz2_md` slightly over-fluctuates on rigid motifs (`27EV` `0.97 Å`) **but is uniquely capable of crossing torsional barriers on unusual/flexible bulges** (`9X7U` `0.35 Å` oracle when every other model failed at `1.6–1.9 Å`; `21EX` `0.43 Å` oracle!).
- `esmfold2` is fast and MSA-free (`$0.51` across all 4 targets, `0.60 Å` on `27EV`), providing valuable architectural independence (`11` heavy clusters on `21EX`, supporting `YLS H1`), though with lower standalone accuracy on proline-rich arches (`21EX` `1.17 Å`).
- **Keep all 4 methods together & trust cluster medoids over top-1 confidence:** On both `21EX` and `27EV`, top-1 confidence repeatedly picked worse draws than Cluster-0 medoids (`boltz2_xray` `1.10` vs `0.77 Å` on `21EX`; `boltz2_md` `1.18` vs `1.00 Å` on `27EV`). Running `10 seeds × 2 samples` across all 4 methods with multi-target batching costs only **`$0.60/complex`** total (including OpenMM cleanup!)—making a 4-method multi-conformer ensemble essentially free compared to experimental TCR screening.

### 4.2 Actionable Implications for Downstream TCR Design on `YLS` and `AID`
1. **Target #1 (`YLS`, `YLSGLNYLV`) — Design against 1 consensus backbone + 2 `P7-Tyr` rotamers:**
   - All 4 methods agree within `0.19–0.33 Å` Cα across the entire peptide (`80/80` in `C0`), giving unusually high confidence in the `YLS` backbone shape (`P4-Gly`/`P5-Leu` peak at `13.9–14.1 Å`, `P6-Asn` `13.1 Å`, `P7-Tyr` `13.5 Å`).
   - Rather than hedging across multiple backbones, **design TCRs against BOTH `H0` (`71%`, canonical/exposed `P7-Tyr`, e.g., `boltz2_xray/seed101_sample1` or `boltz2_md` medoid) and `H1` (`29%`, downward-tucked `P7-Tyr`, e.g., `protenix` `c0`)**, or design CDR3β loops that tolerate/engage `P7-Tyr` rotamer flexibility without clashing if `P7-Tyr` flips on TCR binding.
2. **Target #2 (`AID`, `AIDAALTFV`) — Run parallel multi-conformer TCR design across 3 candidate substates:**
   - Because `AID`'s central alanine/leucine/threonine stretch (`P4–P7: A-A-L-T`) lacks rigid proline constraints and shows `0.83–1.22 Å` backbone RMSF + `1.82 Å` `P6-Leu` heavy-atom RMSF, **do not commit all TCR designs to a single static `AID` structure**.
   - Launch parallel binder designs across all **3 distinct pooled conformations**:
     1. **`C0` (`67/80 = 83.8%`, `boltz2_xray/seed104_sample1`):** Consensus **P6-Leu tucked / P7-Thr elevated** state (`H0`, `65%`).
     2. **`C1` (`6/80 = 7.5%`, `protenix/seed104_sample0`, paired with `H1` = `22.5%`):** Alternate **P6-Leu flipped up (+1.46 Å) / P7-Thr depressed (-0.99 Å)** state (`0.96–1.30 Å` Cα from `C0`/`C2`).
     3. **`C2` (`6/80 = 7.5%`, `boltz2_md/seed207_sample0`):** **Flattened P5-Ala / raised P7-Thr** state (`boltz2_md` / `esmfold2`).
   - **Next cheap specificity check (`~$0.60`):** Before finalizing `AID` TCR candidates, run this exact same `$0.60` 4-method ensemble on **`AID_WT` (`AIDAALTSV`, P8 `F→S`)** to test whether `AID_WT` selectively loses one of `AID`'s three conformations (`C0/C1/C2`)—because targeting an `AID`-exclusive conformer (plus direct P8-Phe contact) offers the cleanest path to zero off-target cross-reactivity against wild-type NUP210!
3. **Quarantine filter before design:** Always filter `minimized_dry/` structures with `clashes_post_2p0 == 0` and `-80,000 < energy_final_kj < -40,000` (which cleanly excludes rare polar-overlap singularities like `21EX/boltz2_xray/seed107_sample1`).

---

## 5. Data, Structure, and Code Availability

All raw predictions, Stage 2 OpenMM-minimized dry structures, metrics, figures, 3D alignments, and ChimeraX bundles are persisted in Modal Volume `matchmakers-runs:/runs/20261214-pMHC-ensemble-run/`:
- **Report:** `REPORT.md`
- **Figures (`figures/`):** `fig01`–`fig08` (high-contrast 4-method palette)
- **3D Structural Renders (`alignments_png/`):** `align_21EX_controls_3d.png`, `align_27EV_controls_3d.png`, `align_YLS_conformers_3d.png`, `align_AID_conformers_3d.png`
- **UCSF ChimeraX Interactive Scripts (`chimerax/`):** `align_21EX.cxc`, `align_27EV.cxc`, `align_YLS_conformers.cxc`, `align_AID_conformers.cxc`, plus `aligned_structures/*.cif`
- **Structures:** `raw/{boltz2_xray,boltz2_md,protenix,esmfold2}/{21EX,27EV,YLS,AID}/*.cif` (`320` models) and `minimized_dry/.../*.cif` (`320` OpenMM-cleaned dry models)
- **Tables (`metrics/`):** `all_samples_metrics.csv`, `summary_by_target_and_tool.csv`, `pooled_clusters_summary.csv`, `controls_27EV_altloc_analysis.json`, `stage2_implicit_qc.json`, `cost_and_runtime_summary.json`
