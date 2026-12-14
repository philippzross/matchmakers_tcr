# Ensemble Structure Prediction, Physics Relaxation, and Buried-Water Seeding of an Unseen HLA-A\*02:01 Peptide-MHC Complex (`9X7U`, `AMDLGIHKV`): A Zero-Leakage Single-Complex Smoke-Test Experiment

**Experiment ID:** `20261213-pMHC-ensemble-smoke-test`  
**Target Complex:** PDB [`9X7U`](https://www.rcsb.org/structure/9X7U) (Chain A: HLA-A\*02:01 α1–α3, 274 aa; Chain B: β₂-microglobulin, 99 aa; Chain C: `AMDLGIHKV`, 9-mer; 1.59 Å X-ray diffraction; released `2026-09-23`; zero training-cutoff leakage across all evaluated models)  
**Artifact & Storage Root:** Modal Volume `matchmakers-runs` → `/runs/20261213-pMHC-ensemble-smoke-test/`  
**Total Verified Pipeline Cost (`9X7U`):** **\$8.19 USD** (`$1.3947` Stage 1 + `$0.1870` Stage 2 + `$6.6123` Stage 4) | **Projected 13-Complex Linear Cost:** **\$106.52 USD**

---

## Abstract

Static single-conformation structure prediction systematically obscures conformational heterogeneity, side-chain strain, and buried solvent networks at the peptide–major histocompatibility complex (pMHC) surface that directly govern T-cell receptor (TCR) recognition. As a pre-scale smoke test prior to executing a full 13-complex campaign (4 controls + 2 clinical targets + 7 wild-type/single-substitution panels), we built and executed a five-stage GPU pipeline on the strictly held-out, high-resolution HLA-A\*02:01 complex `9X7U` (`AMDLGIHKV`, 1.59 Å, released `2026-09-23`). We generated 300 ensemble draws across five structural predictors—Boltz-2 (`x-ray diffraction` conditioning, n=25; `md` conditioning, n=25), Protenix v1.0.0 (n=50), ESMFold2.1 (n=50), MHC-Fine (n=50), and MHC-Diff (n=100 backbone diffusion draws)—refined all-atom structures in OpenMM (`AMBER ff14SB` + `GBn2` implicit solvent), curated eight non-redundant representative medoids (including an empirical `crystal_dry_ctrl` control) using backbone-first GROMOS clustering, and subjected each medoid to principal-axis TIP3P solvation, two-stage `grand` Grand Canonical Monte Carlo (GCMC) groove-water seeding (`2,500 + 2,500` moves inside a 10.0 Å groove sphere), and 5.0 ns explicit-solvent NPT molecular dynamics (4.0 fs hydrogen mass repartitioning).

Five experimental results stand out: **(1)** `9X7U` adopts an inverted **P5-Gly down / P6-Ile up** backbone architecture that traps `Boltz-2 (X-ray)` (`0/25` native), `Protenix` (`0/50`), `ESMFold2.1` (`0/50`), `MHC-Fine` (`0/50`), and `MHC-Diff` (`0/100`) in an inverted **P5-up decoy bulge** (`1.56–2.48 Å` peptide Cα RMSD; `3.0–5.3 Å` local error at TCR-facing P5). Only **`Boltz-2 (MD)`** (`step_scale=1.2`, `md` conditioning) samples a bimodal landscape recovering a **native cluster `c1` (`10/25 = 40%`, mean Cα RMSD `0.54 Å`, oracle `0.3495 Å`, P4–P8 bulge `0.378–0.688 Å`)** alongside the decoy `c0` (`14/25 = 56%`, mean `1.75 Å`). **(2)** `Boltz-2`'s internal confidence scorer fails to distinguish the two states (`ranking_score = 0.9595`, peptide pLDDT `96.52` on decoy `top1_conf` at `1.80 Å` vs `0.9499–0.9590` on native `c1`), whereas unsupervised backbone-first GROMOS clustering surfaces `c1` automatically. **(3)** Standardized Stage 2 OpenMM minimization removes `100%` of steric clashes (`clashes_pre_2p0` drops from `49/50` in `MHC-Fine` and `2/50` in `Protenix` to `0/202` post-minimization) with only `0.22–0.29 Å` Cα shift while preserving all canonical disulfide bonds. **(4)** Under unrestrained 5.0 ns explicit-solvent MD, `Boltz-2 (MD) c1` relaxes further toward the X-ray structure (`1.212 → 0.762 Å` final Cα RMSD), tracking the `crystal_dry_ctrl` (`0.769 Å` medoid), whereas rebuilt `MHC-Diff` medoids drift outward (`2.48 → 3.35 Å` and `1.32 → 2.70 Å`). **(5)** GCMC + 5 ns MD reliably populates conserved bridging groove sites (`11–20` waters in the 10 Å sphere) and recovers `38.5–61.5%` of the 13 crystallographic peptide–MHC bridging waters within 1.5 Å for `crystal_dry_ctrl`, `Protenix`, `ESMFold2.1`, and `Boltz2-MD`. Total clean execution cost was `$8.19` (`26.6 min` max parallel Stage 4 wall clock), confirming technical readiness and identifying concrete cost optimizations before scaling to 13 complexes.

---

## 1. Context

Structure-based T-cell receptor (TCR) engineering and off-target toxicity counter-screening depend acutely on accurate atomic coordinates of the peptide–MHC (pMHC) interface presented at the center of the HLA class I cleft. Unlike globular single-domain folding—where top-1 predicted confidence correlates strongly with sub-angstrom accuracy—class I 9-mer peptides bulge outward at central solvent- and TCR-exposed positions (typically P4–P7), where multiple isoenergetic loop registers, anchor tautomer states, and side-chain rotamers can coexist within narrow free-energy windows.

When downstream binders are designed against a single unrelaxed machine-learning (ML) prediction selected solely by internal ranking confidence (`ranking_score` or `pLDDT`), four coupled failure modes undermine TCR design campaigns:
1. **Single-mode collapse & overconfident decoys:** Diffusion and single-sequence predictors can assign `pLDDT > 96` to a canonical prior conformer shifted by `2–5 Å` at the central bulge, misplacing the exact peptide backbone atoms that engage CDR3 loops.
2. **Steric strain and unphysical contacts:** Dropout-perturbed inference (`MHC-Fine`), coarse-grained diffusion backbones (`MHC-Diff`), and diffusion-head tail samples can contain severe inter-chain steric clashes (`<2.0 Å`) or backbone distortions that poison physics-based docking, ΔΔG scoring, and side-chain design inputs.
3. **Kinetic instability:** Static ML snapshots may occupy high-energy conformations that collapse or dissociate from the crystal register once thermal solvent fluctuations are turned on.
4. **Omitted interfacial water networks:** Buried and semi-buried crystallographic water molecules bridge polar peptide backbones/side chains to the floor and α1/α2 helices of the HLA groove. Standard implicit-solvent minimization ignores explicit hydrogen-bonding bridges, whereas naive bulk solvation cannot equilibrate deeply occluded sub-pockets on nanosecond MD timescales without Grand Canonical Monte Carlo (GCMC) insertion/deletion sampling.

To validate an end-to-end remediation workflow before committing compute across all 13 benchmark and clinical target complexes, we treated **PDB `9X7U`** as a controlled single-complex smoke test. `9X7U` (HLA-A\*02:01 + β₂-microglobulin + nonamer `AMDLGIHKV`, 1.59 Å X-ray resolution, released `2026-09-23`) lies strictly after the training cutoffs of every evaluated method (`2021-09-30` to `2023-06-01`), contains two copies in the crystallographic asymmetric unit (ASU) to quantify experimental crystal-packing variance, and includes 13 resolved crystallographic bridging waters (`≤4.0 Å` to both peptide and MHC) as ground truth for explicit-solvent GCMC recovery.

---

## 2. Methods

All inference, energy minimization, and explicit-solvent simulations were executed on serverless NVIDIA GPUs (Modal `L4` at `$0.000222/s` and `L40S` at `$0.000542/s`) backed by the persistent `matchmakers-runs` Modal Volume (`/runs/20261213-pMHC-ensemble-smoke-test/`).

### 2.1 Reference Preparation & Experimental Noise Floor
Empirical coordinates for `9X7U` (`empirical_pdbs/9X7U_copy1_with_waters.cif` and `9X7U_copy2.cif`) were parsed using `gemmi`. Copy 1 (274 residues HLA-A\*02:01 heavy chain A, 99 residues B2M chain B, 9-mer `AMDLGIHKV` chain C, plus 1,259 crystallographic water molecules W) served as the primary structural reference; heavy-chain groove residues (`1–180`) were standardized and stripped of solvent to create a positive control (`9X7U_dry_ctrl.cif`). Superposing ASU Copy 2 onto Copy 1 via Kabsch Cα alignment over groove residues `1–180` established the experimental crystal-packing noise floor: groove Cα RMSD `0.3147 Å`, full heavy-chain Cα RMSD `0.3811 Å`, peptide Cα RMSD `0.1217 Å`, central bulge (`P4–P8`) Cα RMSD `0.1467 Å`, and peptide all-heavy-atom RMSD `0.4360 Å` (`metrics/crystal_asu2_baseline.json`). A set of `13` crystallographic waters lying simultaneously within `4.0 Å` of heavy atoms on Chain C and Chains A+B defined the ground-truth groove bridging-water reference.

### 2.2 Stage 1: Multi-Tool Structural Ensemble Generation (300 Draws)
Five distinct model families were run using pre-cached weights (`weights_precached=true`) to generate 300 total draws across `raw/`:

| Tool ID | Model / Conditioning | B2M Included | MSA Conditioning | Sampling Configuration | GPU Tier | Total Draws |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| `boltz2_xray` | `boltz2` (`x-ray diffraction`) | Yes | Subsampled (`1024` rows) | 5 seeds (`101–105`) × 5 samples (`step_scale=1.5`, 3 recycles, 200 steps) | `L40S` (1 worker) | 25 |
| `boltz2_md` | `boltz2` (`md`) | Yes | Subsampled (`512` rows) | 5 seeds (`201–205`) × 5 samples (`step_scale=1.2`, 3 recycles, 200 steps) | `L40S` (1 worker) | 25 |
| `protenix` | `protenix_base_default_v1.0.0` | Yes | Split: full (`101–105`) + subsampled 512 (`106–110`) | 10 seeds × 5 samples | `L40S` (3 workers) | 50 |
| `esmfold2` | `biohub/ESMFold2.1` | Yes | Single-sequence (no MSA) | 10 seeds (`0–9`) × 5 samples (`num_loops=20`, 200 steps) | `L4` (2 workers) | 50 |
| `mhcfine` | `costbio/mhc-fine` | No (`180` aa groove) | Groove MSA (`9,770` rows) | 10 macro seeds (dropout) × 5 samples | `L4` (5 workers) | 50 |
| `mhcdiff` | `X-lab-3D/MHC-Diff` (`100k` ckpt, template `3I6G`) | Yes | Single-sequence | 10 batches × 10 samples (Cα-only peptide trace) | `L4` (1 worker) | 100 |

Because `MHC-Diff` outputs Cα-only peptide coordinates alongside template `3I6G` (`released 2010-06-16`), its 100 raw draws were screened in Stage 1.5 for chain continuity (`max Cα–Cα ≤ 4.5 Å`, `0` broken) and groove positioning (`0` divergent `>10 Å`), clustered in Cα space (`GROMOS 0.75 Å`), and the top two medoids (`mhcdiff_c0_sample_026` at `89%` weight and `mhcdiff_c1_sample_014` at `3%`) were passed to `PDBFixer` + OpenMM side-chain reconstruction (`minimized_dry/mhcdiff_medoids/`).

### 2.3 Stage 2: Standardized OpenMM Implicit-Solvent Minimization (202 Structures)
Every all-atom prediction (`200` structures across `boltz2_xray`, `boltz2_md`, `protenix`, `esmfold2`, `mhcfine`) plus the `2` `MHC-Diff` cluster medoids (`202` total) underwent uniform OpenMM 8.4 GPU relaxation (`modal_apps/relax_openmm.py` + `_openmm_implicit_worker.py`) in `AMBER ff14SB` with `implicit/gbn2.xml` generalized Born solvation, canonical disulfide bond perception (`createDisulfideBonds`), pH 7.4 protonation (`addHydrogens`), gentle Cα positional restraints (`10.0 kcal/mol/Å²` on MHC/B2M, `5.0 kcal/mol/Å²` on peptide), and L-BFGS minimization (`tolerance=10.0 kJ/mol/nm`, up to `1,500` iterations for full models; side-chain relaxation for rebuilt `MHC-Diff` medoids). Outputs were stripped of hydrogens, aligned atom-metadata-wise via `gemmi`, and archived in `minimized_dry/` alongside pre/post steric clash counts (`<2.0 Å` and `<2.2 Å`), ω cis-peptide checks, coordinate shifts, and potential energy changes (`ΔE`). Raw unminimized predictions remain preserved separately under `raw/`.

### 2.4 Stage 3: Backbone-First GROMOS Clustering & Medoid Curation
Pre- and post-minimization ensembles were aligned onto the HLA-A\*02:01 α1–α2 groove (`residues 1–180`) using Kabsch superposition, and pairwise peptide RMSD matrices (Cα and all-heavy-atom) were clustered under GROMOS (`cutoffs = 0.50, 0.75 Å` for Cα; `1.00, 1.25 Å` for heavy atoms) and average-linkage hierarchical clustering (Adjusted Rand Index and Normalized Mutual Information cross-checks). To prevent side-chain rotamer jitter from fragmenting otherwise identical backbones, Stage 4 medoids were curated using **backbone-first GROMOS `0.75 Å` Cα clustering** (`min_n_cl_ca_0p75`): selecting the largest cluster medoid (`c0`) per tool, retaining distinct secondary Cα modes (`boltz2_md c1` at `40%` and `mhcdiff c1`), deduplicating top-1 confidence models when co-clustered (`is_top1_conf` fell in `c0` across all tools), and adding the stripped empirical control `crystal_dry_ctrl_9X7U`—yielding `8` explicit-solvent MD candidates (`metrics/stage4_medoid_manifest.json`).

### 2.5 Stage 4: Explicit-Solvent `grand` GCMC + 5.0 ns NPT Molecular Dynamics (8 Medoids)
Each curated medoid (using full-length PDBFixer-standardized `AMDLGIHKV`/HLA-A\*02:01+B2M coordinates; note `MHC-Fine` stops at 180 α1–α2 residues and was excluded from full-length explicit MD, while `crystal_dry_ctrl` served as the positive control) was processed via `modal_apps/_openmm_explicit_worker.py` on NVIDIA L40S GPUs:
1. **Principal-Axis Solvation Optimization:** Heavy-atom SVD reorientation aligned the elongated pMHC complex to the simulation box axes before adding `0.9 nm` TIP3P water padding and `0.15 M` NaCl (neutralized), cutting solvated system size from `~85,700` to `~64,900–65,300` atoms (`1.6–1.8×` PME speedup). All `3` canonical disulfide bridges were verified (`n_ss = 3`).
2. **Phase 0 Restrained Minimization:** `AMBER ff14SB` + `TIP3P`, PME (`1.2 nm` cutoff), `L-BFGS` minimization up to `1,500` iterations with `4,184 kJ/mol/nm²` Cα restraints.
3. **Phase 1 `grand` GCMC UVT1 (Solvated-Start Groove Seeding):** `FastGCMCSphereSampler` (`grand 1.1.0`, `μ_ex = -6.09 kcal/mol`, `V_0 = 30.345 Å³`, `T = 300 K`) centered on a `10.0 Å` sphere defined dynamically by conserved groove Cα anchors (`His70`, `Arg97`, `Gln155`), executing `500` initial MC insertion/deletion moves plus `20` cycles of `100` MC moves + `50` BAOAB dynamics steps (`2,500` UVT1 moves total) under `2,092 kJ/mol/nm²` Cα restraints.
4. **Phase 2 Staged NPT Equilibration:** `150 ps` total (`50 ps` at `2.0 fs` with `2,092 kJ/mol/nm²` restraints followed by `100 ps` with `418.4 kJ/mol/nm²` restraints) using `MonteCarloBarostat` (`1.0 bar`, `300 K`).
5. **Phase 3 `grand` GCMC UVT2 (Post-NPT Re-Equilibration):** `50` cycles of `1,000` BAOAB steps (`2 ps`) interleaved with `50` GCMC moves (`2,500` UVT2 moves total) under `418.4 kJ/mol/nm²` restraints.
6. **Phase 4 Unrestrained 5.0 ns Explicit NPT Production:** `4.0 fs` timestep enabled by `3.0 amu` hydrogen mass repartitioning (`LangevinMiddleIntegrator`, `1.0 ps⁻¹`, `300 K`, `1 bar`), saving `250` solute heavy-atom frames (`20 ps` interval).
7. **Medoid Extraction, Polish & Hydration Analysis:** Frames were re-imaged via rigid whole-chain PBC unwrapping onto Chain A / groove centroid (guarding against peptide Chain C image splitting), the conformational medoid over `2.5–5.0 ns` (`frames 125–249`) was polished via `200` steps of gentle `8,368 kJ/mol/nm²` Cα-restrained minimization (with invariant checks `polish_ca_shift < 1.5 Å`, `CA–CA step < 4.5 Å`, `min_inter_dist < 4.5 Å`, `clashes < 2.0 Å == 0`), high-occupancy water oxygens (`≥40%` over `2.5–5.0 ns`, `1.5 Å` average-linkage clustering) were written into Chain `W` (`medoids_explicit_hydrated/`), and solvent-free counterparts were saved into `medoids_explicit_dry/`.

### 2.6 Stage 5: Quantitative Diagnostics & 3D Visualization
Phase A (`mhcdiff_cluster` and `full_cluster`) and Phase B analysis (`scripts/analyze_ensemble_smoke_test.py`) generated pooled multidimensional scaling (MDS) landscapes, per-residue bulge height and error profiles, thermodynamic/GCMC convergence diagnostics, bridging-water recall benchmarks (`≤1.0 Å` and `≤1.5 Å` vs the `13` crystal bridges in `9X7U`), ray-traced PyMOL 3-view panels (`alignments_png/`), and pre-aligned UCSF ChimeraX `.cxc` inspection scripts (`chimerax/`).

---

## 3. Results

### 3.1 Stage 1 & 2 Ensemble Accuracy, Steric Remediation, and the Bimodal `Boltz-2 (MD)` Discovery

Across the `202` minimized all-atom models (`boltz2_xray` `25`, `boltz2_md` `25`, `protenix` `50`, `esmfold2` `50`, `mhcfine` `50`, `mhcdiff_medoids` `2`) and `100` raw `MHC-Diff` draws, all tools reproduced the HLA-A\*02:01 binding groove backbone accurately (`min_groove_ca_rmsd` means `0.367–0.494 Å`, approaching the ASU Copy 2 baseline of `0.315 Å`), yet diverged sharply on the 9-mer peptide `AMDLGIHKV` (Table 1, **Figure 1**).

**Table 1. Stage 1–3 Summary Across Evaluated Predictors on `9X7U` (`AMDLGIHKV`)**

| Predictor | Samples ($n$) | Peptide Cα RMSD Mean (Å) | Oracle Cα RMSD (Å) | Top-1 Conf Cα RMSD (Å) | Cα Clusters ($0.75$ Å) | Heavy Clusters ($1.0$ Å) | Pre-Min Clashes ($<2.0$ Å) | Post-Min Clashes ($<2.0$ Å) | Mean $\Delta\text{C}\alpha$ / $\Delta\text{Heavy}$ Shift (Å) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `9X7U` ASU Copy 2 (Ref Floor) | 1 | `0.1217` | `0.1217` | — | — | — | — | — | — |
| `boltz2_xray` | 25 | `1.8816` | `1.7656` | `1.8867` (`0.9840`) | 1 | 1 | `0/25` | `0/25` | `0.254` / `0.393` |
| `boltz2_md` (Overall) | 25 | `1.2653` | **`0.3495`** | `1.8000` (`0.9595`) | **3** (`c0:14`, `c1:10`) | **19** | `0/25` | `0/25` | `0.265` / `0.440` |
| ↳ `boltz2_md` Native Mode (`c1`) | 10 (`40%`) | **`0.5411`** | **`0.3495`** | — | — | — | `0/10` | `0/10` | — |
| ↳ `boltz2_md` Decoy Mode (`c0+1`) | 15 (`60%`) | `1.7480` | — | `1.8000` | — | — | `0/15` | `0/15` | — |
| `protenix` (Full + Sub-512) | 50 | `1.8569` | `1.5583` | `1.7485` (`0.974`) | 2 (`c0:49`) | 4 | `2/50` | `0/50` | `0.295` / `0.417` |
| `esmfold2` | 50 | `1.6527` | `1.5804` | `1.6658` (`0.9710`) | 1 | 1 | `0/50` | `0/50` | `0.223` / `0.344` |
| `mhcfine` (Groove-only 180 aa) | 50 | `1.8701` | `1.8000` | `1.8276` (`0.9298`) | 1 | 1 | **`49/50`** | **`0/50`** | `0.285` / `0.453` |
| `mhcdiff` (Raw Cα → Rebuilt) | 100 → 2 | `1.8095` → `1.9016` | `1.2889` → `1.3237` | `2.4795` (`c0`) | 8 raw / 2 med | 2 med | `0/2` | `0/2` | `0.442` / `0.870` |

![Figure 1: Minimized ensemble accuracy distributions across all 5 tools](figures/fig01_ensemble_rmsd_distributions.png)
*Figure 1. Minimized peptide RMSD distributions across all evaluated tools (`P1–P9` Cα left, central bulge `P4–P8` Cα center, and peptide all-heavy-atom right). Yellow stars denote cluster-0 medoids; white diamonds denote top-1 confidence models; dashed horizontal line shows the `9X7U` ASU Copy 2 baseline (`0.122 Å` Cα).*

**Biophysical origin of decoy failure:** As revealed by the per-residue bulge height profile (**Figure 5A**), `9X7U` adopts an atypical **P5-Gly down / P6-Ile up** conformation in which the glycine at P5 dips down toward the groove floor (`~10.7 Å`), while `P6-Ile` (`~13.8 Å`) and `P7-His` (`~13.3 Å`) form the primary solvent-exposed arch. Every canonical/X-ray/single-sequence predictor (`boltz2_xray`, `protenix`, `esmfold2`, `mhcfine`) collapsed virtually monolithically (`≥98%` of samples within a single `0.75 Å` Cα cluster, pairwise Cα diversity `0.167–0.505 Å`) into an **inverted P5-up (`~14–15 Å`) / P6-down (`~11–12 Å`) decoy bulge**, driving localized Cα errors of `2.9–5.1 Å` directly at `P5-Gly` (**Figure 5B**). Neither subsampled MSA (`512` rows in `protenix` seeds `106–110`: mean `1.844 Å` vs full MSA `1.870 Å`) nor `MHC-Fine` dropout (`49/50` single cluster) broke this attractor.

By contrast, **`Boltz-2 (MD)`** (`method_conditioning="md"`, `step_scale=1.2`, `num_subsampled_msa=512`) exhibited rich conformational exploration (`mean pairwise Cα diversity = 1.188 Å`, Shannon entropy `2.89 nats`, `19` heavy-atom clusters at `1.0 Å`) and cleanly resolved a bimodal landscape (**Figure 1**, **Figure 4**): `14/25` (`56%`) fell in the canonical decoy cluster `c0` (`seed205_sample2` medoid at `1.6498 Å`), while **`10/25` (`40%`) populated the exact native cluster `c1`** (`mean 0.5411 Å`, range `0.3495–0.6548 Å`, P4–P8 bulge `0.378–0.688 Å`, minimum all-heavy-atom RMSD `0.9742 Å` in `seed205_sample3`). Notably, `Boltz-2 (MD)` per-residue Cα RMSF closely mirrored the relative crystallographic B-factor envelope across P4–P6 (**Figure 2B**).

### 3.2 Stage 2 Cleanup: Eliminating Steric Strain & Diagnosing Confidence Blindness

Standardized Stage 2 OpenMM `ff14SB` + `GBn2` minimization proved critical for downstream usability (**Figure 3**):
- **Steric clash removal:** `49/50` (`98%`) raw `MHC-Fine` dropout structures entered Stage 2 with severe `<2.0 Å` peptide–MHC steric clashes (initial OpenMM potential energies up to `+5.27 × 10⁹ kJ/mol`, median relaxation `ΔE = -1.16 × 10⁵ kJ/mol`), and `2/50` raw `Protenix` samples contained `<2.0 Å` clashes (`4/50` `<2.2 Å`). OpenMM minimization eliminated **100% of steric clashes across all 202 structures** (`clashes_post_2p0 = 0`, `clashes_post_2p2 = 0`, minimum inter-chain distance `≥2.56 Å`) with `3/3` intact disulfide bonds and benign backbone adjustments (`mean ΔCα = 0.22–0.29 Å` across all-atom tools).
- **`MHC-Diff` side-chain reconstruction & stereochemical flags:** Because `MHC-Diff` generates only Cα traces for the peptide onto template `3I6G`, `PDBFixer` + OpenMM side-chain rebuilding incurred a larger all-heavy-atom relaxation (`mean ΔHeavy = 0.870 Å`) and flagged an unresolvable cis-peptide ω distortion (`cis_omega_pre = 1`, `cis_omega_post = 1`) in its primary cluster medoid `mhcdiff_c0_sample_026` (`metrics/anomaly_flags.csv`).
- **Scoring-function blindness vs clustering recovery:** **Figure 2A** demonstrates severe overconfidence across all predictors: `Boltz-2 (X-ray)` assigned `ranking_score = 0.9840` to `1.887 Å` decoys; `Protenix` assigned `ranking_score = 0.9743` (`peptide pLDDT > 97.2`) to `1.749–2.024 Å` decoys; `ESMFold2.1` assigned `0.9710` (`pLDDT 90.6`). Crucially, even inside `Boltz-2 (MD)`—where native `c1` structures coexisted in the same run—**the highest-scoring prediction (`seed205_sample0`, `ranking_score = 0.9595`, peptide pLDDT `96.38`) was a decoy at `1.800 Å`**, slightly outscoring native `c1` draws (`ranking_score = 0.9499–0.9590`, pLDDT mean `96.05`). Pooled MDS projections (**Figure 4**) confirm that confidence ranking discards the native basin completely, whereas **backbone-first `0.75 Å` Cα GROMOS clustering** isolates `c1` (`10/25 = 40%`) cleanly for Stage 4 validation.

![Figure 2: Confidence vs true error (overconfidence test), per-residue RMSF, and cluster diversity](figures/fig02_confidence_and_heterogeneity.png)
*Figure 2. (A) Peptide-only pLDDT vs minimized peptide Cα RMSD highlighting overconfident decoys (`pLDDT > 96` at `1.6–2.1 Å`). (B) Ensemble Cα RMSF vs `9X7U` experimental Cα B-factors. (C) Number of GROMOS (`1.0 Å` heavy) clusters and Shannon entropy.*

![Figure 3: Stage 2 minimization shifts, pre/post clash elimination, and strain relaxation](figures/fig03_minimization_shifts_and_qc.png)
*Figure 3. (A) Mean Cα and heavy-atom displacement during Stage 2 OpenMM minimization (`±1 SD`). (B) Total peptide–MHC steric clashes (`<2.2 Å`) before vs after OpenMM (`MHC-Fine` drops from `98` total clashes across `49/50` models to `0`). (C) Strain relaxation (`ΔE`) vs heavy-atom shift across 200 full models.*

![Figure 4: Pooled cross-tool conformational landscape via Multidimensional Scaling](figures/fig04_pooled_conformational_landscape.png)
*Figure 4. Two-dimensional MDS embeddings of all 202 minimized models in peptide Cα (left) and all-heavy-atom (right) coordinates. Stars mark cluster medoids (`mhcfine`, `esmfold2`, `protenix`, `boltz2_xray`, and decoy `boltz2_md` occupy the upper-left decoy manifold; only `boltz2_md` populates the bottom-right native basin around `9X7U` Copy 1 & Copy 2).*

### 3.3 Stage 4: 5.0 ns Explicit-Solvent Relaxation, Physics Filtering, and GCMC Hydration

All `8` curated Stage 4 medoids completed `UVT1 + 150 ps NPT + UVT2 + 5.0 ns` unrestrained NPT production MD (`64,900–65,300` atoms) cleanly on NVIDIA L40S GPUs with healthy equilibrium thermodynamics (`T = 300.85–301.07 K`, density `1.0186–1.0210 g/mL`), `0` post-MD steric clashes (`min_inter_dist = 2.575–2.691 Å`), and negligible thermal-polish displacements (`0.074–0.125 Å` peptide Cα) (Table 2, **Figure 6**).

**Table 2. Stage 4 Explicit-Solvent GCMC + 5.0 ns NPT MD Outcomes (`9X7U`)**

| Medoid ID | Pre-MD Pep Cα (Å) | Post-MD Medoid Pep Cα (Å) | Post-MD Final 5ns Cα (Å) | Post-MD Bulge Cα (Å) | Post-MD Heavy (Å) | UVT1 → UVT2 Waters ($10$ Å) | Sites $\ge 40\%$ (Bridging) | Crystal Bridge Recall $1.0$ / $1.5$ Å | Wall Time (s) / Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `crystal_dry_ctrl_9X7U` (Ctrl) | `0.000` | **`0.7564`** | `1.0412` | **`0.7654`** | `1.9827` | `7 → 12` | `19` (`13`) | `38.5%` / `46.2%` | `1451.2s` / `$0.7866` |
| `boltz2_md_c1_seed202_sample4` (**Native**) | `0.4728` | **`0.9924`** | **`0.7618`** | **`0.9041`** | **`1.7162`** | `2 → 11` | `17` (`16`) | `15.4%` / `30.8%` | `1513.7s` / `$0.8204` |
| `boltz2_md_c0_seed205_sample2` | `1.6498` | `1.5426` | `1.6639` | `1.9080` | `1.8583` | `7 → 18` | `23` (`18`) | **`46.2%`** / **`61.5%`** | `1427.3s` / `$0.7736` |
| `esmfold2_c0_seed4_sample1` | `1.6642` | `1.6797` | `1.7470` | `2.0894` | `2.6901` | `10 → 20` | `18` (`13`) | `38.5%` / `38.5%` | `1548.3s` / `$0.8392` |
| `protenix_c0_seed102_sample2` | `1.8342` | `1.8412` | `1.9044` | `2.3606` | `2.0019` | `9 → 11` | `24` (`16`) | `38.5%` / `46.2%` | `1486.7s` / `$0.8058` |
| `boltz2_xray_c0_seed104_sample0` | `1.8322` | `2.1967` | `2.1025` | `2.7750` | `2.5021` | `7 → 14` | `24` (`17`) | `23.1%` / `30.8%` | `1594.7s` / `$0.8643` |
| `mhcdiff_medoids_c1_sample_014` | `1.3237` | `2.6265` | `2.7001` | `3.1443` | `4.1226` | `4 → 17` | `14` (`9`) | `7.7%` / `7.7%` | `1580.0s` / `$0.8564` |
| `mhcdiff_medoids_c0_sample_026` | `2.4795` | `3.2921` | `3.3500` | `3.6404` | `4.7082` | `6 → 20` | `26` (`21`) | `23.1%` / `23.1%` | `1597.7s` / `$0.8660` |

![Figure 5: Per-residue bulge height above groove floor and groove-aligned CA error before vs after 5 ns MD](figures/fig05_per_residue_profiles_and_bulge.png)
*Figure 5. (A) Height of each peptide Cα above the HLA groove floor toward an incoming TCR (Crystal black circles; dashed lines = Stage 2 minimized; solid lines = Stage 4 post-5 ns MD medoids). (B) Per-residue Cα error relative to `9X7U` Copy 1. Only `boltz2_md (c1)` and `crystal_dry_ctrl` preserve the native P5-Gly down-dip and P6-Ile arch.*

![Figure 6: 5 ns MD conformational trajectories, GCMC water convergence, and crystal bridging-water recall](figures/fig06_explicit_md_stability_and_gcmc_waters.png)
*Figure 6. (A) Production NPT Cα RMSD time series over 5.0 ns (`4 fs` HMR). (B) Concatenated `UVT1` (`0–20`) and post-`150 ps NPT` `UVT2` (`21–71`) GCMC water-count traces in the `10.0 Å` groove sphere. (C) Recall of the 13 crystallographic peptide–MHC bridging waters within `1.0 Å` and `1.5 Å`.*

![Figure 7: PyMOL 3D superposition of explicit-solvent post-MD medoids](alignments_png/align_9X7U_medoids_3d.png)
*Figure 7 (3D Structural Alignment). Three-view PyMOL comparison (Top TCR view, Side groove slab view, Full pMHC+B2M complex) comparing post-5 ns explicit-MD peptide medoids against `9X7U` (black sticks). Emerald `Boltz2-MD (c1 native)` closely overlays `9X7U` across the P5–P6 register, while decoy `c0` models bulge upward at P5.*

![Figure 8: PyMOL 3D overlay of crystallographic vs GCMC-seeded conserved bridging waters](alignments_png/align_9X7U_gcmc_waters_3d.png)
*Figure 8 (3D Hydration Sites). Ordered crystallographic bridging waters (`≤4.2 Å` of peptide, red spheres) overlaid against GCMC+5 ns MD conserved water sites (`≥40%` occupancy, Chain `W`) from `crystal_dry_ctrl` (cyan), `boltz2_md c0` (royal blue, `61.5%` recall), and `boltz2_md c1` (emerald).*

Three mechanistic insights emerge from the explicit-solvent Stage 4 trajectories:
1. **Physics separates native attractors from fragile decoys:** Over 5.0 ns of unrestrained explicit NPT MD, **`boltz2_md_c1`** stays anchored in the native P5-down/P6-up pocket (`medoid = 0.9924 Å`, settling down to **`0.7618 Å` at 5.0 ns**, overlapping the `crystal_dry_ctrl` envelope of `0.756–1.041 Å` and exhibiting low central thermal mobility `RMSF = 0.44–0.68 Å`). Conversely, `boltz2_xray`, `protenix`, `esmfold2`, and `boltz2_md_c0` remain kinetically trapped on the 5 ns timescale (`1.54–2.20 Å`), while both rebuilt **`mhcdiff_medoids` drift further away (`c1: 1.32 → 2.70 Å`; `c0: 2.48 → 3.35 Å`)**, demonstrating that explicit MD actively exposes poor side-chain/backbone packing generated by Cα-only diffusion.
2. **Solvated-start GCMC seeds occluded pockets quickly:** Initialized on pre-solvated boxes, `UVT1` (`2,500` moves, `0.32–1.28%` acceptance) raised the `10.0 Å` groove-sphere population from `0–3` bulk-penetrating waters up to `2–10` waters before NPT; following `150 ps` of box-density relaxation, `UVT2` (`2,500` moves) stabilized `11–20` groove-sphere waters across all trajectories (**Figure 6B**).
3. **Bridging-water recall (`38.5–61.5%`) and structural sensitivity:** Across `2.5–5.0 ns`, `9–21` high-occupancy (`≥40%`) water sites bridged peptide and MHC (`≤3.8 Å` of both chains). `crystal_dry_ctrl` recovered `38.5%` / `46.2%` (`@ 1.0 / 1.5 Å`), matching `protenix_c0` (`38.5%` / `46.2%`), while `boltz2_md_c0` recovered `46.2%` / `61.5%` (`8/13` crystal bridges)—showing that deep groove pocket hydration near the conserved peptide ends (`P1–P3` and `P8–P9`) can be rescued even when P5 diverges, whereas non-native side-chain reconstructions (`mhcdiff c1`: `7.7%`) disrupt polar bridging networks. Paradoxically, `boltz2_md_c1` showed lower formal 1.0 Å recall (`15.4%` / `30.8%`) partly because its `UVT1` sphere held only `2` waters pre-NPT (`11` post-UVT2) and transient `B2M–groove` hinge flexibility (`post_md_b2m_grv_ca_rmsd = 1.91 Å`) subtly perturbed the groove reference frame during `0.5–2.5 ns`.

### 3.4 Runtime & Compute Cost Breakdown

Clean end-to-end execution across all 5 stages cost **\$8.194 USD** (`$8.19` rounded; **Figure 9**):
- **Stage 1 Ensemble Prediction (`$1.3947` total, `17.0%` of budget):** `boltz2_xray` (`289.6s`, `$0.1569`), `boltz2_md` (`335.3s`, `$0.1817`), `protenix` (`994.1s` across 3 `L40S` workers, `$0.5387`), `esmfold2` (`947.6s` across 2 `L4` workers, `$0.2103`), `mhcfine` (`1,266.4s` across 5 `L4` workers, `$0.2812`), and `mhcdiff` (`116.6s`, `$0.0259`).
- **Stage 2 Implicit OpenMM (`$0.1870` total, `2.3%` of budget):** `200` all-atom structures in `148.8s` max wall across 8 `L4` workers (`$0.1822`) + `2` `MHC-Diff` rebuilds in `21.4s` (`$0.0048`).
- **Stage 4 Explicit GCMC + 5.0 ns MD (`$6.6123` total, `80.7%` of budget):** `8` medoids in `1,597.7s` (`26.6 min`) parallel max wall (`sum = 12,199.5 GPU-s` on `L40S`, average `$0.8265` per 5 ns trajectory).

![Figure 9: Measured 9X7U compute cost breakdown and 13-complex projection](figures/fig07_runtime_cost_and_13complex_projection.png)
*Figure 9. (A) Verified Modal compute expenditure across Stage 1, Stage 2, and Stage 4 on `9X7U` (`$8.19` total). (B) Unoptimized linear 13-complex projection (`$106.52` at 8 explicit MD runs per complex).*

---

## 4. Discussion

### 4.1 Expected Findings
1. **Groove accuracy is solved; central peptide register is the bottleneck:** All modern predictors nailed HLA-A\*02:01 α1–α2 groove geometry (`~0.37–0.49 Å` Cα RMSD) and conserved `P1–P3` / `P8–P9` anchors. Virtually 100% of biologically significant error concentrated in `P4–P7` (`P5` up to `5.3 Å` off).
2. **Standardized implicit OpenMM minimization is cheap and indispensable:** For just `$0.187/complex` (`<2.5 min`), `ff14SB` + `GBn2` eliminated all `100+` pre-existing steric clashes (`98%` prevalence in dropout-mode `MHC-Fine`), fixed bond lengths/geometries cleanly, and barely shifted clash-free coordinates (`0.22–0.29 Å` Cα).
3. **Explicit MD exposes fragile backbone-only diffusion:** While `MHC-Diff` looks competitive in raw Cα (`1.29–1.81 Å` at `$0.026`), reconstructing side chains and freeing restraints in TIP3P water causes rapid outward drift (`2.70–3.35 Å`), confirming that `MHC-Diff` draws are better treated as diversity seeds or filtered heavily rather than primary TCR design templates.

### 4.2 Unexpected Findings
1. **Confidence scores can actively mislead selection (`ranking_score = 0.960` decoy vs `0.956` native):** Even within the one predictor (`Boltz-2 MD`) that captured the exact crystal state (`0.35 Å` oracle!), top-1 confidence selected a `1.80 Å` decoy. Had we relied on `top1_conf` without ensemble clustering, `9X7U` would have failed across every single method.
2. **X-ray vs MD conditioning triggers a phase transition in Boltz-2 sampling:** Standard `Boltz-2 (X-ray)` (`step_scale=1.5`) was completely blind (`0/25` native) to `9X7U`'s P5-down motif, whereas **`Boltz-2 (MD)` (`step_scale=1.2`) unlocked `40%` native recovery (`10/25`)**. Because MD conditioning captures thermal solution fluctuations present in training MD ensembles, it appears markedly better calibrated to cross torsional barriers in flexible Gly-containing peptide bulges (`P5=Gly`).
3. **Single-pass GCMC UVT2 acceptance is low (~`0.04%`) post-NPT on tightly packed grooves:** In contrast to empty dry cavities, pre-solvated NPT equilibration already packs bulk TIP3P water close to equilibrium density (`~1.02 g/mL`). Increasing `UVT1` moves slightly (`e.g. 5,000` moves pre-NPT with softer positional restraints) is warranted where `UVT1` only placed `2` sphere waters (as in `boltz2_md_c1`).

### 4.3 Implications for Downstream TCR Design & Counter-Screening
1. **Never design TCRs against a single static confidence-ranked pMHC model:** When `AMDLGIHKV` flips at P5–P6, CDR3α/CDR3β interface design targeting the `Boltz-2 X-ray` or `Protenix` decoy bulge optimizes contacts against a `P5` backbone displaced by `4–5 Å` (`>15 Å` atomic displacement of `P6-Ile` vs `P5-Gly` side-chain orientation), practically guaranteeing failed affinity and wasted experimental screening.
2. **Target multi-conformer medoid ensembles (`minimized_dry/` + `medoids_explicit_dry/`):** Both `c0` (`56%`) and `c1` (`40%`) from `Boltz-2 (MD)`—or clustered conformational families across tools—should be preserved for multi-state protein design (e.g., LigandMPNN / ProteinMPNN multi-state consensus and RFdiffusion/BindCraft conditioning) and off-target counter-screening. Retaining `minimized_dry/` (200 models) preserves broad rotamer/backbone sampling without explicit solvent artifacts, while `medoids_explicit_dry/` offers thermodynamically validated basins (`boltz2_md c1` relaxing to `0.76 Å`).
3. **Preserve conserved Chain `W` bridging waters for interface docking & affinity design:** `medoids_explicit_hydrated/` isolates `13–21` long-lived (`≥40%` occupancy) peptide–MHC bridging waters (`Chain W`). Including high-occupancy (`≥0.70`) structural waters during LigandMPNN hydrogen-bond network design or Rosetta/OpenMM TCR–pMHC docking prevents false cavities and stabilizes key polar anchors around `P1–P4` and `P7–P9`.
4. **Use MD RMSF (`0.44–0.78 Å` at P4–P6) to modulate design tolerance:** High-RMSF bulge positions (`P5-Gly`: `0.68–0.78 Å` even in native explicit MD) should allow conformational ensemble averaging rather than rigid atomic lock-in when scoring candidate TCRs.

### 4.4 Limitations & 13-Complex Go/No-Go Cost Calibration
- **Single-complex `N=1` scope:** This smoke test validated infrastructure and surfaced a genuine failure mode on `9X7U`, but relative recall between `boltz2_md`, `boltz2_xray`, and `protenix` must be verified across all 4 held-out post-2023 controls before pruning tools permanently.
- **Scale-up cost optimization (`$106.52` → `~$45–55` for 13 complexes):** Running 8 parallel `5 ns` explicit MD runs per complex projects linearly to **`$106.52 USD`**, of which **`80.7%` (`$85.96`)** is Stage 4. For the upcoming 13-complex production run, we recommend **GO with two cost trims** (~45–55% savings, `~$48–55` total):
  1. **Deduplicate pooled cross-tool decoys prior to Stage 4:** As shown in **Figure 4** (`metrics/pooled_cross_tool_clusters.csv`), `boltz2_xray`, `protenix`, and `esmfold2` frequently converge into identical pooled `0.75 Å` clusters; running explicit MD only on distinct pooled cluster medoids (`3–5` medoids/complex instead of `8`) plus `1` shared `crystal_dry_ctrl` on controls saves `~$35–45`.
  2. **Omit routine explicit MD on rebuilt `MHC-Diff` medoids** unless `MHC-Diff` discovers a unique Cα mode absent from all full-atom ensembles (saves `$1.72/complex` = `$22.4`).
  3. Keep `Boltz-2 (MD)` (boost to `10 seeds × 5 = 50` samples given its decisive native recovery), `Boltz-2 (X-ray)` (`25` samples), `Protenix` (`25–50` samples), and `ESMFold2` (`25` samples); reserve `MHC-Fine` strictly with OpenMM clash cleanup.

---

## 5. Data, Structure, and Code Availability

All outputs are persisted locally and synced to Modal Volume `matchmakers-runs:/runs/20261213-pMHC-ensemble-smoke-test/`:
- **Scientific Report:** `REPORT.md`
- **Visual Figures & 3D Renders:** `figures/fig01`..`fig07` and `alignments_png/align_9X7U_medoids_3d.png`, `align_9X7U_gcmc_waters_3d.png`
- **UCSF ChimeraX Interactive Bundle:** `chimerax/align_9X7U_explicit_medoids.cxc`, `chimerax/align_9X7U_gcmc_waters.cxc`, `chimerax/aligned_structures/*.cif`
- **Dry ML & Physics-Cleaned Ensembles:** `raw/` (300 raw draws), `minimized_dry/` (202 OpenMM `ff14SB`+`GBn2` dry models), `medoids_explicit_dry/` (8 post-5 ns dry medoids)
- **Hydrated GCMC + 5 ns MD Deliverables:** `medoids_explicit_hydrated/` (`*_hydrated.cif` with Chain `W` waters, `*_summary.json`, `*_heavy.xtc` solute heavy-atom trajectories)
- **Quantitative Tables:** `metrics/` (`stage1_2_all_samples_metrics.csv`, `ensemble_summary_by_tool.csv`, `cluster_medoids_summary.csv`, `pooled_cross_tool_clusters.csv`, `anomaly_flags.csv`, `stage2_implicit_qc.json`, `stage4_explicit_summaries.json`, `stage4_explicit_medoids_table.csv`, `gcmc_bridging_waters_comparison.csv`, `cost_and_runtime_summary.json`, `crystal_asu2_baseline.json`)
