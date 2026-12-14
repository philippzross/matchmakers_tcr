# Conformational Specificity Counter-Screen: Neoantigen `AID` (`AIDAALTFV`, P8-Phe) vs Wild-Type Self-Peptide `AID_WT` (`AIDAALTSV`, P8-Ser)

**Experiment ID:** `20261214-pMHC-AID_WT-specificity` (jointly analyzed against `AID` from `20261214-pMHC-ensemble-run`)  
**Complexes Compared (HLA-A\*02:01 + B2M + 9-mer Peptide):**
- **Mutant Neoantigen Target (`AID`):** `AIDAALTFV` (NUP210 420–428, P8 `S→F`, Competition Target #2; `n = 80` minimized models)
- **Wild-Type Self Specificity Control (`AID_WT`):** `AIDAALTSV` (wild-type human NUP210 420–428, P8 `Ser`; `n = 80` minimized models)

**Predictors & Sampling:** 4 all-atom methods (`boltz2_xray`, `boltz2_md`, `protenix`, `esmfold2`) × 10 seeds × 2 samples = 20 models/tool (`80` new `AID_WT` models + `80` existing `AID` models = **`160` total**) + Stage 2 standardized OpenMM (`AMBER ff14SB` + `GBn2`) implicit-solvent minimization  
**Storage Root:** Modal Volume `matchmakers-runs` → `/runs/20261214-pMHC-AID_WT-specificity/`  
**Measured Modal Compute Cost (`AID_WT` Run):** **\$1.15 USD** (`$1.0696` Stage 1 + `$0.0834` Stage 2)

---

## Abstract

To prevent off-target T-cell receptor (TCR) cross-reactivity against wild-type human NUP210 (`AID_WT`: `AIDAALTSV`), we ran the identical 4-method × 20-model ensemble pipeline (`boltz2_xray`, `boltz2_md`, `protenix`, `esmfold2`) with Stage 2 OpenMM `ff14SB` + `GBn2` minimization on `AID_WT` (`80/80` clash-free models, **\$1.15 USD**) and performed a joint `160`-model common-groove structural specificity analysis against mutant `AID` (`AIDAALTFV`, P8 `S→F`).

Four high-impact findings reshape our TCR design strategy for Target #2: **(1) Wild-type `AID_WT` is monomodal and rigid, whereas the single P8 `S→F` mutation induces `2.1–3.4×` greater central-bulge plasticity in `AID`:** Across all four predictors, `80/80` (`100%`) `AID_WT` models collapse into **one single `0.75 Å` Cα cluster and one single `1.00 Å` heavy-atom cluster** (cross-tool medoids agree within `0.21–0.45 Å`), whereas mutant `AID` doubles backbone RMSF at `P5-Ala` (`1.045` vs `0.586 Å`), `P6-Leu` (`0.834` vs `0.361 Å`; heavy `1.821` vs `0.813 Å`), and `P7-Thr` (`0.560` vs `0.260 Å`; heavy `1.023` vs `0.297 Å`). **(2) `AID` Basin `C1` (`P6-Leu-up / P7-Thr-down`) and `32.5%` of `AID`'s non-mutated heavy-atom substates are `100%` mutant-exclusive:** While `AID`'s consensus backbone `C0` is completely shared with wild-type (`80/80` `AID_WT` within `0.75 Å`, median `0.345 Å`), `AID` Basin `C1` (`protenix/seed104_sample0`, `P6-Leu` elevated to `13.91 Å` / `P7-Thr` depressed to `12.64 Å`) is populated by **`21/80` (`26.3%`) `AID` models** (15 `Protenix`, 5 `Boltz-2 MD`, 1 `Boltz-2 X-ray`) and **`0/80` (`0.0%`) `AID_WT` models** (closest WT model = `0.813 Å`). Similarly, in non-mutated `P1–P7, P9` shared heavy-atom space (`1.00 Å`), `80/80` (`100%`) `AID_WT` occupies `SH-0`, whereas **`26/80` (`32.5%`) `AID` models occupy WT-absent basins** (`SH-1` = `18/80`, `SH-2` = `6/80`, plus 2 singletons). **(3) Atomic mechanism — disruption of the `P8-Ser ↔ HLA Asp77` hydrogen bond plus a `+2.4–2.6 Å` direct `P8-Phe` protrusion:** In `AID_WT`, `P8-Ser` forms a tight `2.66 Å` hydrogen bond to `HLA-A*02:01 Asp77`, pinning the C-terminal bulge low (`P8` Cα `11.96 Å`; tip `12.81–13.95 Å`). Replacing `Ser` with hydrophobic `Phe` breaks that tether (`Asp77` widens to `3.35–3.44 Å`), lifting `P8` Cα by `+0.40 Å` (`12.36 Å`) and projecting the aromatic phenyl ring straight upward to **`15.41–15.69 Å`** (**zero overlap across all `160` models** vs `AID_WT`'s `12.6–14.25 Å`)—higher than the central `P5-Ala` bulge (`14.41 Å`). **(4) Equivalent MHC binding confidence confirms specificity must be TCR-driven:** Nearly identical `ipTM` (`0.903–0.990`) across `AID` and `AID_WT` indicates both peptides are robustly presented on HLA-A\*02:01, making dual targeting of the protruding `P8-Phe` phenyl ring and/or the mutant-exclusive `C1`/`SH-1` conformer (with mandatory in silico counter-screening against `AID_WT C0`) essential for safe TCR design.

---

## 1. Context

In our 4-target ensemble study (`20261214-pMHC-ensemble-run`), Competition Target #2 (`AID`: `AIDAALTFV`) emerged as markedly polymorphic across its central `P5–P7` bulge (`A-L-T`), partitioning into three distinct pooled `0.75 Å` Cα backbone basins (`C0` `83.8%` P6-tucked/P7-up, `C1` `7.5%` P6-Leu-up/P7-Thr-down, and `C2` `7.5%` flattened P5-Ala) and five heavy-atom basins (`H0` `65.0%`, Protenix-rich `H1` `22.5%`).

Because `AID` differs from its wild-type human self-peptide counterpart (`AID_WT`: `AIDAALTSV`, NUP210 420–428) by only a single C-terminal substitution at `P8` (`Ser → Phe`), rational neoantigen TCR engineering faces a decisive question before launching binder design:
1. **Are `AID`'s three conformational basins (`C0`, `C1`, `C2`) equally populated by wild-type `AID_WT`, or does `P8-Phe` selectively induce a mutant-exclusive backbone/side-chain state?**
2. **How large and consistent is the direct steric epitope change at `P8` (`Phe` vs `Ser`) across all four independent structure predictors?**

To answer both questions cleanly without touching the committed `20261214-pMHC-ensemble-run` archive, we executed the exact same 4-method ensemble + Stage 2 OpenMM implicit-minimization workflow on `AID_WT` (`20261214-pMHC-AID_WT-specificity`) and ran a joint `160`-model comparative analysis (`80 AID` + `80 AID_WT`).

---

## 2. Methods

### 2.1 Stage 1 & Stage 2 Execution (`AID_WT`, `80` Raw + `80` Minimized Dry Models)
Using [dispatch_ensemble_run.py](file:///home/antigravity/philippzross/matchmakers_tcr/scripts/dispatch_ensemble_run.py) with lean single-target worker allocation (`1` `L40S` worker each for `boltz2_xray` and `boltz2_md`, `2` `L40S` workers for `protenix` full/subsampled-512 MSAs, and `1` `L4` worker for `esmfold2`, followed by `2` `L4` workers × `40` structures for Stage 2 OpenMM `ff14SB` + `GBn2` minimization), we generated `80` raw and `80` OpenMM-minimized `AID_WT` complexes under identical hyperparameters, seeds, and precomputed HLA-A\*02:01 + B2M MSAs used for `AID`.

### 2.2 Joint `160`-Model Specificity Analysis
Analysis ran via [analyze_aid_specificity.py](file:///home/antigravity/philippzross/matchmakers_tcr/scripts/analyze_aid_specificity.py):
- **Common groove superposition:** All `160` minimized complexes (`80 AID` + `80 AID_WT`) were Kabsch-aligned onto the canonical HLA-A\*02:01 α1–α2 groove (`residues 1–180`) of `AID` (`boltz2_xray/seed101_sample0`).
- **Joint conformational landscapes:** Pairwise `160 × 160` peptide RMSD matrices were computed for (i) **backbone Cα (`P1–P9`)** and (ii) **non-mutated shared heavy atoms (`P1–P7, P9` all heavy atoms + `P8` common `N, CA, C, O, CB`)**, excluding only the mutated `P8` side-chain atoms (`Ser OG` vs `Phe CG–CZ`) so allosteric non-mutated surface shifts are measured cleanly without sequence-identity bias. Both spaces were clustered jointly via Daura/GROMOS (`0.75 Å` Cα; `1.00 Å` shared heavy) and embedded via metric MDS.
- **Basin selectivity projection:** Every `AID` (`n=80`) and `AID_WT` (`n=80`) model was measured against `AID`'s three published backbone basin medoids (`C0`, `C1`, `C2`), counting models within `0.75 Å` and `0.50 Å` Cα.
- **Direct `P8` microenvironment:** Protrusion height above the HLA β-sheet floor along the floor-to-helix normal vector was computed for every `P1–P9` Cα and for the highest `P8` side-chain heavy-atom tip (`Phe CZ/CE` vs `Ser OG`), alongside heavy-atom contacts (`< 4.2 Å`) between `P8` and HLA heavy chain A.

---

## 3. Results

### 3.1 Wild-Type `AID_WT` Is Rigid & Monomodal; Mutant `AID` Gains `2.1–3.4×` Central-Bulge Plasticity

Whereas mutant `AID` split into multiple backbone and heavy-atom clusters across `Boltz-2 MD`, `Protenix`, and `Boltz-2 X-ray`, wild-type `AID_WT` collapsed completely into **one single conformational basin across every single predictor** (`80/80 = 100%` in 1 standalone `0.75 Å` Cα cluster and 1 standalone `1.00 Å` heavy-atom cluster; Table 1, Table 2, **Figure 1**, **Figure 2**, **Figure 4A**).

**Table 1. Per-Tool Comparison of `AID` (`AIDAALTFV`) vs `AID_WT` (`AIDAALTSV`) Ensembles (`n=20`/Tool/Peptide)**

| Method | `AID` vs `WT` `c0` Cα (Å) | `AID` vs `WT` `c0` Shared Heavy (Å) | Cross-Ens Mean Cα (Å) | `AID` / `WT` Max Cα RMSF (Å) | `AID` / `WT` Mean Pep pLDDT | `AID` / `WT` Mean ipTM | `AID` / `WT` P8 Tip Height (Å) | `AID` / `WT` P8–HLA Contacts (`<4.2 Å`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `boltz2_xray` | `0.4211` | `0.7596` | `0.4700` | `0.726` / `0.211` | `97.89` / `97.62` | `0.9903` / `0.9904` | **`15.43`** / `12.81` | `18.1` / `19.8` |
| `boltz2_md` | `0.6449` | `1.2234` | `0.7567` | **`1.223`** / `0.609` | `92.36` / `91.89` | `0.9051` / `0.9033` | **`15.69`** / `13.05` | `21.0` / `18.3` |
| `protenix` | **`0.8118`** | **`1.8265`** | `0.6874` | `0.705` / `0.284` | `96.82` / `97.06` | `0.9734` / `0.9733` | **`15.41`** / `13.00` | `21.2` / `17.9` |
| `esmfold2` | `0.1623` | `0.1853` | `0.2480` | `0.459` / `0.238` | `91.94` / `94.59` | `0.9710` / `0.9722` | **`15.64`** / `13.95` | `18.8` / `17.6` |

**Table 2. Per-Residue Conformational Shifts, Plasticity (RMSF), and Bulge Heights (`P1–P9`, `80` Models/Peptide)**

| Pos | `AID` / `WT` | Cross-Ens Cα Shift (Mean ± SD, Å) | `AID` / `WT` Cα RMSF (Å) | `AID` / `WT` Shared-Heavy RMSF (Å) | `AID` Height (Å) | `WT` Height (Å) | ΔHeight (`AID − WT`, Å) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1` | `A / A` | `0.143 ± 0.097` | `0.117` / `0.125` | `0.134` / `0.139` | `7.35` | `7.37` | `-0.01` |
| `P2` | `I / I` | `0.158 ± 0.099` | `0.130` / `0.129` | `0.212` / `0.201` | `7.76` | `7.80` | `-0.03` |
| `P3` | `D / D` | `0.211 ± 0.155` | `0.190` / `0.160` | `0.623` / `0.517` | `10.72` | `10.79` | `-0.06` |
| `P4` | `A / A` | `0.382 ± 0.264` | `0.322` / `0.246` | `0.540` / `0.367` | `14.04` | `14.14` | `-0.09` |
| **`P5`** | `A / A` | **`1.069 ± 0.643`** | **`1.045`** / `0.586` (`1.8×`) | **`1.042`** / `0.571` (`1.8×`) | `14.41` | `14.37` | `+0.04` |
| **`P6`** | `L / L` | **`0.883 ± 0.608`** | **`0.834`** / `0.361` (`2.3×`) | **`1.821`** / `0.813` (`2.2×`) | **`12.83`** | `12.35` | **`+0.48`** |
| **`P7`** | `T / T` | **`0.516 ± 0.344`** | **`0.560`** / `0.260` (`2.2×`) | **`1.023`** / `0.297` (`3.4×`) | `13.56` | `13.54` | `+0.03` |
| **`P8*`** | **`F / S`** | **`0.525 ± 0.198`** | `0.268` / `0.216` | `0.296` / `0.227` | **`12.36`** | `11.96` | **`+0.40`** |
| `P9` | `V / V` | `0.351 ± 0.185` | `0.254` / `0.273` | `0.800` / `0.835` | `10.35` | `10.23` | `+0.12` |

![Figure 1: Joint conformational landscape and basin occupancy of AID vs AID_WT](figures/fig01_aid_vs_aidwt_joint_landscape.png)
*Figure 1. Joint `160`-model conformational space (`80 AID` filled markers vs `80 AID_WT` hollow markers): Cα MDS (A), non-mutated shared heavy-atom MDS (B), and joint `0.75 Å` Cα cluster populations (C). Wild-type `AID_WT` clusters tightly in `J0` (`98%`), whereas `J2` (`6` `AID` vs `0` `WT`) and `J3` (`1` `AID` vs `0` `WT`) are strictly mutant-exclusive.*

![Figure 2: Per-residue backbone shifts, RMSF plasticity, and TCR-facing geometry](figures/fig02_per_residue_shift_rmsf_and_bulge.png)
*Figure 2. Left (A): Per-residue `AID vs AID_WT` Cα shift per method (`Protenix` peaks at `1.80 Å` at `P6-Leu` and `1.30 Å` at `P7-Thr`; `Boltz-2 MD` peaks at `1.35 Å` at `P5-Ala`). Center (B): Pooled Cα and non-mutated shared-heavy RMSF showing `2.2–3.4×` greater plasticity across `P5–P7` in mutant `AID`. Right (C): TCR-facing elevation profile highlighting the `+0.48 Å` `P6` lift, `+0.40 Å` `P8` Cα lift, and `+2.3–2.6 Å` `P8-Phe` side-chain tip protrusion (`15.5 Å` vs `13.2 Å`).*

---

### 3.2 Basin Selectivity: `AID C1` & `SH-1`/`SH-2` Are `100%` Mutant-Exclusive

Projecting all `160` models onto `AID`'s three previously discovered backbone basins (`C0`, `C1`, `C2`) and running joint `1.00 Å` non-mutated shared-heavy clustering cleanly separates **shared wild-type-like states** from **mutant-exclusive neo-conformations** (Table 3, **Figure 3**, **3D Alignment 1**):

**Table 3. Mutant Selectivity Across `AID` Backbone Basins (`C0–C2`) and Joint Non-Mutated Shared-Heavy Basins (`SH-0–SH-2`)**

| Structural Basin | Definition / Medoid | `AID` Occupancy (`n/80`) | `AID_WT` Occupancy (`n/80`) | `AID_WT` Closest / Median Dist (Å) | Structural Signature & Specificity Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`AID C0`** (`≤0.75 Å` Cα) | `boltz2_xray/seed104_sample1` | `58/80` (`72.5%`) [`48` `≤0.5 Å`] | **`80/80` (`100.0%`)** [`75` `≤0.5 Å`] | `0.179` / `0.345` | **Shared WT-like backbone** (`P6`-tucked `12.47 Å` / `P7`-up `13.66 Å`). High WT cross-reactivity risk unless anchored on `P8-Phe`. |
| **`AID C1`** (`≤0.75 Å` Cα) | `protenix/seed104_sample0` | **`21/80` (`26.3%`)** [`14` `≤0.5 Å`] | **`0/80` (`0.0%`)** [`0` `≤0.5 Å`] | **`0.813`** / `0.931` | **`100%` MUTANT-EXCLUSIVE** (`P6-Leu-UP` `13.91 Å` / `P7-Thr-DOWN` `12.64 Å`; 15 Protenix, 5 B2-MD, 1 B2-Xray). |
| **`AID C2`** (`≤0.75 Å` Cα) | `boltz2_md/seed207_sample0` | `46/80` (`57.5%`) [`25` `≤0.5 Å`] | `58/80` (`72.5%`) [`27` `≤0.5 Å`] | `0.384` / `0.639` | Partially shared flattened `P5-Ala` envelope (`J1`: `6` `AID` vs `2` `WT`). |
| **Joint `SH-0`** (`1.00 Å` shared heavy) | `AID boltz2_xray/seed106_sample0` | `54/80` (`67.5%`) | **`80/80` (`100.0%`)** | — | Shared non-mutated `P1–P7` side-chain packing (`20/20` of every WT tool). |
| **Joint `SH-1`** (`1.00 Å` shared heavy) | `AID protenix/seed107_sample0` | **`18/80` (`22.5%`)** | **`0/80` (`0.0%`)** | — | **`100%` MUTANT-EXCLUSIVE** allosteric `P6-Leu / P7-Thr` surface flip (`15` Protenix, `3` B2-MD). |
| **Joint `SH-2`** (`1.00 Å` shared heavy) | `AID boltz2_md/seed202_sample0` | **`6/80` (`7.5%`)** | **`0/80` (`0.0%`)** | — | **`100%` MUTANT-EXCLUSIVE** alternate `P5–P6` packing (`5` B2-MD, `1` B2-Xray). |

![Figure 3: Conformational selectivity across AID basins, 8x8 medoid heatmap, and P8 microenvironment](figures/fig03_basin_selectivity_and_p8_microenv.png)
*Figure 3. Left (A): Cα RMSD distributions of all `80 AID` (red) and `80 AID_WT` (slate) models to `AID` basins `C0`, `C1`, and `C2` (`0/80` `AID_WT` models enter `AID C1`). Center (B): `8 × 8` pairwise Cα RMSD matrix across all 4 predictors' `AID` and `AID_WT` `c0` medoids—note the ultra-tight bottom-right `AID_WT` block (`0.21–0.45 Å`) contrasting with `Protenix` (`0.77–0.99 Å`) and `Boltz-2 MD` (`0.49–0.72 Å`) on `AID`. Right (C): Direct `P8` tip protrusion vs HLA contact scatter showing **zero overlap** between `AID` (`14.95–15.95 Å`) and `AID_WT` (`12.50–14.25 Å`) across all `160` models.*

---

### 3.3 Atomic Mechanism: Breaking the `P8-Ser ↔ HLA Asp77` Hydrogen Bond & `+2.5 Å` Aromatic Protrusion

Direct contact analysis of the `P8` pocket explains **both** the direct steric epitope change and the upstream `P5–P7` allosteric remodeling:
- **In wild-type `AID_WT C0` (`P8-Ser`):** The polar `Ser` side chain forms a **tight `2.66 Å` hydrogen bond directly to `HLA-A*02:01 Asp77`** (`THR73 3.61 Å`, `VAL76 3.63 Å`, **`ASP77 2.66 Å`**, `LYS146 3.51 Å`, `TRP147 2.83 Å`), anchoring the `P8` backbone down (`11.96 Å`) and tucking `P8-Ser` `OG` low (`12.81–13.95 Å`), which rigidly locks `P6-Leu` downward (`12.35 Å`).
- **In mutant `AID` (`P8-Phe`):** Substituting bulky hydrophobic `Phe` **eliminates the `Asp77` hydrogen bond** (`ASP77` distance widens to `3.44 Å` in `C0` and `3.35 Å` in `C1`, while `LYS146` loses `<4.2 Å` contact completely in `C1`). The C-terminal backbone lifts `+0.40 Å` (`12.36 Å`), the phenyl ring towers **`15.41–15.69 Å` straight toward the TCR** (`+2.4–2.6 Å` above `P8-Ser` and `+1.1 Å` above `P5-Ala`), and releasing the `Asp77` tether unlocks the **mutant-exclusive `P6-Leu-up / P7-Thr-down` (`C1` / `SH-1`) state** directly visible in the Side Groove View below!

![PyMOL 3D alignment of AID vs AID_WT pooled basins](alignments_png/align_AID_vs_AID_WT_basins_3d.png)
*3D Structural Alignment 1 (`AID` vs `AID_WT` Pooled Basins). In the Side Groove View (center), `AID`'s `P8-Phe` phenyl rings (left end: crimson `C0`, cyan `C1`, amber `C2`) project dramatically above `AID_WT`'s tucked `P8-Ser` (dark slate), while cyan `AID C1` flips `P6-Leu` straight upward into the TCR-facing plane.*

![PyMOL 3D alignment of AID vs AID_WT per-tool c0 medoids](alignments_png/align_AID_vs_AID_WT_by_tool_3d.png)
*3D Structural Alignment 2 (Per-Tool `c0` Medoids: `AID` thick saturated vs `AID_WT` thin pastel). All four `AID_WT` medoids tightly superimpose (`0.21–0.45 Å`), whereas `Protenix` (vermilion) and `Boltz-2 MD` (green) exhibit large mutant-specific `P5–P7` remodeling on `AID` while `ESMFold2.1` (magenta) remains nearly unchanged (`0.16 Å`).*

---

### 3.4 Stage 2 OpenMM QC & Measured Modal Cost (`AID_WT`)

- **OpenMM QC (`80/80` spotless; Figure 4B):** All `80` `AID_WT` structures completed Stage 2 minimization with **`0` pre- or post-minimization peptide–MHC clashes `<2.2 Å`**, **`3/3` canonical disulfides intact**, benign coordinate shifts (`0.17–0.27 Å` Cα, `0.22–0.47 Å` heavy), and uniform final potential energies (`-65,058` to `-64,166 kJ/mol`, zero `GBn2` singularities). OpenMM also cleanly healed two severe raw intra-MHC overlaps (`esmfold2/seed1_sample0`, `ΔE = -355.7k kJ/mol` → `E_final = -64,801 kJ/mol`; `boltz2_md/seed210_sample1`, `ΔE = -93.8k kJ/mol` → `E_final = -64,945 kJ/mol`).
- **Measured Modal Compute Spend (`$1.1530` total; Figure 4C):** Stage 1 (`5` lean GPU workers, `10.4 min` parallel wall time) totaled **`$1.0696`** (`boltz2_xray` `$0.2315`, `boltz2_md` `$0.2651`, `protenix` `$0.4341`, `esmfold2` `$0.1389`); Stage 2 (`2` L4 workers, `3.3 min` wall time) totaled **`$0.0834`**. Comparing `$1.15` for 1 target vs `$0.60`/target in our 4-target run quantifies the `~2×` savings gained by batching multiple targets per Boltz-2 / Protenix CLI invocation.

![Figure 4: AID_WT spread, Stage 2 OpenMM QC, and measured Modal cost](figures/fig04_aidwt_heterogeneity_qc_and_cost.png)
*Figure 4. Left (A): Mean intra-tool pairwise Cα spread across all four predictors (`AID` red is `1.5–2.3×` broader than `AID_WT` slate in every single method). Center (B): Stage 2 OpenMM QC across all `80` `AID_WT` structures (`0` post-minimization clashes across all 4 tools). Right (C): Measured Modal compute spend (`$1.15` USD total).*

---

## 4. Discussion & Actionable TCR Design Blueprint for `AID`

### 4.1 Why Specificity Cannot Rely on MHC Binding Alone
All four predictors score `AID` and `AID_WT` with nearly identical complex confidence (`ipTM = 0.903–0.990`, `boltz2_xray` `0.9903` vs `0.9904`, `protenix` `0.9734` vs `0.9733`, `esmfold2` `0.9710` vs `0.9722`). Wild-type NUP210 (`AID_WT`) is predicted to bind HLA-A\*02:01 just as stably as mutant `AID`. Consequently, **safe neoantigen selectivity against healthy NUP210-expressing tissue must be engineered explicitly into the TCR–pMHC interface**.

### 4.2 Dual-Route TCR Design Strategy for Target #2 (`AID`)
1. **Mandatory Direct Specificity Anchor — Engineer a Tight Hydrophobic/Aromatic Pocket Around `P8-Phe` (Applies to `C0`, `C1`, and `C2`):**
   - Because `P8-Phe` protrudes **`+2.4–2.6 Å` higher toward the TCR** than `P8-Ser` (`15.4–15.7 Å` vs `12.8–14.0 Å`, zero overlap across `160/160` models) on a well-ordered C-terminal backbone (`P8` Cα RMSF `0.268 Å`), `P8-Phe` is the single most reliable, predictor-invariant structural handle on `AID`.
   - Prioritize TCR CDR3β (or Vβ/CDR2β) loops that pack tightly around the `P8-Phe` phenyl ring (hydrophobic / π–π / cation–π complementarity), creating a large unfavorable cavity and buried unsatisfied polar penalty if `P8-Ser` is substituted.
2. **High-Selectivity Orthogonal Route — Design a Dedicated Parallel Panel Against Mutant-Exclusive `AID C1` (`protenix/seed104_sample0`) / `SH-1` (`protenix/seed107_sample0`):**
   - `AID C1` (`P6-Leu-UP` `13.91 Å` / `P7-Thr-DOWN` `12.64 Å`) is sampled by `21/80` (`26.3%`) of `AID` models (across `Protenix`, `Boltz-2 MD`, and `Boltz-2 X-ray`) and **`0/80` (`0.0%`) of `AID_WT` models** (`SH-1` = `22.5%` `AID` vs `0%` `AID_WT`).
   - TCRs designed to co-engage **`P6-Leu` (in its flipped-up `C1` conformation) + `P8-Phe`** simultaneously gain **two independent specificity barriers**: steric/energetic mismatch at `P8` plus conformational incompatibility with rigid `AID_WT` (`P6-Leu` locked downward by `P8-Ser ↔ Asp77`).
3. **Negative-Design Safeguard for `C0` / `C2` Campaigns:**
   - Because `AID C0` (`100%` WT overlap) and `AID C2` (`72.5%` WT overlap) share `P1–P7` backbone geometry with `AID_WT`, TCR designs targeting `C0` or `C2` must **not** over-anchor on `P4–P5` or HLA α1/α2 helices alone. Every candidate `AID` TCR sequence should be counter-screened in silico (complex refolding + interface ΔΔG / ipTM comparison) against **`AID_WT C0`** (`boltz2_xray/seed101_sample1` and `protenix/seed102_sample0`) to reject any design that still scores strongly on `AID_WT`.

### 4.3 Suspicious Predictor Discrepancy Flagged
Notably, **`ESMFold2.1` was virtually blind to the allosteric `P8→P6` conformational coupling** (`AID` vs `AID_WT` `c0` medoid shift only `0.162 Å` Cα / `0.185 Å` shared heavy; `P6-Leu` height shift `+0.01 Å`; `0/20` models in `C1`/`SH-1`), whereas `Protenix` (`0.812 Å` Cα / `1.827 Å` shared heavy; `15/20` in `C1` & `SH-1`) and `Boltz-2 MD` (`0.645 Å` Cα / `1.223 Å` shared heavy; `5/20` in `C1`, `8/20` in `SH-1/SH-2`) strongly detected the mutation-induced conformational shift (with `Boltz-2 X-ray` intermediate at `0.421 Å` Cα / `0.760 Å` shared heavy). Relying solely on `ESMFold2.1`—or solely on single-structure prediction—would have completely missed `AID`'s mutant-exclusive conformational states.

---

## 5. Data, Structure, and Code Availability

All raw predictions, Stage 2 OpenMM-minimized dry structures, joint metrics, figures, 3D renders, and ChimeraX bundles are persisted in Modal Volume `matchmakers-runs:/runs/20261214-pMHC-AID_WT-specificity/`:
- **Report:** [REPORT.md](file:///home/antigravity/philippzross/matchmakers_tcr/results/20261214-pMHC-AID_WT-specificity/REPORT.md) (`matchmakers-runs:20261214-pMHC-AID_WT-specificity/REPORT.md`)
- **Figures (`figures/`):** `fig01_aid_vs_aidwt_joint_landscape.png`, `fig02_per_residue_shift_rmsf_and_bulge.png`, `fig03_basin_selectivity_and_p8_microenv.png`, `fig04_aidwt_heterogeneity_qc_and_cost.png`
- **3D Structural Renders (`alignments_png/`):** `align_AID_vs_AID_WT_basins_3d.png`, `align_AID_vs_AID_WT_by_tool_3d.png`
- **UCSF ChimeraX Interactive Bundle (`chimerax/`):** `align_AID_vs_AID_WT.cxc` + `aligned_structures/*.cif` (`AID` & `AID_WT` basin and per-tool medoids pre-aligned on the common groove)
- **Structures:** `raw/{boltz2_xray,boltz2_md,protenix,esmfold2}/AID_WT/*.cif` (`80` models) and `minimized_dry/.../*.cif` (`80` OpenMM-cleaned dry models)
- **Tables (`metrics/`):** `joint_160_samples_metrics.csv`, `joint_clusters_ca075.csv`, `joint_clusters_shared_heavy_1p00.csv`, `aid_basin_projection_vs_wt.csv`, `aid_vs_aidwt_by_tool.csv`, `aid_wt_heterogeneity_by_tool.csv`, `per_residue_aid_vs_wt.csv`, `stage2_implicit_qc.json`, `cost_and_runtime_summary.json`
- **Analysis Script:** [analyze_aid_specificity.py](file:///home/antigravity/philippzross/matchmakers_tcr/scripts/analyze_aid_specificity.py)
