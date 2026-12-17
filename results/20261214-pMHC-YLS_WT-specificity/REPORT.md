# Conformational Specificity Counter-Screen: Target #1 `YLS` (`YLSGLNYLV`, P7-Tyr) vs Wild-Type Self-Peptide `YLS_WT` (`YLSGLNNLV`, P7-Asn)

**Experiment ID:** `20261214-pMHC-YLS_WT-specificity` (jointly analyzed against `YLS` / `YLS_M` from `20261214-pMHC-ensemble-run`)  
**Complexes Compared (HLA-A\*02:01 + B2M + 9-mer Peptide):**
- **Mutant Neoantigen Target (`YLS` / `YLS_M`):** `YLSGLNYLV` (P7 `N→Y`, Competition Target #1; `n = 60` minimized 3-tool models)
- **Wild-Type Self Specificity Control (`YLS_WT`):** `YLSGLNNLV` (P7 `Asn`; `n = 60` minimized 3-tool models)

**Predictors & Sampling (Streamlined 3-Tool Pipeline, `ESMFold2` Retired):** `boltz2_xray` (`20`), `boltz2_md` (`20`), and `protenix` (`20`) = `10` seeds × `2` samples (`60` new `YLS_WT` models + `60` matched `YLS` models = **`120` total**) + Stage 2 standardized OpenMM (`AMBER ff14SB` + `GBn2`) implicit-solvent minimization + **Symmetry-Corrected Two-Track Clustering**  
**Storage Root:** Modal Volume `matchmakers-runs` → `/runs/20261214-pMHC-YLS_WT-specificity/`  
**Measured Modal Compute Cost (`YLS_WT` Run):** **\$0.96 USD** (`$0.8890` Stage 1 + `$0.0696` Stage 2; `17%` cheaper and `2.8 min` faster than the 4-tool `AID_WT` run)

---

## Abstract

To prevent off-target T-cell receptor (TCR) cross-reactivity against wild-type self-peptide `YLS_WT` (`YLSGLNNLV`), we executed our streamlined 3-tool ensemble pipeline (`boltz2_xray`, `boltz2_md`, `protenix`; retiring `ESMFold2`) with Stage 2 OpenMM `ff14SB` + `GBn2` minimization on `YLS_WT` (`59/60` clash-free models + `1` automatically quarantined `GBn2` singularity, **\$0.96 USD** total) and performed a joint `120`-model symmetry-corrected Two-Track structural comparison against mutant `YLS` (`YLSGLNYLV`, P7 `N→Y`).

Four decisive findings distinguish `YLS` (`P7 N→Y`) sharply from Target #2 `AID` (`P8 S→F`) and directly shape our TCR design strategy:
1. **No mutant-exclusive backbone switch—`YLS` and `YLS_WT` share `100%` backbone overlap (`120/120` within `0.75 Å` Cα), while `P7-Tyr` actually *stabilizes* neighboring `P6-Asn`:** Unlike `AID` (where `P8 S→F` triggered `2.2–3.4×` central-bulge backbone plasticity and `100%` mutant-exclusive `P6-Leu-UP` / `Dual-UP` states), `YLS` and `YLS_WT` adopt the same canonical HLA-A\*02:01 backbone fold (`0.46–0.53 Å` cross-ensemble Cα shift, peaking at `0.77 Å` Cα / `1.50 Å` shared-heavy at adjacent `P6-Asn`). Replacing `P7-Asn` with `P7-Tyr` locks `P6-Asn` into `gauche−` (`59/60` in `YLS` vs `48/60` in `YLS_WT`; `P6` heavy spread drops `1.8×` from `1.039` to `0.576 Å`).
2. **Bimodal `P7-Tyr` H-bond toggle (`HLA Gln155` UP vs `HLA His114/Arg97` DOWN) drives all `YLS` conformational heterogeneity:** In `YLS`, the mutated `P7-Tyr` side chain toggles between two discrete HLA-A\*02:01 hydrogen-bond anchors that `YLS_WT`'s shorter `P7-Asn` cannot reach (`0/60` `Gln155` and `0/60` `His114` H-bonds in `YLS_WT`):
   - **TCR-Exposed UP States (`38/60 = 63.3%`, H-bonded to `HLA Gln155`):** Track A `S0` (`boltz2_xray/seed101_sample0`, `22/40` static, `χ1 = -52.5°`, `P7` tip `16.51 Å`, **`+1.30 Å`** above `YLS_WT`) and Track B `MD0` (`boltz2_md/seed210_sample1`, `10/20` across `6` seeds, echoed by `boltz2_xray/seed105_sample0` at `0.42 Å`, `χ1 = -72.7°`, `P7` tip towering to **`18.52 Å`**, **`+3.32 Å`** above `YLS_WT`). In both states, `P7-Tyr` `OH` sits **`2.89–3.04 Å`** clear of every `YLS_WT` `P7-Asn` side-chain atom, presenting a large, unmistakable aromatic + phenolic specificity handle directly to TCR `CDR3β`.
   - **Groove-Buried DOWN State (`16/60 = 26.7%`, H-bonded to `HLA His114` `15/60` + `Arg97` `4/60`):** Track A `S1` (`protenix/seed102_sample0`, `14/40` static + `2/20` `boltz2_md`, `χ1 = +40.5°`), plunging `P7-Tyr` `OH` nearly `9 Å` downward into the groove floor (`9.79 Å` polar tip; max `P7` height **`13.95 Å`**, **`-1.25 Å` below `YLS_WT`**; HLA contacts jumping `19.3 → 27.6`).
3. **Critical cross-reactivity warning on `YLS S1`:** Because `YLS S1` buries `P7-Tyr` inside the groove floor, `54/60` (`90%`) of `YLS_WT` models lie within `1.00 Å` shared heavy-atom RMSD of `YLS S1`. TCRs designed against `S1` must either drive an induced-fit pull of `P7-Tyr` upward or exploit the recessed `P7` cavity (`-1.25 Å` steric exclusion against `YLS_WT`'s protruding `P7-Asn`) plus `S1`'s `+0.56 Å` `P6-Asn` lift.
4. **Presentation parity confirms TCR-driven selectivity is mandatory:** `YLS` and `YLS_WT` score identically on HLA-A\*02:01 binding confidence across all three predictors (`boltz2_xray` `ipTM` `0.9895` vs `0.9863`; `protenix` `0.9732` vs `0.9732`; `boltz2_md` `0.8942` vs `0.8946`), requiring explicit counter-screening of every candidate `YLS` TCR against `YLS_WT` (`S0`, `S1`, `MD1`).

---

## 1. Context

In our 4-target ensemble campaign (`20261214-pMHC-ensemble-run`) and subsequent symmetry-corrected Two-Track audit, Target #1 (`YLS` / `YLS_M`: `YLSGLNYLV`) displayed a remarkably tight backbone (`0.19–0.35 Å` median pairwise Cα RMSD) combined with sharp side-chain polymorphism focused squarely on **`P7-Tyr`**. Identifying the wild-type counterpart **`YLS_WT` (`YLSGLNNLV`)** reveals that **`P7` (`Asn → Tyr`) is the exact neoantigen mutation site**.

Running the matched ensemble and symmetry-corrected Two-Track clustering pipeline on `YLS_WT` answers three essential pre-design questions:
1. Does `YLS_WT` present stably on HLA-A\*02:01 (making off-target TCR cross-reactivity a real liability)?
2. Does `P7 N→Y` induce any upstream allosteric remodeling at `P4–P6` or `P8`, or is structural specificity driven primarily by the direct `P7-Tyr` vs `P7-Asn` side-chain surface?
3. Which of `YLS`'s conformers (`S0` upward `P7-Tyr`, `MD0` super-upward `P7-Tyr`, `S1` downward `P7-Tyr`, `S2` intermediate) offer the strongest structural separation from `YLS_WT`—and which carry the highest risk of wild-type cross-reactivity?

To preserve Modal credits while maintaining full accuracy, we retired `ESMFold2` (our least accurate model on `21EX`/`27EV` controls) and ran the validated 3-tool ensemble (`boltz2_xray`, `boltz2_md`, `protenix`; `60` models) on `YLS_WT`, comparing it head-to-head against the matching `60` models of `YLS`.

---

## 2. Methods

### 2.1 Streamlined 3-Tool Ensemble & Stage 2 OpenMM Cleanup (`YLS_WT`)
Using [dispatch_ensemble_run.py](file:///home/antigravity/philippzross/matchmakers_tcr/scripts/dispatch_ensemble_run.py) with `--tools boltz2_xray,boltz2_md,protenix --n-seeds 10 --n-samples 2`, we generated `60` raw `YLS_WT` complexes (`20` per tool) across `4` parallel Modal `L40S` workers using the exact HLA-A\*02:01 + B2M MSAs and seed schedules used for `YLS`, followed by Stage 2 OpenMM (`AMBER ff14SB` + `GBn2` implicit solvent) energy minimization across `2` parallel Modal `L4` workers (`30` structures/worker).

### 2.2 Symmetry-Corrected Two-Track Clustering & Joint `120`-Model Analysis
Analysis was executed locally (`$0.00` Modal cost) via [analyze_yls_specificity.py](file:///home/antigravity/philippzross/matchmakers_tcr/scripts/analyze_yls_specificity.py):
- **Common groove alignment:** All `120` minimized models (`60 YLS` + `60 YLS_WT`) were Kabsch-aligned onto the canonical HLA-A\*02:01 α1–α2 groove (`residues 1–180`) of `YLS` (`boltz2_xray/seed101_sample0`).
- **Symmetry-corrected heavy-atom RMSD:** To eliminate the `180°` aromatic/carboxylate atom-labeling artifact discovered in our prior audit (`CD1↔CD2 / CE1↔CE2` on `TYR`/`PHE`, `OD1↔OD2` on `ASP`, `OE1↔OE2` on `GLU`, `NH1↔NH2` on `ARG`), every intra-peptide and shared-heavy RMSD takes the minimum squared deviation over symmetry-equivalent atom labelings.
- **Two-Track Clustering (applied identically to `YLS` and `YLS_WT`):**
  - **Track A (Static Predictors: `boltz2_xray` + `protenix`, `n=40`):** Hierarchical Average-Linkage on symmetry-corrected `P4–P8` heavy atoms (`d = 0.85 Å`, noise filter `size ≥ 4`, `unique seeds ≥ 2`).
  - **Track B (Dynamic Predictor: `boltz2_md`, `n=20`):** Standalone symmetry-corrected `P4–P8` Hierarchical Average-Linkage (`d = 0.90 Å`, `size ≥ 4`, `unique seeds ≥ 4`), retaining basins genuinely distinct from Track A medoids (`min dist ≥ 0.80 Å`) and checking for cross-method static echoes.
- **Joint `120 × 120` Specificity Metrics:** Computed in Cα (`P1–P9`) and symmetry-corrected non-mutated shared heavy-atom space (`P1–P6, P8–P9` all heavy + `P7` shared `N, CA, C, O, CB, CG`).
- **`P7` Microenvironment & H-Bond Network:** Measured `P7` Cα height, max side-chain tip height, polar tip height (`Tyr-OH` vs `Asn-OD1/ND2`), `P7` `χ1`/`χ2`, `P7 ↔ HLA` contacts (`< 4.2 Å`), `P7` side-chain polar H-bonds (`≤ 3.5 Å`) to HLA and intra-peptide atoms, plus minimum 3D Euclidean distance from each `YLS` conformer's `P7-OH` to the entire `60`-model `YLS_WT` `P7-Asn` side-chain cloud.

---

## 3. Results

### 3.1 Presentation Parity, Shared Backbone, and `P6-Asn` Stabilization

Across all three predictors, `YLS` and `YLS_WT` yield virtually identical MHC binding confidence (`ipTM` `0.9895` vs `0.9863` in `boltz2_xray`; `0.9732` vs `0.9732` in `protenix`; `0.8942` vs `0.8946` in `boltz2_md`; **Table 1**). All `120/120` models fall inside one joint `0.75 Å` Cα cluster (`mean intra = 0.427 Å`), and `118/120` (`60/60 YLS` + `58/60 YLS_WT`) occupy a single joint `1.00 Å` shared-heavy cluster (**Figure 1A–B**).

Despite staying within `0.75 Å` Cα overall, `YLS` and `YLS_WT` separate cleanly along MDS Dimension 1 (**Figure 1A–B**), driven by a consistent `0.46–0.53 Å` cross-ensemble Cα shift peaking at **`P6-Asn` (`0.773 Å` Cα / `1.500 Å` shared heavy)** and a `+0.27 Å` elevation at `P5-Leu` (**Table 2**, **Figure 2A**). Surprisingly, `YLS_WT` is actually **`1.8×` more conformationally disordered at `P6-Asn`** (`1.039 Å` heavy spread vs `0.576 Å` in `YLS`; `12/60` `YLS_WT` models flip `P6-Asn` out of `gauche−` into `trans`/`gauche+`, vs only `1/60` in `YLS`), while `YLS` concentrates `1.8×` higher side-chain spread directly onto the mutated `P7-Tyr` (`1.689` vs `0.937 Å`; **Figure 2B**).

**Table 1. Per-Tool Comparison of `YLS` (`YLSGLNYLV`) vs `YLS_WT` (`YLSGLNNLV`) Ensembles (`n=20`/Tool/Peptide)**

| Method | `YLS` vs `WT` Medoid Cα (Å) | `YLS` vs `WT` Medoid Shared Heavy (Å) | `YLS` / `WT` Mean Pair P4–P8 Symm (Å) | `YLS` / `WT` Mean Pep pLDDT | `YLS` / `WT` Mean ipTM | `YLS` / `WT` Mean PAE | `YLS` / `WT` Mean P7 Tip Height (Å) | `YLS` / `WT` P7–HLA Contacts (`<4.2 Å`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `boltz2_xray` | `0.4577` | `0.6125` | `0.374` / `0.389` | `98.12` / `97.94` | `0.9895` / `0.9863` | `1.84` / `2.27` | **`16.69`** / `15.93` | `19.3` / `11.5` |
| `boltz2_md` | `0.2927` | `0.3838` | `1.067` / `1.194` | `94.70` / `96.53` | `0.8942` / `0.8946` | `5.12` / `5.38` | **`17.15`** / `15.44` | `19.7` / `10.2` |
| `protenix` | `0.5330` | `0.7296` | `0.829` / `0.780` | `97.71` / `97.69` | `0.9732` / `0.9732` | — | `14.30` / `14.25` | **`27.6`** / `15.0` |

**Table 2. Per-Residue Structural Shifts, Plasticity, and Bulge Heights (`P1–P9`, `60` Models/Peptide)**

| Pos | `YLS` / `WT` | Cross Mean Cα Shift (Å) | Cross Shared-Heavy Shift (Å) | `YLS` / `WT` Cα RMSF (Å) | `YLS` / `WT` Full-Heavy Spread (Å) | `YLS` Height (Å) | `WT` Height (Å) | ΔHeight (`YLS − WT`, Å) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1` | `Y / Y` | `0.191 ± 0.107` | `0.248` | `0.137` / `0.152` | `0.168` / `0.197` | `7.45` | `7.49` | `-0.04` |
| `P2` | `L / L` | `0.180 ± 0.085` | `0.218` | `0.126` / `0.138` | `0.157` / `0.163` | `8.11` | `8.12` | `-0.02` |
| `P3` | `S / S` | `0.252 ± 0.098` | `0.284` | `0.141` / `0.165` | `0.174` / `0.179` | `10.73` | `10.68` | `+0.05` |
| `P4` | `G / G` | `0.466 ± 0.187` | `0.488` | `0.326` / `0.230` | `0.367` / `0.247` | `13.88` | `13.91` | `-0.03` |
| `P5` | `L / L` | `0.630 ± 0.235` | `0.914` | `0.346` / `0.297` | `0.437` / `0.559` | **`14.02`** | `13.75` | **`+0.27`** |
| **`P6`** | `N / N` | **`0.773 ± 0.252`** | **`1.500`** | `0.370` / `0.432` | `0.576` / **`1.039`** | `13.09` | `12.99` | `+0.10` |
| **`P7*`** | **`Y / N`** | `0.533 ± 0.281` | `0.743` | `0.299` / `0.400` | **`1.689`** / `0.937` | `13.47` | `13.28` | `+0.19` |
| `P8` | `L / L` | `0.380 ± 0.162` | `0.554` | `0.178` / `0.261` | `0.302` / `0.499` | `12.38` | `12.34` | `+0.04` |
| `P9` | `V / V` | `0.398 ± 0.207` | `1.067` | `0.285` / `0.307` | `0.852` / `0.893` | `10.22` | `10.31` | `-0.09` |

![Figure 1: Joint YLS vs YLS_WT conformational landscape and Two-Track medoids](figures/fig01_yls_vs_ylswt_joint_landscape.png)
*Figure 1. Joint `120`-model conformational space (`60 YLS` filled vs `60 YLS_WT` hollow): Cα MDS (A), symmetry-corrected shared-heavy MDS (B), and standalone `YLS` `P4–P8` symmetry-corrected Two-Track medoids (C). `YLS` and `YLS_WT` partition cleanly left-vs-right along Dim 1 despite sharing one `0.75 Å` backbone basin.*

![Figure 2: Per-residue shift, plasticity, and bulge profiles of YLS vs YLS_WT](figures/fig02_per_residue_shift_rmsf_and_bulge.png)
*Figure 2. Left (A): Per-residue Cα and shared-heavy divergence peaks at `P6-Asn` (`0.77 Å` Cα / `1.50 Å` heavy). Center (B): Full-heavy spread flips from `P6-Asn` in `YLS_WT` (`1.04 Å`) onto `P7-Tyr` in `YLS` (`1.69 Å`). Right (C): `YLS S1` (`Protenix`, cyan) elevates the `P6–P7` Cα bulge `+0.56 Å` above `YLS_WT` (`13.55` vs `12.99 Å`) to accommodate the buried `P7-Tyr` ring.*

---

### 3.2 Atomic Mechanism: Bimodal `P7-Tyr` H-Bond Toggle (`Gln155` UP vs `His114/Arg97` DOWN)

Inspecting polar H-bonds (`≤ 3.5 Å`) and `P7` `χ1` dihedrals across all `120` models uncovers the exact physical driver of `YLS`'s conformational split (**Table 3**, **Figure 3**, **3D Alignment 1**):

- **In `YLS` (`P7-Tyr`, `60` models):** The long phenolic side chain toggles between **two mutually exclusive HLA-A\*02:01 H-bond partners**:
  1. **`UP → HLA Gln155` (`38/60 = 63.3%`; all `20/20` `Boltz-2 X-ray` + `18/20` `Boltz-2 MD`):** In `YLS S0` (`χ1 = -52.5°`, `P7` tip `16.51 Å`) and `YLS MD0` (`χ1 = -72.7°`, `P7` tip **`18.52 Å`**, `10/20` across `6` seeds, echoed by `boltz2_xray/seed105_sample0` at `0.42 Å`), `P7-Tyr` reaches straight upward across the groove to H-bond the α2-helix gatekeeper **`HLA Gln155`**. This projects the bulky phenol ring **`+1.30 Å` (`S0`) to `+3.32 Å` (`MD0`) higher toward the TCR than `YLS_WT` (`15.20 Å` mean)**, placing `P7-OH` **`2.89–3.04 Å`** outside the entire `60`-model `YLS_WT` `P7-Asn` side-chain envelope.
  2. **`DOWN → HLA His114 / Arg97` (`15/60` `His114`, `4/60` `Arg97`; `14/20` `Protenix` + `2/20` `Boltz-2 MD`):** In `YLS S1` (`protenix/seed102_sample0`), `P7-Tyr` flips `χ1` to **`+40.5°`**, plunging the phenol ring deep into the groove floor (`P7-OH` drops **`8.7 Å`** from `18.52` down to **`9.79 Å`**; max `P7` tip `13.95 Å`, **`-1.25 Å` below `YLS_WT`**; HLA contacts surge to `27.6`).
  3. **Intermediate `S2` (`4/40` `Protenix`, `3` seeds, `seed109_sample1`):** `gauche−` (`χ1 = -41.9°`, `P7` tip `15.01 Å`, `P7-OH` `2.93 Å` clear of `YLS_WT`, no HLA H-bond).
- **In `YLS_WT` (`P7-Asn`, `60` models):** The shorter `Asn` amide cannot reach either **`Gln155` (`0/60`)** or **`His114` (`0/60`)**, forming only sparse `Arg97` (`3/60`) or intra-peptide `P6-Asn:O` (`6/60`) H-bonds. `95%` (`57/60`) remain in `gauche−` (`χ1 ≈ -63° to -47°`, tip `14.3–15.9 Å`), partitioning cleanly into Track A `S0` (`20/40`, `boltz2_xray`), Track A `S1` (`16/40`, `protenix`), and Track B `MD1` (`5/20`, `5` seeds, `P6-Asn` `gauche+` flip; `MD0` `7/20` was `0.286 Å` from `S0` and properly deduplicated).

**Table 3. Symmetry-Corrected Two-Track Conformers and Cross-Peptide Specificity Scorecard (`YLS` & `YLS_WT`)**

| Target | Track & ID | Selected? | Size (Seeds) | Medoid (`tool/sample`) | `P7` χ1 (deg) | `P7` Max / Polar Tip (Å) | ΔTip vs WT (Å) | `P7-OH` Min Dist to WT `P7-Asn` (Å) | Opp. Models `≤1.0 Å` Shared Heavy | `P7` HLA H-Bonds (`≤3.5 Å`) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`YLS`** | **Track A `S0`** | **Yes** | `22/40` (`10`) | `boltz2_xray/seed101_sample0` | `-52.5°` | `16.51` / `16.51` | **`+1.30`** | **`3.04`** | `44/60` | **`GLN155`** |
| **`YLS`** | **Track A `S1`** | **Yes** | `14/40` (`8`) | `protenix/seed102_sample0` | `+40.5°` | `13.95` / **`9.79`** | **`-1.25`** | `1.96` | `54/60` | **`HIS114; ARG97`** |
| **`YLS`** | **Track A `S2`** | **Yes** | `4/40` (`3`) | `protenix/seed109_sample1` | `-41.9°` | `15.01` / `14.41` | `-0.19` | **`2.93`** | `39/60` | *(none)* |
| **`YLS`** | **Track B `MD0`** | **Yes** | `10/20` (`6`) | `boltz2_md/seed210_sample1` | `-72.7°` | **`18.52` / `18.52`** | **`+3.32`** | **`2.89`** | `46/60` | **`GLN155`** *(echo `0.42 Å`)* |
| `YLS` | Track B `MD1` | No *(dup `S0`)* | `8/20` (`5`) | `boltz2_md/seed207_sample0` | `-51.0°` | `16.63` / `16.63` | `+1.42` | `2.90` | `49/60` | `GLN155` (`0.31 Å` to `S0`) |
| **`YLS_WT`** | **Track A `S0`** | **Decoy** | `20/40` (`10`) | `boltz2_xray/seed102_sample0` | `-63.5°` | `15.92` / `15.92` | `+0.72` | — | `60/60` | *(none)* |
| **`YLS_WT`** | **Track A `S1`** | **Decoy** | `16/40` (`10`) | `protenix/seed104_sample0` | `-47.2°` | `14.28` / `14.28` | `-0.93` | — | `38/60` | *(none)* |
| `YLS_WT` | Track B `MD0` | No *(dup `S0`)* | `7/20` (`7`) | `boltz2_md/seed207_sample1` | `-62.9°` | `15.86` / `15.86` | `+0.65` | — | `60/60` | *(none; `0.29 Å` to `S0`)* |
| **`YLS_WT`** | **Track B `MD1`** | **Decoy** | `5/20` (`5`) | `boltz2_md/seed206_sample1` | `-52.1°` | `15.97` / `15.97` | `+0.76` | — | `25/60` | *(none; `P6-Asn` flip)* |

![Figure 3: P7 microenvironment, chi1 rotamer switch, and conformer specificity scorecard](figures/fig03_p7_microenv_rotamers_and_selectivity.png)
*Figure 3. Left (A): `P7` tip protrusion vs HLA heavy-atom contacts separates upward `YLS` (`Boltz-2`, `16.0–18.6 Å`, `14–24` contacts) from buried `YLS S1` (`Protenix`, `13.6–15.0 Å`, `24–31` contacts) and `YLS_WT` (`13.0–16.3 Å`, `6–16` contacts). Center (B): `P7` `χ1` vs polar tip height cleanly reveals the `~9 Å` `Gln155`-UP (`MD0`/`S0`) vs `His114`-DOWN (`S1`) switch. Right (C): Conformer specificity scorecard confirming `MD0` (`+3.32 Å` tip / `2.89 Å` OH clearance) and `S0` (`+1.30 Å` tip / `3.04 Å` OH clearance) provide the strongest direct epitopes.*

![PyMOL 3D alignment of YLS vs YLS_WT Two-Track conformers](alignments_png/align_YLS_vs_YLS_WT_conformers_3d.png)
*3D Structural Alignment 1 (`YLS` vs `YLS_WT` Two-Track Conformers). In the Side Groove View (center), `YLS MD0` (purple, `18.52 Å`) and `YLS S0` (crimson, `16.51 Å`) project the `P7-Tyr` aromatic ring upward toward the TCR plane (`Gln155`), while `YLS S1` (cyan) plunges `P7-Tyr` deep down into the groove floor (`His114/Arg97`), bracketing `YLS_WT`'s shorter `P7-Asn` (dark slate & green).*

![PyMOL 3D alignment of YLS vs YLS_WT per-tool medoids](alignments_png/align_YLS_vs_YLS_WT_by_tool_3d.png)
*3D Structural Alignment 2 (Per-Tool Medoids: `YLS` thick saturated vs `YLS_WT` thin pastel). Both `Boltz-2 X-ray` (blue) and `Boltz-2 MD` (green) orient `P7-Tyr` upward above `P7-Asn`, whereas `Protenix` (vermilion) plunges `P7-Tyr` downward into the groove.*

---

### 3.3 Stage 2 OpenMM QC, Quarantined Singularity, and Measured Modal Cost

- **OpenMM QC (`59/60` spotless; `1` quarantined; Figure 4B):** Across `60` `YLS_WT` structures, OpenMM resolved `4/5` raw heavy-atom clashes `<2.0 Å` with `3/3` disulfides intact and benign shifts (`0.26–0.49 Å` heavy) on all `59` clean models. One single Protenix sample (`protenix/seed107_sample1`) carried an unresolvable raw `1.703 Å` overlap that triggered a `GBn2` electrostatic singularity (`E_final = -1,249,922 kJ/mol`, `shift_H = 0.0005 Å`). Our automated noise filter rejected it from both Track A and Track B clustering (`size < 4`).
- **Measured Modal Spend (`$0.9586` total; Figure 4C):** Stage 1 (`4` `L40S` workers, `8.1 min` parallel wall time) totaled **`$0.8890`** (`boltz2_xray` `$0.2434`, `boltz2_md` `$0.2425`, `protenix` `$0.4031`); Stage 2 (`2` `L4` workers, `2.8 min` wall time) totaled **`$0.0696`**. Dropping `ESMFold2` saved `$0.19` (`17%`) and `2.8 min` wall time compared to the 4-tool `AID_WT` run (`$1.1530`).

![Figure 4: Ensemble spread, Stage 2 OpenMM QC, and Modal cost](figures/fig04_ylswt_heterogeneity_qc_and_cost.png)
*Figure 4. Left (A): Symmetry-corrected `P4–P8` intra-tool spread is comparable between `YLS` and `YLS_WT` across all three predictors (`Boltz-2 MD` `1.07–1.19 Å` vs `Boltz-2 X-ray` `0.37–0.39 Å`). Center (B): Stage 2 OpenMM QC cleanly flags the single quarantined `protenix/seed107_sample1` `GBn2` singularity. Right (C): Total Modal spend = `\$0.96 USD`.*

---

## 4. Discussion & Actionable TCR Design Blueprint for `YLS` (`YLS_M`)

### 4.1 Sharp Contrast: Target #1 (`YLS`, `P7 N→Y`) vs Target #2 (`AID`, `P8 S→F`)

| Biophysical Property | Target #1: `YLS` vs `YLS_WT` (`P7 N→Y`) | Target #2: `AID` vs `AID_WT` (`P8 S→F`) |
| :--- | :--- | :--- |
| **HLA-A\*02:01 Presentation (`ipTM`)** | Equivalent (`0.89–0.99` both) — TCR selectivity mandatory | Equivalent (`0.90–0.99` both) — TCR selectivity mandatory |
| **Backbone Switch (`>0.75 Å` Cα)** | **None** (`120/120` in 1 Cα basin; `P6-Asn` subtle `0.77 Å` Cα / `1.50 Å` heavy shift) | **Major** (`S1` `P6-UP/P7-DOWN` & `MD_A` `Dual-UP` are `100%` mutant-exclusive) |
| **Effect on Neighbor Plasticity** | **Stabilizes `P6-Asn`** (`1.8×` *lower* heavy spread in mutant) | **Destabilizes `P5–P7`** (`2.2–3.4×` *higher* plasticity in mutant) |
| **Direct Mutated-Residue Epitope** | **Bimodal (`~9 Å` toggle):** `UP` (`63%`, `+1.3–3.3 Å`, `Gln155`) vs `DOWN` (`27%`, `-1.25 Å`, `His114`) | **Unimodal (`100%`):** `P8-Phe` towers `+2.4–2.6 Å` above `P8-Ser` in every single model |
| **Largest Cross-Reactivity Trap** | Designing blindly against `S1` (buried `P7-Tyr`) without exploiting the `P7` cavity / `P7-Asn` clash | Designing against `S0` (`C0`) anchored on `P4–P5` without engaging `P8-Phe` |

### 4.2 Recommended TCR Design Strategy for Target #1 (`YLS`)
1. **Primary Track (`~70%` of design allocation) — Target the Towering `P7-Tyr` UP States (`YLS S0` + `YLS MD0`):**
   - `S0` (`boltz2_xray/seed101_sample0`, `16.51 Å`) and `MD0` (`boltz2_md/seed210_sample1`, `18.52 Å`) represent `63%` of the ensemble and project the `P7-Tyr` phenol ring **`+1.30` to `+3.32 Å` above `YLS_WT`** (`P7-OH` **`2.89–3.04 Å`** clear of every `YLS_WT` `P7-Asn` atom).
   - Engineer `CDR3β` (with `CDR3α` bracing `P4-Gly`/`P5-Leu`/`P6-Asn`) to form a **snug aromatic + H-bond pocket around `P7-Tyr`'s benzene ring and phenolic `OH`** (π–π / cation–π / hydrophobic rim + polar acceptor/donor for `P7-OH`). Even if free `YLS` partially equilibrates with `S1` on the cell surface, strong `CDR3β` affinity for `P7-Tyr` in the UP conformation will thermodynamically pull `P7-Tyr` out of `His114` via conformational selection / induced fit, while `YLS_WT`'s shorter `P7-Asn` leaves a high-penalty unfilled cavity.
2. **Hedging Track (`~30%` of design allocation) — Explicit Negative Design on `YLS S1` (`protenix/seed102_sample0`) & `S2`:**
   - Because `Protenix` strongly favors `S1` (`14/20` + `2/20` `Boltz-2 MD`), include a secondary panel designed against `S1` **specifically placing a bulky `CDR3β` side chain directly over the recessed `P7` space** (`14.5–16.0 Å` height) so it **sterically clashes with `YLS_WT`'s upward `P7-Asn` (`15.9 Å`)** while complementing `YLS S1`'s buried `P7-Tyr` (`13.95 Å`) and lifted `P6-Asn` (`13.55 Å`).
3. **Mandatory Dual-Oracle Counter-Screening (`Boltz-2` + `Mol-1`):**
   - Because `YLS` and `YLS_WT` share `100%` of their `P1–P6, P8–P9` backbone, **every candidate `YLS` TCR must be co-folded against both `YLS` and `YLS_WT`** (`YLS_WT S0` `boltz2_xray/seed102_sample0` and `YLS_WT S1` `protenix/seed104_sample0`) using both `Boltz-2` and `Mol-1`, retaining only TCRs showing a decisive `ΔipTM` / `ΔPAE` / interface-energy margin in favor of `YLS` over `YLS_WT`.

### 4.3 Suspicious Predictor Divergence Flagged
`Boltz-2` (`X-ray` `20/20`, `MD` `18/20`) and `Protenix` (`14/20` `S1`, `4/20` `S2`, `2/20` `S0`) strongly disagree on the thermodynamic balance between **`P7-Tyr ↔ Gln155` (UP)** and **`P7-Tyr ↔ His114/Arg97` (DOWN)** on `YLS` (with a parallel smaller `1.6 Å` height split on `YLS_WT`: `Boltz-2 X-ray` `15.93 Å` vs `Protenix` `14.25 Å`). Without an empirical crystal structure of `YLS`, **neither `Boltz-2` nor `Protenix` alone can be trusted to pick a single `P7-Tyr` rotamer**—making our multi-conformer panel (`S0`, `MD0`, `S1`, `S2`) plus dual-oracle (`Boltz-2` + `Mol-1`) TCR co-folding essential.

---

## 5. Data, Structure, and Code Availability

All outputs are persisted in Modal Volume `matchmakers-runs:/runs/20261214-pMHC-YLS_WT-specificity/` and locally under `results/20261214-pMHC-YLS_WT-specificity/`:
- **Figures (`figures/`):** `fig01_yls_vs_ylswt_joint_landscape.png`, `fig02_per_residue_shift_rmsf_and_bulge.png`, `fig03_p7_microenv_rotamers_and_selectivity.png`, `fig04_ylswt_heterogeneity_qc_and_cost.png`
- **3D Renders (`alignments_png/`):** `align_YLS_vs_YLS_WT_conformers_3d.png`, `align_YLS_vs_YLS_WT_by_tool_3d.png`
- **UCSF ChimeraX Interactive Bundle:** `chimerax_YLS_vs_YLS_WT_conformers.zip` (`align_YLS_vs_YLS_WT_conformers.cxc` + `README.txt` + `7` pre-aligned Two-Track `.cif` conformers with `HLA Arg97, Tyr116, Trp147, Val152, Gln155` sticks)
- **Tables (`metrics/`):** `joint_120_samples_metrics.csv`, `two_track_conformers_and_specificity.csv`, `yls_vs_ylswt_by_tool.csv`, `yls_wt_heterogeneity_by_tool.csv`, `per_residue_yls_vs_wt.csv`, `p7_hbond_network_summary.json`, `stage2_implicit_qc.json`, `cost_and_runtime_summary.json`
- **Analysis Script:** [analyze_yls_specificity.py](file:///home/antigravity/philippzross/matchmakers_tcr/scripts/analyze_yls_specificity.py)
