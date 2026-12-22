# Code & Project Post-Mortem Review (`20261221-full-scale`)

**Date:** December 22, 2026  
**Scope:** End-to-end audit of `src/matchmakers_tcr/pipelines/`, `scripts/`, `modal_apps/`, `configs/tcr_design_manifest.json`, `results/20261221-full-scale/REPORT.md`, ChimeraX scripts, and final submission `submissions/pross-tfold.csv`.

---

## 1. Verified Clean (Zero Submission-Blocking Errors)

All critical competition and structural integrity invariants were independently audited and passed:
- **Submission integrity (`submissions/pross-tfold.csv`):** `VALID (0 errors, 0 warnings)`; `255,108` bytes, UTF-8 (no BOM), LF newlines; **400 / 400** exact sequence matches to TCRAFT `assemble_alpha` / `assemble_beta`; **400 / 400** unique `(V_alpha, V_beta, CDR3_alpha, CDR3_beta, J_alpha, J_beta)` 6-tuples and full α/β sequence pairs across *both* epitopes (zero cross-epitope collisions); `0` non-canonical amino acids; `0` hard developability liabilities (`0` internal Cys, `0` N-glycosylation sequons, `0` 4+ homopolymers across all 800 CDR3 loops).
- **Peptide & PAE input fidelity:** Audited all `2,000` Boltz-2 X-ray YAMLs, `1,280` Boltz-2 MD YAMLs, and `200` Protenix-MSA JSONs + `.a3m` files — **100% exact** target and WT sequences (`YLSGLNYLV` / `YLSGLNNLV`, `AIDAALTFV` / `AIDAALTSV`), exact `chain_lengths` and 0-based `cdr3_alpha_range`/`cdr3_beta_range` slicing verified against co-folded `.cif` structures.
- **Direct mutation-site engagement (Top-50/epitope):** **100 / 100** designs make direct heavy-atom contacts (`<= 4.5 Å`) to the neoantigen mutation site in **both** Boltz-2 X-ray and Protenix-MSA (`YLS` P7-Tyr: median `28` X-ray / `18` Protenix, min `8 / 2`; `AID` P8-Phe: median `25` X-ray / `35` Protenix, min `4 / 17`; zero non-contacting outliers).
- **De novo CDR3 novelty:** `0 / 400` designs copy crystal template CDR3α or CDR3β sequences verbatim (minimum combined Hamming distance `8` aa; median `13` aa across α+β).
- **Visual bundle & security hygiene:** `view_YLS_top10.cxc` and `view_AID_top10.cxc` match final `submissions/pross-tfold.csv` Top-10 `10/10` on both epitopes; zero API keys, tokens, IPs, or local VM paths in uncommitted code or `REPORT.md`; `pytest -q` (`48 passed, 1 skipped`) and `ruff check` (`0` errors) pass; RunPod (`pods: []`) and Modal (`0` running apps) clean.

---

## 2. Mistakes, Limitations & Technical Debt to Fix in v2

### High Priority

1. **Final Multi-Engine Ranking Logic Lives Outside `cofold_screen.py` (Reproducibility Gap)**
   - *What happened:* The final integrated portfolio ranking (combining Boltz-2 X-ray + Boltz-2 MD consensus + decoy `cdr3_pep_ipae` + decoy `pair_chains_iptm` + 7-conformer template matrix + within-Top-50 Protenix-MSA re-ranking) was computed via ad-hoc analysis scripts during the swarm rather than merged into `src/matchmakers_tcr/pipelines/cofold_screen.py`. Running `scripts/run_cofold_screen.py --mode rank-export` alone currently will not reproduce the exact final `submissions/pross-tfold.csv` rank order.
   - *v2 Fix:* Promote the complete multi-engine consensus, decoy-interface, template-matrix, and Protenix-MSA ranking formula into `cofold_screen.py` (`compute_multi_engine_score` + `select_ranked_portfolio`) with deterministic CLI support and regression tests.

2. **Global `decoy_max_iptm` Blind Spot in `cofold_screen.py`**
   - *What happened:* `cofold_screen.py` evaluates unrelated HLA-A\*02:01 decoys (`3REW`, `7ZUC`) using global 5-chain `ipTM`. Because HLA heavy/B2M and TCR Vα/Vβ pairing dominate global complex `ipTM`, unrelated decoys still scored `~0.95`, making `decoy_max_iptm - 0.5` nearly uninformative until we extracted exact peptide–CDR3 `cdr3_pep_ipae` and chain-pair `pair_chains_iptm` (C↔D/E) outside the module.
   - *v2 Fix:* Compute `decoy_min_cdr3_pep_ipae` and `decoy_max_pep_tcr_iptm` natively inside `score_completed_jobs` and use them in `compute_final_score` instead of global 5-chain `decoy_max_iptm`.

3. **Protenix Single-Sequence Failure Mode & Incomplete Native CLI Support**
   - *What happened:* Our initial Stage 3B Protenix pass (`$1.82`) ran `protenix_base_default_v1.0.0` with `--use_msa false` and no ESM embeddings, causing all 100 5-chain TCR–pMHC complexes to remain unfolded (`ipTM ~0.18`, `RMSD ~32 Å`). Additionally, `build_protenix_cli_command` defaults to `-e 1` (which showed ~20% flipped poses in our pilot until switched to `-e 5`) and `run_cofold_screen.py` does not natively convert Protenix's `full_data_sample_*.json` (`token_pair_pae`) into `pae_*.npz` or generate gap-padded V-gene `.a3m` caches.
   - *v2 Fix:* Disallow `protenix_base_default_v1.0.0` with `--use_msa false` (fail fast unless real MSAs or an ESM checkpoint are configured); default Protenix to `-e 5 --need_atom_confidence true`; integrate V-gene `.a3m` MSA cache building and `token_pair_pae` extraction directly into `cofold_screen.py`.

### Medium Priority

4. **Single-Sample / Single-Seed (`msa: empty`) Stochasticity in Stage 3A Boltz-2**
   - *What happened:* Stage 3A-1 (`boltz2_xray`) and 3A-2 (`boltz2_md`) ran with `diffusion_samples=1`, `seed=101`, and `msa: empty` to fit 3,280 jobs under budget. While docking geometry and contacts were strongly reproducible across engines (`r = +0.55..+0.70`), single-sample WT differential margins (`ΔiPAE`) showed near-zero cross-conditioning correlation (`r = +0.02..+0.05`).
   - *v2 Fix:* Run multi-sample (`diffusion_samples=3–5`) Boltz-2 with cached HLA/B2M + V-gene MSAs on the top ~200–300 candidates per target to suppress diffusion variance in `ΔiPAE`.

5. **Backfilled Clashing & Mutated-Framework Stage 1 Crystal Scaffolds**
   - *What happened:* Expanding Stage 1 to `top_k_per_conformer=25` with `max_per_v_alpha=3` backfilled `35 / 100` scaffolds carrying `1–7` rigid germline–peptide clashes (accounting for `4/10` YLS and `2/10` AID Top-10 designs, and `34/100` YLS / `20/100` AID in R1–100). Moreover, `6 / 44` crystal templates had `< 96%` V-domain sequence identity to wild-type human TCRAFT germlines (`20XF` 87%/90%, `6R2L` 92%, `4MNQ` 95%, `2P5E` 95%), so Stage 2 LigandMPNN conditioned on slightly mutated crystal CDR1/CDR2 side chains before Stage 3 reverted to exact TCRAFT wild-type germlines. (Mitigated because all 400 submitted designs were re-folded *de novo* with exact TCRAFT germlines and verified clash-free in Boltz-2/Protenix.)
   - *v2 Fix:* Thread and locally repack/relax every docked Stage 1 template onto its exact wild-type TCRAFT V/J germline sequence prior to Stage 2 inverse folding, and gate out unrelaxed templates with `< 95%` germline identity or `> 1` clash.

6. **Stage 2 Inverse-Folding Simplifications (Independent α/β Sampling, Fixed Backbones, Disabled OLGA/HERMES)**
   - *What happened:*
     - CDR3α and CDR3β were sampled independently from single-pass unmasked logits (`compute_contrastive_logits`) and paired post-hoc, omitting CDR3α–CDR3β inter-loop steric/electrostatic coupling during sequence generation.
     - Rigid crystal CDR3 backbones locked each scaffold to a single loop length and conformation (leaving `0 / 400` designs at `CDR3_alpha` length 14).
     - `olga 1.3.0` failed to initialize (`load_model.model_params_file` API mismatch) and `HERMES` was disabled due to a `numpy 2.x` dependency conflict, so Stage 2 ran purely on `ligandmpnn_v_32_020_25.pt` (a ligand-aware checkpoint run with empty ligand context) without a live repertoire `P_gen` prior or 3D physics energy model.
   - *v2 Fix:* Implement joint autoregressive CDR3α+β contrastive decoding; repair `olga 1.3.0` / `soNNia` integration for true human `P_gen` nativeness scoring; test SolubleMPNN / TCR-fine-tuned inverse folding and loop-backbone remodeling (e.g., RFdiffusion/BoltzGen partial diffusion) to unlock diverse CDR3 loop lengths.

7. **Asymmetric Stage 3B Depth Across Ranks 51–200 & Harder YLS Specificity Bottleneck**
   - *What happened:* Unrelated decoys were run on Top-110/epitope, 7-conformer templates on Top-30/epitope, and Protenix-MSA on Top-50/epitope (re-ranked strictly within R1–50 to avoid missing-data bias). Within YLS Top-50, one Protenix-geom-failing design (`6Q3S_0038`, `CoM_X = -3.19 Å`) remained at Rank #16 because of its large Boltz-2 X-ray margin (`ΔiPAE = +7.53`), and Ranks 101–200 contain `65` (`YLS`) and `19` (`AID`) both-engine Tier-1 fallbacks (all geometry-passing, but without positive WT `ΔiPAE` on single-sample Boltz-2). `YLS` (`P7-Tyr → Asn`, 22% X-ray T0, 9 Triple-T0) was ~2× harder than `AID` (`P8-Phe → Ser`, 39% X-ray T0, 28 Triple-T0).
   - *v2 Fix:* Allocate a 2× deeper Stage 2 generation & Stage 3A screening pool for subtler polar-to-polar/aromatic-to-polar substitutions like `YLS` (`P7-Tyr/Asn`), run Protenix-MSA across all 100 guaranteed-tested designs, and apply a hard/stronger demotion for cross-engine geometry failures.

### Low Priority / Code Hygiene

8. **Schema & Developability Polish**
   - `ALL_CONFORMER_SCORE_COLUMNS` lacks an explicit `engine` column, forcing `eval_stage` string overloading (`cofold_induced_fit_md`, `cofold_induced_fit_protenix`). Add an `engine` column in schema v2.
   - Soft chemical degradation motifs (`NG`/`NS` deamidation in `83 / 800` CDR3 loops; `DG` isomerization in `140 / 800` loops) were not filtered — acceptable for lentiviral cell-surface TCRAFT screening, but worth softly penalizing for soluble TCR biologics.
   - `scripts/runpod_ctl.py` expanded rapidly (`~2,400` lines) during live RunPod troubleshooting (FUSE `tar --no-same-owner`, `uv` bootstrap, per-slot GPU retries, CUDA checks); refactor into a clean `src/matchmakers_tcr/cloud/runpod.py` module with focused unit tests.
   - Note minor human-readable typo in internal swarm log #44 (`AIDAALSFV`), verified **not** present in any actual `.a3m`, `.json`, `.yaml`, or CSV file (`AIDAALTSV` verified 100%).
