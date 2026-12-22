# Custom Target Workflow Guide (Plug-and-Play v2 Pipeline)

This guide walks through taking any custom target peptide–MHC (pMHC) structure(s) — plus optional wild-type (WT) / self-peptide negative-control structure(s) — and producing **200 ranked, target-specific, TCRAFT-assembled TCR designs** using the v2 Contrastive Atlas-Guided TCR Design pipeline.

All commands are run from the repository root. Replace placeholder names (`NYESO`, `my-team`, paths under `data/custom_targets/` or `experiments/nyeso/`) with your own target identifiers.

> **Important:** Every score produced by this pipeline (`LL`, `iPAE`, `ipTM`, `delta_decoy_ipae`, `delta_decoy_pair_iptm`, and empirical HLA-A\*02:01 structural priors) is a **predicted binding and specificity proxy**, not an empirical affinity measurement. Experimental SPR/BLI/flow-cytometry validation is required before any therapeutic or functional claim.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Step 0\nTarget Manifest\n(init_target_manifest.py)"] --> B["Stage 1\nGermline Dock Atlas\n(build_dock_atlas.py\n+ optional OpenMM relax)"]
    B --> C["Stage 2\nContrastive CDR3α+β\nInverse Folding\n(LigandMPNN / SolubleMPNN\n+ OLGA P_gen)"]
    C --> D["Stage 3\nStaged Co-Folding\n(Boltz-2 X-ray/MD, Decoys,\n7× Templates, Protenix-MSA)"]
    D --> E["Stage 4\nMulti-Engine Consensus\nRanking & Validation\n(200 TCRAFT Designs)"]
```

---

## Prerequisites & Input Format

### Structure Format & Chain Convention

Input target and negative-control pMHC files may be **mmCIF** (`.cif` / `.cif.gz`) or **PDB** (`.pdb`). By default the pipeline uses the 5-chain complex convention (3 chains for pMHC inputs, 5 chains after TCR docking and during co-folding):

| Chain | Role | Required in pMHC Input? | Notes |
| :---: | :--- | :---: | :--- |
| `A` | HLA heavy chain | Yes | Full ectodomain (or alpha1–alpha2 groove if using `--groove-only` in Stage 3) |
| `B` | β2-microglobulin (B2M) | Optional | Falls back to canonical human B2M sequence from the manifest when absent |
| `C` | Peptide | Yes | Must match across all positive `--target-cifs` (and separately across `--negative-cifs`) |
| `D` | TCR α chain | Output / co-fold | Added by Stage 1 docking and Stage 3 co-folding |
| `E` | TCR β chain | Output / co-fold | Added by Stage 1 docking and Stage 3 co-folding |

Non-default chain IDs can be overridden during Step 0 with `--hla-chain`, `--b2m-chain`, and `--peptide-chain`.

### Compute & Environment Matrix

| Stage | Local CPU (stdlib only) | Local GPU / Modal L4 | RunPod Multi-GPU |
| :--- | :--- | :--- | :--- |
| **Step 0** Manifest init | Supported (no heavy deps) | — | — |
| **Stage 1** Dock atlas build | Supported (pure-Python Kabsch + threading) | — | — |
| **Stage 1b** OpenMM 5-chain relax | — | Recommended (`modal run modal_apps/tcr_scaffold_relax.py`) | — |
| **Stage 2** Contrastive CDR3α+β design | `--backend mock` dry runs | Production (`run_contrastive_design.py` or `modal run modal_apps/tcr_design_gen.py`) | Optional |
| **Stage 3** Co-folding screen | `--mode prepare` & `--mode score` | `--mode run-local` | Production (`scripts/runpod_ctl.py`) |
| **Stage 4** Rank, export & validate | Supported (stdlib only) | — | — |

Install the package in editable mode once:

```bash
python3 -m pip install -e ".[dev]"
```

Optional extras:

- `modal>=1.0` (`python3 -m pip install -e ".[modal]"`) for Stage 1b relaxation and Stage 2 Modal L4 inverse folding (requires `modal setup`).
- `RUNPOD_API_KEY` (set in your environment or a gitignored `.env` file) plus an SSH key for RunPod Stage 3 waves. **Never** commit or paste API keys into logs, configs, or docs.

---

## Step 0 — Initialize a Custom Target Manifest

`scripts/init_target_manifest.py` parses your local pMHC structures (via `read_structure`), validates peptide consistency across conformers, and emits a self-contained JSON manifest.

```bash
python3 scripts/init_target_manifest.py \
  --target-id NYESO \
  --target-cifs data/custom_targets/nyeso_state1.cif data/custom_targets/nyeso_state2.cif \
  --negative-cifs data/custom_targets/nyeso_wt1.cif \
  --weights 0.6 0.4 \
  --hla-allele "HLA-A*02:01" \
  --team-slug my-team \
  --team-display-name "My Team" \
  --epitope-number 1 \
  --generation-multiplier 1.0 \
  --target-count 200 \
  --guaranteed-count 100 \
  --out configs/nyeso_manifest.json
```

**What is auto-extracted and validated:**

- **Sequences:** HLA heavy chain (`A`), B2M (`B`, or manifest default human B2M if absent), target peptide (`C`), and optional WT/self peptide (`C` from `--negative-cifs`).
- **Consistency checks:** All `--target-cifs` must share the exact same target peptide sequence; all `--negative-cifs` (when provided) must share a single negative peptide sequence distinct from the target.
- **Conformer entries:** Assigns IDs (`{target_id}_P0`, `{target_id}_P1`, ..., `{target_id}_NEG0`, ...), stores resolved `local_path` entries so no Modal staging is needed, and normalizes `portfolio_weights` to sum to `1.0` (uniform if `--weights` is omitted).
- **Decoys & schema validation:** Attaches unrelated HLA-A\*02:01 decoys (`3REW` / `CLGGLLTMV` and `7ZUC` / `LLLGIGILV`), then reloads the written file via `load_design_manifest` to verify schema validity.

**Optional flags:**

- `--eval-cifs path/to/eval1.cif ...` — add held-out positive evaluation conformers (`role: positive_eval`).
- `--hla-chain`, `--b2m-chain`, `--peptide-chain` — override default `A` / `B` / `C` chain IDs.
- **No WT/self control?** Simply omit `--negative-cifs`. The pipeline runs cleanly in MHC-only contrastive mode (`docked_wt_cifs_json="{}"`) and relies on target vs. MHC-only contrast plus the unrelated decoys (`3REW` / `7ZUC`) during Stage 3.
- **Subtler mutations (e.g., single conservative substitution):** Set `--generation-multiplier 2.0` so Stage 3 screens a larger candidate pool when `--use-target-pool-multipliers` is passed.

---

## Stage 1 — Build & Relax the Canonical Germline Dock Atlas

### 1a. Build the Dock Atlas (Local CPU)

Wild-type TCRAFT germline threading is **enabled by default** before scoring and writing docked 5-chain twins (use `--no-thread-wildtype-germline` only to reproduce legacy v1 behavior). Because Step 0 writes `local_path` on every conformer, Modal staging is skipped automatically (or pass `--skip-stage` explicitly).

```bash
python3 scripts/build_dock_atlas.py \
  --manifest configs/nyeso_manifest.json \
  --out-dir experiments/nyeso/dock_atlas \
  --min-v-identity 0.95 \
  --max-germline-clashes 1 \
  --top-k-per-conformer 25 \
  --max-per-v-alpha 3
```

Key outputs:

- `experiments/nyeso/dock_atlas/dock_atlas_scaffolds.csv`
- `experiments/nyeso/dock_atlas/docked/<TARGET_ID>/*.cif` (target, WT if provided, and MHC-only twins)

**Useful flags:**

- `--targets NYESO` — restrict to specific target IDs (defaults to all targets in `--manifest`).
- `--offline-pdb-dir <dir>` and `--offline-metadata <tsv>` with `--no-network` — run completely offline using a local STCRDab template cache.
- `--mhc-only-mode {remove_peptide,poly_ala_p4_p8}` — contrastive MHC-only baseline construction (default: `remove_peptide`).
- `--dry-run` — inspect planned work without downloading or writing files.

### 1b. Relax Threaded 5-Chain Scaffolds with OpenMM (Optional, Recommended)

OpenMM relaxation on Modal L4 rebuilds side chains for the threaded wild-type TCRAFT germline residues, resolves minor heavy-atom steric clashes against the peptide/MHC, re-scores the relaxed atlas, and marks `germline_repacked=true`.

Inspect the plan first:

```bash
modal run modal_apps/tcr_scaffold_relax.py \
  --scaffolds-csv experiments/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --manifest configs/nyeso_manifest.json \
  --max-scaffolds 2 \
  --dry-run
```

Run full atlas relaxation (local CIFs are inlined automatically):

```bash
modal run modal_apps/tcr_scaffold_relax.py \
  --scaffolds-csv experiments/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --manifest configs/nyeso_manifest.json \
  --batch-size 12 \
  --local-out-dir experiments/nyeso/dock_atlas_relaxed
```

Key outputs:

- `experiments/nyeso/dock_atlas_relaxed/dock_atlas_scaffolds.csv` (`germline_repacked=true`)
- `experiments/nyeso/dock_atlas_relaxed/openmm_relax_qc.json` (pre/post clash counts and TCR Cα RMSD)

---

## Stage 2 — Contrastive CDR3α+β Inverse Folding

Stage 2 v2 defaults:

- **Joint autoregressive α+β decoding** (`--sampling-mode joint_autoregressive`): encodes each twin once and decodes interleaved CDR3α and CDR3β positions jointly so the α–β loop interface co-adapts step by step.
- **MPNN architecture** (`--model-type ligand_mpnn`, default): also supports `soluble_mpnn` (for soluble biologics / TCR-mimics) and `protein_mpnn`. Checkpoints auto-resolve from `--model-type`.
- **OLGA `P_gen` repertoire nativeness prior**: active by default (falls back gracefully to unmasked `P_gen` if a TCRAFT allele alias is missing from OLGA's anchor table). Opt out with `--disable-olga` (local CLI) or `--no-use-olga` (Modal).
- **Developability & soft liabilities**: hard TCRAFT/cysteine/N-glyc/homopolymer filters run by default. Chemical liability motifs (`NG`, `NS`, `DG`) are always tracked without penalizing cell-surface TCRAFT display (`--soft-liability-penalty 0.0`). Pass `--soft-liability-penalty 0.15` when designing soluble TCR biologics.

### Option A — Modal L4 GPU (Recommended)

Local `--scaffolds-csv` and referenced docked CIFs (plus custom `--manifest` when provided) are automatically packed and sent to the Modal worker:

```bash
modal run modal_apps/tcr_design_gen.py \
  --run-name nyeso-gen-v2 \
  --manifest configs/nyeso_manifest.json \
  --scaffolds-csv experiments/nyeso/dock_atlas_relaxed/dock_atlas_scaffolds.csv \
  --model-type ligand_mpnn \
  --sampling-mode joint_autoregressive \
  --n-samples-per-scaffold 100 \
  --max-per-scaffold 5 \
  --score-all-conformers \
  --local-out-dir experiments/nyeso/gen
```

Add `--soft-liability-penalty 0.15` (and optionally `--model-type soluble_mpnn`) for soluble TCR formats, or `--smoke-test` to enforce the manifest's budget cap (`modal_smoke_max_candidates_per_target`).

### Option B — Local GPU or CPU Dry Run

Local GPU (with LigandMPNN repo and weights staged locally):

```bash
python3 scripts/run_contrastive_design.py \
  --manifest configs/nyeso_manifest.json \
  --scaffolds-csv experiments/nyeso/dock_atlas_relaxed/dock_atlas_scaffolds.csv \
  --out-dir experiments/nyeso/gen \
  --backend ligandmpnn \
  --weights-dir /path/to/weights/ligandmpnn \
  --ligandmpnn-repo-dir /path/to/LigandMPNN \
  --model-type ligand_mpnn \
  --sampling-mode joint_autoregressive \
  --n-samples-per-scaffold 100 \
  --max-per-scaffold 5 \
  --score-all-conformers
```

Fast CPU smoke test (no GPU or MPNN weights required):

```bash
python3 scripts/run_contrastive_design.py \
  --manifest configs/nyeso_manifest.json \
  --scaffolds-csv experiments/nyeso/dock_atlas/dock_atlas_scaffolds.csv \
  --out-dir experiments/nyeso/gen_mock \
  --backend mock \
  --sampling-mode joint_autoregressive \
  --n-samples-per-scaffold 20 \
  --score-all-conformers
```

*(Note: For subtler mutations, `generation_multiplier` in your manifest is applied downstream in Stage 3 via `scripts/run_cofold_screen.py --use-target-pool-multipliers`.)*

Key outputs:

- `experiments/nyeso/gen/designed_candidates.csv`
- `experiments/nyeso/gen/all_conformer_scores.csv` (or `gen_all_conformer_scores.csv` from Modal)
- `experiments/nyeso/gen/contrastive_design_summary.json`

---

## Stage 3 — Staged Co-Folding Verification

Stage 3 cross-validates candidates across complementary structural engines:

1. **Boltz-2 X-ray** (`boltz2_xray`) — primary static complex geometry and target vs. WT specificity.
2. **Boltz-2 MD** (`boltz2_md`) — conformational flexibility check.
3. **Unrelated decoys** (`3REW`, `7ZUC`) — native peptide–TCR interface `iPAE` and pair-`ipTM` specificity (`delta_decoy_ipae`, `delta_decoy_pair_iptm`).
4. **7× per-conformer template matrix** (`--template-matrix`) — induced-fit conformer robustness on top finalists.
5. **Protenix-MSA** (`protenix`) — independent cross-engine confirmation using paired/unpaired V-gene MSAs.

### 3a. Prepare Inputs & Build the Reusable V-Gene MSA Cache

The v2 pipeline includes a **fail-fast safety guard** that blocks running non-ESM Protenix checkpoints (such as the default `protenix_base_default_v1.0.0`) without MSAs, because single-sequence non-ESM Protenix fails to fold TCR–pMHC complexes reliably. Building the reusable germline V-gene `.a3m` and Boltz-2 `.csv` MSA cache once handles both Protenix and Boltz-2 cleanly.

```bash
python3 scripts/run_cofold_screen.py \
  --mode prepare \
  --manifest configs/nyeso_manifest.json \
  --candidates-csv experiments/nyeso/gen/designed_candidates.csv \
  --out-dir experiments/nyeso/cofold_boltz \
  --engines boltz2_xray boltz2_md protenix \
  --msa-dir experiments/nyeso/msa_cache \
  --build-msa-cache \
  --fetch-missing-msas \
  --max-candidates-per-target 200 \
  --use-target-pool-multipliers \
  --write-msa-plan
```

*(Only override the single-sequence guard when intentionally benchmarking an ESM-free model using `--allow-unsafe-protenix-single-seq`, or switch to an ESM checkpoint via `--protenix-model protenix_base_esm_v1.0.0`.)*

To prepare the 7× per-conformer template-conditioned Boltz-2 matrix on your top finalists (e.g., top 20 per target):

```bash
python3 scripts/run_cofold_screen.py \
  --mode prepare \
  --manifest configs/nyeso_manifest.json \
  --candidates-csv experiments/nyeso/gen/designed_candidates.csv \
  --out-dir experiments/nyeso/cofold_templates \
  --engines boltz2_xray \
  --msa-dir experiments/nyeso/msa_cache \
  --template-matrix \
  --template-top-k 20
```

### 3b. Run Co-Folding (Option A — Local GPU)

Multi-sample Boltz-2 (`--diffusion-samples 3`, scored with `--sample-agg median`) and Protenix-MSA (`--protenix-n-samples 5`):

```bash
# Boltz-2 X-ray + MD + unrelated decoys
python3 scripts/run_cofold_screen.py \
  --mode run-local \
  --manifest configs/nyeso_manifest.json \
  --candidates-csv experiments/nyeso/gen/designed_candidates.csv \
  --out-dir experiments/nyeso/cofold_boltz \
  --engines boltz2_xray boltz2_md \
  --msa-dir experiments/nyeso/msa_cache \
  --diffusion-samples 3 \
  --boltz-chunk-size 30 \
  --recycling-steps 3 \
  --sampling-steps 200 \
  --seed 101

# Protenix-MSA cross-engine verification
python3 scripts/run_cofold_screen.py \
  --mode run-local \
  --manifest configs/nyeso_manifest.json \
  --candidates-csv experiments/nyeso/gen/designed_candidates.csv \
  --out-dir experiments/nyeso/cofold_boltz \
  --engines protenix \
  --msa-dir experiments/nyeso/msa_cache \
  --protenix-model protenix_base_default_v1.0.0 \
  --protenix-n-samples 5 \
  --protenix-chunk-size 25 \
  --seed 101
```

Score completed predictions (emits `evaluated_candidates.csv`, `all_conformer_scores.csv`, and `per_engine_evaluated.json`):

```bash
python3 scripts/run_cofold_screen.py \
  --mode score \
  --manifest configs/nyeso_manifest.json \
  --candidates-csv experiments/nyeso/gen/designed_candidates.csv \
  --out-dir experiments/nyeso/cofold_boltz \
  --engines boltz2_xray \
  --sample-agg median \
  --evaluated-csv experiments/nyeso/cofold_boltz/evaluated_xray.csv
```

Repeat `--mode score` with `--engines boltz2_md` (to `evaluated_md.csv`) and `--engines protenix` (to `evaluated_protenix.csv`), and run `--mode run-local` + `--mode score` on `experiments/nyeso/cofold_templates` to produce `experiments/nyeso/cofold_templates/all_conformer_scores.csv`.

*(For multi-GPU local machines, split work across GPUs with `--shard-index <0..N-1> --num-shards <N>`.)*

### 3c. Run Co-Folding (Option B — RunPod Multi-Pod Wave)

`scripts/runpod_ctl.py` deploys sharded GPU pods, bootstraps Boltz-2/Protenix, executes detached jobs with checkpointing, pulls results, and terminates pods automatically when `--terminate` is passed.

```bash
# 1. Deploy Boltz-2 wave (X-ray + MD + decoys)
python3 scripts/runpod_ctl.py deploy-wave \
  --wave-name nyeso-boltz \
  --manifest configs/nyeso_manifest.json \
  --candidates-csv experiments/nyeso/gen/designed_candidates.csv \
  --prepared-dir experiments/nyeso/cofold_boltz \
  --out-dir experiments/nyeso/cofold_boltz \
  --msa-dir experiments/nyeso/msa_cache \
  --engines boltz2_xray boltz2_md \
  --diffusion-samples 3 \
  --boltz-chunk-size 30 \
  --num-pods 2 \
  --gpu-count 1

# 2. Poll progress, GPU utilization, and log tails
python3 scripts/runpod_ctl.py poll-wave \
  --wave-state experiments/nyeso/cofold_boltz/wave_state.json

# 3. Pull completed results/checkpoints/logs and terminate pods
python3 scripts/runpod_ctl.py pull-wave \
  --wave-state experiments/nyeso/cofold_boltz/wave_state.json \
  --score-on-pod \
  --terminate
```

Run an analogous wave for `--engines protenix` (and optionally `--template-matrix --template-top-k 20` for the 7× template check). When finished, **always verify no pods remain running**:

```bash
python3 scripts/runpod_ctl.py status
```

Confirm `"pods": []` in the JSON output.

---

## Stage 4 — Multi-Engine Consensus Ranking, Export & Validation

Combine Boltz-2 X-ray, Boltz-2 MD, decoy interface specificity metrics, the 7× template-conditioned conformer matrix, and Protenix-MSA re-ranking into a diversified, basin-balanced portfolio of **200 ranked TCRAFT designs**.

```bash
python3 scripts/run_cofold_screen.py \
  --mode rank-export \
  --manifest configs/nyeso_manifest.json \
  --xray-evaluated-csv experiments/nyeso/cofold_boltz/evaluated_xray.csv \
  --md-evaluated-csv experiments/nyeso/cofold_boltz/evaluated_md.csv \
  --decoy-metrics-json experiments/nyeso/cofold_boltz/analysis/stage3b_decoy_interface_metrics.json \
  --template-conformer-csv experiments/nyeso/cofold_templates/all_conformer_scores.csv \
  --protenix-evaluated-csv experiments/nyeso/cofold_boltz/evaluated_protenix.csv \
  --protenix-scope top100 \
  --max-per-scaffold 8 \
  --max-per-v-pair 12 \
  --master-metrics-out experiments/nyeso/final_master_metrics.csv \
  --submission-out submissions/my-team.csv
```

Optional flags:

- `--decoy-evaluated-csv <csv>` — supply decoy metrics via an evaluated CSV instead of (or alongside) `--decoy-metrics-json`.
- `--protenix-scope {top50,top100,all,none}` — rank band within each target where Protenix-MSA re-ranking is applied (default: `top100`).
- `--no-demote-cross-engine-geom-fail` — disable strict demotion of Protenix geometry failures behind passing peers.
- **Single-engine fallback:** Omit `--xray-evaluated-csv` and pass `--evaluated-csv <path>` to rank from a single `evaluated_candidates.csv`.

### Validate the Final Submission CSV

Pass `--manifest` so `matchmakers-tcr validate` checks sequences and counts against your custom target definition (omitting `--manifest` validates against the default MATCHMAKERS competition targets):

```bash
matchmakers-tcr validate submissions/my-team.csv \
  --team my-team \
  --manifest configs/nyeso_manifest.json
```

Expected result: `VALID` with **0 errors, 0 warnings**, and **200** ranked, unique, exact TCRAFT-assembled designs for your target peptide.

---

## Reproducibility & Scientific Caveats Checklist

- **Proxy scores vs. wet-lab reality:** All scores (`LL`, `iPAE`, `ipTM`, `delta_decoy_ipae`, `delta_decoy_pair_iptm`, composite `final_score`, and empirical HLA-A\*02:01 structural priors) are **computational predictions and specificity proxies**, not measured binding affinities ($K_D$), off-target toxicity screens, or T-cell activation assays.
- **Allele & peptide-length domain:** The empirical structural priors (groove residue ranges, HLA Arg65 contacts, TCR center-of-mass gates, canonical crossing-angle range `[25°, 85°]`), default unrelated decoys (`3REW`, `7ZUC`), and STCRDab dock-atlas defaults are tuned for **HLA-A\*02:01 9-mer** pMHC complexes. For non-A\*02:01 alleles or 8-/10-/11-mer peptides:
  - Replace unrelated decoys in the manifest with allele- and length-matched self-peptides.
  - Provide allele-matched TCR–pMHC templates (`--offline-pdb-dir` / `--offline-metadata`) if STCRDab coverage is sparse.
  - Review and adjust `geometry_gates` in your custom manifest before ranking.
- **Scaffold & relaxation provenance:** Record your `--seed` values, manifest JSON, `openmm_relax_qc.json` (`germline_repacked=true` when relaxed), `contrastive_design_summary.json`, and `final_master_metrics.csv` alongside `submissions/<team-slug>.csv`.
- **MSA integrity:** Confirm Stage 3 used cached V-gene `.a3m` / `.csv` MSAs (no single-sequence non-ESM Protenix fallback).
- **Security & cloud hygiene:**
  - Never commit `RUNPOD_API_KEY`, `.env`, tokens, or machine-local home paths into manifests, docs, or logs.
  - After every RunPod wave, run `python3 scripts/runpod_ctl.py status` and confirm `"pods": []`.
- **Final validation:** Confirm `matchmakers-tcr validate submissions/<team-slug>.csv --team <team-slug> --manifest <custom_manifest.json>` exits `0` with **200** unique, ranked, TCRAFT-assembled designs.
