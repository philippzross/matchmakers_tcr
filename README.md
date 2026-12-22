# MATCHMAKERS TCR Design Toolkit (`PRoss-TFold`)

> This repository is still under heavy construction as the competition is currently ongoing.

Computational TCR design, screening, and validation toolkit originally developed by **Phil Ross, Gemini Neon, and Gemini Helium** for the Cancer Grand Challenges **[MATCHMAKERS TCR Design Challenge](https://tcrmatchmakers.org/tcr-design-challenge/)**.

---

## Pipeline Overview: Contrastive Atlas-Guided TCR Design (v2)

The pipeline designs human paired αβ TCRs on the permitted TCRAFT germline scaffold panel (*Gaglione et al., Immunity 2026*, [doi:10.1016/j.immuni.2026.01.001](https://doi.org/10.1016/j.immuni.2026.01.001)) across four stages:

1. **Stage 1 — Germline Dock Atlas & Wild-Type Relaxation (`dock_atlas.py`, `modal_apps/tcr_scaffold_relax.py`):** Superposes solved HLA-A\*02:01–TCR crystal templates onto target, negative-control, and MHC-only pMHC structures, threads frameworks onto exact wild-type TCRAFT germlines, and optionally relaxes side chains with OpenMM on Modal.
2. **Stage 2 — Contrastive CDR3α+β Generation (`contrastive_design.py`, `modal_apps/tcr_design_gen.py`):** Samples anchor-locked paired CDR3α and CDR3β loops via joint autoregressive margin-anchored contrastive inverse folding (`LigandMPNN`, `SolubleMPNN`, or `ProteinMPNN`) with OLGA repertoire nativeness and developability filters.
3. **Stage 3 — Multi-Method Co-Folding & Specificity Hardening (`cofold_screen.py`, `msa_cache.py`, `cloud/`):** Evaluates candidates with cached-MSA `Boltz-2` (`x-ray diffraction` and `md`) and MSA-enabled `Protenix` across target, negative-control, self-decoy, and multi-conformer template complexes on local GPUs, Modal, or RunPod.
4. **Stage 4 — Consensus Ranking & Validation (`cofold_screen.py`, `scripts/run_cofold_screen.py`):** Ranks candidates by predicted interface confidence, predicted target-over-negative-control selectivity, decoy discrimination, and empirical HLA-A\*02:01 docking priors, then exports a diversified, TCRAFT-validated CSV.

---

## Quickstart

### 1. Install

Core package, reference loader, Stage 1 atlas, MSA cache, and validator use **Python 3.11+ stdlib only**:

```bash
pip install -e .
```

Optional extras for testing/linting, Modal cloud GPU apps, or local analysis:

```bash
pip install -e ".[dev,modal,analysis]"
```

Inspect the TCRAFT germline reference panel and competition targets:

```bash
matchmakers-tcr info
```

### 2. Custom Target Workflow (Any Target + Negative Control pMHC)

To design a user-chosen number of ranked, target-specific TCRs (default: `5`, configurable via `--num-designs`) against your own peptide–HLA-A\*02:01 target structure(s) and optional negative-control pMHC structure(s), initialize a manifest directly from your `.cif`/`.pdb` files:

```bash
python3 scripts/init_target_manifest.py \
  --target-id MYTARGET \
  --target-cifs path/to/target_state1.cif path/to/target_state2.cif \
  --negative-cifs path/to/wt_control.cif \
  --num-designs 5 \
  --out configs/mytarget_manifest.json
```

Then run Stages 1 → 4 and validate the resulting TCR CSV against your manifest:

```bash
matchmakers-tcr validate submissions/mytarget.csv \
  --manifest configs/mytarget_manifest.json
```

For the complete copy-pasteable guide covering Stage 1 atlas building, Modal OpenMM relaxation, Stage 2 generation, Stage 3 Boltz-2 / Protenix-MSA screening on local GPUs or RunPod, and Stage 4 multi-engine ranking, see **[docs/CUSTOM_TARGET_WORKFLOW.md](docs/CUSTOM_TARGET_WORKFLOW.md)**.

### 3. Competition Validation & Assembly CLI

Assemble a candidate CSV (`V_alpha, V_beta, CDR3_alpha, CDR3_beta, J_alpha, J_beta, Epitope, Rank`) into the MATCHMAKERS competition CSV format:

```bash
matchmakers-tcr assemble candidates.csv -o submissions/myteam.csv --team myteam
```

Validate any competition submission CSV strictly against the official MATCHMAKERS rules (omitting `--manifest` enforces the exact competition epitopes):

```bash
matchmakers-tcr validate submissions/myteam.csv --team myteam
```

---

## MATCHMAKERS Competition Context & Campaign Reports

### Competition Targets (`configs/tcr_design_manifest.json`)

| Epitope # | Target Peptide | Matched WT Control | HLA Allele | Max Designs | Guaranteed Tested |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `1` | `YLSGLNYLV` (`YLS`) | `YLSGLNNLV` (P7 Tyr → Asn) | `HLA-A*02:01` | 200 | Top 100 |
| `2` | `AIDAALTFV` (`AID`) | `AIDAALTSV` (P8 Phe → Ser) | `HLA-A*02:01` | 200 | Top 100 |

### Hard TCRAFT & Submission Rules

1. **Permitted germline genes (TCRAFT list only, no substitutions):** 45 `TRAV` (ending in `C`), 60 `TRAJ` (57 starting with `F`; `TRAJ33`, `TRAJ38`, `TRAJ55` starting with `W`), 47 `TRBV` (ending in `C`), and 12 `TRBJ` (starting with `F`).
2. **CDR3 length & anchors:** Both `CDR3_alpha` and `CDR3_beta` must be **10–18 aa** inclusive, starting with conserved `C` and ending with J-specific `F`/`W` (included in length, never duplicated on assembly).
3. **Full-chain assembly:**
   - `Alpha Sequence = TRAV[:-1] + CDR3_alpha + TRAJ[1:] + TRAC`
   - `Beta Sequence  = TRBV[:-1] + CDR3_beta  + TRBJ[1:] + TRBC`
4. **Submission format:** Exact 11 columns (`Sample_id`, `V_alpha`, `V_beta`, `CDR3_alpha`, `CDR3_beta`, `J_alpha`, `J_beta`, `Alpha Sequence`, `Beta Sequence`, `Epitope`, `Rank`), `Sample_id = <team>_<epitope_number>_<rank>`, consecutive ranks `1..200` per epitope.

### Campaign Documentation & Post-Mortem

- **Full Campaign Report & Triple-Engine Analysis:** [results/20261221-full-scale/REPORT.md](results/20261221-full-scale/REPORT.md)
- **Post-Mortem Code & Project Review (basis for v2 upgrades):** [results/20261221-full-scale/CODE_AND_PROJECT_REVIEW.md](results/20261221-full-scale/CODE_AND_PROJECT_REVIEW.md)
- **Prior pMHC Ensemble & Specificity Studies:** `results/20261212-*` through `results/20261220-tcr-smoke-v1/`

---

## Repository Structure

```text
matchmakers_tcr/
├── configs/
│   └── tcr_design_manifest.json        # Shared target conformers, decoys, gates, and defaults
├── data/
│   ├── raw/                            # Official competition Excel workbook (read-only archive)
│   ├── reference/                      # Clean TCRAFT CSV/JSON reference tables
│   └── external/                       # External datasets (gitignored)
├── docs/
│   ├── CUSTOM_TARGET_WORKFLOW.md       # End-to-end plug-and-play custom-target guide (v2)
│   ├── method_summary_template.md
│   └── reference_peptides.md
├── experiments/                        # Local intermediate runs, caches, and structures (gitignored)
├── modal_apps/
│   ├── tcr_scaffold_relax.py           # Modal L4 OpenMM 5-chain WT-threaded scaffold relaxation
│   ├── _openmm_tcr_scaffold_worker.py  # OpenMM PDBFixer + 2-stage ff14SB/GBn2 minimization worker
│   ├── tcr_design_gen.py               # Modal L4 contrastive LigandMPNN / SolubleMPNN + OLGA
│   ├── tcr_cofold_screen.py            # Modal L40S Boltz-2 / Protenix co-folding wrapper
│   └── ...                             # pMHC ensemble modeling & OpenMM utilities
├── results/                            # Committed benchmark and campaign reports
├── scripts/
│   ├── init_target_manifest.py         # Turnkey custom target + negative control manifest builder
│   ├── build_dock_atlas.py             # Stage 1 dock atlas & WT germline threading CLI
│   ├── run_contrastive_design.py       # Stage 2 provider-agnostic contrastive CDR3 design CLI
│   ├── run_cofold_screen.py            # Stage 3/4 prepare, chunked run-local, score, rank-export CLI
│   ├── runpod_ctl.py                   # Thin RunPod wave orchestration CLI (delegates to cloud/)
│   ├── runpod_batch.sh                 # Multi-GPU RunPod batch runner script
│   └── extract_reference.py            # Reference table extractor
├── src/matchmakers_tcr/
│   ├── reference.py                    # TCRAFT genes, constant regions, manifest-scoped targets
│   ├── assembly.py                     # Full-chain and variable-domain TCR assembly
│   ├── submission.py                   # Candidate-to-submission assembly and CSV formatting
│   ├── validation.py                   # Competition rule checker + developability warnings
│   ├── cli.py                          # `matchmakers-tcr` CLI (`info`, `assemble`, `validate`)
│   ├── pipelines/
│   │   ├── schemas.py                  # Shared v2 manifest & inter-stage CSV/JSON schemas
│   │   ├── dock_atlas.py               # Stage 1 STCRDab/RCSB superposition, WT threading, scoring
│   │   ├── contrastive_design.py       # Stage 2 joint autoregressive MPNN, OLGA, developability
│   │   ├── msa_cache.py                # ColabFold MMseqs2 client & gap-padded A3M/CSV MSA builder
│   │   └── cofold_screen.py            # Stage 3/4 Boltz-2/Protenix I/O, metrics, multi-engine ranker
│   └── cloud/
│       ├── runpod_api.py               # RunPod GraphQL API, SSH keys, safe pod cleanup
│       ├── ssh_transport.py            # FUSE-safe tarball sync & SSH command helpers
│       └── wave_runner.py              # Detached multi-pod wave deploy, poll, and pull engine
├── submissions/                        # Local submission CSVs & method summaries (gitignored)
└── tests/
    ├── test_tcr_design_pipeline.py     # Unit, regression & end-to-end custom-target tests
    ├── test_runpod_cloud.py            # RunPod cloud transport & wave orchestration tests
    └── ...
```

---

## Cloud Compute Hygiene

- **Modal:** Configure `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (or run `modal setup`). Verify GPU + Volume access with `modal run modal_apps/smoke_test.py`, and confirm `modal app list` shows `0` running tasks after runs.
- **RunPod:** Provide `RUNPOD_API_KEY` via environment variable or local `.env` (gitignored; never commit or print keys). Always terminate pods after waves (`--terminate` on `pull-wave` or `python3 scripts/runpod_ctl.py terminate-all`) and confirm `python3 scripts/runpod_ctl.py status` reports `"pods": []`.

---

## Testing & Linting

```bash
pytest -q
ruff check src/ scripts/ modal_apps/ tests/
bash -n scripts/runpod_batch.sh
```
