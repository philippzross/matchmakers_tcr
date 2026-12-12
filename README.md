# MATCHMAKERS TCR Design Challenge

Workspace and computational toolkit for the **Cancer Grand Challenges [MATCHMAKERS TCR Design Challenge](https://tcrmatchmakers.org/tcr-design-challenge/)**.

## Challenge Overview

Design paired T cell receptor **CDR3$\alpha$** and **CDR3$\beta$** sequences on permitted TCRAFT germline scaffolds (*Gaglione et al., Immunity 2026*, [doi:10.1016/j.immuni.2026.01.001](https://doi.org/10.1016/j.immuni.2026.01.001)) to specifically recognize two unseen peptide–MHC targets. Submitted TCRs are synthesized and screened experimentally for antigen-specific signaling without responding to specificity controls.

### Targets

| Epitope # | Peptide | HLA Allele | Max Designs | Guaranteed Tested |
| :---: | :--- | :--- | :---: | :---: |
| `1` | `YLSGLNYLV` | `HLA-A*02:01` | 200 | Top 100 |
| `2` | `AIDAALTFV` | `HLA-A*02:01` | 200 | Top 100 |

### Key Timeline

- **Kickoff (targets released):** Wednesday, December 2, 2026
- **Design submissions close:** Tuesday, December 22, 2026 at 10:00 AM PST
- **Experimental validation:** December 2026 – Early 2027
- **Prediction challenge:** Opens after experimental validation (3-week window)

### Hard Design & Submission Constraints

1. **Permitted germline genes (TCRAFT list only, no substitutions or polymorphisms):**
   - **45** `TRAV` genes (all ending with conserved `C`)
   - **60** `TRAJ` genes (57 starting with `F`; `TRAJ33`, `TRAJ38`, and `TRAJ55` starting with `W`)
   - **47** `TRBV` genes (all ending with conserved `C`)
   - **12** `TRBJ` genes (all starting with `F`)
   - Any `TRAV` may pair with any `TRAJ`, and any `TRBV` with any `TRBJ`.
2. **CDR3 length & anchors:**
   - Both `CDR3_alpha` and `CDR3_beta` must be **10 to 18 amino acids** inclusive.
   - Must start with the conserved `C` from the V gene and end with the conserved `F` (or `W` for `TRAJ33`, `TRAJ38`, `TRAJ55`) from the J gene.
   - Both anchor residues are included in the length count and must **not** be duplicated upon full-chain assembly.
3. **Full-chain assembly:**
   - `Alpha Sequence = TRAV[:-1] + CDR3_alpha + TRAJ[1:] + TRAC`
   - `Beta Sequence  = TRBV[:-1] + CDR3_beta  + TRBJ[1:] + TRBC`
4. **Submission format:**
   - One CSV with exact columns: `Sample_id`, `V_alpha`, `V_beta`, `CDR3_alpha`, `CDR3_beta`, `J_alpha`, `J_beta`, `Alpha Sequence`, `Beta Sequence`, `Epitope`, `Rank`
   - `Sample_id`: `<team>_<epitope_number>_<rank>` where `<team>` uses only lowercase letters, digits, and hyphens (`^[a-z0-9-]+$`).
   - `Rank`: consecutive integers `1..N` (max 200) per epitope, with `1` highest priority, no gaps or ties.
   - Accompanied by a **one-page method summary** (see `docs/method_summary_template.md`).
   - Note: cell-surface expression is part of experimental scoring—receptors that fail to fold/pair/express cannot score.

## Repository Structure

```text
matchmakers_tcr/
├── data/
│   ├── raw/                # Official competition Excel workbook (read-only archive)
│   ├── reference/          # Clean CSV/JSON reference tables & control/template peptides
│   └── external/           # Public datasets (VDJdb, IEDB, STCRDab, etc. — gitignored)
├── docs/
│   ├── method_summary_template.md
│   └── reference_peptides.md  # Targets, NUP210 WT control, and closest PDB pMHC templates
├── experiments/            # Intermediate model runs, structures, and scores (gitignored)
├── modal_apps/             # Serverless GPU workflows & smoke test on Modal
├── scripts/
│   └── extract_reference.py
├── src/matchmakers_tcr/
│   ├── reference.py        # Loader for TCRAFT genes, constant regions, and targets
│   ├── assembly.py         # Full-chain and variable-domain TCR sequence assembly
│   ├── submission.py       # Candidate-to-submission assembly and CSV formatting
│   ├── validation.py       # Strict competition rule checker + expression/developability warnings
│   ├── cli.py              # `matchmakers-tcr` CLI
│   └── pipelines/          # Design, scoring, and ranking pipelines
├── submissions/            # Final validated submission CSVs & method summaries
└── tests/                  # Unit and CLI test suite
```

## Quickstart

Install the package in editable mode (core package uses Python stdlib only):

```bash
pip install -e .
```

Or include Modal for serverless GPU compute:

```bash
pip install -e ".[modal]"
```

Inspect reference data and targets:

```bash
matchmakers-tcr info
```

Assemble a candidate CSV (`V_alpha, V_beta, CDR3_alpha, CDR3_beta, J_alpha, J_beta, Epitope, Rank`) into a competition-formatted submission CSV and validate it:

```bash
matchmakers-tcr assemble candidates.csv -o submissions/myteam.csv --team myteam
```

Validate any submission CSV against all competition constraints:

```bash
matchmakers-tcr validate submissions/myteam.csv
```

Re-extract `data/reference/` from the raw Excel workbook if needed:

```bash
python3 scripts/extract_reference.py
```

## Modal Cloud Compute

Serverless GPU apps live under `modal_apps/` and share two persistent Modal Volumes (`matchmakers-weights` at `/weights` and `matchmakers-runs` at `/runs`):

1. Configure `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` as environment variables (or run `modal setup` locally).
2. Run the lightweight `L4` GPU + Volume + TCRAFT smoke test:

```bash
modal run modal_apps/smoke_test.py
```

Run tests and linter:

```bash
pytest
ruff check src tests scripts modal_apps
```
