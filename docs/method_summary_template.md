# Method Summary — MATCHMAKERS TCR Design Challenge

- **Team / Model Name:** `<team-name>` (matches `Sample_id` prefix)
- **Targets Designed:** Epitope 1 (`YLSGLNYLV`, HLA-A*02:01) & Epitope 2 (`AIDAALTFV`, HLA-A*02:01)
- **Designs Submitted:** `<N1>` for Epitope 1; `<N2>` for Epitope 2

## 1. Overview of Design Strategy

*Concise high-level summary of the modeling paradigm (e.g., structure-based generative design, inverse folding, repertoire/retrieval-augmented generation, physics/ML scoring) and how both affinity and specificity/expression were addressed.*

## 2. Scaffold Selection (V/J Gene Choice)

*How `TRAV`, `TRAJ`, `TRBV`, and `TRBJ` genes from the TCRAFT scaffold panel were selected or paired (e.g., germline HLA-A*02:01 contact compatibility, expression/pairing priors, structural docking templates).*

## 3. CDR3$\alpha$ and CDR3$\beta$ Generation

*How CDR3 loops (length 10–18 aa, preserving conserved `C` and `F/W` anchors) were generated or optimized.*

## 4. Scoring, Filtering, Specificity, and Ranking

*Criteria used to filter out non-expressing, cross-reactive, or unstable receptors and to produce the final priority ranking (`Rank` 1–200 per target), including diversity management across the guaranteed top-100 testing window.*

## 5. Software, Models, Datasets, and Citations

*List all public databases, pretrained models, and third-party tools used, with citations:*

- TCRAFT scaffold set: Gaglione et al., *Immunity* 2026;59(2):477–493.e9. doi:10.1016/j.immuni.2026.01.001.
- *Add citations for any models/datasets used (e.g., VDJdb, STCRDab, AlphaFold3, Boltz, ProteinMPNN, ESM, etc.).*
