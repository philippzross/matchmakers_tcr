UCSF ChimeraX Structural Alignment Files
========================================

All structures in `aligned_structures/` have been normalized to canonical chain IDs:
  Chain A: HLA-A*02:01 heavy chain (residues 1-275)
  Chain B: Human B2M light chain (residues 1-99; omitted by PMGen)
  Chain C: 9-mer peptide ligand (residues 1-9)

All models are pre-superposed onto the canonical HLA-A*02:01 peptide-binding groove
(Heavy chain alpha1/alpha2, residues 1-180).

How to inspect in ChimeraX:
  Open any `.cxc` script directly from this directory (File -> Open -> align_*.cxc),
  or from terminal: `chimerax align_9X7U.cxc`

Color scheme:
  Dark gray (#333333): Empirical Crystal Structure (PDB)
  Blue      (#2563eb): Protenix (v1.0.0)
  Orange    (#ea580c): ESMFold2.1
  Green     (#059669): PMGen
  Magenta   (#bf26a6): AID_WT (AIDAALTSV) in AID vs AID_WT comparisons
