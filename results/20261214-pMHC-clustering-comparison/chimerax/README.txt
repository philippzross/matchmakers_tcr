UCSF ChimeraX Interactive Conformer Sessions — YLS and AID (+ AID_WT)
=====================================================================

How to open:
1. Unzip this archive anywhere on your computer (keep the `.cxc` scripts next to `aligned_structures/`).
2. Open UCSF ChimeraX and run File -> Open... (or double-click):
   - `align_YLS_conformers.cxc`
   - `align_AID_and_AID_WT_conformers.cxc`
3. Use the checkboxes in ChimeraX's **Models** panel to toggle individual conformers on/off.
   Heteroatoms (O = red, N = blue) are colored automatically via `byhetero`.

Session 1: `align_YLS_conformers.cxc` (Target #1: YLSGLNYLV, 3 filtered P4-P8 conformers)
----------------------------------------------------------------------------------------
  #1  YLS_M0_43pct_B2Xray     (#0072B2 Blue)      34/80 (42.5%, 23 seeds)  Canonical P7-Tyr rotamer #1
  #2  YLS_M1_29pct_Protenix   (#D55E00 Vermilion) 23/80 (28.8%, 15 seeds)  Downward-flipped P7-Tyr (#2; 3.43 A shift)
  #3  YLS_M2_24pct_ESMFold2   (#16A34A Green)     19/80 (23.8%, 14 seeds)  Alternate P7-Tyr / P5-Leu rotamer (#3; 1.64 A shift)

Session 2: `align_AID_and_AID_WT_conformers.cxc` (Target #2: AIDAALTFV + WT AIDAALTSV)
--------------------------------------------------------------------------------------
  #1  AID_M0_33pct_ESMFold2_PheA       (#0072B2 Blue)       26/80 (32.5%, 20 seeds)  WT-like backbone (WT=0.13 A), P8-Phe ring tilt A
  #2  AID_M1_20pct_B2Xray_PheB         (#D55E00 Vermilion)  16/80 (20.0%, 13 seeds)  WT-like backbone (WT=0.25 A), P8-Phe ring tilt B (1.48 A P8 shift)
  #3  AID_M2_18pct_Protenix_MutExcl    (#16A34A Green)      14/80 (17.5%,  8 seeds)  100% MUTANT-EXCLUSIVE P6-Leu-UP / P7-Thr-DOWN (WT=1.59 A)
  #4  AID_M3_14pct_Protenix_Interm     (#A21CAF Purple)     11/80 (13.8%,  9 seeds)  Intermediate P5-Ala / P6-Leu arch (WT=0.36 A)
  #5  AID_M4_8pct_B2MD_AltP6           (#CA8A04 Gold)        6/80 ( 7.5%,  6 seeds)  Boltz-2 MD mutant-enriched P6-Leu rotamer (WT=0.78 A)
  #6  AID_WT_M0_63pct_ESMFold2_Ser     (#1E293B Dark Slate) 50/80 (62.5%, 28 seeds)  WT self-peptide primary decoy (P8-Ser H-bonded to HLA Asp77)
  #7  AID_WT_M1_33pct_B2Xray_Ser       (#64748B Cool Gray)  26/80 (32.5%, 18 seeds)  WT self-peptide secondary decoy

Note: HLA-A*02:01 Asp77 is shown as gray sticks on #1 in Session 2 so you can directly inspect
the 2.66 A P8-Ser <-> Asp77 hydrogen bond in AID_WT (#6/#7) vs the broken tether & +2.5 A
upward P8-Phe protrusion in mutant AID (#1-#5).
