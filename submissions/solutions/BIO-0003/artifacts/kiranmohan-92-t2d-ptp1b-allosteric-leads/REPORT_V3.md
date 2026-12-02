# Type 2 Diabetes: Allosteric PTP1B v3 Multi-Objective Pareto Optimization & 3D `1T48` Docking Report

## 1. Executive Summary
The v3 upgrade closes the v2 potency x selectivity Pareto gap (`pred_pIC50 >= 6.5` AND `pred_delta_pIC50 >= +0.50` AND `E_1T48 <= -32.0 kcal/mol`) using cached ChEMBL data (`3,983` PTP1B, `976` TCPTP, `827` paired) and RCSB PDB structures (`1T48.pdb`, `1T49.pdb`, `1L8K.pdb`):
- **QSAR (`scaffold_overlap = 0`)**: PTP1B `Ensemble_v3` `R² = 0.5171` (`RMSE = 0.8104`, `Spearman = 0.7457`); Selectivity `LightGBM_v3` `R² = 0.4075`, `Ensemble_v3` `R² = 0.3923` (`Spearman = 0.5297`).
- **Med-Chem + ADMET Filtering (ESOL & hERG)**: `470` unique MMP/R-group analogs generated; `227` passed non-phosphonate, non-diacidic, `Ro5 = 0`, `SA <= 3.6`, `PAINS = 0`, `BRENK = 0`, `ESOL_logS >= -6.0`, and `hERG_risk != HIGH`.
- **25-Conformer `1T48` Docking & `1L8K` Counter-Scoring**: `30` candidates docked with `25` ETKDGv3+MMFF94 conformers each; `30/30` achieved `0` steric clashes (`< 1.5 A`). **`2`** candidates simultaneously satisfy `pred_pIC50 >= 6.5`, `pred_delta_pIC50 >= +0.50`, and `E_1T48 <= -32.0 kcal/mol`.
- **Top Pareto Lead `DBF_COOH_Thz24_Pym_Morph`**: `pred_pIC50 = 6.5104` (`IC50 = 0.3088 uM`), `pred_delta_pIC50 = +0.6536`, `E_1T48 = -45.011 kcal/mol`, `E_1L8K = 174.521 kcal/mol`, `ESOL_logS = -5.919`, `hERG_risk = MODERATE`.

## 2. Scaffold-Split QSAR Benchmarks (`scaffold_overlap = 0`)
- **PTP1B (`n_train = 3175`, `n_test = 808`)**: `Ensemble_v3` `R² = 0.5171`, `RMSE = 0.8104`, `MAE = 0.5426`, `Pearson = 0.7223`, `Spearman = 0.7457`.
- **Selectivity `delta_pIC50` (`n_train = 655`, `n_test = 172`)**: `LightGBM_v3` `R² = 0.4075` (`RMSE = 0.2549`, `Spearman = 0.5167`); `Ensemble_v3` `R² = 0.3923` (`RMSE = 0.2581`, `Spearman = 0.5297`).
- **TCPTP (`n_train = 776`, `n_test = 200`)**: `RandomForest_v3` `R² = 0.6943` (`RMSE = 0.466`, `Spearman = 0.7627`).

## 3. Top Docked Pareto Candidates (`1T48` BB-Site & `1L8K` Counter-Scoring)
| Rank | Name | Series | `pred_pIC50` | `pred_delta_pIC50` | `E_1T48` (kcal/mol) | `E_1L8K` (kcal/mol) | `ESOL_logS` | `hERG` | `SA` | `min_dist_1T48` (A) | Pareto |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| 1 | `DBF_COOH_Thz24_Pym_Morph` | DBF_Thiazole_Selective | 6.5104 | +0.6536 | -45.011 | 174.521 | -5.919 | MODERATE | 2.636 | 2.535 | YES |
| 2 | `DBF_COOH_Thz24_Pym_OMeAzet` | DBF_Thiazole_Selective | 6.5107 | +0.6336 | -39.723 | 84.679 | -5.852 | MODERATE | 2.751 | 2.744 | YES |
| 3 | `TDZ_Naph_6F_F` | ChEMBL_MMP_NaphTDZ | 8.2004 | +0.1807 | -34.949 | 2882.98 | -2.708 | LOW | 2.955 | 2.593 | YES |
| 4 | `TDZ_Naph_6Me_F` | ChEMBL_MMP_NaphTDZ | 8.1514 | +0.1465 | -35.043 | 205.666 | -2.79 | LOW | 2.925 | 2.685 | YES |
| 5 | `SulfUrea_DiOEt_SO2Me_3Cl_4FPh` | Sulfonamide_Urea_Selective | 6.3414 | +0.9179 | -40.457 | 5828.473 | -4.894 | LOW | 2.286 | 2.554 | YES |
| 6 | `ITZ_Naph_6CF3_F` | ChEMBL_MMP_NaphITZ | 7.3615 | +0.1572 | -42.032 | 611.48 | -3.861 | LOW | 3.234 | 2.628 | YES |
| 7 | `ITZ_Naph_6OMe_F` | ChEMBL_MMP_NaphITZ | 7.2777 | +0.2142 | -39.737 | 1279.097 | -2.951 | LOW | 3.121 | 2.556 | YES |
| 8 | `DBF_CONH2_Thz24_Pym_Morph` | DBF_Thiazole_Selective | 6.2642 | +0.6598 | -45.353 | 84.449 | -5.535 | MODERATE | 2.661 | 2.602 | YES |
| 9 | `SulfUrea_DiOEt_SO2Me_4CF3Ph` | Sulfonamide_Urea_Selective | 6.3209 | +0.9407 | -33.28 | 1813.848 | -5.115 | LOW | 2.323 | 2.494 | YES |
| 10 | `DBF_COOMe_Thz24_Pym_OMeAzet` | DBF_Thiazole_Selective | 6.3521 | +0.7313 | -37.837 | 172.01 | -5.979 | MODERATE | 2.76 | 2.25 | YES |

## 4. Generated Artifacts
- `candidates_v3.smi` (top 25 Pareto-ranked SMILES)
- `top_candidates_v3.sdf` (top 10 3D docked leads with ADMET and docking tags)
- `ptp1b_1t48_top_pareto_lead.pdb` (`1T48` Chain A + docked top Pareto lead `UNL` in Chain B)
- `results_summary_v3.json` (full QSAR, ADMET, Pareto, and docking metrics)
