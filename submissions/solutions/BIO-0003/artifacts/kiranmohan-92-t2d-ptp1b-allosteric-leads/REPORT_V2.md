# Type 2 Diabetes: Allosteric PTP1B v2 Sub-Micromolar Optimization & 3D `1T48` Docking Report

## 1. Executive Summary
This v2 upgrade ([optimize_and_dock_v2.py](file:///c:/Users/kiran/myprojects/t2d-ptp1b-allosteric/optimize_and_dock_v2.py)) extends the v1 allosteric PTP1B pipeline across three axes:
1. **Upgraded Bemis-Murcko Scaffold-Split QSAR (`scaffold_overlap = 0`)**: Using **Morgan 2048-bit + MACCS 167-bit + 46 RDKit 2D/physchem descriptors** (`2,261` total features, standardized on train only), **Ensemble_v2** (`0.45 LightGBM + 0.30 RandomForest + 0.25 Ridge`) improves PTP1B held-out scaffold-split performance from v1 `R² = 0.4283` (`RMSE = 0.8818`, `Spearman = 0.7020`) to **`R² = 0.5171`** (`RMSE = 0.8104`, `MAE = 0.5426`, `Pearson = 0.7223`, `Spearman = 0.7457`). On paired `ΔpIC50 (PTP1B − TCPTP)`, **LightGBM_v2** improves held-out scaffold-split performance from v1 `R² = 0.3835` (Ridge) to **`R² = 0.4075`** (`RMSE = 0.2549`, `Spearman = 0.5167`).
2. **MMP / R-Group Optimization & Strict Med-Chem Filtering**: Enumerated `588` unique analogs anchored on experimental `1T48`/`1T49` BB-site benzofuran/benzothiophene/biaryl-sulfonamide scaffolds and potent non-phosphonate ChEMBL actives (`pIC50 >= 6.5`), yielding **`240` novel candidates** passing `HasPhosphonate = 0`, `HasDiAcidic = 0`, `MW <= 500`, `TPSA <= 90`, `cLogP 1.5–4.5`, `SA <= 3.5`, `Ro5 = 0`, `PAINS = 0`, and `BRENK = 0`. Six of the top 10 candidates are predicted **sub-micromolar (`pIC50 >= 6.0`, `IC50 = 8.5–901 nM`)**.
3. **3D Allosteric Pocket Docking (`1T48.pdb` BB-site) & TCPTP (`1L8K.pdb`) Counter-Scoring**: Docked the top 20 candidates using RDKit `ETKDGv3` + `MMFF94` conformers aligned to native `BB3` (`[54.98, 30.96, 22.74]`) with rigid-body Powell optimization. **20/20** docked poses achieved **zero heavy-atom steric clashes (`< 1.5 Å`)** and **zero close contacts (`< 2.2 Å`)** in `1T48`. Counter-scoring against sequence-aligned `1L8K.pdb` (`273` `CA` pairs, `RMSD = 1.40 Å`) shows strong structural selectivity for `1T48` over `1L8K` (where the C-terminal α7 helix containing `Phe280` is absent/truncated).
4. **Automated Validation (`sci_check.py --json`)**: `candidates_v2.smi` (`25/25` passed), `top_candidates_v2.sdf` (`10/10` passed), and `ptp1b_1t48_top_lead.pdb` (`ok: true`, `0` errors) all exited **`0`**.

---

## 2. Structural & Dataset Provenance
- **Cached ChEMBL Datasets**: PTP1B (`CHEMBL335`, `3,983` unique SMILES), TCPTP (`CHEMBL3807`, `976` unique SMILES), Paired (`827` unique SMILES).
- **RCSB PDB Structures (`data/pdb/`)**:
  - `1T48.pdb` (PTP1B + `BB3` allosteric inhibitor): `sha256 = 9caf821c1a110e3422b9b6fca820d4472f3387e3b2c36b0b5a6ed5922de99386`
  - `1T49.pdb` (PTP1B + `892` allosteric inhibitor): `sha256 = f834c9a63c4db8be2e0bb19ff1f7fb1fccf783094545c027d889acaebdaccf12`
  - `1L8K.pdb` (Human TCPTP catalytic domain): `sha256 = 607810feb6cad05ff67b8945e3a30d22c0e653258a062549b993c9baa85c7e19`

---

## 3. Upgraded Bemis-Murcko Scaffold-Split QSAR (`scaffold_overlap = 0`)

### 3.1 PTP1B Potency (`pIC50_PTP1B`, `n_train = 3,175`, `n_test = 808`, `scaffold_overlap = 0`)
| Model | RMSE | MAE | R² | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|
| v1 Ensemble_MultiFeature (baseline) | 0.8818 | — | 0.4283 | — | 0.7020 |
| v1 Ridge_MultiFeature (baseline) | 0.8815 | — | 0.4287 | — | 0.6774 |
| **Tanimoto_kNN_baseline (2048-bit)** | 0.9162 | 0.6123 | 0.3828 | 0.6821 | 0.7188 |
| **Ridge_v2** | 0.8394 | 0.5887 | 0.4820 | 0.6979 | 0.7169 |
| **RandomForest_v2** | 0.8622 | 0.5963 | 0.4534 | 0.6817 | 0.6930 |
| **LightGBM_v2** | 0.8213 | **0.5384** | 0.5041 | 0.7141 | **0.7540** |
| **Ensemble_v2 (0.45 LGBM + 0.30 RF + 0.25 Ridge)** | **0.8104** | 0.5426 | **0.5171** | **0.7223** | 0.7457 |

*Mean test-set ensemble uncertainty SD (`pIC50_PTP1B`): `0.1879` log units.*

### 3.2 Selectivity (`ΔpIC50 = pIC50_PTP1B − pIC50_TCPTP`, `n_train = 655`, `n_test = 172`, `scaffold_overlap = 0`)
| Model | RMSE | MAE | R² | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|
| v1 Ridge_MorganFP (baseline) | 0.2524 | — | 0.3835 | — | 0.5127 |
| v1 Ensemble_MultiFeature (baseline) | 0.2715 | — | 0.2869 | — | 0.4613 |
| **Tanimoto_kNN_baseline (2048-bit)** | 0.3224 | 0.2546 | 0.0523 | 0.3925 | 0.2416 |
| **Ridge_v2** | 0.3072 | 0.2243 | 0.1394 | 0.3832 | 0.3786 |
| **RandomForest_v2** | 0.2748 | 0.2233 | 0.3112 | **0.7668** | 0.4052 |
| **LightGBM_v2** | **0.2549** | **0.1921** | **0.4075** | 0.6934 | **0.5167** |
| **Ensemble_v2** | 0.2672 | 0.2044 | 0.3490 | 0.7132 | 0.5098 |

*Mean test-set ensemble uncertainty SD (`ΔpIC50`): `0.0576` log units.*

### 3.3 TCPTP Potency (`pIC50_TCPTP`, `n_train = 776`, `n_test = 200`, `scaffold_overlap = 0`)
- **RandomForest_v2**: `RMSE = 0.4660`, `R² = 0.6943`, `Spearman = 0.7627`
- **LightGBM_v2**: `RMSE = 0.4815`, `R² = 0.6735`, `Spearman = 0.7529`
- **Ensemble_v2**: `RMSE = 0.5461`, `R² = 0.5801`, `Spearman = 0.7336` (mean uncertainty SD `0.1525`).

---

## 4. Top Docked Candidates (`1T48` BB-Site & `1L8K` Counter-Scoring)
All candidates below have `HasPhosphonate = 0`, `HasDiAcidic = 0`, `Ro5 = 0`, `PAINS = 0`, `BRENK = 0`, `SA <= 3.5`, and **zero steric clashes (`< 1.5 Å`)** in `1T48.pdb`.

| Rank | Name | Series | `pred_pIC50` (± SD) | `IC50` (µM) | `pred_ΔpIC50` (± SD) | Nearest Active Tan. | SA | `E_1T48` (kcal/mol) | `E_1L8K` (kcal/mol) | `min_dist_1T48` (Å) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `TDZ_Naph_6Cl_F` | ChEMBL_MMP_NaphTDZ | **8.0711** (±0.3643) | 0.0085 | +0.1329 (±0.0278) | 0.7551 | 2.94 | **-34.926** | +209.760 | 2.673 |
| 2 | `ImPyr_34diFBn` | ChEMBL_MMP_ImPyr | 5.2863 (±0.2891) | 5.1720 | **+0.6949** (±0.0928) | 0.4082 | 2.13 | -34.198 | +505.442 | 2.264 |
| 3 | `ImPyr_4FBn` | ChEMBL_MMP_ImPyr | 5.3226 (±0.2300) | 4.7575 | **+0.6843** (±0.0973) | 0.4667 | **1.98** | -33.129 | +506.774 | 2.413 |
| 4 | `ITZ_PhOH_tBuCH2_Cl` | ChEMBL_MMP_ITZ | 5.7688 (±0.2199) | 1.7031 | +0.2064 (±0.0816) | 0.4912 | 3.33 | -30.413 | +2006.102 | 2.485 |
| 5 | `ITZ_Naph_6F_F` | ChEMBL_MMP_NaphITZ | **7.2268** (±0.6897) | 0.0593 | +0.2313 (±0.0678) | 0.5091 | 3.21 | **-37.779** | +2158.735 | 2.648 |
| 6 | `TDZ_PhOH_tBuCH2_Cl` | ChEMBL_MMP_TDZ | **6.2125** (±0.3251) | 0.6130 | +0.1469 (±0.0514) | 0.5000 | 3.06 | -31.408 | +2694.371 | 2.546 |
| 7 | `ITZ_PhOH_tBuCH2_F` | ChEMBL_MMP_ITZ | **6.1001** (±0.3696) | 0.7942 | +0.1902 (±0.0820) | 0.6471 | 3.33 | -31.310 | +2721.507 | 2.526 |
| 8 | `ITZ_Naph_6OMe_Cl` | ChEMBL_MMP_NaphITZ | **6.0451** (±0.4731) | 0.9013 | +0.2543 (±0.1018) | 0.5167 | 3.15 | -33.575 | +3239.311 | 2.504 |
| 9 | `ITZ_Naph_6Me_Cl` | ChEMBL_MMP_NaphITZ | 5.9823 (±0.4913) | 1.0415 | +0.2023 (±0.0761) | 0.3871 | 3.22 | -31.905 | +3267.859 | 2.508 |
| 10 | `ITZ_Naph_6CF3_Cl` | ChEMBL_MMP_NaphITZ | **6.3514** (±0.3837) | 0.4452 | +0.2035 (±0.1275) | 0.3906 | 3.27 | -26.434 | +4347.287 | 2.285 |

- **Top Lead `TDZ_Naph_6Cl_F` (`O=C1CN(c2c(O)cc3ccc(Cl)cc3c2F)S(=O)(=O)N1`)**:
  - `MW = 330.7`, `cLogP = 1.52`, `TPSA = 86.7 Å²`, `SA = 2.94`, `nearest_active_tanimoto = 0.7551`.
  - Key `1T48` BB-site heavy-atom minimum distances: **`Leu192: 2.78 Å`**, **`Phe196: 2.76 Å`**, **`Glu276: 2.90 Å`**, **`Phe280: 2.91 Å`**.
  - Zero clashes (`< 1.5 Å`) and zero close contacts (`< 2.2 Å`) with `1T48` receptor (`min_dist_1T48_A = 2.673 Å`).

---

## 5. `sci_check.py` Validation Results
Validated via `sci_check.py --json` (exit code **`0`**):
- [candidates_v2.smi](file:///c:/Users/kiran/myprojects/t2d-ptp1b-allosteric/candidates_v2.smi): `ok = true`, `25 / 25` passed, `0` errors, `0` warnings.
- [top_candidates_v2.sdf](file:///c:/Users/kiran/myprojects/t2d-ptp1b-allosteric/top_candidates_v2.sdf): `ok = true`, `10 / 10` passed, `0` errors, `0` warnings.
- [ptp1b_1t48_top_lead.pdb](file:///c:/Users/kiran/myprojects/t2d-ptp1b-allosteric/ptp1b_1t48_top_lead.pdb): `ok = true`, `2` chains (`292` polymer residues + `UNL` ligand, `2,412` atoms), `0` errors (`1` pre-existing intra-receptor `< 2.2 Å` contact warning inherited from `1T48.pdb`).

---

## 6. Limitations & Next Steps
- **Rigid-Receptor Docking**: `1T48` rigid-body docking does not model induced-fit α7 helix flexibility; the large positive `E_1L8K` values reflect rigid steric incompatibility with `1L8K`'s crystal conformation rather than converged free energies.
- **QSAR Applicability Domain**: ChEMBL `ΔpIC50` training data (`827` paired compounds) is sparser than PTP1B potency (`3,983`), so candidates with `nearest_active_tanimoto < 0.5` (e.g., `ImPyr` series) carry higher extrapolation uncertainty and require experimental biochemical verification (PTP1B vs. TCPTP IC50 + Caco-2 permeability).
