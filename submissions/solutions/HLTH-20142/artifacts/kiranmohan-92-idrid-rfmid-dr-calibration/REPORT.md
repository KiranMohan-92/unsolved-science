# Real-Human Diabetic Retinopathy Cross-Cohort Solver (IDRiD + RFMiD 2.0)

## 1. Datasets & Provenance
- **IDRiD Disease Grading**: `516` real Indian fundus images (Referable DR `>=2`: `323`, STDR `>=3`: `155`, DME `>=1`: `294`; SHA-256 `8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c`).
- **RFMiD 2.0**: `857` real clinical fundus images (DR: `70`, Media Haze `MH`: `41`; SHA-256 `f979241706e334e1db1a56635c2d0c0e08ecdcc44a2b19cd7b614a133ea00f74`).

## 2. IDRiD 5-Fold Stratified CV (`n = 516`)

| Task | Model | AUROC | Sens @ 80% Spec | Spec @ 90% Sens | 10-bin ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| `referable_dr` | Quality/Handcrafted Ridge | 0.7530 | 0.5604 | 0.3575 | 0.0564 | 0.1897 |
| `referable_dr` | Deep Uncalibrated (ResNet18+MNv3) | 0.9447 | 0.9226 | 0.8705 | 0.0653 | 0.0909 |
| `referable_dr` | **Deep+Quality Fusion + OOF Platt** | 0.9431 | 0.9164 | 0.8808 | 0.0381 | 0.0893 |
| `stdr` | Quality/Handcrafted Ridge | 0.6874 | 0.4581 | 0.2548 | 0.0428 | 0.1915 |
| `stdr` | Deep Uncalibrated (ResNet18+MNv3) | 0.9056 | 0.8516 | 0.7507 | 0.0816 | 0.1227 |
| `stdr` | **Deep+Quality Fusion + OOF Platt** | 0.9085 | 0.8774 | 0.7618 | 0.0287 | 0.1125 |
| `dme` | Quality/Handcrafted Ridge | 0.7454 | 0.5850 | 0.3153 | 0.0414 | 0.2018 |
| `dme` | Deep Uncalibrated (ResNet18+MNv3) | 0.9514 | 0.9422 | 0.8739 | 0.0534 | 0.0894 |
| `dme` | **Deep+Quality Fusion + OOF Platt** | 0.9495 | 0.9320 | 0.8784 | 0.0217 | 0.0859 |

## 3. RFMiD 2.0 5-Fold Stratified CV & Media-Haze Triage (`n = 860`, `HLTH-20142-B1`)
- **DR End-to-End**: AUROC `0.9936` (vs. complete-case non-MH AUROC `0.9935`), ECE `0.0044`, Brier `0.0064`.
- **Media Haze (`MH`, `n = 41`) Detector**: AUROC `0.8355`, ECE `0.0092`, Brier `0.0413`.
- **DR-only (ignores `MH`)**: DR sensitivity `0.9857`, **`MH` referred `0.0000`**, non-MH specificity `0.9853`.
- **`HLTH-20142-B1` Quality-Aware Triage**: DR sensitivity **`0.9857`**, **`MH` referred `0.3415`**, non-MH specificity `0.9249`.

## 4. External Cross-Cohort Domain Transfer & Bounded 20% Site Recalibration

| Direction | Zero-Shot AUROC | Zero-Shot ECE (80% holdout) | Recalibrated ECE (80% holdout) | Zero-Shot Brier | Recalibrated Brier |
|---|---:|---:|---:|---:|---:|
| `IDRiD_to_RFMiD2` | 0.9613 | 0.2171 | **0.0259 ± 0.0088** | 0.1294 | **0.0439 ± 0.0025** |
| `RFMiD2_to_IDRiD` | 0.8617 | 0.4902 | **0.0722 ± 0.0148** | 0.4564 | **0.1427 ± 0.0025** |
