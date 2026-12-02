# Real-Human Diabetic Retinopathy & Media-Haze Solver v2 (GPU Fine-Tuned ResNet18)

- **Compute Device**: `Quadro T2000 with Max-Q Design`
- **DR/STDR/DME Backbone**: GPU fine-tuned `ResNet18` on Ben-Graham `384x384` + OOF Temperature Scaling.
- **Media-Haze (`MH`) Triage Backbone**: GPU fine-tuned `ResNet18` on raw un-normalized `256x256` + 16 quality biomarkers.

## 1. Datasets & Provenance
- **IDRiD Disease Grading**: `516` real fundus images (Referable DR `>=2`: `323`, STDR `>=3`: `155`, DME `>=1`: `294`; SHA-256 `8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c`).
- **RFMiD 2.0**: `857` real clinical fundus images (DR: `70`, Media Haze `MH`: `41`; SHA-256 `f979241706e334e1db1a56635c2d0c0e08ecdcc44a2b19cd7b614a133ea00f74`).

## 2. IDRiD 5-Fold Stratified CV (`n = 516`)

| Task | Model | AUROC | Sens @ 80% Spec | Spec @ 90% Sens | 10-bin ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| `referable_dr` | Quality/Handcrafted Ridge | 0.7530 | 0.5604 | 0.3575 | 0.0564 | 0.1897 |
| `referable_dr` | Fine-Tuned ResNet18 (BG-384, Uncal) | 0.9752 | 0.9628 | 0.9689 | 0.0246 | 0.0552 |
| `referable_dr` | **Fine-Tuned ResNet18 (BG-384) + Temp Scaling** | 0.9747 | 0.9628 | 0.9689 | 0.0285 | 0.0556 |
| `stdr` | Quality/Handcrafted Ridge | 0.6717 | 0.4258 | 0.2133 | 0.0417 | 0.1954 |
| `stdr` | Fine-Tuned ResNet18 (BG-384, Uncal) | 0.9260 | 0.8774 | 0.7922 | 0.0568 | 0.1045 |
| `stdr` | **Fine-Tuned ResNet18 (BG-384) + Temp Scaling** | 0.9232 | 0.8903 | 0.7950 | 0.0356 | 0.1021 |
| `dme` | Quality/Handcrafted Ridge | 0.7411 | 0.5578 | 0.3423 | 0.0451 | 0.2026 |
| `dme` | Fine-Tuned ResNet18 (BG-384, Uncal) | 0.9706 | 0.9762 | 0.9279 | 0.0245 | 0.0658 |
| `dme` | **Fine-Tuned ResNet18 (BG-384) + Temp Scaling** | 0.9700 | 0.9660 | 0.9279 | 0.0247 | 0.0661 |

## 3. RFMiD 2.0 5-Fold Stratified CV & Media-Haze Triage (`n = 857`, `HLTH-20142-B1`)
- **DR End-to-End**: AUROC `0.9995` (vs. complete-case non-MH AUROC `0.9995`), ECE `0.0070`, Brier `0.0048`.
- **Media Haze (`MH`, `n = 41`) Detector**: AUROC `0.7984`, ECE `0.0470`, Brier `0.0581`.
- **DR-only (ignores `MH`)**: DR sensitivity `0.9286`, **`MH` referred `0.0000`**, non-MH specificity `1.0000`.
- **`HLTH-20142-B1` Quality-Aware Triage**: DR sensitivity **`0.9571`**, **`MH` referred `0.8537`**, non-MH specificity `0.5777`.

## 4. External Cross-Cohort Domain Transfer & Bounded 20% Site Recalibration

| Direction | Zero-Shot AUROC | Zero-Shot ECE (80% holdout) | Temp+Shift Recal ECE (80% holdout) | Zero-Shot Brier | Temp+Shift Recal Brier |
|---|---:|---:|---:|---:|---:|
| `IDRiD_to_RFMiD2` | 0.9779 | 0.4973 | **0.0215 +/- 0.0026** | 0.3894 | **0.0220 +/- 0.0010** |
| `RFMiD2_to_IDRiD` | 0.7720 | 0.5040 | **0.0710 +/- 0.0050** | 0.4689 | **0.1866 +/- 0.0013** |
