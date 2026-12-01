# ShanghaiT2DM v2 Clinical Alerting & Zero-Shot T1D Validation Report

## 1. Dataset, Provenance & TIR/TBR Safety (`HLTH-20620`)
- **Source**: Figshare article `20444397` (`data/data.zip` SHA-256: `5ea3d97d189edc38de69a73ab5a7b653085c5cda4691b2eabe2a474295e0d05e`).
  - `Shanghai_T2DM_Summary.xlsx` SHA-256: `5d2c8cc9ab5477910d69bf1ada30db12effb542d536706345fe3a74468a2fa16`
  - `Shanghai_T1DM_Summary.xlsx` SHA-256: `bb77b56b762397eeb32dd892d35e0a6c28939ba3aa4b11fcaa5607e26ea62d00`
- **T2D Training/CV Cohort (`Shanghai_T2DM`)**: `100` unique patients, `109` visits, `111,354` causal 15-min samples (`1,159.94` patient-days).
  - Basal-insulin T2D: `57` patients, `55,412` samples (`577.21` patient-days).
  - Non-insulin T2D: `42` patients, `53,518` samples (`557.48` patient-days).
- **T1D Zero-Shot External Cohort (`Shanghai_T1DM`)**: `12` unseen T1D patients, `16` visits, `15,561` causal 15-min samples (`162.09` patient-days; **zero T1D data used in training or calibration**).

| Cohort | Readings | Mean (mg/dL) | SD (mg/dL) | CV (%) | TBR `<54` (%) | TBR `<70` (%) | TIR `70–180` (%) | TAR `>180` (%) | TAR `>250` (%) |
|---|---|---|---|---|---|---|---|---|---|
| `Shanghai_T2DM` (`100` pts) | 111,354 | 140.00 | 50.91 | 36.36 | 0.77 | 2.34 | 78.87 | 18.79 | 3.81 |
| `Shanghai_T1DM` (`12` pts) | 15,561 | 164.74 | 72.09 | 43.76 | 2.81 | 7.63 | 53.63 | 38.74 | 13.45 |

## 2. v2 Physiological Features & Causal Dual-Speed Conformal Architecture
- **57 Causal Features** (`FULL_FEATURES_V2`):
  - **Insulin-on-Board (IOB, 4h)**: Truncated gamma survival kernel (`tau = 55 min`, `240 min` window) & instantaneous insulin activity over parsed s.c. insulin (`IU`), CSII bolus (`IU`), and CSII basal (`0.25 * IU/h` per 15-min step): `iob_bolus_4h`, `iob_total_4h`, `ins_activity_4h`.
  - **Carbohydrate-on-Board (COB, 2h)**: Truncated gamma absorption kernel (`tau = 30 min`, `120 min` window) over `Dietary intake` events and parsed meal mass (`g`/`ml`): `cob_events_2h`, `cob_grams_2h`, `iob_minus_cob`.
  - **Rolling 3h Glycemic Volatility**: `mean_3h`, `std_3h`, `cv_3h`, `min_3h`, `max_3h`, `range_3h`, `iqr_3h`.
  - **Downward Velocity / Acceleration & Boundary Margins**: `vel_down_15`, `vel_down_30`, `accel_15` (`ddg_15`), `ddg_30`, `linear_extrap_30`, `linear_extrap_60`, `dist_from_70`, `dist_from_180`.
  - **Nocturnal Circadian Interactions**: `is_nocturnal` (`22:00–06:00`), `nocturnal_x_iob`, `nocturnal_x_vel_down`, `nocturnal_x_dist70`.
- **5-Fold Patient-Disjoint CV (`GroupKFold` by `patient_id`)**:
  - 9-quantile LightGBM (`0.025`–`0.975`) + inner patient-disjoint **Conformalized Quantile Regression (CQR)**.
  - LightGBM binary risk classifier + inner patient-disjoint **Isotonic Calibration**, fused with CQR quantile margin (`0.70 * p_cal + 0.30 * q_margin`) into a **causal dual-speed (`fast` + 2-step EMA `slow`) 30-min refractory conformal event alerter**.

## 3. T2D Regression, Parkes Error Grid & Effective Time Gain (`n = 111,354`)

| Horizon | Model | RMSE | MAE | WIS | 90% Cov (%) | Parkes A (%) | Parkes A+B (%) | Effective Time Gain (min) |
|---|---|---|---|---|---|---|---|---|
| +30 min | Persistence | 17.619 | 11.983 | 6.578 | 90.66 | 92.99 | 99.85 | 0.00 |
| +30 min | Global Ridge | 13.767 | 9.726 | 5.168 | 90.52 | 96.16 | 99.93 | +12.68 |
| +30 min | **LGBM + CQR (v2)** | **13.180** | **9.250** | **4.651** | **90.47** | **96.87** | **99.93** | **+13.88** |
| +60 min | Persistence | 29.426 | 20.201 | 11.035 | 90.23 | 80.53 | 98.66 | +0.01 |
| +60 min | Global Ridge | 25.290 | 17.789 | 9.501 | 89.97 | 85.99 | 99.15 | +15.28 |
| +60 min | **LGBM + CQR (v2)** | **23.864** | **16.634** | **8.329** | **90.33** | **88.03** | **99.31** | **+18.89** |

*(v1 LGBM+CQR baseline was RMSE `13.444` / WIS `4.743` at +30 min, and RMSE `24.272` / WIS `8.483` at +60 min.)*

### T2D Subgroup Regression (LGBM + CQR v2)
| Horizon | Subgroup | n | RMSE | MAE | WIS | 90% Cov (%) | Parkes A+B (%) |
|---|---|---|---|---|---|---|---|
| +30 min | Basal-insulin (`57` pts) | 55,412 | 13.671 | 9.609 | 4.850 | 90.31 | 99.95 |
| +30 min | Non-insulin (`42` pts) | 53,518 | 12.649 | 8.879 | 4.446 | 90.68 | 99.92 |
| +60 min | Basal-insulin (`57` pts) | 55,412 | 25.100 | 17.450 | 8.797 | 90.03 | 99.47 |
| +60 min | Non-insulin (`42` pts) | 53,518 | 22.434 | 15.743 | 7.826 | 90.66 | 99.11 |

## 4. Grouped Episode Evaluation & `<= 0.50 FA/day` Clinical Target
Contiguous episodes require `>= 2` consecutive 15-min readings; alerts use a `30-min` refractory cooldown. While Persistence achieves `99.33–100.0%` by reacting *after* threshold crossing (`0.0 min` median lead time), the causal dual-speed conformal alerter provides **10.28–25.10 min mean (`15.0 min` median) predictive lead time**.

| Horizon | Event | Episodes | AUROC | Model / Subgroup (`<=0.50` Cal Target) | Grouped Sens (%) | Grouped FA/Day | Mean Lead (min) | Median Lead (min) |
|---|---|---|---|---|---|---|---|---|
| +30 min | Hypo `<70` | 363 | 0.9902 | **All (LGBM v2)** | **78.79** | **0.217** | **10.28** | **15.0** |
| +30 min | Hypo `<70` | 125 | — | Basal-insulin | 83.20 | 0.139 | 8.37 | 0.0 |
| +30 min | Hypo `<70` | 237 | — | Non-insulin | 76.79 | 0.305 | 11.37 | 15.0 |
| +30 min | Hypo `<70` | 363 | — | Persistence (reactive) | 100.00 | 0.072 | 0.95 | 0.0 |
| +30 min | Hyper `>180` | 1,785 | 0.9860 | **All (LGBM v2)** | **90.87** | **0.385** | **11.61** | **15.0** |
| +30 min | Hyper `>250` | 500 | 0.9950 | **All (LGBM v2)** | **95.60** | **0.326** | **16.88** | **15.0** |
| +60 min | Hypo `<70` | 362 | 0.9632 | **All (LGBM v2)** | **54.97** | **0.293** | **25.10** | **15.0** |
| +60 min | Hypo `<70` | 125 | — | Basal-insulin | 46.40 | 0.139 | 26.38 | 15.0 |
| +60 min | Hypo `<70` | 236 | — | Non-insulin | 59.75 | 0.459 | 24.57 | 15.0 |
| +60 min | Hyper `>180` | 1,789 | 0.9459 | **All (LGBM v2)** | **72.83** | **0.518** | **19.48** | **15.0** |
| +60 min | Hyper `>250` | 502 | 0.9724 | **All (LGBM v2)** | **79.88** | **0.259** | **21.21** | **15.0** |

### Sensitivity vs. Grouped FA/Day Pareto Frontier (Inner-Calibrated)
- **+30 min Hypo `<70`**: `(0.10 tgt -> 0.000 FA/d, 3.58%)`, `(0.25 -> 0.125, 65.56%, 8.45m)`, `(0.50 -> 0.217, 78.79%, 10.28m)`, `(1.00 -> 0.616, 94.49%, 13.60m)`, `(1.50 -> 1.312, 100.0%, 18.47m)`.
- **+30 min Hyper `>180`**: `(0.10 -> 0.079, 68.52%)`, `(0.25 -> 0.181, 81.23%)`, `(0.50 -> 0.385, 90.87%)`, `(1.00 -> 0.851, 97.76%)`, `(1.50 -> 1.178, 99.10%)`, `(2.00 -> 1.712, 99.66%)`.
- **+30 min Hyper `>250`**: `(0.10 -> 0.023, 62.20%)`, `(0.25 -> 0.174, 90.60%)`, `(0.50 -> 0.326, 95.60%)`, `(1.00 -> 0.524, 98.60%)`, `(1.50 -> 0.880, 100.0%)`.
- **+60 min Hypo `<70`**: `(0.10 -> 0.001, 3.87%)`, `(0.25 -> 0.173, 44.48%)`, `(0.50 -> 0.293, 54.97%)`, `(1.00 -> 0.716, 79.56%)`, `(1.50 -> 1.264, 94.48%)`, `(2.00 -> 1.700, 98.07%)`.

## 5. Zero-Shot External Validation on `Shanghai_T1DM` (`12` Unseen T1D Patients)
Models trained & calibrated **exclusively on T2D** were evaluated zero-shot on `15,561` T1D samples (`162.09` patient-days):

| Horizon | Model | RMSE | MAE | WIS | 90% Cov (%) | Parkes A+B (%) | Effective Time Gain (min) |
|---|---|---|---|---|---|---|---|
| +30 min | Persistence | 20.828 | 14.556 | 14.556 | 6.49 | 99.47 | +0.01 |
| +30 min | **LGBM + CQR (Zero-Shot)** | **15.571** | **11.298** | **5.703** | **86.49** | **99.80** | **+13.11** |
| +60 min | Persistence | 36.239 | 25.524 | 25.524 | 3.55 | 95.97 | +0.01 |
| +60 min | **LGBM + CQR (Zero-Shot)** | **30.408** | **22.309** | **11.296** | **82.42** | **96.39** | **+17.05** |

| Horizon | Event | T1D Episodes | Zero-Shot AUROC | Grouped Sens (%) at T2D `0.50` Thr | Grouped FA/Day | Mean Lead (min) |
|---|---|---|---|---|---|---|
| +30 min | Hypo `<70` | 152 | 0.9877 | 50.00 | 0.062 | 4.14 |
| +30 min | Hyper `>180` | 285 | 0.9901 | 92.98 | 0.271 | 9.79 |
| +30 min | Hyper `>250` | 172 | 0.9905 | 93.02 | 0.450 | 13.78 |
| +60 min | Hypo `<70` | 152 | 0.9579 | 10.53 | 0.012 | 13.12 |
| +60 min | Hyper `>180` | 286 | 0.9601 | 82.52 | 0.345 | 17.35 |
| +60 min | Hyper `>250` | 171 | 0.9629 | 76.02 | 0.271 | 17.54 |

*Note: Zero-shot AUROC remains high on T1D (`0.9579–0.9905`), while applying the fixed T2D `0.50 FA/day` probability threshold to T1D yields conservative `hypo70` FA/day (`0.012–0.062`) due to T1D's 3.3x higher hypoglycemia prevalence (`7.63%` vs. `2.34%` TBR).*

## 6. Artifacts
- [solve_t2d_v2.py](file:///c:/Users/kiran/myprojects/t2d-glycemic-solver/solve_t2d_v2.py)
- [results_summary_v2.json](file:///c:/Users/kiran/myprojects/t2d-glycemic-solver/results_summary_v2.json)
- [repro.json](file:///c:/Users/kiran/myprojects/t2d-glycemic-solver/repro.json)
- [REPORT_V2.md](file:///c:/Users/kiran/myprojects/t2d-glycemic-solver/REPORT_V2.md)
