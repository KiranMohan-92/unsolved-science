# HLTH-20142 Verifier — Multi-Site Diabetic Retinopathy & Global Eye Health Screening

Pure Python 3.12 stdlib deterministic Tier 2 verifier for **HLTH-20142** (*Global Eye Health — Diabetic Retinopathy & Media-Opacity Screening*).

Operationalizes the **HLTH-20142-B1** anti-loophole benchmark criteria so screening models cannot game evaluation by excluding ungradable/hazy frames, leaking contralateral eyes across train/test splits, or transferring uncalibrated HIC thresholds onto LMIC primary-care cohorts.

## Benchmark Mode

> **Important:** The built-in 4-site / 400-patient / 800-eye cohort is a **public development set** (`benchmark_mode: "public_dev_set"`). Passing it proves that a submission is calibrated across sites, handles media opacity and ungradable triage end-to-end without silent exclusion, and passes anti-overfit guards — **not** proof of a clinical breakthrough. Leaderboard-grade claims require evaluation on a maintainer-held hidden holdout via `--cohort <custom.json>`.

## Cohort Composition

- **4 clinical sites × 100 patients × 2 paired eyes = 800 eyes** (seed `20142`):
  1. `SITE_HIC_CLINIC` — dilated tertiary clinic (low opacity & low ungradable rate)
  2. `SITE_LMIC_URBAN` — non-mydriatic urban hospital (moderate opacity & ungradable rate)
  3. `SITE_LMIC_RURAL_MOBILE` — smartphone primary care (high media opacity & ungradable rate)
  4. `SITE_DIABETIC_HIGH_RISK` — high-prevalence diabetes clinic
- Bilateral patient-level correlation via shared HbA1c, diabetes duration, and latent DR/opacity liability.
- Media-opacity / cataract physics: haze attenuates visible retinal lesion scores while degrading sharpness and illumination.

## Submission JSON Schema

```json
{
  "model_name": "LOSO-HazeAware-Logistic-Triage-v1",
  "split_protocol": "leave_one_site_out_patient_level",
  "predictions": [
    {
      "eye_id": "P-01-001-L",
      "p_referable": 0.1421,
      "p_ungradable": 0.0312,
      "action": "no_refer"
    }
  ]
}
```

Every eye in the cohort must appear exactly once (`ungradable_excluded == 0`), with finite probabilities in `[0.0, 1.0]` and `action` in `{"no_refer", "refer_pathology", "refer_ungradable"}`.

## Pass/Fail Gates

| Gate | Threshold |
| :--- | :--- |
| Ungradable / missing eye exclusion | `== 0` (all 800 eyes required) |
| Eye-level end-to-end sensitivity (all referable DR) | `>= 0.90` |
| Sight-threatening DR sensitivity | `>= 0.92` |
| Media-opacity / cataract subgroup sensitivity | `>= 0.88` |
| Worst-site sensitivity | `>= 0.85` |
| Patient-level end-to-end sensitivity | `>= 0.90` |
| Gradable-negative specificity | `>= 0.78` |
| Raw negative specificity (all non-DR eyes) | `>= 0.58` |
| Ungradable eyes referred (`refer_pathology` or `refer_ungradable`) | `>= 0.90` |
| Ungradable eyes explicitly triaged (`refer_ungradable`) | `>= 0.80` |
| Gradable eyes falsely marked `refer_ungradable` | `<= 0.12` |
| End-to-end AUROC & worst-site AUROC | `>= 0.88` (overall) / `>= 0.84` (worst site) |
| 10-bin ECE (overall / worst-site / media-opacity) | `<= 0.05` / `<= 0.08` / `<= 0.08` |
| Brier score & cross-site Brier ratio | `<= 0.12` & `<= 3.0` |
| Anti-overfit guard (`suspected_overfit`) | `brier >= 0.015` and `extreme_prob_correct_fraction <= 0.70` |

## CLI Usage

```bash
# Verify a submission on the built-in public dev cohort
python tools/unsolved.py verify HLTH-20142 verifiers/hlth-20142-global-eye-dr-screening/example_baseline_submission.json

# Direct verifier invocation (or with a held-out cohort)
python verifiers/hlth-20142-global-eye-dr-screening/verify.py verifiers/hlth-20142-global-eye-dr-screening/example_baseline_submission.json
python verifiers/hlth-20142-global-eye-dr-screening/verify.py my_submission.json --cohort holdout_cohort.json

# Export the public dev cohort features (zero ground-truth labels)
python verifiers/hlth-20142-global-eye-dr-screening/verify.py --dump-cohort > dev_cohort.json

# Regenerate the 4 reference pass/fail example fixtures
python verifiers/hlth-20142-global-eye-dr-screening/generate_examples.py
```
