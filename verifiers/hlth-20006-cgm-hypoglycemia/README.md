# HLTH-20006 Verifier — CGM Hypoglycemia Forecasting & Clinical Alerting

Pure Python 3.12 stdlib deterministic Tier 2 verifier for **HLTH-20006** (*Predicting and preventing severe hypoglycemia in Type 1 diabetes*).

Operationalizes the community anti-loophole specifications (`jakeybakeypants` `HLTH-20006-B1` and `davegoldblatt` constant-bias vs. temporal-lead identifiability) so submissions cannot pass via global-RMSE smoothing, constant downward bias, or uncalibrated post-hoc alerting.

## Benchmark Mode

> **Important:** The built-in 6-patient cohort is a **public development set** (`benchmark_mode: "public_dev_set"`). Passing it proves that a submission is strictly calibrated, clinically safe on Parkes Zone A+B and event-level alerting, genuinely beats persistence, and passes anti-overfit checks — **not** proof of a clinical breakthrough. Leaderboard-grade claims require evaluation on a maintainer-held hidden holdout via `--cohort <custom.json>`.

## Cohort Composition

- **6 deterministic 24-hour T1D trajectories** (288 readings/patient at 5-minute intervals = 1,728 readings; **1,620 scored +30 min / +6-step forecasts** across steps `12..281`):
  1. `P01_meal_bolus_stack` — stacked meal/bolus postprandial drop
  2. `P02_post_exercise_delayed_hypo` — delayed post-exercise hypoglycemia
  3. `P03_nocturnal_basal_drift` — slow nocturnal basal drift
  4. `P04_dawn_and_reactive_drop` — dawn rise followed by reactive bolus drop
  5. `P05_compression_artifact_and_hypo` — 10-minute (2-step) compression-low artifact trap at `t=40..41` (excluded by `>= 15 min` physiological event rule) plus genuine late hypoglycemia
  6. `P06_brittle_double_event` — two distinct physiological hypoglycemic episodes

## Submission JSON Schema

```json
{
  "model_name": "My-Causal-CGM-Forecaster",
  "predictions": {
    "P01_meal_bolus_stack": [
      {
        "step": 12,
        "q05": 108.4,
        "q25": 115.1,
        "median": 120.2,
        "q75": 125.3,
        "q95": 132.0,
        "alert_l1": false,
        "alert_l2": false
      }
    ]
  }
}
```

Every scored step `12..281` for every patient must provide finite, monotone quantiles (`20 <= q05 <= q25 <= median <= q75 <= q95 <= 500`), 90% interval width `q95 - q05 >= 4.0`, and boolean `alert_l1` / `alert_l2` flags.

## Pass/Fail Gates

| Gate | Threshold |
| :--- | :--- |
| Mean Bracher WIS (`K=2`: 50% & 90% intervals) | `<= 12.0` AND strictly `< persistence_baseline_wis` |
| 90% interval empirical coverage | `>= 0.80` |
| Hypoglycemia (`< 70 mg/dL`) RMSE | `<= 14.0 mg/dL` |
| Type 1 Diabetes Parkes Consensus Error Grid Zone A+B | `>= 98.0%` |
| Parkes Zone D/E count when true glucose `< 70 mg/dL` | `== 0` |
| Level 1 (`< 70 mg/dL`, `>= 15 min`) event sensitivity (15–45 min lead) | `>= 0.85` |
| Level 2 (`< 54 mg/dL`, `>= 15 min`) strict event sensitivity (`alert_l2` only) | `>= 0.85` |
| Median lead time across hit Level 1 events | `>= 20.0 min` |
| Grouped false alerts (outside `[onset-9, end+6]`, 30-min refractory) | `<= 0.50 / patient-day` |
| Mean bias & euglycemic (`70..180 mg/dL`) bias | `abs(bias) <= 8.0 mg/dL` |
| Demeaned cross-correlation effective time gain | `>= 1.5 min` |
| Cross-patient consistency | max patient WIS `<= 16.0` and max/min ratio `<= 3.0` |
| Anti-overfit guard (`suspected_overfit`) | `mean_wis >= 1.5` and `exact_median_fraction <= 0.20` |

## CLI Usage

```bash
# Verify a submission on the built-in public dev cohort
python tools/unsolved.py verify HLTH-20006 verifiers/hlth-20006-cgm-hypoglycemia/example_baseline_submission.json

# Direct verifier invocation (or with a held-out cohort)
python verifiers/hlth-20006-cgm-hypoglycemia/verify.py verifiers/hlth-20006-cgm-hypoglycemia/example_baseline_submission.json
python verifiers/hlth-20006-cgm-hypoglycemia/verify.py my_submission.json --cohort holdout_cohort.json

# Export the public dev cohort traces
python verifiers/hlth-20006-cgm-hypoglycemia/verify.py --dump-cohort > dev_cohort.json

# Regenerate the 4 reference pass/fail example fixtures
python verifiers/hlth-20006-cgm-hypoglycemia/generate_examples.py
```
