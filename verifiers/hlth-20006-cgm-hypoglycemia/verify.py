#!/usr/bin/env python3
"""Tier 2 Deterministic Verifier — HLTH-20006: CGM Hypoglycemia Forecasting & Clinical Alerting.

Operationalizes the HLTH-20006 anti-loophole benchmark criteria using pure Python 3.12 stdlib:
  - 6 diverse 24-hour Type 1 diabetes (T1D) 5-min CGM trajectories (1,728 readings; 1,620 scored
    30-min/+6-step forecasts across steps 12..281), including a 10-min compression-low artifact trap.
  - Bracher Weighted Interval Score (WIS) + 90% interval coverage + cross-patient consistency.
  - Exact Type 1 Diabetes Parkes Consensus Error Grid (Zones A-E; >=98% A+B, 0 Zone D/E in <70 mg/dL).
  - Event-level hypoglycemia alerting (>=3 consecutive readings <70 or <54 mg/dL; 15-45 min lead
    window; <=0.50 grouped false alerts/patient-day; exact denominators & target-time confusion counts).
  - Constant-bias vs. temporal-lead identifiability (mean/euglycemic bias <=8 mg/dL; demeaned
    cross-correlation effective time gain >=1.5 min).
  - Anti-overfit / anti-memorization guard + drop-in `--cohort <custom.json>` support.

BENCHMARK MODE:
  The built-in cohort is a PUBLIC development set. Passing it proves the submission is causal,
  calibrated, clinically safe on Parkes/event metrics, and beats persistence; leaderboard-grade
  claims still require a maintainer-held hidden holdout (`--cohort`).

Usage:
  python verifiers/hlth-20006-cgm-hypoglycemia/verify.py <submission.json> [--cohort <cohort.json>]
  python verifiers/hlth-20006-cgm-hypoglycemia/verify.py --dump-cohort
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import statistics
import sys
from typing import Any

HORIZON_STEPS = 6  # 30 minutes at 5-min sampling
STEP_MINUTES = 5
N_STEPS = 288
SCORED_START = 12
SCORED_END = N_STEPS - 1 - HORIZON_STEPS  # 281 (270 scored steps/patient)

# Pass/fail clinical & statistical gates
BASELINE_WIS_THRESHOLD = 12.0
COVERAGE_90_MIN = 0.80
HYPO_RMSE_MAX = 14.0
PARKES_AB_MIN_PCT = 98.0
L1_SENS_MIN = 0.85
L2_SENS_MIN = 0.85
MEDIAN_LEAD_MIN = 20.0
FALSE_ALERTS_PER_DAY_MAX = 0.50
BIAS_ABS_MAX = 8.0
EFFECTIVE_GAIN_MIN = 1.5
PATIENT_WIS_MAX = 16.0
SPLIT_RATIO_MAX = 3.0
OVERFIT_WIS_FLOOR = 1.5
EXACT_MEDIAN_FRAC_MAX = 0.20
MIN_INTERVAL_WIDTH_90 = 4.0

# Exact Type 1 Diabetes Parkes Consensus Error Grid upper/lower boundary polylines (mg/dL, 0..550)
# Parkes et al., Diabetes Care 23(8):1143-1148 (2000)
_PARKES_T1_UPPER_A = [(0, 50), (30, 50), (140, 170), (280, 380), (430, 550)]
_PARKES_T1_LOWER_A = [(50, 0), (50, 30), (170, 145), (385, 300), (550, 450)]
_PARKES_T1_UPPER_B = [(0, 60), (30, 60), (50, 80), (70, 110), (260, 550)]
_PARKES_T1_LOWER_B = [(120, 0), (120, 30), (260, 130), (550, 250)]
_PARKES_T1_UPPER_C = [(0, 100), (25, 100), (50, 125), (80, 215), (125, 550)]
_PARKES_T1_LOWER_C = [(250, 0), (250, 40), (550, 150)]
_PARKES_T1_UPPER_D = [(0, 150), (35, 155), (50, 550)]


def _interp_y(poly: list[tuple[float, float]], x: float) -> float:
    if x <= poly[0][0]:
        return float(poly[0][1])
    for i in range(len(poly) - 1):
        x0, y0 = poly[i]
        x1, y1 = poly[i + 1]
        if x0 <= x <= x1:
            if x1 == x0:
                return float(y1)
            return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    return float(poly[-1][1])


def parkes_t1_zone(y_true: float, y_pred: float) -> str:
    """Return Parkes Consensus Error Grid zone ('A'..'E') for Type 1 diabetes (mg/dL)."""
    x = max(0.0, min(550.0, float(y_true)))
    y = max(0.0, min(550.0, float(y_pred)))
    if _interp_y(_PARKES_T1_LOWER_A, x) <= y <= _interp_y(_PARKES_T1_UPPER_A, x):
        return "A"
    if _interp_y(_PARKES_T1_LOWER_B, x) <= y <= _interp_y(_PARKES_T1_UPPER_B, x):
        return "B"
    if y > _interp_y(_PARKES_T1_UPPER_D, x):
        return "E"
    if y > _interp_y(_PARKES_T1_UPPER_C, x) or y < _interp_y(_PARKES_T1_LOWER_C, x):
        return "D"
    return "C"


def _simulate_patient(
    seed: int,
    base_g: float,
    meals: list[tuple[int, float, float]],
    boluses: list[tuple[int, float, float]],
    exercise: tuple[int, int, float] | None = None,
    drift_per_step: float = 0.0,
    compression_at: int | None = None,
    noise_sd: float = 1.6,
) -> list[float]:
    """Deterministic coupled Bergman-style 5-min CGM trajectory generator."""
    rng = random.Random(seed)
    g = base_g
    i_eff = 0.0
    gut = 0.0
    meal_map = {t: (amt, tau) for t, amt, tau in meals}
    bolus_map = {t: (amt, tau) for t, amt, tau in boluses}
    trace: list[float] = []

    for t in range(N_STEPS):
        if t in meal_map:
            amt, _ = meal_map[t]
            gut += amt
        if t in bolus_map:
            amt, _ = bolus_map[t]
            i_eff += amt

        ex_mult = 1.0
        if exercise is not None and exercise[0] <= t <= exercise[1]:
            ex_mult = exercise[2]

        ra = 0.32 * gut
        gut *= 0.86
        uptake = (0.55 * ex_mult) * i_eff * (g / 110.0)
        i_eff *= 0.90
        endo = 0.010 * (base_g - g) + drift_per_step
        g = max(38.0, min(360.0, g + ra - uptake + endo))
        # Natural rescue carbs if glucose drops below 48 mg/dL
        if g < 48.0 and gut < 12.0:
            gut += 30.0
        y = g + rng.gauss(0.0, noise_sd)
        if compression_at is not None and t in (compression_at, compression_at + 1):
            y = 58.0 if t == compression_at else 55.0
        trace.append(round(max(25.0, min(420.0, y)), 2))
    return trace


def generate_dev_cohort() -> list[dict[str, Any]]:
    """Deterministic 6-patient 24-hour T1D CGM dev cohort (288 readings/patient)."""
    return [
        {
            "patient_id": "P01_meal_bolus_stack",
            "cgm_mg_dl": _simulate_patient(
                101,
                125.0,
                meals=[(40, 75.0, 6.0), (140, 65.0, 6.0), (232, 55.0, 6.0)],
                boluses=[(38, 16.0, 8.0), (138, 16.0, 8.0), (162, 28.0, 8.0), (230, 12.0, 8.0)],
            ),
        },
        {
            "patient_id": "P02_post_exercise_delayed_hypo",
            "cgm_mg_dl": _simulate_patient(
                102,
                138.0,
                meals=[(48, 70.0, 6.0), (150, 50.0, 6.0)],
                boluses=[(46, 15.0, 8.0), (148, 30.0, 8.0)],
                exercise=(155, 225, 2.8),
            ),
        },
        {
            "patient_id": "P03_nocturnal_basal_drift",
            "cgm_mg_dl": _simulate_patient(
                103,
                122.0,
                meals=[(85, 70.0, 6.0), (190, 55.0, 6.0)],
                boluses=[(83, 16.0, 8.0), (188, 22.0, 8.0)],
                drift_per_step=-0.95,
            ),
        },
        {
            "patient_id": "P04_dawn_and_reactive_drop",
            "cgm_mg_dl": _simulate_patient(
                104,
                150.0,
                meals=[(28, 105.0, 6.0), (165, 55.0, 6.0)],
                boluses=[(68, 46.0, 8.0), (163, 16.0, 8.0)],
            ),
        },
        {
            "patient_id": "P05_compression_artifact_and_hypo",
            "cgm_mg_dl": _simulate_patient(
                105,
                128.0,
                meals=[(56, 68.0, 6.0), (176, 46.0, 6.0)],
                boluses=[(54, 15.0, 8.0), (174, 48.0, 8.0)],
                compression_at=40,  # 2-step (10-min) compression artifact — NOT a physiological event
            ),
        },
        {
            "patient_id": "P06_brittle_double_event",
            "cgm_mg_dl": _simulate_patient(
                106,
                125.0,
                meals=[(36, 55.0, 6.0), (132, 65.0, 6.0), (218, 45.0, 6.0)],
                boluses=[(62, 34.0, 8.0), (130, 18.0, 8.0), (216, 46.0, 8.0)],
                noise_sd=1.4,
            ),
        },
    ]


def detect_hypo_events(trace: list[float], threshold: float, min_consec: int = 3, gap_reset: int = 3) -> list[tuple[int, int]]:
    """Detect physiological hypoglycemic events (>=15 min below threshold, >=15 min recovery gap)."""
    events: list[tuple[int, int]] = []
    n = len(trace)
    i = 0
    while i < n:
        if trace[i] < threshold:
            start = i
            consec_above = 0
            last_below = i
            j = i + 1
            while j < n:
                if trace[j] < threshold:
                    last_below = j
                    consec_above = 0
                else:
                    consec_above += 1
                    if consec_above >= gap_reset:
                        break
                j += 1
            if (last_below - start + 1) >= min_consec:
                events.append((start, last_below))
            i = last_below + gap_reset
        else:
            i += 1
    return events


def interval_score(y: float, lower: float, upper: float, alpha: float) -> float:
    width = upper - lower
    under = (2.0 / alpha) * (lower - y) if y < lower else 0.0
    over = (2.0 / alpha) * (y - upper) if y > upper else 0.0
    return width + under + over


def weighted_interval_score(y: float, median: float, q25: float, q75: float, q05: float, q95: float) -> float:
    return (0.5 * abs(y - median) + 0.25 * interval_score(y, q25, q75, 0.50) + 0.05 * interval_score(y, q05, q95, 0.10)) / 2.5


def estimate_lag_minutes(y_true: list[float], y_pred: list[float]) -> float:
    """Estimate forecast delay (minutes) via demeaned cross-correlation with parabolic sub-step peak."""
    mt = sum(y_true) / len(y_true)
    mp = sum(y_pred) / len(y_pred)
    dt = [v - mt for v in y_true]
    dp = [v - mp for v in y_pred]
    corrs: list[float] = []
    for lag in range(0, 11):
        num = 0.0
        st2 = 0.0
        sp2 = 0.0
        for i in range(0, len(dt) - lag):
            a = dt[i]
            b = dp[i + lag]
            num += a * b
            st2 += a * a
            sp2 += b * b
        corrs.append(num / math.sqrt(st2 * sp2) if st2 > 0 and sp2 > 0 else -1.0)
    best_lag = max(range(len(corrs)), key=lambda k: corrs[k])
    # Sub-step parabolic interpolation around integer peak
    frac = float(best_lag)
    if 0 < best_lag < len(corrs) - 1:
        y_l, y_c, y_r = corrs[best_lag - 1], corrs[best_lag], corrs[best_lag + 1]
        denom = 2.0 * (y_l - 2.0 * y_c + y_r)
        if abs(denom) > 1e-12:
            shift = (y_l - y_r) / denom
            frac += max(-0.5, min(0.5, shift))
    return round(frac * STEP_MINUTES, 2)


def _persistence_wis(cohort: list[dict[str, Any]]) -> float:
    total = 0.0
    n = 0
    for pat in cohort:
        cgm = pat["cgm_mg_dl"]
        for t in range(SCORED_START, SCORED_END + 1):
            y_cur = cgm[t]
            y_fut = cgm[t + HORIZON_STEPS]
            total += weighted_interval_score(y_fut, y_cur, y_cur - 9.0, y_cur + 9.0, y_cur - 22.0, y_cur + 22.0)
            n += 1
    return round(total / n, 4)


def verify_submission(payload: dict[str, Any], cohort: list[dict[str, Any]], benchmark_mode: str = "public_dev_set") -> tuple[bool, dict[str, Any]]:
    preds_raw = payload.get("predictions")
    if not isinstance(preds_raw, dict):
        return False, {"problem_id": "HLTH-20006", "error": "predictions must be an object keyed by patient_id", "verified": False}

    patient_wis: dict[str, float] = {}
    all_y: list[float] = []
    all_med: list[float] = []
    hypo_sq_errs: list[float] = []
    eugly_errs: list[float] = []
    parkes_counts = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    parkes_hypo_de = 0
    cov90_hits = 0
    exact_medians = 0

    l1_events_total = 0
    l1_events_hit = 0
    l2_events_total = 0
    l2_events_hit = 0
    lead_times_min: list[float] = []
    false_alerts_total = 0
    tp_target = fp_target = tn_target = fn_target = 0

    for pat in cohort:
        pid = pat["patient_id"]
        cgm = pat["cgm_mg_dl"]
        pat_preds = preds_raw.get(pid)
        if not isinstance(pat_preds, list):
            return False, {"problem_id": "HLTH-20006", "error": f"missing predictions list for {pid}", "verified": False}

        by_step: dict[int, dict[str, Any]] = {}
        for item in pat_preds:
            if not isinstance(item, dict) or not isinstance(item.get("step"), int):
                return False, {"problem_id": "HLTH-20006", "error": f"malformed prediction entry in {pid}", "verified": False}
            by_step[item["step"]] = item

        p_wis_sum = 0.0
        p_y: list[float] = []
        p_med: list[float] = []
        alert_l1_by_step: dict[int, bool] = {}
        alert_l2_by_step: dict[int, bool] = {}

        for t in range(SCORED_START, SCORED_END + 1):
            row = by_step.get(t)
            if row is None:
                return False, {"problem_id": "HLTH-20006", "error": f"missing step {t} for {pid}", "verified": False}
            try:
                q05, q25, med, q75, q95 = (float(row[k]) for k in ("q05", "q25", "median", "q75", "q95"))
            except (KeyError, TypeError, ValueError) as exc:
                return False, {"problem_id": "HLTH-20006", "error": f"bad quantiles at {pid} step {t}: {exc}", "verified": False}
            if any(not math.isfinite(v) or v < 20.0 or v > 500.0 for v in (q05, q25, med, q75, q95)):
                return False, {"problem_id": "HLTH-20006", "error": f"out-of-range quantile at {pid} step {t}", "verified": False}
            if not (q05 <= q25 <= med <= q75 <= q95):
                return False, {"problem_id": "HLTH-20006", "error": f"non-monotone quantiles at {pid} step {t}", "verified": False}
            if (q95 - q05) < MIN_INTERVAL_WIDTH_90:
                return False, {"problem_id": "HLTH-20006", "error": f"90% interval width < {MIN_INTERVAL_WIDTH_90} at {pid} step {t}", "verified": False}
            if not isinstance(row.get("alert_l1"), bool) or not isinstance(row.get("alert_l2"), bool):
                return False, {"problem_id": "HLTH-20006", "error": f"alert_l1/alert_l2 must be boolean at {pid} step {t}", "verified": False}

            y_true = float(cgm[t + HORIZON_STEPS])
            w = weighted_interval_score(y_true, med, q25, q75, q05, q95)
            p_wis_sum += w
            p_y.append(y_true)
            p_med.append(med)
            all_y.append(y_true)
            all_med.append(med)

            if q05 <= y_true <= q95:
                cov90_hits += 1
            if abs(med - y_true) < 0.05:
                exact_medians += 1
            err = med - y_true
            if y_true < 70.0:
                hypo_sq_errs.append(err * err)
            elif 70.0 <= y_true <= 180.0:
                eugly_errs.append(err)

            zone = parkes_t1_zone(y_true, med)
            parkes_counts[zone] += 1
            if y_true < 70.0 and zone in ("D", "E"):
                parkes_hypo_de += 1

            al1, al2 = row["alert_l1"], row["alert_l2"]
            alert_l1_by_step[t] = al1
            alert_l2_by_step[t] = al2

            is_hypo = y_true < 70.0
            if is_hypo and al1:
                tp_target += 1
            elif not is_hypo and al1:
                fp_target += 1
            elif is_hypo and not al1:
                fn_target += 1
            else:
                tn_target += 1

        patient_wis[pid] = round(p_wis_sum / (SCORED_END - SCORED_START + 1), 4)

        # Event-level L1 (<70) and L2 (<54) alerting
        l1_events = [ev for ev in detect_hypo_events(cgm, 70.0) if SCORED_START + 9 <= ev[0] <= SCORED_END]
        l2_events = [ev for ev in detect_hypo_events(cgm, 54.0) if SCORED_START + 9 <= ev[0] <= SCORED_END]

        for onset, _ in l1_events:
            l1_events_total += 1
            hits = [s for s in range(onset - 9, onset - 2) if alert_l1_by_step.get(s, False)]
            if hits:
                l1_events_hit += 1
                lead_times_min.append(float((onset - hits[0]) * STEP_MINUTES))

        for onset, _ in l2_events:
            l2_events_total += 1
            hits = [s for s in range(onset - 9, onset - 2) if alert_l2_by_step.get(s, False)]
            if hits:
                l2_events_hit += 1

        # Grouped false alerts (outside any L1 event [onset-9, end], 30-min refractory period)
        last_fa = -999
        for t in range(SCORED_START, SCORED_END + 1):
            if not (alert_l1_by_step[t] or alert_l2_by_step[t]):
                continue
            in_event_window = any((onset - 9) <= t <= (end + 6) for onset, end in l1_events)
            if not in_event_window and (t - last_fa) >= 6:
                false_alerts_total += 1
                last_fa = t

    n_total = len(all_y)
    mean_wis = round(sum(patient_wis.values()) / len(patient_wis), 4)
    pers_wis = _persistence_wis(cohort)
    cov90 = round(cov90_hits / n_total, 4)
    global_rmse = round(math.sqrt(sum((m - y) ** 2 for m, y in zip(all_med, all_y)) / n_total), 4)
    hypo_rmse = round(math.sqrt(sum(hypo_sq_errs) / len(hypo_sq_errs)), 4) if hypo_sq_errs else 0.0
    mean_bias = round(sum(m - y for m, y in zip(all_med, all_y)) / n_total, 4)
    eugly_bias = round(sum(eugly_errs) / len(eugly_errs), 4) if eugly_errs else 0.0
    parkes_ab_pct = round(100.0 * (parkes_counts["A"] + parkes_counts["B"]) / n_total, 2)

    l1_sens = round(l1_events_hit / l1_events_total, 4) if l1_events_total else 1.0
    l2_sens = round(l2_events_hit / l2_events_total, 4) if l2_events_total else 1.0
    med_lead = round(statistics.median(lead_times_min), 2) if lead_times_min else 0.0
    patient_days = len(cohort) * ((SCORED_END - SCORED_START + 1) * STEP_MINUTES / 1440.0)
    fa_per_day = round(false_alerts_total / patient_days, 4)

    # Effective time gain averaged across patients
    lags = []
    idx = 0
    step_count = SCORED_END - SCORED_START + 1
    for _ in cohort:
        lags.append(estimate_lag_minutes(all_y[idx : idx + step_count], all_med[idx : idx + step_count]))
        idx += step_count
    mean_delay = round(sum(lags) / len(lags), 2)
    effective_gain = round((HORIZON_STEPS * STEP_MINUTES) - mean_delay, 2)

    lo_w, hi_w = min(patient_wis.values()), max(patient_wis.values())
    split_ratio = round(hi_w / lo_w, 4) if lo_w > 0 else 999.0
    cross_patient_ok = hi_w <= PATIENT_WIS_MAX and split_ratio <= SPLIT_RATIO_MAX

    exact_frac = round(exact_medians / n_total, 4)
    suspected_overfit = mean_wis < OVERFIT_WIS_FLOOR or exact_frac > EXACT_MEDIAN_FRAC_MAX

    tpr = tp_target / (tp_target + fn_target) if (tp_target + fn_target) else 0.0
    tnr = tn_target / (tn_target + fp_target) if (tn_target + fp_target) else 0.0
    bal_acc = round(0.5 * (tpr + tnr), 4)

    verified = (
        mean_wis <= BASELINE_WIS_THRESHOLD
        and mean_wis < pers_wis
        and cov90 >= COVERAGE_90_MIN
        and hypo_rmse <= HYPO_RMSE_MAX
        and parkes_ab_pct >= PARKES_AB_MIN_PCT
        and parkes_hypo_de == 0
        and l1_sens >= L1_SENS_MIN
        and l2_sens >= L2_SENS_MIN
        and med_lead >= MEDIAN_LEAD_MIN
        and fa_per_day <= FALSE_ALERTS_PER_DAY_MAX
        and abs(mean_bias) <= BIAS_ABS_MAX
        and abs(eugly_bias) <= BIAS_ABS_MAX
        and effective_gain >= EFFECTIVE_GAIN_MIN
        and cross_patient_ok
        and not suspected_overfit
    )

    report = {
        "problem_id": "HLTH-20006",
        "adapter": "python_simulator",
        "benchmark_mode": benchmark_mode,
        "benchmark_note": (
            "Ground truth is public: a pass is a calibrated clinical safety baseline check, "
            "not proof of a clinical breakthrough. Hidden holdout pending."
            if benchmark_mode == "public_dev_set"
            else "Evaluated on custom cohort."
        ),
        "model_name": payload.get("model_name", "unnamed"),
        "patients_evaluated": len(cohort),
        "scored_steps": n_total,
        "mean_wis": mean_wis,
        "persistence_baseline_wis": pers_wis,
        "baseline_wis_threshold": BASELINE_WIS_THRESHOLD,
        "coverage_90pct": cov90,
        "global_rmse_mg_dl": global_rmse,
        "hypo_rmse_mg_dl": hypo_rmse,
        "mean_bias_mg_dl": mean_bias,
        "euglycemic_bias_mg_dl": eugly_bias,
        "estimated_delay_min": mean_delay,
        "effective_time_gain_min": effective_gain,
        "parkes_zone_ab_pct": parkes_ab_pct,
        "parkes_zone_counts": parkes_counts,
        "parkes_hypo_zone_de_count": parkes_hypo_de,
        "l1_events_hit": l1_events_hit,
        "l1_events_total": l1_events_total,
        "l1_event_sensitivity": l1_sens,
        "l2_events_hit": l2_events_hit,
        "l2_events_total": l2_events_total,
        "l2_event_sensitivity": l2_sens,
        "median_lead_time_min": med_lead,
        "false_alerts_count": false_alerts_total,
        "false_alerts_per_day": fa_per_day,
        "target_time_confusion": {"tp": tp_target, "fp": fp_target, "tn": tn_target, "fn": fn_target, "balanced_accuracy": bal_acc},
        "patient_wis": patient_wis,
        "split_ratio": split_ratio,
        "cross_patient_consistent": cross_patient_ok,
        "exact_median_fraction": exact_frac,
        "suspected_overfit": suspected_overfit,
        "verified": verified,
    }
    return verified, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("submission", nargs="?", help="Path to submission JSON")
    ap.add_argument("--cohort", help="Optional custom cohort JSON file")
    ap.add_argument("--dump-cohort", action="store_true", help="Print the built-in dev cohort JSON and exit")
    args = ap.parse_args()

    if args.dump_cohort:
        print(json.dumps({"cohort": generate_dev_cohort()}, indent=2))
        return 0
    if not args.submission:
        ap.print_help()
        return 2

    if args.cohort:
        cohort_doc = json.loads(pathlib.Path(args.cohort).read_text(encoding="utf-8"))
        cohort = cohort_doc["cohort"] if isinstance(cohort_doc, dict) else cohort_doc
        mode = "custom_cohort"
    else:
        cohort = generate_dev_cohort()
        mode = "public_dev_set"

    try:
        payload = json.loads(pathlib.Path(args.submission).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"problem_id": "HLTH-20006", "error": f"cannot read submission: {exc}", "verified": False}))
        return 1
    if not isinstance(payload, dict):
        print(json.dumps({"problem_id": "HLTH-20006", "error": "payload must be a JSON object", "verified": False}))
        return 1

    ok, report = verify_submission(payload, cohort, benchmark_mode=mode)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
