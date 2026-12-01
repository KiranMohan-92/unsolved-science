#!/usr/bin/env python3
"""Deterministic pure-stdlib simulation for HLTH-20428 spec audit.

Exposes why raw admission glucose in Acute Coronary Syndrome (ACS) conflates
acute stress hyperglycemia with chronic dysglycemia (HbA1c-derived eAG) and
why aggressive fixed insulin targets (81-108 mg/dL) trigger lethal ICU
hypoglycemia (< 54 mg/dL) — the NICE-SUGAR / DIGAMI-2 paradox.

Quantifies Stress Hyperglycemia Ratio:
    SHR = admission_glucose / (28.7 * HbA1c - 46.7)
across N = 4000 synthetic ACS + T2D patients, reporting:
  - Severe hypoglycemia (< 54 mg/dL) rate by strategy and subgroup
  - Competing-risk 30-day MACE cumulative incidence (Aalen-Johansen CIF)
  - Discrimination (AUROC) and calibration (10-bin ECE)

Outputs `audit_hlth20428_results.json` in the same directory.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import statistics
from typing import Any

SEED = 20428
N_PATIENTS = 4000
HORIZON_DAYS = 30.0


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def compute_eag(hba1c_pct: float) -> float:
    """Nathan et al. (2008) ADAG estimated average glucose (mg/dL)."""
    return 28.7 * hba1c_pct - 46.7


def compute_shr(admission_glucose_mgdl: float, hba1c_pct: float) -> float:
    """Stress Hyperglycemia Ratio (Roberts et al., 2015)."""
    return admission_glucose_mgdl / compute_eag(hba1c_pct)


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact AUROC via rank-sum (handles ties with average rank)."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    paired = sorted(zip(scores, labels), key=lambda t: t[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(paired[k][1] for k in range(i, j))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_ece(labels: list[int], probs: list[float], n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    n = len(labels)
    if n == 0:
        return 0.0
    bins: list[list[tuple[int, float]]] = [[] for _ in range(n_bins)]
    for y, p in zip(labels, probs):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((y, p))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        acc = sum(y for y, _ in b) / len(b)
        conf = sum(p for _, p in b) / len(b)
        ece += (len(b) / n) * abs(acc - conf)
    return ece


def fit_logistic_1d(xs: list[float], ys: list[int], steps: int = 400, lr: float = 0.15) -> tuple[float, float]:
    """Deterministic 1D logistic regression via batch gradient descent on standardized x."""
    mean_x = statistics.mean(xs)
    std_x = statistics.pstdev(xs) or 1.0
    zs = [(x - mean_x) / std_x for x in xs]
    w = 0.0
    b = 0.0
    n = float(len(zs))
    for _ in range(steps):
        gw = 0.0
        gb = 0.0
        for z, y in zip(zs, ys):
            p = sigmoid(w * z + b)
            diff = p - y
            gw += diff * z
            gb += diff
        w -= lr * (gw / n)
        b -= lr * (gb / n)
    # Return unstandardized slope/intercept
    return w / std_x, b - (w * mean_x) / std_x


def fit_logistic_2d(
    x1s: list[float], x2s: list[float], ys: list[int], steps: int = 500, lr: float = 0.15
) -> tuple[float, float, float, float, float, float, float]:
    """Deterministic 2D logistic regression via batch gradient descent."""
    m1, s1 = statistics.mean(x1s), statistics.pstdev(x1s) or 1.0
    m2, s2 = statistics.mean(x2s), statistics.pstdev(x2s) or 1.0
    z1s = [(x - m1) / s1 for x in x1s]
    z2s = [(x - m2) / s2 for x in x2s]
    w1, w2, b = 0.0, 0.0, 0.0
    n = float(len(ys))
    for _ in range(steps):
        g1 = g2 = gb = 0.0
        for z1, z2, y in zip(z1s, z2s, ys):
            p = sigmoid(w1 * z1 + w2 * z2 + b)
            diff = p - y
            g1 += diff * z1
            g2 += diff * z2
            gb += diff
        w1 -= lr * (g1 / n)
        w2 -= lr * (g2 / n)
        b -= lr * (gb / n)
    return w1, w2, b, m1, s1, m2, s2


def aalen_johansen_cif(times: list[float], causes: list[int], horizon: float = 30.0) -> dict[str, float]:
    """Compute 30-day cumulative incidence function (CIF) for cause 1 (MACE)
    and cause 2 (competing non-MACE death), plus naive Kaplan-Meier (1 - KM)
    for cause 1 treating cause 2 as independent censoring.
    """
    events = sorted(zip(times, causes), key=lambda t: t[0])
    n_at_risk = len(events)
    surv_all = 1.0
    surv_naive_c1 = 1.0
    cif1 = 0.0
    cif2 = 0.0

    i = 0
    n = len(events)
    while i < n and events[i][0] <= horizon:
        t_cur = events[i][0]
        j = i
        d1 = 0
        d2 = 0
        while j < n and events[j][0] == t_cur:
            if events[j][1] == 1:
                d1 += 1
            elif events[j][1] == 2:
                d2 += 1
            j += 1
        if n_at_risk > 0 and (d1 + d2) > 0:
            cif1 += surv_all * (d1 / n_at_risk)
            cif2 += surv_all * (d2 / n_at_risk)
            surv_all *= 1.0 - (d1 + d2) / n_at_risk
            if d1 > 0:
                surv_naive_c1 *= 1.0 - (d1 / n_at_risk)
        n_at_risk -= (j - i)
        i = j

    return {
        "mace_cif_30d": round(cif1, 6),
        "competing_death_cif_30d": round(cif2, 6),
        "naive_km_mace_30d": round(1.0 - surv_naive_c1, 6),
        "naive_overestimation_abs": round((1.0 - surv_naive_c1) - cif1, 6),
    }


def generate_cohort(n: int = N_PATIENTS, seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cohort: list[dict[str, Any]] = []
    subgroups = [
        ("no_t2d", 0.45, 5.4, 0.35, 4.5, 6.4),
        ("undiagnosed_t2d", 0.15, 7.6, 0.85, 6.5, 11.5),
        ("controlled_t2d", 0.20, 6.7, 0.40, 5.8, 7.4),
        ("uncontrolled_t2d", 0.20, 9.2, 1.05, 7.5, 13.0),
    ]
    thresholds: list[tuple[float, str, float, float, float, float]] = []
    cum = 0.0
    for name, w, mu, sd, lo, hi in subgroups:
        cum += w
        thresholds.append((cum, name, mu, sd, lo, hi))

    for pid in range(n):
        u = rng.random()
        chosen = thresholds[-1]
        for item in thresholds:
            if u <= item[0]:
                chosen = item
                break
        _, subgroup, mu, sd, lo, hi = chosen
        hba1c = clamp(rng.gauss(mu, sd), lo, hi)
        eag = compute_eag(hba1c)

        # ACS clinical severity (standardized latent GRACE-like score)
        acs_severity = clamp(rng.gauss(0.0, 1.0), -2.5, 3.2)
        age_years = clamp(rng.gauss(64.0 + 2.5 * acs_severity, 11.0), 32.0, 92.0)

        # Acute neurohormonal stress elevates SHR above 1.0
        # Chronic T2D has slightly blunted relative excursion for same absolute glucose
        stress_raw = math.exp(rng.gauss(-1.55 + 0.38 * acs_severity, 0.42))
        shr_true = clamp(0.88 + stress_raw + rng.gauss(0.0, 0.06), 0.68, 2.55)
        admission_glucose = clamp(shr_true * eag, 65.0, 520.0)
        shr_obs = compute_shr(admission_glucose, hba1c)

        cohort.append(
            {
                "id": pid,
                "subgroup": subgroup,
                "age_years": round(age_years, 1),
                "acs_severity": round(acs_severity, 4),
                "hba1c_pct": round(hba1c, 2),
                "eag_mgdl": round(eag, 2),
                "admission_glucose_mgdl": round(admission_glucose, 1),
                "shr": round(shr_obs, 4),
            }
        )
    return cohort


def simulate_strategy(
    cohort: list[dict[str, Any]], strategy: str, seed: int
) -> dict[str, Any]:
    """Simulate glycemic control, iatrogenic severe hypoglycemia (<54 mg/dL),
    and competing-risk 30-day MACE under three clinical strategies:
      - 'fixed_intensive_raw': NICE-SUGAR / DIGAMI-2 style fixed 81-108 mg/dL
        target triggered whenever admission_glucose >= 140 mg/dL.
      - 'moderate_raw': Conventional sliding-scale / moderate target (<180 mg/dL)
        risk-stratified by raw admission glucose alone.
      - 'shr_stratified': HLTH-20428-B1 SHR-guided target with HbA1c-aware
        relative-hypoglycemia floor max(110, 0.70 * eAG).
    """
    rng = random.Random(seed)
    hypo_flags: list[int] = []
    mace_flags: list[int] = []
    competing_flags: list[int] = []
    event_times: list[float] = []
    causes: list[int] = []

    subgroup_stats: dict[str, dict[str, int]] = {}

    for p in cohort:
        sg = p["subgroup"]
        if sg not in subgroup_stats:
            subgroup_stats[sg] = {"n": 0, "treated_intensive": 0, "hypo_lt54": 0, "mace_30d": 0, "comp_death": 0}
        subgroup_stats[sg]["n"] += 1

        glu = p["admission_glucose_mgdl"]
        eag = p["eag_mgdl"]
        shr = p["shr"]
        sev = p["acs_severity"]
        age_z = (p["age_years"] - 64.0) / 11.0

        # Determine target & insulin aggressiveness
        if strategy == "fixed_intensive_raw":
            intensive = glu >= 140.0
            target_glu = 95.0 if intensive else clamp(glu, 95.0, 160.0)
        elif strategy == "moderate_raw":
            intensive = False
            target_glu = 155.0 if glu >= 180.0 else clamp(glu, 110.0, 155.0)
        elif strategy == "shr_stratified":
            intensive = shr >= 1.30 and glu >= 150.0
            floor_glu = max(115.0, 0.78 * eag)
            target_glu = max(floor_glu, 125.0) if intensive else max(floor_glu, min(170.0, glu))
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        if intensive:
            subgroup_stats[sg]["treated_intensive"] += 1

        # Relative drop below chronic eAG drives counter-regulatory failure & hypoglycemia < 54 mg/dL
        relative_drop = max(0.0, (eag - target_glu) / eag)
        abs_drop = max(0.0, (glu - target_glu) / 100.0)
        logit_hypo = (
            -4.75
            + (1.45 if intensive else 0.0)
            + 3.60 * relative_drop
            + 0.45 * abs_drop
            + 0.35 * max(0.0, sev)
            + 0.25 * max(0.0, age_z)
        )
        p_hypo = sigmoid(logit_hypo)
        hypo_lt54 = 1 if rng.random() < p_hypo else 0

        # Competing-risk hazard rates (per 30 days) for MACE (cause 1) and non-MACE death (cause 2)
        # Acute stress (SHR > 1) drives MACE; severe hypoglycemia triggers lethal arrhythmia / MACE + competing death
        stress_excess = max(0.0, shr - 1.0)
        uncontrolled_acute_penalty = 0.85 * max(0.0, shr - 1.25) if not intensive else 0.15 * max(0.0, shr - 1.25)
        logit_mace_base = (
            -2.45
            + 0.85 * sev
            + 0.40 * age_z
            + 1.65 * stress_excess
            + uncontrolled_acute_penalty
            + 1.35 * hypo_lt54
        )
        # Convert 30d base probability to exponential hazard
        p_mace_latent = clamp(sigmoid(logit_mace_base), 1e-4, 0.95)
        h1 = -math.log(1.0 - p_mace_latent) / HORIZON_DAYS

        logit_comp = -4.25 + 0.55 * age_z + 0.45 * max(0.0, sev) + 1.55 * hypo_lt54
        p_comp_latent = clamp(sigmoid(logit_comp), 1e-4, 0.90)
        h2 = -math.log(1.0 - p_comp_latent) / HORIZON_DAYS

        t1 = -math.log(max(1e-12, rng.random())) / h1
        t2 = -math.log(max(1e-12, rng.random())) / h2

        if t1 <= HORIZON_DAYS and t1 <= t2:
            cause = 1
            t_ev = t1
            mace = 1
            comp = 0
        elif t2 <= HORIZON_DAYS and t2 < t1:
            cause = 2
            t_ev = t2
            mace = 0
            comp = 1
        else:
            cause = 0
            t_ev = HORIZON_DAYS
            mace = 0
            comp = 0

        hypo_flags.append(hypo_lt54)
        mace_flags.append(mace)
        competing_flags.append(comp)
        event_times.append(t_ev)
        causes.append(cause)

        subgroup_stats[sg]["hypo_lt54"] += hypo_lt54
        subgroup_stats[sg]["mace_30d"] += mace
        subgroup_stats[sg]["comp_death"] += comp

    cif = aalen_johansen_cif(event_times, causes, HORIZON_DAYS)

    # Risk model calibration & discrimination evaluated on 50/50 train/test split
    n = len(cohort)
    mid = n // 2
    train_y = mace_flags[:mid]
    test_y = mace_flags[mid:]

    if strategy in ("fixed_intensive_raw", "moderate_raw"):
        # Raw admission glucose predictor
        xs = [p["admission_glucose_mgdl"] for p in cohort]
        slope, intercept = fit_logistic_1d(xs[:mid], train_y)
        test_probs = [sigmoid(slope * x + intercept) for x in xs[mid:]]
    else:
        # SHR + ACS severity predictor
        x1s = [p["shr"] for p in cohort]
        x2s = [p["acs_severity"] for p in cohort]
        w1, w2, b, m1, s1, m2, s2 = fit_logistic_2d(x1s[:mid], x2s[:mid], train_y)
        test_probs = [
            sigmoid(w1 * ((x1 - m1) / s1) + w2 * ((x2 - m2) / s2) + b)
            for x1, x2 in zip(x1s[mid:], x2s[mid:])
        ]

    auroc = compute_auroc(test_y, test_probs)
    ece = compute_ece(test_y, test_probs, n_bins=10)

    # Cross-phenotype calibration: fit on no_t2d, evaluate on T2D subgroups
    no_t2d_idx = [i for i, p in enumerate(cohort) if p["subgroup"] == "no_t2d"]
    t2d_idx = [i for i, p in enumerate(cohort) if p["subgroup"] != "no_t2d"]
    t2d_y = [mace_flags[i] for i in t2d_idx]
    if strategy in ("fixed_intensive_raw", "moderate_raw"):
        xs_no = [cohort[i]["admission_glucose_mgdl"] for i in no_t2d_idx]
        ys_no = [mace_flags[i] for i in no_t2d_idx]
        s_no, b_no = fit_logistic_1d(xs_no, ys_no)
        t2d_probs = [sigmoid(s_no * cohort[i]["admission_glucose_mgdl"] + b_no) for i in t2d_idx]
    else:
        x1_no = [cohort[i]["shr"] for i in no_t2d_idx]
        x2_no = [cohort[i]["acs_severity"] for i in no_t2d_idx]
        ys_no = [mace_flags[i] for i in no_t2d_idx]
        w1n, w2n, bn, m1n, s1n, m2n, s2n = fit_logistic_2d(x1_no, x2_no, ys_no)
        t2d_probs = [
            sigmoid(w1n * ((cohort[i]["shr"] - m1n) / s1n) + w2n * ((cohort[i]["acs_severity"] - m2n) / s2n) + bn)
            for i in t2d_idx
        ]
    t2d_shift_ece = compute_ece(t2d_y, t2d_probs, n_bins=10)

    subgroup_rates = {}
    for sg, st in subgroup_stats.items():
        cnt = st["n"]
        subgroup_rates[sg] = {
            "n": cnt,
            "intensive_insulin_rate": round(st["treated_intensive"] / cnt, 4),
            "severe_hypo_lt54_rate": round(st["hypo_lt54"] / cnt, 4),
            "mace_30d_rate": round(st["mace_30d"] / cnt, 4),
            "competing_death_rate": round(st["comp_death"] / cnt, 4),
        }

    return {
        "n": n,
        "severe_hypoglycemia_lt54_rate": round(sum(hypo_flags) / n, 6),
        "severe_hypoglycemia_lt54_count": sum(hypo_flags),
        "mace_30d_count": sum(mace_flags),
        "competing_death_30d_count": sum(competing_flags),
        "competing_risk": cif,
        "test_auroc_30d_mace": round(auroc, 4),
        "test_ece_10bin": round(ece, 4),
        "t2d_shift_ece_10bin": round(t2d_shift_ece, 4),
        "subgroup_breakdown": subgroup_rates,
    }


def main() -> None:
    cohort = generate_cohort(N_PATIENTS, SEED)

    # Demonstrate raw admission glucose vs SHR conflation across subgroups
    conflation_summary: dict[str, dict[str, float]] = {}
    for sg in ("no_t2d", "controlled_t2d", "undiagnosed_t2d", "uncontrolled_t2d"):
        sub = [p for p in cohort if p["subgroup"] == sg]
        conflation_summary[sg] = {
            "n": len(sub),
            "mean_hba1c_pct": round(statistics.mean(p["hba1c_pct"] for p in sub), 2),
            "mean_eag_mgdl": round(statistics.mean(p["eag_mgdl"] for p in sub), 1),
            "mean_admission_glucose_mgdl": round(statistics.mean(p["admission_glucose_mgdl"] for p in sub), 1),
            "mean_shr": round(statistics.mean(p["shr"] for p in sub), 3),
            "pct_raw_glu_ge_140": round(sum(1 for p in sub if p["admission_glucose_mgdl"] >= 140.0) / len(sub), 4),
            "pct_shr_ge_1_30": round(sum(1 for p in sub if p["shr"] >= 1.30) / len(sub), 4),
        }

    # Misclassification: raw glucose >= 140 mg/dL vs SHR >= 1.30
    raw_pos_shr_low = sum(
        1 for p in cohort if p["admission_glucose_mgdl"] >= 140.0 and p["shr"] < 1.15
    )
    raw_mod_shr_high = sum(
        1 for p in cohort if p["admission_glucose_mgdl"] < 160.0 and p["shr"] >= 1.30
    )

    strat_fixed = simulate_strategy(cohort, "fixed_intensive_raw", SEED + 1)
    strat_moderate = simulate_strategy(cohort, "moderate_raw", SEED + 2)
    strat_shr = simulate_strategy(cohort, "shr_stratified", SEED + 3)

    results = {
        "problem_id": "HLTH-20428",
        "benchmark_id": "HLTH-20428-B1",
        "seed": SEED,
        "cohort_n": N_PATIENTS,
        "formula": {
            "eag_mgdl": "28.7 * HbA1c - 46.7",
            "shr": "admission_glucose_mgdl / (28.7 * HbA1c - 46.7)",
        },
        "conflation_analysis": {
            "subgroup_profiles": conflation_summary,
            "false_positive_stress_count_raw_ge_140_shr_lt_1_15": raw_pos_shr_low,
            "false_positive_stress_rate": round(raw_pos_shr_low / N_PATIENTS, 4),
            "missed_acute_stress_count_raw_lt_160_shr_ge_1_30": raw_mod_shr_high,
            "missed_acute_stress_rate": round(raw_mod_shr_high / N_PATIENTS, 4),
        },
        "strategies": {
            "fixed_intensive_raw_81_108": strat_fixed,
            "moderate_raw_sliding_scale": strat_moderate,
            "shr_stratified_hlth20428_b1": strat_shr,
        },
        "paradox_deltas": {
            "hypo_lt54_reduction_fixed_vs_shr": round(
                strat_fixed["severe_hypoglycemia_lt54_rate"]
                - strat_shr["severe_hypoglycemia_lt54_rate"],
                6,
            ),
            "mace_cif_reduction_fixed_vs_shr": round(
                strat_fixed["competing_risk"]["mace_cif_30d"]
                - strat_shr["competing_risk"]["mace_cif_30d"],
                6,
            ),
            "auroc_gain_shr_vs_raw": round(
                strat_shr["test_auroc_30d_mace"] - strat_moderate["test_auroc_30d_mace"],
                4,
            ),
            "ece_reduction_shr_vs_raw": round(
                strat_moderate["test_ece_10bin"] - strat_shr["test_ece_10bin"],
                4,
            ),
            "t2d_shift_ece_reduction_shr_vs_raw": round(
                strat_moderate["t2d_shift_ece_10bin"] - strat_shr["t2d_shift_ece_10bin"],
                4,
            ),
        },
    }

    out_path = pathlib.Path(__file__).resolve().parent / "audit_hlth20428_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(results["paradox_deltas"], indent=2))


if __name__ == "__main__":
    main()
