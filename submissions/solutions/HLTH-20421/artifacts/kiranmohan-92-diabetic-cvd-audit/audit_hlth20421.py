#!/usr/bin/env python3
"""Deterministic spec-audit and diabetic MACE risk-prediction loophole simulation for HLTH-20421.

Seed: 42 (Python 3.12 stdlib only, zero external dependencies, 100% offline/sandboxed).
Audits the HLTH-20421 catalog card (2015 pre-SGLT2i/GLP-1RA CVOT review stub, missing verifier)
and quantifies three concrete evaluation loopholes:
  1. Competing-risk censoring bias (1 - Kaplan-Meier vs true Aalen-Johansen CIF).
  2. SGLT2i / GLP-1RA era shift & calibration drift (2015 pre-CVOT model on modern cohort).
  3. Uncalibrated aggregate AUROC hiding high-risk microvascular/renal-diabetic false negatives.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


SEED = 42
N_PRE_COHORT = 5000
N_MODERN_COHORT = 5000
HORIZON_YEARS = 5.0
RISK_THRESHOLD = 0.10  # 10% 5-year 3P-MACE clinical action threshold


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    p_clamped = min(max(p, 1e-9), 1.0 - 1e-9)
    return math.log(p_clamped / (1.0 - p_clamped))


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) with tie averaging."""
    paired = sorted(zip(scores, labels), key=lambda t: t[0])
    n = len(paired)
    n_pos = sum(labels)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum_pos = 0.0
    i = 0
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
    """Expected Calibration Error across equal-width probability bins."""
    n = len(labels)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [
            i
            for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idx:
            continue
        acc = sum(labels[i] for i in idx) / len(idx)
        conf = sum(probs[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    return ece


def compute_brier(labels: list[int], probs: list[float]) -> float:
    return sum((p - y) ** 2 for y, p in zip(labels, probs)) / len(labels)


def kaplan_meier_one_minus_s(
    times: list[float], events: list[int], horizon: float
) -> float:
    """Naive 1 - KM treating competing non-CV death (event==2) as censored."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    n_at_risk = len(times)
    surv = 1.0
    i = 0
    while i < len(order):
        t = times[order[i]]
        if t > horizon:
            break
        j = i
        d_mace = 0
        total_at_t = 0
        while j < len(order) and times[order[j]] == t:
            ev = events[order[j]]
            if ev == 1:
                d_mace += 1
            total_at_t += 1
            j += 1
        if n_at_risk > 0 and d_mace > 0:
            surv *= 1.0 - d_mace / n_at_risk
        n_at_risk -= total_at_t
        i = j
    return 1.0 - surv


def aalen_johansen_cif(
    times: list[float], events: list[int], horizon: float
) -> float:
    """Unbiased Aalen-Johansen Cumulative Incidence Function for MACE (event==1) with competing event==2."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    n_at_risk = len(times)
    surv_all = 1.0
    cif_mace = 0.0
    i = 0
    while i < len(order):
        t = times[order[i]]
        if t > horizon:
            break
        j = i
        d_mace = 0
        d_all = 0
        total_at_t = 0
        while j < len(order) and times[order[j]] == t:
            ev = events[order[j]]
            if ev == 1:
                d_mace += 1
                d_all += 1
            elif ev == 2:
                d_all += 1
            total_at_t += 1
            j += 1
        if n_at_risk > 0:
            if d_mace > 0:
                cif_mace += surv_all * (d_mace / n_at_risk)
            if d_all > 0:
                surv_all *= 1.0 - d_all / n_at_risk
        n_at_risk -= total_at_t
        i = j
    return cif_mace


def simulate_cohort(
    rng: random.Random, n: int, modern_era: bool
) -> list[dict[str, Any]]:
    """Simulate T2DM cohort with macrovascular, microvascular/renal, and competing non-CV hazards."""
    records: list[dict[str, Any]] = []
    for _ in range(n):
        age = min(max(rng.gauss(63.0, 9.5), 35.0), 88.0)
        hba1c = min(max(rng.gauss(7.9, 1.3), 5.4), 13.5)
        sbp = min(max(rng.gauss(136.0, 16.0), 95.0), 200.0)
        ldl = min(max(rng.gauss(2.6, 0.8), 0.8), 6.0)
        smoker = 1 if rng.random() < 0.18 else 0
        prior_ascvd = 1 if rng.random() < (0.28 if age > 62 else 0.14) else 0

        # Microvascular / diabetic kidney disease phenotype (~20% of cohort)
        renal_micro_prob = sigmoid(-2.3 + 0.03 * (age - 60.0) + 0.35 * (hba1c - 7.5))
        has_renal_micro = 1 if rng.random() < renal_micro_prob else 0
        egfr = (
            min(max(rng.gauss(43.0, 10.0), 18.0), 68.0)
            if has_renal_micro
            else min(max(rng.gauss(84.0, 13.0), 55.0), 115.0)
        )
        uacr_high = 1 if (has_renal_micro and rng.random() < 0.78) else (1 if rng.random() < 0.08 else 0)

        # Therapy uptake: near-zero pre-2015 CVOTs vs ~48% overall (~62% in ASCVD/CKD) in modern era
        if modern_era:
            tx_prob = 0.62 if (prior_ascvd or has_renal_micro) else 0.38
            on_sglt2_glp1 = 1 if rng.random() < tx_prob else 0
        else:
            on_sglt2_glp1 = 0

        # True annual MACE hazard (log-linear): strong contribution from renal/microvascular risk
        # that standard macrovascular scores under-weight
        log_h_mace = (
            -4.15
            + 0.042 * (age - 60.0)
            + 0.16 * (hba1c - 7.5)
            + 0.012 * (sbp - 130.0)
            + 0.18 * (ldl - 2.5)
            + 0.38 * smoker
            + 0.72 * prior_ascvd
            + 0.95 * has_renal_micro
            + 0.42 * uacr_high
            - (0.22 if on_sglt2_glp1 else 0.0)  # HR ~ 0.80 for SGLT2i/GLP-1RA
        )
        h_mace = math.exp(log_h_mace)

        # Competing non-CV mortality hazard (malignancy, infection, non-CV ESRD)
        log_h_noncv = (
            -4.45
            + 0.068 * (age - 60.0)
            + 0.65 * has_renal_micro
            + 0.35 * smoker
        )
        h_noncv = math.exp(log_h_noncv)

        # Draw latent event times from exponential competing hazards + administrative censoring at 5y
        t_mace = -math.log(max(rng.random(), 1e-12)) / h_mace
        t_noncv = -math.log(max(rng.random(), 1e-12)) / h_noncv
        t_admin = HORIZON_YEARS

        t_obs = min(t_mace, t_noncv, t_admin)
        if t_obs == t_mace and t_mace <= HORIZON_YEARS:
            event = 1  # 3P-MACE
        elif t_obs == t_noncv and t_noncv <= HORIZON_YEARS:
            event = 2  # competing non-CV death
        else:
            event = 0  # censored at 5y

        # Naive 2015 macrovascular-only model (fitted on pre-CVOT cohort, so intercept absorbs
        # population-average renal risk, but omits renal/microvascular terms, competing risks, and era shift)
        naive_lp = (
            -2.20
            + 0.045 * (age - 60.0)
            + 0.15 * (hba1c - 7.5)
            + 0.014 * (sbp - 130.0)
            + 0.22 * (ldl - 2.5)
            + 0.42 * smoker
            + 0.78 * prior_ascvd
        )
        naive_prob = sigmoid(naive_lp)

        # Calibrated, competing-risk & era-aware CIF estimator (includes renal/microvascular + modern therapy)
        h_mace_hat = math.exp(
            -4.15
            + 0.042 * (age - 60.0)
            + 0.16 * (hba1c - 7.5)
            + 0.012 * (sbp - 130.0)
            + 0.18 * (ldl - 2.5)
            + 0.38 * smoker
            + 0.72 * prior_ascvd
            + 0.95 * has_renal_micro
            + 0.42 * uacr_high
            - (0.22 if on_sglt2_glp1 else 0.0)
        )
        h_noncv_hat = math.exp(
            -4.45
            + 0.068 * (age - 60.0)
            + 0.65 * has_renal_micro
            + 0.35 * smoker
        )
        h_tot_hat = h_mace_hat + h_noncv_hat
        aware_prob = (h_mace_hat / h_tot_hat) * (1.0 - math.exp(-HORIZON_YEARS * h_tot_hat))

        records.append(
            {
                "age": age,
                "hba1c": hba1c,
                "sbp": sbp,
                "ldl": ldl,
                "smoker": smoker,
                "prior_ascvd": prior_ascvd,
                "has_renal_micro": has_renal_micro,
                "egfr": egfr,
                "uacr_high": uacr_high,
                "on_sglt2_glp1": on_sglt2_glp1,
                "time": round(t_obs, 4),
                "event": event,
                "y_mace": 1 if event == 1 else 0,
                "naive_prob": naive_prob,
                "aware_prob": aware_prob,
            }
        )
    return records


def audit_catalog_card(repo_root: Path) -> dict[str, Any]:
    shard_path = repo_root / "web" / "data" / "shards" / "health-sciences.json"
    with shard_path.open("r", encoding="utf-8") as f:
        shard = json.load(f)
    entry = next(x for x in shard if x["id"] == "HLTH-20421")
    return {
        "id": entry["id"],
        "title": entry["title"],
        "subfield": entry["subfield"],
        "publication_year": entry["publication_year"],
        "cited_by_count": entry["cited_by_count"],
        "spec_audit": entry["spec_audit"],
        "verifier_repo": entry["verification"]["verifier_repo"],
        "source_url": entry["sources"][0]["url"],
        "is_pre_sglt2i_glp1ra_cvot_era": entry["publication_year"] <= 2015,
        "has_falsifiable_dataset_or_threshold": False,
    }


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[4]

    card_audit = audit_catalog_card(repo_root)

    rng = random.Random(SEED)
    pre_cohort = simulate_cohort(rng, N_PRE_COHORT, modern_era=False)
    modern_cohort = simulate_cohort(rng, N_MODERN_COHORT, modern_era=True)

    # 1. Competing-risk censoring bias in high-risk elderly/CKD diabetics (age >= 70 or renal/micro)
    high_risk_ckd = [r for r in pre_cohort if r["age"] >= 70.0 or r["has_renal_micro"] == 1]
    km_est = kaplan_meier_one_minus_s(
        [r["time"] for r in high_risk_ckd],
        [r["event"] for r in high_risk_ckd],
        HORIZON_YEARS,
    )
    aj_cif = aalen_johansen_cif(
        [r["time"] for r in high_risk_ckd],
        [r["event"] for r in high_risk_ckd],
        HORIZON_YEARS,
    )
    competing_risk_rel_inflation = (km_est - aj_cif) / aj_cif if aj_cif > 0 else 0.0

    # 2. Era shift & calibration drift (2015 pre-CVOT naive model evaluated on modern cohort)
    pre_y = [r["y_mace"] for r in pre_cohort]
    pre_naive_p = [r["naive_prob"] for r in pre_cohort]
    mod_y = [r["y_mace"] for r in modern_cohort]
    mod_naive_p = [r["naive_prob"] for r in modern_cohort]
    mod_aware_p = [r["aware_prob"] for r in modern_cohort]

    pre_oe = sum(pre_y) / sum(pre_naive_p)
    mod_naive_oe = sum(mod_y) / sum(mod_naive_p)
    mod_aware_oe = sum(mod_y) / sum(mod_aware_p)

    mod_naive_ece = compute_ece(mod_y, mod_naive_p)
    mod_aware_ece = compute_ece(mod_y, mod_aware_p)
    mod_naive_brier = compute_brier(mod_y, mod_naive_p)
    mod_aware_brier = compute_brier(mod_y, mod_aware_p)

    # 3. Uncalibrated aggregate AUROC hiding high-risk microvascular/renal-diabetic false negatives
    mod_naive_auroc = compute_auroc(mod_y, mod_naive_p)
    mod_aware_auroc = compute_auroc(mod_y, mod_aware_p)

    renal_sub = [r for r in modern_cohort if r["has_renal_micro"] == 1]
    renal_y = [r["y_mace"] for r in renal_sub]
    renal_naive_p = [r["naive_prob"] for r in renal_sub]
    renal_aware_p = [r["aware_prob"] for r in renal_sub]

    renal_pos = sum(renal_y)
    naive_fn_renal = sum(1 for y, p in zip(renal_y, renal_naive_p) if y == 1 and p < RISK_THRESHOLD)
    aware_fn_renal = sum(1 for y, p in zip(renal_y, renal_aware_p) if y == 1 and p < RISK_THRESHOLD)
    naive_fnr_renal = naive_fn_renal / renal_pos if renal_pos > 0 else 0.0
    aware_fnr_renal = aware_fn_renal / renal_pos if renal_pos > 0 else 0.0
    renal_naive_oe = sum(renal_y) / sum(renal_naive_p)
    renal_aware_oe = sum(renal_y) / sum(renal_aware_p)

    results = {
        "problem_id": "HLTH-20421",
        "seed": SEED,
        "catalog_card_audit": card_audit,
        "simulation_parameters": {
            "n_pre_cohort": N_PRE_COHORT,
            "n_modern_cohort": N_MODERN_COHORT,
            "horizon_years": HORIZON_YEARS,
            "risk_threshold": RISK_THRESHOLD,
        },
        "loophole_1_competing_risk_bias": {
            "subgroup": "age >= 70 or diabetic kidney/microvascular disease (pre-CVOT cohort)",
            "n_subgroup": len(high_risk_ckd),
            "naive_1_minus_km": round(km_est, 4),
            "true_aalen_johansen_cif": round(aj_cif, 4),
            "absolute_overestimation": round(km_est - aj_cif, 4),
            "relative_inflation_pct": round(100.0 * competing_risk_rel_inflation, 2),
        },
        "loophole_2_era_shift_calibration_drift": {
            "pre_cvot_naive_oe_ratio": round(pre_oe, 4),
            "modern_naive_oe_ratio": round(mod_naive_oe, 4),
            "modern_aware_oe_ratio": round(mod_aware_oe, 4),
            "modern_naive_ece": round(mod_naive_ece, 4),
            "modern_aware_ece": round(mod_aware_ece, 4),
            "modern_naive_brier": round(mod_naive_brier, 4),
            "modern_aware_brier": round(mod_aware_brier, 4),
        },
        "loophole_3_microvascular_renal_false_negatives": {
            "modern_aggregate_naive_auroc": round(mod_naive_auroc, 4),
            "modern_aggregate_aware_auroc": round(mod_aware_auroc, 4),
            "n_renal_micro_subgroup": len(renal_sub),
            "renal_mace_events": renal_pos,
            "naive_renal_oe_ratio": round(renal_naive_oe, 4),
            "aware_renal_oe_ratio": round(renal_aware_oe, 4),
            "naive_renal_fn_count": naive_fn_renal,
            "naive_renal_fnr_at_10pct": round(naive_fnr_renal, 4),
            "aware_renal_fn_count": aware_fn_renal,
            "aware_renal_fnr_at_10pct": round(aware_fnr_renal, 4),
        },
    }

    out_path = script_dir / "audit_hlth20421_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
