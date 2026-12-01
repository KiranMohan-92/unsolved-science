#!/usr/bin/env python3
"""Deterministic specification-audit simulation for HLTH-20691.

Exposes three structural identification failures in naive observational/survey
studies of whether long-term safety concerns (GI, thyroid, lean-mass, and
linear-growth fears) reduce GLP-1 / incretin weight-loss medication initiation
in adolescents and young adults (ages 12-25):

1. Confounding by indication: higher baseline BMI/cardiometabolic severity (S)
   increases both clinical prescribing propensity and exposure to intensive
   risk-benefit counseling / safety scrutiny.
2. Omitted insurance / prior-authorization (PA) cost barriers (B): lower
   healthcare/insurance access (A) drives both PA denial/out-of-pocket cost
   barriers and heightened safety skepticism/medical mistrust, causing naive
   regressions of uptake on safety worry (W) to misattribute structural PA
   denials to patient safety refusal.
3. Cross-sectional survey selection (collider) bias: restricting analysis to
   clinic-survey respondents (R = 1), which is jointly influenced by clinical
   severity (S) and treatment-seeking/initiation (Y), induces spurious
   associations even conditional on covariates.

Formalizes HLTH-20691-B1: a longitudinal target-trial + discrete-choice
decomposition anchored to an EHR-to-pharmacy-claims denominator (separating
prescription-offer acceptance from primary-nonadherence/PA abandonment).

Pure Python 3.12 standard library; deterministic seed.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import statistics
from typing import Any


SEED = 20261201
N_POP = 20000
TRUE_BETA_W = -1.35  # True structural log-odds effect of standardized safety worry W on initiation


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def solve_linear_system(mat: list[list[float]], vec: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    k = len(vec)
    a = [row[:] + [vec[i]] for i, row in enumerate(mat)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        diag = a[col][col]
        if abs(diag) < 1e-12:
            raise ValueError("Singular matrix in linear solver")
        for j in range(col, k + 1):
            a[col][j] /= diag
        for r in range(k):
            if r == col:
                continue
            factor = a[r][col]
            if factor != 0.0:
                for j in range(col, k + 1):
                    a[r][j] -= factor * a[col][j]
    return [a[i][k] for i in range(k)]


def fit_ols(x_rows: list[list[float]], y_vals: list[float]) -> list[float]:
    """Fit ordinary least squares beta = (X^T X)^-1 X^T y."""
    k = len(x_rows[0])
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for x, y in zip(x_rows, y_vals):
        for i in range(k):
            xi = x[i]
            xty[i] += xi * y
            for j in range(i, k):
                xtx[i][j] += xi * x[j]
    for i in range(k):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
    return solve_linear_system(xtx, xty)


def fit_logistic(
    x_rows: list[list[float]],
    y_vals: list[float],
    max_iter: int = 35,
    tol: float = 1e-7,
) -> list[float]:
    """Fit logistic regression via Newton-Raphson / IRLS."""
    k = len(x_rows[0])
    beta = [0.0] * k
    ridge = 1e-6
    for _ in range(max_iter):
        grad = [0.0] * k
        hess = [[0.0] * k for _ in range(k)]
        for x, y in zip(x_rows, y_vals):
            eta = sum(bi * xi for bi, xi in zip(beta, x))
            p = sigmoid(eta)
            w = max(p * (1.0 - p), 1e-9)
            diff = y - p
            for i in range(k):
                xi = x[i]
                grad[i] += xi * diff
                for j in range(i, k):
                    hess[i][j] += w * xi * x[j]
        for i in range(k):
            hess[i][i] += ridge
            for j in range(i):
                hess[i][j] = hess[j][i]
        step = solve_linear_system(hess, grad)
        for i in range(k):
            beta[i] += step[i]
        if max(abs(s) for s in step) < tol:
            break
    return beta


def average_marginal_effect_logistic(
    beta: list[float], x_rows: list[list[float]], col_idx: int
) -> float:
    """Average marginal effect dP(Y=1)/dX_col across sample."""
    b_col = beta[col_idx]
    total = 0.0
    for x in x_rows:
        eta = sum(bi * xi for bi, xi in zip(beta, x))
        p = sigmoid(eta)
        total += p * (1.0 - p) * b_col
    return total / len(x_rows)


def simulate_cohort(seed: int = SEED, n: int = N_POP) -> dict[str, Any]:
    rng = random.Random(seed)
    records: list[dict[str, float | int]] = []

    for _ in range(n):
        is_adolescent = 1 if rng.random() < 0.45 else 0  # 12-17 vs 18-25
        severity_s = rng.gauss(0.0, 1.0)  # BMI z-score & cardiometabolic risk
        access_a = rng.gauss(0.0, 1.0)  # Insurance generosity & care navigation

        # Prior-authorization / out-of-pocket cost barrier B in {0, 1}
        pa_logit = 0.35 - 1.55 * access_a - 0.55 * severity_s + 0.25 * is_adolescent
        pa_barrier_b = 1 if rng.random() < sigmoid(pa_logit) else 0

        # Domain-specific long-term safety concerns (raw latent components)
        u_safety = rng.gauss(0.0, 1.0)
        gi_fear = 0.35 * u_safety + 0.15 * severity_s + rng.gauss(0.0, 0.4)
        thyroid_fear = 0.45 * u_safety - 0.20 * access_a + rng.gauss(0.0, 0.4)
        lean_mass_fear = 0.40 * u_safety + 0.20 * is_adolescent + rng.gauss(0.0, 0.4)
        growth_fear = (0.55 * u_safety + 0.65 * is_adolescent) if is_adolescent else 0.10 * u_safety
        raw_w = (
            0.30 * gi_fear
            + 0.25 * thyroid_fear
            + 0.25 * lean_mass_fear
            + 0.20 * growth_fear
            - 0.42 * access_a
            + 0.48 * severity_s
        )
        records.append(
            {
                "is_adolescent": is_adolescent,
                "severity_s": severity_s,
                "access_a": access_a,
                "pa_barrier_b": pa_barrier_b,
                "raw_w": raw_w,
                "gi_fear": gi_fear,
                "thyroid_fear": thyroid_fear,
                "lean_mass_fear": lean_mass_fear,
                "growth_fear": growth_fear,
            }
        )

    # Standardize safety worry W to mean 0, std 1
    w_mean = statistics.mean(r["raw_w"] for r in records)
    w_std = statistics.stdev(r["raw_w"] for r in records)
    for r in records:
        w = (float(r["raw_w"]) - w_mean) / w_std
        r["worry_w"] = w

        s = float(r["severity_s"])
        b = int(r["pa_barrier_b"])
        adol = int(r["is_adolescent"])

        # Stage 1: Clinician offers & patient accepts e-prescription (patient safety refusal acts here)
        # Higher severity S increases prescribing; higher safety worry W decreases acceptance.
        rx_logit = -0.15 + 1.15 * s + TRUE_BETA_W * w - 0.30 * adol
        rx_written = 1 if rng.random() < sigmoid(rx_logit) else 0

        # Stage 2: Pharmacy fill given e-prescription (PA / cost barrier B blocks initiation)
        # Mild residual safety abandonment at pharmacy counter (-0.15 * w) plus dominant PA block (-2.35 * b)
        if rx_written == 1:
            fill_logit = 1.45 - 2.35 * b - 0.15 * w
            initiated_y = 1 if rng.random() < sigmoid(fill_logit) else 0
        else:
            initiated_y = 0

        # Cross-sectional clinic-survey response indicator R (collider: driven by severity S and initiation Y)
        survey_logit = -0.90 + 0.85 * s + 1.35 * initiated_y + 0.35 * float(r["access_a"])
        survey_r = 1 if rng.random() < sigmoid(survey_logit) else 0

        r["rx_written"] = rx_written
        r["initiated_y"] = initiated_y
        r["survey_r"] = survey_r

    # Exact structural causal effect of +1 SD safety worry W on initiation P(Y=1)
    # Computed via analytic counterfactual integration over the true DGP on the full population
    cf_y_0 = []
    cf_y_1 = []
    cf_y_plus_half = []
    cf_y_minus_half = []
    for r in records:
        s = float(r["severity_s"])
        b = int(r["pa_barrier_b"])
        adol = int(r["is_adolescent"])
        w = float(r["worry_w"])

        def expected_y(w_val: float) -> float:
            p_rx = sigmoid(-0.15 + 1.15 * s + TRUE_BETA_W * w_val - 0.30 * adol)
            p_fill = sigmoid(1.45 - 2.35 * b - 0.15 * w_val)
            return p_rx * p_fill

        cf_y_0.append(expected_y(0.0))
        cf_y_1.append(expected_y(1.0))
        cf_y_plus_half.append(expected_y(w + 0.5))
        cf_y_minus_half.append(expected_y(w - 0.5))

    true_ate_0_to_1 = statistics.mean(cf_y_1) - statistics.mean(cf_y_0)
    true_ame_local = statistics.mean(p1 - p0 for p1, p0 in zip(cf_y_plus_half, cf_y_minus_half))

    # Counterfactual decomposition of non-initiation gap relative to ideal (W=-1.5, B=0)
    p_obs = statistics.mean(int(r["initiated_y"]) for r in records)
    p_no_pa = statistics.mean(
        sigmoid(-0.15 + 1.15 * float(r["severity_s"]) + TRUE_BETA_W * float(r["worry_w"]) - 0.30 * int(r["is_adolescent"]))
        * sigmoid(1.45 - 0.15 * float(r["worry_w"]))
        for r in records
    )
    p_no_worry = statistics.mean(
        sigmoid(-0.15 + 1.15 * float(r["severity_s"]) + TRUE_BETA_W * (-1.5) - 0.30 * int(r["is_adolescent"]))
        * sigmoid(1.45 - 2.35 * int(r["pa_barrier_b"]) - 0.15 * (-1.5))
        for r in records
    )
    gain_eliminating_pa = p_no_pa - p_obs
    gain_eliminating_worry = p_no_worry - p_obs

    # 1. Naive cross-sectional survey regression: Y ~ 1 + W + adolescent (on R=1 only)
    survey_rows = [r for r in records if int(r["survey_r"]) == 1]
    x_naive_survey = [[1.0, float(r["worry_w"]), float(r["is_adolescent"])] for r in survey_rows]
    y_naive_survey = [float(r["initiated_y"]) for r in survey_rows]
    ols_naive_survey = fit_ols(x_naive_survey, y_naive_survey)
    logit_naive_survey = fit_logistic(x_naive_survey, y_naive_survey)
    ame_naive_survey = average_marginal_effect_logistic(logit_naive_survey, x_naive_survey, 1)

    # 2. Naive full-denominator regression omitting PA barrier B and severity S: Y ~ 1 + W + adolescent
    x_naive_full = [[1.0, float(r["worry_w"]), float(r["is_adolescent"])] for r in records]
    y_full = [float(r["initiated_y"]) for r in records]
    ols_naive_full = fit_ols(x_naive_full, y_full)
    logit_naive_full = fit_logistic(x_naive_full, y_full)
    ame_naive_full = average_marginal_effect_logistic(logit_naive_full, x_naive_full, 1)

    # 3. Survey regression controlling for S and B (still biased by collider R=1)
    x_survey_ctrl = [
        [1.0, float(r["worry_w"]), float(r["severity_s"]), float(r["pa_barrier_b"]), float(r["is_adolescent"])]
        for r in survey_rows
    ]
    logit_survey_ctrl = fit_logistic(x_survey_ctrl, y_naive_survey)
    ame_survey_ctrl = average_marginal_effect_logistic(logit_survey_ctrl, x_survey_ctrl, 1)

    # 4. HLTH-20691-B1 Target-Trial + Discrete-Choice Two-Stage Decomposition (EHR + Pharmacy Claims)
    # Stage 1: Rx written ~ 1 + W + S + adolescent (patient/clinician decision, unconfounded by PA)
    x_stage1 = [
        [1.0, float(r["worry_w"]), float(r["severity_s"]), float(r["is_adolescent"])]
        for r in records
    ]
    y_rx = [float(r["rx_written"]) for r in records]
    beta_stage1 = fit_logistic(x_stage1, y_rx)

    # Stage 2: Pharmacy fill | Rx written ~ 1 + W + B + S + adolescent (PA/cost abandonment)
    rx_rows = [r for r in records if int(r["rx_written"]) == 1]
    x_stage2 = [
        [1.0, float(r["worry_w"]), float(r["pa_barrier_b"]), float(r["severity_s"]), float(r["is_adolescent"])]
        for r in rx_rows
    ]
    y_fill = [float(r["initiated_y"]) for r in rx_rows]
    beta_stage2 = fit_logistic(x_stage2, y_fill)

    # G-computation / structural AME from two-stage HLTH-20691-B1 estimator
    b1_cf_plus = []
    b1_cf_minus = []
    for r in records:
        w = float(r["worry_w"])
        s = float(r["severity_s"])
        b = float(r["pa_barrier_b"])
        adol = float(r["is_adolescent"])

        def pred_b1(w_val: float) -> float:
            p1 = sigmoid(beta_stage1[0] + beta_stage1[1] * w_val + beta_stage1[2] * s + beta_stage1[3] * adol)
            p2 = sigmoid(
                beta_stage2[0]
                + beta_stage2[1] * w_val
                + beta_stage2[2] * b
                + beta_stage2[3] * s
                + beta_stage2[4] * adol
            )
            return p1 * p2

        b1_cf_plus.append(pred_b1(w + 0.5))
        b1_cf_minus.append(pred_b1(w - 0.5))
    ame_b1 = statistics.mean(p1 - p0 for p1, p0 in zip(b1_cf_plus, b1_cf_minus))

    def rel_bias_pct(est: float, truth: float) -> float:
        return ((est - truth) / abs(truth)) * 100.0

    adolescent_n = sum(1 for r in records if int(r["is_adolescent"]) == 1)
    young_adult_n = n - adolescent_n
    pa_rate = statistics.mean(int(r["pa_barrier_b"]) for r in records)
    rx_rate = statistics.mean(int(r["rx_written"]) for r in records)
    fill_given_rx = statistics.mean(int(r["initiated_y"]) for r in rx_rows)

    return {
        "problem_id": "HLTH-20691",
        "protocol_id": "HLTH-20691-B1",
        "seed": seed,
        "population_n": n,
        "subgroups": {
            "adolescents_12_17_n": adolescent_n,
            "young_adults_18_25_n": young_adult_n,
            "survey_respondents_n": len(survey_rows),
            "survey_response_rate": round(len(survey_rows) / n, 4),
        },
        "descriptive_rates": {
            "pa_cost_barrier_rate": round(pa_rate, 4),
            "rx_written_rate": round(rx_rate, 4),
            "pharmacy_fill_given_rx_rate": round(fill_given_rx, 4),
            "overall_initiation_rate": round(p_obs, 4),
        },
        "ground_truth": {
            "true_stage1_log_odds_worry": TRUE_BETA_W,
            "true_local_ame_per_1sd_worry": round(true_ame_local, 5),
            "true_ate_0_to_1sd_worry": round(true_ate_0_to_1, 5),
            "counterfactual_gain_eliminating_pa_pp": round(gain_eliminating_pa * 100.0, 2),
            "counterfactual_gain_reducing_worry_to_low_pp": round(gain_eliminating_worry * 100.0, 2),
        },
        "estimators": {
            "naive_survey_ols": {
                "ame_per_1sd_worry": round(ols_naive_survey[1], 5),
                "relative_bias_pct": round(rel_bias_pct(ols_naive_survey[1], true_ame_local), 2),
                "direction": "understates_magnitude" if abs(ols_naive_survey[1]) < abs(true_ame_local) else "overstates_magnitude",
            },
            "naive_survey_logistic": {
                "log_odds_worry": round(logit_naive_survey[1], 4),
                "ame_per_1sd_worry": round(ame_naive_survey, 5),
                "relative_bias_pct": round(rel_bias_pct(ame_naive_survey, true_ame_local), 2),
                "direction": "understates_magnitude" if abs(ame_naive_survey) < abs(true_ame_local) else "overstates_magnitude",
            },
            "naive_full_pop_omitting_pa_and_severity": {
                "ols_ame_per_1sd_worry": round(ols_naive_full[1], 5),
                "logistic_ame_per_1sd_worry": round(ame_naive_full, 5),
                "relative_bias_pct": round(rel_bias_pct(ame_naive_full, true_ame_local), 2),
                "direction": "understates_magnitude" if abs(ame_naive_full) < abs(true_ame_local) else "overstates_magnitude",
            },
            "survey_logistic_with_controls_collider_biased": {
                "log_odds_worry": round(logit_survey_ctrl[1], 4),
                "ame_per_1sd_worry": round(ame_survey_ctrl, 5),
                "relative_bias_pct": round(rel_bias_pct(ame_survey_ctrl, true_ame_local), 2),
            },
            "hlth_20691_b1_target_trial_decomposition": {
                "stage1_rx_log_odds_worry": round(beta_stage1[1], 4),
                "stage1_rx_log_odds_severity": round(beta_stage1[2], 4),
                "stage2_fill_log_odds_pa_barrier": round(beta_stage2[2], 4),
                "stage2_fill_log_odds_worry": round(beta_stage2[1], 4),
                "ame_per_1sd_worry": round(ame_b1, 5),
                "relative_bias_pct": round(rel_bias_pct(ame_b1, true_ame_local), 2),
            },
        },
        "audit_conclusion": (
            "Naive cross-sectional survey and unadjusted models severely misestimate the causal "
            "elasticity of long-term safety concerns because confounding-by-indication (BMI severity S) "
            "and survey collider selection (R=1) mask safety refusal, while omitted prior-authorization "
            "barriers (B) conflate insurance denial with safety hesitation. HLTH-20691-B1 recovers "
            "both the structural prescription-stage safety log-odds and the pharmacy-stage PA barrier."
        ),
    }


def main() -> None:
    results = simulate_cohort()
    out_path = pathlib.Path(__file__).resolve().parent / "audit_hlth20691_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
