#!/usr/bin/env python3
"""Deterministic PBPK & causal-inference audit simulation for PHYS-21320.

Exposes two specification loopholes in naive observational obesogen benchmarks:
1. Reverse-causality lipophilic-storage bias: adipose sequestration and mobilization
   of lipophilic POPs/PFAS/phthalates during weight loss/cycling inflate serum
   concentrations and distort cross-sectional obesity / T2D risk (spurious OR/beta).
2. Non-monotonic dose-response (NMDR) & mixture collinearity: co-exposure
   correlation across congeners/plasticizers plus non-monotonic EDC response
   causes linear single-chemical and uncalibrated mixture models to misattribute
   causal risk.

Formalizes benchmark PHYS-21320-B1: prospective adipose-compartment PBPK-adjusted
cohort + negative-control exposures + out-of-sample mixture holdout calibration.

Pure Python 3.12 standard library only (deterministic, fixed seed).
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Sequence

SEED = 21320
N_TOTAL = 4000
TRAIN_FRAC = 0.70

HERE = pathlib.Path(__file__).resolve().parent
OUT_JSON = HERE / "audit_phys21320_results.json"


# ---------------------------------------------------------------------------
# Pure-stdlib linear algebra & regression helpers
# ---------------------------------------------------------------------------
def _transpose(mat: list[list[float]]) -> list[list[float]]:
    if not mat:
        return []
    return [[mat[i][j] for i in range(len(mat))] for j in range(len(mat[0]))]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n, k, m = len(a), len(a[0]), len(b[0])
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for p in range(k):
            aip = ai[p]
            if aip == 0.0:
                continue
            bp = b[p]
            for j in range(m):
                oi[j] += aip * bp[j]
    return out


def _matvec(a: list[list[float]], v: list[float]) -> list[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in a]


def _solve_linear(a_in: list[list[float]], b_in: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b_in)
    a = [row[:] for row in a_in]
    b = b_in[:]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            raise ValueError("Singular matrix in linear solver")
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        diag = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / diag
            if factor == 0.0:
                continue
            for c in range(col, n):
                a[r][c] -= factor * a[col][c]
            b[r] -= factor * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = b[r] - sum(a[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / a[r][r]
    return x


def fit_ridge_ols(
    x_rows: list[list[float]],
    y: list[float],
    l2: float = 1e-6,
    penalize_intercept: bool = False,
) -> list[float]:
    """Fit ridge OLS with optional intercept (column 0 assumed 1.0)."""
    p = len(x_rows[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(x_rows, y):
        for j in range(p):
            rj = row[j]
            xty[j] += rj * yi
            for k in range(j, p):
                xtx[j][k] += rj * row[k]
    for j in range(p):
        for k in range(j):
            xtx[j][k] = xtx[k][j]
        if j > 0 or penalize_intercept:
            xtx[j][j] += l2
    return _solve_linear(xtx, xty)


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def fit_logistic(
    x_rows: list[list[float]],
    y: list[int],
    l2: float = 1e-4,
    max_iter: int = 35,
) -> tuple[list[float], list[float]]:
    """IRLS / Newton-Raphson logistic regression returning (beta, se)."""
    n = len(x_rows)
    p = len(x_rows[0])
    beta = [0.0] * p
    h_mat: list[list[float]] = []
    for _ in range(max_iter):
        grad = [0.0] * p
        h_mat = [[0.0] * p for _ in range(p)]
        for i in range(n):
            xi = x_rows[i]
            eta = sum(beta[j] * xi[j] for j in range(p))
            pi = _sigmoid(eta)
            wi = max(pi * (1.0 - pi), 1e-8)
            diff = y[i] - pi
            for j in range(p):
                grad[j] += xi[j] * diff
                for k in range(j, p):
                    h_mat[j][k] += wi * xi[j] * xi[k]
        for j in range(p):
            if j > 0:
                grad[j] -= l2 * beta[j]
                h_mat[j][j] += l2
            for k in range(j):
                h_mat[j][k] = h_mat[k][j]
        step = _solve_linear(h_mat, grad)
        beta = [beta[j] + step[j] for j in range(p)]
        if max(abs(s) for s in step) < 1e-7:
            break

    # Approximate standard errors from inverse Hessian diagonal
    se = [0.0] * p
    for j in range(p):
        ej = [1.0 if k == j else 0.0 for k in range(p)]
        col = _solve_linear(h_mat, ej)
        se[j] = math.sqrt(max(col[j], 1e-12))
    return beta, se


def zscore(vals: Sequence[float]) -> tuple[list[float], float, float]:
    n = len(vals)
    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / n
    sd = math.sqrt(max(var, 1e-12))
    return [(v - mu) / sd for v in vals], mu, sd


def pearson_r(a: Sequence[float], b: Sequence[float]) -> float:
    za, _, _ = zscore(a)
    zb, _, _ = zscore(b)
    return sum(x * y for x, y in zip(za, zb)) / len(za)


def auc_roc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Exact rank-based ROC AUC."""
    paired = sorted(zip(scores, y_true), key=lambda t: t[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i
        while j + 1 < n and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        pos_in_tie = sum(paired[k][1] for k in range(i, j + 1))
        rank_sum += pos_in_tie * avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def r2_and_rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> tuple[float, float]:
    n = len(y_true)
    mu = sum(y_true) / n
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mu) ** 2 for yt in y_true)
    rmse = math.sqrt(ss_res / n)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return r2, rmse


# ---------------------------------------------------------------------------
# Part 1: Reverse-causality lipophilic-storage PBPK cohort simulation
# ---------------------------------------------------------------------------
def simulate_lipophilic_reverse_causality(rng: random.Random, n: int = N_TOTAL) -> dict:
    """Simulate a 2-compartment PBPK cohort under a NULL causal obesogen effect.

    Mechanism:
    - True obesogen causal effect on metabolic/obesity outcome is beta_true = 0.0.
    - Individuals with higher baseline adiposity / unmeasured metabolic risk U
      accumulate lipophilic POPs in adipose mass F0 over time, and those with
      prodromal metabolic dysregulation / weight-loss cycling experience fat-mass
      reduction delta_F < 0 prior to cross-sectional sampling.
    - Two-compartment steady-state partitioning:
        C_serum(t) = B_total / (V_serum + K_p * F(t))
      When delta_F < 0 (lipolysis / weight loss), stored POPs mobilize into
      the smaller adipose + serum volume, inflating C_serum(t) even though
      B_total is unchanged and causal beta_true == 0.
    """
    v_serum = 3.0       # L
    k_p = 18.0          # adipose:serum partition factor
    b_total: list[float] = []
    f0: list[float] = []
    delta_f: list[float] = []
    c_serum_cross: list[float] = []
    pbpk_adj_exposure: list[float] = []
    outcome_y: list[int] = []

    for _ in range(n):
        u_risk = rng.gauss(0.0, 1.0)  # unmeasured metabolic/lifestyle risk
        fat0 = max(10.0, 24.0 + 6.5 * u_risk + rng.gauss(0.0, 3.0))
        # Environmental intake is independent of u_risk (pure null test)
        intake = math.exp(0.35 * rng.gauss(0.0, 1.0))
        # Steady-state body burden equilibrates with intake and baseline adipose capacity F0
        burden = intake * (v_serum + k_p * fat0) * math.exp(rng.gauss(0.0, 0.10))

        # Prodromal metabolic disease / dieting induces weight loss (delta_f < 0) correlated with u_risk
        d_fat = -4.5 * _sigmoid(1.3 * u_risk - 0.2) + rng.gauss(0.0, 1.2)
        fat_t = max(7.0, fat0 + d_fat)

        # Cross-sectional serum concentration (lipophilic mobilization inflates C_serum when d_fat < 0)
        mobilization_spike = 1.0 + max(0.0, -d_fat) * 0.14
        c_t = (burden / (v_serum + k_p * fat_t)) * mobilization_spike * math.exp(rng.gauss(0.0, 0.08))

        # Prospective PBPK-normalized baseline exposure: C_0 * (V_serum + K_p * F0) / (V_serum + K_p * F_ref)
        c_0 = (burden / (v_serum + k_p * fat0)) * math.exp(rng.gauss(0.0, 0.08))
        b_hat_0 = c_0 * (v_serum + k_p * fat0) / (v_serum + k_p * 24.0)

        # Outcome Y (obesity-linked T2D / metabolic syndrome): depends ONLY on u_risk & fat0, NOT on intake/burden
        logit_p = -1.35 + 1.15 * u_risk + 0.05 * (fat0 - 24.0)
        y_i = 1 if rng.random() < _sigmoid(logit_p) else 0

        b_total.append(burden)
        f0.append(fat0)
        delta_f.append(d_fat)
        c_serum_cross.append(math.log(c_t))
        pbpk_adj_exposure.append(math.log(b_hat_0))
        outcome_y.append(y_i)

    z_cross, _, _ = zscore(c_serum_cross)
    z_pbpk, _, _ = zscore(pbpk_adj_exposure)
    z_f0, _, _ = zscore(f0)
    z_df, _, _ = zscore(delta_f)

    # 1. Naive cross-sectional logistic regression: Y ~ 1 + z_cross
    x_naive = [[1.0, z_cross[i]] for i in range(n)]
    b_naive, se_naive = fit_logistic(x_naive, outcome_y)

    # 2. Cross-sectional adjusted only for current BMI/fat proxy (still biased by mobilization)
    x_bmi = [[1.0, z_cross[i], z_f0[i]] for i in range(n)]
    b_bmi, se_bmi = fit_logistic(x_bmi, outcome_y)

    # 3. Prospective PBPK-adjusted model: Y ~ 1 + z_pbpk + z_f0 + z_df
    x_pbpk = [[1.0, z_pbpk[i], z_f0[i], z_df[i]] for i in range(n)]
    b_pbpk, se_pbpk = fit_logistic(x_pbpk, outcome_y)

    def _or_ci(beta_val: float, se_val: float) -> dict:
        return {
            "beta": round(beta_val, 4),
            "se": round(se_val, 4),
            "odds_ratio": round(math.exp(beta_val), 4),
            "ci95_low": round(math.exp(beta_val - 1.96 * se_val), 4),
            "ci95_high": round(math.exp(beta_val + 1.96 * se_val), 4),
        }

    return {
        "true_causal_beta": 0.0,
        "true_causal_or": 1.0,
        "n_cohort": n,
        "prevalence": round(sum(outcome_y) / n, 4),
        "corr_cross_serum_with_weight_loss": round(pearson_r(c_serum_cross, [-d for d in delta_f]), 4),
        "naive_cross_sectional": _or_ci(b_naive[1], se_naive[1]),
        "cross_sectional_adiposity_adjusted": _or_ci(b_bmi[1], se_bmi[1]),
        "prospective_pbpk_adjusted": _or_ci(b_pbpk[1], se_pbpk[1]),
        "spurious_or_inflation_ratio": round(math.exp(b_naive[1]) / math.exp(b_pbpk[1]), 4),
    }


# ---------------------------------------------------------------------------
# Part 2: NMDR + Mixture Collinearity + Negative-Control Calibration (PHYS-21320-B1)
# ---------------------------------------------------------------------------
def _nmdr_basis(x: float) -> list[float]:
    """Smooth low-rank basis [x, x^2, exp(-0.5*x^2)] capturing monotonic + inverted-U NMDR."""
    return [x, x * x, math.exp(-0.5 * x * x)]


def simulate_nmdr_mixture_benchmark(rng: random.Random, n: int = N_TOTAL) -> dict:
    """Simulate a 6-exposure environmental mixture with NMDR, collinearity, and negative controls.

    Exposures (measured at baseline in prospective PBPK-normalized units, plus
    corrupted cross-sectional serum equivalents):
    - X0: True causal monotonic obesogen (e.g., tributyltin / legacy POP) -> +0.42 * x0
    - X1: True causal NMDR obesogen (e.g., BPA / phthalate low-dose inverted-U) -> +0.75 * exp(-0.7 * x1^2) + 0.10 * x1
    - X2: Collinear non-causal congener (rho ~ 0.80 with X0) -> beta_true = 0.0
    - X3: Collinear non-causal plasticizer (rho ~ 0.78 with X1) -> beta_true = 0.0
    - NC0: Negative-control exposure 0 (non-obesogenic, shares dietary/SES confounder U) -> beta_true = 0.0
    - NC1: Negative-control exposure 1 (non-obesogenic, shares lipophilic storage artifact) -> beta_true = 0.0

    Outcome: continuous 5-year adiposity/BMI-z gain (delta_zBMI).
    """
    names = ["X0_monotonic", "X1_nmdr", "X2_collinear_null", "X3_collinear_null", "NC0_confounded_null", "NC1_storage_null"]
    raw_prosp: list[list[float]] = [[] for _ in range(6)]
    raw_cross: list[list[float]] = [[] for _ in range(6)]
    y_gain: list[float] = []

    for _ in range(n):
        u_diet = rng.gauss(0.0, 1.0)
        d_weight_loss = -0.7 * _sigmoid(u_diet) + rng.gauss(0.0, 0.45)

        z0 = rng.gauss(0.0, 1.0)
        z1 = rng.gauss(0.0, 1.0)
        x0 = 0.20 * u_diet + math.sqrt(0.96) * z0
        x1 = 0.15 * u_diet + math.sqrt(0.9775) * z1
        # Collinear non-causal congeners (r ~ 0.80)
        x2 = 0.80 * x0 + 0.60 * rng.gauss(0.0, 1.0)
        x3 = 0.78 * x1 + 0.625 * rng.gauss(0.0, 1.0)
        # Negative controls: zero causal effect, but NC0 shares u_diet confounding and NC1 shares mobilization bias
        nc0 = 0.55 * u_diet + 0.835 * rng.gauss(0.0, 1.0)
        nc1 = 0.15 * u_diet + 0.988 * rng.gauss(0.0, 1.0)

        xs = [x0, x1, x2, x3, nc0, nc1]
        for j in range(6):
            raw_prosp[j].append(xs[j])
            # Cross-sectional serum measurement adds reverse-causality mobilization shift
            mob_bias = -0.65 * d_weight_loss if j in (0, 2, 5) else -0.25 * d_weight_loss
            raw_cross[j].append(xs[j] + mob_bias + rng.gauss(0.0, 0.15))

        # True structural outcome: causal X0 (linear) + causal X1 (inverted-U NMDR) + confounder u_diet + noise
        nmdr_effect = 0.75 * math.exp(-0.7 * x1 * x1) + 0.10 * x1
        y_i = 0.42 * x0 + nmdr_effect + 0.45 * u_diet + 0.35 * rng.gauss(0.0, 1.0)
        y_gain.append(y_i)

    # Standardize features
    prosp_z = [zscore(col)[0] for col in raw_prosp]
    cross_z = [zscore(col)[0] for col in raw_cross]

    n_train = int(n * TRAIN_FRAC)
    idx_train = range(0, n_train)
    idx_test = range(n_train, n)

    y_tr = [y_gain[i] for i in idx_train]
    y_te = [y_gain[i] for i in idx_test]

    # --- Model 1: Naive Cross-Sectional Single-Chemical Linear OLS (standard loophole) ---
    single_chem_betas_cross = {}
    for j, nm in enumerate(names):
        x_tr = [[1.0, cross_z[j][i]] for i in idx_train]
        b = fit_ridge_ols(x_tr, y_tr, l2=1e-6)
        single_chem_betas_cross[nm] = round(b[1], 4)

    # --- Model 2: Naive Cross-Sectional Linear Mixture Ridge ---
    x_mix_cross_tr = [[1.0] + [cross_z[j][i] for j in range(6)] for i in idx_train]
    x_mix_cross_te = [[1.0] + [cross_z[j][i] for j in range(6)] for i in idx_test]
    b_mix_cross = fit_ridge_ols(x_mix_cross_tr, y_tr, l2=5.0)
    pred_mix_cross_te = _matvec(x_mix_cross_te, b_mix_cross)
    r2_cross_te, rmse_cross_te = r2_and_rmse(y_te, pred_mix_cross_te)

    # --- Model 3: PHYS-21320-B1 (Prospective PBPK-adjusted + NMDR Basis + Negative-Control Calibration) ---
    def _build_b1_row(i: int) -> list[float]:
        row = [1.0]
        for j in range(6):
            row.extend(_nmdr_basis(prosp_z[j][i]))
        return row

    x_b1_tr = [_build_b1_row(i) for i in idx_train]
    x_b1_te = [_build_b1_row(i) for i in idx_test]
    b_b1 = fit_ridge_ols(x_b1_tr, y_tr, l2=12.0)

    # Negative-control calibration: measure residual L2 effect norm on NC0 and NC1 (indices 4, 5)
    # and apply soft-thresholding / shrinkage to null-calibrated chemical blocks.
    def _block_norm(beta_vec: list[float], chem_idx: int) -> float:
        start = 1 + 3 * chem_idx
        sl = beta_vec[start : start + 3]
        return math.sqrt(sum(v * v for v in sl))

    nc_norms = [_block_norm(b_b1, 4), _block_norm(b_b1, 5)]
    nc_threshold = max(nc_norms) * 1.15  # calibrated noise floor from negative controls

    b_b1_cal = b_b1[:]
    selected_causal = []
    block_norms_raw = {}
    block_norms_cal = {}
    for j, nm in enumerate(names):
        start = 1 + 3 * j
        bn = _block_norm(b_b1, j)
        block_norms_raw[nm] = round(bn, 4)
        if bn <= nc_threshold:
            for k in range(start, start + 3):
                b_b1_cal[k] = 0.0
            block_norms_cal[nm] = 0.0
        else:
            scale = (bn - nc_threshold) / bn
            for k in range(start, start + 3):
                b_b1_cal[k] *= scale
            block_norms_cal[nm] = round(_block_norm(b_b1_cal, j), 4)
            selected_causal.append(nm)

    pred_b1_te = _matvec(x_b1_te, b_b1_cal)
    r2_b1_te, rmse_b1_te = r2_and_rmse(y_te, pred_b1_te)

    # Interventional / causal dose-response evaluation on holdout (true structural f(x0, x1) centered)
    # Measures whether the model recovers the true causal obesogen response without U/mobilization leakage.
    f_true_te = [0.42 * raw_prosp[0][i] + 0.75 * math.exp(-0.7 * raw_prosp[1][i] ** 2) + 0.10 * raw_prosp[1][i] for i in idx_test]
    mu_f_true = sum(f_true_te) / len(f_true_te)
    f_true_centered = [v - mu_f_true for v in f_true_te]

    def _center(vals: list[float]) -> list[float]:
        m = sum(vals) / len(vals)
        return [v - m for v in vals]

    # Exclude intercept for structural dose-response comparison
    pred_mix_cross_struct = _center([sum(b_mix_cross[j + 1] * cross_z[j][i] for j in range(6)) for i in idx_test])
    pred_b1_struct = _center([sum(b_b1_cal[k] * x_b1_te[idx][k] for k in range(1, len(b_b1_cal))) for idx in range(len(idx_test))])
    r2_causal_cross, rmse_causal_cross = r2_and_rmse(f_true_centered, pred_mix_cross_struct)
    r2_causal_b1, rmse_causal_b1 = r2_and_rmse(f_true_centered, pred_b1_struct)

    # Causal discovery F1 against true causal set {X0_monotonic, X1_nmdr}
    true_causal = {"X0_monotonic", "X1_nmdr"}
    naive_selected = {nm for nm, beta_val in single_chem_betas_cross.items() if abs(beta_val) > 0.12}

    def _f1(pred_set: set[str], gold_set: set[str]) -> dict:
        tp = len(pred_set & gold_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        return {
            "selected": sorted(pred_set),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return {
        "n_train": n_train,
        "n_holdout": n - n_train,
        "collinearity_x0_x2": round(pearson_r(prosp_z[0], prosp_z[2]), 4),
        "collinearity_x1_x3": round(pearson_r(prosp_z[1], prosp_z[3]), 4),
        "naive_cross_sectional_single_chem_betas": single_chem_betas_cross,
        "naive_cross_sectional_mixture_holdout": {
            "r2_observational": round(r2_cross_te, 4),
            "rmse_observational": round(rmse_cross_te, 4),
            "r2_causal_dose_response": round(r2_causal_cross, 4),
            "rmse_causal_dose_response": round(rmse_causal_cross, 4),
            "betas": {names[j]: round(b_mix_cross[j + 1], 4) for j in range(6)},
        },
        "phys21320_b1_holdout": {
            "negative_control_threshold": round(nc_threshold, 4),
            "raw_block_norms": block_norms_raw,
            "calibrated_block_norms": block_norms_cal,
            "r2_observational": round(r2_b1_te, 4),
            "rmse_observational": round(rmse_b1_te, 4),
            "r2_causal_dose_response": round(r2_causal_b1, 4),
            "rmse_causal_dose_response": round(rmse_causal_b1, 4),
        },
        "causal_attribution": {
            "true_causal": sorted(true_causal),
            "naive_cross_sectional": _f1(naive_selected, true_causal),
            "phys21320_b1": _f1(set(selected_causal), true_causal),
        },
    }


def main() -> None:
    rng = random.Random(SEED)
    pbpk_res = simulate_lipophilic_reverse_causality(rng, n=N_TOTAL)
    mix_res = simulate_nmdr_mixture_benchmark(rng, n=N_TOTAL)

    results = {
        "problem_id": "PHYS-21320",
        "benchmark_id": "PHYS-21320-B1",
        "seed": SEED,
        "reverse_causality_pbpk_audit": pbpk_res,
        "nmdr_mixture_holdout_audit": mix_res,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
