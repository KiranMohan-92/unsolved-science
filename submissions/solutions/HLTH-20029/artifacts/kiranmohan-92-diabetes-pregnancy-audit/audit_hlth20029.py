#!/usr/bin/env python3
"""Deterministic specification audit & loophole simulation for HLTH-20029.

Card: HLTH-20029 ("Diabetes and pregnancy: a still open problem - Introduction")
Source: https://doi.org/10.36171/jamd19.22.3.05 (JAMD 2019, 22(3):05)
Seed: 42 (100% deterministic, stdlib-only, zero network calls).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = SCRIPT_DIR / "audit_hlth20029_results.json"

# IADPSG / WHO 2013 75g OGTT diagnostic thresholds (mg/dL)
IADPSG_FPG_MGDL = 92.0
IADPSG_1H_MGDL = 180.0
IADPSG_2H_MGDL = 153.0


def _normal(rng: random.Random, mean: float = 0.0, std: float = 1.0) -> float:
    return rng.gauss(mean, std)


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _compute_auroc(y_true: List[int], y_score: List[float]) -> float:
    """Exact Mann-Whitney U / trapezoidal AUROC with tie handling."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _fit_logistic_gd(
    x_rows: List[List[float]],
    y_rows: List[int],
    lr: float = 0.15,
    l2: float = 1e-3,
    epochs: int = 400,
) -> List[float]:
    """Deterministic L2-regularized logistic regression via batch gradient descent."""
    n_samples = len(x_rows)
    n_features = len(x_rows[0])
    weights = [0.0] * n_features
    for _ in range(epochs):
        grad = [0.0] * n_features
        for x, y in zip(x_rows, y_rows):
            z = sum(w * xi for w, xi in zip(weights, x))
            err = _sigmoid(z) - y
            for j in range(n_features):
                grad[j] += err * x[j]
        for j in range(n_features):
            reg = l2 * weights[j] if j > 0 else 0.0
            weights[j] -= lr * (grad[j] / n_samples + reg)
    return weights


def _predict_probs(x_rows: List[List[float]], weights: List[float]) -> List[float]:
    return [_sigmoid(sum(w * xi for w, xi in zip(weights, x))) for x in x_rows]


def _eval_binary(y_true: List[int], y_pred: List[int], y_prob: List[float]) -> Dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    brier = sum((p - yt) ** 2 for p, yt in zip(y_prob, y_true)) / n if n else 0.0
    auroc = _compute_auroc(y_true, y_prob)
    return {
        "n": n,
        "positives": tp + fn,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "auroc": round(auroc, 4),
        "brier_score": round(brier, 4),
    }


def simulate_ogtt_fasting_loophole(rng: random.Random, n_pregnancies: int = 2000) -> Dict[str, object]:
    """Loophole 1: Fasting-only glucose screening misses isolated postprandial IADPSG GDM."""
    y_iadpsg: List[int] = []
    y_fasting_only: List[int] = []
    isolated_postprandial = 0
    fpg_vals: List[float] = []
    pg1h_vals: List[float] = []
    pg2h_vals: List[float] = []

    for _ in range(n_pregnancies):
        # Latent maternal insulin resistance & postprandial beta-cell lag
        ir_basal = _normal(rng, 0.0, 1.0)
        beta_lag = _normal(rng, 0.0, 1.0)

        fpg = 82.0 + 6.5 * ir_basal + _normal(rng, 0.0, 4.5)
        pg1h = 138.0 + 18.0 * ir_basal + 24.0 * beta_lag + _normal(rng, 0.0, 14.0)
        pg2h = 114.0 + 15.0 * ir_basal + 20.0 * beta_lag + _normal(rng, 0.0, 13.0)

        fpg_vals.append(fpg)
        pg1h_vals.append(pg1h)
        pg2h_vals.append(pg2h)

        pos_fpg = fpg >= IADPSG_FPG_MGDL
        pos_1h = pg1h >= IADPSG_1H_MGDL
        pos_2h = pg2h >= IADPSG_2H_MGDL
        is_gdm = int(pos_fpg or pos_1h or pos_2h)
        is_fasting_pos = int(pos_fpg)

        if is_gdm == 1 and is_fasting_pos == 0:
            isolated_postprandial += 1

        y_iadpsg.append(is_gdm)
        y_fasting_only.append(is_fasting_pos)

    total_gdm = sum(y_iadpsg)
    metrics = _eval_binary(y_iadpsg, y_fasting_only, [float(v) for v in y_fasting_only])
    return {
        "n_pregnancies": n_pregnancies,
        "iadpsg_prevalence": round(total_gdm / n_pregnancies, 4),
        "iadpsg_gdm_cases": total_gdm,
        "fasting_only_detected": sum(y_fasting_only),
        "isolated_postprandial_missed": isolated_postprandial,
        "missed_fraction_of_gdm": round(isolated_postprandial / total_gdm, 4) if total_gdm else 0.0,
        "fasting_only_accuracy_illusion": metrics["accuracy"],
        "fasting_only_sensitivity": metrics["sensitivity"],
        "fasting_only_f1": metrics["f1"],
        "mean_fpg_mgdl": round(sum(fpg_vals) / n_pregnancies, 2),
        "mean_1h_pg_mgdl": round(sum(pg1h_vals) / n_pregnancies, 2),
        "mean_2h_pg_mgdl": round(sum(pg2h_vals) / n_pregnancies, 2),
    }


def simulate_longitudinal_split_leakage(
    rng: random.Random, n_patients: int = 500, visits_per_patient: int = 4
) -> Dict[str, object]:
    """Loophole 2: Random-row split leaks patient-level phenotype across antenatal visits."""
    records: List[Tuple[int, List[float], int, float]] = []

    for pid in range(n_patients):
        # Patient-level persistent phenotype (observed across visits)
        bmi_z = _normal(rng, 0.0, 1.0)
        age_z = _normal(rng, 0.0, 1.0)
        prior_gdm = 1.0 if rng.random() < 0.14 else 0.0
        # Unobserved patient-specific genetic/placental susceptibility
        latent_patient_risk = _normal(rng, 0.0, 1.4)

        for v in range(visits_per_patient):
            gest_weeks_z = (12.0 + v * 7.0 - 22.5) / 8.0
            visit_noise = _normal(rng, 0.0, 0.45)
            logit = (
                -1.25
                + 0.75 * bmi_z
                + 0.40 * age_z
                + 0.90 * prior_gdm
                + 0.55 * gest_weeks_z
                + latent_patient_risk
                + visit_noise
            )
            y = 1 if rng.random() < _sigmoid(logit) else 0
            # Patient fingerprint features (bmi_z, age_z, prior_gdm) + gestational age
            # Plus 2 high-cardinality-like patient-correlated lab markers
            marker_a = 0.8 * latent_patient_risk + _normal(rng, 0.0, 0.3)
            marker_b = 0.6 * bmi_z - 0.5 * latent_patient_risk + _normal(rng, 0.0, 0.35)
            features = [1.0, bmi_z, age_z, prior_gdm, gest_weeks_z, marker_a, marker_b]
            records.append((pid, features, y, gest_weeks_z))

    # 1. Leaky random-row 80/20 split
    row_indices = list(range(len(records)))
    rng.shuffle(row_indices)
    split_row = int(0.8 * len(records))
    train_idx_leaky = row_indices[:split_row]
    test_idx_leaky = row_indices[split_row:]

    w_leaky = _fit_logistic_gd(
        [records[i][1] for i in train_idx_leaky],
        [records[i][2] for i in train_idx_leaky],
    )
    probs_leaky = _predict_probs([records[i][1] for i in test_idx_leaky], w_leaky)
    preds_leaky = [1 if p >= 0.5 else 0 for p in probs_leaky]
    eval_leaky = _eval_binary(
        [records[i][2] for i in test_idx_leaky], preds_leaky, probs_leaky
    )

    # 2. Strict patient-grouped 80/20 split
    patient_ids = list(range(n_patients))
    rng.shuffle(patient_ids)
    split_pid = int(0.8 * n_patients)
    train_pids = set(patient_ids[:split_pid])
    test_pids = set(patient_ids[split_pid:])

    train_grp = [r for r in records if r[0] in train_pids]
    test_grp = [r for r in records if r[0] in test_pids]

    w_grp = _fit_logistic_gd([r[1] for r in train_grp], [r[2] for r in train_grp])
    probs_grp = _predict_probs([r[1] for r in test_grp], w_grp)
    preds_grp = [1 if p >= 0.5 else 0 for p in probs_grp]
    eval_grp = _eval_binary([r[2] for r in test_grp], preds_grp, probs_grp)

    # Subgroup calibration drift check on patient-grouped test set: early (<20w) vs late (>=20w)
    early_idx = [i for i, r in enumerate(test_grp) if r[3] < -0.3]
    late_idx = [i for i, r in enumerate(test_grp) if r[3] >= -0.3]
    early_cal_gap = (
        sum(probs_grp[i] for i in early_idx) / len(early_idx)
        - sum(test_grp[i][2] for i in early_idx) / len(early_idx)
    )
    late_cal_gap = (
        sum(probs_grp[i] for i in late_idx) / len(late_idx)
        - sum(test_grp[i][2] for i in late_idx) / len(late_idx)
    )

    return {
        "n_patients": n_patients,
        "visits_per_patient": visits_per_patient,
        "total_visit_rows": len(records),
        "leaky_random_row_split": eval_leaky,
        "patient_grouped_split": eval_grp,
        "auroc_inflation_from_leakage": round(eval_leaky["auroc"] - eval_grp["auroc"], 4),
        "brier_deflation_from_leakage": round(eval_grp["brier_score"] - eval_leaky["brier_score"], 4),
        "subgroup_calibration_gap": {
            "early_gestation_pred_minus_obs": round(early_cal_gap, 4),
            "late_gestation_pred_minus_obs": round(late_cal_gap, 4),
        },
    }


def main() -> None:
    rng = random.Random(SEED)
    loophole_1 = simulate_ogtt_fasting_loophole(rng, n_pregnancies=2000)
    loophole_2 = simulate_longitudinal_split_leakage(rng, n_patients=500, visits_per_patient=4)

    results = {
        "problem_id": "HLTH-20029",
        "title": "Diabetes and pregnancy: a still open problem - Introduction",
        "doi": "https://doi.org/10.36171/jamd19.22.3.05",
        "seed": SEED,
        "card_audit": {
            "source_type": "openalex_literature",
            "publication_year": 2019,
            "cited_by_count": 0,
            "spec_audit_status": "community_audit_needed",
            "verifier_status": "verifiers/pending/hlth-20029 (missing)",
            "is_editorial_stub": True,
            "has_falsifiable_claim": False,
            "has_dataset_or_threshold": False,
            "verdict": "Underspecified editorial introduction requiring formal benchmark spec HLTH-20029-B1.",
        },
        "loophole_1_fasting_only_ogtt": loophole_1,
        "loophole_2_longitudinal_split_leakage": loophole_2,
    }

    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
