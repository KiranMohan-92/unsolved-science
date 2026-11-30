"""Deterministic spec-audit and loophole simulation for HLTH-20406.

Audits the HLTH-20406 catalog card (2020 regional retrospective corneal opacity
surgery literature stub) and quantifies three clinical/statistical evaluation
loopholes in keratoplasty outcome reporting:
  1. Short-term (6-month) graft-clarity horizon masking 36-month endothelial
     rejection and corneal neovascularization failure.
  2. Unstratified recipient corneal bed risk (vascularized / diabetic-
     neurotrophic vs. avascular beds) causing case-mix confounding and subgroup
     calibration/sensitivity collapse.
  3. Eye-level vs. patient-level train/test split leakage across bilateral or
     repeat-graft eyes.

No network calls are performed; all data are local catalog metadata and a
deterministic seeded simulation (seed=42).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


SEED = 42
PROBLEM_ID = "HLTH-20406"
REPO_ROOT = Path(__file__).resolve().parents[5]
SHARD_PATH = REPO_ROOT / "web" / "data" / "shards" / "health-sciences.json"
OUT_PATH = Path(__file__).resolve().parent / "audit_hlth20406_results.json"


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_auroc(y_true: list[int], y_score: list[float]) -> float:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_ece(y_true: list[int], y_prob: list[float], n_bins: int = 10) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [
            i
            for i, p in enumerate(y_prob)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idx:
            continue
        acc = sum(y_true[i] for i in idx) / len(idx)
        conf = sum(y_prob[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    return ece


def audit_catalog_card() -> dict[str, Any]:
    shards = json.loads(SHARD_PATH.read_text(encoding="utf-8"))
    card = next((e for e in shards if e.get("id") == PROBLEM_ID), None)
    if card is None:
        raise RuntimeError(f"{PROBLEM_ID} not found in {SHARD_PATH}")

    verifier_repo = card.get("verification", {}).get("verifier_repo", "")
    verifier_exists = (REPO_ROOT / verifier_repo).exists() if verifier_repo else False

    return {
        "problem_id": card["id"],
        "title": card["title"],
        "subfield": card["subfield"],
        "publication_year": card.get("publication_year"),
        "cited_by_count": card.get("cited_by_count"),
        "source_type": card.get("source_type"),
        "spec_audit_status": card.get("spec_audit"),
        "tier": card.get("verification", {}).get("tier"),
        "adapter": card.get("verification", {}).get("adapter"),
        "verifier_repo": verifier_repo,
        "verifier_exists_on_disk": verifier_exists,
        "source_urls": [s.get("url") for s in card.get("sources", [])],
        "missing_spec_elements": [
            "falsifiable_mathematical_or_clinical_hypothesis",
            "standardized_public_dataset_or_registry_schema",
            "minimum_follow_up_horizon_36m_vs_6m",
            "corneal_bed_risk_stratification_vascularization_and_diabetic_neurotrophic",
            "patient_grouped_anti_leakage_split_rule",
            "machine_verifiable_pass_fail_thresholds",
        ],
    }


def simulate_keratoplasty_cohort(seed: int = SEED) -> dict[str, Any]:
    rng = random.Random(seed)
    n_patients = 1000
    records: list[dict[str, Any]] = []

    # 3 recipient corneal bed strata
    strata_specs = [
        ("low_risk_avascular", 0.55, 0.94, 0.86, 0.15),
        ("moderate_risk_partial_nv", 0.27, 0.86, 0.64, 0.45),
        ("high_risk_vascularized_neurotrophic", 0.18, 0.74, 0.31, 0.82),
    ]

    for pid in range(n_patients):
        # Patient-level latent frailty (shared across bilateral eyes)
        patient_frailty = rng.gauss(0.0, 0.85)
        u = rng.random()
        if u < strata_specs[0][1]:
            stratum, _, p6_base, p36_base, bio_mean = strata_specs[0]
        elif u < strata_specs[0][1] + strata_specs[1][1]:
            stratum, _, p6_base, p36_base, bio_mean = strata_specs[1]
        else:
            stratum, _, p6_base, p36_base, bio_mean = strata_specs[2]

        # 20% bilateral keratoplasty / repeat-graft eyes per patient
        n_eyes = 2 if rng.random() < 0.20 else 1
        for eye_idx in range(n_eyes):
            # Vascularization quadrants (0-4) and diabetic neurotrophic flag
            if stratum == "low_risk_avascular":
                nv_quads = 0
                diabetic_neurotrophic = 1 if rng.random() < 0.05 else 0
            elif stratum == "moderate_risk_partial_nv":
                nv_quads = rng.choice([1, 2])
                diabetic_neurotrophic = 1 if rng.random() < 0.20 else 0
            else:
                nv_quads = rng.choice([3, 4])
                diabetic_neurotrophic = 1 if rng.random() < 0.55 else 0

            # True 6-month clarity probability & 36-month graft survival probability
            logit_6m = math.log(p6_base / (1.0 - p6_base)) - 0.35 * patient_frailty
            logit_36m = (
                math.log(p36_base / (1.0 - p36_base))
                - 0.75 * patient_frailty
                - 0.25 * diabetic_neurotrophic
            )
            clear_6m = 1 if rng.random() < sigmoid(logit_6m) else 0
            # Survival at 36m requires surviving 6m as well (or regrafting)
            surv_36m = 1 if (clear_6m == 1 and rng.random() < sigmoid(logit_36m) / max(p6_base, 0.5)) else 0
            fail_36m = 1 - surv_36m

            # Patient-correlated noisy biomarker + early 6m postoperative score
            # (simulates what an eye-level leaky model can memorize via patient frailty)
            biomarker = bio_mean + 0.45 * patient_frailty + rng.gauss(0.0, 0.22)
            records.append(
                {
                    "patient_id": pid,
                    "eye_id": f"{pid}_{eye_idx}",
                    "stratum": stratum,
                    "nv_quads": nv_quads,
                    "diabetic_neurotrophic": diabetic_neurotrophic,
                    "patient_frailty": patient_frailty,
                    "biomarker": biomarker,
                    "clear_6m": clear_6m,
                    "surv_36m": surv_36m,
                    "fail_36m": fail_36m,
                }
            )

    # 1. Horizon truncation & bed-risk stratification metrics
    pooled_6m = sum(r["clear_6m"] for r in records) / len(records)
    pooled_36m = sum(r["surv_36m"] for r in records) / len(records)

    by_stratum: dict[str, dict[str, Any]] = {}
    for name, *_ in strata_specs:
        sub = [r for r in records if r["stratum"] == name]
        c6 = sum(r["clear_6m"] for r in sub) / len(sub)
        s36 = sum(r["surv_36m"] for r in sub) / len(sub)
        by_stratum[name] = {
            "n_eyes": len(sub),
            "clarity_6m_rate": round(c6, 4),
            "survival_36m_rate": round(s36, 4),
            "horizon_drop_pp": round((c6 - s36) * 100.0, 2),
        }

    # Case-mix shift simulation: tertiary center with 45% high-risk vascularized/neurotrophic
    weights_tertiary = {
        "low_risk_avascular": 0.30,
        "moderate_risk_partial_nv": 0.25,
        "high_risk_vascularized_neurotrophic": 0.45,
    }
    shifted_6m = sum(
        weights_tertiary[k] * by_stratum[k]["clarity_6m_rate"] for k in weights_tertiary
    )
    shifted_36m = sum(
        weights_tertiary[k] * by_stratum[k]["survival_36m_rate"] for k in weights_tertiary
    )

    # 2. Uncalibrated pooled risk score vs. subgroup calibration & FN rate
    # Naive pooled predictor uses only 6m clarity + coarse biomarker without bed-risk interaction
    pooled_fail_rate = sum(r["fail_36m"] for r in records) / len(records)
    y_true = [r["fail_36m"] for r in records]
    # Naive logistic score calibrated to pooled baseline
    y_prob_naive = [
        sigmoid(-1.35 + 1.10 * r["biomarker"] + 1.25 * (1 - r["clear_6m"]))
        for r in records
    ]
    y_pred_naive = [1 if p >= 0.5 else 0 for p in y_prob_naive]

    overall_acc = sum(int(yp == yt) for yp, yt in zip(y_pred_naive, y_true)) / len(y_true)
    overall_ece = compute_ece(y_true, y_prob_naive)

    hr_idx = [
        i
        for i, r in enumerate(records)
        if r["stratum"] == "high_risk_vascularized_neurotrophic"
    ]
    hr_y = [y_true[i] for i in hr_idx]
    hr_prob = [y_prob_naive[i] for i in hr_idx]
    hr_pred = [y_pred_naive[i] for i in hr_idx]
    hr_pos = sum(hr_y)
    hr_fn = sum(1 for yt, yp in zip(hr_y, hr_pred) if yt == 1 and yp == 0)
    hr_fnr = hr_fn / hr_pos if hr_pos else 0.0
    hr_ece = compute_ece(hr_y, hr_prob)

    # 3. Eye-level split leakage vs. patient-grouped split (5-fold)
    # A k-NN / patient-memorizing score on bilateral eyes inflates AUROC when
    # the contralateral eye is in the training fold.
    eye_indices = list(range(len(records)))
    rng.shuffle(eye_indices)
    n_folds = 5
    eye_fold_aurocs: list[float] = []
    for f in range(n_folds):
        test_set = set(eye_indices[f::n_folds])
        train_by_pid: dict[int, list[int]] = {}
        for idx, r in enumerate(records):
            if idx not in test_set:
                train_by_pid.setdefault(r["patient_id"], []).append(r["fail_36m"])

        test_y = []
        test_s = []
        for idx in sorted(test_set):
            r = records[idx]
            base_score = 0.55 * r["biomarker"] + 0.35 * (1 - r["clear_6m"])
            if r["patient_id"] in train_by_pid:
                # Contralateral eye outcome leaked into training fold (patient-memorization bias)
                leaked_mean = sum(train_by_pid[r["patient_id"]]) / len(
                    train_by_pid[r["patient_id"]]
                )
                score = base_score + 0.25 * (leaked_mean - 0.30)
            else:
                score = base_score
            test_y.append(r["fail_36m"])
            test_s.append(score)
        eye_fold_aurocs.append(compute_auroc(test_y, test_s))

    patient_ids = list(range(n_patients))
    rng.shuffle(patient_ids)
    pid_fold_aurocs: list[float] = []
    for f in range(n_folds):
        test_pids = set(patient_ids[f::n_folds])
        test_y = []
        test_s = []
        for r in records:
            if r["patient_id"] in test_pids:
                score = 0.55 * r["biomarker"] + 0.35 * (1 - r["clear_6m"])
                test_y.append(r["fail_36m"])
                test_s.append(score)
        pid_fold_aurocs.append(compute_auroc(test_y, test_s))

    mean_eye_auroc = sum(eye_fold_aurocs) / len(eye_fold_aurocs)
    mean_pid_auroc = sum(pid_fold_aurocs) / len(pid_fold_aurocs)

    return {
        "seed": seed,
        "cohort": {
            "n_patients": n_patients,
            "n_eyes": len(records),
            "bilateral_eye_fraction": round((len(records) - n_patients) / n_patients, 4),
        },
        "loophole_1_horizon_truncation": {
            "pooled_6m_clarity_rate": round(pooled_6m, 4),
            "pooled_36m_survival_rate": round(pooled_36m, 4),
            "pooled_horizon_drop_pp": round((pooled_6m - pooled_36m) * 100.0, 2),
            "by_bed_stratum": by_stratum,
        },
        "loophole_2_unstratified_case_mix_and_calibration": {
            "tertiary_shifted_6m_clarity": round(shifted_6m, 4),
            "tertiary_shifted_36m_survival": round(shifted_36m, 4),
            "naive_pooled_36m_failure_rate": round(pooled_fail_rate, 4),
            "naive_overall_accuracy": round(overall_acc, 4),
            "naive_overall_ece": round(overall_ece, 4),
            "high_risk_subgroup_false_negative_rate": round(hr_fnr, 4),
            "high_risk_subgroup_ece": round(hr_ece, 4),
        },
        "loophole_3_eye_vs_patient_split_leakage": {
            "eye_level_5fold_auroc": round(mean_eye_auroc, 4),
            "patient_grouped_5fold_auroc": round(mean_pid_auroc, 4),
            "auroc_leakage_inflation": round(mean_eye_auroc - mean_pid_auroc, 4),
        },
    }


def main() -> None:
    catalog_audit = audit_catalog_card()
    simulation = simulate_keratoplasty_cohort(seed=SEED)
    results = {
        "problem_id": PROBLEM_ID,
        "catalog_audit": catalog_audit,
        "simulation": simulation,
    }
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print(
        f"Pooled 6m clarity={simulation['loophole_1_horizon_truncation']['pooled_6m_clarity_rate']:.3f}, "
        f"36m survival={simulation['loophole_1_horizon_truncation']['pooled_36m_survival_rate']:.3f}"
    )
    hr = simulation["loophole_1_horizon_truncation"]["by_bed_stratum"][
        "high_risk_vascularized_neurotrophic"
    ]
    print(
        f"High-risk bed 6m clarity={hr['clarity_6m_rate']:.3f} -> "
        f"36m survival={hr['survival_36m_rate']:.3f} (drop={hr['horizon_drop_pp']} pp)"
    )
    l2 = simulation["loophole_2_unstratified_case_mix_and_calibration"]
    print(
        f"Naive overall acc={l2['naive_overall_accuracy']:.3f}, "
        f"high-risk FNR={l2['high_risk_subgroup_false_negative_rate']:.3f}, "
        f"high-risk ECE={l2['high_risk_subgroup_ece']:.3f}"
    )
    l3 = simulation["loophole_3_eye_vs_patient_split_leakage"]
    print(
        f"Eye-level AUROC={l3['eye_level_5fold_auroc']:.3f} vs "
        f"Patient-grouped AUROC={l3['patient_grouped_5fold_auroc']:.3f}"
    )


if __name__ == "__main__":
    main()
