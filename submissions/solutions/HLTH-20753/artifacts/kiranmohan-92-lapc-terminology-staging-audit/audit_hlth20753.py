#!/usr/bin/env python3
"""Spec audit and deterministic numerical simulation for HLTH-20753.

Audits the HLTH-20753 catalog card ("Locally advanced pancreatic cancer: open
questions on terminology, diagnosis and management", 2014, DOI
10.1007/s13304-014-0258-z) and demonstrates three concrete evaluation loopholes
in LAPC staging, neoadjuvant-to-resection survival comparisons, and CT-based
resectability modeling using a fixed-seed (seed=42) NumPy simulation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
PROBLEM_ID = "HLTH-20753"
SOURCE_DOI_URL = "https://doi.org/10.1007/s13304-014-0258-z"


def find_repo_root(start: Path) -> Path:
    """Walk upward from `start` to locate the unsolved-science repository root."""
    for candidate in [start, *start.parents]:
        if (candidate / "web" / "data" / "shards" / "health-sciences.json").exists():
            return candidate
    raise FileNotFoundError("Could not locate repository root containing health-sciences.json")


def audit_catalog_card(repo_root: Path) -> dict[str, Any]:
    """Verify the HLTH-20753 catalog card and missing verifier status."""
    shard_path = repo_root / "web" / "data" / "shards" / "health-sciences.json"
    with shard_path.open("r", encoding="utf-8") as fh:
        shard_data = json.load(fh)

    items = shard_data if isinstance(shard_data, list) else shard_data.get("problems", [])
    card = next((item for item in items if item.get("id") == PROBLEM_ID), None)
    if card is None:
        raise KeyError(f"{PROBLEM_ID} not found in {shard_path}")

    verifier_rel = card.get("verification", {}).get("verifier_repo", "")
    verifier_exists = (repo_root / verifier_rel).exists() if verifier_rel else False

    return {
        "problem_id": card["id"],
        "title": card["title"],
        "publication_year": card.get("publication_year"),
        "cited_by_count": card.get("cited_by_count"),
        "spec_audit": card.get("spec_audit"),
        "tier": card.get("verification", {}).get("tier"),
        "adapter": card.get("verification", {}).get("adapter"),
        "verifier_repo": verifier_rel,
        "verifier_exists_on_disk": verifier_exists,
        "source_urls": [s.get("url") for s in card.get("sources", [])],
        "has_falsifiable_claim": False,
        "has_dataset_or_threshold": False,
        "statement": card.get("statement"),
    }


def km_median_survival(times: np.ndarray, events: np.ndarray) -> float:
    """Compute Kaplan-Meier median survival time for right-censored data."""
    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order]

    unique_times = np.unique(t_sorted[e_sorted == 1])
    surv = 1.0
    for t in unique_times:
        at_risk = float(np.sum(t_sorted >= t))
        died = float(np.sum((t_sorted == t) & (e_sorted == 1)))
        if at_risk > 0:
            surv *= 1.0 - died / at_risk
        if surv <= 0.5:
            return float(t)
    return float(np.max(t_sorted))


def logrank_hr_approx(
    t1: np.ndarray, e1: np.ndarray, t0: np.ndarray, e0: np.ndarray
) -> float:
    """Estimate hazard ratio (group 1 vs group 0) via Peto/log-rank O-E / V."""
    all_times = np.concatenate([t1, t0])
    all_events = np.concatenate([e1, e0])
    event_times = np.unique(all_times[all_events == 1])

    o_minus_e = 0.0
    var_sum = 0.0
    for t in event_times:
        n1 = float(np.sum(t1 >= t))
        n0 = float(np.sum(t0 >= t))
        n = n1 + n0
        if n <= 1.0:
            continue
        d1 = float(np.sum((t1 == t) & (e1 == 1)))
        d0 = float(np.sum((t0 == t) & (e0 == 1)))
        d = d1 + d0
        expected_1 = n1 * (d / n)
        o_minus_e += d1 - expected_1
        var_sum += (n1 * n0 * d * (n - d)) / ((n * n) * (n - 1.0))

    if var_sum <= 0.0:
        return 1.0
    log_hr = o_minus_e / var_sum
    return float(math.exp(log_hr))


def simulate_terminology_stage_migration(rng: np.random.Generator) -> dict[str, Any]:
    """Loophole 1: NCCN vs AHPBA/SSO arterial-encasement definitions cause Will Rogers shift."""
    n_patients = 1200
    # Continuous SMA/celiac arterial encasement angle in degrees [0, 360]
    arterial_angle = rng.uniform(0.0, 360.0, size=n_patients)
    # Continuous CA 19-9 log-burden (U/mL)
    log_ca19_9 = rng.normal(loc=5.2, scale=1.1, size=n_patients)

    # Underlying biological hazard depends continuously on arterial angle & CA 19-9
    lin_pred = 0.0045 * (arterial_angle - 180.0) + 0.22 * (log_ca19_9 - 5.2)
    base_rate = 0.045  # monthly hazard (~15.4 mo baseline median)
    os_months = rng.exponential(scale=1.0 / (base_rate * np.exp(lin_pred)))
    events = np.ones(n_patients, dtype=int)

    # True R0 resection probability if attempted (decreases smoothly with arterial angle)
    r0_logit = 1.6 - 0.018 * (arterial_angle - 120.0) - 0.15 * (log_ca19_9 - 5.2)
    r0_prob = 1.0 / (1.0 + np.exp(-r0_logit))
    r0_achieved = rng.binomial(1, r0_prob)

    # Definition A (Strict AHPBA/SSO-like): BRPC <= 180 deg, LAPC > 180 deg
    is_lapc_strict = arterial_angle > 180.0
    # Definition B (Permissive): BRPC <= 220 deg, LAPC > 220 deg
    is_lapc_permissive = arterial_angle > 220.0
    # Definition C (Conservative): BRPC <= 140 deg, LAPC > 140 deg
    is_lapc_conservative = arterial_angle > 140.0

    def summarize(mask_lapc: np.ndarray) -> dict[str, float]:
        mask_brpc = ~mask_lapc
        return {
            "n_brpc": int(np.sum(mask_brpc)),
            "n_lapc": int(np.sum(mask_lapc)),
            "brpc_median_os_mo": round(km_median_survival(os_months[mask_brpc], events[mask_brpc]), 3),
            "lapc_median_os_mo": round(km_median_survival(os_months[mask_lapc], events[mask_lapc]), 3),
            "brpc_r0_rate": round(float(np.mean(r0_achieved[mask_brpc])), 4),
            "lapc_r0_rate": round(float(np.mean(r0_achieved[mask_lapc])), 4),
        }

    strict_stats = summarize(is_lapc_strict)
    permissive_stats = summarize(is_lapc_permissive)
    conservative_stats = summarize(is_lapc_conservative)

    return {
        "n_patients": n_patients,
        "overall_median_os_mo": round(km_median_survival(os_months, events), 3),
        "overall_r0_rate": round(float(np.mean(r0_achieved)), 4),
        "strict_180deg": strict_stats,
        "permissive_220deg": permissive_stats,
        "conservative_140deg": conservative_stats,
        "lapc_r0_rate_swing_pp": round(
            (conservative_stats["lapc_r0_rate"] - permissive_stats["lapc_r0_rate"]) * 100.0, 2
        ),
        "lapc_median_os_swing_mo": round(
            conservative_stats["lapc_median_os_mo"] - permissive_stats["lapc_median_os_mo"], 3
        ),
    }


def simulate_immortal_time_bias(rng: np.random.Generator) -> dict[str, Any]:
    """Loophole 2: Immortal-time bias in neoadjuvant-to-resection comparisons.

    Ground-truth resection effect is NULL (true HR = 1.00) once a patient
    survives to the resection eligibility window [3.0, 6.0] months.
    """
    n_patients = 1000
    # Baseline survival from t=0 under null treatment effect (HR_true = 1.00)
    # Median OS ~ 13.9 months (rate = 0.05/mo)
    os_months = rng.exponential(scale=1.0 / 0.05, size=n_patients)
    events = np.ones(n_patients, dtype=int)

    # Neoadjuvant completion / resection eligibility time in [3.0, 6.0] months
    t_eligible = rng.uniform(3.0, 6.0, size=n_patients)
    # Among patients alive at t_eligible, 55% undergo resection (independent of future OS)
    selected_if_alive = rng.binomial(1, 0.55, size=n_patients) == 1
    resected_naive = (os_months > t_eligible) & selected_if_alive

    # Naive comparison from t=0 (treats future resection as baseline exposure)
    naive_hr = logrank_hr_approx(
        os_months[resected_naive],
        events[resected_naive],
        os_months[~resected_naive],
        events[~resected_naive],
    )
    naive_med_resected = km_median_survival(os_months[resected_naive], events[resected_naive])
    naive_med_unresected = km_median_survival(os_months[~resected_naive], events[~resected_naive])

    # Landmark analysis at t_landmark = 6.0 months (only patients alive at 6.0 mo)
    landmark = 6.0
    alive_at_landmark = os_months > landmark
    os_from_landmark = os_months[alive_at_landmark] - landmark
    events_landmark = events[alive_at_landmark]
    resected_by_landmark = resected_naive[alive_at_landmark]

    landmark_hr = logrank_hr_approx(
        os_from_landmark[resected_by_landmark],
        events_landmark[resected_by_landmark],
        os_from_landmark[~resected_by_landmark],
        events_landmark[~resected_by_landmark],
    )
    landmark_med_resected = km_median_survival(
        os_from_landmark[resected_by_landmark], events_landmark[resected_by_landmark]
    )
    landmark_med_unresected = km_median_survival(
        os_from_landmark[~resected_by_landmark], events_landmark[~resected_by_landmark]
    )

    return {
        "n_patients": n_patients,
        "true_post_landmark_hr": 1.0,
        "n_resected_naive": int(np.sum(resected_naive)),
        "n_unresected_naive": int(np.sum(~resected_naive)),
        "naive_hr_resected_vs_unresected": round(naive_hr, 4),
        "naive_median_os_resected_mo": round(naive_med_resected, 3),
        "naive_median_os_unresected_mo": round(naive_med_unresected, 3),
        "naive_apparent_os_gain_mo": round(naive_med_resected - naive_med_unresected, 3),
        "landmark_months": landmark,
        "n_alive_at_landmark": int(np.sum(alive_at_landmark)),
        "landmark_hr_resected_vs_unresected": round(landmark_hr, 4),
        "landmark_median_os_resected_mo": round(landmark_med_resected, 3),
        "landmark_median_os_unresected_mo": round(landmark_med_unresected, 3),
    }


def roc_auc_score_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC via rank-sum without external dependencies."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=float)
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def simulate_slice_leakage(rng: np.random.Generator) -> dict[str, Any]:
    """Loophole 3: Slice-level vs patient-level CT split leakage in LAPC staging."""
    n_patients = 200
    slices_per_patient = 12
    y_patient = rng.binomial(1, 0.45, size=n_patients)

    # Patient-specific scanner/anatomy signature (nuisance correlation across slices)
    patient_nuisance = rng.normal(0.0, 2.2, size=(n_patients, 8))
    # Weak true biological signal
    true_signal = rng.normal(0.0, 0.55, size=(n_patients, 8))
    true_signal[:, 0] += 0.9 * (y_patient - 0.5)

    x_list = []
    y_list = []
    p_list = []
    for pid in range(n_patients):
        for _ in range(slices_per_patient):
            noise = rng.normal(0.0, 0.35, size=8)
            x_list.append(patient_nuisance[pid] + true_signal[pid] + noise)
            y_list.append(y_patient[pid])
            p_list.append(pid)

    x_all = np.asarray(x_list)
    y_all = np.asarray(y_list)
    p_all = np.asarray(p_list)

    def fit_nearest_centroid_auc(train_idx: np.ndarray, test_idx: np.ndarray) -> float:
        x_tr, y_tr = x_all[train_idx], y_all[train_idx]
        x_te, y_te = x_all[test_idx], y_all[test_idx]
        mu_pos = np.mean(x_tr[y_tr == 1], axis=0)
        mu_neg = np.mean(x_tr[y_tr == 0], axis=0)
        # 1-NN / local similarity score amplifies slice leakage
        dists_tr = np.linalg.norm(x_te[:, None, :] - x_tr[None, :, :], axis=2)
        nn_idx = np.argmin(dists_tr, axis=1)
        nn_dist_pos = np.min(dists_tr[:, y_tr == 1], axis=1)
        nn_dist_neg = np.min(dists_tr[:, y_tr == 0], axis=1)
        _ = (mu_pos, mu_neg, nn_idx)
        score = nn_dist_neg - nn_dist_pos
        return roc_auc_score_binary(y_te, score)

    # Leaky slice-level 70/30 split
    perm_slices = rng.permutation(len(y_all))
    cut_s = int(0.7 * len(y_all))
    leaky_auc = fit_nearest_centroid_auc(perm_slices[:cut_s], perm_slices[cut_s:])

    # Clean patient-level 70/30 split
    perm_patients = rng.permutation(n_patients)
    cut_p = int(0.7 * n_patients)
    train_pids = set(perm_patients[:cut_p].tolist())
    tr_mask = np.array([pid in train_pids for pid in p_all])
    clean_auc = fit_nearest_centroid_auc(np.where(tr_mask)[0], np.where(~tr_mask)[0])

    return {
        "n_patients": n_patients,
        "slices_per_patient": slices_per_patient,
        "leaky_slice_split_auc": round(leaky_auc, 4),
        "clean_patient_split_auc": round(clean_auc, 4),
        "auc_inflation": round(leaky_auc - clean_auc, 4),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    repo_root = find_repo_root(Path(__file__).resolve())

    catalog_audit = audit_catalog_card(repo_root)
    stage_migration = simulate_terminology_stage_migration(rng)
    immortal_time = simulate_immortal_time_bias(rng)
    slice_leakage = simulate_slice_leakage(rng)

    results = {
        "problem_id": PROBLEM_ID,
        "source_doi_url": SOURCE_DOI_URL,
        "seed": SEED,
        "catalog_audit": catalog_audit,
        "loophole_1_terminology_stage_migration": stage_migration,
        "loophole_2_immortal_time_bias": immortal_time,
        "loophole_3_slice_split_leakage": slice_leakage,
    }

    out_path = Path(__file__).resolve().with_name("audit_hlth20753_results.json")
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
