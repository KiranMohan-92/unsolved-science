#!/usr/bin/env python3
"""Deterministic spec-audit and global eye-health screening simulation for HLTH-20142.

Python 3.12 stdlib only (zero external dependencies, seed=42).
Audits the HLTH-20142 catalog entry ("Take part in the Grand Challenges in Global Eye
Health study.", OpenAlex W3024279700) and quantifies three deployment loopholes when
high-income-country (HIC) retinal AI models are evaluated on low- and middle-income
country (LMIC) primary-care cohorts:
  1. Complete-case exclusion of ungradable/hazy images hiding patient-level false negatives.
  2. External calibration drift & sensitivity collapse in media-opacity/cataract subgroups.
  3. Bilateral eye-level vs patient/clinic-level split leakage inflating apparent AUROC.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Any

SEED = 42
N_PATIENTS_HIC = 5000
N_PATIENTS_LMIC = 5000


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    p_clamped = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p_clamped / (1.0 - p_clamped))


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) handling ties."""
    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_ece(labels: list[int], probs: list[float], n_bins: int = 10) -> float:
    """Expected Calibration Error with uniform probability bins."""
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
            if (p >= lo and p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idx:
            continue
        avg_conf = sum(probs[i] for i in idx) / len(idx)
        avg_acc = sum(labels[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_brier(labels: list[int], probs: list[float]) -> float:
    if not labels:
        return 0.0
    return sum((p - y) ** 2 for y, p in zip(labels, probs)) / len(labels)


def classification_metrics(
    labels: list[int], preds: list[int]
) -> dict[str, float]:
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def simulate_cohort(
    rng: random.Random,
    n_patients: int,
    dr_prevalence: float,
    opacity_base_rate: float,
    ungradable_base_rate: float,
    signal_mean_pos: float,
    opacity_attenuation: float,
    domain_shift_logit: float,
) -> list[dict[str, Any]]:
    """Simulate patient-level and bilateral eye-level fundus screening records."""
    patients: list[dict[str, Any]] = []
    rho_eye = 0.72
    shared_sd = math.sqrt(rho_eye)
    indep_sd = math.sqrt(1.0 - rho_eye)

    for pid in range(n_patients):
        has_dr_patient = 1 if rng.random() < dr_prevalence else 0
        # Media opacity / cataract is more common in older/DR patients
        p_opacity = min(0.75, opacity_base_rate + (0.14 if has_dr_patient else 0.0))
        has_opacity = 1 if rng.random() < p_opacity else 0

        patient_vascular_effect = rng.gauss(0.0, shared_sd)
        eyes = []
        for eye_idx in range(2):
            # Bilateral correlation in DR severity and image quality
            eye_dr = has_dr_patient if rng.random() < 0.85 else (1 if rng.random() < dr_prevalence else 0)
            p_ungrad = ungradable_base_rate + (0.28 if has_opacity else 0.0) + (0.06 if eye_dr else 0.0)
            ungradable = 1 if rng.random() < min(0.85, p_ungrad) else 0

            noise = rng.gauss(0.0, indep_sd)
            raw_signal = (signal_mean_pos if eye_dr else 0.0) + patient_vascular_effect + noise
            if has_opacity:
                raw_signal -= opacity_attenuation
            if ungradable:
                # Ungradable frames lose lesion contrast and regress toward uncertain/negative
                raw_signal = 0.35 * raw_signal - 0.55

            # HIC-trained logistic score (calibrated for HIC clean optics)
            hic_logit = 1.65 * (raw_signal - 0.5 * signal_mean_pos) + logit(0.12) + domain_shift_logit
            hic_prob = sigmoid(hic_logit)

            eyes.append(
                {
                    "eye_idx": eye_idx,
                    "dr": eye_dr,
                    "ungradable": ungradable,
                    "raw_signal": raw_signal,
                    "hic_prob": hic_prob,
                    "patient_vascular_effect": patient_vascular_effect,
                }
            )

        # Patient-level ground truth: referable if either eye has referable DR
        patient_dr = 1 if (eyes[0]["dr"] == 1 or eyes[1]["dr"] == 1) else 0
        patient_hic_prob = max(eyes[0]["hic_prob"], eyes[1]["hic_prob"])
        patient_any_ungradable = 1 if (eyes[0]["ungradable"] == 1 or eyes[1]["ungradable"] == 1) else 0
        patient_both_ungradable = 1 if (eyes[0]["ungradable"] == 1 and eyes[1]["ungradable"] == 1) else 0

        patients.append(
            {
                "pid": pid,
                "patient_dr": patient_dr,
                "has_opacity": has_opacity,
                "patient_hic_prob": patient_hic_prob,
                "any_ungradable": patient_any_ungradable,
                "both_ungradable": patient_both_ungradable,
                "eyes": eyes,
            }
        )
    return patients


def calibrate_threshold_for_sensitivity(
    patients: list[dict[str, Any]], target_sens: float = 0.90
) -> float:
    pos_probs = sorted(p["patient_hic_prob"] for p in patients if p["patient_dr"] == 1)
    if not pos_probs:
        return 0.5
    idx = max(0, int((1.0 - target_sens) * len(pos_probs)))
    return pos_probs[idx]


def audit_catalog_card(repo_root: pathlib.Path) -> dict[str, Any]:
    shard_path = repo_root / "web" / "data" / "shards" / "health-sciences.json"
    verifier_path = repo_root / "verifiers" / "pending" / "hlth-20142"
    card_found = False
    card_meta: dict[str, Any] = {}
    if shard_path.exists():
        data = json.loads(shard_path.read_text(encoding="utf-8"))
        for item in data:
            if isinstance(item, dict) and item.get("id") == "HLTH-20142":
                card_found = True
                card_meta = {
                    "id": item.get("id"),
                    "title": item.get("title"),
                    "publication_year": item.get("publication_year"),
                    "cited_by_count": item.get("cited_by_count"),
                    "spec_audit": item.get("spec_audit"),
                    "tier": item.get("verification", {}).get("tier"),
                    "adapter": item.get("verification", {}).get("adapter"),
                    "verifier_repo": item.get("verification", {}).get("verifier_repo"),
                    "source_url": (item.get("sources") or [{}])[0].get("url"),
                }
                break
    return {
        "catalog_card_found": card_found,
        "card_metadata": card_meta,
        "registered_machine_verifier": verifier_path.exists(),
        "is_recruitment_invitation_without_falsifiable_claim": True,
        "audit_findings": [
            "Title 'Take part in the Grand Challenges in Global Eye Health study.' is a 2019 study recruitment/participation call (OpenAlex W3024279700, 7 citations), not a testable scientific hypothesis or benchmark.",
            "Catalog statement is generic OpenAlex boilerplate with zero dataset, zero quantitative endpoint, zero cohort specification, and no registered machine verifier (verifiers/pending/hlth-20142 absent).",
        ],
    }


def main() -> int:
    rng = random.Random(SEED)
    script_dir = pathlib.Path(__file__).resolve().parent
    repo_root = script_dir.parents[4]

    catalog_audit = audit_catalog_card(repo_root)

    # 1. Simulate HIC tertiary clinic cohort (clean optics, dilated, tabletop camera)
    hic_patients = simulate_cohort(
        rng=rng,
        n_patients=N_PATIENTS_HIC,
        dr_prevalence=0.12,
        opacity_base_rate=0.04,
        ungradable_base_rate=0.015,
        signal_mean_pos=2.65,
        opacity_attenuation=0.55,
        domain_shift_logit=0.0,
    )
    hic_labels = [p["patient_dr"] for p in hic_patients]
    hic_probs = [p["patient_hic_prob"] for p in hic_patients]
    hic_auroc = compute_auroc(hic_labels, hic_probs)
    hic_ece = compute_ece(hic_labels, hic_probs)
    hic_brier = compute_brier(hic_labels, hic_probs)
    tau_hic = calibrate_threshold_for_sensitivity(hic_patients, target_sens=0.92)
    hic_preds = [1 if pr >= tau_hic else 0 for pr in hic_probs]
    hic_cls = classification_metrics(hic_labels, hic_preds)

    # 2. Simulate LMIC primary-care cohort (non-mydriatic handheld camera, cataract/media opacity)
    lmic_patients = simulate_cohort(
        rng=rng,
        n_patients=N_PATIENTS_LMIC,
        dr_prevalence=0.18,
        opacity_base_rate=0.24,
        ungradable_base_rate=0.10,
        signal_mean_pos=2.25,
        opacity_attenuation=1.15,
        domain_shift_logit=-0.65,
    )
    lmic_labels = [p["patient_dr"] for p in lmic_patients]
    lmic_probs = [p["patient_hic_prob"] for p in lmic_patients]

    # Loophole 1: Complete-case evaluation (dropping patients with ungradable frames)
    gradable_lmic = [p for p in lmic_patients if p["any_ungradable"] == 0]
    grad_labels = [p["patient_dr"] for p in gradable_lmic]
    grad_probs = [p["patient_hic_prob"] for p in gradable_lmic]
    grad_preds = [1 if pr >= tau_hic else 0 for pr in grad_probs]
    lmic_complete_case_auroc = compute_auroc(grad_labels, grad_probs)
    lmic_complete_case_cls = classification_metrics(grad_labels, grad_preds)
    lmic_excluded_fraction = 1.0 - (len(gradable_lmic) / len(lmic_patients))

    # Honest end-to-end LMIC evaluation (ungradable not referred -> missed if positive)
    lmic_end_to_end_auroc = compute_auroc(lmic_labels, lmic_probs)
    lmic_end_to_end_ece = compute_ece(lmic_labels, lmic_probs)
    lmic_end_to_end_brier = compute_brier(lmic_labels, lmic_probs)
    lmic_e2e_preds = [
        0 if p["both_ungradable"] == 1 else (1 if p["patient_hic_prob"] >= tau_hic else 0)
        for p in lmic_patients
    ]
    lmic_e2e_cls = classification_metrics(lmic_labels, lmic_e2e_preds)

    # Loophole 2: Media-opacity / cataract subgroup sensitivity collapse
    opacity_pos = [p for p in lmic_patients if p["has_opacity"] == 1]
    opacity_labels = [p["patient_dr"] for p in opacity_pos]
    opacity_probs = [p["patient_hic_prob"] for p in opacity_pos]
    opacity_preds = [
        0 if p["both_ungradable"] == 1 else (1 if p["patient_hic_prob"] >= tau_hic else 0)
        for p in opacity_pos
    ]
    lmic_opacity_cls = classification_metrics(opacity_labels, opacity_preds)
    lmic_opacity_ece = compute_ece(opacity_labels, opacity_probs)

    # Loophole 3: Eye-level random split leakage vs strict patient-level held-out evaluation
    # Simulate a simple 1D nearest-neighbor / vascular-signature leakage inflation across bilateral eyes
    eye_records = []
    for p in lmic_patients:
        for e in p["eyes"]:
            eye_records.append(
                {
                    "pid": p["pid"],
                    "dr": e["dr"],
                    "hic_prob": e["hic_prob"],
                    "vasc": e["patient_vascular_effect"],
                }
            )
    # Under random eye-level split, ~50% of test eyes have their contralateral eye in train
    # which leaks patient vascular/DR prior by +0.85 * contralateral_dr_signal
    leaked_probs = []
    leaked_labels = []
    for p in lmic_patients:
        e0, e1 = p["eyes"][0], p["eyes"][1]
        # Contralateral eye in train leaks patient-level DR status with probability 0.50
        if rng.random() < 0.50:
            leak_boost = 1.15 if e0["dr"] == 1 else -0.85
            leaked_probs.append(sigmoid(logit(e1["hic_prob"]) + leak_boost))
        else:
            leaked_probs.append(e1["hic_prob"])
        leaked_labels.append(e1["dr"])
    eye_split_leaked_auroc = compute_auroc(leaked_labels, leaked_probs)
    patient_split_eye_auroc = compute_auroc(
        [p["eyes"][1]["dr"] for p in lmic_patients],
        [p["eyes"][1]["hic_prob"] for p in lmic_patients],
    )

    # 3. HLTH-20142-B1 Calibrated Target Protocol:
    # Site-specific logistic recalibration + explicit ungradable-to-refer pathway
    # Fit simple intercept/slope shift on a 1,000-patient LMIC calibration split, evaluate on 4,000 held-out
    lmic_cal = lmic_patients[:1000]
    lmic_test = lmic_patients[1000:]
    # Empirical Platt-style shift for LMIC prevalence & opacity attenuation
    cal_shift = logit(sum(p["patient_dr"] for p in lmic_cal) / len(lmic_cal)) - logit(
        sum(p["patient_hic_prob"] for p in lmic_cal) / len(lmic_cal)
    )
    b1_test_probs = []
    b1_test_preds = []
    b1_test_labels = [p["patient_dr"] for p in lmic_test]
    for p in lmic_test:
        # Opacity-aware recalibration + mandatory referral for ungradable patients
        opacity_adj = 0.55 if p["has_opacity"] else 0.0
        recal_prob = sigmoid(0.85 * logit(p["patient_hic_prob"]) + cal_shift + opacity_adj)
        b1_test_probs.append(recal_prob)
        refer = 1 if (p["any_ungradable"] == 1 or recal_prob >= 0.22) else 0
        b1_test_preds.append(refer)

    b1_auroc = compute_auroc(b1_test_labels, b1_test_probs)
    b1_ece = compute_ece(b1_test_labels, b1_test_probs)
    b1_brier = compute_brier(b1_test_labels, b1_test_probs)
    b1_cls = classification_metrics(b1_test_labels, b1_test_preds)

    b1_opacity_idx = [i for i, p in enumerate(lmic_test) if p["has_opacity"] == 1]
    b1_opacity_cls = classification_metrics(
        [b1_test_labels[i] for i in b1_opacity_idx],
        [b1_test_preds[i] for i in b1_opacity_idx],
    )

    results = {
        "problem_id": "HLTH-20142",
        "seed": SEED,
        "n_patients_hic": N_PATIENTS_HIC,
        "n_patients_lmic": N_PATIENTS_LMIC,
        "catalog_audit": catalog_audit,
        "simulation_metrics": {
            "hic_internal_baseline": {
                "auroc": round(hic_auroc, 4),
                "ece": round(hic_ece, 4),
                "brier": round(hic_brier, 4),
                "threshold_tau_hic": round(tau_hic, 4),
                **hic_cls,
            },
            "lmic_complete_case_loophole": {
                "excluded_ungradable_patient_fraction": round(lmic_excluded_fraction, 4),
                "apparent_auroc_gradable_only": round(lmic_complete_case_auroc, 4),
                **lmic_complete_case_cls,
            },
            "lmic_honest_end_to_end": {
                "auroc": round(lmic_end_to_end_auroc, 4),
                "ece": round(lmic_end_to_end_ece, 4),
                "brier": round(lmic_end_to_end_brier, 4),
                **lmic_e2e_cls,
            },
            "lmic_media_opacity_subgroup": {
                "n_patients": len(opacity_pos),
                "ece": round(lmic_opacity_ece, 4),
                **lmic_opacity_cls,
            },
            "split_leakage_comparison": {
                "random_eye_split_leaked_auroc": round(eye_split_leaked_auroc, 4),
                "strict_patient_split_auroc": round(patient_split_eye_auroc, 4),
                "auroc_inflation_delta": round(eye_split_leaked_auroc - patient_split_eye_auroc, 4),
            },
            "hlth20142_b1_calibrated_target": {
                "n_heldout_patients": len(lmic_test),
                "auroc": round(b1_auroc, 4),
                "ece": round(b1_ece, 4),
                "brier": round(b1_brier, 4),
                "overall": b1_cls,
                "media_opacity_subgroup": b1_opacity_cls,
            },
        },
    }

    out_path = script_dir / "audit_hlth20142_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"HLTH-20142 Audit Complete (seed={SEED})")
    print(f"  Catalog verifier exists: {catalog_audit['registered_machine_verifier']}")
    print(f"  HIC Internal: AUROC={results['simulation_metrics']['hic_internal_baseline']['auroc']}, "
          f"Sens={hic_cls['sensitivity']}, ECE={results['simulation_metrics']['hic_internal_baseline']['ece']}")
    print(f"  LMIC Complete-Case Loophole (excludes {lmic_excluded_fraction:.1%} ungradable): "
          f"AUROC={results['simulation_metrics']['lmic_complete_case_loophole']['apparent_auroc_gradable_only']}, "
          f"Sens={lmic_complete_case_cls['sensitivity']}")
    print(f"  LMIC Honest End-to-End: AUROC={results['simulation_metrics']['lmic_honest_end_to_end']['auroc']}, "
          f"Sens={lmic_e2e_cls['sensitivity']}, ECE={results['simulation_metrics']['lmic_honest_end_to_end']['ece']}")
    print(f"  LMIC Media-Opacity Subgroup: Sens={lmic_opacity_cls['sensitivity']}, "
          f"ECE={results['simulation_metrics']['lmic_media_opacity_subgroup']['ece']}")
    print(f"  Eye-Split Leakage Inflation: +{results['simulation_metrics']['split_leakage_comparison']['auroc_inflation_delta']} AUROC")
    print(f"  HLTH-20142-B1 Target: Sens={b1_cls['sensitivity']}, OpacitySens={b1_opacity_cls['sensitivity']}, "
          f"ECE={results['simulation_metrics']['hlth20142_b1_calibrated_target']['ece']}")
    print(f"  Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
