"""Deterministic spec-audit & loophole simulation for HLTH-20023.

Problem: HLTH-20023 — Open Problems Identified for NETRA: a Vision Rehabilitation
Research Project (IJCTE 2013, DOI: 10.7763/ijcte.2013.v5.652).

This script:
1. Audits the catalog card metadata for underspecification (2013 pre-smartphone-AR/VLM
   project stub, missing verifier, no dataset/metric/threshold).
2. Runs a deterministic (seed=42) numerical simulation demonstrating three concrete
   evaluation loopholes in vision-rehabilitation & refractive-screening benchmarks:
   - Loophole A: Bright-room high-contrast synthetic accuracy masking low-light,
     glare, and handheld motion-blur failure.
   - Loophole B: Calibration drift and elevated false-negative referral rates across
     high-myopia/astigmatism, diabetic retinopathy, and low-vision/cataract cohorts.
   - Loophole C: Frame-level vs. subject-disjoint split leakage and real-time AR
     latency budget violations.
3. Saves structured metrics to `audit_hlth20023_results.json` beside this script.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

SEED = 42
PROBLEM_ID = "HLTH-20023"
DOI_URL = "https://doi.org/10.7763/ijcte.2013.v5.652"


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_ece(probs: list[float], labels: list[int], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, p in enumerate(probs)
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(labels[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return ece


def simulate_environmental_regimes(rng: random.Random) -> dict[str, Any]:
    """Loophole A: Bright-room synthetic test masking low-light/glare/motion-blur failure."""
    regimes = [
        {"name": "bright_high_contrast", "n": 300, "bias": 0.05, "sigma": 0.28, "latency_ms": 22.0},
        {"name": "low_light_mesopic", "n": 300, "bias": 0.55, "sigma": 0.72, "latency_ms": 38.0},
        {"name": "backlit_glare", "n": 300, "bias": 0.78, "sigma": 0.88, "latency_ms": 41.0},
        {"name": "handheld_motion_blur", "n": 300, "bias": 0.92, "sigma": 0.95, "latency_ms": 49.0},
    ]
    # Clinical pass criterion for refractive screening: |pred - true| <= 0.50 D
    tolerance_d = 0.50
    per_regime: dict[str, Any] = {}
    all_abs_err: list[float] = []
    all_pass: list[int] = []

    for reg in regimes:
        abs_errs: list[float] = []
        passes: list[int] = []
        latencies: list[float] = []
        for _ in range(reg["n"]):
            true_se = rng.uniform(-6.0, 3.0)
            noise = rng.gauss(reg["bias"] * (1.0 + 0.08 * abs(true_se)), reg["sigma"])
            pred_se = true_se + noise
            err = abs(pred_se - true_se)
            abs_errs.append(err)
            passes.append(1 if err <= tolerance_d else 0)
            latencies.append(max(8.0, reg["latency_ms"] + rng.gauss(0.0, 4.5)))

        lat_sorted = sorted(latencies)
        p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
        per_regime[reg["name"]] = {
            "n_trials": reg["n"],
            "mae_diopters": round(statistics.mean(abs_errs), 4),
            "within_0_50D_accuracy": round(sum(passes) / len(passes), 4),
            "p95_latency_ms": round(lat_sorted[p95_idx], 2),
        }
        all_abs_err.extend(abs_errs)
        all_pass.extend(passes)

    return {
        "tolerance_diopters": tolerance_d,
        "pooled_mae_diopters": round(statistics.mean(all_abs_err), 4),
        "pooled_accuracy": round(sum(all_pass) / len(all_pass), 4),
        "per_regime": per_regime,
        "bright_vs_worst_accuracy_gap": round(
            per_regime["bright_high_contrast"]["within_0_50D_accuracy"]
            - min(r["within_0_50D_accuracy"] for r in per_regime.values()),
            4,
        ),
    }


def simulate_cohort_calibration_drift(rng: random.Random) -> dict[str, Any]:
    """Loophole B: Calibration drift & false-negative referral across clinical cohorts."""
    cohorts = [
        {"name": "emmetropic_mild_myopia", "n": 350, "drift": 0.04, "sigma": 0.25, "logit_shift": 0.05},
        {"name": "high_myopia_astigmatism", "n": 250, "drift": 0.68, "sigma": 0.62, "logit_shift": -0.85},
        {"name": "diabetic_retinopathy_dme", "n": 200, "drift": 0.95, "sigma": 0.78, "logit_shift": -1.25},
        {"name": "low_vision_cataract", "n": 200, "drift": 1.15, "sigma": 0.85, "logit_shift": -1.45},
    ]
    referral_threshold_d = 1.00
    per_cohort: dict[str, Any] = {}
    pooled_probs: list[float] = []
    pooled_labels: list[int] = []
    pooled_errs: list[float] = []

    for c in cohorts:
        abs_errs: list[float] = []
        probs: list[float] = []
        labels: list[int] = []
        fn_count = 0
        pos_count = 0

        for _ in range(c["n"]):
            # True refractive/visual deficit severity in diopters-equivalent
            true_deficit = abs(rng.gauss(0.8 if c["name"] == "emmetropic_mild_myopia" else 2.2, 1.1))
            needs_referral = 1 if true_deficit >= referral_threshold_d else 0
            # Uncalibrated estimator under-estimates severity in impaired/media-opacity cohorts
            measured = max(0.0, true_deficit - c["drift"] + rng.gauss(0.0, c["sigma"]))
            abs_errs.append(abs(measured - true_deficit))

            # Naive logistic referral probability calibrated only on emmetropic cohort
            prob = sigmoid(2.2 * (measured - referral_threshold_d) + c["logit_shift"])
            pred_refer = 1 if prob >= 0.5 else 0

            probs.append(prob)
            labels.append(needs_referral)
            if needs_referral == 1:
                pos_count += 1
                if pred_refer == 0:
                    fn_count += 1

        ece = compute_ece(probs, labels, n_bins=10)
        fnr = (fn_count / pos_count) if pos_count > 0 else 0.0
        per_cohort[c["name"]] = {
            "n_subjects": c["n"],
            "referral_prevalence": round(pos_count / c["n"], 4),
            "mae_diopters": round(statistics.mean(abs_errs), 4),
            "ece": round(ece, 4),
            "false_negative_referral_rate": round(fnr, 4),
        }
        pooled_probs.extend(probs)
        pooled_labels.extend(labels)
        pooled_errs.extend(abs_errs)

    return {
        "referral_threshold_diopters": referral_threshold_d,
        "pooled_mae_diopters": round(statistics.mean(pooled_errs), 4),
        "pooled_ece": round(compute_ece(pooled_probs, pooled_labels, n_bins=10), 4),
        "per_cohort": per_cohort,
    }


def simulate_split_leakage(rng: random.Random) -> dict[str, Any]:
    """Loophole C: Frame-level vs. subject-disjoint split leakage on repeated captures."""
    n_subjects = 200
    frames_per_subject = 5
    records: list[dict[str, Any]] = []

    for subj_id in range(n_subjects):
        # Subject-specific corneal/retinal optical signature (random effect)
        subj_true_se = rng.uniform(-5.5, 2.5)
        subj_optical_offset = rng.gauss(0.0, 0.65)
        for frame_idx in range(frames_per_subject):
            frame_noise = rng.gauss(0.0, 0.14)
            records.append(
                {
                    "subject_id": subj_id,
                    "frame_idx": frame_idx,
                    "true_se": subj_true_se,
                    "feature_x": subj_true_se + subj_optical_offset + frame_noise,
                }
            )

    # Leaky frame-level 80/20 split: memorizes subject_id optical offset from train frames
    shuffled_frames = list(records)
    rng.shuffle(shuffled_frames)
    split_f = int(0.8 * len(shuffled_frames))
    train_f, test_f = shuffled_frames[:split_f], shuffled_frames[split_f:]

    subj_offset_est: dict[int, list[float]] = {}
    for r in train_f:
        subj_offset_est.setdefault(r["subject_id"], []).append(r["feature_x"] - r["true_se"])

    leaky_errs: list[float] = []
    for r in test_f:
        est_offset = (
            statistics.mean(subj_offset_est[r["subject_id"]])
            if r["subject_id"] in subj_offset_est
            else 0.0
        )
        pred = r["feature_x"] - est_offset
        leaky_errs.append(abs(pred - r["true_se"]))

    # Subject-disjoint 80/20 split: unseen subjects have unknown subject-specific offset
    subj_ids = list(range(n_subjects))
    rng.shuffle(subj_ids)
    test_subj_set = set(subj_ids[int(0.8 * n_subjects) :])
    disjoint_errs = [
        abs(r["feature_x"] - r["true_se"]) for r in records if r["subject_id"] in test_subj_set
    ]

    leaky_mae = statistics.mean(leaky_errs)
    disjoint_mae = statistics.mean(disjoint_errs)
    inflation_ratio = (disjoint_mae - leaky_mae) / disjoint_mae if disjoint_mae > 0 else 0.0

    return {
        "n_subjects": n_subjects,
        "frames_per_subject": frames_per_subject,
        "leaky_frame_split_mae_diopters": round(leaky_mae, 4),
        "subject_disjoint_mae_diopters": round(disjoint_mae, 4),
        "apparent_error_deflation_fraction": round(inflation_ratio, 4),
    }


def main() -> None:
    rng = random.Random(SEED)

    env_results = simulate_environmental_regimes(rng)
    cohort_results = simulate_cohort_calibration_drift(rng)
    leakage_results = simulate_split_leakage(rng)

    script_path = Path(__file__).resolve()
    script_sha256 = hashlib.sha256(script_path.read_bytes()).hexdigest()

    results = {
        "problem_id": PROBLEM_ID,
        "seed": SEED,
        "source_doi": DOI_URL,
        "script_sha256": script_sha256,
        "catalog_audit": {
            "publication_year": 2013,
            "cited_by_count": 1,
            "status": "community_audit_needed",
            "verifier_present": False,
            "findings": [
                "2013 pre-smartphone-AR/VLM project stub (NETRA vision rehabilitation) lacking a falsifiable mathematical claim.",
                "No public dataset, cohort split specification, or baseline model specified.",
                "No quantitative pass/fail threshold or real-time assistive latency budget defined.",
            ],
        },
        "simulations": {
            "loophole_a_environmental_regimes": env_results,
            "loophole_b_cohort_calibration_drift": cohort_results,
            "loophole_c_split_leakage": leakage_results,
        },
        "benchmark_spec_id": "HLTH-20023-B1",
    }

    out_path = script_path.parent / "audit_hlth20023_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Summary: bright_acc={env_results['per_regime']['bright_high_contrast']['within_0_50D_accuracy']}, "
        f"motion_blur_acc={env_results['per_regime']['handheld_motion_blur']['within_0_50D_accuracy']}, "
        f"dr_ece={cohort_results['per_cohort']['diabetic_retinopathy_dme']['ece']}, "
        f"leaky_mae={leakage_results['leaky_frame_split_mae_diopters']}, "
        f"disjoint_mae={leakage_results['subject_disjoint_mae_diopters']}"
    )


if __name__ == "__main__":
    main()
