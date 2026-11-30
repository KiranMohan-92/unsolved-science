#!/usr/bin/env python3
"""Tier 2 Deterministic Verifier — HLTH-20142: Multi-Site Diabetic Retinopathy & Global Eye Health Screening.

Operationalizes the HLTH-20142-B1 anti-loophole benchmark criteria using pure Python 3.12 stdlib:
  - 4 clinical sites × 100 patients × 2 paired eyes (800 eyes total):
      * SITE_HIC_CLINIC (dilated tertiary clinic; low opacity & ungradable rate)
      * SITE_LMIC_URBAN (non-mydriatic urban clinic; moderate opacity & ungradable rate)
      * SITE_LMIC_RURAL_MOBILE (smartphone primary care; high media opacity & ungradable rate)
      * SITE_DIABETIC_HIGH_RISK (high-prevalence diabetes clinic)
  - Zero complete-case exclusion: all 800 eyes must be scored end-to-end (`ungradable_excluded == 0`).
  - Media-opacity / cataract physics: haze attenuates visible retinal lesions while degrading
    sharpness/illumination, breaking HIC-only models that ignore haze or drop ungradable frames.
  - Strict clinical & calibration gates: end-to-end sensitivity, sight-threatening DR sensitivity,
    media-opacity subgroup sensitivity, worst-site sensitivity, patient-level sensitivity,
    gradable & raw specificity, explicit ungradable-to-refer triage, Mann-Whitney U AUROC,
    10-bin ECE, Brier score, cross-site Brier ratio, and anti-overfit guards.
  - Supports `--dump-cohort` (features only, zero ground-truth labels) and `--cohort <custom.json>`.

BENCHMARK MODE:
  The built-in 4-site cohort is a PUBLIC development set (`public_dev_set`). Passing it proves
  that a submission is calibrated, handles media opacity and ungradable triage end-to-end without
  complete-case exclusion, and passes anti-overfit guards; leaderboard-grade claims require a
  maintainer-held hidden holdout (`--cohort`).

Usage:
  python verifiers/hlth-20142-global-eye-dr-screening/verify.py <submission.json> [--cohort <cohort.json>]
  python verifiers/hlth-20142-global-eye-dr-screening/verify.py --dump-cohort
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
from typing import Any

SITES = (
    "SITE_HIC_CLINIC",
    "SITE_LMIC_URBAN",
    "SITE_LMIC_RURAL_MOBILE",
    "SITE_DIABETIC_HIGH_RISK",
)
PATIENTS_PER_SITE = 100
ALLOWED_ACTIONS = {"no_refer", "refer_pathology", "refer_ungradable"}
ALLOWED_SPLIT_PROTOCOLS = {
    "patient_level_site_holdout",
    "leave_one_site_out_patient_level",
    "external_site_patient_level",
}

# Pass/fail clinical & statistical gates
EYE_END_TO_END_SENS_MIN = 0.90
SIGHT_THREATENING_SENS_MIN = 0.92
MEDIA_OPACITY_SENS_MIN = 0.88
WORST_SITE_SENS_MIN = 0.85
PATIENT_SENS_MIN = 0.90
GRADABLE_NEG_SPEC_MIN = 0.78
RAW_NEG_SPEC_MIN = 0.58
UNGRADABLE_REFERRED_MIN = 0.90
UNGRADABLE_EXPLICIT_TRIAGE_MIN = 0.80
GRADABLE_FALSE_UNGRADABLE_MAX = 0.12
END_TO_END_AUROC_MIN = 0.88
WORST_SITE_AUROC_MIN = 0.84
ECE_MAX = 0.05
WORST_SITE_ECE_MAX = 0.08
MEDIA_OPACITY_ECE_MAX = 0.08
BRIER_MAX = 0.12
CROSS_SITE_BRIER_RATIO_MAX = 3.0
OVERFIT_BRIER_FLOOR = 0.015
EXTREME_PROB_CORRECT_MAX = 0.70

_SITE_PARAMS = {
    "SITE_HIC_CLINIC": {
        "dr_shift": -0.55,
        "opacity_shift": -1.75,
        "dilation_mean": 7.1,
        "illumination_base": 0.86,
        "sharpness_base": 0.87,
        "haze_base": 0.10,
    },
    "SITE_LMIC_URBAN": {
        "dr_shift": -0.15,
        "opacity_shift": -0.80,
        "dilation_mean": 5.3,
        "illumination_base": 0.72,
        "sharpness_base": 0.74,
        "haze_base": 0.24,
    },
    "SITE_LMIC_RURAL_MOBILE": {
        "dr_shift": 0.05,
        "opacity_shift": -0.05,
        "dilation_mean": 4.2,
        "illumination_base": 0.58,
        "sharpness_base": 0.61,
        "haze_base": 0.36,
    },
    "SITE_DIABETIC_HIGH_RISK": {
        "dr_shift": 0.75,
        "opacity_shift": -0.85,
        "dilation_mean": 5.8,
        "illumination_base": 0.76,
        "sharpness_base": 0.78,
        "haze_base": 0.21,
    },
}


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def generate_dev_cohort(include_labels: bool = True) -> list[dict[str, Any]]:
    """Generate deterministic 4-site / 400-patient / 800-eye cohort (seed=20142)."""
    rng = random.Random(20142)
    cohort: list[dict[str, Any]] = []

    for site_idx, site_id in enumerate(SITES):
        sp = _SITE_PARAMS[site_id]
        for p_num in range(PATIENTS_PER_SITE):
            patient_id = f"P-{site_idx + 1:02d}-{p_num + 1:03d}"
            hba1c = _clamp(7.8 + 1.45 * rng.gauss(0.0, 1.0) + 0.45 * sp["dr_shift"], 5.2, 13.5)
            duration_yr = _clamp(8.5 + 5.5 * rng.gauss(0.0, 1.0) + 2.0 * sp["dr_shift"], 0.5, 35.0)
            age_factor = _clamp((duration_yr - 8.0) / 14.0, -0.8, 1.6)
            patient_dr_lat = (
                0.72 * (hba1c - 7.8)
                + 0.11 * (duration_yr - 9.0)
                + sp["dr_shift"]
                + rng.gauss(0.0, 1.15)
            )
            patient_op_lat = sp["opacity_shift"] + 0.55 * age_factor + rng.gauss(0.0, 0.85)

            for lat in ("L", "R"):
                eye_id = f"{patient_id}-{lat}"
                eye_dr_lat = patient_dr_lat + rng.gauss(0.0, 0.45)
                p_dr = _sigmoid(eye_dr_lat)
                referable_dr = rng.random() < p_dr
                sight_threatening_dr = bool(referable_dr and rng.random() < _sigmoid(eye_dr_lat - 1.15))

                eye_op_lat = patient_op_lat + rng.gauss(0.0, 0.40)
                media_opacity = rng.random() < _sigmoid(eye_op_lat)

                dilation = _clamp(sp["dilation_mean"] + rng.gauss(0.0, 0.75) - (0.35 if media_opacity else 0.0), 2.5, 8.8)
                haze_raw = sp["haze_base"] + (0.42 if media_opacity else 0.0) + rng.gauss(0.0, 0.09)
                media_haze = _clamp(haze_raw, 0.02, 0.98)

                sharpness = _clamp(
                    sp["sharpness_base"] - 0.55 * media_haze + 0.03 * (dilation - 5.5) + rng.gauss(0.0, 0.07),
                    0.05,
                    0.99,
                )
                illumination = _clamp(
                    sp["illumination_base"] - 0.42 * media_haze + 0.04 * (dilation - 5.5) + rng.gauss(0.0, 0.07),
                    0.05,
                    0.99,
                )

                ungradable_logit = (
                    -2.2
                    + 5.5 * (media_haze - 0.42)
                    - 4.6 * (sharpness - 0.48)
                    - 3.2 * (illumination - 0.48)
                    - 0.35 * (dilation - 4.5)
                )
                ungradable = rng.random() < _sigmoid(ungradable_logit)

                # Underlying retinal pathology severity attenuated by media haze
                sev = 0.26 + (0.32 if referable_dr else 0.0) + (0.26 if sight_threatening_dr else 0.0)
                att = 1.0 - 0.56 * media_haze

                ma = _clamp(sev * att * (0.88 + 0.42 * rng.gauss(0.0, 1.0)), 0.0, 1.0)
                hem = _clamp((sev - 0.06) * att * (0.85 + 0.42 * rng.gauss(0.0, 1.0)), 0.0, 1.0)
                exu = _clamp((sev - 0.10) * att * (0.82 + 0.42 * rng.gauss(0.0, 1.0)), 0.0, 1.0)
                neovasc = _clamp(((0.62 if sight_threatening_dr else 0.12) * att + rng.gauss(0.0, 0.16)), 0.0, 1.0)
                mac_edema = _clamp(((0.56 if sight_threatening_dr else (0.34 if referable_dr else 0.12)) * att + rng.gauss(0.0, 0.18)), 0.0, 1.0)
                tortuosity = _clamp(0.24 + 0.42 * sev * (0.65 + 0.35 * att) + rng.gauss(0.0, 0.15), 0.0, 1.0)

                eye_doc: dict[str, Any] = {
                    "eye_id": eye_id,
                    "patient_id": patient_id,
                    "site_id": site_id,
                    "laterality": lat,
                    "features": {
                        "microaneurysm_score": round(ma, 4),
                        "hemorrhage_score": round(hem, 4),
                        "exudate_score": round(exu, 4),
                        "neovasc_score": round(neovasc, 4),
                        "macular_edema_score": round(mac_edema, 4),
                        "vessel_tortuosity": round(tortuosity, 4),
                        "image_sharpness": round(sharpness, 4),
                        "illumination_quality": round(illumination, 4),
                        "media_haze_index": round(media_haze, 4),
                        "pupil_dilation_mm": round(dilation, 3),
                        "hba1c_pct": round(hba1c, 2),
                        "diabetes_duration_yr": round(duration_yr, 2),
                    },
                }
                if include_labels:
                    eye_doc["labels"] = {
                        "referable_dr": bool(referable_dr),
                        "sight_threatening_dr": bool(sight_threatening_dr),
                        "media_opacity": bool(media_opacity),
                        "ungradable": bool(ungradable),
                    }
                cohort.append(eye_doc)
    return cohort


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC with average-rank tie handling (pure Python)."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 4)


def compute_ece_10bin(labels: list[int], probs: list[float]) -> float:
    """10-bin Expected Calibration Error (ECE)."""
    if not labels:
        return 0.0
    bins: list[list[tuple[int, float]]] = [[] for _ in range(10)]
    for y, p in zip(labels, probs):
        idx = min(9, int(p * 10.0))
        bins[idx].append((y, p))
    n = len(labels)
    ece = 0.0
    for b in bins:
        if not b:
            continue
        acc = sum(y for y, _ in b) / len(b)
        conf = sum(p for _, p in b) / len(b)
        ece += (len(b) / n) * abs(acc - conf)
    return round(ece, 4)


def compute_brier(labels: list[int], probs: list[float]) -> float:
    if not labels:
        return 0.0
    return round(sum((p - y) ** 2 for y, p in zip(labels, probs)) / len(labels), 4)


def _safe_rate(num: int, den: int, default: float = 1.0) -> float:
    return round(num / den, 4) if den > 0 else default


def verify_submission(
    payload: dict[str, Any],
    cohort: list[dict[str, Any]],
    benchmark_mode: str = "public_dev_set",
) -> tuple[bool, dict[str, Any]]:
    split_proto = payload.get("split_protocol")
    if split_proto is not None and split_proto not in ALLOWED_SPLIT_PROTOCOLS:
        return False, {
            "problem_id": "HLTH-20142",
            "error": (
                f"invalid split_protocol {split_proto!r}; must be one of "
                f"{sorted(ALLOWED_SPLIT_PROTOCOLS)} (eye-level splits are rejected)"
            ),
            "verified": False,
        }

    preds_raw = payload.get("predictions")
    if not isinstance(preds_raw, list):
        return False, {"problem_id": "HLTH-20142", "error": "predictions must be a list of eye predictions", "verified": False}

    by_eye: dict[str, dict[str, Any]] = {}
    for row in preds_raw:
        if not isinstance(row, dict) or not isinstance(row.get("eye_id"), str):
            return False, {"problem_id": "HLTH-20142", "error": "malformed prediction entry (missing string eye_id)", "verified": False}
        eid = row["eye_id"]
        if eid in by_eye:
            return False, {"problem_id": "HLTH-20142", "error": f"duplicate eye_id in predictions: {eid}", "verified": False}
        by_eye[eid] = row

    missing_eyes = [e["eye_id"] for e in cohort if e["eye_id"] not in by_eye]
    if missing_eyes:
        return False, {
            "problem_id": "HLTH-20142",
            "error": f"ungradable/eye exclusion prohibited: missing {len(missing_eyes)} eye(s), first={missing_eyes[0]}",
            "ungradable_excluded": len(missing_eyes),
            "verified": False,
        }

    all_y: list[int] = []
    all_p_ref: list[float] = []
    all_referred: list[int] = []
    all_actions: list[str] = []
    all_stdr: list[int] = []
    all_opacity: list[int] = []
    all_ungrad: list[int] = []
    extreme_correct = 0

    site_buckets: dict[str, dict[str, list[Any]]] = {}
    patient_pos: dict[str, bool] = {}
    patient_ref: dict[str, bool] = {}

    for eye in cohort:
        eid = eye["eye_id"]
        pid = eye["patient_id"]
        sid = eye["site_id"]
        lbl = eye["labels"]
        row = by_eye[eid]

        try:
            p_ref = float(row["p_referable"])
            p_ung = float(row["p_ungradable"])
        except (KeyError, TypeError, ValueError) as exc:
            return False, {"problem_id": "HLTH-20142", "error": f"bad probabilities for {eid}: {exc}", "verified": False}
        if not (math.isfinite(p_ref) and 0.0 <= p_ref <= 1.0 and math.isfinite(p_ung) and 0.0 <= p_ung <= 1.0):
            return False, {"problem_id": "HLTH-20142", "error": f"out-of-range probability for {eid}", "verified": False}

        action = row.get("action")
        if action not in ALLOWED_ACTIONS:
            return False, {"problem_id": "HLTH-20142", "error": f"invalid action {action!r} for {eid}", "verified": False}

        y_dr = 1 if lbl["referable_dr"] else 0
        referred = 1 if action in ("refer_pathology", "refer_ungradable") else 0

        all_y.append(y_dr)
        all_p_ref.append(p_ref)
        all_referred.append(referred)
        all_actions.append(action)
        all_stdr.append(1 if lbl["sight_threatening_dr"] else 0)
        all_opacity.append(1 if lbl["media_opacity"] else 0)
        all_ungrad.append(1 if lbl["ungradable"] else 0)

        if (y_dr == 1 and p_ref >= 0.99) or (y_dr == 0 and p_ref <= 0.01):
            extreme_correct += 1

        sb = site_buckets.setdefault(sid, {"y": [], "p": [], "ref": []})
        sb["y"].append(y_dr)
        sb["p"].append(p_ref)
        sb["ref"].append(referred)

        patient_pos[pid] = patient_pos.get(pid, False) or bool(y_dr)
        patient_ref[pid] = patient_ref.get(pid, False) or bool(referred)

    # Core eye-level & subgroup metrics
    dr_pos_idx = [i for i, y in enumerate(all_y) if y == 1]
    eye_sens = _safe_rate(sum(all_referred[i] for i in dr_pos_idx), len(dr_pos_idx))

    stdr_idx = [i for i, s in enumerate(all_stdr) if s == 1]
    stdr_sens = _safe_rate(sum(all_referred[i] for i in stdr_idx), len(stdr_idx))

    op_pos_idx = [i for i in dr_pos_idx if all_opacity[i] == 1]
    opacity_sens = _safe_rate(sum(all_referred[i] for i in op_pos_idx), len(op_pos_idx))

    op_all_idx = [i for i, op in enumerate(all_opacity) if op == 1]
    opacity_ece = compute_ece_10bin([all_y[i] for i in op_all_idx], [all_p_ref[i] for i in op_all_idx])

    grad_neg_idx = [i for i in range(len(all_y)) if all_y[i] == 0 and all_ungrad[i] == 0]
    grad_neg_spec = _safe_rate(sum(1 for i in grad_neg_idx if all_actions[i] == "no_refer"), len(grad_neg_idx))

    raw_neg_idx = [i for i, y in enumerate(all_y) if y == 0]
    raw_neg_spec = _safe_rate(sum(1 for i in raw_neg_idx if all_actions[i] == "no_refer"), len(raw_neg_idx))

    ung_idx = [i for i, u in enumerate(all_ungrad) if u == 1]
    ung_ref_rate = _safe_rate(sum(all_referred[i] for i in ung_idx), len(ung_idx))
    ung_explicit_rate = _safe_rate(sum(1 for i in ung_idx if all_actions[i] == "refer_ungradable"), len(ung_idx))

    grad_idx = [i for i, u in enumerate(all_ungrad) if u == 0]
    grad_false_ung = _safe_rate(sum(1 for i in grad_idx if all_actions[i] == "refer_ungradable"), len(grad_idx), default=0.0)

    # Patient-level sensitivity
    pat_pos_ids = [pid for pid, pos in patient_pos.items() if pos]
    pat_sens = _safe_rate(sum(1 for pid in pat_pos_ids if patient_ref[pid]), len(pat_pos_ids))

    # Discrimination & calibration
    auroc = compute_auroc(all_y, all_p_ref)
    grad_auroc = compute_auroc([all_y[i] for i in grad_idx], [all_p_ref[i] for i in grad_idx])
    ece = compute_ece_10bin(all_y, all_p_ref)
    brier = compute_brier(all_y, all_p_ref)

    site_metrics: dict[str, dict[str, Any]] = {}
    site_sens_list: list[float] = []
    site_auroc_list: list[float] = []
    site_ece_list: list[float] = []
    site_brier_list: list[float] = []
    for sid, sb in site_buckets.items():
        pos_hits = sum(r for y, r in zip(sb["y"], sb["ref"]) if y == 1)
        pos_tot = sum(sb["y"])
        s_sens = _safe_rate(pos_hits, pos_tot)
        s_auroc = compute_auroc(sb["y"], sb["p"])
        s_ece = compute_ece_10bin(sb["y"], sb["p"])
        s_brier = compute_brier(sb["y"], sb["p"])
        site_metrics[sid] = {
            "eyes": len(sb["y"]),
            "referable_dr_eyes": pos_tot,
            "sensitivity": s_sens,
            "auroc": s_auroc,
            "ece_10bin": s_ece,
            "brier": s_brier,
        }
        site_sens_list.append(s_sens)
        site_auroc_list.append(s_auroc)
        site_ece_list.append(s_ece)
        site_brier_list.append(s_brier)

    worst_site_sens = min(site_sens_list)
    worst_site_auroc = min(site_auroc_list)
    worst_site_ece = max(site_ece_list)
    min_brier = min(site_brier_list)
    cross_site_brier_ratio = round(max(site_brier_list) / min_brier, 4) if min_brier > 0 else 999.0

    extreme_frac = round(extreme_correct / len(all_y), 4)
    suspected_overfit = brier < OVERFIT_BRIER_FLOOR or extreme_frac > EXTREME_PROB_CORRECT_MAX

    verified = (
        eye_sens >= EYE_END_TO_END_SENS_MIN
        and stdr_sens >= SIGHT_THREATENING_SENS_MIN
        and opacity_sens >= MEDIA_OPACITY_SENS_MIN
        and worst_site_sens >= WORST_SITE_SENS_MIN
        and pat_sens >= PATIENT_SENS_MIN
        and grad_neg_spec >= GRADABLE_NEG_SPEC_MIN
        and raw_neg_spec >= RAW_NEG_SPEC_MIN
        and ung_ref_rate >= UNGRADABLE_REFERRED_MIN
        and ung_explicit_rate >= UNGRADABLE_EXPLICIT_TRIAGE_MIN
        and grad_false_ung <= GRADABLE_FALSE_UNGRADABLE_MAX
        and auroc >= END_TO_END_AUROC_MIN
        and worst_site_auroc >= WORST_SITE_AUROC_MIN
        and ece <= ECE_MAX
        and worst_site_ece <= WORST_SITE_ECE_MAX
        and opacity_ece <= MEDIA_OPACITY_ECE_MAX
        and brier <= BRIER_MAX
        and cross_site_brier_ratio <= CROSS_SITE_BRIER_RATIO_MAX
        and not suspected_overfit
    )

    report = {
        "problem_id": "HLTH-20142",
        "adapter": "python_simulator",
        "benchmark_mode": benchmark_mode,
        "benchmark_note": (
            "Ground truth is public: a pass is a calibrated clinical safety & equity baseline check, "
            "not proof of a clinical breakthrough. Hidden holdout pending."
            if benchmark_mode == "public_dev_set"
            else "Evaluated on custom cohort."
        ),
        "model_name": payload.get("model_name", "unnamed"),
        "split_protocol": split_proto or "unspecified",
        "sites_evaluated": len(site_buckets),
        "patients_evaluated": len(patient_pos),
        "eyes_evaluated": len(cohort),
        "ungradable_eyes_total": len(ung_idx),
        "ungradable_excluded": 0,
        "eye_end_to_end_sensitivity": eye_sens,
        "sight_threatening_dr_sensitivity": stdr_sens,
        "media_opacity_sensitivity": opacity_sens,
        "worst_site_sensitivity": worst_site_sens,
        "patient_end_to_end_sensitivity": pat_sens,
        "gradable_negative_specificity": grad_neg_spec,
        "raw_negative_specificity": raw_neg_spec,
        "ungradable_referred_rate": ung_ref_rate,
        "ungradable_explicit_triage_rate": ung_explicit_rate,
        "gradable_false_ungradable_rate": grad_false_ung,
        "end_to_end_auroc": auroc,
        "complete_case_apparent_auroc": grad_auroc,
        "worst_site_auroc": worst_site_auroc,
        "ece_10bin": ece,
        "worst_site_ece": worst_site_ece,
        "media_opacity_ece": opacity_ece,
        "brier_score": brier,
        "cross_site_brier_ratio": cross_site_brier_ratio,
        "extreme_prob_correct_fraction": extreme_frac,
        "suspected_overfit": suspected_overfit,
        "site_metrics": site_metrics,
        "verified": verified,
    }
    return verified, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("submission", nargs="?", help="Path to submission JSON")
    ap.add_argument("--cohort", help="Optional custom cohort JSON file")
    ap.add_argument("--dump-cohort", action="store_true", help="Print public dev cohort features (no labels) and exit")
    args = ap.parse_args()

    if args.dump_cohort:
        print(json.dumps({"cohort": generate_dev_cohort(include_labels=False)}, indent=2))
        return 0
    if not args.submission:
        ap.print_help()
        return 2

    if args.cohort:
        cohort_doc = json.loads(pathlib.Path(args.cohort).read_text(encoding="utf-8"))
        cohort = cohort_doc["cohort"] if isinstance(cohort_doc, dict) else cohort_doc
        mode = "custom_cohort"
    else:
        cohort = generate_dev_cohort(include_labels=True)
        mode = "public_dev_set"

    try:
        payload = json.loads(pathlib.Path(args.submission).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"problem_id": "HLTH-20142", "error": f"cannot read submission: {exc}", "verified": False}))
        return 1
    if not isinstance(payload, dict):
        print(json.dumps({"problem_id": "HLTH-20142", "error": "payload must be a JSON object", "verified": False}))
        return 1

    ok, report = verify_submission(payload, cohort, benchmark_mode=mode)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
