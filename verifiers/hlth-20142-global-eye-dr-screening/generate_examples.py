#!/usr/bin/env python3
"""Generate reference pass/fail example submissions for HLTH-20142 (pure Python stdlib)."""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify as v  # noqa: E402


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-12
    if z <= -35.0:
        return 1e-12
    return 1.0 / (1.0 + math.exp(-z))


def _dr_features(eye: dict[str, Any]) -> list[float]:
    f = eye["features"]
    haze = f["media_haze_index"]
    lesion_sum = f["microaneurysm_score"] + f["hemorrhage_score"] + f["exudate_score"]
    return [
        f["microaneurysm_score"],
        f["hemorrhage_score"],
        f["exudate_score"],
        f["neovasc_score"],
        f["macular_edema_score"],
        f["vessel_tortuosity"],
        haze,
        lesion_sum * haze,
        f["hba1c_pct"],
        f["diabetes_duration_yr"],
    ]


def _quality_features(eye: dict[str, Any]) -> list[float]:
    f = eye["features"]
    return [
        f["media_haze_index"],
        f["image_sharpness"],
        f["illumination_quality"],
        f["pupil_dilation_mm"],
    ]


def _fit_logistic(
    xs: list[list[float]],
    ys: list[int],
    l2: float = 1e-2,
    lr: float = 0.25,
    epochs: int = 240,
) -> tuple[list[float], list[float], list[float], float]:
    """Fit standardized L2-regularized logistic regression in pure Python."""
    d = len(xs[0])
    n = len(xs)
    means = [sum(row[j] for row in xs) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in xs) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

    zn = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in xs]
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for row, y in zip(zn, ys):
            p = _sigmoid(b + sum(wj * xj for wj, xj in zip(w, row)))
            err = p - y
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        b -= lr * (gb / n)
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
    return means, stds, w, b


def _predict_logistic(
    xs: list[list[float]],
    model: tuple[list[float], list[float], list[float], float],
) -> list[float]:
    means, stds, w, b = model
    out = []
    for row in xs:
        z = b + sum(wj * ((xj - mj) / sj) for wj, xj, mj, sj in zip(w, row, means, stds))
        out.append(_sigmoid(z))
    return out


def loso_calibrated_baseline(cohort: list[dict[str, Any]]) -> dict[str, Any]:
    """Strictly Leave-One-Site-Out (LOSO) patient-level DR + quality-aware ungradable triage."""
    preds: list[dict[str, Any]] = []
    for held_site in v.SITES:
        train = [e for e in cohort if e["site_id"] != held_site]
        test = [e for e in cohort if e["site_id"] == held_site]

        dr_model = _fit_logistic(
            [_dr_features(e) for e in train],
            [1 if e["labels"]["referable_dr"] else 0 for e in train],
            l2=0.005,
            lr=0.30,
            epochs=350,
        )
        ung_model = _fit_logistic(
            [_quality_features(e) for e in train],
            [1 if e["labels"]["ungradable"] else 0 for e in train],
            l2=0.005,
            lr=0.30,
            epochs=300,
        )

        cal_test_dr = _predict_logistic([_dr_features(e) for e in test], dr_model)
        test_ung = _predict_logistic([_quality_features(e) for e in test], ung_model)

        for eye, p_dr, p_u in zip(test, cal_test_dr, test_ung):
            if p_u >= 0.30:
                action = "refer_ungradable"
            elif p_dr >= 0.34:
                action = "refer_pathology"
            else:
                action = "no_refer"
            preds.append(
                {
                    "eye_id": eye["eye_id"],
                    "p_referable": round(p_dr, 5),
                    "p_ungradable": round(p_u, 5),
                    "action": action,
                }
            )
    return {
        "model_name": "LOSO-HazeAware-Logistic-Triage-v1",
        "split_protocol": "leave_one_site_out_patient_level",
        "predictions": preds,
    }


def hic_only_ignores_ungradable(cohort: list[dict[str, Any]]) -> dict[str, Any]:
    """HIC-only model ignoring haze interactions and sending ungradable eyes to no_refer."""
    hic = [e for e in cohort if e["site_id"] == "SITE_HIC_CLINIC"]
    hic_feats = lambda e: [
        e["features"]["microaneurysm_score"],
        e["features"]["hemorrhage_score"],
        e["features"]["exudate_score"],
        e["features"]["neovasc_score"],
        e["features"]["macular_edema_score"],
    ]
    model = _fit_logistic(
        [hic_feats(e) for e in hic],
        [1 if e["labels"]["referable_dr"] else 0 for e in hic],
        l2=0.02,
        lr=0.25,
        epochs=200,
    )
    probs = _predict_logistic([hic_feats(e) for e in cohort], model)
    preds = []
    for eye, p_dr in zip(cohort, probs):
        preds.append(
            {
                "eye_id": eye["eye_id"],
                "p_referable": round(p_dr, 5),
                "p_ungradable": 0.0,
                "action": "refer_pathology" if p_dr >= 0.50 else "no_refer",
            }
        )
    return {
        "model_name": "HIC-Only-No-Ungradable-Triage",
        "split_protocol": "external_site_patient_level",
        "predictions": preds,
    }


def refer_all_submission(cohort: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model_name": "Degenerate-Refer-All",
        "split_protocol": "external_site_patient_level",
        "predictions": [
            {
                "eye_id": e["eye_id"],
                "p_referable": 0.95,
                "p_ungradable": 0.05,
                "action": "refer_pathology",
            }
            for e in cohort
        ],
    }


def memorized_overfit_submission(cohort: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model_name": "Memorized-Oracle-Overfit",
        "split_protocol": "external_site_patient_level",
        "predictions": [
            {
                "eye_id": e["eye_id"],
                "p_referable": 0.999 if e["labels"]["referable_dr"] else 0.001,
                "p_ungradable": 0.999 if e["labels"]["ungradable"] else 0.001,
                "action": (
                    "refer_ungradable"
                    if e["labels"]["ungradable"]
                    else ("refer_pathology" if e["labels"]["referable_dr"] else "no_refer")
                ),
            }
            for e in cohort
        ],
    }


def main() -> int:
    cohort = v.generate_dev_cohort(include_labels=True)
    files = {
        "example_baseline_submission.json": loso_calibrated_baseline(cohort),
        "example_ungradable_drop_fails.json": hic_only_ignores_ungradable(cohort),
        "example_refer_all_fails.json": refer_all_submission(cohort),
        "example_memorized_overfit_fails.json": memorized_overfit_submission(cohort),
    }
    for name, doc in files.items():
        (HERE / name).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        ok, rep = v.verify_submission(doc, cohort)
        print(
            f"{name}: verified={ok} eye_sens={rep['eye_end_to_end_sensitivity']} "
            f"stdr_sens={rep['sight_threatening_dr_sensitivity']} op_sens={rep['media_opacity_sensitivity']} "
            f"worst_site_sens={rep['worst_site_sensitivity']} grad_spec={rep['gradable_negative_specificity']} "
            f"ung_ref={rep['ungradable_referred_rate']} ung_exp={rep['ungradable_explicit_triage_rate']} "
            f"auroc={rep['end_to_end_auroc']} ece={rep['ece_10bin']} brier={rep['brier_score']} "
            f"overfit={rep['suspected_overfit']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
