#!/usr/bin/env python3
"""Deterministic spec-audit & oversight-loophole simulation for HLTH-20392.

Audits the HLTH-20392 catalog card ("Who Watches the Algorithm? The Unsolved
Problem of Human Oversight Quality in Retinal Artificial Intelligence: A
Narrative Review", https://doi.org/10.1007/s40135-026-00355-y) and runs a
seeded (seed=42) cohort simulation exposing three concrete human-in-the-loop
(HITL) retinal AI oversight loopholes:
  1. Automation bias degrading human+AI team sensitivity below standalone AI.
  2. Alarm-fatigue false-positive overload under low screening prevalence.
  3. Uncalibrated selective-abstention thresholds failing to defer high-risk
     sight-threatening diabetic retinopathy (stDR) errors.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


SEED = 42
PROBLEM_ID = "HLTH-20392"
SOURCE_DOI_URL = "https://doi.org/10.1007/s40135-026-00355-y"


def audit_catalog_card(repo_root: Path) -> Dict[str, Any]:
    """Inspect the local catalog shard entry for HLTH-20392."""
    shard_path = repo_root / "web" / "data" / "shards" / "health-sciences.json"
    card: Dict[str, Any] = {}
    if shard_path.exists():
        entries = json.loads(shard_path.read_text(encoding="utf-8"))
        for entry in entries:
            if isinstance(entry, dict) and entry.get("id") == PROBLEM_ID:
                card = entry
                break

    verifier_repo = card.get("verification", {}).get("verifier_repo", "")
    verifier_exists = bool(verifier_repo) and (repo_root / verifier_repo).exists()
    return {
        "problem_id": PROBLEM_ID,
        "shard_found": bool(card),
        "title": card.get("title", ""),
        "spec_audit": card.get("spec_audit", ""),
        "source_type": card.get("source_type", ""),
        "publication_year": card.get("publication_year"),
        "cited_by_count": card.get("cited_by_count"),
        "verifier_repo": verifier_repo,
        "verifier_exists": verifier_exists,
        "source_url": SOURCE_DOI_URL,
        "identified_gaps": [
            "Narrative review stub without a falsifiable mathematical claim or dataset.",
            "Missing machine verifier (verifiers/pending/hlth-20392 does not exist).",
            "No patient-level anti-leakage split or external validation site specification.",
            "No quantitative human-oversight non-inferiority floor (team vs standalone AI).",
        ],
    }


def _metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute binary classification metrics."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    acc = (tp + tn) / len(y_true) if y_true else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "accuracy": round(acc, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
    }


def simulate_automation_bias(rng: random.Random, n_patients: int = 10000) -> Dict[str, Any]:
    """Simulate Loophole 1: automation bias drops team sensitivity below standalone AI."""
    prevalence = 0.08
    ai_sens, ai_spec = 0.94, 0.90
    human_alone_sens, human_alone_spec = 0.84, 0.93

    # Asymmetric HITL override rates under automation bias:
    # - AI negative goes largely unchallenged (only 8% of AI FNs caught by human)
    # - AI positive is scrutinized (22% of AI TPs wrongly downgraded; 65% of AI FPs corrected)
    p_catch_ai_fn = 0.08
    p_downgrade_ai_tp = 0.22
    p_correct_ai_fp = 0.65
    p_false_escalate_ai_tn = 0.01

    y_true = [1 if rng.random() < prevalence else 0 for _ in range(n_patients)]
    y_ai = [
        (1 if rng.random() < ai_sens else 0) if yt == 1 else (0 if rng.random() < ai_spec else 1)
        for yt in y_true
    ]
    y_human_alone = [
        (1 if rng.random() < human_alone_sens else 0)
        if yt == 1
        else (0 if rng.random() < human_alone_spec else 1)
        for yt in y_true
    ]

    y_team: List[int] = []
    for yt, ya in zip(y_true, y_ai):
        if yt == 1 and ya == 1:
            y_team.append(0 if rng.random() < p_downgrade_ai_tp else 1)
        elif yt == 1 and ya == 0:
            y_team.append(1 if rng.random() < p_catch_ai_fn else 0)
        elif yt == 0 and ya == 1:
            y_team.append(0 if rng.random() < p_correct_ai_fp else 1)
        else:
            y_team.append(1 if rng.random() < p_false_escalate_ai_tn else 0)

    m_ai = _metrics(y_true, y_ai)
    m_human = _metrics(y_true, y_human_alone)
    m_team = _metrics(y_true, y_team)
    return {
        "n_patients": n_patients,
        "prevalence": prevalence,
        "standalone_ai": m_ai,
        "human_alone": m_human,
        "human_plus_ai_team": m_team,
        "sensitivity_delta_team_minus_ai": round(
            m_team["sensitivity"] - m_ai["sensitivity"], 4
        ),
        "specificity_delta_team_minus_ai": round(
            m_team["specificity"] - m_ai["specificity"], 4
        ),
        "accuracy_delta_team_minus_ai": round(
            m_team["accuracy"] - m_ai["accuracy"], 4
        ),
        "loophole_demonstrated": (
            m_team["accuracy"] > m_ai["accuracy"]
            and m_team["specificity"] > m_ai["specificity"]
            and m_team["sensitivity"] < m_ai["sensitivity"] - 0.10
        ),
    }


def simulate_alarm_fatigue(rng: random.Random, n_patients: int = 10000) -> Dict[str, Any]:
    """Simulate Loophole 2: false-positive alert overload degrades human oversight."""
    prevalence = 0.05
    y_true = [1 if rng.random() < prevalence else 0 for _ in range(n_patients)]

    operating_points = [
        {"name": "balanced_op", "ai_sens": 0.92, "ai_spec": 0.94},
        {"name": "high_alert_op", "ai_sens": 0.96, "ai_spec": 0.75},
    ]
    results: List[Dict[str, Any]] = []
    for op in operating_points:
        y_ai = [
            (1 if rng.random() < op["ai_sens"] else 0)
            if yt == 1
            else (0 if rng.random() < op["ai_spec"] else 1)
            for yt in y_true
        ]
        m_ai = _metrics(y_true, y_ai)
        alert_rate = (m_ai["tp"] + m_ai["fp"]) / n_patients
        # Reader fatigue: probability of wrongly dismissing a true-positive alert
        # grows with alert burden above a 10% queue threshold.
        fatigue_dismissal_prob = min(0.45, 0.06 + 1.25 * max(0.0, alert_rate - 0.10))
        y_team: List[int] = []
        for yt, ya in zip(y_true, y_ai):
            if yt == 1 and ya == 1:
                y_team.append(0 if rng.random() < fatigue_dismissal_prob else 1)
            elif yt == 1 and ya == 0:
                y_team.append(1 if rng.random() < 0.08 else 0)
            elif yt == 0 and ya == 1:
                y_team.append(0 if rng.random() < 0.70 else 1)
            else:
                y_team.append(0)
        m_team = _metrics(y_true, y_team)
        results.append(
            {
                "operating_point": op["name"],
                "alert_rate": round(alert_rate, 4),
                "total_alerts": m_ai["tp"] + m_ai["fp"],
                "false_positive_alerts": m_ai["fp"],
                "ai_ppv": m_ai["ppv"],
                "fatigue_dismissal_prob": round(fatigue_dismissal_prob, 4),
                "team_sensitivity": m_team["sensitivity"],
                "team_ppv": m_team["ppv"],
            }
        )

    return {
        "n_patients": n_patients,
        "prevalence": prevalence,
        "operating_points": results,
        "loophole_demonstrated": (
            results[1]["total_alerts"] > 2.5 * results[0]["total_alerts"]
            and results[1]["team_sensitivity"] < results[0]["team_sensitivity"]
        ),
    }


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def simulate_uncalibrated_abstention(
    rng: random.Random, n_patients: int = 10000, defer_fraction: float = 0.15
) -> Dict[str, Any]:
    """Simulate Loophole 3: uncalibrated confidence fails to defer stDR errors."""
    prevalence = 0.08
    ood_fraction = 0.18  # e.g., cataract / low-illumination / dark-fundus subgroup
    y_true: List[int] = []
    is_ood: List[int] = []
    cal_prob: List[float] = []
    uncal_prob: List[float] = []

    for _ in range(n_patients):
        yt = 1 if rng.random() < prevalence else 0
        ood = 1 if rng.random() < ood_fraction else 0
        # Latent risk logit
        z = (2.1 if yt == 1 else -2.2) + rng.gauss(0.0, 0.9)
        if ood == 1:
            # OOD degrades true signal (pulls toward ambiguous/missed)
            z = (0.35 if yt == 1 else -1.2) + rng.gauss(0.0, 1.1)
            # Uncalibrated model is spuriously overconfident negative on OOD
            z_uncal = z - 1.8
        else:
            z_uncal = z * 1.35

        y_true.append(yt)
        is_ood.append(ood)
        cal_prob.append(_sigmoid(z))
        uncal_prob.append(_sigmoid(z_uncal))

    def eval_abstention(probs: List[float]) -> Dict[str, Any]:
        # Uncertainty = distance from 0.5
        order = sorted(range(n_patients), key=lambda i: abs(probs[i] - 0.5))
        n_defer = int(round(defer_fraction * n_patients))
        deferred = set(order[:n_defer])

        # Human grader catches 90% of deferred positives; AI handles non-deferred at 0.5 cutoff
        fn_non_deferred = 0
        fn_deferred = 0
        ood_deferred = 0
        for i in range(n_patients):
            if i in deferred:
                if is_ood[i] == 1:
                    ood_deferred += 1
                if y_true[i] == 1 and rng.random() >= 0.90:
                    fn_deferred += 1
            else:
                pred = 1 if probs[i] >= 0.5 else 0
                if y_true[i] == 1 and pred == 0:
                    fn_non_deferred += 1

        total_pos = sum(y_true)
        total_fn = fn_non_deferred + fn_deferred
        return {
            "defer_fraction": defer_fraction,
            "ood_share_in_deferred": round(ood_deferred / max(1, n_defer), 4),
            "missed_stdr_non_deferred": fn_non_deferred,
            "missed_stdr_total": total_fn,
            "team_sensitivity": round((total_pos - total_fn) / max(1, total_pos), 4),
        }

    calibrated_res = eval_abstention(cal_prob)
    uncalibrated_res = eval_abstention(uncal_prob)
    return {
        "n_patients": n_patients,
        "ood_fraction": ood_fraction,
        "defer_fraction": defer_fraction,
        "calibrated_abstention": calibrated_res,
        "uncalibrated_abstention": uncalibrated_res,
        "sensitivity_gap": round(
            calibrated_res["team_sensitivity"] - uncalibrated_res["team_sensitivity"], 4
        ),
        "loophole_demonstrated": (
            uncalibrated_res["missed_stdr_non_deferred"]
            > calibrated_res["missed_stdr_non_deferred"]
            and uncalibrated_res["team_sensitivity"]
            < calibrated_res["team_sensitivity"]
        ),
    }


def main() -> None:
    rng = random.Random(SEED)
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[4]

    catalog_audit = audit_catalog_card(repo_root)
    sim_bias = simulate_automation_bias(rng)
    sim_fatigue = simulate_alarm_fatigue(rng)
    sim_abstention = simulate_uncalibrated_abstention(rng)

    results = {
        "problem_id": PROBLEM_ID,
        "seed": SEED,
        "catalog_audit": catalog_audit,
        "simulations": {
            "loophole_1_automation_bias": sim_bias,
            "loophole_2_alarm_fatigue": sim_fatigue,
            "loophole_3_uncalibrated_abstention": sim_abstention,
        },
        "summary_verdict": {
            "all_loopholes_reproduced": (
                sim_bias["loophole_demonstrated"]
                and sim_fatigue["loophole_demonstrated"]
                and sim_abstention["loophole_demonstrated"]
            ),
            "requires_spec_hlth20392_b1": True,
        },
    }

    out_path = script_dir / "audit_hlth20392_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        json.dumps(
            {
                "automation_bias_team_sens": sim_bias["human_plus_ai_team"]["sensitivity"],
                "automation_bias_ai_sens": sim_bias["standalone_ai"]["sensitivity"],
                "alarm_fatigue_high_alert_team_sens": sim_fatigue["operating_points"][1][
                    "team_sensitivity"
                ],
                "uncalibrated_abstention_team_sens": sim_abstention[
                    "uncalibrated_abstention"
                ]["team_sensitivity"],
                "calibrated_abstention_team_sens": sim_abstention[
                    "calibrated_abstention"
                ]["team_sensitivity"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
