#!/usr/bin/env python3
"""Deterministic spec-audit simulation for HLTH-20742.

Exposes how naive NGS diagnostic-yield claims in primary hypertriglyceridemia (HTG)
conflate rare biallelic monogenic chylomicronemia (LPL, APOC2, APOA5, LMF1, GPIHBP1)
with multifactorial polygenic HTG (MCS), T2D/insulin-resistance secondary HTG, and
uncalibrated VUS overcalling, and formalizes benchmark HLTH-20742-B1.

Pure Python 3.12 stdlib only (zero external dependencies, deterministic seed).
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from dataclasses import dataclass
from typing import Any

SEED = 20742
N_PATIENTS = 10000
CANONICAL_GENES = ("LPL", "APOC2", "APOA5", "LMF1", "GPIHBP1")
GENE_WEIGHTS = (0.65, 0.05, 0.10, 0.05, 0.15)


@dataclass(frozen=True)
class Patient:
    pid: int
    etiology: str  # "monogenic_fcs" | "polygenic_mcs" | "secondary_t2d_ir"
    gene: str | None
    biallelic_plp: bool
    monoallelic_plp: bool
    uncalibrated_vus: bool
    prs_z: float
    t2d: bool
    hba1c: float
    homa_ir: float
    bmi: float
    tg_mg_dl: float
    pancreatitis_true_risk: float
    pancreatitis_event: int


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _weighted_choice(rng: random.Random, items: tuple[str, ...], weights: tuple[float, ...]) -> str:
    r = rng.random() * sum(weights)
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if r <= acc:
            return item
    return items[-1]


def generate_cohort(n: int = N_PATIENTS, seed: int = SEED) -> list[Patient]:
    rng = random.Random(seed)
    patients: list[Patient] = []

    for i in range(n):
        u = rng.random()
        if u < 0.015:
            etiology = "monogenic_fcs"
            gene = _weighted_choice(rng, CANONICAL_GENES, GENE_WEIGHTS)
            biallelic_plp = True
            monoallelic_plp = False
            uncalibrated_vus = rng.random() < 0.05
            prs_z = rng.gauss(0.0, 1.0)
            t2d = rng.random() < 0.08
            hba1c = _clamp(rng.gauss(7.6 if t2d else 5.4, 0.9 if t2d else 0.35), 4.5, 13.5)
            homa_ir = _clamp(rng.gauss(3.8 if t2d else 1.7, 1.0 if t2d else 0.5), 0.5, 15.0)
            bmi = _clamp(rng.gauss(22.5, 3.0), 16.5, 38.0)
            tg_mg_dl = _clamp(math.exp(rng.gauss(math.log(2100.0), 0.42)), 750.0, 9500.0)
        elif u < 0.600:
            etiology = "polygenic_mcs"
            monoallelic_plp = rng.random() < 0.16
            gene = _weighted_choice(rng, CANONICAL_GENES, GENE_WEIGHTS) if monoallelic_plp else None
            biallelic_plp = False
            uncalibrated_vus = rng.random() < 0.14
            prs_z = rng.gauss(1.45, 0.75)
            t2d = rng.random() < 0.35
            hba1c = _clamp(rng.gauss(7.9 if t2d else 5.6, 1.1 if t2d else 0.4), 4.5, 14.0)
            homa_ir = _clamp(rng.gauss(4.9 if t2d else 2.4, 1.4 if t2d else 0.7), 0.6, 18.0)
            bmi = _clamp(rng.gauss(28.5, 4.0), 18.0, 48.0)
            base_log_tg = math.log(920.0) + 0.18 * prs_z + (0.22 if t2d else 0.0) + (0.25 if monoallelic_plp else 0.0)
            tg_mg_dl = _clamp(math.exp(rng.gauss(base_log_tg, 0.38)), 400.0, 6500.0)
        else:
            etiology = "secondary_t2d_ir"
            monoallelic_plp = rng.random() < 0.06
            gene = _weighted_choice(rng, CANONICAL_GENES, GENE_WEIGHTS) if monoallelic_plp else None
            biallelic_plp = False
            uncalibrated_vus = rng.random() < 0.12
            prs_z = rng.gauss(0.20, 0.85)
            t2d = rng.random() < 0.88
            hba1c = _clamp(rng.gauss(8.7 if t2d else 6.1, 1.25 if t2d else 0.3), 4.8, 14.5)
            homa_ir = _clamp(rng.gauss(6.0 if t2d else 4.2, 1.7 if t2d else 1.0), 1.2, 20.0)
            bmi = _clamp(rng.gauss(32.0, 4.4), 20.0, 52.0)
            base_log_tg = math.log(780.0) + 0.12 * prs_z + 0.14 * max(0.0, hba1c - 6.5)
            tg_mg_dl = _clamp(math.exp(rng.gauss(base_log_tg, 0.36)), 400.0, 5500.0)

        # True 5-year acute pancreatitis risk driven by FCS status, TG level, PRS, and poorly controlled T2D/IR
        logit_panc = (
            -3.55
            + (2.45 if biallelic_plp else 0.0)
            + 0.85 * max(0.0, math.log10(tg_mg_dl) - 2.7)
            + 0.32 * max(0.0, prs_z)
            + (0.55 if (t2d and hba1c >= 8.0) else 0.18 if t2d else 0.0)
            + (0.30 if monoallelic_plp else 0.0)
        )
        panc_risk = _sigmoid(logit_panc)
        panc_event = 1 if rng.random() < panc_risk else 0

        patients.append(
            Patient(
                pid=i,
                etiology=etiology,
                gene=gene,
                biallelic_plp=biallelic_plp,
                monoallelic_plp=monoallelic_plp,
                uncalibrated_vus=uncalibrated_vus,
                prs_z=prs_z,
                t2d=t2d,
                hba1c=hba1c,
                homa_ir=homa_ir,
                bmi=bmi,
                tg_mg_dl=tg_mg_dl,
                pancreatitis_true_risk=panc_risk,
                pancreatitis_event=panc_event,
            )
        )

    return patients


def _classification_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    claimed_yield = (tp + fp) / len(y_true)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "claimed_diagnostic_yield": round(claimed_yield, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
    }


def _brier_score(y_true: list[int], probs: list[float]) -> float:
    return sum((p - t) ** 2 for t, p in zip(y_true, probs)) / len(y_true)


def _ece(y_true: list[int], probs: list[float], n_bins: int = 10) -> float:
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [
            i
            for i, p in enumerate(probs)
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not idx:
            continue
        avg_p = sum(probs[i] for i in idx) / len(idx)
        avg_y = sum(y_true[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_p - avg_y)
    return ece


def _auroc(y_true: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def evaluate_strategies(patients: list[Patient], seed: int = SEED) -> dict[str, Any]:
    rng = random.Random(seed + 1)
    y_fcs = [1 if p.biallelic_plp else 0 for p in patients]
    y_panc = [p.pancreatitis_event for p in patients]

    # Strategy A: Naive uncalibrated NGS (conflates biallelic, monoallelic, and VUS; omits PRS & T2D)
    pred_a: list[int] = []
    panc_prob_a: list[float] = []
    for p in patients:
        # 96% detection if biallelic, plus 90% of monoallelic and 85% of VUS misclassified as positive
        pos = (
            (p.biallelic_plp and rng.random() < 0.96)
            or (p.monoallelic_plp and rng.random() < 0.90)
            or (p.uncalibrated_vus and rng.random() < 0.85)
        )
        pred_a.append(1 if pos else 0)
        # Naive risk model assigns high monogenic pancreatitis risk (0.38) to any NGS-positive, flat 0.04 to negative
        panc_prob_a.append(0.38 if pos else 0.04)

    # Strategy B: Strict ACMG biallelic-only NGS (fixes VUS overcalling, but omits PRS & T2D/HbA1c)
    pred_b: list[int] = []
    panc_prob_b: list[float] = []
    for p in patients:
        # 92% sensitivity for true biallelic, 0.4% false positive rate from phasing ambiguity
        pos = (p.biallelic_plp and rng.random() < 0.92) or (not p.biallelic_plp and rng.random() < 0.004)
        pred_b.append(1 if pos else 0)
        # Assigns monogenic risk if biallelic, otherwise unstratified population mean (~0.075)
        panc_prob_b.append(0.42 if pos else 0.075)

    # Strategy C: HLTH-20742-B1 Integrated Multimodal Target (ACMG biallelic + TG-PRS + T2D/HbA1c/HOMA-IR)
    pred_c: list[int] = []
    panc_prob_c: list[float] = []
    for p in patients:
        # Phased biallelic + clinical FCS filter (age/BMI/TG/T2D context) reduces false positives to ~0.15%
        clinical_fcs_compatible = (p.tg_mg_dl >= 880.0) and (not (p.t2d and p.hba1c >= 8.5 and p.bmi >= 32.0))
        pos = (p.biallelic_plp and rng.random() < 0.93) or (
            not p.biallelic_plp and clinical_fcs_compatible and rng.random() < 0.0015
        )
        pred_c.append(1 if pos else 0)
        # Calibrated multimodal pancreatitis risk model using phased biallelic + TG + PRS + T2D/HbA1c
        logit_c = (
            -3.52
            + (2.40 if pos else 0.0)
            + 0.82 * max(0.0, math.log10(p.tg_mg_dl) - 2.7)
            + 0.30 * max(0.0, p.prs_z)
            + (0.52 if (p.t2d and p.hba1c >= 8.0) else 0.16 if p.t2d else 0.0)
            + (0.25 if p.monoallelic_plp else 0.0)
        )
        panc_prob_c.append(_sigmoid(logit_c))

    def summarize_strategy(name: str, preds: list[int], panc_probs: list[float]) -> dict[str, Any]:
        cls = _classification_metrics(y_fcs, preds)
        brier = _brier_score(y_panc, panc_probs)
        ece = _ece(y_panc, panc_probs)
        auroc = _auroc(y_panc, panc_probs)
        # Subgroup check: pancreatitis calibration in high-PRS + poorly controlled T2D (HbA1c >= 8.0)
        sub_idx = [i for i, p in enumerate(patients) if p.t2d and p.hba1c >= 8.0 and p.prs_z >= 1.0]
        sub_obs = sum(y_panc[i] for i in sub_idx) / len(sub_idx)
        sub_pred = sum(panc_probs[i] for i in sub_idx) / len(sub_idx)
        return {
            "strategy": name,
            "monogenic_fcs_classification": cls,
            "pancreatitis_risk_calibration": {
                "brier_score": round(brier, 4),
                "ece_10bin": round(ece, 4),
                "auroc": round(auroc, 4),
                "high_prs_uncontrolled_t2d_n": len(sub_idx),
                "high_prs_uncontrolled_t2d_observed_rate": round(sub_obs, 4),
                "high_prs_uncontrolled_t2d_predicted_rate": round(sub_pred, 4),
                "high_prs_uncontrolled_t2d_miscalibration_gap": round(sub_pred - sub_obs, 4),
            },
        }

    cohort_counts = {
        "total_patients": len(patients),
        "monogenic_fcs": sum(1 for p in patients if p.etiology == "monogenic_fcs"),
        "polygenic_mcs": sum(1 for p in patients if p.etiology == "polygenic_mcs"),
        "secondary_t2d_ir": sum(1 for p in patients if p.etiology == "secondary_t2d_ir"),
        "t2d_overall_prevalence": round(sum(1 for p in patients if p.t2d) / len(patients), 4),
        "pancreatitis_overall_rate": round(sum(y_panc) / len(patients), 4),
        "fcs_pancreatitis_rate": round(
            sum(p.pancreatitis_event for p in patients if p.biallelic_plp)
            / sum(1 for p in patients if p.biallelic_plp),
            4,
        ),
    }

    return {
        "problem_id": "HLTH-20742",
        "benchmark_id": "HLTH-20742-B1",
        "seed": SEED,
        "cohort_summary": cohort_counts,
        "strategies": {
            "naive_ngs_uncalibrated": summarize_strategy("naive_ngs_uncalibrated", pred_a, panc_prob_a),
            "acmg_strict_monogenic_only": summarize_strategy("acmg_strict_monogenic_only", pred_b, panc_prob_b),
            "integrated_hlth20742_b1": summarize_strategy("integrated_hlth20742_b1", pred_c, panc_prob_c),
        },
    }


def main() -> int:
    patients = generate_cohort(N_PATIENTS, SEED)
    results = evaluate_strategies(patients, SEED)
    out_path = pathlib.Path(__file__).resolve().parent / "audit_hlth20742_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("HLTH-20742 Spec Audit Simulation Results (N=10,000, seed=20742)")
    print(f"Cohort: {results['cohort_summary']}")
    for key, s in results["strategies"].items():
        m = s["monogenic_fcs_classification"]
        r = s["pancreatitis_risk_calibration"]
        print(
            f"- {key}: yield={m['claimed_diagnostic_yield']:.4f}, PPV={m['ppv']:.4f}, "
            f"NPV={m['npv']:.4f}, Brier={r['brier_score']:.4f}, ECE={r['ece_10bin']:.4f}, "
            f"AUROC={r['auroc']:.4f}, T2D+PRS gap={r['high_prs_uncontrolled_t2d_miscalibration_gap']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
