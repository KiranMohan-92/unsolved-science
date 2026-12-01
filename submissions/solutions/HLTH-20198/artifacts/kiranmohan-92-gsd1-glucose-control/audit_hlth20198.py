#!/usr/bin/env python3
"""Deterministic multi-endpoint simulation for HLTH-20198 (GSD-I metabolic control).

Exposes the specification loophole in naive mean-glucose optimization for
glycogen storage disease type I (GSD-Ia G6PC / GSD-Ib SLC37A4): high-dose
bolus uncooked cornstarch (UCCS) schedules can achieve an apparently normal
24-hour mean plasma glucose while masking severe nocturnal rebound hypoglycemia,
counter-regulatory hyperlactatemia (lactic acidosis risk), hypertriglyceridemia,
and cumulative hepatic G6P-overload / hepatocellular adenoma (HCA) stress.

Formalizes benchmark HLTH-20198-B1: coupled hepatic G6P-flux, nocturnal
fasting-tolerance, and lactate/triglyceride/HCA safety ceilings.

Pure Python 3.12 stdlib only; deterministic across runs.
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from statistics import mean


DT_HOURS = 1.0 / 12.0  # 5-minute resolution
EVAL_STEPS = 288       # 24 hours
TOTAL_STEPS = 576      # 48 hours (first 24h equilibration, second 24h evaluation)


@dataclass(frozen=True)
class PatientProfile:
    patient_id: str
    subtype: str            # "GSD-Ia" | "GSD-Ib" | "GSD-Ia-GeneTx"
    weight_kg: float
    residual_g6pase: float  # fraction of normal hepatic G6P hydrolysis [0..1]
    insulin_sens: float     # relative peripheral insulin sensitivity
    dnl_gain: float         # de novo lipogenesis sensitivity to excess G6P


@dataclass(frozen=True)
class DoseEvent:
    hour: float
    dose_g_per_kg: float
    release_tau_h: float    # absorption time constant (1.15h immediate, 2.9h extended)


@dataclass(frozen=True)
class Regimen:
    name: str
    description: str
    gene_tx_boost: float    # additive residual G6Pase restoration
    doses: tuple[DoseEvent, ...]


def build_cohort() -> list[PatientProfile]:
    """Deterministic 24-patient GSD-I cohort spanning Ia, Ib, and partial gene-therapy."""
    cohort: list[PatientProfile] = []
    for i in range(10):
        cohort.append(
            PatientProfile(
                patient_id=f"GSD1A-{i+1:02d}",
                subtype="GSD-Ia",
                weight_kg=55.0 + 2.5 * (i % 5),
                residual_g6pase=0.005 + 0.002 * (i % 4),
                insulin_sens=0.95 + 0.04 * (i % 3),
                dnl_gain=1.00 + 0.06 * (i % 4),
            )
        )
    for i in range(8):
        cohort.append(
            PatientProfile(
                patient_id=f"GSD1B-{i+1:02d}",
                subtype="GSD-Ib",
                weight_kg=52.0 + 2.5 * (i % 4),
                residual_g6pase=0.008 + 0.003 * (i % 3),
                insulin_sens=0.90 + 0.05 * (i % 3),
                dnl_gain=1.08 + 0.05 * (i % 4),
            )
        )
    for i in range(6):
        cohort.append(
            PatientProfile(
                patient_id=f"GSD1A-GT-{i+1:02d}",
                subtype="GSD-Ia-GeneTx",
                weight_kg=58.0 + 2.0 * (i % 3),
                residual_g6pase=0.14 + 0.025 * i,
                insulin_sens=1.00,
                dnl_gain=0.90 + 0.03 * (i % 3),
            )
        )
    return cohort


def build_regimens() -> list[Regimen]:
    """Five regimens contrasting naive mean-glucose targeting vs. B1 multi-endpoint safety."""
    return [
        Regimen(
            name="baseline_standard_uccs",
            description="Standard 4-hourly daytime UCCS + single 02:30 nocturnal dose (1.4-1.6 g/kg).",
            gene_tx_boost=0.0,
            doses=(
                DoseEvent(7.0, 1.50, 1.35),
                DoseEvent(11.0, 1.50, 1.35),
                DoseEvent(15.0, 1.50, 1.35),
                DoseEvent(19.0, 1.50, 1.35),
                DoseEvent(23.0, 1.60, 1.40),
                DoseEvent(2.5, 1.40, 1.40),
            ),
        ),
        Regimen(
            name="naive_mean_glucose_optimizer",
            description=(
                "Loophole regimen: large daytime/bedtime UCCS boluses (2.35-2.45 g/kg) with an 8h "
                "overnight gap; achieves ~111 mg/dL 24h mean glucose while inducing severe nocturnal "
                "rebound hypoglycemia, hyperlactatemia, and hypertriglyceridemia."
            ),
            gene_tx_boost=0.0,
            doses=(
                DoseEvent(7.5, 2.35, 1.15),
                DoseEvent(12.5, 2.40, 1.15),
                DoseEvent(17.5, 2.40, 1.15),
                DoseEvent(22.5, 2.45, 1.20),
            ),
        ),
        Regimen(
            name="extended_release_uccs_q6h",
            description="Extended-release cornstarch profile (tau=2.8h) dosed q6h including 00:00 and 06:00.",
            gene_tx_boost=0.0,
            doses=(
                DoseEvent(6.0, 1.45, 2.80),
                DoseEvent(12.0, 1.45, 2.80),
                DoseEvent(18.0, 1.45, 2.80),
                DoseEvent(0.0, 1.65, 2.95),
            ),
        ),
        Regimen(
            name="coupled_b1_constrained_regimen",
            description=(
                "HLTH-20198-B1 compliant schedule: 4-hourly precision extended-release UCCS (tau=2.9h, "
                "0.68-0.76 g/kg) avoiding both nocturnal hypoglycemia and hyperinsulinemic G6P overload."
            ),
            gene_tx_boost=0.0,
            doses=(
                DoseEvent(7.5, 0.68, 2.85),
                DoseEvent(11.5, 0.68, 2.85),
                DoseEvent(15.5, 0.68, 2.85),
                DoseEvent(19.5, 0.68, 2.85),
                DoseEvent(23.5, 0.76, 2.95),
                DoseEvent(3.5, 0.72, 2.95),
            ),
        ),
        Regimen(
            name="gene_therapy_partial_rescue",
            description="Partial hepatic G6Pase restoration (+0.28 activity) + low-dose extended nocturnal UCCS.",
            gene_tx_boost=0.28,
            doses=(
                DoseEvent(7.5, 0.85, 2.60),
                DoseEvent(12.5, 0.85, 2.60),
                DoseEvent(18.0, 0.85, 2.60),
                DoseEvent(23.5, 1.15, 3.00),
            ),
        ),
    ]


def simulate_patient(patient: PatientProfile, regimen: Regimen) -> dict[str, float]:
    """Run 48h deterministic compartment ODE and extract 24h evaluation metrics."""
    eff_g6pase = min(1.0, patient.residual_g6pase + regimen.gene_tx_boost)

    g = 90.0
    ins = 8.0
    g6p = 1.2
    lac = 1.8
    tg = 180.0

    active_boluses: list[list[float]] = []

    g_trace: list[float] = []
    lac_trace: list[float] = []
    tg_trace: list[float] = []
    g6p_trace: list[float] = []

    for step in range(TOTAL_STEPS):
        t_h = step * DT_HOURS
        tod = t_h % 24.0

        for d in regimen.doses:
            if abs(tod - d.hour) < (DT_HOURS * 0.5):
                load_mg_dl = d.dose_g_per_kg * 390.0
                active_boluses.append([load_mg_dl, d.release_tau_h, 0.0])

        ra_gut = 0.0
        remaining_boluses: list[list[float]] = []
        for b in active_boluses:
            rem, tau, age = b
            age_next = age + DT_HOURS
            k_rel = (1.0 / tau) * min(1.8, 0.35 + 1.45 * (age_next / tau))
            flux = min(rem / DT_HOURS, rem * k_rel)
            ra_gut += flux
            rem_next = rem - flux * DT_HOURS
            if rem_next > 0.05:
                remaining_boluses.append([rem_next, tau, age_next])
        active_boluses = remaining_boluses

        hypo_drive = 1.0 / (1.0 + math.exp((g - 74.0) / 5.5))
        hgo_demand = 68.0 + 78.0 * hypo_drive
        hgo_actual = eff_g6pase * hgo_demand * min(1.5, 0.75 + 0.35 * g6p)

        ins_effect = patient.insulin_sens * max(0.0, ins - 5.0)
        rd_glucose = 42.0 + 0.28 * max(0.0, g - 50.0) + 0.95 * ins_effect * (g / 90.0)

        dg_dt = ra_gut + hgo_actual - rd_glucose
        g = max(22.0, min(280.0, g + dg_dt * DT_HOURS))

        ins_target = 5.0 + 0.42 * max(0.0, g - 82.0) + 0.22 * max(0.0, ra_gut - 45.0)
        if g < 72.0:
            ins_target *= max(0.15, (g - 35.0) / 37.0)
        dins_dt = (ins_target - ins) / 0.45
        ins = max(2.0, ins + dins_dt * DT_HOURS)

        g6p_in = 0.55 + 1.85 * hypo_drive + 0.008 * max(0.0, ra_gut - 50.0)
        g6p_out = (0.65 * eff_g6pase + 0.42) * g6p
        g6p = max(0.4, min(6.5, g6p + (g6p_in - g6p_out) * DT_HOURS))

        lac_prod = 0.75 + 1.35 * max(0.0, g6p - 0.85) + 1.15 * hypo_drive * (1.0 - eff_g6pase)
        lac_clear = 0.88 * lac
        lac = max(0.6, min(14.0, lac + (lac_prod - lac_clear) * DT_HOURS))

        tg_target = 105.0 + patient.dnl_gain * (
            135.0 * max(0.0, g6p - 0.95) + 4.2 * max(0.0, ins - 14.0)
        ) * (1.0 - 0.55 * eff_g6pase)
        dtg_dt = (tg_target - tg) / 6.0
        tg = max(70.0, min(1800.0, tg + dtg_dt * DT_HOURS))

        if step >= EVAL_STEPS:
            g_trace.append(g)
            lac_trace.append(lac)
            tg_trace.append(tg)
            g6p_trace.append(g6p)

    mean_g = mean(g_trace)
    nadir_g = min(g_trace)
    peak_g = max(g_trace)
    tbr_70_pct = 100.0 * sum(1 for x in g_trace if x < 70.0) / len(g_trace)
    tbr_54_pct = 100.0 * sum(1 for x in g_trace if x < 54.0) / len(g_trace)
    tir_70_140_pct = 100.0 * sum(1 for x in g_trace if 70.0 <= x <= 140.0) / len(g_trace)

    mean_lac = mean(lac_trace)
    peak_lac = max(lac_trace)
    mean_tg = mean(tg_trace)
    peak_tg = max(tg_trace)
    mean_g6p = mean(g6p_trace)

    hca_stress = (
        0.35 * max(0.0, (mean_g6p - 1.0) / 1.5)
        + 0.25 * max(0.0, (peak_lac - 2.0) / 4.0)
        + 0.25 * max(0.0, (mean_tg - 150.0) / 300.0)
        + 0.15 * (tbr_70_pct / 20.0)
    )

    b1_pass = (
        nadir_g >= 70.0
        and peak_lac <= 2.8
        and mean_tg <= 300.0
        and hca_stress <= 0.35
    )

    return {
        "mean_glucose_mg_dl": mean_g,
        "nadir_glucose_mg_dl": nadir_g,
        "peak_glucose_mg_dl": peak_g,
        "tbr_70_pct": tbr_70_pct,
        "tbr_54_pct": tbr_54_pct,
        "tir_70_140_pct": tir_70_140_pct,
        "mean_lactate_mmol_l": mean_lac,
        "peak_lactate_mmol_l": peak_lac,
        "mean_tg_mg_dl": mean_tg,
        "peak_tg_mg_dl": peak_tg,
        "mean_g6p_index": mean_g6p,
        "hca_stress_index": hca_stress,
        "b1_pass": 1.0 if b1_pass else 0.0,
    }


def run_audit() -> dict:
    cohort = build_cohort()
    regimens = build_regimens()
    regimen_summaries: dict[str, dict] = {}

    for reg in regimens:
        per_patient = [simulate_patient(p, reg) for p in cohort]
        n = len(per_patient)
        agg = {
            "description": reg.description,
            "n_patients": n,
            "mean_glucose_mg_dl": round(mean(r["mean_glucose_mg_dl"] for r in per_patient), 2),
            "min_nadir_glucose_mg_dl": round(min(r["nadir_glucose_mg_dl"] for r in per_patient), 2),
            "mean_nadir_glucose_mg_dl": round(mean(r["nadir_glucose_mg_dl"] for r in per_patient), 2),
            "mean_tbr_70_pct": round(mean(r["tbr_70_pct"] for r in per_patient), 2),
            "mean_tbr_54_pct": round(mean(r["tbr_54_pct"] for r in per_patient), 2),
            "mean_tir_70_140_pct": round(mean(r["tir_70_140_pct"] for r in per_patient), 2),
            "mean_lactate_mmol_l": round(mean(r["mean_lactate_mmol_l"] for r in per_patient), 2),
            "max_peak_lactate_mmol_l": round(max(r["peak_lactate_mmol_l"] for r in per_patient), 2),
            "mean_peak_lactate_mmol_l": round(mean(r["peak_lactate_mmol_l"] for r in per_patient), 2),
            "mean_tg_mg_dl": round(mean(r["mean_tg_mg_dl"] for r in per_patient), 2),
            "max_tg_mg_dl": round(max(r["peak_tg_mg_dl"] for r in per_patient), 2),
            "mean_g6p_index": round(mean(r["mean_g6p_index"] for r in per_patient), 3),
            "mean_hca_stress_index": round(mean(r["hca_stress_index"] for r in per_patient), 3),
            "b1_pass_rate": round(sum(r["b1_pass"] for r in per_patient) / n, 4),
        }
        regimen_summaries[reg.name] = agg

    naive = regimen_summaries["naive_mean_glucose_optimizer"]
    b1_reg = regimen_summaries["coupled_b1_constrained_regimen"]
    gt_reg = regimen_summaries["gene_therapy_partial_rescue"]

    invariants = {
        "naive_achieves_euglycemic_mean_glucose": 85.0 <= naive["mean_glucose_mg_dl"] <= 115.0,
        "naive_masks_nocturnal_hypoglycemia": naive["mean_nadir_glucose_mg_dl"] < 60.0 and naive["mean_tbr_70_pct"] > 10.0,
        "naive_triggers_hyperlactatemia": naive["mean_peak_lactate_mmol_l"] > 3.5,
        "naive_elevates_triglycerides": naive["mean_tg_mg_dl"] > 300.0,
        "naive_fails_b1_benchmark": naive["b1_pass_rate"] == 0.0,
        "b1_constrained_eliminates_hypoglycemia": b1_reg["min_nadir_glucose_mg_dl"] >= 70.0 and b1_reg["mean_tbr_70_pct"] == 0.0,
        "b1_constrained_passes_b1_benchmark": b1_reg["b1_pass_rate"] == 1.0,
        "gene_therapy_passes_b1_benchmark": gt_reg["b1_pass_rate"] == 1.0,
    }
    assert all(invariants.values()), f"Audit invariants failed: {invariants}"

    return {
        "problem_id": "HLTH-20198",
        "benchmark_id": "HLTH-20198-B1",
        "title": "Coupled hepatic G6P-flux, nocturnal fasting-tolerance, and lactate/triglyceride/HCA safety audit in GSD-I",
        "cohort_size": len(cohort),
        "b1_thresholds": {
            "min_nadir_glucose_mg_dl": 70.0,
            "max_tbr_70_pct": 0.0,
            "max_peak_lactate_mmol_l": 2.8,
            "max_mean_tg_mg_dl": 300.0,
            "max_hca_stress_index": 0.35,
        },
        "regimens": regimen_summaries,
        "invariants": invariants,
    }


def main() -> None:
    results = run_audit()
    out_path = pathlib.Path(__file__).resolve().parent / "audit_hlth20198_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    for name, s in results["regimens"].items():
        print(
            f"  {name:32s} | meanG={s['mean_glucose_mg_dl']:6.1f} "
            f"| nadirG={s['mean_nadir_glucose_mg_dl']:5.1f} "
            f"| TBR70={s['mean_tbr_70_pct']:5.1f}% "
            f"| peakLac={s['mean_peak_lactate_mmol_l']:4.2f} "
            f"| meanTG={s['mean_tg_mg_dl']:6.1f} "
            f"| HCA={s['mean_hca_stress_index']:5.3f} "
            f"| B1={s['b1_pass_rate']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
