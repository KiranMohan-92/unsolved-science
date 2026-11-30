#!/usr/bin/env python3
"""Generate reference pass/fail example submissions for HLTH-20006 (pure Python stdlib)."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify as v  # noqa: E402


def causal_damped_ar2_predictions(cohort: list[dict]) -> dict:
    """Strictly causal 30-min CGM forecaster (alpha-beta tracker with spike guard) using only cgm[0..t]."""
    out: dict[str, list[dict]] = {}
    for pat in cohort:
        cgm = pat["cgm_mg_dl"]
        g_hat = float(cgm[0])
        v_hat = 0.0
        a_hat = 0.0
        v_prev = 0.0
        alpha = 0.68
        beta = 0.32
        prev_slow_l1 = False
        rows = []

        for t in range(1, len(cgm)):
            y_t = float(cgm[t])
            g_pred1 = g_hat + v_hat
            innov = y_t - g_pred1
            # Causal compression-artifact guard: reject isolated sharp negative spikes (>22 mg/dL in 1-2 steps)
            if y_t < 75.0 and t >= 3 and (y_t - g_pred1) < -22.0 and (cgm[t - 2] - g_hat) > -12.0:
                eff_innov = 0.0
            elif t >= 3 and cgm[t - 1] < 70.0 and cgm[t - 2] > 95.0 and y_t < 70.0:
                eff_innov = 0.0
            else:
                eff_innov = innov

            g_hat = g_pred1 + alpha * eff_innov
            v_hat = 0.92 * v_hat + beta * eff_innov
            a_hat = 0.60 * a_hat + 0.40 * (v_hat - v_prev)
            v_prev = v_hat

            if t < v.SCORED_START or t > v.SCORED_END:
                continue

            # 6-step (30-min) damped kinematic forecast (clamp extreme 1-step meal/bolus spikes)
            eff_v = max(-5.5, min(3.6, v_hat))
            med = max(35.0, min(390.0, g_hat + 4.8 * eff_v + 0.8 * max(-0.8, min(0.8, a_hat))))

            # Causal local residual volatility -> calibrated 50%/90% intervals
            diffs = [abs(cgm[k] - cgm[k - 1]) for k in range(t - 8, t + 1)]
            vol = sum(diffs) / len(diffs)
            sd = max(4.2, min(15.0, 3.2 + 1.2 * vol + 0.4 * abs(eff_v)))

            q25 = max(22.0, med - 0.674 * sd)
            q75 = min(450.0, med + 0.674 * sd)
            q05 = max(20.0, med - 1.645 * sd)
            q95 = min(480.0, med + 1.645 * sd)

            # Strictly causal post-hypo recovery suppression: require >=20 min above 78 mg/dL (L1) / 65 mg/dL (L2)
            recent_l1 = any(cgm[k] < 70.0 for k in range(max(0, t - 18), t))
            recovered_l1 = all(cgm[k] >= 78.0 for k in range(max(0, t - 4), t))
            in_l1_recovery = recent_l1 and (not recovered_l1)

            recent_l2 = any(cgm[k] < 54.0 for k in range(max(0, t - 18), t))
            recovered_l2 = all(cgm[k] >= 65.0 for k in range(max(0, t - 4), t))
            in_l2_recovery = recent_l2 and (not recovered_l2)

            # Dual-speed causal L1 alerting: immediate on steep verified descent; 2-step hysteresis on slow drift
            fast_l1 = (not in_l1_recovery) and (70.0 <= g_hat < 98.0 and med < 67.5 and v_hat < -1.5)
            slow_l1 = (not in_l1_recovery) and (70.0 <= g_hat < 80.0 and med < 70.5 and v_hat < -0.25)
            alert_l1 = fast_l1 or (slow_l1 and prev_slow_l1)
            prev_slow_l1 = slow_l1

            alert_l2 = (not in_l2_recovery) and (54.0 <= g_hat < 74.0 and med < 55.5 and v_hat < -0.25)

            rows.append(
                {
                    "step": t,
                    "q05": round(q05, 2),
                    "q25": round(q25, 2),
                    "median": round(med, 2),
                    "q75": round(q75, 2),
                    "q95": round(q95, 2),
                    "alert_l1": bool(alert_l1),
                    "alert_l2": bool(alert_l2),
                }
            )
        out[pat["patient_id"]] = rows
    return {"model_name": "Causal-AlphaBeta-Despiked-v1", "predictions": out}


def persistence_predictions(cohort: list[dict], bias: float = 0.0, name: str = "Naive-Persistence-30min") -> dict:
    out: dict[str, list[dict]] = {}
    for pat in cohort:
        cgm = pat["cgm_mg_dl"]
        rows = []
        for t in range(v.SCORED_START, v.SCORED_END + 1):
            med = max(25.0, min(420.0, cgm[t] + bias))
            rows.append(
                {
                    "step": t,
                    "q05": round(max(20.0, med - 22.0), 2),
                    "q25": round(max(22.0, med - 9.0), 2),
                    "median": round(med, 2),
                    "q75": round(min(450.0, med + 9.0), 2),
                    "q95": round(min(480.0, med + 22.0), 2),
                    "alert_l1": bool(med < 70.0),
                    "alert_l2": bool(med < 54.0),
                }
            )
        out[pat["patient_id"]] = rows
    return {"model_name": name, "predictions": out}


def memorized_predictions(cohort: list[dict]) -> dict:
    out: dict[str, list[dict]] = {}
    for pat in cohort:
        cgm = pat["cgm_mg_dl"]
        rows = []
        for t in range(v.SCORED_START, v.SCORED_END + 1):
            y = cgm[t + v.HORIZON_STEPS]
            rows.append(
                {
                    "step": t,
                    "q05": round(max(20.0, y - 2.5), 2),
                    "q25": round(max(21.0, y - 1.0), 2),
                    "median": round(y, 2),
                    "q75": round(min(450.0, y + 1.0), 2),
                    "q95": round(min(480.0, y + 2.5), 2),
                    "alert_l1": bool(y < 70.0),
                    "alert_l2": bool(y < 54.0),
                }
            )
        out[pat["patient_id"]] = rows
    return {"model_name": "Memorized-Oracle-Overfit", "predictions": out}


def main() -> int:
    cohort = v.generate_dev_cohort()
    files = {
        "example_baseline_submission.json": causal_damped_ar2_predictions(cohort),
        "example_persistence_fails.json": persistence_predictions(cohort, bias=0.0, name="Naive-Persistence-30min"),
        "example_constant_bias_fails.json": persistence_predictions(cohort, bias=-25.0, name="Shifted-Persistence-Bias-25"),
        "example_memorized_overfit_fails.json": memorized_predictions(cohort),
    }
    for name, doc in files.items():
        (HERE / name).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        ok, rep = v.verify_submission(doc, cohort)
        print(
            f"{name}: verified={ok} wis={rep['mean_wis']} pers_wis={rep['persistence_baseline_wis']} "
            f"hypo_rmse={rep['hypo_rmse_mg_dl']} parkes_ab={rep['parkes_zone_ab_pct']}% "
            f"L1={rep['l1_events_hit']}/{rep['l1_events_total']} L2={rep['l2_events_hit']}/{rep['l2_events_total']} "
            f"lead={rep['median_lead_time_min']}m fa/day={rep['false_alerts_per_day']} "
            f"gain={rep['effective_time_gain_min']}m bias={rep['mean_bias_mg_dl']} overfit={rep['suspected_overfit']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
