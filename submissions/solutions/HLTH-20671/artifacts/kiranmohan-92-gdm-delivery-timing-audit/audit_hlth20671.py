#!/usr/bin/env python3
"""Deterministic spec-audit & loophole simulation for HLTH-20671.

Audits the HLTH-20671 catalog card ("Timing of delivery in women with gestational
diabetes mellitus: still an open question", DOI: 10.36129/jog.2022.80) and
demonstrates two quantitative specification loopholes via seeded simulation
(seed=42, N=20,000 simulated GDM pregnancies):
  1. Immortal-time / gestational-age-at-delivery conditioning bias when
     observational cohorts condition on actual GA at delivery instead of
     emulating a sequential target trial at each gestational week.
  2. Pooling diet-controlled A1GDM with insulin-treated A2GDM (confounding by
     indication + opposing respiratory vs stillbirth/macrosomia tradeoffs).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

SEED = 42
N_PREGNANCIES = 20000
REPO_ROOT = Path(__file__).resolve().parents[5]
SHARD_PATH = REPO_ROOT / "web" / "data" / "shards" / "health-sciences.json"
RESULTS_PATH = Path(__file__).resolve().parent / "audit_hlth20671_results.json"


def audit_catalog_card() -> dict[str, Any]:
    """Inspect local catalog shard entry for HLTH-20671 if available."""
    card_summary: dict[str, Any] = {
        "problem_id": "HLTH-20671",
        "source_doi": "https://doi.org/10.36129/jog.2022.80",
        "publication_year": 2023,
        "cited_by_count": 1,
        "spec_audit_status": "community_audit_needed",
        "verifier_repo": "verifiers/pending/hlth-20671",
        "shard_found": False,
        "has_falsifiable_threshold": False,
        "has_dataset_spec": False,
        "has_target_trial_protocol": False,
    }
    if SHARD_PATH.exists():
        with SHARD_PATH.open("r", encoding="utf-8") as f:
            entries = json.load(f)
        for entry in entries:
            if entry.get("id") == "HLTH-20671":
                card_summary["shard_found"] = True
                card_summary["title"] = entry.get("title")
                card_summary["subfield"] = entry.get("subfield")
                card_summary["tier"] = entry.get("verification", {}).get("tier")
                card_summary["adapter"] = entry.get("verification", {}).get("adapter")
                card_summary["statement"] = entry.get("statement")
                card_summary["criteria"] = entry.get("verification", {}).get("criteria")
                break
    return card_summary


def simulate_gdm_cohort(seed: int = SEED, n: int = N_PREGNANCIES) -> dict[str, Any]:
    """Simulate N GDM pregnancies from 37+0 to 41+6 weeks to expose loopholes."""
    rng = random.Random(seed)

    # Weekly baseline hazards for A1GDM (diet-controlled, 65%) vs A2GDM (insulin, 35%)
    # Weeks: 37, 38, 39, 40, 41
    weeks = [37, 38, 39, 40, 41]
    stillbirth_haz_a1 = {37: 0.0003, 38: 0.0005, 39: 0.0010, 40: 0.0022, 41: 0.0045}
    stillbirth_haz_a2 = {37: 0.0008, 38: 0.0016, 39: 0.0038, 40: 0.0085, 41: 0.0160}

    # Neonatal respiratory morbidity (RDS/TTN -> NICU) if delivered in week w
    resp_risk_by_week = {37: 0.095, 38: 0.055, 39: 0.026, 40: 0.017, 41: 0.015}

    # Macrosomia / shoulder dystocia risk if delivered in week w
    dystocia_risk_a1 = {37: 0.010, 38: 0.016, 39: 0.025, 40: 0.040, 41: 0.062}
    dystocia_risk_a2 = {37: 0.022, 38: 0.036, 39: 0.062, 40: 0.105, 41: 0.155}

    # Observational clinician induction probabilities (confounding by indication:
    # A2GDM is induced much earlier at 38w than A1GDM)
    obs_induce_prob_a1 = {37: 0.04, 38: 0.14, 39: 0.42, 40: 0.68, 41: 1.00}
    obs_induce_prob_a2 = {37: 0.10, 38: 0.48, 39: 0.72, 40: 0.90, 41: 1.00}
    spont_labor_prob = {37: 0.08, 38: 0.18, 39: 0.34, 40: 0.50, 41: 1.00}

    # 1. Observational cohort simulation (for GA-conditioning & pooled confounding)
    obs_records: list[dict[str, Any]] = []
    for _ in range(n):
        subtype = "A2GDM" if rng.random() < 0.35 else "A1GDM"
        sb_haz = stillbirth_haz_a2 if subtype == "A2GDM" else stillbirth_haz_a1
        dys_risk = dystocia_risk_a2 if subtype == "A2GDM" else dystocia_risk_a1
        ind_prob = obs_induce_prob_a2 if subtype == "A2GDM" else obs_induce_prob_a1

        delivered_week = 41
        stillbirth = 0
        induced = 0
        for w in weeks:
            # Antepartum stillbirth during week w prior to live delivery
            if rng.random() < sb_haz[w]:
                delivered_week = w
                stillbirth = 1
                break
            # Planned induction or spontaneous labor in week w
            if rng.random() < ind_prob[w]:
                delivered_week = w
                induced = 1
                break
            if rng.random() < spont_labor_prob[w]:
                delivered_week = w
                break

        resp = 0 if stillbirth else (1 if rng.random() < resp_risk_by_week[delivered_week] else 0)
        dys = 0 if stillbirth else (1 if rng.random() < dys_risk[delivered_week] else 0)
        composite = 1 if (stillbirth or resp or dys) else 0
        obs_records.append(
            {
                "subtype": subtype,
                "delivered_week": delivered_week,
                "induced": induced,
                "stillbirth": stillbirth,
                "resp": resp,
                "dystocia": dys,
                "composite": composite,
            }
        )

    # Loophole A: Immortal-time / GA-at-delivery conditioning bias at week 39
    # Naive observational comparison: "delivered at 39w" vs "delivered at >=40w"
    del_39 = [r for r in obs_records if r["delivered_week"] == 39]
    del_40plus = [r for r in obs_records if r["delivered_week"] >= 40]
    naive_sb_39_pct = 100.0 * sum(r["stillbirth"] for r in del_39) / len(del_39)
    naive_sb_40plus_pct = 100.0 * sum(r["stillbirth"] for r in del_40plus) / len(del_40plus)

    # Proper Target-Trial Emulation (TTE) at 39+0 among pregnancies still ongoing at 39+0:
    # Strategy A: Planned IOL at 39+0 (deliver in week 39, no 40-41w antepartum exposure)
    # Strategy B: Expectant management at 39+0 (experience week 39 stillbirth hazard + 40-41w hazards)
    tte_n = n
    tte_iol39_sb = 0
    tte_iol39_comp = 0
    tte_exp39_sb = 0
    tte_exp39_comp = 0
    for _ in range(tte_n):
        subtype = "A2GDM" if rng.random() < 0.35 else "A1GDM"
        sb_haz = stillbirth_haz_a2 if subtype == "A2GDM" else stillbirth_haz_a1
        dys_risk = dystocia_risk_a2 if subtype == "A2GDM" else dystocia_risk_a1

        # Strategy A: deliver at 39+0 (live birth at 39w, zero 39w+ antepartum stillbirth)
        r_a = 1 if rng.random() < resp_risk_by_week[39] else 0
        d_a = 1 if rng.random() < dys_risk[39] else 0
        if r_a or d_a:
            tte_iol39_comp += 1

        # Strategy B: expectant management starting at 39+0
        sb_b = 0
        del_w = 41
        for w in [39, 40, 41]:
            if rng.random() < sb_haz[w]:
                sb_b = 1
                del_w = w
                break
            if w < 41 and rng.random() < spont_labor_prob[w]:
                del_w = w
                break
        r_b = 0 if sb_b else (1 if rng.random() < resp_risk_by_week[del_w] else 0)
        d_b = 0 if sb_b else (1 if rng.random() < dys_risk[del_w] else 0)
        tte_exp39_sb += sb_b
        if sb_b or r_b or d_b:
            tte_exp39_comp += 1

    tte_iol39_sb_pct = 100.0 * tte_iol39_sb / tte_n
    tte_exp39_sb_pct = 100.0 * tte_exp39_sb / tte_n
    tte_iol39_comp_pct = 100.0 * tte_iol39_comp / tte_n
    tte_exp39_comp_pct = 100.0 * tte_exp39_comp / tte_n

    # Loophole B: Pooled A1GDM + A2GDM confounding by indication in observational 38w vs 39w
    obs_38 = [r for r in obs_records if r["delivered_week"] == 38]
    obs_39 = [r for r in obs_records if r["delivered_week"] == 39]
    obs_pooled_comp_38_pct = 100.0 * sum(r["composite"] for r in obs_38) / len(obs_38)
    obs_pooled_comp_39_pct = 100.0 * sum(r["composite"] for r in obs_39) / len(obs_39)
    obs_38_a2_share_pct = 100.0 * sum(1 for r in obs_38 if r["subtype"] == "A2GDM") / len(obs_38)
    obs_39_a2_share_pct = 100.0 * sum(1 for r in obs_39 if r["subtype"] == "A2GDM") / len(obs_39)

    # True causal optimal delivery week by subtype (38, 39, 40) under clean planned IOL
    causal_by_subtype: dict[str, dict[str, float]] = {}
    for subtype in ["A1GDM", "A2GDM"]:
        dys_risk = dystocia_risk_a2 if subtype == "A2GDM" else dystocia_risk_a1
        sb_haz = stillbirth_haz_a2 if subtype == "A2GDM" else stillbirth_haz_a1
        week_comp: dict[str, float] = {}
        for target_w in [38, 39, 40]:
            comp_cnt = 0
            for _ in range(tte_n):
                sb = 0
                # Antepartum stillbirth risk accumulated from 38+0 up to target_w
                for w in range(38, target_w):
                    if rng.random() < sb_haz[w]:
                        sb = 1
                        break
                resp = 0 if sb else (1 if rng.random() < resp_risk_by_week[target_w] else 0)
                dys = 0 if sb else (1 if rng.random() < dys_risk[target_w] else 0)
                if sb or resp or dys:
                    comp_cnt += 1
            week_comp[f"week_{target_w}_composite_pct"] = round(100.0 * comp_cnt / tte_n, 3)
        causal_by_subtype[subtype] = week_comp

    return {
        "seed": seed,
        "n_pregnancies": n,
        "loophole_a_immortal_time_bias": {
            "naive_ga_conditioned_39w_stillbirth_pct": round(naive_sb_39_pct, 3),
            "naive_ga_conditioned_40plus_stillbirth_pct": round(naive_sb_40plus_pct, 3),
            "naive_apparent_39w_minus_40plus_sb_diff_pp": round(
                naive_sb_39_pct - naive_sb_40plus_pct, 3
            ),
            "tte_planned_iol_39w_stillbirth_pct": round(tte_iol39_sb_pct, 3),
            "tte_expectant_39w_stillbirth_pct": round(tte_exp39_sb_pct, 3),
            "tte_iol_39w_composite_pct": round(tte_iol39_comp_pct, 3),
            "tte_expectant_39w_composite_pct": round(tte_exp39_comp_pct, 3),
            "explanation": (
                "Conditioning on actual GA at delivery (>=40w) grants immortal time across week 39 "
                "and misattributes week-39 antepartum stillbirths to the 39w delivery arm, "
                "reversing or distorting the true causal benefit of 39w IOL seen in target-trial emulation."
            ),
        },
        "loophole_b_a1_a2_pooling_confounding": {
            "obs_38w_a2gdm_share_pct": round(obs_38_a2_share_pct, 2),
            "obs_39w_a2gdm_share_pct": round(obs_39_a2_share_pct, 2),
            "obs_pooled_38w_composite_pct": round(obs_pooled_comp_38_pct, 3),
            "obs_pooled_39w_composite_pct": round(obs_pooled_comp_39_pct, 3),
            "causal_optimal_by_subtype": causal_by_subtype,
            "explanation": (
                "A2GDM pregnancies have higher baseline stillbirth/dystocia risk and are "
                "preferentially induced at 38w, inflating observational 38w composite morbidity. "
                "Causally, A1GDM minimizes composite morbidity at 39-40w whereas A2GDM "
                "requires earlier 38-39w delivery."
            ),
        },
    }


def main() -> int:
    catalog_audit = audit_catalog_card()
    sim_results = simulate_gdm_cohort(seed=SEED, n=N_PREGNANCIES)
    payload = {
        "problem_id": "HLTH-20671",
        "catalog_audit": catalog_audit,
        "simulation": sim_results,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
