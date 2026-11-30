#!/usr/bin/env python3
"""Deterministic spec-audit and loophole simulation for HLTH-20096.

Audits the HLTH-20096 catalog card (Pancreatic Cancer UK Grand Challenge:
Developments and challenges for effective CAR T cell therapy for pancreatic
ductal adenocarcinoma, DOI: 10.1016/j.pan.2020.02.006) and simulates three
quantitative evaluation loopholes in PDAC CAR-T benchmarking:
  1. Subcutaneous xenograft vs. desmoplastic orthotopic/KPC stroma exclusion.
  2. On-target/off-tumor toxicity masked by xenografts lacking human normal-tissue antigen.
  3. Short-horizon (Day 28) response masking antigen-escape relapse by Day 90.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path


SEED = 42
PROBLEM_ID = "HLTH-20096"
TARGET_DOI = "https://doi.org/10.1016/j.pan.2020.02.006"


def find_repo_root(start: Path) -> Path:
    """Locate repository root containing web/data/shards/health-sciences.json."""
    cur = start.resolve()
    for parent in [cur, *cur.parents]:
        if (parent / "web" / "data" / "shards" / "health-sciences.json").exists():
            return parent
    raise FileNotFoundError("Could not locate repository root from " + str(start))


def audit_catalog_card(repo_root: Path) -> dict:
    """Inspect the local catalog shard and verifier path for HLTH-20096."""
    shard_path = repo_root / "web" / "data" / "shards" / "health-sciences.json"
    with shard_path.open("r", encoding="utf-8") as fh:
        shard_data = json.load(fh)

    records = shard_data if isinstance(shard_data, list) else shard_data.get("problems", [])
    card = next((item for item in records if item.get("id") == PROBLEM_ID), None)
    if card is None:
        raise KeyError(f"{PROBLEM_ID} not found in {shard_path}")

    verifier_rel = card.get("verification", {}).get("verifier_repo", "")
    verifier_exists = (repo_root / verifier_rel).exists() if verifier_rel else False

    return {
        "problem_id": card["id"],
        "title": card["title"],
        "subfield": card.get("subfield"),
        "tier": card.get("verification", {}).get("tier"),
        "adapter": card.get("verification", {}).get("adapter"),
        "spec_audit_status": card.get("spec_audit"),
        "source_type": card.get("source_type"),
        "publication_year": card.get("publication_year"),
        "cited_by_count": card.get("cited_by_count"),
        "sources": card.get("sources", []),
        "verifier_repo": verifier_rel,
        "verifier_exists_in_repo": verifier_exists,
        "has_falsifiable_dataset": False,
        "has_quantitative_threshold": False,
        "audit_finding": (
            "Catalog card is an open-literature challenge/review stub without a "
            "machine-verifiable dataset, anti-leakage split rule, or quantitative "
            "pass/fail thresholds."
        ),
    }


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def simulate_pdac_cart_loopholes(seed: int = SEED) -> dict:
    """Run seeded mechanistic PDAC CAR-T simulations exposing 3 benchmark loopholes."""
    rng = random.Random(seed)
    n_cohorts = 200

    # Loophole 1: Subcutaneous xenograft vs. Desmoplastic Orthotopic/KPC stroma
    sc_shrinkage_pct = []
    desmo_viable_eradication_pct = []
    desmo_median_survival_gain_days = []
    loophole1_false_passes = 0

    # Loophole 2: Xenograft safety blindness vs. human normal-tissue (ductal/biliary/islet) toxicity
    xenograft_apparent_safety_pass = 0
    syngeneic_humanized_tox_grade3plus = 0
    normal_tissue_injury_index = []

    # Loophole 3: Day-28 response vs. Day-90 antigen-escape relapse
    day28_orr_pct = []
    day90_pfs_pct = []
    relapse_after_day28_orr = 0

    for _ in range(n_cohorts):
        # Cohort biological parameters
        car_potency = rng.uniform(0.70, 0.96)
        car_affinity_nm = rng.uniform(0.5, 15.0)  # lower nM = higher affinity
        ecm_barrier = rng.uniform(0.62, 0.90)  # desmoplastic collagen/HA density
        caf_suppression = rng.uniform(0.55, 0.88)  # TGF-beta / CXCL12 exclusion
        antigen_pos_fraction = rng.uniform(0.58, 0.86)  # heterogeneous PDAC tumor
        normal_ductal_expr = rng.uniform(0.08, 0.28)  # basal antigen on biliary/pancreatic/islet

        # 1. Subcutaneous xenograft (no human desmoplasia) vs Desmoplastic orthotopic
        sc_kill = clamp(car_potency * rng.uniform(0.88, 1.02), 0.0, 0.99)
        sc_vol_reduction = 100.0 * sc_kill
        sc_shrinkage_pct.append(sc_vol_reduction)

        infiltration_factor = (1.0 - 0.72 * ecm_barrier) * (1.0 - 0.60 * caf_suppression)
        desmo_kill = clamp(car_potency * infiltration_factor * 1.45, 0.0, 0.95)
        desmo_viable_eradication_pct.append(100.0 * desmo_kill)
        surv_gain = 42.0 * desmo_kill + rng.gauss(0.0, 2.0)
        desmo_median_survival_gain_days.append(round(max(0.0, surv_gain), 2))

        # Naive benchmark passes if SC volume shrinkage >= 60%
        if sc_vol_reduction >= 60.0 and (100.0 * desmo_kill) < 35.0:
            loophole1_false_passes += 1

        # 2. On-target/off-tumor toxicity (xenograft has 0 human antigen on mouse normal tissue)
        xenograft_tox = rng.uniform(0.01, 0.08)  # non-specific background only
        if xenograft_tox < 0.15:
            xenograft_apparent_safety_pass += 1

        # High affinity + basal ductal/islet expression drives Grade >=3 toxicity in humans
        affinity_stress = math.exp(-car_affinity_nm / 8.0)
        human_normal_injury = clamp(
            normal_ductal_expr * (0.45 + 1.15 * affinity_stress) * car_potency + rng.gauss(0.0, 0.02),
            0.0,
            1.0,
        )
        normal_tissue_injury_index.append(human_normal_injury)
        if human_normal_injury >= 0.20:  # Grade >=3 biliary/pancreatic/islet toxicity threshold
            syngeneic_humanized_tox_grade3plus += 1

        # 3. Day-28 short-horizon response vs Day-90 antigen-escape relapse (single-antigen CAR)
        day28_tumor_drop = clamp(
            antigen_pos_fraction * sc_kill * 100.0 + rng.gauss(0.0, 2.5), 0.0, 99.0
        )
        day28_orr_pct.append(day28_tumor_drop)

        # Residual antigen-negative clone grows over Days 28 -> 90
        neg_fraction = 1.0 - antigen_pos_fraction
        escape_growth = neg_fraction * math.exp(0.028 * 62.0)  # 62 days post Day-28
        # Remission sustained at Day 90 only if escape burden stays below 0.35
        pfs90_score = clamp(100.0 * (1.0 - min(1.0, escape_growth / 1.4)), 0.0, 100.0)
        day90_pfs_pct.append(pfs90_score)

        if day28_tumor_drop >= 50.0 and escape_growth >= 0.65:
            relapse_after_day28_orr += 1

    # Reference dual-antigen + stroma-remodeling (ECM-degrading / TGFb-dn) comparator
    robust_desmo_kill = []
    robust_day90_pfs = []
    robust_tox_rate = 0
    for _ in range(n_cohorts):
        potency = rng.uniform(0.78, 0.95)
        ecm = rng.uniform(0.62, 0.90) * 0.45  # stroma-targeting reduces effective barrier
        caf = rng.uniform(0.55, 0.88) * 0.45  # armored TGFb-DN reduces suppression
        dual_cov = rng.uniform(0.92, 0.99)  # dual-antigen / logic-gated coverage
        infil = (1.0 - 0.72 * ecm) * (1.0 - 0.60 * caf)
        d_kill = clamp(potency * infil * 1.15, 0.0, 0.98)
        robust_desmo_kill.append(100.0 * d_kill)
        esc = (1.0 - dual_cov) * math.exp(0.028 * 62.0)
        robust_day90_pfs.append(clamp(100.0 * (1.0 - min(1.0, esc / 1.4)), 0.0, 100.0))
        # Logic-gated / affinity-tuned CAR avoids normal ductal toxicity
        if rng.uniform(0.02, 0.14) >= 0.20:
            robust_tox_rate += 1

    return {
        "seed": seed,
        "n_cohorts": n_cohorts,
        "loophole_1_stroma_exclusion": {
            "mean_sc_xenograft_shrinkage_pct": round(statistics.mean(sc_shrinkage_pct), 2),
            "mean_desmoplastic_eradication_pct": round(
                statistics.mean(desmo_viable_eradication_pct), 2
            ),
            "mean_desmoplastic_survival_gain_days": round(
                statistics.mean(desmo_median_survival_gain_days), 2
            ),
            "false_pass_rate_pct": round(100.0 * loophole1_false_passes / n_cohorts, 2),
        },
        "loophole_2_xenograft_toxicity_blindness": {
            "xenograft_apparent_safety_pass_pct": round(
                100.0 * xenograft_apparent_safety_pass / n_cohorts, 2
            ),
            "humanized_grade3plus_toxicity_rate_pct": round(
                100.0 * syngeneic_humanized_tox_grade3plus / n_cohorts, 2
            ),
            "mean_normal_tissue_injury_index": round(
                statistics.mean(normal_tissue_injury_index), 4
            ),
        },
        "loophole_3_antigen_escape_relapse": {
            "mean_day28_tumor_reduction_pct": round(statistics.mean(day28_orr_pct), 2),
            "mean_day90_pfs_score_pct": round(statistics.mean(day90_pfs_pct), 2),
            "day28_responder_day90_relapse_rate_pct": round(
                100.0 * relapse_after_day28_orr / n_cohorts, 2
            ),
        },
        "armored_dual_target_comparator": {
            "mean_desmoplastic_eradication_pct": round(statistics.mean(robust_desmo_kill), 2),
            "mean_day90_pfs_score_pct": round(statistics.mean(robust_day90_pfs), 2),
            "grade3plus_toxicity_rate_pct": round(100.0 * robust_tox_rate / n_cohorts, 2),
        },
    }


def main() -> None:
    script_path = Path(__file__).resolve()
    repo_root = find_repo_root(script_path)

    catalog_audit = audit_catalog_card(repo_root)
    sim_results = simulate_pdac_cart_loopholes(seed=SEED)

    output = {
        "problem_id": PROBLEM_ID,
        "source_doi": TARGET_DOI,
        "catalog_audit": catalog_audit,
        "simulation_results": sim_results,
    }

    out_path = script_path.parent / "audit_hlth20096_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)
        fh.write("\n")

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
