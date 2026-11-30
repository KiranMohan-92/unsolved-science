#!/usr/bin/env python3
"""Deterministic spec audit and loophole simulation for LIFE-20226.

Audits the LIFE-20226 catalog card ("Response: Promise and open questions of
optogenetic vision restoration by MCO", DOI: 10.1016/j.ymthe.2025.04.018) and
quantifies three clinical/biophysical evaluation loopholes in MCO-010
optogenetic vision restoration trials using a seeded (seed=42) simulation:
  1. High-luminance high-contrast single-optotype BCVA vs. mesopic/low-contrast
     functional mobility dissociation.
  2. Sham/learning-effect and test-retest variability inflation in unadjusted
     baseline-referenced responder thresholds.
  3. Unmeasured inner-retinal / bipolar-cell degeneration (INL integrity)
     confounding in pooled cohort analyses.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
PROBLEM_ID = "LIFE-20226"
SOURCE_DOI = "https://doi.org/10.1016/j.ymthe.2025.04.018"


def _find_repo_root(start: Path) -> Path:
    for parent in [start, *start.parents]:
        if (parent / "web" / "data" / "shards" / "life-sciences.json").is_file():
            return parent
    raise FileNotFoundError("Could not locate repository root containing life-sciences.json")


def audit_catalog_card(repo_root: Path) -> dict[str, Any]:
    """Verify LIFE-20226 catalog metadata and identify specification gaps."""
    shard_path = repo_root / "web" / "data" / "shards" / "life-sciences.json"
    entries = json.loads(shard_path.read_text(encoding="utf-8"))
    card = next((item for item in entries if item.get("id") == PROBLEM_ID), None)
    if card is None:
        raise KeyError(f"{PROBLEM_ID} not found in {shard_path}")

    verifier_rel = card.get("verification", {}).get("verifier_repo", "")
    verifier_exists = (repo_root / verifier_rel).exists() if verifier_rel else False
    title = str(card.get("title", ""))
    statement = str(card.get("statement", ""))

    return {
        "problem_id": PROBLEM_ID,
        "title": title,
        "is_response_or_letter_stub": title.lower().startswith("response:"),
        "publication_year": card.get("publication_year"),
        "cited_by_count": card.get("cited_by_count"),
        "spec_audit_flag": card.get("spec_audit"),
        "tier": card.get("verification", {}).get("tier"),
        "adapter": card.get("verification", {}).get("adapter"),
        "verifier_repo": verifier_rel,
        "verifier_exists_in_repo": verifier_exists,
        "source_url": card.get("sources", [{}])[0].get("url"),
        "statement_has_quantitative_threshold": any(ch.isdigit() for ch in statement.replace("2025", "").replace("2 citations", "")),
        "statement_length_chars": len(statement),
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def run_loophole_simulations(seed: int = SEED) -> dict[str, Any]:
    """Run deterministic Monte Carlo simulations (N=1000/arm) for MCO-010 loopholes."""
    rng = np.random.default_rng(seed)
    n_per_arm = 1000

    # Latent inner-retinal / ON-bipolar-cell integrity index in [0, 1]
    # Reflects heterogeneous retinal remodeling in advanced RP / Stargardt cohorts.
    inl_integrity_mco = rng.beta(a=2.2, b=2.0, size=n_per_arm)
    inl_integrity_sham = rng.beta(a=2.2, b=2.0, size=n_per_arm)

    # Baseline visual acuity in logMAR (severe vision loss: ~1.8 to 2.4 logMAR)
    baseline_logmar_mco = np.clip(rng.normal(2.10, 0.16, size=n_per_arm), 1.60, 2.50)
    baseline_logmar_sham = np.clip(rng.normal(2.10, 0.16, size=n_per_arm), 1.60, 2.50)

    # Measurement noise (test-retest SD ~ 0.19 logMAR in ultra-low vision)
    # Plus non-specific eccentric-fixation learning / placebo drift (~0.12 logMAR)
    noise_base_mco = rng.normal(0.0, 0.13, size=n_per_arm)
    noise_base_sham = rng.normal(0.0, 0.13, size=n_per_arm)
    noise_fu_mco = rng.normal(0.0, 0.14, size=n_per_arm)
    noise_fu_sham = rng.normal(0.0, 0.14, size=n_per_arm)

    learning_mco = rng.normal(0.12, 0.08, size=n_per_arm)
    learning_sham = rng.normal(0.12, 0.08, size=n_per_arm)

    # Mechanistic MCO-010 photopic high-contrast single-optotype gain (logMAR reduction)
    # Depends strongly on surviving ON-bipolar-cell integrity (inl_integrity_mco).
    # High luminance (300 cd/m^2, 100% contrast) drives channelrhodopsin-derived opsin.
    photopic_true_gain_mco = 0.42 * (inl_integrity_mco ** 1.25)

    obs_base_mco = baseline_logmar_mco + noise_base_mco
    obs_base_sham = baseline_logmar_sham + noise_base_sham

    # Follow-up observed photopic high-contrast logMAR (lower is better)
    obs_fu_photopic_mco = baseline_logmar_mco - photopic_true_gain_mco - learning_mco + noise_fu_mco
    obs_fu_photopic_sham = baseline_logmar_sham - learning_sham + noise_fu_sham

    # Apparent photopic gain (positive = improvement in logMAR)
    apparent_photopic_gain_mco = obs_base_mco - obs_fu_photopic_mco
    apparent_photopic_gain_sham = obs_base_sham - obs_fu_photopic_sham

    # Loophole 2: Unadjusted >= 0.30 logMAR responder threshold
    photopic_responder_mco = apparent_photopic_gain_mco >= 0.30
    photopic_responder_sham = apparent_photopic_gain_sham >= 0.30

    # Loophole 1: Mesopic / low-contrast mobility task (e.g. 5 cd/m^2, 20% contrast)
    # Optogenetic opsins lack rod/cone biochemical amplification; under mesopic/low-contrast
    # conditions, effective SNR drops sharply unless INL integrity is high.
    mesopic_true_gain_mco = 0.14 * (inl_integrity_mco ** 1.6)
    obs_fu_mesopic_mco = baseline_logmar_mco - mesopic_true_gain_mco - 0.5 * learning_mco + rng.normal(0.0, 0.16, size=n_per_arm)
    obs_fu_mesopic_sham = baseline_logmar_sham - 0.5 * learning_sham + rng.normal(0.0, 0.16, size=n_per_arm)

    apparent_mesopic_gain_mco = obs_base_mco - obs_fu_mesopic_mco
    apparent_mesopic_gain_sham = obs_base_sham - obs_fu_mesopic_sham

    # Multi-luminance mobility test (MLMT) pass probability at mesopic 4-10 lux
    mlmt_logit_mco = -2.2 + 2.6 * apparent_mesopic_gain_mco + 0.8 * inl_integrity_mco
    mlmt_logit_sham = -2.2 + 2.6 * apparent_mesopic_gain_sham + 0.8 * inl_integrity_sham
    mlmt_pass_mco = rng.random(n_per_arm) < _sigmoid(mlmt_logit_mco)
    mlmt_pass_sham = rng.random(n_per_arm) < _sigmoid(mlmt_logit_sham)

    # Photopic responders who FAIL mesopic mobility
    photopic_resp_idx = np.where(photopic_responder_mco)[0]
    dissociation_rate = float(np.mean(~mlmt_pass_mco[photopic_resp_idx])) if len(photopic_resp_idx) > 0 else 0.0

    # Loophole 3: INL / bipolar-cell degeneration stratification
    preserved_mask_mco = inl_integrity_mco >= 0.60
    remodeled_mask_mco = inl_integrity_mco <= 0.35
    preserved_mask_sham = inl_integrity_sham >= 0.60
    remodeled_mask_sham = inl_integrity_sham <= 0.35

    net_photopic_gain_pooled = float(np.mean(apparent_photopic_gain_mco) - np.mean(apparent_photopic_gain_sham))
    net_photopic_gain_preserved = float(
        np.mean(apparent_photopic_gain_mco[preserved_mask_mco])
        - np.mean(apparent_photopic_gain_sham[preserved_mask_sham])
    )
    net_photopic_gain_remodeled = float(
        np.mean(apparent_photopic_gain_mco[remodeled_mask_mco])
        - np.mean(apparent_photopic_gain_sham[remodeled_mask_sham])
    )

    net_mesopic_gain_pooled = float(np.mean(apparent_mesopic_gain_mco) - np.mean(apparent_mesopic_gain_sham))

    # Strict composite responder: photopic >= 0.30 AND mesopic >= 0.20 AND MLMT pass
    strict_responder_mco = (apparent_photopic_gain_mco >= 0.30) & (apparent_mesopic_gain_mco >= 0.20) & mlmt_pass_mco
    strict_responder_sham = (apparent_photopic_gain_sham >= 0.30) & (apparent_mesopic_gain_sham >= 0.20) & mlmt_pass_sham

    return {
        "seed": seed,
        "n_per_arm": n_per_arm,
        "loophole_1_luminance_contrast_dissociation": {
            "mco_photopic_mean_gain_logmar": round(float(np.mean(apparent_photopic_gain_mco)), 4),
            "mco_mesopic_mean_gain_logmar": round(float(np.mean(apparent_mesopic_gain_mco)), 4),
            "mco_photopic_responder_rate": round(float(np.mean(photopic_responder_mco)), 4),
            "mco_mlmt_mesopic_pass_rate": round(float(np.mean(mlmt_pass_mco)), 4),
            "sham_mlmt_mesopic_pass_rate": round(float(np.mean(mlmt_pass_sham)), 4),
            "photopic_responder_failing_mesopic_mlmt_rate": round(dissociation_rate, 4),
        },
        "loophole_2_sham_learning_inflation": {
            "sham_photopic_mean_gain_logmar": round(float(np.mean(apparent_photopic_gain_sham)), 4),
            "sham_unadjusted_030_responder_rate": round(float(np.mean(photopic_responder_sham)), 4),
            "net_sham_subtracted_photopic_gain_logmar": round(net_photopic_gain_pooled, 4),
            "net_sham_subtracted_mesopic_gain_logmar": round(net_mesopic_gain_pooled, 4),
            "strict_composite_responder_rate_mco": round(float(np.mean(strict_responder_mco)), 4),
            "strict_composite_responder_rate_sham": round(float(np.mean(strict_responder_sham)), 4),
        },
        "loophole_3_inl_degeneration_confounding": {
            "preserved_inl_net_photopic_gain_logmar": round(net_photopic_gain_preserved, 4),
            "remodeled_inl_net_photopic_gain_logmar": round(net_photopic_gain_remodeled, 4),
            "pooled_vs_preserved_attenuation_ratio": round(
                net_photopic_gain_pooled / max(net_photopic_gain_preserved, 1e-6), 4
            ),
            "preserved_vs_remodeled_gap_logmar": round(
                net_photopic_gain_preserved - net_photopic_gain_remodeled, 4
            ),
        },
    }


def main() -> int:
    script_path = Path(__file__).resolve()
    repo_root = _find_repo_root(script_path)
    catalog_audit = audit_catalog_card(repo_root)
    sim_results = run_loophole_simulations(SEED)

    output = {
        "problem_id": PROBLEM_ID,
        "source_doi": SOURCE_DOI,
        "catalog_audit": catalog_audit,
        "simulation_results": sim_results,
    }

    out_path = script_path.parent / "audit_life20226_results.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote audit results to {out_path}")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
