#!/usr/bin/env python3
"""Deterministic specification audit and loophole simulation for HLTH-20289.

Audits the HLTH-20289 catalog card (2012 IJMS review stub, doi:10.3390/ijms14010030,
missing verifier at verifiers/pending/hlth-20289) and runs a seeded (seed=42)
numerical simulation exposing three major target-discovery and biomarker
evaluation loopholes in Gastroenteropancreatic Neuroendocrine Tumors (GEP-NETs):
  1. Pooled PanNET vs. GI-NET bulk expression hiding functional subtype
     heterogeneity (non-functional PanNET, insulinoma, glucagonoma, midgut GI-NET).
  2. WHO Grade / Ki-67 proliferation confounding and patient-vs-lesion split leakage.
  3. 2D monolayer cell-line IC50 vs. 3D tumoroid/organoid & PRRT-resistant PFS mismatch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact AUROC via Mann-Whitney U rank statistic."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=float)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    rank_sum_pos = float(np.sum(orig_ranks[pos]))
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute step-wise average precision (PR-AUC)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / (tp + fp)
    return float(np.sum(precision[y_sorted == 1]) / n_pos)


def compute_spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation between two 1D arrays."""
    rx = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float)
    ry = np.argsort(np.argsort(y, kind="mergesort"), kind="mergesort").astype(float)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def simulate_subtype_heterogeneity(rng: np.random.Generator) -> dict[str, Any]:
    """Loophole 1: Pooled PanNET/GI-NET bulk expression masks subtype targets."""
    # Subtypes: 0=NF-PanNET (n=80), 1=Insulinoma (n=60), 2=Glucagonoma (n=40), 3=Midgut GI-NET (n=120)
    counts = {"nf_pannet": 80, "insulinoma": 60, "glucagonoma": 40, "midgut_ginet": 120}
    subtypes = np.concatenate([
        np.full(counts["nf_pannet"], "nf_pannet"),
        np.full(counts["insulinoma"], "insulinoma"),
        np.full(counts["glucagonoma"], "glucagonoma"),
        np.full(counts["midgut_ginet"], "midgut_ginet"),
    ])
    n_total = len(subtypes)

    # Candidate target expression (log2 TPM z-like scale) + normal control reference
    # GLP1R: high in insulinoma (+2.4), low in midgut GI-NET (-1.1), near 0 in NF-PanNET/glucagonoma
    glp1r = np.empty(n_total, dtype=float)
    glp1r[subtypes == "nf_pannet"] = rng.normal(0.1, 0.7, counts["nf_pannet"])
    glp1r[subtypes == "insulinoma"] = rng.normal(2.4, 0.6, counts["insulinoma"])
    glp1r[subtypes == "glucagonoma"] = rng.normal(-0.3, 0.6, counts["glucagonoma"])
    glp1r[subtypes == "midgut_ginet"] = rng.normal(-1.1, 0.7, counts["midgut_ginet"])

    # DAXX/ATRX loss score (high = pathway loss/altered): enriched in NF-PanNET (+2.1), low elsewhere (-0.8)
    daxx_loss = np.empty(n_total, dtype=float)
    daxx_loss[subtypes == "nf_pannet"] = rng.normal(2.1, 0.7, counts["nf_pannet"])
    daxx_loss[subtypes == "insulinoma"] = rng.normal(-0.9, 0.6, counts["insulinoma"])
    daxx_loss[subtypes == "glucagonoma"] = rng.normal(-0.4, 0.6, counts["glucagonoma"])
    daxx_loss[subtypes == "midgut_ginet"] = rng.normal(-1.0, 0.6, counts["midgut_ginet"])

    # SSTR2 expression: high in midgut GI-NET & NF-PanNET, bimodal/lower in insulinoma (55% SSTR2-low)
    sstr2 = np.empty(n_total, dtype=float)
    sstr2[subtypes == "nf_pannet"] = rng.normal(1.6, 0.7, counts["nf_pannet"])
    ins_low = rng.random(counts["insulinoma"]) < 0.55
    sstr2_ins = np.where(
        ins_low,
        rng.normal(-0.9, 0.5, counts["insulinoma"]),
        rng.normal(1.5, 0.5, counts["insulinoma"]),
    )
    sstr2[subtypes == "insulinoma"] = sstr2_ins
    sstr2[subtypes == "glucagonoma"] = rng.normal(1.2, 0.7, counts["glucagonoma"])
    sstr2[subtypes == "midgut_ginet"] = rng.normal(1.8, 0.6, counts["midgut_ginet"])

    # Pooled GEP-NET vs. matched normal tissue (n=100 normal controls, mean=0.0, sd=0.7)
    normal_glp1r = rng.normal(0.0, 0.7, 100)
    normal_daxx = rng.normal(0.0, 0.7, 100)

    pooled_glp1r_auroc = compute_auroc(
        np.concatenate([np.ones(n_total, dtype=int), np.zeros(100, dtype=int)]),
        np.concatenate([glp1r, normal_glp1r]),
    )
    insulinoma_glp1r_auroc = compute_auroc(
        (subtypes == "insulinoma").astype(int),
        glp1r,
    )
    pooled_daxx_auroc = compute_auroc(
        np.concatenate([np.ones(n_total, dtype=int), np.zeros(100, dtype=int)]),
        np.concatenate([daxx_loss, normal_daxx]),
    )
    nfpannet_daxx_auroc = compute_auroc(
        (subtypes == "nf_pannet").astype(int),
        daxx_loss,
    )

    # SSTR2 PRRT eligibility (threshold SSTR2 > 0.5)
    sstr2_positive_rate_pooled = float(np.mean(sstr2 > 0.5))
    sstr2_positive_rate_insulinoma = float(np.mean(sstr2[subtypes == "insulinoma"] > 0.5))
    sstr2_positive_rate_midgut = float(np.mean(sstr2[subtypes == "midgut_ginet"] > 0.5))

    return {
        "n_total_tumors": n_total,
        "subtype_counts": counts,
        "glp1r_pooled_vs_normal_auroc": round(pooled_glp1r_auroc, 4),
        "glp1r_insulinoma_stratified_auroc": round(insulinoma_glp1r_auroc, 4),
        "glp1r_masking_delta_auroc": round(insulinoma_glp1r_auroc - pooled_glp1r_auroc, 4),
        "daxx_loss_pooled_vs_normal_auroc": round(pooled_daxx_auroc, 4),
        "daxx_loss_nfpannet_stratified_auroc": round(nfpannet_daxx_auroc, 4),
        "daxx_loss_masking_delta_auroc": round(nfpannet_daxx_auroc - pooled_daxx_auroc, 4),
        "sstr2_positive_rate_pooled": round(sstr2_positive_rate_pooled, 4),
        "sstr2_positive_rate_midgut_ginet": round(sstr2_positive_rate_midgut, 4),
        "sstr2_positive_rate_insulinoma": round(sstr2_positive_rate_insulinoma, 4),
    }


def simulate_ki67_and_split_leakage(rng: np.random.Generator) -> dict[str, Any]:
    """Loophole 2: Ki-67/WHO grade confounding and patient-vs-lesion split leakage."""
    n_patients = 120
    lesions_per_patient = 3
    n_samples = n_patients * lesions_per_patient

    patient_ids = np.repeat(np.arange(n_patients), lesions_per_patient)
    # WHO Grade per patient: G1 (Ki-67 <3%, 45%), G2 (3-20%, 40%), G3 (>20%, 15%)
    patient_grades = rng.choice([1, 2, 3], size=n_patients, p=[0.45, 0.40, 0.15])
    patient_ki67 = np.where(
        patient_grades == 1,
        rng.uniform(0.5, 2.8, n_patients),
        np.where(
            patient_grades == 2,
            rng.uniform(3.2, 19.5, n_patients),
            rng.uniform(21.0, 65.0, n_patients),
        ),
    )
    # Clonal patient-level latent signature + true independent mTOR/VEGF response driver
    patient_clonal_sig = rng.normal(0.0, 1.3, n_patients)
    patient_true_driver = rng.normal(0.0, 1.0, n_patients)

    sample_grade = np.repeat(patient_grades, lesions_per_patient)
    sample_ki67 = np.repeat(patient_ki67, lesions_per_patient) + rng.normal(0.0, 0.4, n_samples)
    sample_ki67 = np.clip(sample_ki67, 0.2, 80.0)

    # Candidate proliferation-confounded target (e.g., AURKA/CDK4): tracks log(Ki-67) strongly
    log_ki67 = np.log1p(sample_ki67)
    aurka_expr = 0.85 * (log_ki67 - np.mean(log_ki67)) / np.std(log_ki67) + rng.normal(0.0, 0.45, n_samples)

    # Patient-clonal biomarker (includes strong patient-specific batch/clonal fingerprint)
    clonal_biomarker = (
        0.55 * np.repeat(patient_true_driver, lesions_per_patient)
        + 0.90 * np.repeat(patient_clonal_sig, lesions_per_patient)
        + rng.normal(0.0, 0.35, n_samples)
    )

    # Progression within 18 months driven primarily by Ki-67/grade + modest true driver
    prog_logit = -0.8 + 1.15 * ((log_ki67 - np.mean(log_ki67)) / np.std(log_ki67)) + 0.55 * np.repeat(patient_true_driver, lesions_per_patient)
    # Include patient-clonal correlation in outcome to model realistic intra-patient lesion dependence
    prog_logit_leaky = prog_logit + 0.75 * np.repeat(patient_clonal_sig, lesions_per_patient)
    y_prog = (rng.random(n_samples) < sigmoid(prog_logit_leaky)).astype(int)

    # 2a. Ki-67 confounding: AUROC of AURKA across all grades vs. restricted to WHO G2
    aurka_pooled_auroc = compute_auroc(y_prog, aurka_expr)
    g2_mask = sample_grade == 2
    aurka_within_g2_auroc = compute_auroc(y_prog[g2_mask], aurka_expr[g2_mask])

    # 2b. Patient-grouped CV vs. sample-level random split (5-fold)
    # Simple linear score fit on train fold: w * clonal_biomarker + b
    # Sample-level random 5-fold split (LEAKY)
    perm_samples = rng.permutation(n_samples)
    leaky_preds = np.empty(n_samples, dtype=float)
    for fold in range(5):
        test_idx = perm_samples[fold::5]
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_idx] = False
        # Standardize using train stats and fit logistic-like score via mean difference
        mu1 = float(np.mean(clonal_biomarker[train_mask & (y_prog == 1)]))
        mu0 = float(np.mean(clonal_biomarker[train_mask & (y_prog == 0)]))
        sd = float(np.std(clonal_biomarker[train_mask])) + 1e-8
        slope = (mu1 - mu0) / (sd * sd)
        intercept = -0.5 * (mu1 * mu1 - mu0 * mu0) / (sd * sd)
        leaky_preds[test_idx] = sigmoid(slope * clonal_biomarker[test_idx] + intercept)

    # Patient-grouped 5-fold split (LEAK-FREE)
    perm_patients = rng.permutation(n_patients)
    grouped_preds = np.empty(n_samples, dtype=float)
    for fold in range(5):
        test_patients = perm_patients[fold::5]
        test_mask = np.isin(patient_ids, test_patients)
        train_mask = ~test_mask
        mu1 = float(np.mean(clonal_biomarker[train_mask & (y_prog == 1)]))
        mu0 = float(np.mean(clonal_biomarker[train_mask & (y_prog == 0)]))
        sd = float(np.std(clonal_biomarker[train_mask])) + 1e-8
        slope = (mu1 - mu0) / (sd * sd)
        intercept = -0.5 * (mu1 * mu1 - mu0 * mu0) / (sd * sd)
        grouped_preds[test_mask] = sigmoid(slope * clonal_biomarker[test_mask] + intercept)

    leaky_auroc = compute_auroc(y_prog, leaky_preds)
    grouped_auroc = compute_auroc(y_prog, grouped_preds)

    # Note: clonal_biomarker shares patient_clonal_sig across lesions of the same patient;
    # evaluate an honest patient-level held-out model using only 1 randomly sampled lesion per patient
    one_lesion_idx = np.arange(0, n_samples, lesions_per_patient)
    y_pat = y_prog[one_lesion_idx]
    true_driver_pat = patient_true_driver
    # Noisy measurement of true driver without clonal batch leakage
    honest_score_pat = 0.55 * true_driver_pat + rng.normal(0.0, 0.95, n_patients)
    honest_pat_auroc = compute_auroc(y_pat, honest_score_pat)

    # Evaluate leaky vs. grouped calibration and PR-AUC
    leaky_ece = compute_ece(y_prog, leaky_preds)
    grouped_ece = compute_ece(y_prog, grouped_preds)
    prevalence = float(np.mean(y_prog))

    return {
        "n_patients": n_patients,
        "lesions_per_patient": lesions_per_patient,
        "n_total_samples": n_samples,
        "progression_prevalence": round(prevalence, 4),
        "aurka_pooled_g1_g2_g3_auroc": round(aurka_pooled_auroc, 4),
        "aurka_within_who_g2_auroc": round(aurka_within_g2_auroc, 4),
        "ki67_confounding_drop_auroc": round(aurka_pooled_auroc - aurka_within_g2_auroc, 4),
        "sample_split_leaky_auroc": round(leaky_auroc, 4),
        "patient_grouped_cv_auroc": round(grouped_auroc, 4),
        "patient_level_nonclonal_auroc": round(honest_pat_auroc, 4),
        "split_leakage_inflation_vs_nonclonal": round(leaky_auroc - honest_pat_auroc, 4),
        "sample_split_leaky_ece": round(leaky_ece, 4),
        "patient_grouped_cv_ece": round(grouped_ece, 4),
    }


def simulate_2d_vs_3d_organoid(rng: np.random.Generator) -> dict[str, Any]:
    """Loophole 3: 2D monolayer IC50 vs. 3D organoid AUC and PRRT-resistant PFS."""
    n_models = 80
    # True in-vivo / clinical PFS benefit (months normalized z-score)
    # Driven by mTOR/stromal resistance + hypoxia + SSTR2 retention
    true_pfs_benefit = rng.normal(0.0, 1.0, n_models)
    pfs_responder = (true_pfs_benefit > 0.35).astype(int)

    # 2D monolayer sensitivity (-log10 IC50): heavily confounded by proliferation rate & serum artifacts
    prolif_artifact_2d = rng.normal(0.0, 1.2, n_models)
    monolayer_2d_sens = 0.25 * true_pfs_benefit + 0.85 * prolif_artifact_2d + rng.normal(0.0, 0.5, n_models)

    # 3D tumoroid/organoid sensitivity (1 - normalized AUC): captures hypoxia, 3D ECM, PRRT-resistance
    organoid_3d_sens = 0.82 * true_pfs_benefit + rng.normal(0.0, 0.45, n_models)

    rho_2d_vs_pfs = compute_spearman_rho(monolayer_2d_sens, true_pfs_benefit)
    rho_3d_vs_pfs = compute_spearman_rho(organoid_3d_sens, true_pfs_benefit)

    auroc_2d = compute_auroc(pfs_responder, monolayer_2d_sens)
    auroc_3d = compute_auroc(pfs_responder, organoid_3d_sens)
    pr_auc_2d = compute_pr_auc(pfs_responder, monolayer_2d_sens)
    pr_auc_3d = compute_pr_auc(pfs_responder, organoid_3d_sens)

    # Top-quartile hit selection false-discovery rate
    top_q_2d = monolayer_2d_sens >= np.quantile(monolayer_2d_sens, 0.75)
    top_q_3d = organoid_3d_sens >= np.quantile(organoid_3d_sens, 0.75)
    fdr_2d = 1.0 - float(np.mean(pfs_responder[top_q_2d]))
    fdr_3d = 1.0 - float(np.mean(pfs_responder[top_q_3d]))

    return {
        "n_preclinical_models": n_models,
        "pfs_responder_rate": round(float(np.mean(pfs_responder)), 4),
        "spearman_rho_2d_ic50_vs_pfs": round(rho_2d_vs_pfs, 4),
        "spearman_rho_3d_organoid_vs_pfs": round(rho_3d_vs_pfs, 4),
        "auroc_2d_monolayer": round(auroc_2d, 4),
        "auroc_3d_organoid": round(auroc_3d, 4),
        "pr_auc_2d_monolayer": round(pr_auc_2d, 4),
        "pr_auc_3d_organoid": round(pr_auc_3d, 4),
        "top_quartile_hit_fdr_2d": round(fdr_2d, 4),
        "top_quartile_hit_fdr_3d": round(fdr_3d, 4),
    }


def main() -> None:
    """Run deterministic audit and write results JSON beside this script."""
    rng = np.random.default_rng(SEED)

    catalog_audit = {
        "problem_id": "HLTH-20289",
        "title": "Novel Molecular Targets for the Treatment of Gastroenteropancreatic Endocrine Tumors: Answers and Unsolved Problems",
        "source_doi": "10.3390/ijms14010030",
        "publication_year": 2012,
        "cited_by_count_in_card": 9,
        "spec_audit_flag": "community_audit_needed",
        "verifier_status": "missing_pending_stub (verifiers/pending/hlth-20289)",
        "card_loopholes_identified": [
            "Review-paper stub (2012 IJMS narrative review) with zero falsifiable mathematical claims, datasets, or thresholds.",
            "Pooled PanNET vs. GI-NET bulk expression masks functional subtype targets (insulinoma GLP1R, NF-PanNET DAXX/ATRX, SSTR2 heterogeneity).",
            "WHO Grade / Ki-67 proliferation confounding and patient-vs-lesion split leakage inflate biomarker AUROC.",
            "2D monolayer cell-line IC50 (BON-1/QGP-1) exhibits high false-discovery rate vs. 3D organoid AUC and PRRT-resistant PFS."
        ],
    }

    loophole_1 = simulate_subtype_heterogeneity(rng)
    loophole_2 = simulate_ki67_and_split_leakage(rng)
    loophole_3 = simulate_2d_vs_3d_organoid(rng)

    results = {
        "schema_version": "1.0",
        "problem_id": "HLTH-20289",
        "benchmark_id": "HLTH-20289-B1",
        "seed": SEED,
        "mode": "deterministic_offline_audit",
        "catalog_audit": catalog_audit,
        "simulations": {
            "loophole_1_subtype_masking": loophole_1,
            "loophole_2_ki67_and_split_leakage": loophole_2,
            "loophole_3_2d_ic50_vs_3d_organoid": loophole_3,
        },
    }

    out_path = Path(__file__).resolve().parent / "audit_hlth20289_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    print(f"Wrote {out_path}")
    print(json.dumps(results["simulations"], indent=2))


if __name__ == "__main__":
    main()
