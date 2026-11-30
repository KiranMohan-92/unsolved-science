#!/usr/bin/env python3
"""Deterministic spec audit and MetS risk-modeling loophole simulation for HLTH-20408.

Audits the HLTH-20408 catalog card ("METABOLIC SYNDROME AS AN UNSOLVED PROBLEM OF
MEDICINE AND MODERN SOCIETY", doi:10.38095/2181-466x-2020931-138-142) and runs a
fixed-seed (seed=42) cohort simulation (N=10,000) quantifying three concrete
evaluation loopholes:
  1. Criteria discordance across NCEP ATP-III, IDF, and WHO definitions.
  2. Target / diagnostic-tautology leakage when baseline FPG/HbA1c or glycemic
     MetS components are included in incident T2D prediction.
  3. Subgroup calibration drift when a pooled European-skewed model is applied to
     South Asian and East Asian cohorts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


SEED = 42
N_COHORT = 10_000
REPO_ROOT = Path(__file__).resolve().parents[5]
SHARD_PATH = REPO_ROOT / "web" / "data" / "shards" / "health-sciences.json"
RESULTS_PATH = Path(__file__).resolve().parent / "audit_hlth20408_results.json"


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_logistic_gd(
    x: np.ndarray, y: np.ndarray, lr: float = 0.25, n_iter: int = 800, l2: float = 1e-3
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression via batch gradient descent."""
    n, d = x.shape
    w = np.zeros(d, dtype=np.float64)
    b = float(np.log(np.clip(y.mean(), 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(y.mean(), 1e-4, 1.0 - 1e-4))))
    for _ in range(n_iter):
        p = sigmoid(x @ w + b)
        err = p - y
        grad_w = (x.T @ err) / n + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via rank-sum (Mann-Whitney U) with tie averaging."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(y_score, dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[pos]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for k in range(n_bins):
        lo, hi = bins[k], bins[k + 1]
        if k == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two binary arrays."""
    p_o = float(np.mean(a == b))
    p_a1 = float(np.mean(a))
    p_b1 = float(np.mean(b))
    p_e = p_a1 * p_b1 + (1.0 - p_a1) * (1.0 - p_b1)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return float((p_o - p_e) / (1.0 - p_e))


def jaccard_index(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard overlap between two binary positive sets."""
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return float(inter / union) if union > 0 else 1.0


def audit_catalog_card() -> dict[str, Any]:
    """Verify the HLTH-20408 catalog entry in web/data/shards/health-sciences.json."""
    if not SHARD_PATH.exists():
        return {"found": False, "shard_path": str(SHARD_PATH)}
    with SHARD_PATH.open("r", encoding="utf-8") as fh:
        records = json.load(fh)
    entry = next((r for r in records if r.get("id") == "HLTH-20408"), None)
    if entry is None:
        return {"found": False, "shard_path": str(SHARD_PATH)}
    verif = entry.get("verification", {})
    return {
        "found": True,
        "id": entry.get("id"),
        "title": entry.get("title"),
        "subfield": entry.get("subfield"),
        "publication_year": entry.get("publication_year"),
        "cited_by_count": entry.get("cited_by_count"),
        "spec_audit": entry.get("spec_audit"),
        "source_type": entry.get("source_type"),
        "verifier_repo": verif.get("verifier_repo"),
        "registered_machine_verifier": not str(verif.get("verifier_repo", "")).startswith("verifiers/pending/"),
        "source_url": entry.get("sources", [{}])[0].get("url"),
    }


def simulate_cohort(seed: int = SEED, n: int = N_COHORT) -> dict[str, np.ndarray]:
    """Generate a synthetic multi-ethnic cardiometabolic cohort (N=10,000)."""
    rng = np.random.default_rng(seed)

    # Subgroups: 0=European (50%), 1=South Asian (22%), 2=East Asian (16%), 3=Sub-Saharan African (12%)
    ethnicity = rng.choice(4, size=n, p=[0.50, 0.22, 0.16, 0.12])
    sex_male = rng.binomial(1, 0.49, size=n)
    age = np.clip(rng.normal(49.0, 12.0, size=n), 20.0, 80.0)

    # Latent visceral adiposity and insulin resistance with ethnic-specific coupling
    latent_visceral = rng.normal(0.0, 1.0, size=n) + 0.025 * (age - 49.0)
    # South Asians exhibit higher visceral adiposity / insulin resistance at lower waist circumference
    eth_ir_shift = np.select(
        [ethnicity == 0, ethnicity == 1, ethnicity == 2, ethnicity == 3],
        [0.0, 0.55, 0.25, 0.10],
    )
    latent_ir = 0.65 * latent_visceral + eth_ir_shift + rng.normal(0.0, 0.72, size=n)

    # Waist circumference (cm): South/East Asians have ~5-7 cm lower mean waist for same visceral load
    waist_eth_offset = np.select(
        [ethnicity == 0, ethnicity == 1, ethnicity == 2, ethnicity == 3],
        [0.0, -5.5, -7.0, -1.5],
    )
    waist = (
        91.0
        + 7.5 * sex_male
        + waist_eth_offset
        + 9.5 * latent_visceral
        + rng.normal(0.0, 4.5, size=n)
    )
    waist = np.clip(waist, 58.0, 155.0)

    # Triglycerides (mg/dL), HDL-C (mg/dL), SBP (mmHg)
    triglycerides = np.exp(4.78 + 0.28 * latent_ir + rng.normal(0.0, 0.32, size=n))
    triglycerides = np.clip(triglycerides, 40.0, 650.0)
    hdl = 52.0 - 7.5 * sex_male - 6.5 * latent_ir + rng.normal(0.0, 7.0, size=n)
    hdl = np.clip(hdl, 20.0, 105.0)
    sbp = 123.0 + 0.42 * (age - 49.0) + 6.5 * latent_visceral + 3.0 * latent_ir + rng.normal(0.0, 10.5, size=n)
    sbp = np.clip(sbp, 85.0, 210.0)
    dbp = 77.0 + 0.18 * (age - 49.0) + 3.5 * latent_visceral + rng.normal(0.0, 7.5, size=n)
    dbp = np.clip(dbp, 50.0, 130.0)

    # Baseline fasting plasma glucose (mg/dL) and HbA1c (%)
    fpg_base = 92.0 + 10.5 * latent_ir + 0.14 * (age - 49.0) + rng.normal(0.0, 7.5, size=n)
    fpg_base = np.clip(fpg_base, 65.0, 125.0)  # baseline non-diabetic (<126 mg/dL)
    hba1c_base = 5.25 + 0.018 * (fpg_base - 92.0) + 0.12 * latent_ir + rng.normal(0.0, 0.22, size=n)
    hba1c_base = np.clip(hba1c_base, 4.2, 6.45)

    # HOMA-IR proxy
    homa_ir = np.exp(0.55 + 0.62 * latent_ir + rng.normal(0.0, 0.25, size=n))

    # 5-year follow-up FPG & incident T2D (FPG_5y >= 126 or HbA1c_5y >= 6.5)
    # True progression depends on latent_ir, age, visceral fat, and ethnic susceptibility
    prog_logit = (
        -2.65
        + 1.15 * latent_ir
        + 0.45 * latent_visceral
        + 0.03 * (age - 49.0)
        + 0.045 * (fpg_base - 92.0)
        + 0.35 * (ethnicity == 1)
        + 0.20 * (ethnicity == 2)
    )
    p_t2d_5y = sigmoid(prog_logit)
    incident_t2d_5y = rng.binomial(1, p_t2d_5y, size=n)

    return {
        "ethnicity": ethnicity,
        "sex_male": sex_male,
        "age": age,
        "waist": waist,
        "triglycerides": triglycerides,
        "hdl": hdl,
        "sbp": sbp,
        "dbp": dbp,
        "fpg_base": fpg_base,
        "hba1c_base": hba1c_base,
        "homa_ir": homa_ir,
        "incident_t2d_5y": incident_t2d_5y,
    }


def evaluate_criteria_discordance(c: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute NCEP ATP-III, IDF, and WHO MetS classifications and pairwise agreement."""
    male = c["sex_male"] == 1
    eth = c["ethnicity"]

    # Shared metabolic components
    tg_high = c["triglycerides"] >= 150.0
    hdl_low = np.where(male, c["hdl"] < 40.0, c["hdl"] < 50.0)
    bp_high = (c["sbp"] >= 130.0) | (c["dbp"] >= 85.0)
    fpg_100 = c["fpg_base"] >= 100.0
    fpg_110 = c["fpg_base"] >= 110.0

    # 1. NCEP ATP-III (2005): >= 3 of 5 (waist >= 102 M / 88 F)
    waist_atp = np.where(male, c["waist"] >= 102.0, c["waist"] >= 88.0)
    atp_count = (
        waist_atp.astype(int)
        + tg_high.astype(int)
        + hdl_low.astype(int)
        + bp_high.astype(int)
        + fpg_100.astype(int)
    )
    mets_atp3 = atp_count >= 3

    # 2. IDF (2006): mandatory ethnic waist (>= 94/80 Eur/SSA, >= 90/80 South/East Asian) + >= 2 of 4
    asian = (eth == 1) | (eth == 2)
    waist_idf_thresh = np.where(male, np.where(asian, 90.0, 94.0), 80.0)
    waist_idf = c["waist"] >= waist_idf_thresh
    idf_other = tg_high.astype(int) + hdl_low.astype(int) + bp_high.astype(int) + fpg_100.astype(int)
    mets_idf = waist_idf & (idf_other >= 2)

    # 3. WHO (1999): mandatory IR (FPG >= 110 or HOMA-IR top quartile) + >= 2 of (waist>94/80 proxy, TG/HDL, BP>=140/90)
    homa_q75 = float(np.quantile(c["homa_ir"], 0.75))
    who_ir = fpg_110 | (c["homa_ir"] >= homa_q75)
    who_bp = (c["sbp"] >= 140.0) | (c["dbp"] >= 90.0)
    who_dyslip = (c["triglycerides"] >= 150.0) | np.where(male, c["hdl"] < 35.0, c["hdl"] < 39.0)
    who_obes = np.where(male, c["waist"] >= 94.0, c["waist"] >= 80.0)
    mets_who = who_ir & ((who_bp.astype(int) + who_dyslip.astype(int) + who_obes.astype(int)) >= 2)

    eth_names = {0: "European", 1: "South_Asian", 2: "East_Asian", 3: "SubSaharan_African"}
    by_ethnicity = {}
    for code, name in eth_names.items():
        m = eth == code
        by_ethnicity[name] = {
            "n": int(np.sum(m)),
            "atp3_prevalence": round(float(np.mean(mets_atp3[m])), 4),
            "idf_prevalence": round(float(np.mean(mets_idf[m])), 4),
            "who_prevalence": round(float(np.mean(mets_who[m])), 4),
            "atp3_vs_idf_kappa": round(cohens_kappa(mets_atp3[m], mets_idf[m]), 4),
        }

    return {
        "overall_prevalence": {
            "ncep_atp3": round(float(np.mean(mets_atp3)), 4),
            "idf": round(float(np.mean(mets_idf)), 4),
            "who": round(float(np.mean(mets_who)), 4),
        },
        "pairwise_agreement": {
            "atp3_vs_idf_kappa": round(cohens_kappa(mets_atp3, mets_idf), 4),
            "atp3_vs_idf_jaccard": round(jaccard_index(mets_atp3, mets_idf), 4),
            "atp3_vs_who_kappa": round(cohens_kappa(mets_atp3, mets_who), 4),
            "atp3_vs_who_jaccard": round(jaccard_index(mets_atp3, mets_who), 4),
            "idf_vs_who_kappa": round(cohens_kappa(mets_idf, mets_who), 4),
            "idf_vs_who_jaccard": round(jaccard_index(mets_idf, mets_who), 4),
        },
        "by_ethnicity": by_ethnicity,
        "atp3_minus_idf_discordant_rate": round(float(np.mean(mets_atp3 != mets_idf)), 4),
    }


def standardize(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean/std strictly on train split and transform train/test."""
    mu = np.mean(x_train, axis=0)
    sd = np.where(np.std(x_train, axis=0) < 1e-8, 1.0, np.std(x_train, axis=0))
    return (x_train - mu) / sd, (x_test - mu) / sd


def evaluate_leakage_and_calibration(c: dict[str, np.ndarray], seed: int = SEED) -> dict[str, Any]:
    """Compare leaky glycemic vs non-glycemic T2D models and measure ethnic calibration drift."""
    rng = np.random.default_rng(seed + 100)
    n = len(c["age"])
    perm = rng.permutation(n)
    split = int(0.70 * n)
    tr_idx, te_idx = perm[:split], perm[split:]

    y = c["incident_t2d_5y"].astype(np.float64)

    # Non-glycemic features (no FPG, no HbA1c, no HOMA-IR)
    x_nongly = np.column_stack(
        [
            c["age"],
            c["sex_male"],
            c["waist"],
            np.log(c["triglycerides"]),
            c["hdl"],
            c["sbp"],
        ]
    )
    # Leaky features: adds baseline FPG & HbA1c (which directly define the T2D endpoint)
    x_leaky = np.column_stack([x_nongly, c["fpg_base"], c["hba1c_base"]])

    # 1. Mixed cohort train/test
    x_ng_tr, x_ng_te = standardize(x_nongly[tr_idx], x_nongly[te_idx])
    x_lk_tr, x_lk_te = standardize(x_leaky[tr_idx], x_leaky[te_idx])

    w_ng, b_ng = fit_logistic_gd(x_ng_tr, y[tr_idx])
    w_lk, b_lk = fit_logistic_gd(x_lk_tr, y[tr_idx])

    p_ng_te = sigmoid(x_ng_te @ w_ng + b_ng)
    p_lk_te = sigmoid(x_lk_te @ w_lk + b_lk)

    # Normoglycemic screening stratum at baseline (FPG < 100 and HbA1c < 5.7)
    normogly_te = (c["fpg_base"][te_idx] < 100.0) & (c["hba1c_base"][te_idx] < 5.7)

    # 2. Subgroup calibration drift: train ONLY on European train subset
    eur_tr = tr_idx[c["ethnicity"][tr_idx] == 0]
    x_eur_tr, x_all_te = standardize(x_nongly[eur_tr], x_nongly[te_idx])
    w_eur, b_eur = fit_logistic_gd(x_eur_tr, y[eur_tr])
    p_eur_te = sigmoid(x_all_te @ w_eur + b_eur)

    eth_names = {0: "European", 1: "South_Asian", 2: "East_Asian", 3: "SubSaharan_African"}
    calibration_by_eth = {}
    for code, name in eth_names.items():
        m = c["ethnicity"][te_idx] == code
        obs = float(np.mean(y[te_idx][m]))
        pred = float(np.mean(p_eur_te[m]))
        calibration_by_eth[name] = {
            "n_test": int(np.sum(m)),
            "observed_t2d_rate": round(obs, 4),
            "predicted_t2d_rate": round(pred, 4),
            "oe_ratio": round(obs / max(pred, 1e-6), 4),
            "ece": round(compute_ece(y[te_idx][m], p_eur_te[m]), 4),
            "auroc": round(compute_auroc(y[te_idx][m], p_eur_te[m]), 4),
        }

    return {
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "test_incident_t2d_rate": round(float(np.mean(y[te_idx])), 4),
        "leaky_glycemic_model": {
            "all_test_auroc": round(compute_auroc(y[te_idx], p_lk_te), 4),
            "all_test_ece": round(compute_ece(y[te_idx], p_lk_te), 4),
            "normoglycemic_stratum_auroc": round(
                compute_auroc(y[te_idx][normogly_te], p_lk_te[normogly_te]), 4
            ),
        },
        "nonglycemic_model": {
            "all_test_auroc": round(compute_auroc(y[te_idx], p_ng_te), 4),
            "all_test_ece": round(compute_ece(y[te_idx], p_ng_te), 4),
            "normoglycemic_stratum_auroc": round(
                compute_auroc(y[te_idx][normogly_te], p_ng_te[normogly_te]), 4
            ),
        },
        "auroc_inflation_from_glycemic_leakage": round(
            compute_auroc(y[te_idx], p_lk_te) - compute_auroc(y[te_idx], p_ng_te), 4
        ),
        "european_trained_model_calibration_drift": calibration_by_eth,
    }


def main() -> int:
    catalog_audit = audit_catalog_card()
    cohort = simulate_cohort(seed=SEED, n=N_COHORT)
    discordance = evaluate_criteria_discordance(cohort)
    leakage_cal = evaluate_leakage_and_calibration(cohort, seed=SEED)

    results = {
        "problem_id": "HLTH-20408",
        "seed": SEED,
        "n_cohort": N_COHORT,
        "catalog_audit": catalog_audit,
        "criteria_discordance": discordance,
        "leakage_and_calibration": leakage_cal,
    }

    with RESULTS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("HLTH-20408 Spec Audit & MetS Risk Modeling Loophole Simulation (seed=42)")
    print(f"  Catalog found: {catalog_audit.get('found')} | Year: {catalog_audit.get('publication_year')} | Verifier: {catalog_audit.get('verifier_repo')}")
    print(f"  MetS prevalence -> ATP-III: {discordance['overall_prevalence']['ncep_atp3']:.3f}, IDF: {discordance['overall_prevalence']['idf']:.3f}, WHO: {discordance['overall_prevalence']['who']:.3f}")
    print(f"  ATP-III vs IDF Cohen's kappa: {discordance['pairwise_agreement']['atp3_vs_idf_kappa']:.3f} (discordant: {discordance['atp3_minus_idf_discordant_rate']:.3f})")
    print(f"  Leaky glycemic AUROC: {leakage_cal['leaky_glycemic_model']['all_test_auroc']:.3f} vs Non-glycemic AUROC: {leakage_cal['nonglycemic_model']['all_test_auroc']:.3f} (normoglycemic stratum: {leakage_cal['leaky_glycemic_model']['normoglycemic_stratum_auroc']:.3f})")
    sa_cal = leakage_cal["european_trained_model_calibration_drift"]["South_Asian"]
    print(f"  South Asian drift (EUR-trained model) -> O/E: {sa_cal['oe_ratio']:.3f}, ECE: {sa_cal['ece']:.3f}")
    print(f"  Wrote results to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
