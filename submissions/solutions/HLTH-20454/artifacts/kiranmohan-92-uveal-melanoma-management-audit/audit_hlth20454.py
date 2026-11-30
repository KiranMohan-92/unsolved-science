"""Deterministic spec audit and competing-risk/confounding simulation for HLTH-20454.

Problem: HLTH-20454 ("Observation or enucleation--a still unsolved problem in
patients with uveal melanoma", 1991, OpenAlex W2412146849).
Audits the local catalog card and quantifies three methodological loopholes:
  1. Confounding by tumor size / apical height (indication bias) in naive
     observation-vs-enucleation comparisons.
  2. All-cause vs metastasis-specific competing-risk bias (naive 1-KM vs
     cause-specific cumulative incidence function, CIF).
  3. Omission of molecular risk stratification (monosomy 3 / BAP1 / GEP Class 2).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
N_PATIENTS = 4000
HORIZON_YEARS = 10.0


def _find_repo_root(start: Path) -> Path:
    for parent in [start, *start.parents]:
        if (parent / "web" / "data" / "shards" / "health-sciences.json").exists():
            return parent
    raise FileNotFoundError("Could not locate repo root containing web/data/shards/health-sciences.json")


def audit_catalog_card(repo_root: Path) -> dict[str, Any]:
    shard_path = repo_root / "web" / "data" / "shards" / "health-sciences.json"
    with shard_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    items = data if isinstance(data, list) else data.get("problems", data.get("items", []))
    card = next((it for it in items if it.get("id") == "HLTH-20454"), None)
    if card is None:
        raise ValueError("HLTH-20454 not found in health-sciences.json")

    verifier_rel = card.get("verification", {}).get("verifier_repo", "")
    verifier_exists = (repo_root / verifier_rel).exists() if verifier_rel else False
    card_sha256 = hashlib.sha256(
        json.dumps(card, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    gaps = [
        "Pre-COMS (1991) literature stub: predates COMS Medium/Large Tumor Trial mortality results and modern plaque brachytherapy/proton beam standards.",
        "Pre-molecular era: omits monosomy 3, BAP1 loss, and 15-gene GEP Class 1/2 molecular prognostics.",
        "Missing falsifiable specification: no defined tumor stage (AJCC T1-T4 / COMS small-medium-large), comparator, follow-up horizon, or endpoint.",
        f"Missing machine verifier: '{verifier_rel}' does not exist on disk (verifier_exists={verifier_exists}).",
    ]

    return {
        "problem_id": card["id"],
        "title": card["title"],
        "publication_year": card.get("publication_year"),
        "cited_by_count": card.get("cited_by_count"),
        "spec_audit_status": card.get("spec_audit"),
        "tier": card.get("verification", {}).get("tier"),
        "adapter": card.get("verification", {}).get("adapter"),
        "verifier_repo": verifier_rel,
        "verifier_exists": verifier_exists,
        "source_url": card.get("sources", [{}])[0].get("url"),
        "card_sha256": card_sha256,
        "identified_gaps": gaps,
    }


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U statistic via broadcasting in chunks
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def _fit_logistic(X: np.ndarray, y: np.ndarray, steps: int = 400, lr: float = 0.25) -> np.ndarray:
    w = np.zeros(X.shape[1], dtype=np.float64)
    for _ in range(steps):
        z = np.clip(X @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (X.T @ (p - y)) / len(y)
        w -= lr * grad
    return w


def _predict_logistic(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = np.clip(X @ w, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _cif_and_naive_km(
    times: np.ndarray, events: np.ndarray, horizon: float = HORIZON_YEARS
) -> tuple[float, float, float]:
    """Compute cause-specific CIF (event==1), naive 1-KM (censoring event==2), and all-cause mortality."""
    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order]

    n = len(t_sorted)
    s_all = 1.0
    s_naive_met = 1.0
    cif_met = 0.0
    at_risk = n

    for t_i, e_i in zip(t_sorted, e_sorted):
        if t_i > horizon:
            break
        if at_risk <= 0:
            break
        if e_i == 1:
            cif_met += s_all * (1.0 / at_risk)
            s_naive_met *= 1.0 - (1.0 / at_risk)
            s_all *= 1.0 - (1.0 / at_risk)
        elif e_i == 2:
            # Competing non-melanoma death: reduces overall survival, censored in naive KM
            s_all *= 1.0 - (1.0 / at_risk)
        at_risk -= 1

    all_cause_mort = 1.0 - s_all
    naive_met_km = 1.0 - s_naive_met
    return float(cif_met), float(naive_met_km), float(all_cause_mort)


def run_simulation(seed: int = SEED, n_patients: int = N_PATIENTS) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # Latent patient and tumor covariates
    age = np.clip(rng.normal(63.0, 12.0, size=n_patients), 22.0, 90.0)
    # Tumor stage: 0=Small (T1), 1=Medium (T2/T3), 2=Large (T4)
    stage = rng.choice([0, 1, 2], size=n_patients, p=[0.30, 0.45, 0.25])
    apical_height_mm = np.where(
        stage == 0,
        rng.uniform(1.5, 3.0, size=n_patients),
        np.where(stage == 1, rng.uniform(3.1, 8.0, size=n_patients), rng.uniform(8.1, 15.0, size=n_patients)),
    )
    # Molecular high-risk (BAP1 loss / monosomy 3 / GEP Class 2): correlated with larger stage
    p_high_mol = np.where(stage == 0, 0.18, np.where(stage == 1, 0.42, 0.68))
    mol_high_risk = rng.binomial(1, p_high_mol)

    # Observational treatment assignment: strong confounding by indication
    # Small tumors mostly observed; large tumors mostly enucleated
    p_enuc_obs = np.where(stage == 0, 0.12, np.where(stage == 1, 0.55, 0.90))
    enucleated = rng.binomial(1, p_enuc_obs)

    # True underlying hazards (annual rates):
    # Metastatic hazard is driven primarily by molecular risk and stage;
    # enucleation provides modest local-control reduction in large/growing tumors (HR ~ 0.85),
    # NOT harm.
    log_h_met = (
        -4.10
        + 0.65 * (stage == 1)
        + 1.35 * (stage == 2)
        + 1.75 * mol_high_risk
        + 0.04 * (apical_height_mm - 5.0)
        - 0.16 * enucleated
    )
    h_met = np.exp(log_h_met)

    # Competing non-melanoma mortality hazard (driven by age)
    h_other = np.exp(-4.30 + 0.065 * (age - 60.0))

    t_met = rng.exponential(1.0 / h_met)
    t_other = rng.exponential(1.0 / h_other)
    t_obs = np.minimum(np.minimum(t_met, t_other), HORIZON_YEARS)
    # Event: 1=metastatic death, 2=competing non-melanoma death, 0=censored at horizon
    event = np.where(
        (t_met <= t_other) & (t_met <= HORIZON_YEARS),
        1,
        np.where((t_other < t_met) & (t_other <= HORIZON_YEARS), 2, 0),
    )

    # --- Loophole 1: Indication bias / tumor-size confounding ---
    obs_mask = enucleated == 0
    enuc_mask = enucleated == 1
    naive_met_obs = float(np.mean(event[obs_mask] == 1))
    naive_met_enuc = float(np.mean(event[enuc_mask] == 1))
    naive_rr = naive_met_enuc / max(naive_met_obs, 1e-9)

    stage_stratified = {}
    weighted_rd = 0.0
    for s_idx, s_name in [(0, "small_T1"), (1, "medium_T2_T3"), (2, "large_T4")]:
        m_s = stage == s_idx
        w_s = float(np.mean(m_s))
        r_obs = float(np.mean(event[m_s & obs_mask] == 1))
        r_enuc = float(np.mean(event[m_s & enuc_mask] == 1))
        weighted_rd += w_s * (r_enuc - r_obs)
        stage_stratified[s_name] = {
            "n": int(np.sum(m_s)),
            "enucleation_rate": round(float(np.mean(enucleated[m_s])), 4),
            "met_death_observed": round(r_obs, 4),
            "met_death_enucleated": round(r_enuc, 4),
            "risk_difference_enuc_minus_obs": round(r_enuc - r_obs, 4),
        }

    # --- Loophole 2: Competing-risk bias (naive 1-KM vs CIF vs all-cause) ---
    older_mask = age >= 70.0
    cif_all, naive_km_all, all_cause_all = _cif_and_naive_km(t_obs, event)
    cif_old, naive_km_old, all_cause_old = _cif_and_naive_km(t_obs[older_mask], event[older_mask])

    # --- Loophole 3: Clinical-only vs Clinical+Molecular prognosis (held-out 50/50 split) ---
    idx = rng.permutation(n_patients)
    tr, te = idx[: n_patients // 2], idx[n_patients // 2 :]
    y_met = (event == 1).astype(np.float64)

    X_clin = np.column_stack(
        [
            np.ones(n_patients),
            (age - 63.0) / 12.0,
            (apical_height_mm - 5.0) / 4.0,
            (stage == 1).astype(np.float64),
            (stage == 2).astype(np.float64),
            enucleated.astype(np.float64),
        ]
    )
    X_mol = np.column_stack([X_clin, mol_high_risk.astype(np.float64)])

    w_clin = _fit_logistic(X_clin[tr], y_met[tr])
    w_mol = _fit_logistic(X_mol[tr], y_met[tr])

    p_clin_te = _predict_logistic(X_clin[te], w_clin)
    p_mol_te = _predict_logistic(X_mol[te], w_mol)

    auroc_clin = _auroc(y_met[te], p_clin_te)
    auroc_mol = _auroc(y_met[te], p_mol_te)
    brier_clin = float(np.mean((p_clin_te - y_met[te]) ** 2))
    brier_mol = float(np.mean((p_mol_te - y_met[te]) ** 2))

    # Calibration drift of clinical-only model inside molecular Class 2 (high-risk) subgroup
    mol_hi_te = mol_high_risk[te] == 1
    mol_lo_te = mol_high_risk[te] == 0
    clin_pred_hi = float(np.mean(p_clin_te[mol_hi_te]))
    obs_rate_hi = float(np.mean(y_met[te][mol_hi_te]))
    clin_pred_lo = float(np.mean(p_clin_te[mol_lo_te]))
    obs_rate_lo = float(np.mean(y_met[te][mol_lo_te]))

    return {
        "seed": seed,
        "n_patients": n_patients,
        "horizon_years": HORIZON_YEARS,
        "loophole_1_indication_confounding": {
            "naive_10yr_met_death_observed": round(naive_met_obs, 4),
            "naive_10yr_met_death_enucleated": round(naive_met_enuc, 4),
            "naive_risk_ratio_enuc_vs_obs": round(naive_rr, 4),
            "stage_standardized_risk_difference": round(weighted_rd, 4),
            "paradox_direction_flipped": bool(naive_rr > 1.0 and weighted_rd < 0.0),
            "by_stage": stage_stratified,
        },
        "loophole_2_competing_risks": {
            "overall_cohort": {
                "cause_specific_cif_10yr": round(cif_all, 4),
                "naive_1_minus_km_10yr": round(naive_km_all, 4),
                "relative_overestimation_pct": round(
                    100.0 * (naive_km_all - cif_all) / max(cif_all, 1e-9), 2
                ),
                "all_cause_mortality_10yr": round(all_cause_all, 4),
            },
            "older_subgroup_age_ge_70": {
                "n": int(np.sum(older_mask)),
                "cause_specific_cif_10yr": round(cif_old, 4),
                "naive_1_minus_km_10yr": round(naive_km_old, 4),
                "relative_overestimation_pct": round(
                    100.0 * (naive_km_old - cif_old) / max(cif_old, 1e-9), 2
                ),
                "all_cause_mortality_10yr": round(all_cause_old, 4),
            },
        },
        "loophole_3_molecular_stratification": {
            "heldout_n": int(len(te)),
            "clinical_only_auroc": round(auroc_clin, 4),
            "clinical_plus_molecular_auroc": round(auroc_mol, 4),
            "auroc_gain": round(auroc_mol - auroc_clin, 4),
            "clinical_only_brier": round(brier_clin, 4),
            "clinical_plus_molecular_brier": round(brier_mol, 4),
            "clinical_only_calibration_drift": {
                "high_risk_mol_predicted": round(clin_pred_hi, 4),
                "high_risk_mol_observed": round(obs_rate_hi, 4),
                "high_risk_underprediction": round(obs_rate_hi - clin_pred_hi, 4),
                "low_risk_mol_predicted": round(clin_pred_lo, 4),
                "low_risk_mol_observed": round(obs_rate_lo, 4),
                "low_risk_overprediction": round(clin_pred_lo - obs_rate_lo, 4),
            },
        },
    }


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = _find_repo_root(script_dir)
    catalog_audit = audit_catalog_card(repo_root)
    simulation = run_simulation(seed=SEED, n_patients=N_PATIENTS)

    results = {
        "problem_id": "HLTH-20454",
        "audit_type": "spec_audit",
        "catalog_audit": catalog_audit,
        "simulation": simulation,
    }

    out_path = script_dir / "audit_hlth20454_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {out_path}")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
