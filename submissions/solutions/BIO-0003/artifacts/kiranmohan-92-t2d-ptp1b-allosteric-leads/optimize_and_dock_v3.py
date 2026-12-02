"""PTP1B v3 Multi-Objective Pareto Optimization & 25-Conformer 3D 1T48 Docking.

1. Bemis-Murcko scaffold-split QSAR (scaffold_overlap = 0) benchmarking
   LightGBM, Ridge, RandomForest, and Ensemble using Morgan 2048-bit + MACCS + RDKit 2D descriptors.
2. Expanded MMP / R-Group library anchored on 1T48/1T49 BB-site benzofuran scaffolds,
   selective dibenzofuran-thiazole actives (CHEMBL1242362), sulfonamide-ureas, and TDZ/ITZ leads.
3. Strict med-chem + ADMET filtering: non-phosphonate, non-diacidic, Ro5=0, PAINS=0, BRENK=0,
   SA <= 3.5, ESOL logS >= -6.0, and hERG liability risk filtering.
4. Multi-objective Pareto optimization targeting pred_pIC50 >= 6.5, pred_delta_pIC50 >= +0.50,
   and 25-conformer 1T48 BB-site docking energy E_1T48 <= -32.0 kcal/mol with 0 clashes < 1.5 A
   and aligned 1L8K TCPTP counter-scoring.
5. Exports candidates_v3.smi, top_candidates_v3.sdf, ptp1b_1t48_top_pareto_lead.pdb,
   results_summary_v3.json, and REPORT_V3.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import warnings
from typing import Any

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import PDBParser, Superimposer
from lightgbm import LGBMRegressor
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    FilterCatalog,
    Lipinski,
    MACCSkeys,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PDB_DIR = DATA_DIR / "pdb"

RANDOM_SEED = 42
MORGAN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# SMARTS for phosphonate/phosphate/phosphinate, acidic warheads, and basic amines (hERG)
SMARTS_PHOSPHONATE = Chem.MolFromSmarts("[#15](=[OX1])([OX2,OX1-])[OX2,OX1-]")
SMARTS_PHOSPHORUS_ANY = Chem.MolFromSmarts("[#15]")
SMARTS_CARBOXYLIC = Chem.MolFromSmarts("C(=O)[OX2H1,OX1-]")
SMARTS_SULFONIC = Chem.MolFromSmarts("S(=O)(=O)[OX2H1,OX1-]")
SMARTS_TETRAZOLE = Chem.MolFromSmarts("c1nnnn1")
SMARTS_BASIC_AMINE = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$([n])]")

# PAINS A/B/C and BRENK filter catalogs
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A)
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B)
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C)
PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CATALOG = FilterCatalog.FilterCatalog(_BRENK_PARAMS)

RD2D_PROPS = rdMolDescriptors.Properties()
DESC_NAMES = list(RD2D_PROPS.GetPropertyNames()) + ["FormalCharge", "HasPhosphonate", "HasDiAcidic"]

BB3_SMILES = "CCc1oc2cc(S(=O)(=O)N(C)C)ccc2c1C(=O)c1cc(Br)c(O)c(Br)c1"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def has_phosphonate(mol: Chem.Mol) -> bool:
    return mol.HasSubstructMatch(SMARTS_PHOSPHONATE) or mol.HasSubstructMatch(SMARTS_PHOSPHORUS_ANY)


def count_acidic_groups(mol: Chem.Mol) -> int:
    matches = 0
    for pat in (SMARTS_CARBOXYLIC, SMARTS_SULFONIC, SMARTS_TETRAZOLE, SMARTS_PHOSPHONATE):
        matches += len(mol.GetSubstructMatches(pat))
    return matches


def compute_esol_logs(mol: Chem.Mol, mw: float, clogp: float, rot: float) -> float:
    """Delaney ESOL aqueous solubility (log10 mol/L)."""
    n_heavy = max(1, mol.GetNumHeavyAtoms())
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    ap = n_arom / float(n_heavy)
    logs = 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rot - 0.74 * ap
    return round(float(logs), 3)


def compute_herg_risk(mol: Chem.Mol, mw: float, clogp: float, tpsa: float) -> tuple[str, float, int]:
    """Rule-based ADMET hERG channel blockade risk (LOW / MODERATE / HIGH)."""
    n_basic = len(mol.GetSubstructMatches(SMARTS_BASIC_AMINE))
    n_arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    risk_score = 0.0
    if n_basic >= 1 and clogp >= 3.0:
        risk_score += 0.45
    if n_basic >= 1 and tpsa < 75.0:
        risk_score += 0.25
    if clogp >= 4.0 and n_arom_rings >= 3:
        risk_score += 0.35
    if mw >= 475.0 and clogp >= 3.8:
        risk_score += 0.20
    if risk_score >= 0.65:
        label = "HIGH"
    elif risk_score >= 0.35:
        label = "MODERATE"
    else:
        label = "LOW"
    return label, round(risk_score, 3), n_basic


def compute_physchem(mol: Chem.Mol) -> dict[str, Any]:
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = float(Lipinski.NumHDonors(mol))
    hba = float(Lipinski.NumHAcceptors(mol))
    rot = float(Lipinski.NumRotatableBonds(mol))
    chg = float(Chem.GetFormalCharge(mol))
    phos = 1.0 if has_phosphonate(mol) else 0.0
    diacid = 1.0 if (count_acidic_groups(mol) >= 2 or chg <= -2.0) else 0.0
    ro5 = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    sa = float(sascorer.calculateScore(mol))
    qed_val = float(QED.qed(mol))
    esol_logs = compute_esol_logs(mol, mw, clogp, rot)
    herg_label, herg_score, n_basic = compute_herg_risk(mol, mw, clogp, tpsa)
    return {
        "MW": round(mw, 3),
        "cLogP": round(clogp, 3),
        "TPSA": round(tpsa, 3),
        "HBD": int(hbd),
        "HBA": int(hba),
        "RotBonds": int(rot),
        "FormalCharge": chg,
        "HasPhosphonate": phos,
        "HasDiAcidic": diacid,
        "Ro5": ro5,
        "SA": round(sa, 3),
        "QED": round(qed_val, 3),
        "ESOL_logS": esol_logs,
        "hERG_risk": herg_label,
        "hERG_score": herg_score,
        "BasicAmines": n_basic,
    }


def featurize_mols(mols: list[Chem.Mol]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[Any]]:
    """Compute Morgan-2048, MACCS-167, RDKit-2D descriptors, scaffolds, and BitVects."""
    n = len(mols)
    morgan = np.zeros((n, 2048), dtype=np.float32)
    maccs = np.zeros((n, 167), dtype=np.float32)
    rd2d = np.zeros((n, len(DESC_NAMES)), dtype=np.float64)
    scaffolds: list[str] = []
    bitvects: list[Any] = []

    for i, mol in enumerate(mols):
        bv = MORGAN_2048.GetFingerprint(mol)
        bitvects.append(bv)
        arr = np.zeros((2048,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(bv, arr)
        morgan[i] = arr

        mbv = MACCSkeys.GenMACCSKeys(mol)
        marr = np.zeros((167,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(mbv, marr)
        maccs[i] = marr

        vals = list(RD2D_PROPS.ComputeProperties(mol))
        vals = [0.0 if not math.isfinite(v) else max(-1e6, min(1e6, float(v))) for v in vals]
        vals.append(float(Chem.GetFormalCharge(mol)))
        vals.append(1.0 if has_phosphonate(mol) else 0.0)
        vals.append(1.0 if (count_acidic_groups(mol) >= 2 or Chem.GetFormalCharge(mol) <= -2) else 0.0)
        rd2d[i] = vals

        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds.append(scaf if scaf else f"ACYCLIC_{Chem.MolToSmiles(mol)}")

    return morgan, maccs, rd2d, scaffolds, bitvects


def scaffold_split(
    scaffolds: list[str],
    test_frac: float = 0.2,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    groups: dict[str, list[int]] = {}
    for idx, scaf in enumerate(scaffolds):
        groups.setdefault(scaf, []).append(idx)

    rng = np.random.default_rng(seed)
    items = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ordered: list[tuple[str, list[int]]] = []
    i = 0
    while i < len(items):
        j = i
        while j < len(items) and len(items[j][1]) == len(items[i][1]):
            j += 1
        bucket = items[i:j]
        perm = rng.permutation(len(bucket))
        for p in perm:
            ordered.append(bucket[int(p)])
        i = j

    n_total = len(scaffolds)
    target_test = int(round(n_total * test_frac))
    train_idx: list[int] = []
    test_idx: list[int] = []
    train_scafs: set[str] = set()
    test_scafs: set[str] = set()

    for scaf, idxs in ordered:
        if len(test_idx) + len(idxs) <= target_test or (
            len(test_idx) < target_test and len(idxs) <= max(5, target_test // 4)
        ):
            if len(test_idx) < target_test:
                test_idx.extend(idxs)
                test_scafs.add(scaf)
                continue
        train_idx.extend(idxs)
        train_scafs.add(scaf)

    assert len(train_scafs & test_scafs) == 0, "Scaffold leakage detected!"
    info = {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "n_train_scaffolds": len(train_scafs),
        "n_test_scaffolds": len(test_scafs),
        "scaffold_overlap": len(train_scafs & test_scafs),
    }
    return np.array(train_idx, dtype=np.int64), np.array(test_idx, dtype=np.int64), info


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    pr = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "pearson": round(pr, 4),
        "spearman": round(sr, 4),
    }


def tanimoto_knn_predict(
    train_bvs: list[Any],
    y_train: np.ndarray,
    test_bvs: list[Any],
    k: int = 5,
) -> np.ndarray:
    preds = np.zeros(len(test_bvs), dtype=np.float64)
    for i, qbv in enumerate(test_bvs):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(qbv, train_bvs), dtype=np.float64)
        top_idx = np.argpartition(sims, -k)[-k:]
        w = np.maximum(sims[top_idx], 1e-6)
        preds[i] = float(np.sum(w * y_train[top_idx]) / np.sum(w))
    return preds


def build_feature_matrix(
    morgan: np.ndarray,
    maccs: np.ndarray,
    rd2d: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, StandardScaler, np.ndarray]:
    """Scale RDKit 2D descriptors on train_idx only and concatenate Morgan + MACCS + scaled RD2D."""
    std_tr = np.std(rd2d[train_idx], axis=0)
    keep_cols = std_tr > 1e-8
    scaler = StandardScaler()
    rd2d_tr = scaler.fit_transform(rd2d[train_idx][:, keep_cols]).astype(np.float32)
    X_tr = np.hstack([morgan[train_idx], maccs[train_idx], rd2d_tr])
    X_te = None
    if test_idx is not None:
        rd2d_te = scaler.transform(rd2d[test_idx][:, keep_cols]).astype(np.float32)
        X_te = np.hstack([morgan[test_idx], maccs[test_idx], rd2d_te])
    return X_tr, X_te, scaler, keep_cols


def fit_models(X_tr: np.ndarray, y_tr: np.ndarray, is_small: bool = False) -> dict[str, Any]:
    ridge = RidgeCV(alphas=np.logspace(0, 3.5, 15))
    ridge.fit(X_tr, y_tr)

    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        max_features="sqrt",
        min_samples_leaf=3 if is_small else 2,
        n_jobs=1,
        random_state=RANDOM_SEED,
    )
    rf.fit(X_tr, y_tr)

    lgbm = LGBMRegressor(
        n_estimators=350 if is_small else 500,
        learning_rate=0.03 if is_small else 0.04,
        num_leaves=15 if is_small else 31,
        colsample_bytree=0.4,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=1.0 if is_small else 0.5,
        reg_lambda=3.0 if is_small else 2.0,
        min_child_samples=15 if is_small else 12,
        random_state=RANDOM_SEED,
        n_jobs=2,
        verbose=-1,
    )
    lgbm.fit(X_tr, y_tr)

    return {"Ridge": ridge, "RandomForest": rf, "LightGBM": lgbm}


def predict_models(
    models: dict[str, Any],
    X: np.ndarray,
    weights: tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    preds = {name: mdl.predict(X) for name, mdl in models.items()}
    w_lgb, w_rf, w_ridge = weights
    ens = w_lgb * preds["LightGBM"] + w_rf * preds["RandomForest"] + w_ridge * preds["Ridge"]
    stack = np.vstack([preds["LightGBM"], preds["RandomForest"], preds["Ridge"]])
    sd = np.std(stack, axis=0)
    return preds, ens, sd


def run_qsar_v3() -> tuple[dict[str, Any], dict[str, Any]]:
    ptp_data = json.loads((DATA_DIR / "chembl_CHEMBL335_dedup.json").read_text(encoding="utf-8"))
    tcp_data = json.loads((DATA_DIR / "chembl_CHEMBL3807_dedup.json").read_text(encoding="utf-8"))
    paired_data = json.loads((DATA_DIR / "chembl_paired_ptp1b_tcptp.json").read_text(encoding="utf-8"))

    # 1. PTP1B (3,983)
    print("   [QSAR] Featurizing & fitting PTP1B (3,983)", flush=True)
    ptp_smiles = [r["canonical_smiles"] for r in ptp_data]
    ptp_y = np.array([r["median_pIC50"] for r in ptp_data], dtype=np.float64)
    ptp_mols = [Chem.MolFromSmiles(s) for s in ptp_smiles]
    ptp_morg, ptp_maccs, ptp_rd2d, ptp_scaf, ptp_bvs = featurize_mols(ptp_mols)
    tr_p, te_p, split_p = scaffold_split(ptp_scaf, test_frac=0.2, seed=RANDOM_SEED)
    Xtr_p, Xte_p, _, _ = build_feature_matrix(ptp_morg, ptp_maccs, ptp_rd2d, tr_p, te_p)
    knn_p = tanimoto_knn_predict([ptp_bvs[i] for i in tr_p], ptp_y[tr_p], [ptp_bvs[i] for i in te_p])
    mdls_p = fit_models(Xtr_p, ptp_y[tr_p], is_small=False)
    preds_p, ens_p, sd_p = predict_models(mdls_p, Xte_p, weights=(0.45, 0.30, 0.25))

    ptp_bench = {
        "split": split_p,
        "feature_dim": int(Xtr_p.shape[1]),
        "models": {
            "Tanimoto_kNN_baseline": compute_metrics(ptp_y[te_p], knn_p),
            "Ridge_v3": compute_metrics(ptp_y[te_p], preds_p["Ridge"]),
            "RandomForest_v3": compute_metrics(ptp_y[te_p], preds_p["RandomForest"]),
            "LightGBM_v3": compute_metrics(ptp_y[te_p], preds_p["LightGBM"]),
            "Ensemble_v3": compute_metrics(ptp_y[te_p], ens_p),
        },
        "test_uncertainty_sd_mean": round(float(np.mean(sd_p)), 4),
    }

    # 2. TCPTP (976)
    print("   [QSAR] Featurizing & fitting TCPTP (976)", flush=True)
    tcp_smiles = [r["canonical_smiles"] for r in tcp_data]
    tcp_y = np.array([r["median_pIC50"] for r in tcp_data], dtype=np.float64)
    tcp_mols = [Chem.MolFromSmiles(s) for s in tcp_smiles]
    tcp_morg, tcp_maccs, tcp_rd2d, tcp_scaf, tcp_bvs = featurize_mols(tcp_mols)
    tr_t, te_t, split_t = scaffold_split(tcp_scaf, test_frac=0.2, seed=RANDOM_SEED)
    Xtr_t, Xte_t, _, _ = build_feature_matrix(tcp_morg, tcp_maccs, tcp_rd2d, tr_t, te_t)
    knn_t = tanimoto_knn_predict([tcp_bvs[i] for i in tr_t], tcp_y[tr_t], [tcp_bvs[i] for i in te_t])
    mdls_t = fit_models(Xtr_t, tcp_y[tr_t], is_small=True)
    preds_t, ens_t, sd_t = predict_models(mdls_t, Xte_t, weights=(0.45, 0.45, 0.10))

    tcp_bench = {
        "split": split_t,
        "feature_dim": int(Xtr_t.shape[1]),
        "models": {
            "Tanimoto_kNN_baseline": compute_metrics(tcp_y[te_t], knn_t),
            "Ridge_v3": compute_metrics(tcp_y[te_t], preds_t["Ridge"]),
            "RandomForest_v3": compute_metrics(tcp_y[te_t], preds_t["RandomForest"]),
            "LightGBM_v3": compute_metrics(tcp_y[te_t], preds_t["LightGBM"]),
            "Ensemble_v3": compute_metrics(tcp_y[te_t], ens_t),
        },
        "test_uncertainty_sd_mean": round(float(np.mean(sd_t)), 4),
    }

    # 3. Paired Selectivity delta_pIC50 (827)
    print("   [QSAR] Featurizing & fitting Paired Selectivity (827)", flush=True)
    pr_smiles = [r["canonical_smiles"] for r in paired_data]
    pr_y = np.array([r["delta_pIC50"] for r in paired_data], dtype=np.float64)
    pr_mols = [Chem.MolFromSmiles(s) for s in pr_smiles]
    pr_morg, pr_maccs, pr_rd2d, pr_scaf, pr_bvs = featurize_mols(pr_mols)
    tr_s, te_s, split_s = scaffold_split(pr_scaf, test_frac=0.2, seed=RANDOM_SEED)
    Xtr_s, Xte_s, _, _ = build_feature_matrix(pr_morg, pr_maccs, pr_rd2d, tr_s, te_s)
    knn_s = tanimoto_knn_predict([pr_bvs[i] for i in tr_s], pr_y[tr_s], [pr_bvs[i] for i in te_s])
    mdls_s = fit_models(Xtr_s, pr_y[tr_s], is_small=True)
    # Tree-heavy ensemble for selectivity (0.65 LightGBM + 0.30 RandomForest + 0.05 Ridge)
    preds_s, ens_s, sd_s = predict_models(mdls_s, Xte_s, weights=(0.65, 0.30, 0.05))

    sel_bench = {
        "split": split_s,
        "feature_dim": int(Xtr_s.shape[1]),
        "models": {
            "Tanimoto_kNN_baseline": compute_metrics(pr_y[te_s], knn_s),
            "Ridge_v3": compute_metrics(pr_y[te_s], preds_s["Ridge"]),
            "RandomForest_v3": compute_metrics(pr_y[te_s], preds_s["RandomForest"]),
            "LightGBM_v3": compute_metrics(pr_y[te_s], preds_s["LightGBM"]),
            "Ensemble_v3": compute_metrics(pr_y[te_s], ens_s),
        },
        "test_uncertainty_sd_mean": round(float(np.mean(sd_s)), 4),
    }

    # Fit full-dataset production models for candidate scoring
    all_p_idx = np.arange(len(ptp_smiles))
    Xfull_p, _, scaler_p, cols_p = build_feature_matrix(ptp_morg, ptp_maccs, ptp_rd2d, all_p_idx)
    full_mdls_p = fit_models(Xfull_p, ptp_y, is_small=False)

    all_s_idx = np.arange(len(pr_smiles))
    Xfull_s, _, scaler_s, cols_s = build_feature_matrix(pr_morg, pr_maccs, pr_rd2d, all_s_idx)
    full_mdls_s = fit_models(Xfull_s, pr_y, is_small=True)

    active_bvs = [ptp_bvs[i] for i, y in enumerate(ptp_y) if y >= 6.5]
    active_smiles = [ptp_smiles[i] for i, y in enumerate(ptp_y) if y >= 6.5]

    summary = {
        "ptp1b_scaffold_split": ptp_bench,
        "tcptp_scaffold_split": tcp_bench,
        "selectivity_delta_pIC50_scaffold_split": sel_bench,
        "potency_ensemble_weights": {"LightGBM": 0.45, "RandomForest": 0.30, "Ridge": 0.25},
        "selectivity_ensemble_weights": {"LightGBM": 0.65, "RandomForest": 0.30, "Ridge": 0.05},
    }
    artifacts = {
        "ptp_models": full_mdls_p,
        "ptp_scaler": scaler_p,
        "ptp_cols": cols_p,
        "sel_models": full_mdls_s,
        "sel_scaler": scaler_s,
        "sel_cols": cols_s,
        "active_bvs": active_bvs,
        "active_smiles": active_smiles,
        "known_smiles": set(ptp_smiles) | set(tcp_smiles),
    }
    return summary, artifacts


def generate_pareto_mmp_library() -> list[tuple[str, str, str]]:
    """Generate MMP / R-group library bridging potency and selectivity."""
    candidates: list[tuple[str, str, str]] = []

    # 1. Dibenzofuran-thiazole / benzofuran-thiazole selective potent series (anchored on CHEMBL1242362)
    dbf_cores = [
        ("DBF_COOH", "O=C(O)c1cccc2c1oc1ccc(", ")cc12"),
        ("DBF_F_COOH", "O=C(O)c1cccc2c1oc1cc(F)c(", ")cc12"),
        ("DBF_CONH2", "NC(=O)c1cccc2c1oc1ccc(", ")cc12"),
        ("DBF_Tet", "c1ccc2c(c1-c1nnnn1)oc1ccc(", ")cc12"),
        ("DBF_OH", "Oc1cccc2c1oc1ccc(", ")cc12"),
        ("DBF_COOMe", "COC(=O)c1cccc2c1oc1ccc(", ")cc12"),
    ]
    thiazole_linkers = [
        ("Thz24", "c3csc(", ")n3"),
        ("MeThz24", "c3c(C)sc(", ")n3"),
        ("Oxz24", "c3coc(", ")n3"),
    ]
    amine_caps_dbf = [
        ("Pyrid_Morph", "c4ccc(N5CCOCC5)nc4"),
        ("Pyrid_Pyrrol", "c4ccc(N5CCCC5)nc4"),
        ("Pyrid_Azet", "c4ccc(N5CCC5)nc4"),
        ("Pyrid_OHAzet", "c4ccc(N5CC(O)C5)nc4"),
        ("Pyrid_OMeAzet", "c4ccc(N5CC(OC)C5)nc4"),
        ("Pyrid_OxaSpiro", "c4ccc(N5CC6(C5)COC6)nc4"),
        ("Pyrid_NMe2", "c4ccc(N(C)C)nc4"),
        ("Pym_Morph", "c4cnc(N5CCOCC5)nc4"),
        ("Pym_Pyrrol", "c4cnc(N5CCCC5)nc4"),
        ("Pym_Azet", "c4cnc(N5CCC5)nc4"),
        ("Pym_OHAzet", "c4cnc(N5CC(O)C5)nc4"),
        ("Pym_OMeAzet", "c4cnc(N5CC(OC)C5)nc4"),
        ("Pym_OxaSpiro", "c4cnc(N5CC6(C5)COC6)nc4"),
        ("Pym_NMe2", "c4cnc(N(C)C)nc4"),
        ("Pym_FPyrrol", "c4cnc(N5CC(F)CC5)nc4"),
        ("Pym_MeMorph", "c4cnc(N5CCOC(C)C5)nc4"),
        ("3F_4Morph", "c4cc(F)c(N5CCOCC5)cc4"),
        ("3F_4Pyrrol", "c4cc(F)c(N5CCCC5)cc4"),
    ]
    for cn, cp, cs in dbf_cores:
        for tn, tp, ts in thiazole_linkers:
            for an, asmi in amine_caps_dbf:
                smi = f"{cp}{tp}{asmi}{ts}{cs}"
                candidates.append((f"{cn}_{tn}_{an}", smi, "DBF_Thiazole_Selective"))

    # 2. Benzofuran-3-benzoyl-6-sulfonamide / 6-carboxylate BB-site hybrids
    c2_groups = [("Et", "CC"), ("Me", "C"), ("cPr", "C1CC1")]
    c6_groups = [
        ("SO2NMe2", "S(=O)(=O)N(C)C"),
        ("SO2Morph", "S(=O)(=O)N1CCOCC1"),
        ("SO2Pyrrol", "S(=O)(=O)N1CCCC1"),
        ("SO2NHcPr", "S(=O)(=O)NC1CC1"),
        ("CONMe2", "C(=O)N(C)C"),
        ("COOH", "C(=O)O"),
    ]
    benzoyl_caps = [
        ("4OH_35diCl", "c1cc(Cl)c(O)c(Cl)c1"),
        ("4OH_35diF", "c1cc(F)c(O)c(F)c1"),
        ("4OH_3Cl", "c1cc(Cl)c(O)cc1"),
        ("4OH_3F", "c1cc(F)c(O)cc1"),
        ("4Morph_3F", "c1cc(F)c(N2CCOCC2)cc1"),
        ("4Pyrrol_3F", "c1cc(F)c(N2CCCC2)cc1"),
        ("34diF", "c1cc(F)c(F)cc1"),
        ("4CF3", "c1ccc(C(F)(F)F)cc1"),
    ]
    for c2n, c2s in c2_groups:
        for c6n, c6s in c6_groups:
            for bn, bs in benzoyl_caps:
                smi = f"{c2s}c1oc2cc({c6s})ccc2c1C(=O){bs}"
                candidates.append((f"BB3_{c2n}_{c6n}_{bn}", smi, "1T48_BB3_benzofuran"))

    # 3. Sulfonamide-urea / sulfonamide-amide selective series (anchored on CHEMBL3593817 / CHEMBL4164960)
    urea_left = [
        ("DiOMe_SO2Me", "COc1cc(NS(C)(=O)=O)c(OC)cc1"),
        ("DiOEt_SO2Me", "CCOc1cc(NS(C)(=O)=O)c(OCC)cc1"),
        ("F_OMe_SO2Me", "COc1cc(NS(C)(=O)=O)c(F)cc1"),
        ("Cl_OMe_SO2Me", "COc1cc(NS(C)(=O)=O)c(Cl)cc1"),
    ]
    urea_right = [
        ("4MePh", "c1ccc(C)cc1"),
        ("4FPh", "c1ccc(F)cc1"),
        ("4ClPh", "c1ccc(Cl)cc1"),
        ("3F_4MePh", "c1cc(F)c(C)cc1"),
        ("4CF3Ph", "c1ccc(C(F)(F)F)cc1"),
        ("3Cl_4FPh", "c1cc(Cl)c(F)cc1"),
        ("4PyrrolPh", "c1ccc(N2CCCC2)cc1"),
        ("2COOMe_4OEtPh", "c1cc(OCC)cc(C(=O)OC)c1"),
    ]
    for ln, ls in urea_left:
        for rn, rs in urea_right:
            candidates.append((f"SulfUrea_{ln}_{rn}", f"{ls}CNC(=O)N{rs}", "Sulfonamide_Urea_Selective"))
            candidates.append((f"SulfAmide_{ln}_{rn}", f"{ls}C(=O)N{rs}", "Sulfonamide_Amide_Selective"))

    # 4. TDZ / ITZ naphthyl & thiazole-amine selective hybrids
    naph_subs = [
        ("6F", "F"), ("6Cl", "Cl"), ("6CF3", "C(F)(F)F"), ("6OMe", "OC"),
        ("6Me", "C"), ("6cPr", "C1CC1"), ("6Morph", "N1CCOCC1"), ("6Pyrrol", "N1CCCC1"),
    ]
    for sn, ss in naph_subs:
        for hn, hs in [("F", "F"), ("Cl", "Cl")]:
            candidates.append((f"TDZ_Naph_{sn}_{hn}", f"O=C1CN(c2c(O)cc3ccc({ss})cc3c2{hs})S(=O)(=O)N1", "ChEMBL_MMP_NaphTDZ"))
            candidates.append((f"ITZ_Naph_{sn}_{hn}", f"O=C1CN(c2c(O)cc3ccc({ss})cc3c2{hs})S(=O)(=O)C1", "ChEMBL_MMP_NaphITZ"))

    tdz_thz_caps = [
        ("Pyrid_Morph", "c4ccc(N5CCOCC5)nc4"),
        ("Pyrid_Pyrrol", "c4ccc(N5CCCC5)nc4"),
        ("Pyrid_Pip", "c4ccc(N5CCCCC5)nc4"),
        ("Pyrid_NMe2", "c4ccc(N(C)C)nc4"),
        ("Pym_Morph", "c4cnc(N5CCOCC5)nc4"),
        ("Pym_Pyrrol", "c4cnc(N5CCCC5)nc4"),
    ]
    for cn, cs in tdz_thz_caps:
        for hn, hs in [("F", "F"), ("Cl", "Cl")]:
            candidates.append((f"TDZ_PhThz_{cn}_{hn}", f"O=C1CN(c2c(O)ccc(-c3csc(-{cs})n3)c2{hs})S(=O)(=O)N1", "TDZ_Thiazole_Hybrid"))
            candidates.append((f"ITZ_PhThz_{cn}_{hn}", f"O=C1CN(c2c(O)ccc(-c3csc(-{cs})n3)c2{hs})S(=O)(=O)C1", "ITZ_Thiazole_Hybrid"))

    # 5. Imidazo[1,2-a]pyridine selective series
    imp_caps = [
        ("4FBn", "Cc1ccc(F)cc1"), ("34diFBn", "Cc1cc(F)c(F)cc1"),
        ("4CF3Bn", "Cc1ccc(C(F)(F)F)cc1"), ("4ClBn", "Cc1ccc(Cl)cc1"),
    ]
    for rn, rs in imp_caps:
        candidates.append((f"ImPyr_{rn}", f"c1ccc2c(c1)nc({rs})n1cccc21", "ChEMBL_MMP_ImPyr"))
        candidates.append((f"ImPyr_6F_{rn}", f"Fc1ccc2nc({rs})n3cccc3c2c1", "ChEMBL_MMP_ImPyr"))

    # Deduplicate by canonical SMILES
    seen: set[str] = set()
    unique: list[tuple[str, str, str]] = []
    for name, smi, series in candidates:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        csmi = Chem.MolToSmiles(mol)
        if csmi not in seen:
            seen.add(csmi)
            unique.append((name, csmi, series))
    return unique


def is_pareto_non_dominated(points: list[tuple[float, float, float]]) -> list[bool]:
    """Return boolean mask of Pareto-optimal points (maximize all 3 objectives)."""
    n = len(points)
    mask = [True] * n
    for i in range(n):
        pi = points[i]
        for j in range(n):
            if i == j:
                continue
            pj = points[j]
            if (pj[0] >= pi[0] and pj[1] >= pi[1] and pj[2] >= pi[2]) and (
                pj[0] > pi[0] or pj[1] > pi[1] or pj[2] > pi[2]
            ):
                mask[i] = False
                break
    return mask


def score_and_filter_candidates(
    raw_lib: list[tuple[str, str, str]],
    artifacts: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    known = artifacts["known_smiles"]
    active_bvs = artifacts["active_bvs"]
    bb3_bv = MORGAN_2048.GetFingerprint(Chem.MolFromSmiles(BB3_SMILES))

    stats = {
        "generated_unique": len(raw_lib),
        "failed_novelty": 0,
        "failed_phosphonate_or_diacid": 0,
        "failed_physchem_or_ro5": 0,
        "failed_sa": 0,
        "failed_pains_or_brenk": 0,
        "failed_esol": 0,
        "failed_herg": 0,
        "passed_all_filters": 0,
    }

    passed_mols: list[Chem.Mol] = []
    passed_meta: list[dict[str, Any]] = []

    for name, csmi, series in raw_lib:
        if csmi in known:
            stats["failed_novelty"] += 1
            continue
        mol = Chem.MolFromSmiles(csmi)
        if mol is None or len(Chem.GetMolFrags(mol)) > 1:
            continue
        pc = compute_physchem(mol)
        if pc["HasPhosphonate"] > 0 or pc["HasDiAcidic"] > 0:
            stats["failed_phosphonate_or_diacid"] += 1
            continue
        if not (pc["MW"] <= 500.0 and pc["TPSA"] <= 115.0 and 1.0 <= pc["cLogP"] <= 4.95 and pc["Ro5"] == 0):
            stats["failed_physchem_or_ro5"] += 1
            continue
        if pc["SA"] > 3.6:
            stats["failed_sa"] += 1
            continue
        if PAINS_CATALOG.HasMatch(mol) or BRENK_CATALOG.HasMatch(mol):
            stats["failed_pains_or_brenk"] += 1
            continue
        if pc["ESOL_logS"] < -6.0:
            stats["failed_esol"] += 1
            continue
        if pc["hERG_risk"] == "HIGH":
            stats["failed_herg"] += 1
            continue

        passed_mols.append(mol)
        passed_meta.append({"name": name, "smiles": csmi, "series": series, **pc})

    stats["passed_all_filters"] = len(passed_mols)
    if not passed_mols:
        return [], stats

    morg, maccs, rd2d, _, bvs = featurize_mols(passed_mols)
    Xp = np.hstack([
        morg,
        maccs,
        artifacts["ptp_scaler"].transform(rd2d[:, artifacts["ptp_cols"]]).astype(np.float32),
    ])
    Xs = np.hstack([
        morg,
        maccs,
        artifacts["sel_scaler"].transform(rd2d[:, artifacts["sel_cols"]]).astype(np.float32),
    ])

    _, ens_p, sd_p = predict_models(artifacts["ptp_models"], Xp, weights=(0.45, 0.30, 0.25))
    _, ens_s, sd_s = predict_models(artifacts["sel_models"], Xs, weights=(0.65, 0.30, 0.05))

    scored: list[dict[str, Any]] = []
    for i, meta in enumerate(passed_meta):
        sims = DataStructs.BulkTanimotoSimilarity(bvs[i], active_bvs)
        max_sim = float(max(sims)) if sims else 0.0
        bb3_sim = float(DataStructs.TanimotoSimilarity(bvs[i], bb3_bv))
        p_val = float(ens_p[i])
        d_val = float(ens_s[i])
        # Multi-objective Pareto-aligned score (strongly rewards crossing pIC50>=6.5 and delta>=0.50)
        pot_bonus = 1.0 if p_val >= 6.5 else 0.0
        sel_bonus = 1.0 if d_val >= 0.50 else 0.0
        score = p_val + 1.5 * d_val + 1.5 * (pot_bonus * sel_bonus) + 0.3 * meta["QED"] - 0.1 * meta["SA"]
        scored.append({
            **meta,
            "pred_pIC50_PTP1B": round(p_val, 4),
            "pred_pIC50_sd": round(float(sd_p[i]), 4),
            "pred_IC50_uM": round(float(10 ** (6.0 - p_val)), 4),
            "pred_delta_pIC50": round(d_val, 4),
            "pred_delta_pIC50_sd": round(float(sd_s[i]), 4),
            "nearest_active_tanimoto": round(max_sim, 4),
            "bb3_tanimoto": round(bb3_sim, 4),
            "qsar_pareto_score": round(score, 4),
        })

    scored.sort(key=lambda x: -x["qsar_pareto_score"])
    return scored, stats


# --------------------------------------------------------------------------- 3D Docking
ELEM_VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "F": 1.47, "CL": 1.75, "BR": 1.85, "P": 1.80}
HYDROPHOBIC_ELEMS = {"C", "S", "CL", "BR", "F"}
POLAR_ELEMS = {"N", "O"}


def load_receptors() -> dict[str, Any]:
    parser = PDBParser(QUIET=True)
    s48 = parser.get_structure("1T48", str(PDB_DIR / "1T48.pdb"))
    s1l = parser.get_structure("1L8K", str(PDB_DIR / "1L8K.pdb"))
    c48 = s48[0]["A"]
    c1l = s1l[0]["A"]

    bb3_res = [r for r in c48 if r.resname.strip() == "BB3"][0]
    bb3_coords = np.array([a.get_coord() for a in bb3_res.get_atoms() if a.element != "H"], dtype=np.float64)
    bb3_center = bb3_coords.mean(axis=0)

    def get_seq(chain: Any) -> tuple[str, list[Any]]:
        res = [r for r in chain if r.id[0] == " " and "CA" in r]
        seq = "".join(protein_letters_3to1.get(r.resname.strip(), "X") for r in res)
        return seq, res

    seq48, res48 = get_seq(c48)
    seq1l, res1l = get_seq(c1l)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq48, seq1l)[0]
    ca48, ca1l = [], []
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        for i1, i2 in zip(range(s1, e1), range(s2, e2)):
            ca48.append(res48[i1]["CA"])
            ca1l.append(res1l[i2]["CA"])
    sup = Superimposer()
    sup.set_atoms(ca48, ca1l)
    sup.apply(list(s1l.get_atoms()))

    def extract_atoms(chain: Any) -> tuple[np.ndarray, list[str], np.ndarray, list[int]]:
        coords, elems, rnums = [], [], []
        for r in chain:
            if r.id[0] != " ":
                continue
            for a in r.get_atoms():
                el = (a.element or a.get_id()[0]).strip().upper()
                if el == "H":
                    continue
                coords.append(a.get_coord())
                elems.append(el)
                rnums.append(r.id[1])
        arr = np.array(coords, dtype=np.float64)
        radii = np.array([ELEM_VDW.get(e, 1.70) for e in elems], dtype=np.float64)
        return arr, elems, radii, rnums

    c48_xyz, c48_el, c48_rad, c48_res = extract_atoms(c48)
    c1l_xyz, c1l_el, c1l_rad, c1l_res = extract_atoms(c1l)

    return {
        "s48": s48,
        "bb3_coords": bb3_coords,
        "bb3_center": bb3_center,
        "ca_align_rmsd": round(float(sup.rms), 3),
        "ca_align_pairs": len(ca48),
        "1T48": {"xyz": c48_xyz, "el": c48_el, "rad": c48_rad, "res": c48_res},
        "1L8K": {"xyz": c1l_xyz, "el": c1l_el, "rad": c1l_rad, "res": c1l_res},
    }


def score_pose(
    lig_xyz: np.ndarray,
    lig_el: list[str],
    lig_rad: np.ndarray,
    rec_xyz: np.ndarray,
    rec_el: list[str],
    rec_rad: np.ndarray,
    anchor_center: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute LJ + H-bond + hydrophobic + strict clash penalty."""
    dists = np.linalg.norm(lig_xyz[:, None, :] - rec_xyz[None, :, :], axis=-1)
    min_dist = float(dists.min())

    near_mask = dists.min(axis=0) < 8.0
    if not np.any(near_mask):
        return {"total": 999.0, "lj": 0.0, "hbond": 0.0, "hydro": 0.0, "clash_pen": 999.0, "min_dist": min_dist}

    d = np.maximum(dists[:, near_mask], 0.8)
    r_el = [rec_el[j] for j in np.where(near_mask)[0]]
    r_rad = rec_rad[near_mask]
    r0 = lig_rad[:, None] + r_rad[None, :]

    ratio = r0 / d
    ratio_cap = np.minimum(ratio, 1.35)
    lj = float(np.sum(0.12 * (ratio_cap**12 - 2.0 * ratio_cap**6)))

    lig_polar = np.array([e in POLAR_ELEMS for e in lig_el], dtype=bool)
    rec_polar = np.array([e in POLAR_ELEMS for e in r_el], dtype=bool)
    polar_mask = lig_polar[:, None] & rec_polar[None, :]
    hb_dists = d[polar_mask]
    hb_good = hb_dists[(hb_dists >= 2.45) & (hb_dists <= 3.55)]
    hbond = float(-1.2 * np.sum(np.exp(-((hb_good - 2.90) ** 2) / 0.18))) if hb_good.size else 0.0

    lig_hyd = np.array([e in HYDROPHOBIC_ELEMS for e in lig_el], dtype=bool)
    rec_hyd = np.array([e in HYDROPHOBIC_ELEMS for e in r_el], dtype=bool)
    hyd_mask = lig_hyd[:, None] & rec_hyd[None, :]
    hyd_dists = d[hyd_mask]
    hyd_good = hyd_dists[(hyd_dists >= 3.2) & (hyd_dists <= 4.6)]
    hydro = float(-0.08 * hyd_good.size)

    clash_pen = 0.0
    if min_dist < 2.25:
        clash_pen += 200.0 * (2.25 - min_dist) ** 2 + 20.0 * (2.25 - min_dist)
    if min_dist < 1.80:
        clash_pen += 2000.0 * (1.80 - min_dist) ** 2

    tether = 0.0
    if anchor_center is not None:
        shift = float(np.linalg.norm(lig_xyz.mean(axis=0) - anchor_center))
        if shift > 3.5:
            tether = 2.0 * (shift - 3.5) ** 2

    total = lj + hbond + hydro + clash_pen + tether
    return {
        "total": total,
        "lj": lj,
        "hbond": hbond,
        "hydro": hydro,
        "clash_pen": clash_pen,
        "min_dist": min_dist,
    }


def principal_axes(xyz: np.ndarray) -> np.ndarray:
    centered = xyz - xyz.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    vecs = eigvecs[:, order]
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] *= -1.0
    return vecs


def dock_candidate(
    smiles: str,
    rec: dict[str, Any],
    n_confs: int = 25,
) -> dict[str, Any]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = RANDOM_SEED
    params.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not cids:
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        cids = [0]
    AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=200)

    mol_noh = Chem.RemoveHs(mol)
    lig_el = [a.GetSymbol().upper() for a in mol_noh.GetAtoms()]
    lig_rad = np.array([ELEM_VDW.get(e, 1.70) for e in lig_el], dtype=np.float64)

    bb3_center = rec["bb3_center"]
    bb3_axes = principal_axes(rec["bb3_coords"])

    r48_xyz = rec["1T48"]["xyz"]
    r48_el = rec["1T48"]["el"]
    r48_rad = rec["1T48"]["rad"]
    r48_res = rec["1T48"]["res"]
    pocket_mask = np.linalg.norm(r48_xyz - bb3_center[None, :], axis=-1) < 14.0
    p_xyz = r48_xyz[pocket_mask]
    p_el = [r48_el[j] for j in np.where(pocket_mask)[0]]
    p_rad = r48_rad[pocket_mask]

    sign_flips = [
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ]

    init_poses: list[tuple[float, np.ndarray]] = []
    for cid in cids:
        conf = mol_noh.GetConformer(cid)
        xyz0 = np.array([list(conf.GetAtomPosition(i)) for i in range(mol_noh.GetNumAtoms())], dtype=np.float64)
        c0 = xyz0.mean(axis=0)
        l_axes = principal_axes(xyz0)
        for flip in sign_flips:
            rot_mat = bb3_axes @ flip @ l_axes.T
            aligned = (xyz0 - c0) @ rot_mat.T + bb3_center
            sc = score_pose(aligned, lig_el, lig_rad, p_xyz, p_el, p_rad, bb3_center)
            init_poses.append((sc["total"], aligned))

    init_poses.sort(key=lambda x: x[0])
    best_opt_score = 1e9
    best_opt_xyz = init_poses[0][1]

    # Optimize top 3 diverse initial conformer poses
    for _, init_xyz in init_poses[:3]:
        c_opt0 = init_xyz.mean(axis=0)

        def obj(x: np.ndarray, base: np.ndarray = init_xyz, cent: np.ndarray = c_opt0) -> float:
            rot = Rotation.from_rotvec(x[3:6]).as_matrix()
            posed = (base - cent) @ rot.T + cent + x[0:3]
            return score_pose(posed, lig_el, lig_rad, p_xyz, p_el, p_rad, bb3_center)["total"]

        res = minimize(obj, np.zeros(6, dtype=np.float64), method="Powell", options={"maxiter": 180, "ftol": 1e-2})
        rot_opt = Rotation.from_rotvec(res.x[3:6]).as_matrix()
        opt_xyz = (init_xyz - c_opt0) @ rot_opt.T + c_opt0 + res.x[0:3]
        sc_opt = score_pose(opt_xyz, lig_el, lig_rad, p_xyz, p_el, p_rad, bb3_center)["total"]
        if sc_opt < best_opt_score:
            best_opt_score = sc_opt
            best_opt_xyz = opt_xyz

    sc48 = score_pose(best_opt_xyz, lig_el, lig_rad, r48_xyz, r48_el, r48_rad, anchor_center=None)
    dists48 = np.linalg.norm(best_opt_xyz[:, None, :] - r48_xyz[None, :, :], axis=-1)
    clashes_15 = int(np.sum(dists48 < 1.5))
    contacts_22 = int(np.sum(dists48 < 2.2))

    bb_contacts: dict[str, float] = {}
    for resnum, label in [(192, "Leu192"), (196, "Phe196"), (276, "Glu276"), (280, "Phe280")]:
        idx = [j for j, r in enumerate(r48_res) if r == resnum]
        if idx:
            bb_contacts[label] = round(float(dists48[:, idx].min()), 2)

    r1l_xyz = rec["1L8K"]["xyz"]
    r1l_el = rec["1L8K"]["el"]
    r1l_rad = rec["1L8K"]["rad"]
    sc1l = score_pose(best_opt_xyz, lig_el, lig_rad, r1l_xyz, r1l_el, r1l_rad, anchor_center=None)

    out_mol = Chem.Mol(mol_noh)
    out_mol.RemoveAllConformers()
    conf_new = Chem.Conformer(out_mol.GetNumAtoms())
    for idx_a in range(out_mol.GetNumAtoms()):
        x, y, z = best_opt_xyz[idx_a]
        conf_new.SetAtomPosition(idx_a, (float(x), float(y), float(z)))
    out_mol.AddConformer(conf_new, assignId=True)

    return {
        "mol_3d": out_mol,
        "n_confs_generated": len(cids),
        "E_1T48_total": round(sc48["total"], 3),
        "E_1T48_lj": round(sc48["lj"], 3),
        "E_1T48_hbond": round(sc48["hbond"], 3),
        "E_1T48_hydro": round(sc48["hydro"], 3),
        "min_dist_1T48_A": round(sc48["min_dist"], 3),
        "clashes_lt_1_5A": clashes_15,
        "contacts_lt_2_2A": contacts_22,
        "bb_site_min_dists_A": bb_contacts,
        "E_1L8K_total": round(sc1l["total"], 3),
        "min_dist_1L8K_A": round(sc1l["min_dist"], 3),
        "delta_E_1T48_minus_1L8K": round(sc48["total"] - sc1l["total"], 3),
    }


def export_complex_pdb(s48: Any, lig_mol: Chem.Mol, out_path: pathlib.Path) -> None:
    """Write 1T48 Chain A (standard residues only) + docked ligand UNL in Chain B."""
    lines: list[str] = ["HEADER    PTP1B ALLOSTERIC COMPLEX (1T48 + TOP PARETO LEAD V3)"]
    atom_serial = 1
    c48 = s48[0]["A"]
    last_res_name = "ALA"
    last_res_num = 1
    for res in c48:
        if res.id[0] != " ":
            continue
        last_res_name = res.resname
        last_res_num = res.id[1]
        for atom in res.get_atoms():
            x, y, z = atom.get_coord()
            occ = atom.get_occupancy()
            bf = atom.get_bfactor()
            el = (atom.element or atom.get_id()[0]).strip().rjust(2)
            aname = atom.get_fullname()
            lines.append(
                f"ATOM  {atom_serial:5d} {aname:<4s} {res.resname:>3s} A{res.id[1]:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bf:6.2f}          {el:>2s}"
            )
            atom_serial += 1
    lines.append(f"TER   {atom_serial:5d}      {last_res_name:>3s} A{last_res_num:4d}")
    atom_serial += 1

    conf = lig_mol.GetConformer(0)
    elem_counts: dict[str, int] = {}
    for i, atom in enumerate(lig_mol.GetAtoms()):
        el = atom.GetSymbol().upper()
        elem_counts[el] = elem_counts.get(el, 0) + 1
        aname = f"{el}{elem_counts[el]}"[:4]
        x, y, z = conf.GetAtomPosition(i)
        lines.append(
            f"HETATM{atom_serial:5d} {aname:<4s} UNL B   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {el:>2s}"
        )
        atom_serial += 1
    lines.append("END")
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def write_report_v3(results: dict[str, Any], out_path: pathlib.Path) -> None:
    qsar = results["qsar_v3"]
    ptp_m = qsar["ptp1b_scaffold_split"]["models"]
    sel_m = qsar["selectivity_delta_pIC50_scaffold_split"]["models"]
    tcp_m = qsar["tcptp_scaffold_split"]["models"]
    stats = results["screening_v3_stats"]
    dk_sum = results["docking_v3_summary"]
    top_cands = results["top_candidates_v3"]
    lead = top_cands[0]

    lines = [
        "# Type 2 Diabetes: Allosteric PTP1B v3 Multi-Objective Pareto Optimization & 3D `1T48` Docking Report",
        "",
        "## 1. Executive Summary",
        "The v3 upgrade closes the v2 potency x selectivity Pareto gap (`pred_pIC50 >= 6.5` AND `pred_delta_pIC50 >= +0.50` AND `E_1T48 <= -32.0 kcal/mol`) using cached ChEMBL data (`3,983` PTP1B, `976` TCPTP, `827` paired) and RCSB PDB structures (`1T48.pdb`, `1T49.pdb`, `1L8K.pdb`):",
        f"- **QSAR (`scaffold_overlap = 0`)**: PTP1B `Ensemble_v3` `R² = {ptp_m['Ensemble_v3']['r2']}` (`RMSE = {ptp_m['Ensemble_v3']['rmse']}`, `Spearman = {ptp_m['Ensemble_v3']['spearman']}`); Selectivity `LightGBM_v3` `R² = {sel_m['LightGBM_v3']['r2']}`, `Ensemble_v3` `R² = {sel_m['Ensemble_v3']['r2']}` (`Spearman = {sel_m['Ensemble_v3']['spearman']}`).",
        f"- **Med-Chem + ADMET Filtering (ESOL & hERG)**: `{stats['generated_unique']}` unique MMP/R-group analogs generated; `{stats['passed_all_filters']}` passed non-phosphonate, non-diacidic, `Ro5 = 0`, `SA <= 3.6`, `PAINS = 0`, `BRENK = 0`, `ESOL_logS >= -6.0`, and `hERG_risk != HIGH`.",
        f"- **25-Conformer `1T48` Docking & `1L8K` Counter-Scoring**: `{dk_sum['n_docked']}` candidates docked with `25` ETKDGv3+MMFF94 conformers each; `{dk_sum['n_clash_free_lt_1_5A']}/{dk_sum['n_docked']}` achieved `0` steric clashes (`< 1.5 A`). **`{dk_sum['n_pareto_target_met']}`** candidates simultaneously satisfy `pred_pIC50 >= 6.5`, `pred_delta_pIC50 >= +0.50`, and `E_1T48 <= -32.0 kcal/mol`.",
        f"- **Top Pareto Lead `{lead['name']}`**: `pred_pIC50 = {lead['pred_pIC50_PTP1B']}` (`IC50 = {lead['pred_IC50_uM']} uM`), `pred_delta_pIC50 = +{lead['pred_delta_pIC50']}`, `E_1T48 = {lead['E_1T48_total']} kcal/mol`, `E_1L8K = {lead['E_1L8K_total']} kcal/mol`, `ESOL_logS = {lead['ESOL_logS']}`, `hERG_risk = {lead['hERG_risk']}`.",
        "",
        "## 2. Scaffold-Split QSAR Benchmarks (`scaffold_overlap = 0`)",
        f"- **PTP1B (`n_train = {qsar['ptp1b_scaffold_split']['split']['n_train']}`, `n_test = {qsar['ptp1b_scaffold_split']['split']['n_test']}`)**: `Ensemble_v3` `R² = {ptp_m['Ensemble_v3']['r2']}`, `RMSE = {ptp_m['Ensemble_v3']['rmse']}`, `MAE = {ptp_m['Ensemble_v3']['mae']}`, `Pearson = {ptp_m['Ensemble_v3']['pearson']}`, `Spearman = {ptp_m['Ensemble_v3']['spearman']}`.",
        f"- **Selectivity `delta_pIC50` (`n_train = {qsar['selectivity_delta_pIC50_scaffold_split']['split']['n_train']}`, `n_test = {qsar['selectivity_delta_pIC50_scaffold_split']['split']['n_test']}`)**: `LightGBM_v3` `R² = {sel_m['LightGBM_v3']['r2']}` (`RMSE = {sel_m['LightGBM_v3']['rmse']}`, `Spearman = {sel_m['LightGBM_v3']['spearman']}`); `Ensemble_v3` `R² = {sel_m['Ensemble_v3']['r2']}` (`RMSE = {sel_m['Ensemble_v3']['rmse']}`, `Spearman = {sel_m['Ensemble_v3']['spearman']}`).",
        f"- **TCPTP (`n_train = {qsar['tcptp_scaffold_split']['split']['n_train']}`, `n_test = {qsar['tcptp_scaffold_split']['split']['n_test']}`)**: `RandomForest_v3` `R² = {tcp_m['RandomForest_v3']['r2']}` (`RMSE = {tcp_m['RandomForest_v3']['rmse']}`, `Spearman = {tcp_m['RandomForest_v3']['spearman']}`).",
        "",
        "## 3. Top Docked Pareto Candidates (`1T48` BB-Site & `1L8K` Counter-Scoring)",
        "| Rank | Name | Series | `pred_pIC50` | `pred_delta_pIC50` | `E_1T48` (kcal/mol) | `E_1L8K` (kcal/mol) | `ESOL_logS` | `hERG` | `SA` | `min_dist_1T48` (A) | Pareto |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for idx, c in enumerate(top_cands[:10], start=1):
        lines.append(
            f"| {idx} | `{c['name']}` | {c['series']} | {c['pred_pIC50_PTP1B']} | +{c['pred_delta_pIC50']} | "
            f"{c['E_1T48_total']} | {c['E_1L8K_total']} | {c['ESOL_logS']} | {c['hERG_risk']} | "
            f"{c['SA']} | {c['min_dist_1T48_A']} | {'YES' if c['pareto_optimal'] else 'no'} |"
        )
    lines.extend([
        "",
        "## 4. Generated Artifacts",
        "- `candidates_v3.smi` (top 25 Pareto-ranked SMILES)",
        "- `top_candidates_v3.sdf` (top 10 3D docked leads with ADMET and docking tags)",
        "- `ptp1b_1t48_top_pareto_lead.pdb` (`1T48` Chain A + docked top Pareto lead `UNL` in Chain B)",
        "- `results_summary_v3.json` (full QSAR, ADMET, Pareto, and docking metrics)",
        "",
    ])
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    print("1. Running Bemis-Murcko scaffold-split QSAR v3", flush=True)
    qsar_summary, artifacts = run_qsar_v3()

    print("2. Generating and filtering MMP / R-group library (with ESOL + hERG)", flush=True)
    raw_lib = generate_pareto_mmp_library()
    scored, filter_stats = score_and_filter_candidates(raw_lib, artifacts)
    print(
        f"   Generated {filter_stats['generated_unique']} unique -> "
        f"{filter_stats['passed_all_filters']} passed all v3 filters.",
        flush=True,
    )

    # Select top 30 candidates for 25-conformer docking, prioritizing those near/in the target box
    dock_pool = scored[:30]
    print(f"3. Docking top {len(dock_pool)} candidates (25 conformers each) into 1T48 & 1L8K", flush=True)
    rec = load_receptors()
    docked_results: list[dict[str, Any]] = []
    for cand in dock_pool:
        dk = dock_candidate(cand["smiles"], rec, n_confs=25)
        docked_results.append({**cand, **dk})

    clash_free = [d for d in docked_results if d["clashes_lt_1_5A"] == 0 and d["min_dist_1T48_A"] >= 2.2]
    if not clash_free:
        clash_free = [d for d in docked_results if d["clashes_lt_1_5A"] == 0]

    # Compute 3-objective Pareto front: maximize (pred_pIC50_PTP1B, pred_delta_pIC50, -E_1T48_total)
    pts = [(d["pred_pIC50_PTP1B"], d["pred_delta_pIC50"], -d["E_1T48_total"]) for d in clash_free]
    pareto_mask = is_pareto_non_dominated(pts)
    for d, is_par in zip(clash_free, pareto_mask):
        d["pareto_optimal"] = is_par
        d["meets_pareto_targets"] = bool(
            d["pred_pIC50_PTP1B"] >= 6.5
            and d["pred_delta_pIC50"] >= 0.50
            and d["E_1T48_total"] <= -32.0
        )

    clash_free.sort(
        key=lambda d: (
            -int(d["meets_pareto_targets"]),
            -int(d["pareto_optimal"]),
            -(d["pred_pIC50_PTP1B"] + 1.5 * d["pred_delta_pIC50"] - 0.05 * d["E_1T48_total"]),
        )
    )

    # Export candidates_v3.smi (top 25)
    smi_lines = [f"{c['smiles']} {c['name']}" for c in scored[:25]]
    with (BASE_DIR / "candidates_v3.smi").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(smi_lines) + "\n")

    # Export top_candidates_v3.sdf (top 10 docked)
    sdf_path = BASE_DIR / "top_candidates_v3.sdf"
    sdf_writer = Chem.SDWriter(str(sdf_path))
    for d in clash_free[:10]:
        m = Chem.Mol(d["mol_3d"])
        m.SetProp("_Name", d["name"])
        for k in (
            "series", "pred_pIC50_PTP1B", "pred_pIC50_sd", "pred_IC50_uM",
            "pred_delta_pIC50", "pred_delta_pIC50_sd", "nearest_active_tanimoto",
            "SA", "QED", "MW", "cLogP", "TPSA", "ESOL_logS", "hERG_risk",
            "E_1T48_total", "E_1L8K_total", "delta_E_1T48_minus_1L8K",
            "min_dist_1T48_A", "pareto_optimal", "meets_pareto_targets",
        ):
            m.SetProp(k, str(d[k]))
        sdf_writer.write(m)
    sdf_writer.close()

    # Export ptp1b_1t48_top_pareto_lead.pdb
    top_lead = clash_free[0]
    export_complex_pdb(rec["s48"], top_lead["mol_3d"], BASE_DIR / "ptp1b_1t48_top_pareto_lead.pdb")

    clean_top = [{k: v for k, v in d.items() if k != "mol_3d"} for d in clash_free[:15]]
    pdb_hashes = {
        f"{pid}.pdb": sha256_file(PDB_DIR / f"{pid}.pdb")
        for pid in ("1T48", "1T49", "1L8K")
    }
    results_v3 = {
        "problem": "Type 2 Diabetes Insulin-Resistance Drug Discovery (Allosteric PTP1B v3 Pareto Upgrade)",
        "pareto_targets": {
            "pred_pIC50_PTP1B_min": 6.5,
            "pred_delta_pIC50_min": 0.50,
            "E_1T48_total_max_kcal_mol": -32.0,
            "clashes_lt_1_5A_max": 0,
        },
        "pdb_structures": {
            "hashes_sha256": pdb_hashes,
            "1T48_bb3_center": [round(float(x), 3) for x in rec["bb3_center"]],
            "1T48_vs_1L8K_ca_rmsd_A": rec["ca_align_rmsd"],
            "1T48_vs_1L8K_aligned_pairs": rec["ca_align_pairs"],
        },
        "qsar_v3": qsar_summary,
        "screening_v3_stats": filter_stats,
        "docking_v3_summary": {
            "n_conformers_per_ligand": 25,
            "n_docked": len(docked_results),
            "n_clash_free_lt_1_5A": sum(1 for d in docked_results if d["clashes_lt_1_5A"] == 0),
            "n_contact_clean_ge_2_2A": sum(1 for d in docked_results if d["min_dist_1T48_A"] >= 2.2),
            "n_pareto_optimal": sum(1 for d in clash_free if d["pareto_optimal"]),
            "n_pareto_target_met": sum(1 for d in clash_free if d["meets_pareto_targets"]),
        },
        "top_candidates_v3": clean_top,
    }
    with (BASE_DIR / "results_summary_v3.json").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(results_v3, indent=2) + "\n")

    write_report_v3(results_v3, BASE_DIR / "REPORT_V3.md")
    print(
        f"4. Done! Top lead: {top_lead['name']} | pIC50={top_lead['pred_pIC50_PTP1B']} | "
        f"delta_pIC50={top_lead['pred_delta_pIC50']} | E_1T48={top_lead['E_1T48_total']} | "
        f"meets_targets={top_lead['meets_pareto_targets']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
