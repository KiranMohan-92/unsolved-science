#!/usr/bin/env python3
"""Real-Human Diabetic Retinopathy Cross-Cohort Solver (IDRiD + RFMiD 2.0).

Evaluates:
  1. IDRiD (n=516): 5-fold stratified CV for Referable DR (>=2), Sight-Threatening DR (>=3),
     and Diabetic Macular Edema (DME >= 1), comparing Handcrafted-Only, Uncalibrated Deep,
     and Deep+Quality Fusion + Out-of-Fold Platt Calibration.
  2. RFMiD 2.0 (n=860): 5-fold stratified CV for DR + Media Haze (MH) selective abstention
     triage (HLTH-20142-B1 protocol: zero exclusion of hazy frames).
  3. External Cross-Cohort Transfer (IDRiD -> RFMiD 2.0 and RFMiD 2.0 -> IDRiD): measures
     zero-shot calibration drift (raw ECE/Brier) vs. bounded 20% local site-recalibration
     evaluated on the remaining 80% held-out target cohort across 5 stratified splits.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

SEED = 42
BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_PATH = DATA_DIR / "features_cache.npz"


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_ece_10bin(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    ece = 0.0
    n = len(y)
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        mask = (p >= lo) & (p <= hi if b == 9 else p < hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return round(float(ece), 4)


def sens_at_spec(y_true: np.ndarray, scores: np.ndarray, min_spec: float = 0.80) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    neg_scores = s[y == 0]
    if len(neg_scores) == 0 or np.sum(y == 1) == 0:
        return 0.0
    thr = float(np.quantile(neg_scores, min_spec))
    return round(float(np.mean(s[y == 1] >= thr)), 4)


def spec_at_sens(y_true: np.ndarray, scores: np.ndarray, min_sens: float = 0.90) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos_scores = s[y == 1]
    if len(pos_scores) == 0 or np.sum(y == 0) == 0:
        return 0.0
    thr = float(np.quantile(pos_scores, 1.0 - min_sens))
    return round(float(np.mean(s[y == 0] < thr)), 4)


def eval_binary(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "ece_10bin": compute_ece_10bin(y, p),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "sens_at_80spec": sens_at_spec(y, p, 0.80),
        "spec_at_90sens": spec_at_sens(y, p, 0.90),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def crop_fundus_and_extract_quality(img_path: pathlib.Path) -> tuple[Image.Image, np.ndarray]:
    """Crop dark border, return 224x224 RGB PIL image and 16 interpretable quality/lesion features."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mask = gray > 10.0
    if np.mean(mask) > 0.05:
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        rgb = rgb.crop((x0, y0, x1, y1))

    small = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    s_arr = np.asarray(small, dtype=np.float32) / 255.0
    r_ch, g_ch, b_ch = s_arr[:, :, 0], s_arr[:, :, 1], s_arr[:, :, 2]
    lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
    fov = lum > 0.04
    if np.sum(fov) < 100:
        fov = np.ones_like(lum, dtype=bool)

    # Laplacian sharpness on green channel inside FOV
    lap = (
        -4.0 * g_ch[1:-1, 1:-1]
        + g_ch[:-2, 1:-1]
        + g_ch[2:, 1:-1]
        + g_ch[1:-1, :-2]
        + g_ch[1:-1, 2:]
    )
    lap_fov = lap[fov[1:-1, 1:-1]]
    lap_var = float(np.var(lap_fov)) if len(lap_fov) else 0.0

    # Dark-channel haze proxy (min RGB channel) & green local contrast
    dark_ch = np.minimum(np.minimum(r_ch, g_ch), b_ch)[fov]
    haze_mean = float(np.mean(dark_ch))
    haze_p90 = float(np.quantile(dark_ch, 0.90))

    g_fov = g_ch[fov]
    r_fov = r_ch[fov]
    b_fov = b_ch[fov]
    g_std = float(np.std(g_fov))
    g_iqr = float(np.quantile(g_fov, 0.75) - np.quantile(g_fov, 0.25))

    # Quadrant illumination uniformity
    h, w = lum.shape
    q_means = [
        float(np.mean(lum[: h // 2, : w // 2])),
        float(np.mean(lum[: h // 2, w // 2 :])),
        float(np.mean(lum[h // 2 :, : w // 2])),
        float(np.mean(lum[h // 2 :, w // 2 :])),
    ]
    illum_unif = float(np.std(q_means))

    # Shannon entropy of green channel inside FOV
    hist, _ = np.histogram(g_fov, bins=32, range=(0.0, 1.0))
    prob = hist[hist > 0] / float(np.sum(hist))
    entropy = float(-np.sum(prob * np.log2(prob)))

    # Bright exudate & dark hemorrhage color-opponent tails
    exudate_tail = float(np.quantile(g_fov - 0.5 * b_fov, 0.98))
    hem_tail = float(np.quantile(r_fov - g_fov, 0.98) - np.quantile(r_fov - g_fov, 0.05))
    red_green_ratio = float(np.mean(r_fov) / (np.mean(g_fov) + 1e-4))
    blue_green_ratio = float(np.mean(b_fov) / (np.mean(g_fov) + 1e-4))

    q_feats = np.array(
        [
            math.log1p(lap_var * 1e4),
            haze_mean,
            haze_p90,
            float(np.mean(g_fov)),
            g_std,
            g_iqr,
            illum_unif,
            entropy,
            exudate_tail,
            hem_tail,
            red_green_ratio,
            blue_green_ratio,
            float(np.quantile(lum[fov], 0.10)),
            float(np.quantile(lum[fov], 0.90)),
            float(np.mean(r_fov)),
            float(np.mean(b_fov)),
        ],
        dtype=np.float32,
    )
    return small, q_feats


def load_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load IDRiD (516) and RFMiD 2.0 (860) unified metadata tables."""
    iddir = DATA_DIR / "IDRiD_Disease_Grading" / "B. Disease Grading"
    id_rows: list[dict[str, Any]] = []
    for csv_rel, img_rel, split_name in [
        ("2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv", "1. Original Images/a. Training Set", "train"),
        ("2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv", "1. Original Images/b. Testing Set", "test"),
    ]:
        df = pd.read_csv(iddir / csv_rel)
        for _, row in df.iterrows():
            img_name = str(row["Image name"]).strip()
            img_path = iddir / img_rel / f"{img_name}.jpg"
            dr_grade = int(row["Retinopathy grade"])
            dme_grade = int(row["Risk of macular edema "])
            id_rows.append(
                {
                    "cohort": "IDRiD",
                    "split": split_name,
                    "image_id": f"{split_name}_{img_name}",
                    "image_path": str(img_path),
                    "dr_grade": dr_grade,
                    "referable_dr": int(dr_grade >= 2),
                    "stdr": int(dr_grade >= 3),
                    "dme": int(dme_grade >= 1),
                    "media_haze": 0,
                }
            )
    df_id = pd.DataFrame(id_rows)

    rfdir = DATA_DIR / "RFMiD2_0"
    all_rf_imgs = {
        p.stem: p
        for p in rfdir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    }
    rf_rows: list[dict[str, Any]] = []
    for sub, csv_name, split_name in [
        ("Training_set", "RFMiD_2_Training_labels.csv", "train"),
        ("Validation_set", "RFMiD_2_Validation_labels.csv", "val"),
        ("Test_set", "RFMiD_2_Testing_labels.csv", "test"),
    ]:
        df = pd.read_csv(rfdir / sub / csv_name, encoding="latin1")
        for _, row in df.iterrows():
            iid = str(int(row["ID"]))
            img_path = all_rf_imgs.get(iid)
            if img_path is None:
                continue
            rf_rows.append(
                {
                    "cohort": "RFMiD2_0",
                    "split": split_name,
                    "image_id": f"{split_name}_{iid}",
                    "image_path": str(img_path),
                    "dr_grade": -1,
                    "referable_dr": int(row["DR"]),
                    "stdr": -1,
                    "dme": -1,
                    "media_haze": int(row["MH"]),
                }
            )
    df_rf = pd.DataFrame(rf_rows)
    return df_id, df_rf


def extract_or_load_features(df_all: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen ResNet18 + MobileNetV3-Large embeddings and 16 quality biomarkers."""
    if CACHE_PATH.exists():
        npz = np.load(CACHE_PATH)
        if len(npz["deep"]) == len(df_all):
            return npz["deep"], npz["qual"]

    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.fc = torch.nn.Identity()
    resnet.train(False)

    mnet = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    mnet.classifier = torch.nn.Identity()
    mnet.train(False)

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    deep_list: list[np.ndarray] = []
    qual_list: list[np.ndarray] = []
    batch_imgs: list[torch.Tensor] = []

    def _flush() -> None:
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs, dim=0)
        with torch.no_grad():
            f1 = resnet(x).numpy()
            f2 = mnet(x).numpy()
        deep_list.append(np.hstack([f1, f2]).astype(np.float32))
        batch_imgs.clear()

    for p_str in df_all["image_path"]:
        pil_img, q_vec = crop_fundus_and_extract_quality(pathlib.Path(p_str))
        qual_list.append(q_vec)
        batch_imgs.append(tf(pil_img))
        if len(batch_imgs) == 32:
            _flush()
    _flush()

    deep_arr = np.vstack(deep_list)
    qual_arr = np.vstack(qual_list)
    np.savez_compressed(CACHE_PATH, deep=deep_arr, qual=qual_arr)
    return deep_arr, qual_arr


def _fit_fusion_models(
    x_deep_tr: np.ndarray,
    x_qual_tr: np.ndarray,
    y_tr: np.ndarray,
    x_deep_te: np.ndarray,
    x_qual_te: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Quality-Only, Uncalibrated Deep, and Out-of-Fold Calibrated Deep+Quality Fusion."""
    # 1. Quality-only Ridge Logistic
    sc_q = StandardScaler()
    zq_tr = sc_q.fit_transform(x_qual_tr)
    zq_te = sc_q.transform(x_qual_te)
    m_q = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    m_q.fit(zq_tr, y_tr)
    p_qual = m_q.predict_proba(zq_te)[:, 1]

    # 2. Deep-only L2 Logistic (uncalibrated)
    sc_d = StandardScaler()
    zd_tr = sc_d.fit_transform(x_deep_tr)
    zd_te = sc_d.transform(x_deep_te)
    m_d = LogisticRegression(C=0.05, max_iter=1000, random_state=seed)
    m_d.fit(zd_tr, y_tr)
    p_deep_raw = m_d.predict_proba(zd_te)[:, 1]

    # 3. Fusion (PCA(64) on Deep + Quality) with inner 3-fold OOF Platt Calibration
    n_comp = min(64, zd_tr.shape[0] // 3, zd_tr.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    dpca_tr = pca.fit_transform(zd_tr)
    dpca_te = pca.transform(zd_te)
    xf_tr = np.hstack([dpca_tr, zq_tr])
    xf_te = np.hstack([dpca_te, zq_te])

    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_lr = np.zeros(len(y_tr), dtype=float)
    oof_lgb = np.zeros(len(y_tr), dtype=float)

    for itr, iva in inner.split(xf_tr, y_tr):
        lr_i = LogisticRegression(C=0.08, max_iter=1000, random_state=seed)
        lr_i.fit(zd_tr[itr], y_tr[itr])
        oof_lr[iva] = lr_i.predict_proba(zd_tr[iva])[:, 1]

        gbm_i = lgb.LGBMClassifier(
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            random_state=seed,
            verbose=-1,
            n_jobs=4,
        )
        gbm_i.fit(xf_tr[itr], y_tr[itr])
        oof_lgb[iva] = gbm_i.predict_proba(xf_tr[iva])[:, 1]

    oof_blend = 0.60 * oof_lr + 0.40 * oof_lgb
    platt = LogisticRegression(C=10.0, max_iter=500, random_state=seed)
    platt.fit(_logit(oof_blend), y_tr)

    gbm_full = lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    )
    gbm_full.fit(xf_tr, y_tr)
    p_blend_te = 0.60 * p_deep_raw + 0.40 * gbm_full.predict_proba(xf_te)[:, 1]
    p_fusion_cal = platt.predict_proba(_logit(p_blend_te))[:, 1]

    return p_qual, p_deep_raw, p_fusion_cal


def run_idrid_cv(deep: np.ndarray, qual: np.ndarray, df_id: pd.DataFrame) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    out: dict[str, Any] = {}
    for target in ("referable_dr", "stdr", "dme"):
        y = df_id[target].to_numpy(dtype=int)
        p_q_all = np.zeros(len(y), dtype=float)
        p_d_all = np.zeros(len(y), dtype=float)
        p_f_all = np.zeros(len(y), dtype=float)
        for fold, (tr, te) in enumerate(skf.split(deep, y)):
            pq, pd_raw, pf = _fit_fusion_models(deep[tr], qual[tr], y[tr], deep[te], qual[te], seed=SEED + fold)
            p_q_all[te] = pq
            p_d_all[te] = pd_raw
            p_f_all[te] = pf
        out[target] = {
            "n_total": int(len(y)),
            "n_pos": int(np.sum(y)),
            "quality_only": eval_binary(y, p_q_all),
            "deep_uncalibrated": eval_binary(y, p_d_all),
            "fusion_platt_calibrated": eval_binary(y, p_f_all),
        }
    return out


def run_rfmid_cv(deep: np.ndarray, qual: np.ndarray, df_rf: pd.DataFrame) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y_dr = df_rf["referable_dr"].to_numpy(dtype=int)
    y_mh = df_rf["media_haze"].to_numpy(dtype=int)

    p_dr_all = np.zeros(len(y_dr), dtype=float)
    p_mh_all = np.zeros(len(y_mh), dtype=float)

    # Stratify jointly on (DR, MH)
    joint = y_dr * 2 + y_mh
    for fold, (tr, te) in enumerate(skf.split(deep, joint)):
        _, _, pf_dr = _fit_fusion_models(deep[tr], qual[tr], y_dr[tr], deep[te], qual[te], seed=SEED + fold)
        _, _, pf_mh = _fit_fusion_models(deep[tr], qual[tr], y_mh[tr], deep[te], qual[te], seed=SEED + 100 + fold)
        p_dr_all[te] = pf_dr
        p_mh_all[te] = pf_mh

    # Loophole comparison: DR-only thresholding vs HLTH-20142-B1 quality-aware refer_ungradable triage
    dr_thr = 0.08
    mh_thr = 0.16
    dr_only_ref = p_dr_all >= dr_thr
    b1_ref = (p_dr_all >= dr_thr) | (p_mh_all >= mh_thr)

    non_mh = y_mh == 0
    mh_mask = y_mh == 1
    return {
        "n_total": int(len(y_dr)),
        "n_dr": int(np.sum(y_dr)),
        "n_mh": int(np.sum(y_mh)),
        "dr_end_to_end": eval_binary(y_dr, p_dr_all),
        "dr_complete_case_non_mh_auroc": round(float(roc_auc_score(y_dr[non_mh], p_dr_all[non_mh])), 4),
        "media_haze_detector": eval_binary(y_mh, p_mh_all),
        "triage_comparison": {
            "dr_only_ignores_mh": {
                "dr_sensitivity": round(float(np.mean(dr_only_ref[y_dr == 1])), 4),
                "mh_referred_rate": round(float(np.mean(dr_only_ref[mh_mask])), 4),
                "non_mh_neg_specificity": round(float(np.mean(~dr_only_ref[(y_dr == 0) & non_mh])), 4),
            },
            "hlth20142_b1_quality_triage": {
                "dr_sensitivity": round(float(np.mean(b1_ref[y_dr == 1])), 4),
                "mh_referred_rate": round(float(np.mean(b1_ref[mh_mask])), 4),
                "non_mh_neg_specificity": round(float(np.mean(~b1_ref[(y_dr == 0) & non_mh])), 4),
            },
        },
    }


def run_cross_cohort_transfer(
    deep_id: np.ndarray,
    qual_id: np.ndarray,
    y_id: np.ndarray,
    deep_rf: np.ndarray,
    qual_rf: np.ndarray,
    y_rf: np.ndarray,
) -> dict[str, Any]:
    """Train strictly on Source Cohort; evaluate zero-shot + 20% bounded site-recalibration on Target."""
    out: dict[str, Any] = {}
    for name, d_tr, q_tr, y_tr, d_te, q_te, y_te in [
        ("IDRiD_to_RFMiD2", deep_id, qual_id, y_id, deep_rf, qual_rf, y_rf),
        ("RFMiD2_to_IDRiD", deep_rf, qual_rf, y_rf, deep_id, qual_id, y_id),
    ]:
        _, p_raw_te, p_cal_src = _fit_fusion_models(d_tr, q_tr, y_tr, d_te, q_te, seed=SEED)
        zero_shot = eval_binary(y_te, p_cal_src)

        # Bounded <=20% local site-recalibration across 5 stratified calibration splits
        sss = StratifiedShuffleSplit(n_splits=5, train_size=0.20, random_state=SEED)
        recal_eces: list[float] = []
        recal_briers: list[float] = []
        recal_aurocs: list[float] = []
        recal_sens: list[float] = []
        raw_holdout_eces: list[float] = []
        raw_holdout_briers: list[float] = []

        for cal_idx, eval_idx in sss.split(d_te, y_te):
            platt = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
            platt.fit(_logit(p_cal_src[cal_idx]), y_te[cal_idx])
            p_recal = platt.predict_proba(_logit(p_cal_src[eval_idx]))[:, 1]

            m_raw = eval_binary(y_te[eval_idx], p_cal_src[eval_idx])
            m_rec = eval_binary(y_te[eval_idx], p_recal)
            raw_holdout_eces.append(m_raw["ece_10bin"])
            raw_holdout_briers.append(m_raw["brier"])
            recal_eces.append(m_rec["ece_10bin"])
            recal_briers.append(m_rec["brier"])
            recal_aurocs.append(m_rec["auroc"])
            recal_sens.append(m_rec["sens_at_80spec"])

        out[name] = {
            "n_source": int(len(y_tr)),
            "n_target": int(len(y_te)),
            "zero_shot_full_target": zero_shot,
            "zero_shot_80pct_holdout_mean": {
                "ece_10bin": round(float(np.mean(raw_holdout_eces)), 4),
                "brier": round(float(np.mean(raw_holdout_briers)), 4),
            },
            "bounded_20pct_site_recalibrated_80pct_holdout": {
                "auroc_mean": round(float(np.mean(recal_aurocs)), 4),
                "ece_10bin_mean": round(float(np.mean(recal_eces)), 4),
                "ece_10bin_sd": round(float(np.std(recal_eces)), 4),
                "brier_mean": round(float(np.mean(recal_briers)), 4),
                "brier_sd": round(float(np.std(recal_briers)), 4),
                "sens_at_80spec_mean": round(float(np.mean(recal_sens)), 4),
            },
        }
    return out


def write_report(res: dict[str, Any]) -> None:
    id_cv = res["idrid_5fold_cv"]
    rf_cv = res["rfmid2_5fold_cv"]
    xfer = res["cross_cohort_transfer"]

    lines = [
        "# Real-Human Diabetic Retinopathy Cross-Cohort Solver (IDRiD + RFMiD 2.0)",
        "",
        "## 1. Datasets & Provenance",
        f"- **IDRiD Disease Grading**: `{res['datasets']['IDRiD']['n_images']}` real Indian fundus images "
        f"(Referable DR `>=2`: `{res['datasets']['IDRiD']['referable_dr']}`, STDR `>=3`: `{res['datasets']['IDRiD']['stdr']}`, "
        f"DME `>=1`: `{res['datasets']['IDRiD']['dme']}`; SHA-256 `{res['datasets']['IDRiD']['zip_sha256']}`).",
        f"- **RFMiD 2.0**: `{res['datasets']['RFMiD2_0']['n_images']}` real clinical fundus images "
        f"(DR: `{res['datasets']['RFMiD2_0']['dr']}`, Media Haze `MH`: `{res['datasets']['RFMiD2_0']['mh']}`; "
        f"SHA-256 `{res['datasets']['RFMiD2_0']['zip_sha256']}`).",
        "",
        "## 2. IDRiD 5-Fold Stratified CV (`n = 516`)",
        "",
        "| Task | Model | AUROC | Sens @ 80% Spec | Spec @ 90% Sens | 10-bin ECE | Brier |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task in ("referable_dr", "stdr", "dme"):
        for mkey, label in [
            ("quality_only", "Quality/Handcrafted Ridge"),
            ("deep_uncalibrated", "Deep Uncalibrated (ResNet18+MNv3)"),
            ("fusion_platt_calibrated", "**Deep+Quality Fusion + OOF Platt**"),
        ]:
            m = id_cv[task][mkey]
            lines.append(
                f"| `{task}` | {label} | {m['auroc']:.4f} | {m['sens_at_80spec']:.4f} | "
                f"{m['spec_at_90sens']:.4f} | {m['ece_10bin']:.4f} | {m['brier']:.4f} |"
            )

    t_dr = rf_cv["triage_comparison"]["dr_only_ignores_mh"]
    t_b1 = rf_cv["triage_comparison"]["hlth20142_b1_quality_triage"]
    lines.extend(
        [
            "",
            "## 3. RFMiD 2.0 5-Fold Stratified CV & Media-Haze Triage (`n = 860`, `HLTH-20142-B1`)",
            f"- **DR End-to-End**: AUROC `{rf_cv['dr_end_to_end']['auroc']:.4f}` (vs. complete-case non-MH AUROC `{rf_cv['dr_complete_case_non_mh_auroc']:.4f}`), ECE `{rf_cv['dr_end_to_end']['ece_10bin']:.4f}`, Brier `{rf_cv['dr_end_to_end']['brier']:.4f}`.",
            f"- **Media Haze (`MH`, `n = 41`) Detector**: AUROC `{rf_cv['media_haze_detector']['auroc']:.4f}`, ECE `{rf_cv['media_haze_detector']['ece_10bin']:.4f}`, Brier `{rf_cv['media_haze_detector']['brier']:.4f}`.",
            f"- **DR-only (ignores `MH`)**: DR sensitivity `{t_dr['dr_sensitivity']:.4f}`, **`MH` referred `{t_dr['mh_referred_rate']:.4f}`**, non-MH specificity `{t_dr['non_mh_neg_specificity']:.4f}`.",
            f"- **`HLTH-20142-B1` Quality-Aware Triage**: DR sensitivity **`{t_b1['dr_sensitivity']:.4f}`**, **`MH` referred `{t_b1['mh_referred_rate']:.4f}`**, non-MH specificity `{t_b1['non_mh_neg_specificity']:.4f}`.",
            "",
            "## 4. External Cross-Cohort Domain Transfer & Bounded 20% Site Recalibration",
            "",
            "| Direction | Zero-Shot AUROC | Zero-Shot ECE (80% holdout) | Recalibrated ECE (80% holdout) | Zero-Shot Brier | Recalibrated Brier |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for dname in ("IDRiD_to_RFMiD2", "RFMiD2_to_IDRiD"):
        xd = xfer[dname]
        zs = xd["zero_shot_full_target"]
        zs80 = xd["zero_shot_80pct_holdout_mean"]
        rc = xd["bounded_20pct_site_recalibrated_80pct_holdout"]
        lines.append(
            f"| `{dname}` | {zs['auroc']:.4f} | {zs80['ece_10bin']:.4f} | "
            f"**{rc['ece_10bin_mean']:.4f} ± {rc['ece_10bin_sd']:.4f}** | "
            f"{zs80['brier']:.4f} | **{rc['brier_mean']:.4f} ± {rc['brier_sd']:.4f}** |"
        )
    (BASE_DIR / "REPORT.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main() -> int:
    set_seeds(SEED)
    df_id, df_rf = load_metadata()
    df_all = pd.concat([df_id, df_rf], ignore_index=True)
    deep, qual = extract_or_load_features(df_all)

    n_id = len(df_id)
    deep_id, qual_id = deep[:n_id], qual[:n_id]
    deep_rf, qual_rf = deep[n_id:], qual[n_id:]

    id_cv = run_idrid_cv(deep_id, qual_id, df_id)
    rf_cv = run_rfmid_cv(deep_rf, qual_rf, df_rf)
    xfer = run_cross_cohort_transfer(
        deep_id,
        qual_id,
        df_id["referable_dr"].to_numpy(dtype=int),
        deep_rf,
        qual_rf,
        df_rf["referable_dr"].to_numpy(dtype=int),
    )

    id_zip_sha = hashlib.sha256((DATA_DIR / "IDRiD_Disease_Grading.zip").read_bytes()).hexdigest()
    rf_zip_sha = hashlib.sha256((DATA_DIR / "RFMiD2_0.zip").read_bytes()).hexdigest()

    results = {
        "seed": SEED,
        "datasets": {
            "IDRiD": {
                "n_images": int(len(df_id)),
                "referable_dr": int(df_id["referable_dr"].sum()),
                "stdr": int(df_id["stdr"].sum()),
                "dme": int(df_id["dme"].sum()),
                "zip_sha256": id_zip_sha,
            },
            "RFMiD2_0": {
                "n_images": int(len(df_rf)),
                "dr": int(df_rf["referable_dr"].sum()),
                "mh": int(df_rf["media_haze"].sum()),
                "zip_sha256": rf_zip_sha,
            },
        },
        "idrid_5fold_cv": id_cv,
        "rfmid2_5fold_cv": rf_cv,
        "cross_cohort_transfer": xfer,
    }

    (BASE_DIR / "results_summary.json").write_bytes(
        (json.dumps(results, indent=2) + "\n").encode("utf-8")
    )
    write_report(results)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
