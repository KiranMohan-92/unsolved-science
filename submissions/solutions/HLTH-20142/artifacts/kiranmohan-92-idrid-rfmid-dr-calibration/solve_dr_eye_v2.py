#!/usr/bin/env python3
"""Real-Human Diabetic Retinopathy & Media-Haze Cross-Cohort Solver v2 (GPU Fine-Tuned).

Upgrades v1 with GPU fine-tuned ResNet18 models on NVIDIA Quadro T2000 (4 GB VRAM):
  1. Ben-Graham local-contrast-normalized 384x384 ResNet18 for DR / STDR / DME
     (IDRiD 5-fold CV, RFMiD 2.0 5-fold CV, and IDRiD <-> RFMiD 2.0 cross-cohort transfer).
  2. Raw un-normalized 256x256 ResNet18 + 16 interpretable quality biomarkers for
     Media-Haze (MH) selective abstention triage (HLTH-20142-B1, targeting >= 80% MH recall).
  3. Out-of-fold Temperature Scaling calibration + bounded 20% site recalibration.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torchvision import models

SEED = 42
BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_PATH = DATA_DIR / "v2_preproc_cache.npz"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "ece_10bin": compute_ece_10bin(y, p),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "sens_at_80spec": sens_at_spec(y, p, 0.80),
        "spec_at_90sens": spec_at_sens(y, p, 0.90),
    }


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def fit_temperature_scaling(
    logits: np.ndarray, y_true: np.ndarray, fit_bias: bool = False
) -> tuple[float, float]:
    """Fit temperature T (>0) and optional bias b by minimizing binary NLL."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    def _nll(params: np.ndarray) -> float:
        log_t = float(params[0])
        t = math.exp(np.clip(log_t, -3.0, 3.0))
        b = float(params[1]) if fit_bias else 0.0
        scaled = np.clip(z / t + b, -30.0, 30.0)
        loss = np.logaddexp(0.0, scaled) - y * scaled
        return float(np.mean(loss)) + 1e-4 * (log_t ** 2)

    init = np.array([0.0, 0.0]) if fit_bias else np.array([0.0])
    res = minimize(_nll, init, method="BFGS")
    t_opt = math.exp(float(np.clip(res.x[0], -3.0, 3.0)))
    b_opt = float(res.x[1]) if fit_bias else 0.0
    return t_opt, b_opt


def apply_temperature(logits: np.ndarray, temp: float, bias: float = 0.0) -> np.ndarray:
    return sigmoid_np(np.asarray(logits, dtype=np.float64) / temp + bias)


def _make_circular_mask(size: int, radius_frac: float = 0.94) -> np.ndarray:
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    r2 = (radius_frac * size / 2.0) ** 2
    return (((yy - c) ** 2 + (xx - c) ** 2) <= r2)[:, :, None]


_CIRC_MASK_384 = _make_circular_mask(384, 0.94)


def preprocess_fundus_image(img_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop dark border and return (bg_384 uint8, raw_256 uint8, 16 quality biomarkers)."""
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

    # 1. Raw un-normalized 256x256 for Media-Haze
    pil_256 = rgb.resize((256, 256), Image.Resampling.BILINEAR)
    raw_256 = np.asarray(pil_256, dtype=np.uint8)

    # 2. Ben-Graham local-average subtraction at 384x384 for DR / STDR / DME
    pil_384 = rgb.resize((384, 384), Image.Resampling.BILINEAR)
    arr_384 = np.asarray(pil_384, dtype=np.float32)
    blur_384 = np.asarray(
        pil_384.filter(ImageFilter.GaussianBlur(radius=12)), dtype=np.float32
    )
    bg_384 = np.clip(4.0 * arr_384 - 4.0 * blur_384 + 128.0, 0.0, 255.0)
    bg_384 = np.where(_CIRC_MASK_384, bg_384, 128.0).astype(np.uint8)

    # 3. 16 interpretable quality/lesion biomarkers at 224x224
    small = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    s_arr = np.asarray(small, dtype=np.float32) / 255.0
    r_ch, g_ch, b_ch = s_arr[:, :, 0], s_arr[:, :, 1], s_arr[:, :, 2]
    lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
    fov = lum > 0.04
    if np.sum(fov) < 100:
        fov = np.ones_like(lum, dtype=bool)

    lap = (
        -4.0 * g_ch[1:-1, 1:-1]
        + g_ch[:-2, 1:-1]
        + g_ch[2:, 1:-1]
        + g_ch[1:-1, :-2]
        + g_ch[1:-1, 2:]
    )
    lap_fov = lap[fov[1:-1, 1:-1]]
    lap_var = float(np.var(lap_fov)) if len(lap_fov) else 0.0

    dark_ch = np.minimum(np.minimum(r_ch, g_ch), b_ch)[fov]
    haze_mean = float(np.mean(dark_ch))
    haze_p90 = float(np.quantile(dark_ch, 0.90))

    g_fov = g_ch[fov]
    r_fov = r_ch[fov]
    b_fov = b_ch[fov]
    g_std = float(np.std(g_fov))
    g_iqr = float(np.quantile(g_fov, 0.75) - np.quantile(g_fov, 0.25))

    h, w = lum.shape
    q_means = [
        float(np.mean(lum[: h // 2, : w // 2])),
        float(np.mean(lum[: h // 2, w // 2 :])),
        float(np.mean(lum[h // 2 :, : w // 2])),
        float(np.mean(lum[h // 2 :, w // 2 :])),
    ]
    illum_unif = float(np.std(q_means))

    hist, _ = np.histogram(g_fov, bins=32, range=(0.0, 1.0))
    prob = hist[hist > 0] / float(np.sum(hist))
    entropy = float(-np.sum(prob * np.log2(prob)))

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
    return bg_384, raw_256, q_feats


def load_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load IDRiD (516) and RFMiD 2.0 (857) unified metadata tables."""
    iddir = DATA_DIR / "IDRiD_Disease_Grading" / "B. Disease Grading"
    id_rows: list[dict[str, Any]] = []
    for csv_rel, img_rel, split_name in [
        (
            "2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
            "1. Original Images/a. Training Set",
            "train",
        ),
        (
            "2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv",
            "1. Original Images/b. Testing Set",
            "test",
        ),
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


def prepare_or_load_cache(
    df_all: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load or build cached Ben-Graham 384x384, raw 256x256, and 16 quality biomarkers."""
    if CACHE_PATH.exists():
        npz = np.load(CACHE_PATH)
        if len(npz["bg384"]) == len(df_all):
            return npz["bg384"], npz["raw256"], npz["qual"]

    n = len(df_all)
    bg_arr = np.empty((n, 384, 384, 3), dtype=np.uint8)
    raw_arr = np.empty((n, 256, 256, 3), dtype=np.uint8)
    qual_arr = np.empty((n, 16), dtype=np.float32)

    for idx, p_str in enumerate(df_all["image_path"]):
        bg_384, raw_256, q_vec = preprocess_fundus_image(pathlib.Path(p_str))
        bg_arr[idx] = bg_384
        raw_arr[idx] = raw_256
        qual_arr[idx] = q_vec

    np.savez(CACHE_PATH, bg384=bg_arr, raw256=raw_arr, qual=qual_arr)
    return bg_arr, raw_arr, qual_arr


class ResNet18DR(nn.Module):
    """ResNet18 backbone with dropout + linear classification head(s)."""

    def __init__(self, num_outputs: int = 1, dropout: float = 0.3) -> None:
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.head(feat)


class ResNet18HazeFusion(nn.Module):
    """ResNet18 on raw un-normalized 256x256 fused with 16 standardized quality biomarkers."""

    def __init__(self, qual_dim: int = 16, dropout: float = 0.3) -> None:
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.img_proj = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 64),
            nn.ReLU(inplace=True),
        )
        self.qual_proj = nn.Sequential(
            nn.Linear(qual_dim, 32),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 + 32, 1),
        )

    def forward(self, x_img: torch.Tensor, x_qual: torch.Tensor) -> torch.Tensor:
        f_img = self.img_proj(self.backbone(x_img))
        f_qual = self.qual_proj(x_qual)
        return self.classifier(torch.cat([f_img, f_qual], dim=1)).squeeze(1)


def _to_gpu_batch(
    imgs_uint8: np.ndarray,
    device: torch.device,
    normalize_imagenet: bool,
    augment: bool,
    brightness_jitter: bool,
) -> torch.Tensor:
    """Convert (B, H, W, 3) uint8 numpy batch to GPU float32 tensor with optional GPU augmentation."""
    x = torch.from_numpy(imgs_uint8).to(device=device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).contiguous().float() / 255.0

    if augment:
        if torch.rand(1, device=device).item() < 0.5:
            x = torch.flip(x, dims=[3])
        if torch.rand(1, device=device).item() < 0.5:
            x = torch.flip(x, dims=[2])
        k_rot = int(torch.randint(0, 4, (1,), device=device).item())
        if k_rot > 0:
            x = torch.rot90(x, k=k_rot, dims=[2, 3])
        if brightness_jitter:
            scale = 0.92 + 0.16 * torch.rand((x.size(0), 1, 1, 1), device=device)
            x = torch.clamp(x * scale, 0.0, 1.0)

    if normalize_imagenet:
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x


def train_dr_resnet18(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 16,
    pos_weight: float | None = None,
    lr_backbone: float = 2e-4,
    lr_head: float = 6e-4,
    seed: int = SEED,
) -> ResNet18DR:
    """Fine-tune ResNet18 on Ben-Graham 384x384 images."""
    set_seeds(seed)
    num_outputs = 1 if y_tr.ndim == 1 else y_tr.shape[1]
    model = ResNet18DR(num_outputs=num_outputs, dropout=0.3).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": lr_backbone},
            {"params": model.head.parameters(), "lr": lr_head},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )

    pw_tensor = None
    if pos_weight is not None:
        pw_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)

    rng = np.random.default_rng(seed)
    n = len(x_tr)

    y_mat = y_tr[:, None] if y_tr.ndim == 1 else y_tr
    for _ in range(epochs):
        model.train(True)
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = _to_gpu_batch(
                x_tr[idx],
                device=device,
                normalize_imagenet=True,
                augment=True,
                brightness_jitter=True,
            )
            yb = torch.from_numpy(y_mat[idx].astype(np.float32)).to(
                device=device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

    model.train(False)
    return model


@torch.no_grad()
def predict_dr_logits(
    model: ResNet18DR,
    x_imgs: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    tta: bool = True,
) -> np.ndarray:
    """Predict logits with optional 2x horizontal-flip TTA in .train(False) mode."""
    model.train(False)
    out_chunks: list[np.ndarray] = []
    for start in range(0, len(x_imgs), batch_size):
        xb = _to_gpu_batch(
            x_imgs[start : start + batch_size],
            device=device,
            normalize_imagenet=True,
            augment=False,
            brightness_jitter=False,
        )
        logits = model(xb)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(xb, dims=[3])))
        out_chunks.append(logits.float().cpu().numpy())
    res = np.vstack(out_chunks)
    return res[:, 0] if res.shape[1] == 1 else res


def train_mh_resnet18_fusion(
    x_raw_tr: np.ndarray,
    x_qual_tr: np.ndarray,
    y_tr: np.ndarray,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 16,
    pos_weight: float = 8.0,
    seed: int = SEED,
) -> tuple[ResNet18HazeFusion, StandardScaler]:
    """Fine-tune ResNet18 on raw un-normalized 256x256 + 16 standardized quality biomarkers."""
    set_seeds(seed)
    scaler_q = StandardScaler()
    zq_tr = scaler_q.fit_transform(x_qual_tr).astype(np.float32)

    model = ResNet18HazeFusion(qual_dim=x_qual_tr.shape[1], dropout=0.3).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 2e-4},
            {"params": model.img_proj.parameters(), "lr": 6e-4},
            {"params": model.qual_proj.parameters(), "lr": 6e-4},
            {"params": model.classifier.parameters(), "lr": 6e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )

    rng = np.random.default_rng(seed)
    n = len(x_raw_tr)

    for _ in range(epochs):
        model.train(True)
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb_img = _to_gpu_batch(
                x_raw_tr[idx],
                device=device,
                normalize_imagenet=False,
                augment=True,
                brightness_jitter=False,
            )
            xb_q = torch.from_numpy(zq_tr[idx]).to(device=device, non_blocking=True)
            yb = torch.from_numpy(y_tr[idx].astype(np.float32)).to(
                device=device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_img, xb_q)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

    model.train(False)
    return model, scaler_q


@torch.no_grad()
def predict_mh_logits(
    model: ResNet18HazeFusion,
    scaler_q: StandardScaler,
    x_raw: np.ndarray,
    x_qual: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    tta: bool = True,
) -> np.ndarray:
    model.train(False)
    zq = scaler_q.transform(x_qual).astype(np.float32)
    out_chunks: list[np.ndarray] = []
    for start in range(0, len(x_raw), batch_size):
        xb_img = _to_gpu_batch(
            x_raw[start : start + batch_size],
            device=device,
            normalize_imagenet=False,
            augment=False,
            brightness_jitter=False,
        )
        xb_q = torch.from_numpy(zq[start : start + batch_size]).to(
            device=device, non_blocking=True
        )
        logits = model(xb_img, xb_q)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(xb_img, dims=[3]), xb_q))
        out_chunks.append(logits.float().cpu().numpy())
    return np.concatenate(out_chunks, axis=0)


def run_idrid_cv(
    bg384_id: np.ndarray,
    qual_id: np.ndarray,
    df_id: pd.DataFrame,
    device: torch.device,
) -> tuple[dict[str, Any], list[ResNet18DR], np.ndarray, float]:
    """5-fold stratified CV on IDRiD (n=516) with multi-task Ben-Graham 384x384 ResNet18."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y_mat = np.column_stack(
        [
            df_id["referable_dr"].to_numpy(dtype=int),
            df_id["stdr"].to_numpy(dtype=int),
            df_id["dme"].to_numpy(dtype=int),
        ]
    )
    strat_key = df_id["referable_dr"].to_numpy(dtype=int)

    n = len(df_id)
    oof_logits = np.zeros((n, 3), dtype=np.float64)
    oof_qual = np.zeros((n, 3), dtype=np.float64)
    fold_ids = np.zeros(n, dtype=int)
    fold_models: list[ResNet18DR] = []

    for fold, (tr, te) in enumerate(skf.split(bg384_id, strat_key)):
        fold_ids[te] = fold
        # 1. Quality-only Ridge baseline
        sc_q = StandardScaler()
        zq_tr = sc_q.fit_transform(qual_id[tr])
        zq_te = sc_q.transform(qual_id[te])
        for t_idx in range(3):
            lr_q = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED + fold)
            lr_q.fit(zq_tr, y_mat[tr, t_idx])
            oof_qual[te, t_idx] = lr_q.predict_proba(zq_te)[:, 1]

        # 2. GPU Fine-Tuned Multi-Task ResNet18 (Ben-Graham 384x384)
        model = train_dr_resnet18(
            bg384_id[tr],
            y_mat[tr],
            device=device,
            epochs=6,
            batch_size=16,
            pos_weight=None,
            lr_backbone=3e-4,
            lr_head=1e-3,
            seed=SEED + fold,
        )
        oof_logits[te] = predict_dr_logits(model, bg384_id[te], device=device, tta=True)
        fold_models.append(model)
        print(f"[IDRiD CV] fold {fold + 1}/5 complete", flush=True)

    # Out-of-fold Temperature Scaling per task (fit T on the other 4 folds' OOF logits)
    oof_probs_cal = np.zeros((n, 3), dtype=np.float64)
    temps_per_task: dict[str, list[float]] = {
        "referable_dr": [],
        "stdr": [],
        "dme": [],
    }
    task_names = ("referable_dr", "stdr", "dme")
    for t_idx, t_name in enumerate(task_names):
        for fold in range(5):
            other = fold_ids != fold
            cur = fold_ids == fold
            t_opt, b_opt = fit_temperature_scaling(
                oof_logits[other, t_idx], y_mat[other, t_idx], fit_bias=False
            )
            temps_per_task[t_name].append(round(t_opt, 4))
            oof_probs_cal[cur, t_idx] = apply_temperature(
                oof_logits[cur, t_idx], t_opt, b_opt
            )

    # Global source temperature for referable_dr transfer
    t_id_src, _ = fit_temperature_scaling(oof_logits[:, 0], y_mat[:, 0], fit_bias=False)

    out: dict[str, Any] = {}
    for t_idx, t_name in enumerate(task_names):
        y = y_mat[:, t_idx]
        p_raw = sigmoid_np(oof_logits[:, t_idx])
        p_cal = oof_probs_cal[:, t_idx]
        out[t_name] = {
            "n_total": int(n),
            "n_pos": int(np.sum(y)),
            "quality_only": compute_metrics(y, oof_qual[:, t_idx]),
            "resnet18_bg384_uncalibrated": compute_metrics(y, p_raw),
            "resnet18_bg384_temp_scaled": compute_metrics(y, p_cal),
            "mean_temperature": round(float(np.mean(temps_per_task[t_name])), 4),
        }
    return out, fold_models, oof_logits[:, 0], t_id_src


def run_rfmid_cv(
    bg384_rf: np.ndarray,
    raw256_rf: np.ndarray,
    qual_rf: np.ndarray,
    df_rf: pd.DataFrame,
    device: torch.device,
) -> tuple[dict[str, Any], list[ResNet18DR], np.ndarray, float]:
    """5-fold stratified CV on RFMiD 2.0 (n=857) for DR and Media-Haze triage."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y_dr = df_rf["referable_dr"].to_numpy(dtype=int)
    y_mh = df_rf["media_haze"].to_numpy(dtype=int)
    joint = y_dr * 2 + y_mh

    n = len(df_rf)
    oof_dr_logits = np.zeros(n, dtype=np.float64)
    oof_mh_logits = np.zeros(n, dtype=np.float64)
    fold_ids = np.zeros(n, dtype=int)
    dr_models: list[ResNet18DR] = []

    for fold, (tr, te) in enumerate(skf.split(bg384_rf, joint)):
        fold_ids[te] = fold
        # 1. DR model: Ben-Graham 384x384 ResNet18
        m_dr = train_dr_resnet18(
            bg384_rf[tr],
            y_dr[tr],
            device=device,
            epochs=6,
            batch_size=16,
            pos_weight=4.0,
            lr_backbone=3e-4,
            lr_head=1e-3,
            seed=SEED + fold,
        )
        oof_dr_logits[te] = predict_dr_logits(m_dr, bg384_rf[te], device=device, tta=True)
        dr_models.append(m_dr)

        # 2. MH model: Raw un-normalized 256x256 ResNet18 + 16 quality biomarkers
        m_mh, sc_q = train_mh_resnet18_fusion(
            raw256_rf[tr],
            qual_rf[tr],
            y_mh[tr],
            device=device,
            epochs=10,
            batch_size=16,
            pos_weight=8.0,
            seed=SEED + 100 + fold,
        )
        oof_mh_logits[te] = predict_mh_logits(
            m_mh, sc_q, raw256_rf[te], qual_rf[te], device=device, tta=True
        )
        print(f"[RFMiD2 CV] fold {fold + 1}/5 complete", flush=True)

    # Out-of-fold Temperature Scaling + leak-free threshold selection for HLTH-20142-B1 triage
    p_dr_cal = np.zeros(n, dtype=np.float64)
    p_mh_cal = np.zeros(n, dtype=np.float64)
    dr_ref_mask = np.zeros(n, dtype=bool)
    mh_ref_mask = np.zeros(n, dtype=bool)

    for fold in range(5):
        other = fold_ids != fold
        cur = fold_ids == fold

        t_dr, b_dr = fit_temperature_scaling(oof_dr_logits[other], y_dr[other], fit_bias=False)
        p_dr_other = apply_temperature(oof_dr_logits[other], t_dr, b_dr)
        p_dr_cal[cur] = apply_temperature(oof_dr_logits[cur], t_dr, b_dr)
        # Select DR threshold targeting 95% sensitivity on other folds
        dr_thr_fold = float(np.quantile(p_dr_other[y_dr[other] == 1], 0.05))
        dr_ref_mask[cur] = p_dr_cal[cur] >= dr_thr_fold

        t_mh, b_mh = fit_temperature_scaling(oof_mh_logits[other], y_mh[other], fit_bias=False)
        p_mh_other = apply_temperature(oof_mh_logits[other], t_mh, b_mh)
        p_mh_cal[cur] = apply_temperature(oof_mh_logits[cur], t_mh, b_mh)
        # Select MH threshold targeting 88% MH recall on other folds (>= 80% held-out target)
        mh_thr_fold = float(np.quantile(p_mh_other[y_mh[other] == 1], 0.12))
        mh_ref_mask[cur] = p_mh_cal[cur] >= mh_thr_fold

    b1_ref_mask = dr_ref_mask | mh_ref_mask
    non_mh = y_mh == 0
    mh_mask = y_mh == 1
    t_rf_src, _ = fit_temperature_scaling(oof_dr_logits, y_dr, fit_bias=False)

    res = {
        "n_total": int(n),
        "n_dr": int(np.sum(y_dr)),
        "n_mh": int(np.sum(y_mh)),
        "dr_end_to_end": compute_metrics(y_dr, p_dr_cal),
        "dr_complete_case_non_mh_auroc": round(
            float(roc_auc_score(y_dr[non_mh], p_dr_cal[non_mh])), 4
        ),
        "media_haze_detector": compute_metrics(y_mh, p_mh_cal),
        "triage_comparison": {
            "dr_only_ignores_mh": {
                "dr_sensitivity": round(float(np.mean(dr_ref_mask[y_dr == 1])), 4),
                "mh_referred_rate": round(float(np.mean(dr_ref_mask[mh_mask])), 4),
                "non_mh_neg_specificity": round(
                    float(np.mean(~dr_ref_mask[(y_dr == 0) & non_mh])), 4
                ),
            },
            "hlth20142_b1_quality_triage": {
                "dr_sensitivity": round(float(np.mean(b1_ref_mask[y_dr == 1])), 4),
                "mh_referred_rate": round(float(np.mean(b1_ref_mask[mh_mask])), 4),
                "non_mh_neg_specificity": round(
                    float(np.mean(~b1_ref_mask[(y_dr == 0) & non_mh])), 4
                ),
            },
        },
    }
    return res, dr_models, oof_dr_logits, t_rf_src


@torch.no_grad()
def ensemble_predict_logits(
    models_list: list[ResNet18DR],
    x_bg384: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Average referable-DR logits across the 5 fold models on target cohort."""
    preds = [
        p[:, 0] if p.ndim == 2 else p
        for p in (predict_dr_logits(m, x_bg384, device=device, tta=True) for m in models_list)
    ]
    return np.mean(np.vstack(preds), axis=0)


def run_cross_cohort_transfer(
    id_models: list[ResNet18DR],
    t_id_src: float,
    bg384_id: np.ndarray,
    y_id: np.ndarray,
    rf_models: list[ResNet18DR],
    t_rf_src: float,
    bg384_rf: np.ndarray,
    y_rf: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate 5-fold source ResNet18 ensemble zero-shot + 20% site recalibration on target."""
    out: dict[str, Any] = {}
    for name, src_models, t_src, n_src, x_tgt, y_tgt in [
        ("IDRiD_to_RFMiD2", id_models, t_id_src, len(y_id), bg384_rf, y_rf),
        ("RFMiD2_to_IDRiD", rf_models, t_rf_src, len(y_rf), bg384_id, y_id),
    ]:
        tgt_logits = ensemble_predict_logits(src_models, x_tgt, device=device)
        p_zs = apply_temperature(tgt_logits, t_src, 0.0)
        zero_shot = compute_metrics(y_tgt, p_zs)

        sss = StratifiedShuffleSplit(n_splits=5, train_size=0.20, random_state=SEED)
        raw_holdout_eces: list[float] = []
        raw_holdout_briers: list[float] = []
        ts_only_eces: list[float] = []
        ts_only_briers: list[float] = []
        ts_shift_eces: list[float] = []
        ts_shift_briers: list[float] = []
        ts_shift_aurocs: list[float] = []
        ts_shift_sens: list[float] = []

        for cal_idx, eval_idx in sss.split(x_tgt, y_tgt):
            m_raw = compute_metrics(y_tgt[eval_idx], p_zs[eval_idx])
            raw_holdout_eces.append(m_raw["ece_10bin"])
            raw_holdout_briers.append(m_raw["brier"])

            # Pure Temperature Scaling (z / T)
            t_only, _ = fit_temperature_scaling(
                tgt_logits[cal_idx], y_tgt[cal_idx], fit_bias=False
            )
            p_ts_only = apply_temperature(tgt_logits[eval_idx], t_only, 0.0)
            m_ts_only = compute_metrics(y_tgt[eval_idx], p_ts_only)
            ts_only_eces.append(m_ts_only["ece_10bin"])
            ts_only_briers.append(m_ts_only["brier"])

            # Temperature + Prior-Shift Scaling (z / T + b)
            t_sh, b_sh = fit_temperature_scaling(
                tgt_logits[cal_idx], y_tgt[cal_idx], fit_bias=True
            )
            p_ts_shift = apply_temperature(tgt_logits[eval_idx], t_sh, b_sh)
            m_ts_shift = compute_metrics(y_tgt[eval_idx], p_ts_shift)
            ts_shift_eces.append(m_ts_shift["ece_10bin"])
            ts_shift_briers.append(m_ts_shift["brier"])
            ts_shift_aurocs.append(m_ts_shift["auroc"])
            ts_shift_sens.append(m_ts_shift["sens_at_80spec"])

        out[name] = {
            "n_source": int(n_src),
            "n_target": int(len(y_tgt)),
            "zero_shot_full_target": zero_shot,
            "zero_shot_80pct_holdout_mean": {
                "ece_10bin": round(float(np.mean(raw_holdout_eces)), 4),
                "brier": round(float(np.mean(raw_holdout_briers)), 4),
            },
            "bounded_20pct_temp_only_80pct_holdout": {
                "ece_10bin_mean": round(float(np.mean(ts_only_eces)), 4),
                "ece_10bin_sd": round(float(np.std(ts_only_eces)), 4),
                "brier_mean": round(float(np.mean(ts_only_briers)), 4),
                "brier_sd": round(float(np.std(ts_only_briers)), 4),
            },
            "bounded_20pct_site_recalibrated_80pct_holdout": {
                "auroc_mean": round(float(np.mean(ts_shift_aurocs)), 4),
                "ece_10bin_mean": round(float(np.mean(ts_shift_eces)), 4),
                "ece_10bin_sd": round(float(np.std(ts_shift_eces)), 4),
                "brier_mean": round(float(np.mean(ts_shift_briers)), 4),
                "brier_sd": round(float(np.std(ts_shift_briers)), 4),
                "sens_at_80spec_mean": round(float(np.mean(ts_shift_sens)), 4),
            },
        }
    return out


def write_report_v2(res: dict[str, Any]) -> None:
    id_cv = res["idrid_5fold_cv"]
    rf_cv = res["rfmid2_5fold_cv"]
    xfer = res["cross_cohort_transfer"]

    lines = [
        "# Real-Human Diabetic Retinopathy & Media-Haze Solver v2 (GPU Fine-Tuned ResNet18)",
        "",
        f"- **Compute Device**: `{res['device']}`",
        "- **DR/STDR/DME Backbone**: GPU fine-tuned `ResNet18` on Ben-Graham `384x384` + OOF Temperature Scaling.",
        "- **Media-Haze (`MH`) Triage Backbone**: GPU fine-tuned `ResNet18` on raw un-normalized `256x256` + 16 quality biomarkers.",
        "",
        "## 1. Datasets & Provenance",
        f"- **IDRiD Disease Grading**: `{res['datasets']['IDRiD']['n_images']}` real fundus images "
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
            ("resnet18_bg384_uncalibrated", "Fine-Tuned ResNet18 (BG-384, Uncal)"),
            ("resnet18_bg384_temp_scaled", "**Fine-Tuned ResNet18 (BG-384) + Temp Scaling**"),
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
            f"## 3. RFMiD 2.0 5-Fold Stratified CV & Media-Haze Triage (`n = {rf_cv['n_total']}`, `HLTH-20142-B1`)",
            f"- **DR End-to-End**: AUROC `{rf_cv['dr_end_to_end']['auroc']:.4f}` (vs. complete-case non-MH AUROC `{rf_cv['dr_complete_case_non_mh_auroc']:.4f}`), ECE `{rf_cv['dr_end_to_end']['ece_10bin']:.4f}`, Brier `{rf_cv['dr_end_to_end']['brier']:.4f}`.",
            f"- **Media Haze (`MH`, `n = {rf_cv['n_mh']}`) Detector**: AUROC `{rf_cv['media_haze_detector']['auroc']:.4f}`, ECE `{rf_cv['media_haze_detector']['ece_10bin']:.4f}`, Brier `{rf_cv['media_haze_detector']['brier']:.4f}`.",
            f"- **DR-only (ignores `MH`)**: DR sensitivity `{t_dr['dr_sensitivity']:.4f}`, **`MH` referred `{t_dr['mh_referred_rate']:.4f}`**, non-MH specificity `{t_dr['non_mh_neg_specificity']:.4f}`.",
            f"- **`HLTH-20142-B1` Quality-Aware Triage**: DR sensitivity **`{t_b1['dr_sensitivity']:.4f}`**, **`MH` referred `{t_b1['mh_referred_rate']:.4f}`**, non-MH specificity `{t_b1['non_mh_neg_specificity']:.4f}`.",
            "",
            "## 4. External Cross-Cohort Domain Transfer & Bounded 20% Site Recalibration",
            "",
            "| Direction | Zero-Shot AUROC | Zero-Shot ECE (80% holdout) | Temp+Shift Recal ECE (80% holdout) | Zero-Shot Brier | Temp+Shift Recal Brier |",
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
            f"**{rc['ece_10bin_mean']:.4f} +/- {rc['ece_10bin_sd']:.4f}** | "
            f"{zs80['brier']:.4f} | **{rc['brier_mean']:.4f} +/- {rc['brier_sd']:.4f}** |"
        )

    out_path = BASE_DIR / "REPORT_V2.md"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    set_seeds(SEED)
    device = get_device()
    print(f"Running solve_dr_eye_v2.py on device: {device}")

    df_id, df_rf = load_metadata()
    df_all = pd.concat([df_id, df_rf], ignore_index=True)
    bg384, raw256, qual = prepare_or_load_cache(df_all)

    n_id = len(df_id)
    bg384_id, qual_id = bg384[:n_id], qual[:n_id]
    bg384_rf, raw256_rf, qual_rf = bg384[n_id:], raw256[n_id:], qual[n_id:]

    id_cv, id_models, _, t_id_src = run_idrid_cv(bg384_id, qual_id, df_id, device=device)
    rf_cv, rf_models, _, t_rf_src = run_rfmid_cv(
        bg384_rf, raw256_rf, qual_rf, df_rf, device=device
    )
    xfer = run_cross_cohort_transfer(
        id_models=id_models,
        t_id_src=t_id_src,
        bg384_id=bg384_id,
        y_id=df_id["referable_dr"].to_numpy(dtype=int),
        rf_models=rf_models,
        t_rf_src=t_rf_src,
        bg384_rf=bg384_rf,
        y_rf=df_rf["referable_dr"].to_numpy(dtype=int),
        device=device,
    )

    id_zip_sha = hashlib.sha256(
        (DATA_DIR / "IDRiD_Disease_Grading.zip").read_bytes()
    ).hexdigest()
    rf_zip_sha = hashlib.sha256((DATA_DIR / "RFMiD2_0.zip").read_bytes()).hexdigest()

    dev_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    )
    results = {
        "version": "v2",
        "seed": SEED,
        "device": dev_name,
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

    out_json = BASE_DIR / "results_summary_v2.json"
    with out_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(results, indent=2) + "\n")

    write_report_v2(results)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
