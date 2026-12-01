"""
ShanghaiT2DM v2 Clinical Alerting & Zero-Shot T1D Validation Upgrade
- Physiological features: 4h IOB (gamma decay), 2h COB (gamma decay),
  3h rolling glycemic volatility, downward velocity/acceleration, nocturnal interactions.
- Grouped episode evaluation: contiguous episodes (>=2 consecutive 15-min readings),
  30-min refractory grouped FA/patient-day, exact lead time (min),
  and demeaned cross-correlation effective time gain vs. persistence.
- 5-fold patient-disjoint CV (GroupKFold by patient_id) with LightGBM quantile + CQR,
  calibrated binary risk classifier, and causal dual-speed refractory conformal event alerter.
- Sensitivity vs. FA/day Pareto frontier & <= 0.50 FA/day clinical target evaluation.
- Zero-shot external validation on Shanghai_T1DM (12 unseen T1D patients) + TIR/TBR safety.
"""

import glob
import hashlib
import json
import os
import re
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(r"c:\Users\kiran\myprojects\t2d-glycemic-solver")
DATA_ZIP = ROOT / "data" / "data.zip"
EXTRACTED_GLOB = str(ROOT / "data" / "extracted" / "*")

QUANTILES = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
WIS_ALPHAS = [0.05, 0.10, 0.20, 0.50]

BASAL_INSULIN_TOKENS = {
    "insulin glargine",
    "insulin glarigine",
    "insulin detemir",
    "insulin degludec",
    "gansulin 40r",
    "humulin 70/30",
    "insulin aspart 50/50",
    "insulin aspart 70/30",
    "novolin 30r",
    "novolin 50r",
}
ANY_INSULIN_TOKENS = BASAL_INSULIN_TOKENS | {
    "gansulin r",
    "humulin r",
    "insulin glulisine",
    "insulin aspart",
    "novolin r",
}
SULFONYLUREA_GLINIDE_TOKENS = {"gliclazide", "glimepiride", "gliquidone", "repaglinide"}
ALPHA_GLUCOSIDASE_TOKENS = {"acarbose", "voglibose"}
INCRETIN_SGLT2_TOKENS = {"canagliflozin", "dapagliflozin", "liraglutide", "sitagliptin"}

IU_PAT = r"(\d+(?:\.\d+)?)\s*(?:iu|u)\b"
GRAM_PAT = r"(\d+(?:\.\d+)?)\s*(?:g|ml)\b"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Exact Parkes (Consensus) Error Grid for Type 2 Diabetes (Parkes et al., 2000)
# ---------------------------------------------------------------------------
def _interp_bound(x: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    return np.interp(x, xs, ys)


def parkes_t2d_zones(ref: np.ndarray, pred: np.ndarray) -> np.ndarray:
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    zones = np.full(len(ref), "E", dtype="<U1")

    u_A = [(0, 50), (30, 50), (140, 170), (280, 380), (430, 550), (1000, 1280)]
    u_B = [(0, 60), (30, 60), (50, 80), (70, 110), (260, 550), (1000, 1950)]
    u_C = [(0, 80), (25, 80), (35, 90), (125, 550), (1000, 4800)]
    u_D = [(0, 200), (35, 200), (50, 550), (1000, 22500)]

    l_A = [(0, 0), (50, 0), (50, 30), (90, 80), (330, 230), (550, 450), (1000, 900)]
    l_B = [(0, 0), (90, 0), (110, 60), (260, 130), (550, 250), (1000, 450)]
    l_C = [(0, 0), (150, 0), (250, 40), (550, 160), (1000, 340)]
    l_D = [(0, 0), (250, 0), (550, 150), (1000, 400)]

    in_A = (pred <= _interp_bound(ref, u_A)) & (pred >= _interp_bound(ref, l_A))
    in_B = (pred <= _interp_bound(ref, u_B)) & (pred >= _interp_bound(ref, l_B))
    in_C = (pred <= _interp_bound(ref, u_C)) & (pred >= _interp_bound(ref, l_C))
    in_D = (pred <= _interp_bound(ref, u_D)) & (pred >= _interp_bound(ref, l_D))

    zones[in_D] = "D"
    zones[in_C] = "C"
    zones[in_B] = "B"
    zones[in_A] = "A"
    return zones


def compute_wis(y_true: np.ndarray, q_preds: dict[float, np.ndarray]) -> float:
    y = np.asarray(y_true, dtype=float)
    K = len(WIS_ALPHAS)
    total = 0.5 * np.abs(y - q_preds[0.50])
    for alpha in WIS_ALPHAS:
        ql = round(alpha / 2.0, 3)
        qu = round(1.0 - alpha / 2.0, 3)
        L = q_preds[ql]
        U = q_preds[qu]
        width = np.maximum(U - L, 0.0)
        under = (2.0 / alpha) * np.maximum(L - y, 0.0)
        over = (2.0 / alpha) * np.maximum(y - U, 0.0)
        total += (alpha / 2.0) * (width + under + over)
    return float(np.mean(total / (K + 0.5)))


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray, q_preds: dict[float, np.ndarray]) -> dict:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    wis = compute_wis(y_true, q_preds)
    cov90 = float(np.mean((y_true >= q_preds[0.05]) & (y_true <= q_preds[0.95])) * 100.0)
    zones = parkes_t2d_zones(y_true, y_pred)
    zone_a = float(np.mean(zones == "A") * 100.0)
    zone_b = float(np.mean(zones == "B") * 100.0)
    zone_ab = float(np.mean((zones == "A") | (zones == "B")) * 100.0)
    return {
        "n": int(len(y_true)),
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "wis": round(wis, 3),
        "cov90_pct": round(cov90, 2),
        "parkes_A_pct": round(zone_a, 2),
        "parkes_B_pct": round(zone_b, 2),
        "parkes_AB_pct": round(zone_ab, 2),
    }


def compute_tir_tbr_safety(cgm_vals: np.ndarray) -> dict:
    cgm = np.asarray(cgm_vals, dtype=float)
    n = len(cgm)
    if n == 0:
        return {}
    return {
        "n_readings": int(n),
        "mean_glucose_mgdl": round(float(np.mean(cgm)), 2),
        "sd_glucose_mgdl": round(float(np.std(cgm)), 2),
        "cv_pct": round(float(np.std(cgm) / np.mean(cgm) * 100.0), 2),
        "tbr_lt54_pct": round(float(np.mean(cgm < 54.0) * 100.0), 2),
        "tbr_lt70_pct": round(float(np.mean(cgm < 70.0) * 100.0), 2),
        "tir_70_180_pct": round(float(np.mean((cgm >= 70.0) & (cgm <= 180.0)) * 100.0), 2),
        "tar_gt180_pct": round(float(np.mean(cgm > 180.0) * 100.0), 2),
        "tar_gt250_pct": round(float(np.mean(cgm > 250.0) * 100.0), 2),
    }


# ---------------------------------------------------------------------------
# Physiological Kernels (IOB 4h, COB 2h)
# ---------------------------------------------------------------------------
def _to_ns(timestamps) -> np.ndarray:
    """Convert any datetime-like array/Series to int64 nanoseconds (pandas 3.x safe)."""
    return np.asarray(pd.to_datetime(timestamps), dtype="datetime64[ns]").astype("int64")


def _gamma_survival(dt_min: np.ndarray, tau: float, max_min: float) -> np.ndarray:
    """Truncated normalized gamma survival kernel (1 + dt/tau)*exp(-dt/tau)."""
    s0 = 1.0
    s_max = (1.0 + max_min / tau) * np.exp(-max_min / tau)
    s = (1.0 + dt_min / tau) * np.exp(-dt_min / tau)
    out = np.maximum(0.0, (s - s_max) / (s0 - s_max))
    out[(dt_min < 0.0) | (dt_min >= max_min)] = 0.0
    return out


def _gamma_activity(dt_min: np.ndarray, tau: float, max_min: float) -> np.ndarray:
    """Instantaneous insulin activity kernel (dt / tau^2) * exp(-dt/tau)."""
    out = (dt_min / (tau ** 2)) * np.exp(-dt_min / tau)
    out[(dt_min <= 0.0) | (dt_min >= max_min)] = 0.0
    return out


def _parse_sc_iu(val) -> float:
    if pd.isna(val):
        return 0.0
    matches = re.findall(IU_PAT, str(val), flags=re.IGNORECASE)
    return float(sum(float(m) for m in matches)) if matches else 0.0


def _parse_meal_grams(val) -> float:
    if pd.isna(val):
        return 0.0
    matches = re.findall(GRAM_PAT, str(val), flags=re.IGNORECASE)
    total = float(sum(float(m) for m in matches)) if matches else 100.0
    return min(total, 1500.0)


# ---------------------------------------------------------------------------
# Dataset Loader (works for both Shanghai_T2DM and Shanghai_T1DM)
# ---------------------------------------------------------------------------
def load_shanghai_cohort(cohort_name: str = "Shanghai_T2DM") -> tuple[pd.DataFrame, dict]:
    base_dirs = glob.glob(EXTRACTED_GLOB)
    if not base_dirs:
        raise FileNotFoundError(f"No extracted folder found matching {EXTRACTED_GLOB}")
    base = Path(base_dirs[0])

    if cohort_name == "Shanghai_T2DM":
        summary_path = base / "Shanghai_T2DM_Summary.xlsx"
        cgm_dir = base / "Shanghai_T2DM"
    elif cohort_name == "Shanghai_T1DM":
        summary_path = base / "Shanghai_T1DM_Summary.xlsx"
        cgm_dir = base / "Shanghai_T1DM"
    else:
        raise ValueError(f"Unknown cohort: {cohort_name}")

    summary = pd.read_excel(summary_path)
    summary["visit_id"] = summary["Patient Number"].astype(str).str.strip()
    summary["patient_id"] = summary["visit_id"].str.split("_").str[0]

    def num(col):
        if col not in summary.columns:
            return pd.Series(np.nan, index=summary.index)
        return pd.to_numeric(summary[col], errors="coerce")

    summary["hba1c_mmol_mol"] = num("HbA1c (mmol/mol)")
    summary["fasting_c_peptide"] = num("Fasting C-peptide (nmol/L)")
    summary["fasting_insulin_pmol"] = num("Fasting Insulin (pmol/L)")
    summary["fasting_glucose_mgdl"] = num("Fasting Plasma Glucose (mg/dl)")
    fpg_mmol = summary["fasting_glucose_mgdl"] / 18.0182
    fins_uiu = summary["fasting_insulin_pmol"] / 6.945
    summary["homa_ir"] = (fpg_mmol * fins_uiu) / 22.5
    summary["bmi"] = num("BMI (kg/m2)")
    summary["age"] = num("Age (years)")
    # Handle slight spacing difference in T1D vs T2D summary
    dur_col = [c for c in summary.columns if "Duration of" in str(c)][0]
    summary["duration_years"] = num(dur_col)
    egfr_col = [c for c in summary.columns if "Estimated Glomerular Filtration Rate" in str(c)][0]
    summary["egfr"] = num(egfr_col)

    def parse_meds(val):
        if pd.isna(val):
            return set()
        return {t.strip().lower() for t in str(val).split(",") if t.strip()}

    med_sets = summary["Hypoglycemic Agents"].apply(parse_meds)
    summary["summary_basal_insulin"] = med_sets.apply(lambda s: int(bool(s & BASAL_INSULIN_TOKENS)))
    summary["summary_any_insulin"] = med_sets.apply(lambda s: int(bool(s & ANY_INSULIN_TOKENS)))
    summary["on_su_glinide"] = med_sets.apply(lambda s: int(bool(s & SULFONYLUREA_GLINIDE_TOKENS)))
    summary["on_metformin"] = med_sets.apply(lambda s: int("metformin" in s))
    summary["on_agi"] = med_sets.apply(lambda s: int(bool(s & ALPHA_GLUCOSIDASE_TOKENS)))
    summary["on_incretin_sglt2"] = med_sets.apply(lambda s: int(bool(s & INCRETIN_SGLT2_TOKENS)))

    summary_map = summary.set_index("visit_id").to_dict(orient="index")

    cgm_files = sorted([f for f in os.listdir(cgm_dir) if not f.startswith("~$")])
    all_rows = []
    dt_counts = {}

    for fname in cgm_files:
        visit_id = Path(fname).stem
        patient_id = visit_id.split("_")[0]
        clin = summary_map.get(visit_id, {})

        df = pd.read_excel(cgm_dir / fname)
        dt_col = [c for c in df.columns if "Date" in str(c)][0]
        cgm_col = [c for c in df.columns if "CGM" in str(c)][0]

        df = df.copy()
        df["timestamp"] = pd.to_datetime(df[dt_col], errors="coerce")
        df["cgm"] = pd.to_numeric(df[cgm_col], errors="coerce")
        df = df.dropna(subset=["timestamp", "cgm"]).sort_values("timestamp").drop_duplicates("timestamp")
        df = df.reset_index(drop=True)

        diffs = df["timestamp"].diff().dt.total_seconds().dropna() / 60.0
        for d, c in diffs.value_counts().items():
            dt_counts[float(d)] = dt_counts.get(float(d), 0) + int(c)

        csii_basal_col = [c for c in df.columns if "CSII - basal" in str(c)]
        csii_bolus_col = [c for c in df.columns if "CSII - bolus" in str(c)]
        sc_ins_col = [c for c in df.columns if "Insulin dose - s.c." in str(c)]
        diet_col = [c for c in df.columns if "Dietary intake" in str(c)]
        oral_col = [c for c in df.columns if "Non-insulin" in str(c)]

        csii_basal = pd.to_numeric(df[csii_basal_col[0]], errors="coerce").fillna(0.0).values if csii_basal_col else np.zeros(len(df))
        csii_bolus = pd.to_numeric(df[csii_bolus_col[0]], errors="coerce").fillna(0.0).values if csii_bolus_col else np.zeros(len(df))
        sc_iu = df[sc_ins_col[0]].apply(_parse_sc_iu).values if sc_ins_col else np.zeros(len(df))
        has_sc_ins = df[sc_ins_col[0]].notna() if sc_ins_col else pd.Series(False, index=df.index)
        has_diet = df[diet_col[0]].notna() if diet_col else pd.Series(False, index=df.index)
        meal_grams = df[diet_col[0]].apply(_parse_meal_grams).values if diet_col else np.zeros(len(df))
        has_oral = df[oral_col[0]].notna() if oral_col else pd.Series(False, index=df.index)

        on_basal_insulin = int(clin.get("summary_basal_insulin", 0) == 1 or (csii_basal > 0).any())
        on_any_insulin = int(
            clin.get("summary_any_insulin", 0) == 1
            or (csii_basal > 0).any()
            or (csii_bolus > 0).any()
            or has_sc_ins.any()
        )

        # Causal rolling flags over past 2h (8 steps of 15 min)
        meal_recent = has_diet.rolling(8, min_periods=1).max().values.astype(float)
        ins_recent = (has_sc_ins | (csii_bolus > 0) | (csii_basal > 0)).rolling(8, min_periods=1).max().values.astype(float)
        oral_recent = has_oral.rolling(8, min_periods=1).max().values.astype(float)

        # Precompute exact causal IOB (4h) and COB (2h) at every timestamp
        ts_min = _to_ns(df["timestamp"]) / 6e10  # minutes since epoch
        bolus_plus_sc = sc_iu + csii_bolus
        total_ins_step = bolus_plus_sc + 0.25 * csii_basal
        meal_ev = has_diet.values.astype(float)

        n_df = len(df)
        iob_bolus_4h = np.zeros(n_df, dtype=float)
        iob_total_4h = np.zeros(n_df, dtype=float)
        ins_activity_4h = np.zeros(n_df, dtype=float)
        cob_events_2h = np.zeros(n_df, dtype=float)
        cob_grams_2h = np.zeros(n_df, dtype=float)

        for i in range(n_df):
            j_start = max(0, i - 24)  # at least 4h back on 15-min grid
            dt_win = ts_min[i] - ts_min[j_start : i + 1]
            w_iob = _gamma_survival(dt_win, tau=55.0, max_min=240.0)
            w_act = _gamma_activity(dt_win, tau=55.0, max_min=240.0)
            w_cob = _gamma_survival(dt_win, tau=30.0, max_min=120.0)

            iob_bolus_4h[i] = float(np.dot(bolus_plus_sc[j_start : i + 1], w_iob))
            iob_total_4h[i] = float(np.dot(total_ins_step[j_start : i + 1], w_iob))
            ins_activity_4h[i] = float(np.dot(total_ins_step[j_start : i + 1], w_act))
            cob_events_2h[i] = float(np.dot(meal_ev[j_start : i + 1], w_cob))
            cob_grams_2h[i] = float(np.dot(meal_grams[j_start : i + 1], w_cob))

        ts_to_idx = {ts: i for i, ts in enumerate(df["timestamp"])}
        ts_arr = df["timestamp"].values
        cgm_arr = df["cgm"].values

        lag_mins_3h = [15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]

        for i in range(n_df):
            t0 = pd.Timestamp(ts_arr[i])
            t_p30 = t0 + pd.Timedelta(minutes=30)
            t_p60 = t0 + pd.Timedelta(minutes=60)
            if t_p30 not in ts_to_idx or t_p60 not in ts_to_idx:
                continue

            lag_vals = {}
            missing_core = False
            for m in lag_mins_3h:
                tm = t0 - pd.Timedelta(minutes=m)
                if tm in ts_to_idx:
                    lag_vals[m] = float(cgm_arr[ts_to_idx[tm]])
                else:
                    if m <= 60:
                        missing_core = True
                        break
                    lag_vals[m] = np.nan
            if missing_core:
                continue

            g0 = float(cgm_arr[i])
            g_15, g_30, g_45, g_60 = lag_vals[15], lag_vals[30], lag_vals[45], lag_vals[60]
            g_90 = lag_vals[90] if not np.isnan(lag_vals[90]) else g_60
            g_120 = lag_vals[120] if not np.isnan(lag_vals[120]) else g_90

            past_2h = np.array([g0, g_15, g_30, g_45, g_60, g_90, g_120], dtype=float)
            past_3h = np.array([g0] + [lag_vals[m] for m in lag_mins_3h if not np.isnan(lag_vals[m])], dtype=float)

            mean_3h = float(np.mean(past_3h))
            std_3h = float(np.std(past_3h))
            cv_3h = std_3h / max(mean_3h, 1.0)
            min_3h = float(np.min(past_3h))
            max_3h = float(np.max(past_3h))
            range_3h = max_3h - min_3h
            iqr_3h = float(np.percentile(past_3h, 75) - np.percentile(past_3h, 25))

            dg_15 = g0 - g_15
            dg_30 = g0 - g_30
            dg_60 = g0 - g_60
            ddg_15 = (g0 - g_15) - (g_15 - g_30)
            ddg_30 = (g0 - g_30) - (g_30 - g_60)

            vel_down_15 = max(0.0, -dg_15 / 15.0)
            vel_down_30 = max(0.0, -dg_30 / 30.0)
            dist_from_70 = g0 - 70.0
            dist_from_180 = g0 - 180.0
            linear_extrap_30 = g0 + 2.0 * dg_15
            linear_extrap_60 = g0 + 4.0 * dg_15

            hour = t0.hour + t0.minute / 60.0
            is_nocturnal = 1.0 if (hour < 6.0 or hour >= 22.0) else 0.0

            row = {
                "patient_id": patient_id,
                "visit_id": visit_id,
                "timestamp": t0,
                "cgm_0": g0,
                "cgm_lag15": g_15,
                "cgm_lag30": g_30,
                "cgm_lag45": g_45,
                "cgm_lag60": g_60,
                "cgm_lag90": g_90,
                "cgm_lag120": g_120,
                "dg_15": dg_15,
                "dg_30": dg_30,
                "dg_60": dg_60,
                "ddg_15": ddg_15,
                "ddg_30": ddg_30,
                "vel_down_15": vel_down_15,
                "vel_down_30": vel_down_30,
                "dist_from_70": dist_from_70,
                "dist_from_180": dist_from_180,
                "linear_extrap_30": linear_extrap_30,
                "linear_extrap_60": linear_extrap_60,
                "mean_2h": float(np.mean(past_2h)),
                "std_2h": float(np.std(past_2h)),
                "min_2h": float(np.min(past_2h)),
                "max_2h": float(np.max(past_2h)),
                "mean_3h": mean_3h,
                "std_3h": std_3h,
                "cv_3h": cv_3h,
                "min_3h": min_3h,
                "max_3h": max_3h,
                "range_3h": range_3h,
                "iqr_3h": iqr_3h,
                "sin_hour": float(np.sin(2.0 * np.pi * hour / 24.0)),
                "cos_hour": float(np.cos(2.0 * np.pi * hour / 24.0)),
                "is_nocturnal": is_nocturnal,
                "iob_bolus_4h": iob_bolus_4h[i],
                "iob_total_4h": iob_total_4h[i],
                "ins_activity_4h": ins_activity_4h[i],
                "cob_events_2h": cob_events_2h[i],
                "cob_grams_2h": cob_grams_2h[i],
                "iob_minus_cob": iob_total_4h[i] - 0.02 * cob_grams_2h[i],
                "nocturnal_x_iob": is_nocturnal * iob_total_4h[i],
                "nocturnal_x_vel_down": is_nocturnal * vel_down_15,
                "nocturnal_x_dist70": is_nocturnal * dist_from_70,
                "meal_recent_2h": float(meal_recent[i]),
                "ins_recent_2h": float(ins_recent[i]),
                "oral_recent_2h": float(oral_recent[i]),
                "hba1c_mmol_mol": clin.get("hba1c_mmol_mol", np.nan),
                "fasting_c_peptide": clin.get("fasting_c_peptide", np.nan),
                "homa_ir": clin.get("homa_ir", np.nan),
                "bmi": clin.get("bmi", np.nan),
                "age": clin.get("age", np.nan),
                "duration_years": clin.get("duration_years", np.nan),
                "egfr": clin.get("egfr", np.nan),
                "on_basal_insulin": on_basal_insulin,
                "on_any_insulin": on_any_insulin,
                "on_su_glinide": int(clin.get("on_su_glinide", 0)),
                "on_metformin": int(clin.get("on_metformin", 0)),
                "on_agi": int(clin.get("on_agi", 0)),
                "on_incretin_sglt2": int(clin.get("on_incretin_sglt2", 0)),
                "y_30": float(cgm_arr[ts_to_idx[t_p30]]),
                "y_60": float(cgm_arr[ts_to_idx[t_p60]]),
            }
            all_rows.append(row)

    data = pd.DataFrame(all_rows).sort_values(["visit_id", "timestamp"]).reset_index(drop=True)
    meta = {
        "cohort": cohort_name,
        "data_zip_sha256": sha256_file(DATA_ZIP),
        "summary_xlsx_sha256": sha256_file(summary_path),
        "n_unique_patients": int(data["patient_id"].nunique()),
        "n_visits": int(data["visit_id"].nunique()),
        "n_total_samples": int(len(data)),
        "dt_minutes_counts": {str(k): v for k, v in sorted(dt_counts.items())},
        "n_patients_basal_insulin": int(data[data["on_basal_insulin"] == 1]["patient_id"].nunique()),
        "n_patients_non_insulin": int(data[data["on_any_insulin"] == 0]["patient_id"].nunique()),
        "n_samples_basal_insulin": int((data["on_basal_insulin"] == 1).sum()),
        "n_samples_non_insulin": int((data["on_any_insulin"] == 0).sum()),
        "tir_tbr_safety": compute_tir_tbr_safety(data["cgm_0"].values),
    }
    return data, meta


LINEAR_FEATURES = [
    "cgm_0", "cgm_lag15", "cgm_lag30", "cgm_lag45", "cgm_lag60",
    "dg_15", "dg_30", "dg_60", "ddg_15", "sin_hour", "cos_hour",
]

FULL_FEATURES_V2 = LINEAR_FEATURES + [
    "cgm_lag90", "cgm_lag120", "ddg_30",
    "vel_down_15", "vel_down_30", "dist_from_70", "dist_from_180",
    "linear_extrap_30", "linear_extrap_60",
    "mean_2h", "std_2h", "min_2h", "max_2h",
    "mean_3h", "std_3h", "cv_3h", "min_3h", "max_3h", "range_3h", "iqr_3h",
    "is_nocturnal", "iob_bolus_4h", "iob_total_4h", "ins_activity_4h",
    "cob_events_2h", "cob_grams_2h", "iob_minus_cob",
    "nocturnal_x_iob", "nocturnal_x_vel_down", "nocturnal_x_dist70",
    "meal_recent_2h", "ins_recent_2h", "oral_recent_2h",
    "hba1c_mmol_mol", "fasting_c_peptide", "homa_ir", "bmi", "age", "duration_years", "egfr",
    "on_basal_insulin", "on_any_insulin", "on_su_glinide", "on_metformin", "on_agi", "on_incretin_sglt2",
]


# ---------------------------------------------------------------------------
# Grouped Episode Evaluation & Demeaned Cross-Correlation Time Gain
# ---------------------------------------------------------------------------
def extract_contiguous_episodes(
    visit_ids: np.ndarray,
    timestamps: np.ndarray,
    y_future: np.ndarray,
    event_name: str,
    horizon_min: int,
    min_consec: int = 2,
) -> list[dict]:
    """
    Identify contiguous episodes (>= min_consec consecutive 15-min readings)
    in the target series y_future (i.e. glucose at t + horizon_min).
    Returns list of dicts with visit_id, onset_ts, end_ts (target timestamps).
    """
    episodes = []
    n = len(visit_ids)
    # Build target condition
    if event_name == "hypo70":
        cond = y_future < 70.0
    elif event_name == "hyper180":
        cond = y_future > 180.0
    elif event_name == "hyper250":
        cond = y_future > 250.0
    else:
        raise ValueError(event_name)

    ts_ns = _to_ns(timestamps)
    h_ns = int(horizon_min * 60 * 1e9)
    step_ns = int(15 * 60 * 1e9)

    i = 0
    while i < n:
        vid = visit_ids[i]
        # Find end of visit
        j = i
        while j < n and visit_ids[j] == vid:
            j += 1
        # Scan within visit [i, j)
        k = i
        while k < j:
            if not cond[k]:
                k += 1
                continue
            run_start = k
            run_end = k
            while (
                run_end + 1 < j
                and cond[run_end + 1]
                and (ts_ns[run_end + 1] - ts_ns[run_end]) == step_ns
            ):
                run_end += 1
            if (run_end - run_start + 1) >= min_consec:
                episodes.append(
                    {
                        "visit_id": vid,
                        "onset_target_ns": int(ts_ns[run_start] + h_ns),
                        "end_target_ns": int(ts_ns[run_end] + h_ns),
                    }
                )
            k = run_end + 1
        i = j
    return episodes


def apply_dual_speed_refractory_alerter(
    visit_ids: np.ndarray,
    timestamps: np.ndarray,
    scores_fast: np.ndarray,
    thr_fast: float,
    thr_slow: float | None = None,
    refractory_min: float = 30.0,
) -> np.ndarray:
    """
    Causal dual-speed refractory alerter:
    - Fast path: score_fast[t] >= thr_fast
    - Slow path (if thr_slow is set): 2-step causal EMA (0.6*s[t] + 0.4*s[t-1]) >= thr_slow
    - Refractory: after an alert fires at t, suppress alerts for refractory_min (e.g. 30 min:
      an alert at t suppresses t+15, next alert allowed at t+30).
    """
    n = len(scores_fast)
    alerts = np.zeros(n, dtype=int)
    ts_min = _to_ns(timestamps) / 6e10
    last_alert_min = -1e18
    last_vid = None
    prev_score = 0.0
    prev_ts = -1e18

    for i in range(n):
        vid = visit_ids[i]
        t = ts_min[i]
        if vid != last_vid:
            last_vid = vid
            last_alert_min = -1e18
            prev_score = scores_fast[i]
            prev_ts = t

        if (t - prev_ts) <= 20.0:
            slow_s = 0.6 * scores_fast[i] + 0.4 * prev_score
        else:
            slow_s = scores_fast[i]

        raw_trigger = scores_fast[i] >= thr_fast
        if thr_slow is not None:
            raw_trigger = raw_trigger or (slow_s >= thr_slow)

        if raw_trigger and (t - last_alert_min >= refractory_min - 1e-6):
            alerts[i] = 1
            last_alert_min = t

        prev_score = scores_fast[i]
        prev_ts = t

    return alerts


def evaluate_grouped_episodes(
    visit_ids: np.ndarray,
    timestamps: np.ndarray,
    y_future: np.ndarray,
    alerts: np.ndarray,
    event_name: str,
    horizon_min: int,
    mask: np.ndarray | None = None,
    min_consec: int = 2,
) -> dict:
    """
    Evaluate grouped episode sensitivity, 30-min refractory grouped FA/patient-day,
    and exact lead time (min) on the subset specified by mask (or all).
    """
    if mask is not None:
        visit_ids = visit_ids[mask]
        timestamps = timestamps[mask]
        y_future = y_future[mask]
        alerts = alerts[mask]

    episodes = extract_contiguous_episodes(
        visit_ids, timestamps, y_future, event_name, horizon_min, min_consec=min_consec
    )
    ts_ns = _to_ns(timestamps)
    h_ns = int(horizon_min * 60 * 1e9)
    total_days = len(y_future) * (15.0 / 1440.0)

    # Index episodes by visit_id
    ep_by_vid: dict[str, list[dict]] = {}
    for ep in episodes:
        ep_by_vid.setdefault(ep["visit_id"], []).append(ep)

    # Index alert timestamps by visit_id
    alert_idx = np.where(alerts == 1)[0]
    alerts_by_vid: dict[str, list[int]] = {}
    for idx in alert_idx:
        alerts_by_vid.setdefault(visit_ids[idx], []).append(int(ts_ns[idx]))

    detected = 0
    lead_times = []
    for vid, eps in ep_by_vid.items():
        v_alerts = alerts_by_vid.get(vid, [])
        for ep in eps:
            onset = ep["onset_target_ns"]
            # Alert at time t predicts [t, t + H], so t in [onset - H, onset] detects onset
            win_alerts = [a for a in v_alerts if (onset - h_ns) <= a <= onset]
            if win_alerts:
                detected += 1
                earliest = min(win_alerts)
                lead_times.append((onset - earliest) / 6e10)  # minutes

    # False alerts: refractory alerts not matching [onset - H, end] of any episode in that visit
    false_alerts = 0
    for vid, v_alerts in alerts_by_vid.items():
        eps = ep_by_vid.get(vid, [])
        for a in v_alerts:
            matched = any((ep["onset_target_ns"] - h_ns) <= a <= ep["end_target_ns"] for ep in eps)
            if not matched:
                false_alerts += 1

    n_eps = len(episodes)
    sens = (detected / n_eps * 100.0) if n_eps > 0 else float("nan")
    fa_day = (false_alerts / total_days) if total_days > 0 else float("nan")
    return {
        "n_episodes": int(n_eps),
        "detected_episodes": int(detected),
        "grouped_sensitivity_pct": round(float(sens), 2) if not np.isnan(sens) else None,
        "grouped_false_alerts": int(false_alerts),
        "grouped_fa_per_day": round(float(fa_day), 3) if not np.isnan(fa_day) else None,
        "mean_lead_time_min": round(float(np.mean(lead_times)), 2) if lead_times else None,
        "median_lead_time_min": round(float(np.median(lead_times)), 2) if lead_times else None,
        "patient_days": round(float(total_days), 2),
    }


def compute_effective_time_gain(
    visit_ids: np.ndarray,
    timestamps: np.ndarray,
    y_future: np.ndarray,
    y_pred: np.ndarray,
    horizon_min: int,
) -> dict:
    """
    Demeaned cross-correlation effective time gain (min):
    For forecast y_pred(t) targeting y_future(t) = g(t + H), compute pooled
    demeaned cross-correlation between y_pred(t) and g(t + H + delta) across
    delta in [-90, +45] min (step 15 min).
    If peak correlation occurs at delta*, the prediction is aligned with t + H + delta*,
    so effective time gain relative to current glucose g(t) is (H + delta*) minutes.
    (Persistence g(t) peaks at delta* = -H -> effective time gain = 0 min.)
    """
    # Reconstruct g_0(t) from y_future? No, we can shift y_future along 15-min grid per visit!
    ts_ns = _to_ns(timestamps)
    step_ns = int(15 * 60 * 1e9)
    lags_steps = list(range(-6, 4))  # -90 min to +45 min relative to t + H

    # Demean per visit
    df_tmp = pd.DataFrame(
        {"vid": visit_ids, "ts": ts_ns, "yf": y_future, "yp": y_pred}
    )
    df_tmp["yf_dm"] = df_tmp["yf"] - df_tmp.groupby("vid")["yf"].transform("mean")
    df_tmp["yp_dm"] = df_tmp["yp"] - df_tmp.groupby("vid")["yp"].transform("mean")

    # Map (vid, ts) -> yf_dm
    lookup = {(r.vid, r.ts): r.yf_dm for r in df_tmp.itertuples(index=False)}
    vids = df_tmp["vid"].values
    tss = df_tmp["ts"].values
    yp_dm = df_tmp["yp_dm"].values

    corrs = {}
    for k in lags_steps:
        shift_ns = k * step_ns
        xs, ys = [], []
        for i in range(len(df_tmp)):
            val = lookup.get((vids[i], int(tss[i] + shift_ns)))
            if val is not None:
                xs.append(yp_dm[i])
                ys.append(val)
        if len(xs) > 10:
            x_arr = np.asarray(xs)
            y_arr = np.asarray(ys)
            denom = np.sqrt(np.sum(x_arr ** 2) * np.sum(y_arr ** 2))
            corrs[k * 15] = float(np.sum(x_arr * y_arr) / denom) if denom > 0 else 0.0
        else:
            corrs[k * 15] = 0.0

    best_delta = max(corrs, key=corrs.get)
    # Parabolic sub-step refinement around best_delta
    if (best_delta - 15) in corrs and (best_delta + 15) in corrs:
        c_m = corrs[best_delta - 15]
        c_0 = corrs[best_delta]
        c_p = corrs[best_delta + 15]
        denom = 2.0 * (c_m - 2.0 * c_0 + c_p)
        if abs(denom) > 1e-12 and (c_m - 2.0 * c_0 + c_p) < 0:
            frac = np.clip((c_m - c_p) / denom, -0.5, 0.5)
            refined_delta = best_delta + frac * 15.0
        else:
            refined_delta = float(best_delta)
    else:
        refined_delta = float(best_delta)

    eff_gain = float(horizon_min + refined_delta)
    return {
        "effective_time_gain_min": round(eff_gain, 2),
        "peak_lag_vs_target_min": round(float(refined_delta), 2),
        "peak_xcorr": round(float(corrs[best_delta]), 4),
    }


# ---------------------------------------------------------------------------
# Causal Dual-Speed Conformal Score & Inner Calibration Pareto Sweep
# ---------------------------------------------------------------------------
def compute_conformal_dual_score(
    probs_cal: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
    event_name: str,
) -> np.ndarray:
    """
    Combine calibrated classifier probability with CQR quantile margin into
    a unified causal risk score in [0, 1].
    """
    if event_name == "hypo70":
        # Margin below 70 mg/dL using lower CQR quantile (q=0.10 or 0.25)
        q_margin = 1.0 / (1.0 + np.exp((q_low - 70.0) / 10.0))
        return 0.70 * probs_cal + 0.30 * q_margin
    elif event_name == "hyper180":
        q_margin = 1.0 / (1.0 + np.exp((180.0 - q_high) / 15.0))
        return 0.70 * probs_cal + 0.30 * q_margin
    else:
        q_margin = 1.0 / (1.0 + np.exp((250.0 - q_high) / 15.0))
        return 0.70 * probs_cal + 0.30 * q_margin


def sweep_thresholds_for_fa_targets(
    visit_ids: np.ndarray,
    timestamps: np.ndarray,
    y_future: np.ndarray,
    scores: np.ndarray,
    event_name: str,
    horizon_min: int,
    fa_targets: list[float],
) -> dict[float, float]:
    """
    On calibration fold, sweep thresholds to find the lowest threshold (highest sensitivity)
    satisfying grouped FA/day <= target for each target in fa_targets.
    """
    cand_thrs = np.unique(np.quantile(scores, np.linspace(0.50, 0.999, 60)))
    cand_thrs = np.sort(cand_thrs)[::-1]  # high to low (low FA to high FA)

    records = []
    for thr in cand_thrs:
        alerts = apply_dual_speed_refractory_alerter(
            visit_ids, timestamps, scores, thr_fast=float(thr), thr_slow=float(thr) * 0.95, refractory_min=30.0
        )
        res = evaluate_grouped_episodes(visit_ids, timestamps, y_future, alerts, event_name, horizon_min)
        records.append((float(thr), res["grouped_fa_per_day"] or 0.0, res["grouped_sensitivity_pct"] or 0.0))

    selected = {}
    for tgt in fa_targets:
        valid = [r for r in records if r[1] <= tgt]
        if valid:
            # Pick the one with highest sensitivity (lowest threshold)
            best = max(valid, key=lambda r: (r[2], -r[0]))
            selected[tgt] = best[0]
        else:
            selected[tgt] = float(cand_thrs[0])
    return selected


# ---------------------------------------------------------------------------
# 5-Fold Patient-Disjoint CV + Zero-Shot T1D External Validation
# ---------------------------------------------------------------------------
FA_PARETO_TARGETS = [0.10, 0.25, 0.50, 1.00, 1.50, 2.00]


def run_v2_pipeline(data_t2d: pd.DataFrame, data_t1d: pd.DataFrame) -> dict:
    groups = data_t2d["patient_id"].values
    gkf = GroupKFold(n_splits=5)

    n_t2d = len(data_t2d)
    n_t1d = len(data_t1d)

    t2d_results = {}
    t1d_results = {}

    for horizon in [30, 60]:
        y_col = f"y_{horizon}"
        y_all = data_t2d[y_col].values
        y_t1d = data_t1d[y_col].values

        oof_reg = {
            "persist": {"point": np.zeros(n_t2d), "q": {q: np.zeros(n_t2d) for q in QUANTILES}},
            "ridge": {"point": np.zeros(n_t2d), "q": {q: np.zeros(n_t2d) for q in QUANTILES}},
            "lgbm_cqr": {"point": np.zeros(n_t2d), "q": {q: np.zeros(n_t2d) for q in QUANTILES}},
        }
        oof_scores = {"hypo70": np.zeros(n_t2d), "hyper180": np.zeros(n_t2d), "hyper250": np.zeros(n_t2d)}
        oof_probs_cal = {"hypo70": np.zeros(n_t2d), "hyper180": np.zeros(n_t2d), "hyper250": np.zeros(n_t2d)}
        fold_fa_thrs = {
            e: {tgt: [] for tgt in FA_PARETO_TARGETS} for e in ["hypo70", "hyper180", "hyper250"]
        }

        # Zero-shot T1D ensemble accumulators (averaged across the 5 T2D fold models)
        t1d_q_acc = {q: np.zeros(n_t1d) for q in QUANTILES}
        t1d_score_acc = {"hypo70": np.zeros(n_t1d), "hyper180": np.zeros(n_t1d), "hyper250": np.zeros(n_t1d)}
        t1d_prob_acc = {"hypo70": np.zeros(n_t1d), "hyper180": np.zeros(n_t1d), "hyper250": np.zeros(n_t1d)}

        for fold, (tr_idx, te_idx) in enumerate(gkf.split(data_t2d, y_all, groups=groups)):
            assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))
            inner_gkf = GroupKFold(n_splits=5)
            fit_rel, cal_rel = next(inner_gkf.split(data_t2d.iloc[tr_idx], y_all[tr_idx], groups=groups[tr_idx]))
            fit_idx = tr_idx[fit_rel]
            cal_idx = tr_idx[cal_rel]
            assert set(groups[fit_idx]).isdisjoint(set(groups[cal_idx]))

            y_tr, y_fit, y_cal = y_all[tr_idx], y_all[fit_idx], y_all[cal_idx]

            # Persistence
            p_tr = data_t2d["cgm_0"].values[tr_idx]
            p_te = data_t2d["cgm_0"].values[te_idx]
            res_p = y_tr - p_tr
            oof_reg["persist"]["point"][te_idx] = p_te
            for q in QUANTILES:
                oof_reg["persist"]["q"][q][te_idx] = p_te + np.quantile(res_p, q)

            # Ridge
            ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
            ridge.fit(data_t2d[LINEAR_FEATURES].values[fit_idx], y_fit)
            r_cal = ridge.predict(data_t2d[LINEAR_FEATURES].values[cal_idx])
            r_te = ridge.predict(data_t2d[LINEAR_FEATURES].values[te_idx])
            res_r = y_cal - r_cal
            oof_reg["ridge"]["point"][te_idx] = r_te
            for q in QUANTILES:
                oof_reg["ridge"]["q"][q][te_idx] = r_te + np.quantile(res_r, q)

            # LightGBM Quantile + CQR
            imputer = SimpleImputer(strategy="median")
            X_fit = imputer.fit_transform(data_t2d[FULL_FEATURES_V2].values[fit_idx])
            X_cal = imputer.transform(data_t2d[FULL_FEATURES_V2].values[cal_idx])
            X_te = imputer.transform(data_t2d[FULL_FEATURES_V2].values[te_idx])
            X_t1d = imputer.transform(data_t1d[FULL_FEATURES_V2].values)

            cal_q, te_q, t1d_q = {}, {}, {}
            for q in QUANTILES:
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=180,
                    learning_rate=0.06,
                    num_leaves=31,
                    min_child_samples=40,
                    max_bin=127,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42 + fold,
                    n_jobs=4,
                    verbose=-1,
                )
                model.fit(X_fit, y_fit)
                cal_q[q] = model.predict(X_cal)
                te_q[q] = model.predict(X_te)
                t1d_q[q] = model.predict(X_t1d)

            oof_reg["lgbm_cqr"]["point"][te_idx] = te_q[0.50]
            oof_reg["lgbm_cqr"]["q"][0.50][te_idx] = te_q[0.50]
            t1d_q_acc[0.50] += t1d_q[0.50] / 5.0

            cal_cqr_q = {0.50: cal_q[0.50]}
            te_cqr_q = {0.50: te_q[0.50]}
            t1d_cqr_q = {0.50: t1d_q[0.50]}

            for alpha in WIS_ALPHAS:
                ql = round(alpha / 2.0, 3)
                qu = round(1.0 - alpha / 2.0, 3)
                scores = np.maximum(cal_q[ql] - y_cal, y_cal - cal_q[qu])
                n_cal = len(y_cal)
                q_level = min(1.0, np.ceil((1.0 - alpha) * (n_cal + 1)) / n_cal)
                adj = float(np.quantile(scores, q_level))

                cal_cqr_q[ql] = cal_q[ql] - adj
                cal_cqr_q[qu] = cal_q[qu] + adj
                te_cqr_q[ql] = te_q[ql] - adj
                te_cqr_q[qu] = te_q[qu] + adj
                t1d_cqr_q[ql] = t1d_q[ql] - adj
                t1d_cqr_q[qu] = t1d_q[qu] + adj

                oof_reg["lgbm_cqr"]["q"][ql][te_idx] = te_cqr_q[ql]
                oof_reg["lgbm_cqr"]["q"][qu][te_idx] = te_cqr_q[qu]
                t1d_q_acc[ql] += t1d_cqr_q[ql] / 5.0
                t1d_q_acc[qu] += t1d_cqr_q[qu] / 5.0

            # Event Classifiers + Isotonic Calibration + Dual-Speed Conformal Score
            event_specs = [
                ("hypo70", (y_fit < 70.0).astype(int), (y_cal < 70.0).astype(int)),
                ("hyper180", (y_fit > 180.0).astype(int), (y_cal > 180.0).astype(int)),
                ("hyper250", (y_fit > 250.0).astype(int), (y_cal > 250.0).astype(int)),
            ]
            for ename, y_ev_fit, y_ev_cal in event_specs:
                clf = lgb.LGBMClassifier(
                    n_estimators=180,
                    learning_rate=0.06,
                    num_leaves=31,
                    min_child_samples=40,
                    max_bin=127,
                    class_weight="balanced",
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=100 + fold,
                    n_jobs=4,
                    verbose=-1,
                )
                clf.fit(X_fit, y_ev_fit)
                raw_cal = clf.predict_proba(X_cal)[:, 1]
                raw_te = clf.predict_proba(X_te)[:, 1]
                raw_t1d = clf.predict_proba(X_t1d)[:, 1]

                iso = IsotonicRegression(out_of_bounds="clip")
                iso.fit(raw_cal, y_ev_cal)
                p_cal = iso.transform(raw_cal)
                p_te = iso.transform(raw_te)
                p_t1d = iso.transform(raw_t1d)

                s_cal = compute_conformal_dual_score(p_cal, cal_cqr_q[0.10], cal_cqr_q[0.90], ename)
                s_te = compute_conformal_dual_score(p_te, te_cqr_q[0.10], te_cqr_q[0.90], ename)
                s_t1d = compute_conformal_dual_score(p_t1d, t1d_cqr_q[0.10], t1d_cqr_q[0.90], ename)

                oof_probs_cal[ename][te_idx] = p_te
                oof_scores[ename][te_idx] = s_te
                t1d_prob_acc[ename] += p_t1d / 5.0
                t1d_score_acc[ename] += s_t1d / 5.0

                # Sweep inner calibration fold for FA/day Pareto targets (margin 0.90 to guard OOF)
                cal_thrs = sweep_thresholds_for_fa_targets(
                    data_t2d["visit_id"].values[cal_idx],
                    data_t2d["timestamp"].values[cal_idx],
                    y_cal,
                    s_cal,
                    ename,
                    horizon,
                    [t * 0.92 for t in FA_PARETO_TARGETS],
                )
                for tgt in FA_PARETO_TARGETS:
                    fold_fa_thrs[ename][tgt].append(cal_thrs[tgt * 0.92])

            print(f"  [h={horizon}m] fold {fold} done", flush=True)

        # ---- T2D Regression + Effective Time Gain ----
        subgroups_t2d = {
            "all": np.ones(n_t2d, dtype=bool),
            "basal_insulin": data_t2d["on_basal_insulin"].values == 1,
            "non_insulin": data_t2d["on_any_insulin"].values == 0,
        }
        h_t2d = {"models": {}, "effective_time_gain": {}, "events_grouped": {}}
        for mname in ["persist", "ridge", "lgbm_cqr"]:
            h_t2d["models"][mname] = {}
            for sname, mask in subgroups_t2d.items():
                q_sub = {q: oof_reg[mname]["q"][q][mask] for q in QUANTILES}
                h_t2d["models"][mname][sname] = evaluate_regression(
                    y_all[mask], oof_reg[mname]["point"][mask], q_sub
                )
            h_t2d["effective_time_gain"][mname] = compute_effective_time_gain(
                data_t2d["visit_id"].values,
                data_t2d["timestamp"].values,
                y_all,
                oof_reg[mname]["point"],
                horizon,
            )

        # ---- T2D Grouped Episode Evaluation & Pareto Frontier ----
        vids_t2d = data_t2d["visit_id"].values
        ts_t2d = data_t2d["timestamp"].values

        for ename in ["hypo70", "hyper180", "hyper250"]:
            y_bin = (y_all < 70.0) if ename == "hypo70" else ((y_all > 180.0) if ename == "hyper180" else (y_all > 250.0))
            auroc = float(roc_auc_score(y_bin.astype(int), oof_scores[ename]))

            # Pareto frontier across inner-calibrated thresholds
            pareto = []
            at_050 = {}
            for tgt in FA_PARETO_TARGETS:
                med_thr = float(np.median(fold_fa_thrs[ename][tgt]))
                alerts = apply_dual_speed_refractory_alerter(
                    vids_t2d, ts_t2d, oof_scores[ename], thr_fast=med_thr, thr_slow=med_thr * 0.95, refractory_min=30.0
                )
                ep_all = evaluate_grouped_episodes(vids_t2d, ts_t2d, y_all, alerts, ename, horizon)
                ep_all["cal_fa_target"] = tgt
                ep_all["threshold"] = round(med_thr, 4)
                pareto.append(ep_all)
                if tgt == 0.50:
                    for sname, mask in subgroups_t2d.items():
                        at_050[sname] = evaluate_grouped_episodes(
                            vids_t2d, ts_t2d, y_all, alerts, ename, horizon, mask=mask
                        )
                        at_050[sname]["threshold"] = round(med_thr, 4)

            # Persistence grouped baseline
            if ename == "hypo70":
                p_scores = (oof_reg["persist"]["point"] < 70.0).astype(float)
            elif ename == "hyper180":
                p_scores = (oof_reg["persist"]["point"] > 180.0).astype(float)
            else:
                p_scores = (oof_reg["persist"]["point"] > 250.0).astype(float)
            p_alerts = apply_dual_speed_refractory_alerter(
                vids_t2d, ts_t2d, p_scores, thr_fast=0.5, thr_slow=None, refractory_min=30.0
            )
            persist_ep = evaluate_grouped_episodes(vids_t2d, ts_t2d, y_all, p_alerts, ename, horizon)

            h_t2d["events_grouped"][ename] = {
                "auroc_score": round(auroc, 4),
                "pareto_frontier": pareto,
                "at_050_fa_target": at_050,
                "persist_grouped_all": persist_ep,
            }

        t2d_results[f"horizon_{horizon}min"] = h_t2d

        # ---- Zero-Shot External Validation on Shanghai_T1DM ----
        vids_t1d = data_t1d["visit_id"].values
        ts_t1d = data_t1d["timestamp"].values
        p_t1d_persist = data_t1d["cgm_0"].values

        h_t1d = {
            "models": {
                "persist": evaluate_regression(y_t1d, p_t1d_persist, {q: p_t1d_persist for q in QUANTILES}),
                "lgbm_cqr_zeroshot": evaluate_regression(y_t1d, t1d_q_acc[0.50], t1d_q_acc),
            },
            "effective_time_gain": {
                "persist": compute_effective_time_gain(vids_t1d, ts_t1d, y_t1d, p_t1d_persist, horizon),
                "lgbm_cqr_zeroshot": compute_effective_time_gain(vids_t1d, ts_t1d, y_t1d, t1d_q_acc[0.50], horizon),
            },
            "events_grouped_zeroshot": {},
        }

        for ename in ["hypo70", "hyper180", "hyper250"]:
            y_bin_t1d = (y_t1d < 70.0) if ename == "hypo70" else ((y_t1d > 180.0) if ename == "hyper180" else (y_t1d > 250.0))
            auroc_t1d = float(roc_auc_score(y_bin_t1d.astype(int), t1d_score_acc[ename]))
            med_thr_050 = float(np.median(fold_fa_thrs[ename][0.50]))
            alerts_t1d = apply_dual_speed_refractory_alerter(
                vids_t1d, ts_t1d, t1d_score_acc[ename], thr_fast=med_thr_050, thr_slow=med_thr_050 * 0.95, refractory_min=30.0
            )
            ep_t1d = evaluate_grouped_episodes(vids_t1d, ts_t1d, y_t1d, alerts_t1d, ename, horizon)
            ep_t1d["threshold_from_t2d_050"] = round(med_thr_050, 4)

            if ename == "hypo70":
                p_scores_t1d = (p_t1d_persist < 70.0).astype(float)
            elif ename == "hyper180":
                p_scores_t1d = (p_t1d_persist > 180.0).astype(float)
            else:
                p_scores_t1d = (p_t1d_persist > 250.0).astype(float)
            p_alerts_t1d = apply_dual_speed_refractory_alerter(
                vids_t1d, ts_t1d, p_scores_t1d, thr_fast=0.5, thr_slow=None, refractory_min=30.0
            )
            persist_t1d = evaluate_grouped_episodes(vids_t1d, ts_t1d, y_t1d, p_alerts_t1d, ename, horizon)

            h_t1d["events_grouped_zeroshot"][ename] = {
                "auroc_score": round(auroc_t1d, 4),
                "lgbm_dual_speed_at_t2d_050_thr": ep_t1d,
                "persist_grouped": persist_t1d,
            }

        t1d_results[f"horizon_{horizon}min"] = h_t1d

    return {"t2d_cv": t2d_results, "t1d_zeroshot": t1d_results}


def main():
    t0 = time.time()
    print("Loading Shanghai_T2DM and Shanghai_T1DM cohorts...")
    data_t2d, meta_t2d = load_shanghai_cohort("Shanghai_T2DM")
    data_t1d, meta_t1d = load_shanghai_cohort("Shanghai_T1DM")
    print(
        f"T2D: {meta_t2d['n_unique_patients']} patients, {meta_t2d['n_visits']} visits, {meta_t2d['n_total_samples']} samples"
    )
    print(
        f"T1D: {meta_t1d['n_unique_patients']} patients, {meta_t1d['n_visits']} visits, {meta_t1d['n_total_samples']} samples"
    )

    print("Running 5-fold patient-disjoint CV on T2D + Zero-Shot T1D Validation...")
    results = run_v2_pipeline(data_t2d, data_t1d)
    elapsed = round(time.time() - t0, 2)

    out_summary = {
        "dataset_t2d": "ShanghaiT2DM (Figshare 20444397)",
        "dataset_t1d": "ShanghaiT1DM (Figshare 20444397, Zero-Shot External Validation)",
        "meta_t2d": meta_t2d,
        "meta_t1d": meta_t1d,
        "cv_protocol": "5-fold GroupKFold by patient_id (strictly patient-disjoint, inner patient-disjoint CQR & isotonic calibration)",
        "features_v2_count": len(FULL_FEATURES_V2),
        "elapsed_seconds": elapsed,
        "t2d_cv_results": results["t2d_cv"],
        "t1d_zeroshot_results": results["t1d_zeroshot"],
    }

    with open(ROOT / "results_summary_v2.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    repro = {
        "figshare_article_id": 20444397,
        "figshare_download_url": "https://ndownloader.figshare.com/files/38259264",
        "data_zip_sha256": meta_t2d["data_zip_sha256"],
        "t2d_summary_xlsx_sha256": meta_t2d["summary_xlsx_sha256"],
        "t1d_summary_xlsx_sha256": meta_t1d["summary_xlsx_sha256"],
        "python_executable": r"c:\Users\kiran\myprojects\unsolved-science\.venv\Scripts\python.exe",
        "scripts": ["solve_t2d.py", "solve_t2d_v2.py"],
        "random_seeds": {"lgbm_quantile": "42 + fold", "lgbm_event": "100 + fold"},
    }
    with open(ROOT / "repro.json", "w", encoding="utf-8") as f:
        json.dump(repro, f, indent=2)

    print(f"Done in {elapsed}s. Saved results_summary_v2.json and updated repro.json.")


if __name__ == "__main__":
    main()
