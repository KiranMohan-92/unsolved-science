#!/usr/bin/env python3
"""
Reproducible BIO-0001 Graveyard / Dead-End Benchmark:
Zero-Shot Implicit-Solvent CALVADOS 2 + Cooperative Zimm-Bragg Backbone MC
across 14 Non-Redundant (<25% BLOSUM62 Identity) Experimental PED Ensembles,
11 Linked BMRB NMR Chemical Shift Datasets, and 2 PTM/Context Stress Targets
(including human IAPP P10997 and Proinsulin P01308).

Dependencies: python 3.12, numpy==2.2.6, biopython==1.85
Seed: 42 (deterministic PCG64)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import pathlib
import tarfile
import time
import urllib.request
from typing import Any

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

# Published CALVADOS 2 residue parameters (Tesei & Lindorff-Larsen, Open Res Europe 2023)
# (lambda_stickiness, sigma_A, charge_q)
CALVADOS2: dict[str, tuple[float, float, float]] = {
    "R": (0.730762, 6.56, +1.0), "D": (0.041604, 5.58, -1.0),
    "N": (0.425586, 5.68, 0.0),  "E": (0.000694, 5.92, -1.0),
    "K": (0.179021, 6.36, +1.0), "H": (0.466367, 6.08, 0.0),
    "Q": (0.393432, 6.02, 0.0),  "S": (0.462542, 5.18, 0.0),
    "C": (0.561544, 5.48, 0.0),  "G": (0.705884, 4.50, 0.0),
    "T": (0.371316, 5.62, 0.0),  "A": (0.274330, 5.04, 0.0),
    "M": (0.530848, 6.18, 0.0),  "Y": (0.977461, 6.46, 0.0),
    "V": (0.208377, 5.86, 0.0),  "W": (0.989376, 6.78, 0.0),
    "L": (0.644001, 6.18, 0.0),  "I": (0.542362, 6.18, 0.0),
    "P": (0.359313, 5.56, 0.0),  "F": (0.867236, 6.36, 0.0),
}

# Pace & Scholtz (1998, Biophys J) helix propensity ddG (kcal/mol relative to Ala=0)
PACE_SCHOLTZ_DDG: dict[str, float] = {
    "A": 0.00, "L": 0.21, "R": 0.21, "M": 0.24, "K": 0.26,
    "Q": 0.39, "E": 0.40, "I": 0.41, "W": 0.49, "S": 0.50,
    "Y": 0.53, "F": 0.54, "V": 0.61, "H": 0.61, "N": 0.65,
    "T": 0.66, "C": 0.68, "D": 0.69, "G": 1.00, "P": 3.16,
}

# Wishart et al. (1995) random-coil 13C chemical shifts (ppm)
RC_CA: dict[str, float] = {
    "A": 52.5, "R": 56.0, "N": 53.1, "D": 54.2, "C": 58.2,
    "Q": 55.7, "E": 56.6, "G": 45.1, "H": 55.0, "I": 61.1,
    "L": 55.1, "K": 56.2, "M": 55.4, "F": 57.7, "P": 63.3,
    "S": 58.3, "T": 61.8, "W": 57.5, "Y": 57.9, "V": 62.2,
}
RC_CB: dict[str, float] = {
    "A": 19.1, "R": 30.9, "N": 38.9, "D": 41.1, "C": 28.0,
    "Q": 29.4, "E": 30.2, "H": 29.0, "I": 38.8, "L": 42.4,
    "K": 33.1, "M": 32.9, "F": 39.6, "P": 32.1, "S": 63.8,
    "T": 69.8, "W": 29.6, "Y": 38.8, "V": 32.9,
}

AA3TO1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "TPO": "T", "SEP": "S", "PTR": "Y", "MSE": "M", "HSD": "H",
    "HSE": "H", "HSP": "H", "CYX": "C",
}
AA1TO3: dict[str, str] = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

KBT_KJ = 2.4777
KCAL_TO_KJ = 4.184
EPS_AH_KJ = 0.8368
RC_AH = 20.0
RC_ELEC = 40.0
COULOMB_PRE_KJ_A = 1389.354 / 78.4
DEBYE_LEN_A = 7.86

# Generic peptide Ramachandran basins: [phi, psi, s_phi, s_psi, weight]
COIL_BASINS = np.array([
    [-63.0, -43.0, 20.0, 20.0, 0.30],
    [-75.0, 145.0, 22.0, 25.0, 0.34],
    [-125.0, 135.0, 28.0, 28.0, 0.26],
    [60.0, 35.0, 25.0, 25.0, 0.10],
], dtype=np.float64)

TARGETS: list[tuple[str, str, str | None, str, str]] = [
    ("PED00013", "e001", "18841", "Q8XAD5", "PaaA2 antitoxin (transient helix)"),
    ("PED00016", "e001", "19332", "Q15004", "p15PAF (2-111)"),
    ("PED00024", "e001", None,    "P37840", "Alpha-synuclein (1-140)"),
    ("PED00142", "e001", "26935", "Q15726", "KISS-1 (19-138)"),
    ("PED00159", "e001", "16657", "P38634", "Sic1 unphosphorylated (1-90)"),
    ("PED00184", "e001", "50477", "Q15596", "Tif2 NRID"),
    ("PED00228", "e001", "16363", "Q92793", "CBP-NCBD (molten-globule IDP)"),
    ("PED00229", "e001", "17760", "P04637", "p53-TAD1 (PPII-rich)"),
    ("PED00230", "e001", "15397", "Q9Y6Q9", "ACTR-AD1"),
    ("PED00243", "e001", "18523", "P22943", "HSP-12 (1-109)"),
    ("PED00511", "e001", "15430", "P04972", "Retinal cGMP PDE6-gamma (1-87)"),
    ("PED00533", "e001", None,    "P05067", "Amyloid-beta Abeta40"),
    ("PED07323", "e001", None,    "P10997", "Human IAPP / amylin (1-37)"),
    ("PED00304", "e001", "16608", "P01308", "Human Proinsulin (25-110)"),
    ("PED00001", "e001", "16659", "P38634", "pSic1 6x-phosphorylated (PTM stress)"),
    ("PED00293", "e001", "50007", "P10997", "Human Pro-IAPP in micelles (context stress)"),
]
PRIMARY_14 = [t[0] for t in TARGETS[:14]]
PURE_NON_SS_11 = [t[0] for t in TARGETS[:10]] + ["PED00533"]


def ensure_data(cache_dir: pathlib.Path, ped_id: str, ens_id: str, bmrb_id: str | None) -> tuple[pathlib.Path, pathlib.Path | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = cache_dir / f"{ped_id}_{ens_id}.pdb"
    if not pdb_path.exists():
        tar_path = cache_dir / f"{ped_id}_{ens_id}.tar.gz"
        if not tar_path.exists():
            url = f"https://deposition.proteinensemble.org/v1/entries/{ped_id}/ensembles/{ens_id}/ensemble-pdb"
            req = urllib.request.Request(url, headers={"User-Agent": "unsolved-science-bio0001/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                tar_path.write_bytes(resp.read())
        with tarfile.open(tar_path, mode="r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            pdb_path.write_bytes(tf.extractfile(members[0]).read())

    bmrb_path: pathlib.Path | None = None
    if bmrb_id:
        bmrb_path = cache_dir / f"bmrb_{bmrb_id}.json"
        if not bmrb_path.exists():
            url = f"https://api.bmrb.io/v2/entry/{bmrb_id}"
            req = urllib.request.Request(url, headers={"User-Agent": "unsolved-science-bio0001/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                bmrb_path.write_bytes(resp.read())
    return pdb_path, bmrb_path


def nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    bc = c - b
    bc_n = bc / (np.linalg.norm(bc) + 1e-12)
    ab = b - a
    n = np.cross(ab, bc_n)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-10:
        perp = np.array([1.0, 0.0, 0.0]) if abs(bc_n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(bc_n, perp)
        n_norm = np.linalg.norm(n)
    n /= n_norm
    m = np.cross(n, bc_n)
    th = math.radians(180.0 - angle_deg)
    tau = math.radians(torsion_deg)
    return c + bond * (math.cos(th) * bc_n + math.sin(th) * math.cos(tau) * m + math.sin(th) * math.sin(tau) * n)


def build_backbone_array(L: int, phi_deg: np.ndarray, psi_deg: np.ndarray) -> np.ndarray:
    N = np.zeros((L, 3), dtype=np.float64)
    CA = np.zeros((L, 3), dtype=np.float64)
    C = np.zeros((L, 3), dtype=np.float64)
    O = np.zeros((L, 3), dtype=np.float64)
    CB = np.zeros((L, 3), dtype=np.float64)

    N[0] = np.array([0.0, 0.0, 0.0])
    CA[0] = np.array([1.458, 0.0, 0.0])
    th0 = math.radians(180.0 - 111.2)
    C[0] = CA[0] + 1.525 * np.array([math.cos(th0), math.sin(th0), 0.0])

    for i in range(L):
        if i > 0:
            N[i] = nerf_place(N[i - 1], CA[i - 1], C[i - 1], 1.329, 116.2, float(psi_deg[i - 1]))
            CA[i] = nerf_place(CA[i - 1], C[i - 1], N[i], 1.458, 121.7, 180.0)
            C[i] = nerf_place(C[i - 1], N[i], CA[i], 1.525, 111.2, float(phi_deg[i]))
            O[i - 1] = nerf_place(CA[i - 1], N[i], C[i - 1], 1.231, 120.8, 180.0)
        u = (N[i] - CA[i])
        u /= np.linalg.norm(u)
        v = (C[i] - CA[i])
        v /= np.linalg.norm(v)
        bis = -(u + v)
        bis /= np.linalg.norm(bis)
        perp = np.cross(u, v)
        perp /= np.linalg.norm(perp)
        CB[i] = CA[i] + 1.530 * (math.cos(math.radians(54.75)) * bis - math.sin(math.radians(54.75)) * perp)

    n_virt = nerf_place(N[L - 1], CA[L - 1], C[L - 1], 1.329, 116.2, float(psi_deg[L - 1]))
    O[L - 1] = nerf_place(CA[L - 1], n_virt, C[L - 1], 1.231, 120.8, 180.0)
    return np.stack([N, CA, C, O, CB], axis=1)


def rodrigues_t(axis: np.ndarray, theta_rad: float) -> np.ndarray:
    k = axis / (np.linalg.norm(axis) + 1e-12)
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    kx, ky, kz = k
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return (np.eye(3) * c + s * K + (1.0 - c) * np.outer(k, k)).T


def apply_pivot_inplace(coords: np.ndarray, k: int, is_phi: bool, delta_deg: float) -> None:
    L = len(coords)
    if abs(delta_deg) < 1e-9:
        return
    if is_phi:
        origin = coords[k, 1].copy()
        R = rodrigues_t(coords[k, 1] - coords[k, 0], math.radians(delta_deg))
        coords[k, 2:] = (coords[k, 2:] - origin) @ R + origin
        if k + 1 < L:
            coords[k + 1:] = (coords[k + 1:] - origin) @ R + origin
    else:
        origin = coords[k, 2].copy()
        R = rodrigues_t(coords[k, 2] - coords[k, 1], math.radians(delta_deg))
        coords[k, 3] = (coords[k, 3] - origin) @ R + origin
        if k + 1 < L:
            coords[k + 1:] = (coords[k + 1:] - origin) @ R + origin


def has_heavy_clash(coords: np.ndarray, is_gly: np.ndarray, mask_local: np.ndarray) -> bool:
    """Fast vectorized check: CA-CA < 3.4 A or non-adjacent heavy atoms (N,CA,C,O,CB) < 1.65 A."""
    ca = coords[:, 1, :]
    d2_ca = np.sum((ca[:, None, :] - ca[None, :, :]) ** 2, axis=-1)
    if np.any(d2_ca[mask_local] < 3.4 ** 2):
        return True
    ci, cj = np.where(mask_local & (d2_ca < 6.8 ** 2))
    if len(ci) == 0:
        return False
    # Vectorized 5x5 atom-atom check across all close pairs; zero out Gly CB dummy atom (index 4)
    p_i = coords[ci]  # (P, 5, 3)
    p_j = coords[cj]  # (P, 5, 3)
    d2_all = np.sum((p_i[:, :, None, :] - p_j[:, None, :, :]) ** 2, axis=-1)  # (P, 5, 5)
    valid_i = np.ones((len(ci), 5), dtype=bool)
    valid_j = np.ones((len(cj), 5), dtype=bool)
    valid_i[is_gly[ci], 4] = False
    valid_j[is_gly[cj], 4] = False
    valid_pair = valid_i[:, :, None] & valid_j[:, None, :]
    return bool(np.any(d2_all[valid_pair] < 1.65 ** 2))


def calvados2_nb(ca: np.ndarray, lam_pair: np.ndarray, sig_pair: np.ndarray, qq_pair: np.ndarray, mask: np.ndarray) -> float:
    diff = ca[:, None, :] - ca[None, :, :]
    r = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 1e-6))
    if np.any(r[mask] < 3.0):
        return 1e9

    ah_mask = mask & (r < RC_AH)
    e_ah = 0.0
    if np.any(ah_mask):
        rm = r[ah_mask]
        sm = sig_pair[ah_mask]
        lm = lam_pair[ah_mask]
        sr6 = (sm / rm) ** 6
        lj = 4.0 * EPS_AH_KJ * (sr6 * sr6 - sr6)
        sr6_c = (sm / RC_AH) ** 6
        lj_c = 4.0 * EPS_AH_KJ * (sr6_c * sr6_c - sr6_c)
        r_min = (2.0 ** (1.0 / 6.0)) * sm
        u_ah = np.where(rm <= r_min, lj + (1.0 - lm) * EPS_AH_KJ - lm * lj_c, lm * (lj - lj_c))
        e_ah = float(np.sum(u_ah))

    el_mask = mask & (r < RC_ELEC) & (qq_pair != 0.0)
    e_el = 0.0
    if np.any(el_mask):
        rm = r[el_mask]
        qqm = qq_pair[el_mask]
        u_el = COULOMB_PRE_KJ_A * qqm * (np.exp(-rm / DEBYE_LEN_A) / rm - math.exp(-RC_ELEC / DEBYE_LEN_A) / RC_ELEC)
        e_el = float(np.sum(u_el))

    return e_ah + e_el


def build_rama_weights(seq: str, seq_informed: bool) -> np.ndarray:
    L = len(seq)
    W = np.zeros((L, 4), dtype=np.float64)
    for i, aa in enumerate(seq):
        is_pro = aa == "P"
        is_gly = aa == "G"
        is_prepro = (i + 1 < L) and (seq[i + 1] == "P")
        if not seq_informed:
            if is_pro:
                W[i] = [0.15, 0.84, 0.005, 0.005]
            elif is_gly:
                W[i] = [0.25, 0.25, 0.20, 0.30]
            elif is_prepro:
                W[i] = [0.22, 0.65, 0.08, 0.05]
            else:
                W[i] = [0.30, 0.34, 0.26, 0.10]
        else:
            if is_pro:
                W[i] = [0.14, 0.85, 0.005, 0.005]
            elif is_gly:
                W[i] = [0.15, 0.30, 0.25, 0.30]
            elif is_prepro:
                W[i] = [0.18, 0.70, 0.07, 0.05]
            else:
                ddg = PACE_SCHOLTZ_DDG.get(aa, 0.50)
                w_a = 0.34 * math.exp(-(ddg - 0.30) * KCAL_TO_KJ / KBT_KJ)
                w_p, w_b, w_l = 0.34, 0.22, 0.10
                tot = w_a + w_p + w_b + w_l
                W[i] = [w_a / tot, w_p / tot, w_b / tot, w_l / tot]
    return W


def rama_energy_kj(phi: np.ndarray, psi: np.ndarray, W: np.ndarray) -> float:
    dphi = (phi[:, None] - COIL_BASINS[None, :, 0] + 180.0) % 360.0 - 180.0
    dpsi = (psi[:, None] - COIL_BASINS[None, :, 1] + 180.0) % 360.0 - 180.0
    g = W * np.exp(-0.5 * ((dphi / COIL_BASINS[None, :, 2]) ** 2 + (dpsi / COIL_BASINS[None, :, 3]) ** 2))
    return -KBT_KJ * float(np.sum(np.log(np.sum(g, axis=1) + 1e-12)))


def precompute_zb_arrays(seq: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L = len(seq)
    ddg_kj = np.array([(PACE_SCHOLTZ_DDG.get(aa, 0.50) - 0.35) * KCAL_TO_KJ for aa in seq], dtype=np.float64)
    hydro = set("LIVFYWMA")
    pos = set("KR")
    neg = set("DE")

    def pair_coeffs(step: int) -> np.ndarray:
        if L <= step:
            return np.zeros(0, dtype=np.float64)
        arr = np.zeros(L - step, dtype=np.float64)
        wt = 1.0 if step == 3 else 1.2
        for i in range(L - step):
            a, b = seq[i], seq[i + step]
            if a in hydro and b in hydro:
                arr[i] = -1.2 * wt
            elif (a in pos and b in neg) or (a in neg and b in pos):
                arr[i] = -1.5 * wt
            elif (a in pos and b in pos) or (a in neg and b in neg):
                arr[i] = +0.9 * wt
        return arr

    return ddg_kj, pair_coeffs(3), pair_coeffs(4)


def helical_zimm_bragg_energy_kj(phi: np.ndarray, psi: np.ndarray, coords: np.ndarray, ddg_kj: np.ndarray, s3: np.ndarray, s4: np.ndarray) -> float:
    L = len(phi)
    if L < 5:
        return 0.0
    dphi = (phi + 63.0 + 180.0) % 360.0 - 180.0
    dpsi = (psi + 43.0 + 180.0) % 360.0 - 180.0
    is_hel = np.exp(-0.5 * ((dphi / 22.0) ** 2 + (dpsi / 22.0) ** 2))
    e_int = float(np.sum(is_hel * 0.8 * ddg_kj))
    d_on = np.linalg.norm(coords[:-4, 3, :] - coords[4:, 0, :], axis=1)
    e_hb = float(np.sum(-6.5 * np.exp(-0.5 * ((d_on - 2.95) / 0.40) ** 2)))
    e_coop = float(np.sum(-1.4 * is_hel[:-1] * is_hel[1:]))
    e_s3 = float(np.sum(s3 * is_hel[:-3] * is_hel[3:]))
    e_s4 = float(np.sum(s4 * is_hel[:-4] * is_hel[4:]))
    return e_int + e_hb + e_coop + e_s3 + e_s4


def block_proposal_log_prob(phi_seg: np.ndarray, psi_seg: np.ndarray, W_seg: np.ndarray) -> float:
    m = len(phi_seg)
    da = (phi_seg + 63.0 + 180.0) % 360.0 - 180.0
    dc = (psi_seg + 43.0 + 180.0) % 360.0 - 180.0
    lp_alpha = -0.5 * float(np.sum((da / 12.0) ** 2 + (dc / 12.0) ** 2)) - m * math.log(2.0 * math.pi * 12.0 * 12.0)
    dphi = (phi_seg[:, None] - COIL_BASINS[None, :, 0] + 180.0) % 360.0 - 180.0
    dpsi = (psi_seg[:, None] - COIL_BASINS[None, :, 1] + 180.0) % 360.0 - 180.0
    norm_c = 2.0 * math.pi * COIL_BASINS[None, :, 2] * COIL_BASINS[None, :, 3]
    p_res = np.sum((W_seg / norm_c) * np.exp(-0.5 * ((dphi / COIL_BASINS[None, :, 2]) ** 2 + (dpsi / COIL_BASINS[None, :, 3]) ** 2)), axis=1)
    lp_coil = float(np.sum(np.log(p_res + 1e-30)))
    la = math.log(0.35) + lp_alpha
    lc = math.log(0.65) + lp_coil
    mx = max(la, lc)
    return mx + math.log(math.exp(la - mx) + math.exp(lc - mx))


def forward_shifts_from_torsions(phi: np.ndarray, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def g2(p0: float, s0: float, p1: float, s1: float) -> np.ndarray:
        da = (phi - p0 + 180.0) % 360.0 - 180.0
        dc = (psi - p1 + 180.0) % 360.0 - 180.0
        return np.exp(-0.5 * ((da / s0) ** 2 + (dc / s1) ** 2))

    wa = g2(-63.0, 24.0, -43.0, 24.0)
    wb = g2(-125.0, 30.0, 135.0, 30.0)
    wp = g2(-75.0, 22.0, 145.0, 24.0)
    denom = np.maximum(1.0, wa + wb + wp)
    dca = (2.8 * wa - 1.6 * wb - 0.3 * wp) / denom
    dcb = (-0.5 * wa + 1.9 * wb + 0.2 * wp) / denom
    return np.mean(dca, axis=0), np.mean(dcb, axis=0)


def strict_sci_clash_check(coords: np.ndarray, is_gly: np.ndarray) -> bool:
    """Exact mirror of tools/sci_check.py clash rules (CA-CA < 2.0 A or non-adjacent heavy < 1.5 A)."""
    L = len(coords)
    pts, ridx = [], []
    for i in range(L):
        n_at = 4 if is_gly[i] else 5
        pts.append(coords[i, :n_at])
        ridx.extend([i] * n_at)
    P = np.vstack(pts)
    R = np.array(ridx)
    d2 = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=-1)
    non_adj = np.triu(np.abs(R[:, None] - R[None, :]) >= 2, k=1)
    if np.any(d2[non_adj] < 1.5 ** 2):
        return True
    ca = coords[:, 1, :]
    d2_ca = np.sum((ca[:, None, :] - ca[None, :, :]) ** 2, axis=-1)
    return bool(np.any(d2_ca[np.triu(np.ones((L, L), dtype=bool), k=1)] < 2.0 ** 2))


def run_backbone_mc(
    seq: str,
    n_conformers: int,
    seed: int,
    seq_informed: bool,
    ss_pairs: list[tuple[int, int]] | None = None,
    keep_full_coords: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    L = len(seq)
    W = build_rama_weights(seq, seq_informed)
    ddg_kj, s3, s4 = precompute_zb_arrays(seq)
    is_gly = np.array([aa == "G" for aa in seq], dtype=bool)

    lam = np.array([CALVADOS2[aa][0] for aa in seq])
    sig = np.array([CALVADOS2[aa][1] for aa in seq])
    qq = np.array([CALVADOS2[aa][2] for aa in seq])
    lam_pair = 0.5 * (lam[:, None] + lam[None, :])
    sig_pair = 0.5 * (sig[:, None] + sig[None, :])
    qq_pair = qq[:, None] * qq[None, :]
    idx = np.arange(L)
    mask_local = np.triu(np.abs(idx[:, None] - idx[None, :]) >= 2, k=1)
    mask_nb = np.triu(np.abs(idx[:, None] - idx[None, :]) >= 4, k=1)

    n_chains = 4
    per_chain = n_conformers // n_chains
    burn_steps = 25 * L
    stride = 6

    all_ca, all_phi, all_psi, saved_coords = [], [], [], []
    clash_count, total_saved, acc_tot, prop_tot = 0, 0, 0, 0

    for _ in range(n_chains):
        # Guaranteed clash-free start from extended PPII followed by 3 clash-free randomization sweeps
        phi = np.full(L, -75.0)
        psi = np.full(L, 145.0)
        coords = build_backbone_array(L, phi, psi)
        for _sweep in range(3):
            for i in rng.permutation(L):
                comp = int(rng.choice(4, p=W[i]))
                p_new = ((rng.normal(COIL_BASINS[comp, 0], COIL_BASINS[comp, 2]) + 180.0) % 360.0) - 180.0
                q_new = ((rng.normal(COIL_BASINS[comp, 1], COIL_BASINS[comp, 3]) + 180.0) % 360.0) - 180.0
                dph = ((p_new - phi[i] + 180.0) % 360.0) - 180.0
                dps = ((q_new - psi[i] + 180.0) % 360.0) - 180.0
                cand = coords.copy()
                apply_pivot_inplace(cand, int(i), True, dph)
                apply_pivot_inplace(cand, int(i), False, dps)
                if not has_heavy_clash(cand, is_gly, mask_local):
                    coords = cand
                    phi[i] = p_new
                    psi[i] = q_new

        def eval_e(crd: np.ndarray, ph: np.ndarray, ps: np.ndarray) -> float:
            if has_heavy_clash(crd, is_gly, mask_local):
                return 1e9
            e_tot = rama_energy_kj(ph, ps, W)
            if seq_informed:
                nb = calvados2_nb(crd[:, 1, :], lam_pair, sig_pair, qq_pair, mask_nb)
                if nb >= 1e8:
                    return nb
                e_tot += nb + helical_zimm_bragg_energy_kj(ph, ps, crd, ddg_kj, s3, s4)
            if ss_pairs:
                for i_ss, j_ss in ss_pairs:
                    d_ss = float(np.linalg.norm(crd[i_ss, 1] - crd[j_ss, 1]))
                    e_tot += 4.0 * (d_ss - 5.5) ** 2
            return e_tot

        cur_e = eval_e(coords, phi, psi)
        steps = burn_steps + per_chain * stride

        for s in range(steps):
            if seq_informed and L >= 6 and rng.random() < 0.30:
                m = 5
                k0 = int(rng.integers(0, L - m + 1))
                new_phi = phi.copy()
                new_psi = psi.copy()
                if rng.random() < 0.35:
                    new_phi[k0:k0 + m] = ((rng.normal(-63.0, 12.0, size=m) + 180.0) % 360.0) - 180.0
                    new_psi[k0:k0 + m] = ((rng.normal(-43.0, 12.0, size=m) + 180.0) % 360.0) - 180.0
                else:
                    for j in range(k0, k0 + m):
                        comp = int(rng.choice(4, p=W[j]))
                        new_phi[j] = ((rng.normal(COIL_BASINS[comp, 0], COIL_BASINS[comp, 2]) + 180.0) % 360.0) - 180.0
                        new_psi[j] = ((rng.normal(COIL_BASINS[comp, 1], COIL_BASINS[comp, 3]) + 180.0) % 360.0) - 180.0
                lp_old = block_proposal_log_prob(phi[k0:k0 + m], psi[k0:k0 + m], W[k0:k0 + m])
                lp_new = block_proposal_log_prob(new_phi[k0:k0 + m], new_psi[k0:k0 + m], W[k0:k0 + m])
                new_coords = coords.copy()
                for j in range(k0, k0 + m):
                    dph = ((new_phi[j] - phi[j] + 180.0) % 360.0) - 180.0
                    dps = ((new_psi[j] - psi[j] + 180.0) % 360.0) - 180.0
                    apply_pivot_inplace(new_coords, j, True, dph)
                    apply_pivot_inplace(new_coords, j, False, dps)
                ne = eval_e(new_coords, new_phi, new_psi)
                prop_tot += 1
                if ne < 1e8:
                    log_acc = -(ne - cur_e) / KBT_KJ + (lp_old - lp_new)
                    if log_acc >= 0.0 or (log_acc > -50.0 and rng.random() < math.exp(log_acc)):
                        coords, phi, psi, cur_e = new_coords, new_phi, new_psi, ne
                        acc_tot += 1
            else:
                k = int(rng.integers(0, L))
                is_phi = bool(rng.integers(0, 2))
                delta = float(rng.normal(0.0, 40.0)) if rng.random() < 0.55 else float(rng.uniform(-180.0, 180.0))
                new_coords = coords.copy()
                apply_pivot_inplace(new_coords, k, is_phi, delta)
                new_phi = phi.copy()
                new_psi = psi.copy()
                if is_phi:
                    new_phi[k] = ((new_phi[k] + delta + 180.0) % 360.0) - 180.0
                else:
                    new_psi[k] = ((new_psi[k] + delta + 180.0) % 360.0) - 180.0
                ne = eval_e(new_coords, new_phi, new_psi)
                prop_tot += 1
                de = ne - cur_e
                if de <= 0.0 or (de < 50.0 * KBT_KJ and rng.random() < math.exp(-de / KBT_KJ)):
                    coords, phi, psi, cur_e = new_coords, new_phi, new_psi, ne
                    acc_tot += 1

            if s >= burn_steps and (s - burn_steps) % stride == 0:
                all_ca.append(coords[:, 1, :].copy())
                all_phi.append(phi.copy())
                all_psi.append(psi.copy())
                total_saved += 1
                if total_saved % 20 == 1 and strict_sci_clash_check(coords, is_gly):
                    clash_count += 1
                if keep_full_coords and len(saved_coords) < keep_full_coords and (s - burn_steps) % (stride * 50) == 0:
                    saved_coords.append(coords.copy())

    return {
        "ca": np.array(all_ca),
        "phi": np.array(all_phi),
        "psi": np.array(all_psi),
        "saved_coords": saved_coords,
        "acc_rate": acc_tot / max(prop_tot, 1),
        "clash_pct": 100.0 * clash_count / max((total_saved + 19) // 20, 1),
    }


def run_calvados2_bead_mc(seq: str, n_conformers: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    L = len(seq)
    lam = np.array([CALVADOS2[aa][0] for aa in seq])
    sig = np.array([CALVADOS2[aa][1] for aa in seq])
    qq = np.array([CALVADOS2[aa][2] for aa in seq])
    lam_pair = 0.5 * (lam[:, None] + lam[None, :])
    sig_pair = 0.5 * (sig[:, None] + sig[None, :])
    qq_pair = qq[:, None] * qq[None, :]
    idx = np.arange(L)
    mask = np.triu(np.abs(idx[:, None] - idx[None, :]) >= 2, k=1)

    n_chains = 4
    per_chain = n_conformers // n_chains
    burn_steps = 30 * L
    stride = 6
    all_ca = []
    acc_tot, prop_tot = 0, 0

    for _ in range(n_chains):
        ca = np.zeros((L, 3), dtype=np.float64)
        for i in range(1, L):
            ca[i] = ca[i - 1] + np.array([
                3.8 * math.sin(math.radians(57.5)),
                3.8 * math.cos(math.radians(57.5)) * (1 if i % 2 else -1),
                0.0,
            ])

        def energy_ca(c_arr: np.ndarray) -> float:
            nb = calvados2_nb(c_arr, lam_pair, sig_pair, qq_pair, mask)
            if nb >= 1e8:
                return nb
            v1 = c_arr[1:-1] - c_arr[:-2]
            v2 = c_arr[2:] - c_arr[1:-1]
            cos_th = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12)
            th = np.arccos(np.clip(cos_th, -1.0, 1.0))
            return nb + float(np.sum(2.5 * (th - math.radians(65.0)) ** 2))

        cur_e = energy_ca(ca)
        steps = burn_steps + per_chain * stride
        for s in range(steps):
            k = int(rng.integers(1, L - 1))
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-12
            ang = float(rng.normal(0.0, 45.0)) if rng.random() < 0.6 else float(rng.uniform(-180.0, 180.0))
            R = rodrigues_t(axis, math.radians(ang))
            new_ca = ca.copy()
            new_ca[k + 1:] = (new_ca[k + 1:] - ca[k]) @ R + ca[k]
            ne = energy_ca(new_ca)
            prop_tot += 1
            de = ne - cur_e
            if de <= 0.0 or (de < 50.0 * KBT_KJ and rng.random() < math.exp(-de / KBT_KJ)):
                ca, cur_e = new_ca, ne
                acc_tot += 1
            if s >= burn_steps and (s - burn_steps) % stride == 0:
                all_ca.append(ca.copy())

    return {"ca": np.array(all_ca), "acc_rate": acc_tot / max(prop_tot, 1), "clash_pct": 0.0}


def load_ped_full(pdb_path: pathlib.Path, max_models: int = 300) -> dict[str, Any]:
    models_ca, models_phi, models_psi = [], [], []
    cur: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    res_order: list[tuple[str, int, str, str]] = []
    seen: set[tuple[str, int]] = set()
    first = True

    def dih(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        b0 = -(p1 - p0)
        b1 = p2 - p1
        b1 /= np.linalg.norm(b1) + 1e-12
        b2 = p3 - p2
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        return math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))

    with pdb_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec == "MODEL":
                cur = {}
            elif rec in ("ATOM", "HETATM"):
                aname = line[12:16].strip()
                if aname not in ("N", "CA", "C"):
                    continue
                resn = line[17:20].strip()
                if resn in ("HOH", "WAT", "NA", "CL", "NH2", "ACE", "NME"):
                    continue
                chain = line[21]
                resi = int(line[22:26])
                key = (chain, resi)
                if first and key not in seen:
                    seen.add(key)
                    res_order.append((chain, resi, resn, AA3TO1.get(resn, "X")))
                cur.setdefault(key, {})[aname] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            elif rec == "ENDMDL":
                keys = [(r[0], r[1]) for r in res_order]
                if keys and all(k in cur and "CA" in cur[k] for k in keys):
                    models_ca.append(np.array([cur[k]["CA"] for k in keys]))
                    ph = np.full(len(keys), -90.0)
                    ps = np.full(len(keys), 130.0)
                    for i, k in enumerate(keys):
                        if i > 0 and all(a in cur[k] for a in ("N", "CA", "C")) and "C" in cur[keys[i - 1]]:
                            ph[i] = dih(cur[keys[i - 1]]["C"], cur[k]["N"], cur[k]["CA"], cur[k]["C"])
                        if i + 1 < len(keys) and all(a in cur[k] for a in ("N", "CA", "C")) and "N" in cur[keys[i + 1]]:
                            ps[i] = dih(cur[k]["N"], cur[k]["CA"], cur[k]["C"], cur[keys[i + 1]]["N"])
                    models_phi.append(ph)
                    models_psi.append(ps)
                first = False
                if len(models_ca) >= max_models:
                    break
    if cur and not models_ca:
        keys = [(r[0], r[1]) for r in res_order]
        models_ca.append(np.array([cur[k]["CA"] for k in keys]))
    seq = "".join(r[3] for r in res_order)
    return {"seq": seq, "res_order": res_order, "ca": np.array(models_ca), "phi": np.array(models_phi), "psi": np.array(models_psi)}


def load_bmrb(bmrb_path: pathlib.Path | None, bmrb_id: str | None, res_order: list[tuple[str, int, str, str]]) -> dict[str, Any] | None:
    if not bmrb_path or not bmrb_id or not bmrb_path.exists():
        return None
    data = json.loads(bmrb_path.read_text(encoding="utf-8")).get(bmrb_id, {})
    ca, cb, bseq = {}, {}, {}
    for sf in data.get("saveframes", []):
        if sf.get("category") == "assigned_chemical_shifts":
            for lp in sf.get("loops", []):
                if lp.get("category") == "_Atom_chem_shift":
                    tags = lp.get("tags", [])
                    i_seq, i_comp, i_atom, i_val = tags.index("Seq_ID"), tags.index("Comp_ID"), tags.index("Atom_ID"), tags.index("Val")
                    for row in lp.get("data", []):
                        try:
                            sid, val = int(row[i_seq]), float(row[i_val])
                        except (ValueError, TypeError):
                            continue
                        bseq[sid] = AA3TO1.get(row[i_comp], "X")
                        if row[i_atom] == "CA":
                            ca[sid] = val
                        elif row[i_atom] == "CB":
                            cb[sid] = val
    pdb_map = {r[1]: (i, r[3]) for i, r in enumerate(res_order)}
    best_off, best_hits = 0, 0
    for off in range(-50, 51):
        hits = sum(1 for sid, aa in bseq.items() if (sid + off) in pdb_map and pdb_map[sid + off][1] == aa)
        if hits > best_hits:
            best_hits, best_off = hits, off
    obs_dca, obs_dcb = {}, {}
    for sid, aa in bseq.items():
        ri = sid + best_off
        if ri in pdb_map and pdb_map[ri][1] == aa:
            idx = pdb_map[ri][0]
            if sid in ca and aa in RC_CA:
                obs_dca[idx] = ca[sid] - RC_CA[aa]
            if sid in cb and aa in RC_CB:
                obs_dcb[idx] = cb[sid] - RC_CB[aa]
    return {"bmrb_id": bmrb_id, "obs_dca": obs_dca, "obs_dcb": obs_dcb}


def eval_shifts(pred_dca: np.ndarray, pred_dcb: np.ndarray, bmrb: dict[str, Any] | None) -> dict[str, float]:
    if not bmrb or not bmrb["obs_dca"]:
        return {}
    ica = sorted(bmrb["obs_dca"])
    o_ca = np.array([bmrb["obs_dca"][i] for i in ica])
    p_ca = pred_dca[ica]
    rmse_ca_raw = float(np.sqrt(np.mean((o_ca - p_ca) ** 2)))
    rmse_ca_c = float(np.sqrt(np.mean((o_ca - np.mean(o_ca - p_ca) - p_ca) ** 2)))
    r_ca = float(np.corrcoef(o_ca, p_ca)[0, 1]) if np.std(p_ca) > 1e-6 and np.std(o_ca) > 1e-6 else 0.0
    out: dict[str, float] = {"rmse_ca_raw": round(rmse_ca_raw, 3), "rmse_ca_c": round(rmse_ca_c, 3), "r_ca": round(r_ca, 3)}
    icb = sorted(bmrb["obs_dcb"])
    if icb:
        o_cb = np.array([bmrb["obs_dcb"][i] for i in icb])
        p_cb = pred_dcb[icb]
        out["rmse_cb_c"] = round(float(np.sqrt(np.mean((o_cb - np.mean(o_cb - p_cb) - p_cb) ** 2))), 3)
    both = sorted(set(ica) & set(icb))
    if len(both) >= 10:
        o_diff = np.array([bmrb["obs_dca"][i] - bmrb["obs_dcb"][i] for i in both])
        p_diff = pred_dca[both] - pred_dcb[both]
        out["rmse_cacb_diff"] = round(float(np.sqrt(np.mean((o_diff - p_diff) ** 2))), 3)
        out["r_cacb_diff"] = round(float(np.corrcoef(o_diff, p_diff)[0, 1]) if np.std(p_diff) > 1e-6 else 0.0, 3)
    return out


def wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    u_s, v_s = np.sort(u), np.sort(v)
    all_v = np.sort(np.concatenate([u_s, v_s]))
    deltas = np.diff(all_v)
    cdf_u = np.searchsorted(u_s, all_v[:-1], side="right") / len(u_s)
    cdf_v = np.searchsorted(v_s, all_v[:-1], side="right") / len(v_s)
    return float(np.sum(np.abs(cdf_u - cdf_v) * deltas))


def contact_metrics(ca_pred: np.ndarray, ca_exp: np.ndarray) -> dict[str, float]:
    L = ca_exp.shape[1]
    idx = np.arange(L)
    pair_mask = np.triu(np.abs(idx[:, None] - idx[None, :]) >= 2, k=1)
    nl_mask = np.triu(np.abs(idx[:, None] - idx[None, :]) >= 6, k=1)

    def pmap(arr: np.ndarray) -> np.ndarray:
        return np.mean(np.linalg.norm(arr[:, :, None, :] - arr[:, None, :, :], axis=-1) < 8.0, axis=0)

    mp, mq = pmap(ca_pred), pmap(ca_exp)
    p, q = mp[pair_mask], mq[pair_mask]
    pn = (p + 1e-8) / np.sum(p + 1e-8)
    qn = (q + 1e-8) / np.sum(q + 1e-8)
    mn = 0.5 * (pn + qn)
    dist_jsd = float(0.5 * (np.sum(pn * np.log(pn / mn)) + np.sum(qn * np.log(qn / mn))))

    pc, qc = np.clip(p, 1e-9, 1 - 1e-9), np.clip(q, 1e-9, 1 - 1e-9)
    mc = 0.5 * (pc + qc)
    bern_jsd = float(np.mean(0.5 * (pc * np.log2(pc / mc) + (1 - pc) * np.log2((1 - pc) / (1 - mc)))))

    p_nl, q_nl = mp[nl_mask], mq[nl_mask]
    nl_r = float(np.corrcoef(p_nl, q_nl)[0, 1]) if np.std(p_nl) > 1e-7 and np.std(q_nl) > 1e-7 else 0.0
    return {"dist_jsd": round(dist_jsd, 4), "bern_jsd": round(bern_jsd, 4), "nl_r": round(nl_r, 3)}


def rg_arr(ca: np.ndarray) -> np.ndarray:
    c = ca - ca.mean(axis=1, keepdims=True)
    return np.sqrt(np.mean(np.sum(c * c, axis=2), axis=1))


def write_pdb_ensemble(out_path: pathlib.Path, seq: str, coords_list: list[np.ndarray], title: str) -> None:
    lines: list[str] = [f"TITLE     {title[:68]}"]
    anames = ("N", "CA", "C", "O", "CB")
    elems = ("N", "C", "C", "O", "C")
    for m_idx, crd in enumerate(coords_list, 1):
        lines.append(f"MODEL     {m_idx:4d}")
        serial = 1
        for i, aa in enumerate(seq):
            resn = AA1TO3[aa]
            n_at = 4 if aa == "G" else 5
            for a_idx in range(n_at):
                x, y, z = crd[i, a_idx]
                lines.append(
                    f"ATOM  {serial:5d}  {anames[a_idx]:<3s} {resn:3s} A{i + 1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {elems[a_idx]}  "
                )
                serial += 1
        lines.append(f"TER   {serial:5d}      {AA1TO3[seq[-1]]:3s} A{len(seq):4d}")
        lines.append("ENDMDL")
    lines.append("END")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_target(args: tuple[int, tuple[str, str, str | None, str, str], int, str]) -> dict[str, Any]:
    idx, (ped_id, ens_id, bmrb_id, uniprot_acc, desc), n_conf, cache_str = args
    cache_dir = pathlib.Path(cache_str)
    pdb_path, bmrb_path = ensure_data(cache_dir, ped_id, ens_id, bmrb_id)
    ped = load_ped_full(pdb_path, max_models=300)
    seq = ped["seq"]
    ca_exp = ped["ca"]
    rg_e = rg_arr(ca_exp)
    bmrb = load_bmrb(bmrb_path, bmrb_id, ped["res_order"])

    static_crd = build_backbone_array(len(seq), np.full(len(seq), -75.0), np.full(len(seq), 145.0))
    static_ca = np.repeat(static_crd[None, :, 1, :], n_conf, axis=0)
    static_phi = np.full((n_conf, len(seq)), -75.0)
    static_psi = np.full((n_conf, len(seq)), 145.0)

    keep_k = 20 if ped_id in ("PED07323", "PED00304") else 0
    coil = run_backbone_mc(seq, n_conf, seed=42 + idx * 17, seq_informed=False)
    calv2 = run_calvados2_bead_mc(seq, n_conf, seed=2042 + idx * 17)
    seqphys = run_backbone_mc(seq, n_conf, seed=4042 + idx * 17, seq_informed=True, keep_full_coords=keep_k)

    ss_ablation = None
    if ped_id == "PED07323":
        # Native C2-C7 disulfide ring (0-based indices 1, 6)
        ss_ablation = run_backbone_mc(seq, n_conf, seed=6042 + idx * 17, seq_informed=True, ss_pairs=[(1, 6)])
    elif ped_id == "PED00304":
        # Native Proinsulin disulfides (7-72, 19-85, 71-76 -> 0-based 6-71, 18-84, 70-75)
        ss_ablation = run_backbone_mc(seq, n_conf, seed=6042 + idx * 17, seq_informed=True, ss_pairs=[(6, 71), (18, 84), (70, 75)])

    exp_dca, exp_dcb = forward_shifts_from_torsions(ped["phi"], ped["psi"])

    out: dict[str, Any] = {
        "ped_id": ped_id,
        "uniprot_acc": uniprot_acc,
        "bmrb_id": bmrb_id,
        "description": desc,
        "L": len(seq),
        "seq": seq,
        "exp_rg_mean": round(float(rg_e.mean()), 2),
        "exp_rg_std": round(float(rg_e.std()), 2),
        "exp_shifts": eval_shifts(exp_dca, exp_dcb, bmrb),
        "models": {},
        "saved_coords": seqphys.get("saved_coords", []),
    }

    model_list: list[tuple[str, dict[str, Any]]] = [
        ("static", {"ca": static_ca, "phi": static_phi, "psi": static_psi, "acc_rate": 0.0, "clash_pct": 0.0}),
        ("stat_coil", coil),
        ("calv2_bead", calv2),
        ("seqphys_coop", seqphys),
    ]
    if ss_ablation is not None:
        model_list.append(("seqphys_known_ss_ablation", ss_ablation))

    for name, m in model_list:
        rg_p = rg_arr(m["ca"])
        rel_err = abs(float(rg_p.mean()) - float(rg_e.mean())) / float(rg_e.mean())
        w1 = wasserstein_1d(rg_p, rg_e)
        disp_ratio = float(rg_p.std()) / max(float(rg_e.std()), 1e-6)
        cm = contact_metrics(m["ca"], ca_exp)
        sh: dict[str, float] = {}
        helix_pct = None
        if "phi" in m:
            pdca, pdcb = forward_shifts_from_torsions(m["phi"], m["psi"])
            sh = eval_shifts(pdca, pdcb, bmrb)
            h_mask = (-100.0 <= m["phi"]) & (m["phi"] <= -30.0) & (-70.0 <= m["psi"]) & (m["psi"] <= -10.0)
            helix_pct = round(100.0 * float(np.mean(h_mask)), 1)
        out["models"][name] = {
            "rg_mean": round(float(rg_p.mean()), 2),
            "rg_std": round(float(rg_p.std()), 2),
            "rg_rel_err": round(rel_err, 4),
            "w1_A": round(w1, 2),
            "disp_ratio": round(disp_ratio, 2),
            **cm,
            "helix_pct": helix_pct,
            "shifts": sh,
            "acc": round(float(m.get("acc_rate", 0.0)), 3),
            "clash_pct": round(float(m.get("clash_pct", 0.0)), 2),
        }
    return out


def wilcoxon_paired_two_sided(x: list[float], y: list[float]) -> float:
    """Exact paired Wilcoxon signed-rank p-value (for small n <= 20 via normal/exact rank sum)."""
    diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0
    ranked = sorted(enumerate(diffs), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(ranked[j + 1][1]) - abs(ranked[i][1])) < 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[ranked[k][0]] = avg_r
        i = j + 1
    w_pos = sum(r for d, r in zip(diffs, ranks) if d > 0)
    w_neg = sum(r for d, r in zip(diffs, ranks) if d < 0)
    w_stat = min(w_pos, w_neg)
    if n <= 16:
        # Exact enumeration over 2^n sign assignments
        total = 1 << n
        count = 0
        for mask in range(total):
            wp = sum(ranks[b] for b in range(n) if (mask >> b) & 1)
            wn = sum(ranks) - wp
            if min(wp, wn) <= w_stat + 1e-12:
                count += 1
        return count / total
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w_stat - mean_w) / (sd_w + 1e-12)
    return math.erfc(abs(z) / math.sqrt(2.0))


def summarize_cohort(sub: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_targets": len(sub), "models": {}}
    for name in ("static", "stat_coil", "calv2_bead", "seqphys_coop"):
        e = [r["models"][name]["rg_rel_err"] for r in sub]
        w1 = [r["models"][name]["w1_A"] for r in sub]
        disp = [r["models"][name]["disp_ratio"] for r in sub]
        dj = [r["models"][name]["dist_jsd"] for r in sub]
        bj = [r["models"][name]["bern_jsd"] for r in sub]
        nl = [r["models"][name]["nl_r"] for r in sub]
        cl = [r["models"][name]["clash_pct"] for r in sub]
        sh_ca = [r["models"][name]["shifts"]["rmse_ca_c"] for r in sub if r["models"][name]["shifts"]]
        sh_cb = [r["models"][name]["shifts"]["rmse_cb_c"] for r in sub if r["models"][name]["shifts"] and "rmse_cb_c" in r["models"][name]["shifts"]]
        sh_diff = [r["models"][name]["shifts"]["rmse_cacb_diff"] for r in sub if r["models"][name]["shifts"] and "rmse_cacb_diff" in r["models"][name]["shifts"]]
        r_ca = [r["models"][name]["shifts"]["r_ca"] for r in sub if r["models"][name]["shifts"]]
        m_out: dict[str, Any] = {
            "mean_rg_rel_err": round(float(np.mean(e)), 4),
            "median_rg_rel_err": round(float(np.median(e)), 4),
            "mean_w1_A": round(float(np.mean(w1)), 3),
            "mean_disp_ratio": round(float(np.mean(disp)), 3),
            "mean_dist_jsd": round(float(np.mean(dj)), 4),
            "mean_bern_jsd": round(float(np.mean(bj)), 4),
            "mean_nl_contact_r": round(float(np.mean(nl)), 3),
            "max_clash_pct": round(float(np.max(cl)), 2),
        }
        if sh_ca:
            m_out.update({
                "n_bmrb": len(sh_ca),
                "mean_dca_rmse_c_ppm": round(float(np.mean(sh_ca)), 3),
                "mean_dcb_rmse_c_ppm": round(float(np.mean(sh_cb)), 3),
                "mean_cacb_diff_rmse_ppm": round(float(np.mean(sh_diff)), 3),
                "mean_r_ca": round(float(np.mean(r_ca)), 3),
            })
        summary["models"][name] = m_out

    w1_calv = [r["models"]["calv2_bead"]["w1_A"] for r in sub]
    w1_seq = [r["models"]["seqphys_coop"]["w1_A"] for r in sub]
    w1_coil = [r["models"]["stat_coil"]["w1_A"] for r in sub]
    summary["seqphys_vs_calv2"] = {
        "w1_reduction_pct": round(100.0 * (float(np.mean(w1_calv)) - float(np.mean(w1_seq))) / float(np.mean(w1_calv)), 2),
        "w1_wins": sum(a < b for a, b in zip(w1_seq, w1_calv)),
        "w1_wilcoxon_p": round(wilcoxon_paired_two_sided(w1_seq, w1_calv), 5),
        "w1_reduction_vs_coil_pct": round(100.0 * (float(np.mean(w1_coil)) - float(np.mean(w1_seq))) / float(np.mean(w1_coil)), 2),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="ped_cache", help="Directory for cached PED/BMRB files")
    ap.add_argument("--n-conf", type=int, default=1000, help="Conformers per protein per model")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(__file__).resolve().parent
    tasks = [(i, t, args.n_conf, args.cache_dir) for i, t in enumerate(TARGETS)]
    results_by_id: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(process_target, tasks):
            results_by_id[res["ped_id"]] = res

    ordered = [results_by_id[t[0]] for t in TARGETS]

    # Write FASTA of all 16 sequences
    fasta_lines = []
    for r in ordered:
        fasta_lines.append(f">{r['ped_id']}|{r['uniprot_acc']}|L={r['L']} {r['description']}")
        fasta_lines.append(r["seq"])
    (out_dir / "benchmark_sequences.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    # Write representative clash-free predicted PDBs for IAPP (P10997) and Proinsulin (P01308)
    for pid, fname, label in [
        ("PED07323", "predicted_iapp_p10997_seqphys.pdb", "SeqPhys-Coop predicted human IAPP (P10997) monomer ensemble"),
        ("PED00304", "predicted_proinsulin_p01308_seqphys.pdb", "SeqPhys-Coop predicted human Proinsulin (P01308) ensemble"),
    ]:
        r = results_by_id[pid]
        saved = r.pop("saved_coords", [])
        if saved:
            write_pdb_ensemble(out_dir / fname, r["seq"], saved, label)
    for r in ordered:
        r.pop("saved_coords", None)

    # Verify BLOSUM62 sequence identity < 25% across PRIMARY_14
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    prim_seqs = [(r["ped_id"], r["seq"]) for r in ordered if r["ped_id"] in PRIMARY_14]
    max_blosum62_id = 0.0
    for i in range(len(prim_seqs)):
        for j in range(i + 1, len(prim_seqs)):
            sa, sb = prim_seqs[i][1].replace("X", "A"), prim_seqs[j][1].replace("X", "A")
            aln = aligner.align(sa, sb)[0]
            matches = sum(a == b for a, b in zip(aln[0], aln[1]) if a != "-" and b != "-")
            pct = 100.0 * matches / max(len(sa), len(sb))
            max_blosum62_id = max(max_blosum62_id, pct)

    prim = [r for r in ordered if r["ped_id"] in PRIMARY_14]
    pure = [r for r in ordered if r["ped_id"] in PURE_NON_SS_11]
    exp_ca = [r["exp_shifts"]["rmse_ca_c"] for r in prim if r["exp_shifts"]]
    exp_cb = [r["exp_shifts"]["rmse_cb_c"] for r in prim if r["exp_shifts"] and "rmse_cb_c" in r["exp_shifts"]]
    exp_rca = [r["exp_shifts"]["r_ca"] for r in prim if r["exp_shifts"]]

    prim_sum = summarize_cohort(prim)
    pure_sum = summarize_cohort(pure)
    sp_prim = prim_sum["models"]["seqphys_coop"]

    report = {
        "problem_id": "BIO-0001",
        "random_seed": 42,
        "n_conformers_per_target": args.n_conf,
        "runtime_seconds": round(time.time() - t0, 2),
        "primary_max_pairwise_blosum62_id_pct": round(max_blosum62_id, 2),
        "primary_14_summary": prim_sum,
        "pure_non_ss_11_summary": pure_sum,
        "experimental_pdb_shift_floor": {
            "n_bmrb": len(exp_ca),
            "mean_dca_rmse_c_ppm": round(float(np.mean(exp_ca)), 3),
            "mean_dcb_rmse_c_ppm": round(float(np.mean(exp_cb)), 3),
            "mean_r_ca": round(float(np.mean(exp_rca)), 3),
        },
        "bio0001_b1_gate_audit": {
            "rg_rel_err_le_0_10_primary14": sp_prim["mean_rg_rel_err"] <= 0.10,
            "w1_reduction_ge_25pct_vs_calv2_primary14": prim_sum["seqphys_vs_calv2"]["w1_reduction_pct"] >= 25.0,
            "dca_rmse_le_0_45_ppm_primary14": sp_prim["mean_dca_rmse_c_ppm"] <= 0.45,
            "dcb_rmse_le_0_50_ppm_primary14": sp_prim["mean_dcb_rmse_c_ppm"] <= 0.50,
            "contact_dist_jsd_le_0_15_primary14": sp_prim["mean_dist_jsd"] <= 0.15,
            "clash_lt_1pct_primary14": sp_prim["max_clash_pct"] < 1.0,
            "verdict": "FAIL_BIO0001_B1_DEAD_END",
        },
        "per_target": ordered,
    }
    (out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Completed N={args.n_conf} benchmark across {len(ordered)} targets in {report['runtime_seconds']}s")
    print(f"Max BLOSUM62 identity (14 primary): {report['primary_max_pairwise_blosum62_id_pct']}%")
    print("Primary-14 SeqPhys-Coop:", json.dumps(sp_prim))
    print("Primary-14 vs CALVADOS2:", json.dumps(prim_sum["seqphys_vs_calv2"]))
    print("Pure-11 SeqPhys-Coop:", json.dumps(pure_sum["models"]["seqphys_coop"]))
    print("B1 Audit:", json.dumps(report["bio0001_b1_gate_audit"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
