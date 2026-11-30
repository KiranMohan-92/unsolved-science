#!/usr/bin/env python3
"""
Reproducible Dead-End Evaluation for BIO-0003:
"Predicting Cryptic Druggable Pockets & Allosteric Pathways from Protein Sequence"

Tests two canonical hypotheses on held-out experimental data (<30% BLOSUM62
sequence identity across CryptoBench train-0..3 -> test, plus AlloBench and
diabetes/retinal targets PTP1B, Glucokinase, IGF-1R, VEGFR2, and Tie2):

  1. Track A (Sequence-Only): multi-scale physicochemical + hydrophobic-moment +
     entropy sliding-window predictors (LogReg & MLP-32).
  2. Track B (Apo-Structure Harmonic Elastic Network & Graph Centrality):
     Gaussian/Anisotropic Network Models (GNM/ANM), Perturbation Response Scanning
     (PRS), dynamic-covariance-weighted Brandes betweenness centrality, and static
     apo cavity/SASA geometry; plus:
       - Apo-to-holo ANM-20 oracle conformational opening & steric clash clearance
       - AlloBench long-range allosteric coupling vs distance-matched decoys
       - PTP1B (1BZJ->1T49) experimental relay recovery (F1)
       - Rayleigh/Loewner monotonicity check for activator vs inhibitor directionality

Run:
  python eval_bio0003_enm_allostery.py [--cache-dir <dir>]
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import ast
import csv
import hashlib
import heapq
import json
import math
import pathlib
import random
import shlex
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import MMCIFParser, PDBIO
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Residue import Residue
from Bio.PDB.SASA import ShrakeRupley

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
USER_AGENT = "unsolved-science-bio0003-repro/1.0"

PINNED_DATASETS = {
    "dataset.json": {
        "url": "https://osf.io/download/ta2ju/",
        "sha256": "79519369a1d32b63efd86b907013cacb5e02a68e4d711cdde20a23cdfe16ba7c",
    },
    "folds.json": {
        "url": "https://osf.io/download/5s93p/",
        "sha256": "ced97a50b55504007216165167a1b3995312434ee50f7f93f8728fca3c6ac67d",
    },
    "AlloBench.csv": {
        "url": "https://raw.githubusercontent.com/djmaity/allobench/main/AlloBench.csv",
        "sha256": "89d5a5971007cf14f50f874d952756ac0745d32af67e39c04bdb0105f2900acd",
    },
}

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_IDX = {a: i for i, a in enumerate(AA_LIST)}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
FLEX_SCALE = {
    "A": 0.984, "R": 1.008, "N": 1.048, "D": 1.068, "C": 0.906,
    "Q": 1.037, "E": 1.094, "G": 1.031, "H": 0.950, "I": 0.927,
    "L": 0.935, "K": 1.102, "M": 0.952, "F": 0.915, "P": 1.049,
    "S": 1.046, "T": 0.997, "W": 0.904, "Y": 0.929, "V": 0.931,
}
BULK_SCALE = {
    "A": 11.50, "R": 14.28, "N": 12.82, "D": 11.68, "C": 13.46,
    "Q": 14.45, "E": 13.57, "G": 3.40, "H": 13.69, "I": 21.40,
    "L": 21.40, "K": 15.71, "M": 16.25, "F": 19.80, "P": 17.43,
    "S": 9.47, "T": 15.77, "W": 21.67, "Y": 18.03, "V": 21.57,
}
CHARGE_SCALE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.25}
AROM_SCALE = {"F": 1.0, "W": 1.0, "Y": 1.0, "H": 0.5}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_file(dest: pathlib.Path, url: str, expected_sha256: str | None = None) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    if expected_sha256 is not None:
        got = sha256_file(dest)
        if got != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {got}")
    return dest


def fetch_cifs(pdb_ids: list[str], cif_dir: pathlib.Path) -> None:
    cif_dir.mkdir(parents=True, exist_ok=True)
    missing = [p for p in sorted(set(pdb_ids)) if not (cif_dir / f"{p.lower()}.cif").is_file()]
    if not missing:
        return

    def _dl(pid: str) -> None:
        ensure_file(cif_dir / f"{pid.lower()}.cif", f"https://files.rcsb.org/download/{pid.upper()}.cif")

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_dl, missing))


def parse_single_chain_cif(cif_path: pathlib.Path, target_chain: str) -> Chain:
    cols: list[str] = []
    in_loop = False
    atom_site = False
    col_idx: dict[str, int] = {}
    residues: dict[tuple[str, int, str], Residue] = {}
    chain = Chain(target_chain)

    with cif_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            if s == "loop_":
                in_loop = True
                atom_site = False
                cols = []
                continue
            if in_loop and s.startswith("_atom_site."):
                atom_site = True
                cols.append(s)
                continue
            if atom_site:
                if s.startswith("_") or s == "#":
                    break
                if not col_idx:
                    col_idx = {name: i for i, name in enumerate(cols)}
                parts = s.split() if ("'" not in s and '"' not in s) else shlex.split(s)
                if len(parts) < len(cols):
                    continue
                if parts[col_idx["_atom_site.group_PDB"]] != "ATOM":
                    continue
                if "_atom_site.pdbx_PDB_model_num" in col_idx:
                    if parts[col_idx["_atom_site.pdbx_PDB_model_num"]] not in ("1", ".", "?"):
                        continue
                if parts[col_idx["_atom_site.auth_asym_id"]] != target_chain:
                    continue
                if parts[col_idx["_atom_site.label_alt_id"]] not in (".", "?", "A"):
                    continue
                elem = parts[col_idx["_atom_site.type_symbol"]]
                if elem == "H":
                    continue
                if parts[col_idx["_atom_site.pdbx_PDB_ins_code"]] not in (".", "?"):
                    continue
                comp = (
                    parts[col_idx["_atom_site.auth_comp_id"]]
                    if "_atom_site.auth_comp_id" in col_idx
                    else parts[col_idx["_atom_site.label_comp_id"]]
                )
                if comp not in AA3_TO_1:
                    continue
                resseq = int(parts[col_idx["_atom_site.auth_seq_id"]])
                atom_name = parts[col_idx["_atom_site.label_atom_id"]].strip('"')
                xyz = np.array([
                    float(parts[col_idx["_atom_site.Cartn_x"]]),
                    float(parts[col_idx["_atom_site.Cartn_y"]]),
                    float(parts[col_idx["_atom_site.Cartn_z"]]),
                ], dtype=np.float32)
                occ = float(parts[col_idx["_atom_site.occupancy"]]) if "_atom_site.occupancy" in col_idx else 1.0
                bf = float(parts[col_idx["_atom_site.B_iso_or_equiv"]]) if "_atom_site.B_iso_or_equiv" in col_idx else 20.0
                rid = (" ", resseq, " ")
                if rid not in residues:
                    res = Residue(rid, comp, 0)
                    chain.add(res)
                    residues[rid] = res
                else:
                    res = residues[rid]
                if atom_name not in res:
                    res.add(Atom(atom_name, xyz, bf, occ, " ", f" {atom_name:<3s}"[:4], len(res) + 1, element=elem))
    return chain


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    n = len(s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return (float(ranks[y == 1].sum()) - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    prec = tp / (tp + fp)
    rec = tp / n_pos
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def binary_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((y == 1) & (yhat == 1)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    tn = int(np.sum((y == 0) & (yhat == 0)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    acc = (tp + tn) / max(len(y), 1)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "mcc": round(mcc, 4), "acc": round(acc, 4)}


def sequence_features(seq: str) -> np.ndarray:
    n = len(seq)
    aa_oh = np.zeros((n, 20), dtype=np.float64)
    kd = np.zeros(n, dtype=np.float64)
    fl = np.zeros(n, dtype=np.float64)
    bk = np.zeros(n, dtype=np.float64)
    ch = np.zeros(n, dtype=np.float64)
    ar = np.zeros(n, dtype=np.float64)
    for i, a in enumerate(seq):
        if a in AA_IDX:
            aa_oh[i, AA_IDX[a]] = 1.0
        kd[i] = KD_HYDRO.get(a, 0.0) / 4.5
        fl[i] = (FLEX_SCALE.get(a, 1.0) - 1.0) * 10.0
        bk[i] = (BULK_SCALE.get(a, 15.0) - 15.0) / 5.0
        ch[i] = CHARGE_SCALE.get(a, 0.0)
        ar[i] = AROM_SCALE.get(a, 0.0)
    cols = [aa_oh, kd[:, None], fl[:, None], bk[:, None], ch[:, None], ar[:, None]]
    base_props = np.column_stack([kd, fl, bk, ch, ar])
    for w in (3, 7, 15):
        pad = np.pad(base_props, ((w, w), (0, 0)), mode="edge")
        csum = np.cumsum(np.vstack([np.zeros((1, 5)), pad]), axis=0)
        win_mean = (csum[2 * w + 1 :] - csum[: -2 * w - 1]) / (2 * w + 1)
        csq = np.cumsum(np.vstack([np.zeros((1, 5)), pad ** 2]), axis=0)
        win_var = np.maximum(0.0, (csq[2 * w + 1 :] - csq[: -2 * w - 1]) / (2 * w + 1) - win_mean ** 2)
        cols.extend([win_mean, np.sqrt(win_var)])
    w = 4
    pad_kd = np.pad(kd, (w, w), mode="edge")
    ang_a = np.deg2rad(100.0 * np.arange(-w, w + 1))
    ang_b = np.deg2rad(160.0 * np.arange(-w, w + 1))
    mu_a = np.zeros(n, dtype=np.float64)
    mu_b = np.zeros(n, dtype=np.float64)
    ent = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sl = pad_kd[i : i + 2 * w + 1]
        mu_a[i] = math.hypot(float(np.dot(sl, np.cos(ang_a))), float(np.dot(sl, np.sin(ang_a)))) / (2 * w + 1)
        mu_b[i] = math.hypot(float(np.dot(sl, np.cos(ang_b))), float(np.dot(sl, np.sin(ang_b)))) / (2 * w + 1)
        sub = seq[max(0, i - 7) : min(n, i + 8)]
        counts: dict[str, int] = {}
        for c in sub:
            counts[c] = counts.get(c, 0) + 1
        L = len(sub)
        ent[i] = -sum((v / L) * math.log2(v / L) for v in counts.values()) / 4.32
    rel_pos = np.linspace(0.0, 1.0, n)
    term_dist = np.minimum(rel_pos, 1.0 - rel_pos)
    log_len = np.full(n, math.log(max(n, 2)))
    cols.append(np.column_stack([mu_a, mu_b, ent, rel_pos, term_dist, log_len]))
    return np.hstack(cols)


def brandes_betweenness(adj: list[list[tuple[int, float]]], n: int) -> np.ndarray:
    cb = np.zeros(n, dtype=np.float64)
    srcs = list(range(n)) if n <= 450 else list(range(0, n, 2))
    for s in srcs:
        S: list[int] = []
        P: list[list[int]] = [[] for _ in range(n)]
        sigma = np.zeros(n, dtype=np.float64)
        sigma[s] = 1.0
        dist = np.full(n, math.inf)
        dist[s] = 0.0
        pq: list[tuple[float, int]] = [(0.0, s)]
        while pq:
            d, v = heapq.heappop(pq)
            if d > dist[v] + 1e-12:
                continue
            S.append(v)
            for w, weight in adj[v]:
                vw_dist = d + weight
                if vw_dist < dist[w] - 1e-12:
                    dist[w] = vw_dist
                    heapq.heappush(pq, (vw_dist, w))
                    sigma[w] = sigma[v]
                    P[w] = [v]
                elif abs(vw_dist - dist[w]) <= 1e-12:
                    sigma[w] += sigma[v]
                    P[w].append(v)
        delta = np.zeros(n, dtype=np.float64)
        while S:
            w = S.pop()
            for v in P[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    scale = (n / len(srcs)) / max(1.0, (n - 1) * (n - 2))
    return cb * scale


def process_one(args: tuple[str, list[dict[str, Any]], str]) -> dict[str, Any] | None:
    pdb_id, entries, cif_dir_str = args
    chain_id = entries[0]["apo_chain"]
    if "-" in chain_id or "_" in chain_id:
        return None
    cif_path = pathlib.Path(cif_dir_str) / f"{pdb_id.lower()}.cif"
    chain = parse_single_chain_cif(cif_path, chain_id)
    res_list = [r for r in chain if is_aa(r, standard=True) and "CA" in r]
    n = len(res_list)
    if n < 30 or n > 650:
        return None
    sr = ShrakeRupley()
    sr.compute(chain, level="R")

    res_ids = [f"{chain_id}_{r.id[1]}" for r in res_list]
    seq = "".join(AA3_TO_1.get(r.get_resname().strip(), "X") for r in res_list)
    pocket_union = {x for h in entries for x in h["apo_pocket_selection"]}
    main_holos = [h for h in entries if h.get("is_main_holo_structure")]
    main_pocket = set(main_holos[0]["apo_pocket_selection"]) if main_holos else pocket_union
    y_union = np.array([1 if rid in pocket_union else 0 for rid in res_ids], dtype=np.int64)
    y_main = np.array([1 if rid in main_pocket else 0 for rid in res_ids], dtype=np.int64)
    if y_union.sum() == 0:
        return None

    ca = np.array([r["CA"].get_coord() for r in res_list], dtype=np.float64)
    cb = np.array([r["CB"].get_coord() if "CB" in r else r["CA"].get_coord() for r in res_list], dtype=np.float64)
    bf = np.array([float(r["CA"].get_bfactor()) for r in res_list], dtype=np.float64)
    bf_norm = (bf - bf.mean()) / max(float(bf.std()), 1e-6)
    sasa = np.array([float(getattr(r, "sasa", 0.0)) for r in res_list], dtype=np.float64)
    rsa = np.array([min(1.5, s / MAX_ASA.get(a, 180.0)) for s, a in zip(sasa, seq)], dtype=np.float64)

    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    dist = np.sqrt(np.maximum(dist2, 0.0))
    np.fill_diagonal(dist, np.inf)

    n8 = np.sum(dist <= 8.0, axis=1).astype(np.float64)
    n12 = np.sum(dist <= 12.0, axis=1).astype(np.float64)
    n16 = np.sum(dist <= 16.0, axis=1).astype(np.float64)

    ca_cb_vec = cb - ca
    cb_norm = np.linalg.norm(ca_cb_vec, axis=1, keepdims=True)
    u_cacb = np.where(cb_norm > 0.1, ca_cb_vec / np.maximum(cb_norm, 1e-6), 0.0)
    com = ca.mean(axis=0)
    r_com = np.linalg.norm(ca - com[None, :], axis=1)

    hse_up = np.zeros(n, dtype=np.float64)
    hse_down = np.zeros(n, dtype=np.float64)
    asym12 = np.zeros(n, dtype=np.float64)
    concavity = np.zeros(n, dtype=np.float64)
    nbr_hydro = np.zeros(n, dtype=np.float64)
    nbr_rsa = np.zeros(n, dtype=np.float64)
    kd_arr = np.array([KD_HYDRO.get(a, 0.0) / 4.5 for a in seq], dtype=np.float64)

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    ico = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    ico /= np.linalg.norm(ico, axis=1, keepdims=True)
    probe_pts = np.vstack([3.4 * ico, 4.6 * ico])
    all_heavy = np.vstack([
        np.array([a.get_coord() for a in r.get_atoms() if a.element != "H"], dtype=np.float64)
        for r in res_list
    ])

    pocket_probe_score = np.zeros(n, dtype=np.float64)
    for i in range(n):
        m12 = dist[i] <= 12.0
        if np.any(m12):
            vecs = (ca[m12] - ca[i]) / dist[i, m12, None]
            asym12[i] = float(np.linalg.norm(vecs.mean(axis=0)))
            concavity[i] = float(r_com[m12].mean() - r_com[i])
            nbr_hydro[i] = float(kd_arr[m12].mean())
            nbr_rsa[i] = float(rsa[m12].mean())
            if cb_norm[i, 0] > 0.1:
                dots = vecs @ u_cacb[i]
                hse_up[i] = float(np.sum(dots >= 0.0))
                hse_down[i] = float(np.sum(dots < 0.0))
            else:
                hse_up[i] = 0.5 * n12[i]
                hse_down[i] = 0.5 * n12[i]
        p_abs = cb[i][None, :] + probe_pts
        near_h = all_heavy[np.sum((all_heavy - cb[i][None, :]) ** 2, axis=1) <= 144.0]
        if len(near_h) > 0:
            d_ph = np.sqrt(np.sum((p_abs[:, None, :] - near_h[None, :, :]) ** 2, axis=-1))
            free = np.min(d_ph, axis=1) >= 2.4
            d_pca = np.sqrt(np.sum((p_abs[:, None, :] - ca[None, :, :]) ** 2, axis=-1))
            enclosed = np.sum(d_pca <= 9.0, axis=1) >= 5
            pocket_probe_score[i] = float(np.mean(free & enclosed))

    hse_ratio = (hse_down - hse_up) / np.maximum(n12, 1.0)
    static_geom = np.column_stack([
        rsa, n8 / 15.0, n12 / 30.0, n16 / 50.0,
        hse_up / 15.0, hse_down / 15.0, hse_ratio,
        asym12, concavity / 5.0, nbr_hydro, nbr_rsa,
        pocket_probe_score, bf_norm,
    ])

    adj_gnm = ((dist > 0.1) & (dist <= 7.5)).astype(np.float64)
    K_gnm = -adj_gnm
    np.fill_diagonal(K_gnm, adj_gnm.sum(axis=1))
    g_evals, g_evecs = np.linalg.eigh(K_gnm)
    pos_idx = np.where(g_evals > 1e-6)[0]
    g_lam = g_evals[pos_idx]
    g_V = g_evecs[:, pos_idx]
    G_pinv = (g_V / g_lam[None, :]) @ g_V.T
    g_diag = np.maximum(np.diag(G_pinv), 1e-9)
    C_gnm = G_pinv / np.sqrt(np.outer(g_diag, g_diag))

    gnm_msf_all = g_diag / max(float(g_diag.mean()), 1e-9)
    k_slow_g = min(5, len(g_lam))
    gnm_msf_slow = np.sum((g_V[:, :k_slow_g] ** 2) / g_lam[:k_slow_g][None, :], axis=1)
    gnm_msf_slow /= max(float(gnm_msf_slow.mean()), 1e-9)
    k_fast_g = max(1, len(g_lam) // 10)
    gnm_msf_fast = np.sum(g_V[:, -k_fast_g:] ** 2, axis=1)
    gnm_msf_fast /= max(float(gnm_msf_fast.mean()), 1e-9)

    gnm_hinge = np.zeros(n, dtype=np.float64)
    for m in range(min(3, len(g_lam))):
        v_m = g_V[:, m]
        dv = np.abs(v_m[:, None] - v_m[None, :]) * adj_gnm
        gnm_hinge += dv.sum(axis=1) / np.maximum(adj_gnm.sum(axis=1), 1.0)

    np.fill_diagonal(dist, 0.0)
    mask_anm = (dist > 0.1) & (dist <= 13.0)
    r2_safe = np.where(mask_anm, dist2, 1.0)
    w_anm = np.where(mask_anm, np.exp(-dist2 / 64.0) / r2_safe, 0.0)
    blocks = -w_anm[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    diag_b = -blocks.sum(axis=1)
    idx_n = np.arange(n)
    blocks[idx_n, idx_n] = diag_b
    H = blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)

    a_evals, a_evecs = np.linalg.eigh(H)
    k_modes = min(30, max(1, 3 * n - 6))
    a_lam = a_evals[6 : 6 + k_modes]
    a_V = a_evecs[:, 6 : 6 + k_modes]
    inv_a_lam = np.where(a_lam > 1e-6, 1.0 / a_lam, 0.0)
    V_res = a_V.reshape(n, 3, k_modes)

    anm_msf_10 = np.sum((V_res[:, :, : min(10, k_modes)] ** 2) * inv_a_lam[None, None, : min(10, k_modes)], axis=(1, 2))
    anm_msf_10 /= max(float(anm_msf_10.mean()), 1e-9)
    anm_msf_30 = np.sum((V_res ** 2) * inv_a_lam[None, None, :], axis=(1, 2))
    anm_msf_30 /= max(float(anm_msf_30.mean()), 1e-9)

    anm_rad_strain = np.zeros(n, dtype=np.float64)
    anm_tan_strain = np.zeros(n, dtype=np.float64)
    anm_max_strain = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = np.where((dist[i] > 0.1) & (dist[i] <= 10.0))[0]
        if len(nbrs) == 0:
            continue
        u_ij = diff[i, nbrs] / dist[i, nbrs, None]
        dv = V_res[i, None, :, :] - V_res[nbrs, :, :]
        proj = np.einsum("kd,kdm->km", u_ij, dv)
        tot_sq = np.sum((dv ** 2) * inv_a_lam[None, None, :], axis=(1, 2))
        rad_sq = np.sum((proj ** 2) * inv_a_lam[None, :], axis=1)
        tan_sq = np.maximum(0.0, tot_sq - rad_sq)
        anm_rad_strain[i] = float(rad_sq.mean())
        anm_tan_strain[i] = float(tan_sq.mean())
        anm_max_strain[i] = float(rad_sq.max())

    anm_rad_strain /= max(float(anm_rad_strain.mean()), 1e-9)
    anm_tan_strain /= max(float(anm_tan_strain.mean()), 1e-9)
    anm_max_strain /= max(float(anm_max_strain.mean()), 1e-9)

    V_scaled = (a_V * np.sqrt(inv_a_lam)[None, :]).reshape(n, 3, k_modes)
    G_flat = np.einsum("iam,ian->imn", V_scaled, V_scaled).reshape(n, k_modes * k_modes)
    P_prs = G_flat @ G_flat.T
    long_range = dist > 12.0
    lr_count = np.maximum(long_range.sum(axis=1), 1)
    prs_effector = (P_prs * long_range).sum(axis=1) / lr_count
    prs_effector /= max(float(prs_effector.mean()), 1e-9)
    prs_max_lr = np.where(long_range, P_prs, 0.0).max(axis=1)
    prs_max_lr /= max(float(prs_max_lr.mean()), 1e-9)
    gnm_lr_corr = (np.abs(C_gnm) * long_range).sum(axis=1) / lr_count

    adj_list: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        nbrs = np.where((dist[i] > 0.1) & (dist[i] <= 7.5))[0]
        for j in nbrs:
            w = -math.log(max(0.05, abs(float(C_gnm[i, j]))))
            adj_list[i].append((int(j), w))
    betweenness = brandes_betweenness(adj_list, n)
    bet_norm = betweenness / max(float(betweenness.mean()), 1e-9)

    physics_feats = np.column_stack([
        gnm_msf_all, gnm_msf_slow, gnm_msf_fast, gnm_hinge,
        anm_msf_10, anm_msf_30, anm_rad_strain, anm_tan_strain, anm_max_strain,
        prs_effector, prs_max_lr, gnm_lr_corr, bet_norm,
    ])
    seq_feats = sequence_features(seq)
    return {
        "pdb_id": pdb_id,
        "chain_id": chain_id,
        "uniprot_id": entries[0]["uniprot_id"],
        "seq": seq,
        "ca": ca,
        "y_union": y_union,
        "y_main": y_main,
        "seq_feats": seq_feats,
        "static_geom": static_geom,
        "physics_feats": physics_feats,
        "rsa": rsa,
        "n12": n12,
        "probe": pocket_probe_score,
    }


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 100.0, steps: int = 300):
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mu) / sd
    n, d = Xs.shape
    w = np.zeros(d, dtype=np.float64)
    b = math.log(max(y.mean(), 1e-4) / max(1.0 - y.mean(), 1e-4))
    pos_w = 0.5 / max(y.mean(), 1e-4)
    neg_w = 0.5 / max(1.0 - y.mean(), 1e-4)
    wt = np.where(y == 1, pos_w, neg_w)
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = 0.0
    vb = 0.0
    lr = 0.05
    for t in range(1, steps + 1):
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = wt * (p - y) / n
        gw = Xs.T @ err + (l2 / n) * w
        gb = float(err.sum())
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * (gw ** 2)
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * (gb ** 2)
        w -= lr * (mw / (1.0 - 0.9 ** t)) / (np.sqrt(vw / (1.0 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1.0 - 0.9 ** t)) / (math.sqrt(vb / (1.0 - 0.999 ** t)) + 1e-8)
    return w, b, mu, sd


def predict_logistic(X: np.ndarray, model) -> np.ndarray:
    w, b, mu, sd = model
    return 1.0 / (1.0 + np.exp(-np.clip(((X - mu) / sd) @ w + b, -30.0, 30.0)))


def train_mlp(X: np.ndarray, y: np.ndarray, hidden: int = 32, l2: float = 0.05, steps: int = 350, seed: int = 42):
    rng = np.random.default_rng(seed)
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mu) / sd
    n, d = Xs.shape
    W1 = rng.normal(0.0, math.sqrt(2.0 / d), size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, math.sqrt(1.0 / hidden), size=(hidden,))
    b2 = math.log(max(y.mean(), 1e-4) / max(1.0 - y.mean(), 1e-4))
    pos_w = 0.5 / max(y.mean(), 1e-4)
    neg_w = 0.5 / max(1.0 - y.mean(), 1e-4)
    wt = np.where(y == 1, pos_w, neg_w)

    params: list[Any] = [W1, b1, W2, b2]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    lr = 0.015
    for t in range(1, steps + 1):
        z1 = Xs @ W1 + b1
        h1 = np.maximum(0.0, z1)
        z2 = np.clip(h1 @ W2 + b2, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z2))
        dz2 = wt * (p - y) / n
        gW2 = h1.T @ dz2 + l2 * W2
        gb2 = float(dz2.sum())
        dh1 = dz2[:, None] * W2[None, :]
        dz1 = dh1 * (z1 > 0.0)
        gW1 = Xs.T @ dz1 + l2 * W1
        gb1 = dz1.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2]
        for idx, (param, g) in enumerate(zip(params, grads)):
            m_st[idx] = 0.9 * m_st[idx] + 0.1 * g
            v_st[idx] = 0.999 * v_st[idx] + 0.001 * (g ** 2)
            mh = m_st[idx] / (1.0 - 0.9 ** t)
            vh = v_st[idx] / (1.0 - 0.999 ** t)
            upd = lr * mh / (np.sqrt(vh) + 1e-8)
            if np.ndim(param) == 0:
                params[idx] = param - upd
            else:
                param -= upd
        W1, b1, W2, b2 = params
    return (W1, b1, W2, b2, mu, sd)


def predict_mlp(X: np.ndarray, model) -> np.ndarray:
    W1, b1, W2, b2, mu, sd = model
    h1 = np.maximum(0.0, ((X - mu) / sd) @ W1 + b1)
    return 1.0 / (1.0 + np.exp(-np.clip(h1 @ W2 + b2, -30.0, 30.0)))


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cm, ct = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - cm).T @ (Q - ct))
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
    return R, cm, ct


def load_chain_and_ligand(cif_path: pathlib.Path, chain_id: str, ligand_id: str | None = None):
    parser = MMCIFParser(QUIET=True)
    s = parser.get_structure(cif_path.stem, str(cif_path))
    model = s[0]
    chain = model[chain_id]
    res_map: dict[int, dict[str, Any]] = {}
    for r in chain:
        if is_aa(r, standard=True) and "CA" in r:
            res_map[int(r.id[1])] = {
                "ca": np.array(r["CA"].get_coord(), dtype=np.float64),
                "atoms": np.array([a.get_coord() for a in r.get_atoms() if a.element != "H"], dtype=np.float64),
            }
    lig_atoms: list[np.ndarray] = []
    if ligand_id:
        for ch in model:
            for r in ch:
                if r.get_resname().strip() == ligand_id and r.id[0] != " ":
                    pts = [a.get_coord() for a in r.get_atoms() if a.element != "H"]
                    if pts and (ch.id == chain_id or not lig_atoms):
                        lig_atoms = pts
                        if ch.id == chain_id:
                            break
            if lig_atoms and ch.id == chain_id:
                break
    return res_map, (np.array(lig_atoms, dtype=np.float64) if lig_atoms else np.zeros((0, 3)))


def compute_gnm_anm(ca: np.ndarray):
    n = len(ca)
    diff = ca[:, None, :] - ca[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    dist = np.sqrt(np.maximum(dist2, 0.0))

    adj = ((dist > 0.1) & (dist <= 7.5)).astype(np.float64)
    K = -adj
    np.fill_diagonal(K, adj.sum(axis=1))
    ge, gv = np.linalg.eigh(K)
    pos = np.where(ge > 1e-6)[0]
    G_pinv = (gv[:, pos] / ge[pos][None, :]) @ gv[:, pos].T
    gd = np.maximum(np.diag(G_pinv), 1e-9)
    C_gnm = G_pinv / np.sqrt(np.outer(gd, gd))

    mask = (dist > 0.1) & (dist <= 13.0)
    r2_safe = np.where(mask, dist2, 1.0)
    w = np.where(mask, np.exp(-dist2 / 64.0) / r2_safe, 0.0)
    blocks = -w[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    diag_b = -blocks.sum(axis=1)
    idx = np.arange(n)
    blocks[idx, idx] = diag_b
    H = blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    ae, av = np.linalg.eigh(H)
    k_modes = min(20, max(1, 3 * n - 6))
    a_lam = ae[6 : 6 + k_modes]
    a_V = av[:, 6 : 6 + k_modes]
    inv_lam = np.where(a_lam > 1e-6, 1.0 / a_lam, 0.0)
    V_scaled = (a_V * np.sqrt(inv_lam)[None, :]).reshape(n, 3, k_modes)
    G_flat = np.einsum("iam,ian->imn", V_scaled, V_scaled).reshape(n, k_modes * k_modes)
    P_prs = G_flat @ G_flat.T
    return dist, C_gnm, a_V, P_prs


def shortest_path_nodes(adj: list[list[tuple[int, float]]], srcs: list[int], dsts: set[int]) -> set[int]:
    n = len(adj)
    relay: set[int] = set()
    for s in srcs:
        dist = [math.inf] * n
        prev = [-1] * n
        dist[s] = 0.0
        pq: list[tuple[float, int]] = [(0.0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u] + 1e-12:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v] - 1e-12:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        best_t = min(dsts, key=lambda t: dist[t])
        cur = best_t
        while cur != -1:
            relay.add(cur)
            cur = prev[cur]
    return relay


def main() -> int:
    parser = argparse.ArgumentParser(description="BIO-0003 deterministic evaluation")
    parser.add_argument("--cache-dir", default="", help="Optional cache directory containing meta/ and cifs/")
    args = parser.parse_args()

    out_dir = pathlib.Path(__file__).resolve().parent
    cache_root = pathlib.Path(args.cache_dir) if args.cache_dir else (out_dir / "_cache_bio0003")
    meta_dir = cache_root / "meta" if (cache_root / "meta").is_dir() else cache_root
    cif_dir = cache_root / "cifs"

    t_start = time.perf_counter()
    ds_path = ensure_file(meta_dir / "dataset.json", PINNED_DATASETS["dataset.json"]["url"], PINNED_DATASETS["dataset.json"]["sha256"])
    folds_path = ensure_file(meta_dir / "folds.json", PINNED_DATASETS["folds.json"]["url"], PINNED_DATASETS["folds.json"]["sha256"])
    allo_path = ensure_file(meta_dir / "AlloBench.csv", PINNED_DATASETS["AlloBench.csv"]["url"], PINNED_DATASETS["AlloBench.csv"]["sha256"])

    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    folds = json.loads(folds_path.read_text(encoding="utf-8"))
    allo_rows = list(csv.DictReader(allo_path.open("r", encoding="utf-8")))
    allo_ups = {
        r["pdb_uniprot"]
        for r in allo_rows
        if r.get("active_site_residue") not in ("", "[]") and r.get("allosteric_site_residue") not in ("", "[]")
    }

    single_chain_apos = {
        a
        for a, es in ds.items()
        if len({e["apo_chain"] for e in es}) == 1
        and len({e["uniprot_id"] for e in es}) == 1
        and "-" not in es[0]["uniprot_id"]
    }

    rng = random.Random(RANDOM_SEED)
    train_selected: list[str] = []
    forced_train = {"train-1": ["1vr2"], "train-3": ["1fvr", "7m2g"]}
    for fname in ["train-0", "train-1", "train-2", "train-3"]:
        pool = [a for a in folds[fname] if a in single_chain_apos]
        picked = list(forced_train.get(fname, []))
        rem = sorted(a for a in pool if a not in picked)
        rng.shuffle(rem)
        picked.extend(rem[: 25 - len(picked)])
        train_selected.extend(picked)

    test_pool = [a for a in folds["test"] if a in single_chain_apos]
    test_allo = sorted(a for a in test_pool if ds[a][0]["uniprot_id"] in allo_ups)
    rem_test = sorted(a for a in test_pool if a not in test_allo)
    rng.shuffle(rem_test)
    test_selected = test_allo + rem_test[: 100 - len(test_allo)]

    extra_pdbs = [
        "1t49", "1t48", "2hnp", "1sug", "5qel", "3vey", "4no7",
        "2oh4", "3vhk", "2oo8", "6mwe", "1jwp", "1pzo", "4obe", "6oim", "1nep", "2hka", "1m48",
    ]
    fetch_cifs(train_selected + test_selected + extra_pdbs, cif_dir)

    with ProcessPoolExecutor(max_workers=8) as ex:
        train_raw = [r for r in ex.map(process_one, [(p, ds[p], str(cif_dir)) for p in train_selected]) if r is not None]
        test_raw = [r for r in ex.map(process_one, [(p, ds[p], str(cif_dir)) for p in test_selected]) if r is not None]

    # Strict BLOSUM62 <30% domain-level sequence-identity separation
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    def kmers(s: str) -> set[str]:
        return {s[i : i + 4] for i in range(max(0, len(s) - 3))}

    te_kmers = [(r["pdb_id"], r["seq"], kmers(r["seq"])) for r in test_raw]
    train_data = []
    dropped_homologs = []
    for tr in train_raw:
        tk = kmers(tr["seq"])
        max_id = 0.0
        hit_te = None
        cands = sorted(te_kmers, key=lambda x: len(tk & x[2]) / max(1, len(tk | x[2])), reverse=True)[:5]
        for te_p, te_s, _ in cands:
            if any(c not in aligner.alphabet for c in tr["seq"]) or any(c not in aligner.alphabet for c in te_s):
                continue
            aln = aligner.align(tr["seq"], te_s)[0]
            a1, a2 = aln[0], aln[1]
            matches = sum(1 for c1, c2 in zip(a1, a2) if c1 == c2 and c1 != "-")
            non_gap = sum(1 for c1, c2 in zip(a1, a2) if c1 != "-" and c2 != "-")
            ident = matches / max(len(tr["seq"]), len(te_s))
            if non_gap / max(min(len(tr["seq"]), len(te_s)), 1) >= 0.4 and ident > max_id:
                max_id = ident
                hit_te = te_p
        if max_id >= 0.30:
            dropped_homologs.append({"train": tr["pdb_id"], "test": hit_te, "seq_id": round(max_id, 4)})
        else:
            train_data.append(tr)
    test_data = test_raw

    X_tr_seq = np.vstack([r["seq_feats"] for r in train_data])
    X_te_seq = np.vstack([r["seq_feats"] for r in test_data])
    X_tr_stat = np.vstack([np.hstack([r["static_geom"], r["seq_feats"][:, :25]]) for r in train_data])
    X_te_stat = np.vstack([np.hstack([r["static_geom"], r["seq_feats"][:, :25]]) for r in test_data])
    X_tr_phys = np.vstack([r["physics_feats"] for r in train_data])
    X_te_phys = np.vstack([r["physics_feats"] for r in test_data])
    X_tr_full = np.hstack([X_tr_stat, X_tr_phys, X_tr_seq[:, 25:]])
    X_te_full = np.hstack([X_te_stat, X_te_phys, X_te_seq[:, 25:]])

    y_tr = np.concatenate([r["y_union"] for r in train_data])
    y_te = np.concatenate([r["y_union"] for r in test_data])

    zero_ml = {
        "static_rsa": {"roc_auc": round(roc_auc(y_te, np.concatenate([r["rsa"] for r in test_data])), 4), "pr_auc": round(pr_auc(y_te, np.concatenate([r["rsa"] for r in test_data])), 4)},
        "apo_exposed_neg_n12": {"roc_auc": round(roc_auc(y_te, -np.concatenate([r["n12"] for r in test_data])), 4), "pr_auc": round(pr_auc(y_te, -np.concatenate([r["n12"] for r in test_data])), 4)},
        "apo_cavity_probe": {"roc_auc": round(roc_auc(y_te, np.concatenate([r["probe"] for r in test_data])), 4), "pr_auc": round(pr_auc(y_te, np.concatenate([r["probe"] for r in test_data])), 4)},
    }

    model_reports: dict[str, Any] = {}
    ptp1b_scores: np.ndarray | None = None
    per_target_test: dict[str, Any] = {}
    for name, Xtr, Xte, l2, do_mlp in [
        ("TrackA_SeqOnly_LogReg", X_tr_seq, X_te_seq, 250.0, False),
        ("TrackA_SeqOnly_MLP32", X_tr_seq, X_te_seq, 0.05, True),
        ("Base_StaticGeom_LogReg", X_tr_stat, X_te_stat, 150.0, False),
        ("Base_StaticGeom_MLP32", X_tr_stat, X_te_stat, 0.05, True),
        ("PhysOnly_ENM_PRS_LogReg", X_tr_phys, X_te_phys, 80.0, False),
        ("Full_PhysGeomSeq_LogReg", X_tr_full, X_te_full, 250.0, False),
        ("Full_PhysGeomSeq_MLP32", X_tr_full, X_te_full, 0.05, True),
    ]:
        if do_mlp:
            mdl = train_mlp(Xtr, y_tr, hidden=32, l2=l2, steps=350, seed=RANDOM_SEED)
            p_tr = predict_mlp(Xtr, mdl)
            p_te = predict_mlp(Xte, mdl)
        else:
            mdl = fit_logistic_l2(Xtr, y_tr, l2=l2, steps=300)
            p_tr = predict_logistic(Xtr, mdl)
            p_te = predict_logistic(Xte, mdl)
        best_th, best_mcc = 0.5, -1.0
        for th in np.linspace(0.2, 0.85, 27):
            m = binary_metrics(y_tr, (p_tr >= th).astype(int))["mcc"]
            if m > best_mcc:
                best_mcc, best_th = m, float(th)
        bm_te = binary_metrics(y_te, (p_te >= best_th).astype(int))
        idx = 0
        prot_aucs, prot_dcc = [], []
        for r in test_data:
            L = len(r["y_union"])
            ps = p_te[idx : idx + L]
            ys = r["y_union"]
            idx += L
            if 0 < ys.sum() < L:
                prot_aucs.append(roc_auc(ys, ps))
            ym = r["y_main"]
            dcc_val = None
            if ym.sum() > 0:
                true_cen = r["ca"][ym == 1].mean(axis=0)
                k_top = min(L, max(5, int(ym.sum())))
                pred_cen = r["ca"][np.argsort(-ps)[:k_top]].mean(axis=0)
                dcc_val = float(np.linalg.norm(pred_cen - true_cen))
                prot_dcc.append(dcc_val)
            if name == "Full_PhysGeomSeq_LogReg" and r["pdb_id"] in ("1bzj", "3idh", "1p4o", "6g6y", "7f2m", "1rjb"):
                if r["pdb_id"] == "1bzj":
                    ptp1b_scores = ps
                per_target_test[r["pdb_id"]] = {
                    "uniprot_id": r["uniprot_id"],
                    "residues": L,
                    "pocket_residues": int(ys.sum()),
                    "roc_auc": round(roc_auc(ys, ps), 4),
                    "pr_auc": round(pr_auc(ys, ps), 4),
                    "dcc_a": round(dcc_val, 2) if dcc_val is not None else None,
                }
        model_reports[name] = {
            "train_roc_auc": round(roc_auc(y_tr, p_tr), 4),
            "test_roc_auc": round(roc_auc(y_te, p_te), 4),
            "test_mean_protein_roc_auc": round(float(np.mean(prot_aucs)), 4),
            "test_pr_auc": round(pr_auc(y_te, p_te), 4),
            "train_selected_threshold": round(best_th, 3),
            **bm_te,
            "dcc_le_4a_pct": round(100.0 * float(np.mean(np.array(prot_dcc) <= 4.0)), 2) if prot_dcc else 0.0,
            "dcc_le_8a_pct": round(100.0 * float(np.mean(np.array(prot_dcc) <= 8.0)), 2) if prot_dcc else 0.0,
            "passes_bio0003_auc_0p90": bool(roc_auc(y_te, p_te) > 0.90),
            "passes_bio0003_b1_prauc_0p60": bool(pr_auc(y_te, p_te) >= 0.60),
            "passes_bio0003_b1_mcc_0p50": bool(bm_te["mcc"] >= 0.50),
        }

    # Apo-to-holo ANM-20 oracle opening & steric clearance audit
    pairs = [
        ("PTP1B (T2D, 1BZJ)", "1bzj", "A", "1t49", "A", "892"),
        ("PTP1B (T2D, 2HNP)", "2hnp", "A", "1t49", "A", "892"),
        ("PTP1B (T2D, 1SUG)", "1sug", "A", "1t49", "A", "892"),
        ("PTP1B (T2D, 1BZJ)", "1bzj", "A", "1t48", "A", "BB3"),
        ("PTP1B (T2D, 1BZJ)", "1bzj", "A", "5qel", "A", "JKS"),
        ("Glucokinase (T2D)", "3idh", "A", "3vey", "A", "0H5"),
        ("Glucokinase (T2D)", "3idh", "A", "4no7", "A", "2N8"),
        ("VEGFR2 (Retinal)", "1vr2", "A", "2oh4", "A", "GIG"),
        ("VEGFR2 (Retinal)", "1vr2", "A", "3vhk", "A", "BPK"),
        ("Tie2 (Retinal)", "1fvr", "A", "2oo8", "X", "RAJ"),
        ("Tie2 (Retinal)", "1fvr", "A", "6mwe", "A", "919"),
        ("TEM-1 (Canonical)", "1jwp", "A", "1pzo", "A", "CBT"),
        ("KRAS (Canonical)", "4obe", "A", "6oim", "A", "MOV"),
        ("NPC2 (Canonical)", "1nep", "A", "2hka", "B", "C3S"),
    ]
    opening_audit = []
    for label, apo, ac, holo, hc, lig in pairs:
        amap, _ = load_chain_and_ligand(cif_dir / f"{apo}.cif", ac)
        hmap, hlig = load_chain_and_ligand(cif_dir / f"{holo}.cif", hc, lig)
        common = sorted(set(amap) & set(hmap))
        aca = np.array([amap[r]["ca"] for r in common])
        hca = np.array([hmap[r]["ca"] for r in common])
        R, cm, ct = kabsch(hca, aca)
        hca_al = (hca - cm) @ R.T + ct
        hlig_al = (hlig - cm) @ R.T + ct
        disp = hca_al - aca
        global_rmsd = float(np.sqrt(np.mean(np.sum(disp ** 2, axis=1))))
        pkt_idx = [
            idx for idx, r in enumerate(common)
            if float(np.min(np.linalg.norm(hmap[r]["atoms"][:, None, :] - hlig[None, :, :], axis=-1))) <= 4.5
        ]
        pkt_rmsd = float(np.sqrt(np.mean(np.sum(disp[pkt_idx] ** 2, axis=1)))) if pkt_idx else 0.0
        apo_heavy = np.vstack([amap[r]["atoms"] for r in common])
        d_lig = np.min(np.linalg.norm(apo_heavy[:, None, :] - hlig_al[None, :, :], axis=-1), axis=0)
        n_clash_apo = int(np.sum(d_lig < 2.5))
        _, _, a_V, _ = compute_gnm_anm(aca)
        d_flat = disp.reshape(-1)
        coeffs = a_V.T @ d_flat
        cum_ov = float(np.linalg.norm(coeffs) / max(float(np.linalg.norm(d_flat)), 1e-9))
        disp_anm = (a_V @ coeffs).reshape(len(common), 3)
        apo_shifted = np.vstack([amap[r]["atoms"] + disp_anm[i][None, :] for i, r in enumerate(common)])
        d_lig_anm = np.min(np.linalg.norm(apo_shifted[:, None, :] - hlig_al[None, :, :], axis=-1), axis=0)
        n_clash_anm = int(np.sum(d_lig_anm < 2.5))
        opening_audit.append({
            "target": label,
            "apo": f"{apo}:{ac}",
            "holo": f"{holo}:{hc}",
            "ligand": lig,
            "ligand_heavy_atoms": int(len(hlig)),
            "global_ca_rmsd_a": round(global_rmsd, 3),
            "pocket_ca_rmsd_a": round(pkt_rmsd, 3),
            "apo_clashes_lt_2p5a": n_clash_apo,
            "apo_min_lig_dist_a": round(float(np.min(d_lig)), 3),
            "anm20_subspace_overlap": round(cum_ov, 4),
            "anm20_oracle_clashes_lt_2p5a": n_clash_anm,
            "anm20_oracle_min_lig_dist_a": round(float(np.min(d_lig_anm)), 3),
            "steric_clearance_achieved": bool(n_clash_apo > 0 and n_clash_anm == 0),
        })

    # AlloBench coupling, PTP1B relay F1, and Rayleigh monotonicity directionality audit
    allo_by_up: dict[str, list[dict[str, str]]] = {}
    for row in allo_rows:
        if row["active_site_residue"] not in ("", "[]") and row["allosteric_site_residue"] not in ("", "[]"):
            allo_by_up.setdefault(row["pdb_uniprot"], []).append(row)

    allostery_audit = []
    ptp1b_relay = {}
    for apo in test_allo:
        up = ds[apo][0]["uniprot_id"]
        ac = ds[apo][0]["apo_chain"]
        if "-" in ac or "_" in ac:
            continue
        amap, _ = load_chain_and_ligand(cif_dir / f"{apo}.cif", ac)
        common = sorted(amap)
        if len(common) < 30:
            continue
        ca = np.array([amap[r]["ca"] for r in common])
        idx_by_res = {r: i for i, r in enumerate(common)}
        row0 = allo_by_up[up][0]
        act_idx = [idx_by_res[r] for r in ast.literal_eval(row0["active_site_residue"]) if r in idx_by_res]
        cryp_res = {int(x.split("_")[1]) for h in ds[apo] for x in h["apo_pocket_selection"]}
        cryp_idx = [idx_by_res[r] for r in cryp_res if r in idx_by_res]
        if not act_idx or not cryp_idx:
            continue
        dist, C_gnm, _, P_prs = compute_gnm_anm(ca)
        non_cryp = [i for i in range(len(common)) if i not in set(cryp_idx) and i not in set(act_idx)]
        mean_d = float(np.min(dist[np.ix_(cryp_idx, act_idx)], axis=1).mean())
        d_non_act = np.min(dist[np.ix_(non_cryp, act_idx)], axis=1)
        matched = [non_cryp[k] for k, dd in enumerate(d_non_act) if abs(dd - mean_d) <= 5.0]
        prs_ca = float(P_prs[np.ix_(cryp_idx, act_idx)].mean())
        prs_decoy = float(P_prs[np.ix_(matched, act_idx)].mean()) if matched else 0.0
        gnm_ca = float(np.abs(C_gnm[np.ix_(cryp_idx, act_idx)]).mean())
        gnm_decoy = float(np.abs(C_gnm[np.ix_(matched, act_idx)]).mean()) if matched else 0.0

        # GNM 5x stiffening perturbation on cryptic pocket edges
        adj_base = ((dist > 0.1) & (dist <= 7.5)).astype(np.float64)
        adj_pert = adj_base.copy()
        for i in cryp_idx:
            adj_pert[i, :] *= 5.0
            adj_pert[:, i] *= 5.0
        np.fill_diagonal(adj_pert, 0.0)

        def _msf(A: np.ndarray) -> np.ndarray:
            K = -A
            np.fill_diagonal(K, A.sum(axis=1))
            ge, gv = np.linalg.eigh(K)
            pos = np.where(ge > 1e-6)[0]
            return np.diag((gv[:, pos] / ge[pos][None, :]) @ gv[:, pos].T)

        msf0, msf1 = _msf(adj_base), _msf(adj_pert)
        rel_msf_pct = 100.0 * float((msf1[act_idx].mean() - msf0[act_idx].mean()) / max(msf0[act_idx].mean(), 1e-9))

        allostery_audit.append({
            "apo": f"{apo}:{ac}",
            "uniprot_id": up,
            "modulator_feature": row0["modulator_feature"],
            "mean_allo_to_active_dist_a": round(mean_d, 2),
            "prs_allo_active": round(prs_ca, 5),
            "prs_dist_matched_decoy": round(prs_decoy, 5),
            "prs_beats_decoy": bool(prs_ca > prs_decoy),
            "abs_gnm_corr_allo_active": round(gnm_ca, 4),
            "abs_gnm_corr_decoy": round(gnm_decoy, 4),
            "gnm_stiffening_active_msf_change_pct": round(rel_msf_pct, 3),
        })

        if apo == "1bzj":
            lit_relay = set(range(151, 156)) | set(range(176, 201)) | set(range(214, 223)) | set(range(286, 299))
            lit_idx = {idx_by_res[r] for r in lit_relay if r in idx_by_res}
            bb_res = {int(x.split("_")[1]) for h in ds["1bzj"] if h["holo_pdb_id"] == "1t49" for x in h["apo_pocket_selection"]}
            bb_idx = [idx_by_res[r] for r in bb_res if r in idx_by_res]
            adj_dyn = [[] for _ in range(len(common))]
            adj_euc = [[] for _ in range(len(common))]
            for i in range(len(common)):
                for j in np.where((dist[i] > 0.1) & (dist[i] <= 7.5))[0]:
                    adj_dyn[i].append((int(j), -math.log(max(0.05, abs(float(C_gnm[i, j]))))))
                    adj_euc[i].append((int(j), float(dist[i, j])))
            p_dyn = shortest_path_nodes(adj_dyn, bb_idx, set(act_idx))
            p_euc = shortest_path_nodes(adj_euc, bb_idx, set(act_idx))
            ptp1b_relay = {
                "literature_relay_count": len(lit_idx),
                "dynamic_weighted_path_len": len(p_dyn),
                "dynamic_weighted_relay_f1": round(2 * len(p_dyn & lit_idx) / max(1, len(p_dyn) + len(lit_idx)), 4),
                "euclidean_path_len": len(p_euc),
                "euclidean_relay_f1": round(2 * len(p_euc & lit_idx) / max(1, len(p_euc) + len(lit_idx)), 4),
            }

    # Write verified biological artifacts (.fasta + clean scored apo PTP1B .pdb)
    fasta_targets = [
        ("1bzj", "A", "PTP1B_P18031_T2D_test"),
        ("3idh", "A", "Glucokinase_P35557_T2D_test"),
        ("1p4o", "B", "IGF1R_P08069_test"),
        ("1vr2", "A", "VEGFR2_P35968_Retinal_train1"),
        ("1fvr", "A", "Tie2_Q02763_Retinal_train3"),
        ("1jwp", "A", "TEM1_P62593_Canonical"),
        ("4obe", "A", "KRAS_P01116_Canonical"),
        ("1nep", "A", "NPC2_P79345_Canonical"),
    ]
    fasta_lines = []
    for pid, ch_id, desc in fasta_targets:
        ch_obj = parse_single_chain_cif(cif_dir / f"{pid}.cif", ch_id)
        seq_str = "".join(AA3_TO_1.get(r.get_resname().strip(), "X") for r in ch_obj if is_aa(r, standard=True) and "CA" in r)
        fasta_lines.append(f">{pid.upper()}_{ch_id}|{desc}\n{seq_str}\n")
    fasta_path = out_dir / "diabetes_retinal_cryptic_targets.fasta"
    fasta_path.write_text("".join(fasta_lines), encoding="utf-8")

    # Clean apo 1BZJ chain A PDB with Full_PhysGeomSeq_LogReg score (%) in B-factor column
    parser_cif = MMCIFParser(QUIET=True)
    s_1bzj = parser_cif.get_structure("1bzj", str(cif_dir / "1bzj.cif"))
    m_1bzj = s_1bzj[0]
    for cid in [c.id for c in list(m_1bzj) if c.id != "A"]:
        m_1bzj.detach_child(cid)
    c_1bzj = m_1bzj["A"]
    aa_ids = [r.id for r in list(c_1bzj) if is_aa(r, standard=True) and "CA" in r]
    for rid in [r.id for r in list(c_1bzj) if r.id not in set(aa_ids)]:
        c_1bzj.detach_child(rid)
    if ptp1b_scores is not None and len(ptp1b_scores) == len(aa_ids):
        for rid, sc in zip(aa_ids, ptp1b_scores):
            for at in c_1bzj[rid]:
                at.set_bfactor(round(100.0 * float(sc), 2))
    pdb_out = out_dir / "ptp1b_1bzj_apo_scored.pdb"
    io = PDBIO()
    io.set_structure(s_1bzj)
    io.save(str(pdb_out))

    results = {
        "problem_id": "BIO-0003",
        "random_seed": RANDOM_SEED,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "split_summary": {
            "train_proteins": len(train_data),
            "test_proteins": len(test_data),
            "dropped_train_homologs_ge_30pct_blosum62": dropped_homologs,
            "train_residues": int(len(y_tr)),
            "train_pocket_residues": int(y_tr.sum()),
            "train_prevalence_pct": round(100.0 * float(y_tr.mean()), 2),
            "test_residues": int(len(y_te)),
            "test_pocket_residues": int(y_te.sum()),
            "test_prevalence_pct": round(100.0 * float(y_te.mean()), 2),
        },
        "zero_ml_baselines": zero_ml,
        "cryptic_pocket_models": model_reports,
        "held_out_disease_targets": per_target_test,
        "apo_to_holo_anm20_opening_audit": opening_audit,
        "allobench_allostery_audit": allostery_audit,
        "ptp1b_1bzj_relay_pathway": ptp1b_relay,
        "summary_flags": {
            "best_seq_only_roc_auc": model_reports["TrackA_SeqOnly_LogReg"]["test_roc_auc"],
            "best_enm_geom_roc_auc": model_reports["Full_PhysGeomSeq_LogReg"]["test_roc_auc"],
            "best_enm_geom_pr_auc": model_reports["Full_PhysGeomSeq_LogReg"]["test_pr_auc"],
            "best_enm_geom_mcc": model_reports["Full_PhysGeomSeq_LogReg"]["mcc"],
            "best_dcc_le_4a_pct": model_reports["Full_PhysGeomSeq_LogReg"]["dcc_le_4a_pct"],
            "anm20_oracle_steric_clearance_count": sum(1 for x in opening_audit if x["steric_clearance_achieved"]),
            "anm20_oracle_occluded_pairs_total": sum(1 for x in opening_audit if x["apo_clashes_lt_2p5a"] > 0),
            "prs_beats_decoy_count": sum(1 for x in allostery_audit if x["prs_beats_decoy"]),
            "prs_allostery_targets_total": len(allostery_audit),
            "gnm_stiffening_negative_msf_all_targets": all(x["gnm_stiffening_active_msf_change_pct"] <= 0.0 for x in allostery_audit),
        },
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["summary_flags"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
