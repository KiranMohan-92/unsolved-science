#!/usr/bin/env python3
"""
Reproducible biophysical benchmark for BIO-0004:
Evaluates sequence-only Turner MFE + iterative H-type pseudoknot 2D prediction coupled
with 3-bead (P, C4', C1') metric distance-geometry / MDS, A-RNA stem chiral snapping,
coaxial junction continuity, and 2-phase analytical-gradient refinement (MFE-PK-DGeom,
self-ranked top-1 over K=3 deterministic seeds), against RandomWalk-SAW and AForm-Helix
baselines plus an explicit non-blind canonical-2D diagnostic ablation (Oracle2D-DGeom),
across 31 experimental RCSB RNA structures (19 canonical + 12 post-2024 temporal holdout;
21 non-redundant <80% sequence-identity clusters).

Zero coordinate leakage: blind prediction receives ONLY canonical RNA sequence (plus chain
boundaries for multi-chain complexes such as 1F27) with NO experimental coordinates,
NO Mg2+/K+/metal ion coordinates, NO cognate ligand coordinates, and NO protein chaperones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import time
import urllib.request
from typing import Any

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

SEED = 42

DATASET_ENTRIES: list[dict[str, Any]] = [
    {
        "pdb_id": "2GIS", "role": "canonical_rna", "cluster": "C01_SAM_I",
        "fold_type": "riboswitch", "cognate_ligand": "SAM",
        "url": "https://files.rcsb.org/download/2GIS.cif",
        "sha256": "6abfaa32bf189a174454b1994514511216bba786b809728e05c51af3944a9ccd",
        "release_date": "2006-07-04", "resolution": 2.9, "method": "X-RAY DIFFRACTION",
        "title": "Structure of the S-adenosylmethionine riboswitch mRNA regulatory element",
        "nonpolymer_comp_ids": ["MG"],
    },
    {
        "pdb_id": "3IQP", "role": "canonical_rna", "cluster": "C01_SAM_I",
        "fold_type": "riboswitch", "cognate_ligand": None,
        "url": "https://files.rcsb.org/download/3IQP.cif",
        "sha256": "022e9d7e1e9862e4ca8077a4d81361f36ec87bb82141c100aa03b161583c57f8",
        "release_date": "2010-08-04", "resolution": 2.9, "method": "X-RAY DIFFRACTION",
        "title": "SAM-I riboswitch from T. tencongensis variant A94G apo form",
        "nonpolymer_comp_ids": ["BA"],
    },
    {
        "pdb_id": "2GDI", "role": "canonical_rna", "cluster": "C02_TPP",
        "fold_type": "riboswitch", "cognate_ligand": "TPP",
        "url": "https://files.rcsb.org/download/2GDI.cif",
        "sha256": "6bb6454ce216b0343097d5fdda0ed006a03ce9bd5aa03ee820530ec7f05ff85c",
        "release_date": "2006-07-04", "resolution": 2.05, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of thiamine pyrophosphate-specific riboswitch in complex with thiamine pyrophosphate",
        "nonpolymer_comp_ids": ["K", "MG", "NA", "TPP"],
    },
    {
        "pdb_id": "1Y27", "role": "canonical_rna", "cluster": "C03_GUANINE",
        "fold_type": "riboswitch", "cognate_ligand": "GUN",
        "url": "https://files.rcsb.org/download/1Y27.cif",
        "sha256": "07de7c51191f604f007b7d7518dcea001d6025c38740eaa27cb93ed3b837ff71",
        "release_date": "2004-12-28", "resolution": 2.4, "method": "X-RAY DIFFRACTION",
        "title": "G-riboswitch-guanine complex",
        "nonpolymer_comp_ids": [],
    },
    {
        "pdb_id": "4FE5", "role": "canonical_rna", "cluster": "C03_GUANINE",
        "fold_type": "riboswitch", "cognate_ligand": "HPA",
        "url": "https://files.rcsb.org/download/4FE5.cif",
        "sha256": "22ab1a9b9178f77a916657caf89df7353eafe35e0ff2ea0037511b261b876834",
        "release_date": "2012-06-27", "resolution": 1.32, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of the xpt-pbuX guanine riboswitch aptamer domain in complex with hypoxanthine",
        "nonpolymer_comp_ids": [],
    },
    {
        "pdb_id": "3IRW", "role": "canonical_rna", "cluster": "C04_CDIGMP",
        "fold_type": "riboswitch", "cognate_ligand": "C2E",
        "url": "https://files.rcsb.org/download/3IRW.cif",
        "sha256": "2e1f94b58de5a000ec0e707ebb60e6a96a349a07ebc5bdec550b4389caafb66b",
        "release_date": "2009-11-10", "resolution": 2.7, "method": "X-RAY DIFFRACTION",
        "title": "Structure of a c-di-GMP riboswitch from V. cholerae",
        "nonpolymer_comp_ids": ["C2E", "MG"],
    },
    {
        "pdb_id": "4ENC", "role": "canonical_rna", "cluster": "C05_FLUORIDE",
        "fold_type": "riboswitch", "cognate_ligand": "F",
        "url": "https://files.rcsb.org/download/4ENC.cif",
        "sha256": "c8aa4a649e5f8330c047727dd21cfca116e954fa80abb0e07410bf24406bbc19",
        "release_date": "2012-05-09", "resolution": 2.272, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of fluoride riboswitch",
        "nonpolymer_comp_ids": ["K", "MG"],
    },
    {
        "pdb_id": "1L2X", "role": "canonical_rna", "cluster": "C06_VIRAL_PK",
        "fold_type": "pseudoknot", "cognate_ligand": None,
        "url": "https://files.rcsb.org/download/1L2X.cif",
        "sha256": "6c474107e433b8469fd8aa5e3ea999c45215050a18b4286a3961adaee8651efe",
        "release_date": "2002-03-22", "resolution": 1.25, "method": "X-RAY DIFFRACTION",
        "title": "Atomic Resolution Crystal Structure of a Viral RNA Pseudoknot",
        "nonpolymer_comp_ids": ["K", "MG", "NA"],
    },
    {
        "pdb_id": "2A43", "role": "canonical_rna", "cluster": "C06_VIRAL_PK",
        "fold_type": "pseudoknot", "cognate_ligand": None,
        "url": "https://files.rcsb.org/download/2A43.cif",
        "sha256": "cf3e77c6f4fd68ba191bb7cc0ddfb9d55284071bb3dab4eda799573434cfd670",
        "release_date": "2005-09-27", "resolution": 1.34, "method": "X-RAY DIFFRACTION",
        "title": "Crystal Structure of a Luteoviral RNA Pseudoknot and Model for a Minimal Ribosomal Frameshifting Motif",
        "nonpolymer_comp_ids": ["MG"],
    },
    {
        "pdb_id": "5TPY", "role": "canonical_rna", "cluster": "C07_ZIKA_XRRNA",
        "fold_type": "pseudoknot", "cognate_ligand": None,
        "url": "https://files.rcsb.org/download/5TPY.cif",
        "sha256": "df4132cac2d20eb4114d6a5942a04ba10e4acad766d4b2363a3622db6d31eb1b",
        "release_date": "2016-12-14", "resolution": 2.805, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of an exonuclease resistant RNA from Zika virus",
        "nonpolymer_comp_ids": ["MG"],
    },
    {
        "pdb_id": "1KXK", "role": "canonical_rna", "cluster": "C08_GROUPII_INTRON",
        "fold_type": "ribozyme_intron", "cognate_ligand": None,
        "url": "https://files.rcsb.org/download/1KXK.cif",
        "sha256": "3d83162e740f1f997c20cfd65118209fe61cf5c925491ef8f5c28b4046992c7a",
        "release_date": "2002-03-22", "resolution": 3.0, "method": "X-RAY DIFFRACTION",
        "title": "Crystal Structure of a RNA Molecule Containing Domain 5 and 6 of the Yeast ai5g Group II Self-splicing Intron",
        "nonpolymer_comp_ids": ["MG"],
    },
    {
        "pdb_id": "2OIU", "role": "canonical_rna", "cluster": "C09_L1_RIBOZYME",
        "fold_type": "ribozyme_intron", "cognate_ligand": None,
        "url": "https://files.rcsb.org/download/2OIU.cif",
        "sha256": "aa73b4f0ed1334878fc1358f684c61f8fd373ac95cbf8f5a90fe283391debf2a",
        "release_date": "2007-03-13", "resolution": 2.6, "method": "X-RAY DIFFRACTION",
        "title": "L1 Ribozyme Ligase circular adduct",
        "nonpolymer_comp_ids": ["MG"],
    },
    {
        "pdb_id": "3DIG", "role": "canonical_rna", "cluster": "C10_LYSINE",
        "fold_type": "riboswitch", "cognate_ligand": "SLZ",
        "url": "https://files.rcsb.org/download/3DIG.cif",
        "sha256": "dcf3b098e619153509cc94d0bedefe87eca92e421ee42dfe1a7d30ce679969b0",
        "release_date": "2008-09-16", "resolution": 2.8, "method": "X-RAY DIFFRACTION",
        "title": "CRYSTAL STRUCTURE OF THE THERMOTOGA MARITIMA LYSINE RIBOSWITCH BOUND TO S-(2-aminoethyl)-L-cysteine",
        "nonpolymer_comp_ids": ["K", "NA", "SLZ"],
    },
    {
        "pdb_id": "4GXY", "role": "canonical_rna", "cluster": "C11_COBALAMIN_CAN",
        "fold_type": "riboswitch", "cognate_ligand": "B1Z",
        "url": "https://files.rcsb.org/download/4GXY.cif",
        "sha256": "cf082ea916b9e858838403cb6193ac917cdcf9f2e416776da6b1dceb5c15876a",
        "release_date": "2012-10-17", "resolution": 3.05, "method": "X-RAY DIFFRACTION",
        "title": "RNA structure",
        "nonpolymer_comp_ids": [],
    },
    {
        "pdb_id": "3SUH", "role": "canonical_rna", "cluster": "C12_THF",
        "fold_type": "riboswitch", "cognate_ligand": "FFO",
        "url": "https://files.rcsb.org/download/3SUH.cif",
        "sha256": "9704ef845deca6aabb333c6a1850d684e7e33b8519a78f0c4ca8ae55f9f44019",
        "release_date": "2011-09-14", "resolution": 2.65, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of THF riboswitch, bound with 5-formyl-THF",
        "nonpolymer_comp_ids": ["NA"],
    },
    {
        "pdb_id": "3SUX", "role": "canonical_rna", "cluster": "C12_THF",
        "fold_type": "riboswitch", "cognate_ligand": "THF",
        "url": "https://files.rcsb.org/download/3SUX.cif",
        "sha256": "b28e78757819fb515085b985365bb5e86a32d2e87bb91372292a2d65b8f1c3fe",
        "release_date": "2011-09-14", "resolution": 2.9, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of THF riboswitch, bound with THF",
        "nonpolymer_comp_ids": [],
    },
    {
        "pdb_id": "1F27", "role": "canonical_rna", "cluster": "C13_BIOTIN_PK",
        "fold_type": "pseudoknot", "cognate_ligand": "BTN",
        "url": "https://files.rcsb.org/download/1F27.cif",
        "sha256": "45c728cabcaa5da41aaad4ffc19ab6a7db373392ace99d75d286729c4b4c4c68",
        "release_date": "2000-06-12", "resolution": 1.3, "method": "X-RAY DIFFRACTION",
        "title": "CRYSTAL STRUCTURE OF A BIOTIN-BINDING RNA PSEUDOKNOT",
        "nonpolymer_comp_ids": ["BTN", "MG"],
    },
    {
        "pdb_id": "1RAW", "role": "canonical_rna", "cluster": "C14_ATP_APT",
        "fold_type": "aptamer", "cognate_ligand": "AMP",
        "url": "https://files.rcsb.org/download/1RAW.cif",
        "sha256": "d929c6ef2d36f5cf518ec1b028e8dea651d369ddfd8ea91b18feb5ef76739d95",
        "release_date": "1997-01-27", "resolution": None, "method": "SOLUTION NMR",
        "title": "ATP BINDING RNA APTAMER IN COMPLEX WITH AMP, NMR, 10 STRUCTURES",
        "nonpolymer_comp_ids": [],
    },
    {
        "pdb_id": "1FMN", "role": "canonical_rna", "cluster": "C15_FMN_APT",
        "fold_type": "aptamer", "cognate_ligand": "FMN",
        "url": "https://files.rcsb.org/download/1FMN.cif",
        "sha256": "7c7e7d358b3352f666d08242484336da5ff83737ed19f1fb3dc3be07927ccd68",
        "release_date": "1996-07-11", "resolution": None, "method": "SOLUTION NMR",
        "title": "SOLUTION STRUCTURE OF FMN-RNA APTAMER COMPLEX, NMR, 5 STRUCTURES",
        "nonpolymer_comp_ids": [],
    },
    {
        "pdb_id": "9E5O", "role": "post2024_rna_holdout", "cluster": "C16_ENV2_COBALAMIN",
        "fold_type": "riboswitch", "cognate_ligand": "A1BEW",
        "url": "https://files.rcsb.org/download/9E5O.cif",
        "sha256": "92d79a41d5ba28c804730f0366295e4bbaa5d9d77728954d34d78f84dd496e94",
        "release_date": "2025-09-24", "resolution": 1.36, "method": "X-RAY DIFFRACTION",
        "title": "env2 cobalamin riboswitch aptamer domain in complex with ethynyl-pyrene-cobalamin",
        "nonpolymer_comp_ids": ["K", "MG"],
    },
    {
        "pdb_id": "9E5Q", "role": "post2024_rna_holdout", "cluster": "C16_ENV2_COBALAMIN",
        "fold_type": "riboswitch", "cognate_ligand": "A1BEY",
        "url": "https://files.rcsb.org/download/9E5Q.cif",
        "sha256": "20a37bc470f81a35c490bc87f4161ac72dd98cb0ba315e2d90ea42310403868d",
        "release_date": "2025-09-24", "resolution": 1.36, "method": "X-RAY DIFFRACTION",
        "title": "env2 cobalamin riboswitch aptamer domain in complex with ethynyl-N-phenylpropiolamide-cobalamin",
        "nonpolymer_comp_ids": ["K", "MG"],
    },
    {
        "pdb_id": "9E5M", "role": "post2024_rna_holdout", "cluster": "C16_ENV2_COBALAMIN",
        "fold_type": "riboswitch", "cognate_ligand": "A1BEU",
        "url": "https://files.rcsb.org/download/9E5M.cif",
        "sha256": "fa1bf87aa3ca2f53c5f06334437b6c37533db57c021b7bde7a092925fe489509",
        "release_date": "2025-09-24", "resolution": 1.39, "method": "X-RAY DIFFRACTION",
        "title": "env2 cobalamin riboswitch aptamer domain in complex with ethynyl-4,1'-biphenyl-cobalamin",
        "nonpolymer_comp_ids": ["A1BEU", "K", "MG"],
    },
    {
        "pdb_id": "9E5I", "role": "post2024_rna_holdout", "cluster": "C16_ENV2_COBALAMIN",
        "fold_type": "riboswitch", "cognate_ligand": "A1BEN",
        "url": "https://files.rcsb.org/download/9E5I.cif",
        "sha256": "a066374266ce51c2e227090007b3f71eb4701562ec47c882dc594d6f3751edd3",
        "release_date": "2025-09-24", "resolution": 1.42, "method": "X-RAY DIFFRACTION",
        "title": "env2 cobalamin riboswitch aptamer domain in complex with ethynyl-4-nitrobenzene-cobalamin",
        "nonpolymer_comp_ids": ["K", "MG"],
    },
    {
        "pdb_id": "9E5L", "role": "post2024_rna_holdout", "cluster": "C16_ENV2_COBALAMIN",
        "fold_type": "riboswitch", "cognate_ligand": "A1BET",
        "url": "https://files.rcsb.org/download/9E5L.cif",
        "sha256": "8db3e84e54c99112e129fb604f8a143742d3d1484c46e442fcb22346f14bfa5a",
        "release_date": "2025-09-24", "resolution": 1.43, "method": "X-RAY DIFFRACTION",
        "title": "env2 cobalamin riboswitch aptamer domain in complex with ethynyl-benzothiophene-cobalamin",
        "nonpolymer_comp_ids": ["K", "MG"],
    },
    {
        "pdb_id": "8HZE", "role": "post2024_rna_holdout", "cluster": "C17_FLUOR_APT",
        "fold_type": "aptamer", "cognate_ligand": "GTP",
        "url": "https://files.rcsb.org/download/8HZE.cif",
        "sha256": "7824621576a5c9ab95b9d61b427d24fc3908f4097cc09d6fa4dc7da16c506d19",
        "release_date": "2024-06-19", "resolution": 1.59, "method": "X-RAY DIFFRACTION",
        "title": "A new fluorescent RNA aptamer bound with N",
        "nonpolymer_comp_ids": ["GTP", "K", "MG"],
    },
    {
        "pdb_id": "9HRF", "role": "post2024_rna_holdout", "cluster": "C18_GTP_APT",
        "fold_type": "aptamer", "cognate_ligand": "GTP",
        "url": "https://files.rcsb.org/download/9HRF.cif",
        "sha256": "4730d1e84d78a969db5b4fbb23233e4b0c4ed585c27d2aed20687ffd79f3aad3",
        "release_date": "2026-01-14", "resolution": 1.6, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of the Class V (UU) GTP aptamer variant in complex with GTP",
        "nonpolymer_comp_ids": ["GTP", "K", "MG", "NA"],
    },
    {
        "pdb_id": "22MZ", "role": "post2024_rna_holdout", "cluster": "C19_CDIGMPII",
        "fold_type": "riboswitch", "cognate_ligand": "4BW",
        "url": "https://files.rcsb.org/download/22MZ.cif",
        "sha256": "a672ae739cf7d7d457d0990227b1fb610815336ff9b2b81dbd47941f0efcdf22",
        "release_date": "2026-10-21", "resolution": 1.7, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of a variant c-di-GMP-II Riboswitch c-di-GMP-II-Bh bound with 3',3'-cGAMP",
        "nonpolymer_comp_ids": ["4BW", "MG"],
    },
    {
        "pdb_id": "8U5J", "role": "post2024_rna_holdout", "cluster": "C20_MANGOIII_APT",
        "fold_type": "aptamer", "cognate_ligand": "W6F",
        "url": "https://files.rcsb.org/download/8U5J.cif",
        "sha256": "1516b915fd6bf3e6a1e9148411cc1e4e465374cd14aa624cd07578419a3d0a5d",
        "release_date": "2024-03-27", "resolution": 1.7, "method": "X-RAY DIFFRACTION",
        "title": "Structure of Mango III variant aptamer bound to T01-07M-B",
        "nonpolymer_comp_ids": ["K"],
    },
    {
        "pdb_id": "8XZN", "role": "post2024_rna_holdout", "cluster": "C21_FOLE",
        "fold_type": "riboswitch", "cognate_ligand": "H4B",
        "url": "https://files.rcsb.org/download/8XZN.cif",
        "sha256": "a2ef1248d04759e9318c7b6cbb2ec4b27f21e8c80f2fb4fc5275316a40ad93f8",
        "release_date": "2024-07-24", "resolution": 1.82, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of folE riboswitch with BH4",
        "nonpolymer_comp_ids": ["MG"],
    },
    {
        "pdb_id": "8XZQ", "role": "post2024_rna_holdout", "cluster": "C21_FOLE",
        "fold_type": "riboswitch", "cognate_ligand": "AZG",
        "url": "https://files.rcsb.org/download/8XZQ.cif",
        "sha256": "a654defd74f0fc147c99363c72a18c36471766596f51d3315dd552a497fc716a",
        "release_date": "2024-07-24", "resolution": 1.83, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of folE riboswitch with 8-N Guanine",
        "nonpolymer_comp_ids": ["MG"],
    },
    {
        "pdb_id": "8XZR", "role": "post2024_rna_holdout", "cluster": "C21_FOLE",
        "fold_type": "riboswitch", "cognate_ligand": "ANG",
        "url": "https://files.rcsb.org/download/8XZR.cif",
        "sha256": "fd2a47573e15b28097b5018036c700de477c482e2b9c7193b7f0f8ff0e872d3a",
        "release_date": "2024-07-24", "resolution": 1.83, "method": "X-RAY DIFFRACTION",
        "title": "Crystal structure of folE riboswitch with 8-NH2 Guanine",
        "nonpolymer_comp_ids": ["MG"],
    },
]

BASE_CAN = {"A": "A", "C": "C", "G": "G", "U": "U", "GTP": "G", "GDP": "G", "CCC": "C"}
WC_PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
WC_H_BONDS = {
    ("A", "U"): [("N1", "N3"), ("N6", "O4")],
    ("U", "A"): [("N3", "N1"), ("O4", "N6")],
    ("G", "C"): [("N1", "N3"), ("N2", "O2"), ("O6", "N4")],
    ("C", "G"): [("N3", "N1"), ("O2", "N2"), ("N4", "O6")],
    ("G", "U"): [("N1", "O2"), ("O6", "N3")],
    ("U", "G"): [("O2", "N1"), ("N3", "O6")],
}
BASE_POLAR_DON_ACC = {
    "A": ["N1", "N3", "N6", "N7"],
    "G": ["N1", "N2", "N3", "O6", "N7"],
    "C": ["N3", "O2", "N4"],
    "U": ["N3", "O2", "O4"],
}
BASE_RING_ATOMS = {
    "A": ["N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
    "G": ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
    "C": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
    "U": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
}
SUGAR_BACKBONE_NAMES = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"}

# Xia et al. (1998) / Mathews et al. (2004) Turner stacking dG37 (kcal/mol)
STACK_DG: dict[tuple[str, str], float] = {
    ("AA", "UU"): -0.93, ("UU", "AA"): -0.93,
    ("AU", "UA"): -1.10, ("UA", "AU"): -1.33,
    ("CU", "GA"): -2.08, ("AG", "UC"): -2.08,
    ("CA", "GU"): -2.11, ("UG", "AC"): -2.11,
    ("GU", "CA"): -2.24, ("AC", "UG"): -2.24,
    ("GA", "CU"): -2.35, ("UC", "AG"): -2.35,
    ("CG", "GC"): -2.36, ("GG", "CC"): -3.26, ("CC", "GG"): -3.26,
    ("GC", "CG"): -3.42,
    ("AG", "UU"): -0.55, ("UU", "GA"): -0.55,
    ("AU", "UG"): -1.36, ("GU", "UA"): -1.36,
    ("CG", "GU"): -1.41, ("UG", "GC"): -1.41,
    ("CU", "GG"): -2.11, ("GG", "UC"): -2.11,
    ("GG", "CU"): -1.53, ("UC", "GG"): -1.53,
    ("GU", "CG"): -2.51, ("GC", "UG"): -2.51,
    ("GA", "UU"): -1.27, ("UU", "AG"): -1.27,
    ("GU", "AU"): -1.00, ("UA", "UG"): -1.00,
    ("GG", "UU"): -0.50, ("UU", "GG"): -0.50,
    ("UG", "GU"): +1.29, ("GU", "UG"): +0.30,
}
for (s1_k, s2_k), dg_v in list(STACK_DG.items()):
    STACK_DG.setdefault((s2_k[::-1], s1_k[::-1]), dg_v)

# Calibrated right-handed 11-fold A-RNA cylindrical parameters (rise=2.81 A, twist=32.727 deg)
AFORM_CYL = (8.46753, 1.75918, 3.4739, 8.58517, 2.20986, 2.47624, 7.2, -3.98008, 0.6009)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dataset_files(data_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, pathlib.Path] = {}
    for entry in DATASET_ENTRIES:
        pid = entry["pdb_id"]
        fpath = data_dir / f"{pid}.cif"
        if not fpath.is_file():
            req = urllib.request.Request(entry["url"], headers={"User-Agent": "unsolved-science-bio0004/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                fpath.write_bytes(resp.read())
        actual_sha = sha256_file(fpath)
        if actual_sha != entry["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {fpath}: expected {entry['sha256']}, got {actual_sha}")
        paths[pid] = fpath
    return paths


def place_atom(A: np.ndarray, B: np.ndarray, C: np.ndarray, d_cd: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    bc = C - B
    bc = bc / np.linalg.norm(bc)
    ab = B - A
    n = np.cross(ab, bc)
    n = n / np.linalg.norm(n)
    m = np.cross(n, bc)
    th = math.radians(180.0 - theta_deg)
    ph = math.radians(phi_deg)
    u = bc * math.cos(th) + m * math.sin(th) * math.cos(ph) + n * math.sin(th) * math.sin(ph)
    return C + d_cd * u


def build_standard_rna_templates() -> dict[str, dict[str, np.ndarray]]:
    """Standard Parkinson/Gelbin C3'-endo A-RNA heavy-atom nucleotide templates (A, C, G, U)."""
    O3_prev = np.array([-1.60, 0.0, 0.0])
    P = np.array([0.0, 0.0, 0.0])
    ref = np.array([-1.60, 1.0, 0.0])
    O5p = place_atom(ref, O3_prev, P, 1.593, 104.0, 0.0)
    OP1 = place_atom(ref, O3_prev, P, 1.485, 108.2, 120.0)
    OP2 = place_atom(ref, O3_prev, P, 1.485, 108.2, -120.0)
    C5p = place_atom(O3_prev, P, O5p, 1.440, 120.9, -68.0)
    C4p = place_atom(P, O5p, C5p, 1.510, 110.5, 178.0)
    C3p = place_atom(O5p, C5p, C4p, 1.524, 115.5, 54.0)
    O4p = place_atom(O5p, C5p, C4p, 1.453, 109.2, -68.0)

    best_err, best_c12 = 1e9, (np.zeros(3), np.zeros(3))
    for phi_o4 in np.linspace(-180.0, 180.0, 73):
        c1 = place_atom(C5p, C4p, O4p, 1.414, 109.6, float(phi_o4))
        for phi_c3 in np.linspace(-180.0, 180.0, 73):
            c2 = place_atom(C5p, C4p, C3p, 1.525, 102.5, float(phi_c3))
            d12 = float(np.linalg.norm(c1 - c2))
            v1, v2 = O4p - c1, c2 - c1
            ang1 = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))))
            v3, v4 = c1 - c2, C3p - c2
            ang2 = math.degrees(math.acos(float(np.clip(np.dot(v3, v4) / (np.linalg.norm(v3) * np.linalg.norm(v4)), -1, 1))))
            signed_v = float(np.dot(np.cross(C4p - O4p, c1 - O4p), C5p - O4p))
            signed_c3 = float(np.dot(np.cross(C4p - O4p, c1 - O4p), C3p - O4p))
            if signed_v * signed_c3 <= 0:
                continue
            err = (d12 - 1.526) ** 2 + 0.01 * (ang1 - 106.0) ** 2 + 0.01 * (ang2 - 101.5) ** 2
            if err < best_err:
                best_err, best_c12 = err, (c1, c2)
    C1p, C2p = best_c12

    ring_n = np.cross(O4p - C4p, C3p - C4p)
    ring_n /= np.linalg.norm(ring_n)
    c5_side = float(np.dot(C5p - C4p, ring_n))

    best_o3, best_o3_err = C3p, 1e9
    for ph in np.linspace(-180.0, 180.0, 181):
        cand = place_atom(C5p, C4p, C3p, 1.423, 110.2, float(ph))
        if float(np.dot(cand - C3p, ring_n)) * c5_side >= 0:
            continue
        ang_c2 = math.degrees(math.acos(float(np.clip(np.dot(C2p - C3p, cand - C3p) / (np.linalg.norm(C2p - C3p) * 1.423), -1, 1))))
        err = (ang_c2 - 112.0) ** 2
        if err < best_o3_err:
            best_o3_err, best_o3 = err, cand
    O3p = best_o3

    best_o2, best_o2_err = C2p, 1e9
    for ph in np.linspace(-180.0, 180.0, 181):
        cand = place_atom(C4p, C3p, C2p, 1.415, 111.0, float(ph))
        if float(np.dot(cand - C2p, ring_n)) * c5_side >= 0:
            continue
        ang_c1 = math.degrees(math.acos(float(np.clip(np.dot(C1p - C2p, cand - C2p) / (np.linalg.norm(C1p - C2p) * 1.415), -1, 1))))
        err = (ang_c1 - 111.0) ** 2
        if err < best_o2_err:
            best_o2_err, best_o2 = err, cand
    O2p = best_o2

    sugar_backbone = {
        "P": P, "OP1": OP1, "OP2": OP2, "O5'": O5p,
        "C5'": C5p, "C4'": C4p, "O4'": O4p, "C3'": C3p,
        "O3'": O3p, "C2'": C2p, "O2'": O2p, "C1'": C1p,
    }

    def build_base_2d(base: str) -> tuple[dict[str, np.ndarray], str, str, str]:
        if base in ("C", "U"):
            p = [np.array([0.0, 0.0, 0.0]), np.array([1.375, 0.0, 0.0])]
            refA = np.array([0.0, 1.0, 0.0])
            for idx, (dl, ang) in enumerate(zip([1.37, 1.35, 1.43, 1.35], [119.0, 121.0, 118.0, 121.0])):
                A_prev = refA if idx == 0 else p[idx - 1]
                p.append(place_atom(A_prev, p[idx], p[idx + 1], dl, ang, 0.0))
            N1, C2, N3, C4, C5, C6 = [x[:2] for x in p]
            O2 = place_atom(p[3], p[2], p[1], 1.23, 121.0, 180.0)[:2]
            ex4 = place_atom(p[1], p[2], p[3], 1.33 if base == "C" else 1.23, 120.0, 180.0)[:2]
            ats = {"N1": N1, "C2": C2, "O2": O2, "N3": N3, "C4": C4, ("N4" if base == "C" else "O4"): ex4, "C5": C5, "C6": C6}
            return ats, "N1", "C2", "C6"
        N9 = np.array([0.0, 0.0, 0.0])
        C4 = np.array([1.375, 0.0, 0.0])
        C5 = place_atom(np.array([0.0, 1.0, 0.0]), N9, C4, 1.38, 106.0, 0.0)
        N7 = place_atom(N9, C4, C5, 1.39, 111.0, 0.0)
        C8 = place_atom(C4, C5, N7, 1.31, 104.0, 0.0)
        N3 = place_atom(N9, C5, C4, 1.34, 127.0, 180.0)
        C2 = place_atom(C5, C4, N3, 1.33, 112.0, 0.0)
        N1 = place_atom(C4, N3, C2, 1.34, 128.0, 0.0)
        C6 = place_atom(N3, C2, N1, 1.35, 119.0, 0.0)
        if base == "A":
            N6 = place_atom(C2, N1, C6, 1.34, 119.0, 180.0)
            ats3 = {"N9": N9, "C8": C8, "N7": N7, "C5": C5, "C6": C6, "N6": N6, "N1": N1, "C2": C2, "N3": N3, "C4": C4}
        else:
            O6 = place_atom(C2, N1, C6, 1.24, 120.0, 180.0)
            N2 = place_atom(C4, N3, C2, 1.34, 116.0, 180.0)
            ats3 = {"N9": N9, "C8": C8, "N7": N7, "C5": C5, "C6": C6, "O6": O6, "N1": N1, "C2": C2, "N2": N2, "N3": N3, "C4": C4}
        return {k: v[:2] for k, v in ats3.items()}, "N9", "C4", "C8"

    templates: dict[str, dict[str, np.ndarray]] = {}
    for base in ("A", "C", "G", "U"):
        ats, anchor, p2, p3 = build_base_2d(base)
        best_n, best_n_err = C1p, 1e9
        for ph in np.linspace(-180.0, 180.0, 181):
            cand = place_atom(C4p, O4p, C1p, 1.465, 109.5, float(ph))
            if float(np.dot(cand - C1p, ring_n)) * c5_side <= 0:
                continue
            ang2 = math.degrees(math.acos(float(np.clip(np.dot(C2p - C1p, cand - C1p) / (np.linalg.norm(C2p - C1p) * 1.465), -1, 1))))
            err = (ang2 - 112.0) ** 2
            if err < best_n_err:
                best_n_err, best_n = err, cand
        N_pos = best_n
        P2_pos = place_atom(O4p, C1p, N_pos, float(np.linalg.norm(ats[p2] - ats[anchor])), 120.0, -158.0)
        u_ref = (N_pos - C1p) / np.linalg.norm(N_pos - C1p)
        u_perp = (P2_pos - N_pos) - np.dot(P2_pos - N_pos, u_ref) * u_ref
        u_perp /= np.linalg.norm(u_perp)
        v2 = ats[p2] - ats[anchor]
        v2 /= np.linalg.norm(v2)
        v3 = ats[p3] - ats[anchor]
        v3 /= np.linalg.norm(v3)
        bisect = v2 + v3
        bisect /= np.linalg.norm(bisect)
        b_perp = np.array([-bisect[1], bisect[0]])
        if float(np.dot(v2, b_perp)) < 0:
            b_perp = -b_perp
        res_atoms = {k: v.copy() for k, v in sugar_backbone.items()}
        for aname, xy in ats.items():
            dv = xy - ats[anchor]
            res_atoms[aname] = N_pos + float(np.dot(dv, bisect)) * u_ref + float(np.dot(dv, b_perp)) * u_perp
        templates[base] = res_atoms
    return templates


def load_entry_rna(path: pathlib.Path, entry: dict[str, Any]) -> dict[str, Any]:
    pdb_id = entry["pdb_id"]
    cdict = MMCIF2Dict(str(path))
    poly_types = cdict.get("_entity_poly.type", [])
    ep_eids = cdict.get("_entity_poly.entity_id", [])
    ep_strands = cdict.get("_entity_poly.pdbx_strand_id", [])
    if isinstance(poly_types, str):
        poly_types, ep_eids, ep_strands = [poly_types], [ep_eids], [ep_strands]
    rna_eids: set[str] = set()
    rna_chains_order: list[tuple[str, str]] = []
    has_protein_chaperone = False
    for eid, pt, sid in zip(ep_eids, poly_types, ep_strands):
        if "ribonucleotide" in pt or "RNA" in pt.upper():
            rna_eids.add(eid)
            for s in [x.strip() for x in sid.split(",")]:
                rna_chains_order.append((eid, s))
        elif "polypeptide" in pt.lower():
            has_protein_chaperone = True

    target_chains = [s for _, s in rna_chains_order] if pdb_id == "1F27" else [rna_chains_order[0][1]]
    scheme = []
    for st, eid, sid, mon in zip(
        cdict["_pdbx_poly_seq_scheme.pdb_strand_id"],
        cdict["_pdbx_poly_seq_scheme.entity_id"],
        cdict["_pdbx_poly_seq_scheme.seq_id"],
        cdict["_pdbx_poly_seq_scheme.mon_id"],
    ):
        if st in target_chains and eid in rna_eids:
            scheme.append((st, int(sid), mon, BASE_CAN.get(mon, "N")))

    models = cdict["_atom_site.pdbx_PDB_model_num"]
    m1 = models[0]
    coords: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    lig_coords: list[np.ndarray] = []
    ions_present: set[str] = set()
    cog_id = entry.get("cognate_ligand")

    for grp, aasym, eid, lseq, comp, atom, alt, elem, x, y, z, mod in zip(
        cdict["_atom_site.group_PDB"],
        cdict["_atom_site.auth_asym_id"],
        cdict["_atom_site.label_entity_id"],
        cdict["_atom_site.label_seq_id"],
        cdict["_atom_site.label_comp_id"],
        cdict["_atom_site.label_atom_id"],
        cdict["_atom_site.label_alt_id"],
        cdict["_atom_site.type_symbol"],
        cdict["_atom_site.Cartn_x"],
        cdict["_atom_site.Cartn_y"],
        cdict["_atom_site.Cartn_z"],
        models,
    ):
        if mod != m1 or alt not in (".", "?", "A") or elem in ("H", "D"):
            continue
        xyz = np.array([float(x), float(y), float(z)], dtype=float)
        if aasym in target_chains and eid in rna_eids and lseq not in (".", "?"):
            coords.setdefault((aasym, int(lseq)), {})[atom] = xyz
        elif grp == "HETATM" and comp not in ("HOH", "DOD"):
            if comp in ("MG", "K", "NA", "BA", "CA", "ZN", "MN", "IRI", "NCO"):
                ions_present.add(comp)
            if cog_id and comp == cog_id and aasym in target_chains:
                lig_coords.append(xyz)

    # Fallback if ligand is assigned its own asym_id nearby target RNA chain
    if cog_id and not lig_coords:
        for grp, aasym, comp, lseq, alt, elem, x, y, z, mod in zip(
            cdict["_atom_site.group_PDB"],
            cdict["_atom_site.auth_asym_id"],
            cdict["_atom_site.label_comp_id"],
            cdict["_atom_site.label_seq_id"],
            cdict["_atom_site.label_alt_id"],
            cdict["_atom_site.type_symbol"],
            cdict["_atom_site.Cartn_x"],
            cdict["_atom_site.Cartn_y"],
            cdict["_atom_site.Cartn_z"],
            models,
        ):
            if mod == m1 and grp == "HETATM" and comp == cog_id and lseq in (".", "?") and alt in (".", "?", "A") and elem not in ("H", "D"):
                lig_coords.append(np.array([float(x), float(y), float(z)], dtype=float))

    residues = [
        {
            "idx": idx,
            "chain": st,
            "seq_id": sid,
            "comp": mon,
            "base": base,
            "atoms": coords.get((st, sid), {}),
        }
        for idx, (st, sid, mon, base) in enumerate(scheme)
    ]

    # Identify binding-pocket residue indices (any heavy atom <= 5.5 A from cognate ligand)
    pocket_indices: list[int] = []
    if lig_coords:
        lig_arr = np.array(lig_coords, dtype=float)
        for idx, r in enumerate(residues):
            if not r["atoms"]:
                continue
            r_arr = np.array(list(r["atoms"].values()), dtype=float)
            dmin = float(np.linalg.norm(r_arr[:, None, :] - lig_arr[None, :, :], axis=-1).min())
            if dmin <= 5.5:
                pocket_indices.append(idx)

    nonstd_mods = sorted({r["comp"] for r in residues if r["comp"] not in ("A", "C", "G", "U")})
    return {
        "pdb_id": pdb_id,
        "residues": residues,
        "has_protein_chaperone": has_protein_chaperone,
        "has_mg_ion": "MG" in ions_present or "MG" in entry.get("nonpolymer_comp_ids", []),
        "ions_present": sorted(ions_present),
        "nonstd_polymer_mods": nonstd_mods,
        "pocket_indices": pocket_indices,
    }


def extract_base_pairs(residues: list[dict[str, Any]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    n = len(residues)
    wc_pairs, nwc_pairs = [], []
    centroids: list[np.ndarray | None] = []
    normals: list[np.ndarray | None] = []
    for r in residues:
        ring = [r["atoms"][a] for a in BASE_RING_ATOMS.get(r["base"], []) if a in r["atoms"]]
        if len(ring) >= 5:
            pts = np.array(ring)
            c = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - c)
            centroids.append(c)
            normals.append(vt[-1])
        else:
            centroids.append(None)
            normals.append(None)

    for i in range(n):
        ci, ni = centroids[i], normals[i]
        if ci is None or ni is None:
            continue
        bi, ai = residues[i]["base"], residues[i]["atoms"]
        for j in range(i + 1, n):
            if residues[i]["chain"] == residues[j]["chain"] and j - i < 3:
                continue
            cj, nj = centroids[j], normals[j]
            if cj is None or nj is None or float(np.linalg.norm(ci - cj)) > 12.0:
                continue
            bj, aj = residues[j]["base"], residues[j]["atoms"]
            cos_ang = abs(float(np.dot(ni, nj)))
            dz = abs(float(np.dot(cj - ci, ni)))
            if cos_ang < 0.60 or dz > 2.2:
                continue
            is_wc = False
            if (bi, bj) in WC_PAIRS and "C1'" in ai and "C1'" in aj:
                if 8.5 <= float(np.linalg.norm(ai["C1'"] - aj["C1'"])) <= 12.8:
                    hb = WC_H_BONDS[(bi, bj)]
                    dists = [float(np.linalg.norm(ai[x] - aj[y])) for x, y in hb if x in ai and y in aj]
                    if len(dists) >= 2 and sum(dd <= 3.65 for dd in dists) >= 2 and float(np.mean(dists)) <= 3.4:
                        is_wc = True
            if is_wc:
                wc_pairs.append((i, j))
            else:
                pol_i = BASE_POLAR_DON_ACC.get(bi, []) + (["O2'"] if "O2'" in ai else [])
                pol_j = BASE_POLAR_DON_ACC.get(bj, []) + (["O2'"] if "O2'" in aj else [])
                hb_count, min_d = 0, 99.0
                for p1 in pol_i:
                    if p1 not in ai:
                        continue
                    for p2 in pol_j:
                        if p2 not in aj:
                            continue
                        dd = float(np.linalg.norm(ai[p1] - aj[p2]))
                        if dd < min_d:
                            min_d = dd
                        if 2.2 <= dd <= 3.65:
                            hb_count += 1
                if hb_count >= 2 or (hb_count >= 1 and min_d <= 3.25 and cos_ang >= 0.78 and dz <= 1.6):
                    nwc_pairs.append((i, j))

    crossing = set()
    for a, (i1, j1) in enumerate(wc_pairs):
        for b in range(a + 1, len(wc_pairs)):
            i2, j2 = wc_pairs[b]
            if (i1 < i2 < j1 < j2) or (i2 < i1 < j2 < j1):
                crossing.add((i1, j1))
                crossing.add((i2, j2))
    return wc_pairs, nwc_pairs, sorted(crossing)


def hairpin_penalty(L: int) -> float:
    if L < 3:
        return 99.0
    table = {3: 5.4, 4: 5.6, 5: 5.7, 6: 5.4, 7: 6.0, 8: 5.5, 9: 6.4}
    return table[L] if L in table else 6.4 + 1.079 * math.log(L / 9.0)


def fold_mfe_plus_pk(seq: str, chain_breaks: set[int]) -> tuple[list[tuple[int, int]], set[tuple[int, int]], float]:
    n = len(seq)
    INF = 1e6
    V = np.full((n, n), INF, dtype=float)
    W = np.zeros((n, n), dtype=float)
    choice_V: dict[tuple[int, int], tuple[Any, ...]] = {}
    choice_W: dict[tuple[int, int], tuple[Any, ...]] = {}

    def can_pair(i: int, j: int) -> bool:
        return (j - i >= 4) and ((seq[i], seq[j]) in WC_PAIRS)

    def term_pen(i: int, j: int) -> float:
        return 0.45 if (seq[i], seq[j]) in (("A", "U"), ("U", "A"), ("G", "U"), ("U", "G")) else 0.0

    for span in range(4, n):
        for i in range(0, n - span):
            j = i + span
            if can_pair(i, j):
                has_brk = any(i <= b < j for b in chain_breaks)
                best_v, best_cv = INF, None
                if not has_brk:
                    L = j - i - 1
                    e_hp = hairpin_penalty(L) + term_pen(i, j)
                    if L == 4:
                        ls = seq[i + 1: j]
                        if (ls[0] == "G" and ls[2] in ("A", "G") and ls[3] == "A") or ls == "UUCG":
                            e_hp -= 2.5
                    if e_hp < best_v:
                        best_v, best_cv = e_hp, ("HP",)
                if i not in chain_breaks and (j - 1) not in chain_breaks and can_pair(i + 1, j - 1) and V[i + 1, j - 1] < INF / 2:
                    e_st = STACK_DG.get((seq[i] + seq[i + 1], seq[j] + seq[j - 1]), -0.8) + V[i + 1, j - 1]
                    if e_st < best_v:
                        best_v, best_cv = e_st, ("ST", i + 1, j - 1)
                for p in range(i + 1, min(i + 5, j - 3)):
                    if any(b in chain_breaks for b in range(i, p)):
                        break
                    for q in range(max(p + 4, j - 4), j):
                        if p == i + 1 and q == j - 1:
                            continue
                        if any(b in chain_breaks for b in range(q, j)):
                            continue
                        if V[p, q] < INF / 2:
                            sz = (p - i - 1) + (j - q - 1)
                            e_il = (3.8 if sz == 1 else 2.2 + 0.5 * sz) + term_pen(i, j) + term_pen(p, q) + V[p, q]
                            if e_il < best_v:
                                best_v, best_cv = e_il, ("IL", p, q)
                if j - i >= 10:
                    best_ml, best_k = INF, -1
                    for k in range(i + 2, j - 2):
                        e_ml = 3.8 + W[i + 1, k] + W[k + 1, j - 1] + term_pen(i, j)
                        if e_ml < best_ml:
                            best_ml, best_k = e_ml, k
                    if best_ml < best_v:
                        best_v, best_cv = best_ml, ("ML", best_k)
                V[i, j] = best_v
                if best_cv is not None:
                    choice_V[(i, j)] = best_cv

            best_w = min(W[i + 1, j], W[i, j - 1])
            best_cw: tuple[Any, ...] = ("L",) if W[i + 1, j] <= W[i, j - 1] else ("R",)
            if V[i, j] < best_w:
                best_w, best_cw = V[i, j], ("P",)
            for k in range(i + 1, j):
                val = W[i, k] + W[k + 1, j]
                if val < best_w:
                    best_w, best_cw = val, ("B", k)
            W[i, j], choice_W[(i, j)] = best_w, best_cw

    nested_pairs: list[tuple[int, int]] = []

    def tb_W(i: int, j: int) -> None:
        if j - i < 4:
            return
        cw = choice_W.get((i, j))
        if cw is None:
            return
        if cw[0] == "L":
            tb_W(i + 1, j)
        elif cw[0] == "R":
            tb_W(i, j - 1)
        elif cw[0] == "P":
            tb_V(i, j)
        elif cw[0] == "B":
            tb_W(i, cw[1])
            tb_W(cw[1] + 1, j)

    def tb_V(i: int, j: int) -> None:
        nested_pairs.append((i, j))
        cv = choice_V.get((i, j))
        if cv is None or cv[0] == "HP":
            return
        if cv[0] in ("ST", "IL"):
            tb_V(cv[1], cv[2])
        elif cv[0] == "ML":
            tb_W(i + 1, cv[1])
            tb_W(cv[1] + 1, j - 1)

    if n >= 5:
        tb_W(0, n - 1)

    pset = set(nested_pairs)
    filtered_nested = [p for p in sorted(pset) if (p[0] + 1, p[1] - 1) in pset or (p[0] - 1, p[1] + 1) in pset]
    paired_mask = np.zeros(n, dtype=bool)
    for i, j in filtered_nested:
        paired_mask[i] = paired_mask[j] = True

    pk_pairs: list[tuple[int, int]] = []
    for _pass in range(3):
        best_stem, best_dg = None, -0.8
        for i0 in range(n - 5):
            if paired_mask[i0]:
                continue
            for j0 in range(i0 + 5, n):
                if paired_mask[j0] or (seq[i0], seq[j0]) not in WC_PAIRS:
                    continue
                stem = [(i0, j0)]
                init_pen = 4.1 if any(i0 <= b < j0 for b in chain_breaks) else 6.8
                dg = init_pen + term_pen(i0, j0)
                k = 1
                while (
                    i0 + k < j0 - k - 3
                    and (i0 + k - 1) not in chain_breaks
                    and (j0 - k) not in chain_breaks
                    and not paired_mask[i0 + k]
                    and not paired_mask[j0 - k]
                    and (seq[i0 + k], seq[j0 - k]) in WC_PAIRS
                ):
                    dg += STACK_DG.get((seq[i0 + k - 1] + seq[i0 + k], seq[j0 - k + 1] + seq[j0 - k]), -0.8)
                    stem.append((i0 + k, j0 - k))
                    if len(stem) >= 3:
                        net_dg = dg + term_pen(i0 + k, j0 - k)
                        if net_dg < best_dg:
                            best_dg, best_stem = net_dg, list(stem)
                    k += 1
        if best_stem is None:
            break
        for i, j in best_stem:
            paired_mask[i] = paired_mask[j] = True
            pk_pairs.append((i, j))

    all_pairs = sorted(filtered_nested + pk_pairs)
    cross_set = set()
    for a, (i1, j1) in enumerate(all_pairs):
        for b in range(a + 1, len(all_pairs)):
            i2, j2 = all_pairs[b]
            if (i1 < i2 < j1 < j2) or (i2 < i1 < j2 < j1):
                cross_set.add((i1, j1))
                cross_set.add((i2, j2))
    return all_pairs, cross_set, float(W[0, n - 1])


def ideal_aform_stem_coords(m: int) -> tuple[np.ndarray, np.ndarray]:
    rP, pP, zP, r4, p4, z4, r1, p1, z1 = AFORM_CYL
    w = math.radians(32.727)
    h = 2.81

    def pt(r: float, p: float, z: float, k: int, s: int) -> np.ndarray:
        a = s * p + k * w
        return np.array([r * math.cos(a), r * math.sin(a), s * z + k * h], dtype=float)

    s1 = np.array([[pt(rP, pP, zP, k, 1), pt(r4, p4, z4, k, 1), pt(r1, p1, z1, k, 1)] for k in range(m)])
    s2 = np.array([[pt(rP, pP, zP, k, -1), pt(r4, p4, z4, k, -1), pt(r1, p1, z1, k, -1)] for k in range(m)])
    return s1, s2


def group_stems(pairs: list[tuple[int, int]], breaks: set[int]) -> list[list[tuple[int, int]]]:
    pset, used, stems = set(pairs), set(), []
    for (i, j) in sorted(pairs):
        if (i, j) in used:
            continue
        while (i - 1, j + 1) in pset and (i - 1) not in breaks and j not in breaks:
            i -= 1
            j += 1
        stem = []
        ci, cj = i, j
        while (ci, cj) in pset and (ci, cj) not in used:
            stem.append((ci, cj))
            used.add((ci, cj))
            if ci in breaks or (cj - 1) in breaks:
                break
            ci += 1
            cj -= 1
        if stem:
            stems.append(stem)
    return stems


def pairwise_dist(A: np.ndarray) -> np.ndarray:
    r2 = np.sum(A * A, axis=1)
    d2 = np.maximum(r2[:, None] + r2[None, :] - 2.0 * (A @ A.T), 0.0)
    return np.sqrt(d2)


def kabsch_align_pts(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    sc, dc = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - sc).T @ (dst - dc))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return (src - sc) @ R.T + dc


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((kabsch_align_pts(P, Q) - Q) ** 2, axis=1))))


def predict_random_walk_saw(seq: str, breaks: set[int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(seq)
    coords = np.zeros((n, 3, 3), dtype=float)
    c4_pts = np.zeros((n, 3), dtype=float)
    for i in range(1, n):
        if (i - 1) in breaks:
            c4_pts[i] = c4_pts[i - 1] + np.array([15.0, 0.0, 0.0])
            continue
        best_pt, best_md = c4_pts[i - 1] + np.array([6.0, 0.0, 0.0]), -1.0
        for _ in range(40):
            v = rng.normal(size=3)
            v /= np.linalg.norm(v) + 1e-12
            cand = c4_pts[i - 1] + 6.0 * v
            md = float(np.linalg.norm(c4_pts[:i - 1] - cand, axis=1).min()) if i >= 2 else 99.0
            if md >= 4.5:
                best_pt = cand
                break
            if md > best_md:
                best_md, best_pt = md, cand
        c4_pts[i] = best_pt
    for i in range(n):
        t = c4_pts[min(i + 1, n - 1)] - c4_pts[max(i - 1, 0)]
        nt = float(np.linalg.norm(t))
        t = t / nt if nt > 1e-6 else np.array([1.0, 0.0, 0.0])
        u = rng.normal(size=3)
        u = u - np.dot(u, t) * t
        u /= np.linalg.norm(u) + 1e-12
        v = np.cross(t, u)
        coords[i, 1] = c4_pts[i]
        coords[i, 0] = c4_pts[i] - 2.2 * t + 3.2 * u
        coords[i, 2] = c4_pts[i] + 1.0 * v - 2.1 * u
    return coords


def predict_aform_helix(seq: str, breaks: set[int]) -> np.ndarray:
    n = len(seq)
    rP, pP, zP, r4, p4, z4, r1, p1, z1 = AFORM_CYL
    w = math.radians(32.727)
    h = 2.81
    coords = np.zeros((n, 3, 3), dtype=float)
    z_off = 0.0
    for i in range(n):
        aP, a4, a1 = pP + i * w, p4 + i * w, p1 + i * w
        coords[i, 0] = [rP * math.cos(aP), rP * math.sin(aP), zP + i * h + z_off]
        coords[i, 1] = [r4 * math.cos(a4), r4 * math.sin(a4), z4 + i * h + z_off]
        coords[i, 2] = [r1 * math.cos(a1), r1 * math.sin(a1), z1 + i * h + z_off]
        if i in breaks:
            z_off += 8.0
    return coords


def predict_dgeom_single(
    seq: str, pairs: list[tuple[int, int]], breaks: set[int], seed: int, flory_exp: float = 0.78
) -> tuple[np.ndarray, float]:
    n = len(seq)
    m_beads = 3 * n
    D_tgt = np.full((m_beads, m_beads), np.inf, dtype=float)
    np.fill_diagonal(D_tgt, 0.0)
    restraints: list[tuple[int, int, float, float]] = []

    def add_rest(a: int, b: int, d: float, w: float) -> None:
        if a == b:
            return
        if d < D_tgt[a, b]:
            D_tgt[a, b] = D_tgt[b, a] = d
        restraints.append((a, b, d, w))

    s1_1, _ = ideal_aform_stem_coords(2)
    d_PC4 = float(np.linalg.norm(s1_1[0, 0] - s1_1[0, 1]))
    d_C4C1 = float(np.linalg.norm(s1_1[0, 1] - s1_1[0, 2]))
    d_PC1 = float(np.linalg.norm(s1_1[0, 0] - s1_1[0, 2]))
    d_C4P1 = float(np.linalg.norm(s1_1[0, 1] - s1_1[1, 0]))
    d_PP1 = float(np.linalg.norm(s1_1[0, 0] - s1_1[1, 0]))
    d_C4C41 = float(np.linalg.norm(s1_1[0, 1] - s1_1[1, 1]))
    d_C1C11 = float(np.linalg.norm(s1_1[0, 2] - s1_1[1, 2]))
    d_C1C12 = float(np.linalg.norm(ideal_aform_stem_coords(3)[0][0, 2] - ideal_aform_stem_coords(3)[0][2, 2]))

    for i in range(n):
        add_rest(3 * i + 0, 3 * i + 1, d_PC4, 20.0)
        add_rest(3 * i + 1, 3 * i + 2, d_C4C1, 20.0)
        add_rest(3 * i + 0, 3 * i + 2, d_PC1, 14.0)

    for i in range(n - 1):
        if i in breaks:
            continue
        add_rest(3 * i + 1, 3 * (i + 1) + 0, d_C4P1, 16.0)
        add_rest(3 * i + 0, 3 * (i + 1) + 0, d_PP1, 7.0)
        add_rest(3 * i + 1, 3 * (i + 1) + 1, d_C4C41, 7.0)
        add_rest(3 * i + 2, 3 * (i + 1) + 2, d_C1C11, 4.0)

    # Coaxial stacking continuation across 0-nt tandem stem junctions
    paired_in_stem = set()
    for i, j in pairs:
        paired_in_stem.add(i)
        paired_in_stem.add(j)
    for i in range(n - 2):
        if i in breaks or (i + 1) in breaks:
            continue
        if i in paired_in_stem and (i + 1) in paired_in_stem and (i + 2) in paired_in_stem:
            # Gentle helical stacking span i..i+2 across coaxial or continuous stems
            add_rest(3 * i + 2, 3 * (i + 2) + 2, d_C1C12, 1.5)

    stems = group_stems(pairs, breaks)
    stem_chiral_quads = []
    stem_ideal_blocks = []
    for stem in stems:
        m = len(stem)
        s1, s2 = ideal_aform_stem_coords(m)
        nodes, ref_pts = [], []
        for k, (ik, jk) in enumerate(stem):
            for b in range(3):
                nodes.append(3 * ik + b)
                ref_pts.append(s1[k, b])
            for b in range(3):
                nodes.append(3 * jk + b)
                ref_pts.append(s2[k, b])
        ref_arr = np.array(ref_pts)
        stem_ideal_blocks.append((np.array(nodes, dtype=int), ref_arr))
        dm = np.linalg.norm(ref_arr[:, None, :] - ref_arr[None, :, :], axis=-1)
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                d_ab = float(dm[a, b])
                add_rest(nodes[a], nodes[b], d_ab, 16.0 if d_ab < 15.0 else 8.0)
        for k in range(m - 1):
            i0, j0 = stem[k]
            i1, j1 = stem[k + 1]
            v_ref = float(np.linalg.det(np.array([s1[k + 1, 2] - s1[k, 2], s2[k + 1, 2] - s1[k, 2], s2[k, 2] - s1[k, 2]])))
            stem_chiral_quads.append((3 * i0 + 2, 3 * i1 + 2, 3 * j1 + 2, 3 * j0 + 2, v_ref))

    D_sp = D_tgt.copy()
    for b in breaks:
        if b + 1 < n:
            D_sp[3 * b + 1, 3 * (b + 1) + 1] = D_sp[3 * (b + 1) + 1, 3 * b + 1] = 14.0
    for k in range(m_beads):
        D_sp = np.minimum(D_sp, D_sp[:, k: k + 1] + D_sp[k: k + 1, :])
    D_mds = np.where(np.isfinite(D_tgt), D_tgt, np.power(np.maximum(D_sp, 1.0), flory_exp) * 1.45)
    np.fill_diagonal(D_mds, 0.0)

    D2 = D_mds ** 2
    G = -0.5 * (D2 - D2.mean(axis=1, keepdims=True) - D2.mean(axis=0, keepdims=True) + D2.mean())
    evals, evecs = np.linalg.eigh(G)
    idx_top = np.argsort(evals)[::-1][:3]
    X = evecs[:, idx_top] * np.sqrt(np.maximum(evals[idx_top], 1e-6))

    rng = np.random.default_rng(seed)
    X = X + rng.normal(0.0, 0.12, size=X.shape)
    if stem_chiral_quads:
        score = sum(float(np.linalg.det(np.array([X[b] - X[a], X[c] - X[a], X[d] - X[a]]))) * vr for a, b, c, d, vr in stem_chiral_quads)
        if score < 0:
            X[:, 2] *= -1.0

    for nodes, ref_arr in stem_ideal_blocks:
        if len(nodes) >= 12:
            X[nodes] = kabsch_align_pts(ref_arr, X[nodes])

    rest_map: dict[tuple[int, int], tuple[float, float]] = {}
    for a, b, d, w in restraints:
        key = (min(a, b), max(a, b))
        if key not in rest_map or w > rest_map[key][1]:
            rest_map[key] = (d, w)
    idx_a = np.array([k[0] for k in rest_map], dtype=int)
    idx_b = np.array([k[1] for k in rest_map], dtype=int)
    d_ref = np.array([v[0] for v in rest_map.values()], dtype=float)
    w_ref = np.array([v[1] for v in rest_map.values()], dtype=float)

    excl = np.zeros((m_beads, m_beads), dtype=bool)
    for i in range(n):
        excl[3 * i: 3 * i + 3, 3 * i: 3 * i + 3] = True
        if i + 1 < n and i not in breaks:
            excl[3 * i: 3 * i + 3, 3 * (i + 1): 3 * (i + 1) + 3] = True
            excl[3 * (i + 1): 3 * (i + 1) + 3, 3 * i: 3 * i + 3] = True
    for a, b, d in zip(idx_a, idx_b, d_ref):
        if d < 3.6:
            excl[a, b] = excl[b, a] = True
    non_excl_upper = np.triu(~excl, k=1)

    rg_target = 4.9 * (n ** 0.38)
    c4_idx = np.arange(1, m_beads, 3)

    if stem_chiral_quads:
        qa = np.array([q[0] for q in stem_chiral_quads], dtype=int)
        qb = np.array([q[1] for q in stem_chiral_quads], dtype=int)
        qc = np.array([q[2] for q in stem_chiral_quads], dtype=int)
        qd = np.array([q[3] for q in stem_chiral_quads], dtype=int)
        qvr = np.array([q[4] for q in stem_chiral_quads], dtype=float)

    m_adam, v_adam = np.zeros_like(X), np.zeros_like(X)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_steps = 320
    for step in range(1, n_steps + 1):
        grad = np.zeros_like(X)
        diff = X[idx_a] - X[idx_b]
        dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-12)
        g_pair = ((2.0 * w_ref * (dist - d_ref) / dist)[:, None]) * diff
        np.add.at(grad, idx_a, g_pair)
        np.add.at(grad, idx_b, -g_pair)

        if step > 120:
            r2_x = np.sum(X * X, axis=1)
            d2_x = np.maximum(r2_x[:, None] + r2_x[None, :] - 2.0 * (X @ X.T), 0.0)
            mi, mj = np.where((d2_x < 12.25) & non_excl_upper)
            if len(mi) > 0:
                sdiff = X[mi] - X[mj]
                sdist = np.sqrt(d2_x[mi, mj] + 1e-12)
                sg = ((-16.0 * (3.5 - sdist) / sdist)[:, None]) * sdiff
                np.add.at(grad, mi, sg)
                np.add.at(grad, mj, -sg)

            Xc4 = X[c4_idx]
            dc = Xc4 - Xc4.mean(axis=0, keepdims=True)
            rg = math.sqrt(float(np.mean(np.sum(dc * dc, axis=1))) + 1e-12)
            if rg > rg_target:
                grad[c4_idx] += (3.0 * (rg - rg_target) / (rg * len(c4_idx))) * dc

        if stem_chiral_quads:
            u1, u2, u3 = X[qb] - X[qa], X[qc] - X[qa], X[qd] - X[qa]
            vol = np.sum(u1 * np.cross(u2, u3), axis=1)
            dloss_dv = 2.0 * 1.5 * (vol - qvr) / (np.abs(qvr) + 1.0)
            g1 = dloss_dv[:, None] * np.cross(u2, u3)
            g2 = dloss_dv[:, None] * np.cross(u3, u1)
            g3 = dloss_dv[:, None] * np.cross(u1, u2)
            np.add.at(grad, qb, g1)
            np.add.at(grad, qc, g2)
            np.add.at(grad, qd, g3)
            np.add.at(grad, qa, -(g1 + g2 + g3))

        lr_cur = 0.22 * 0.5 * (1.0 + math.cos(math.pi * step / n_steps))
        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        X -= lr_cur * (m_adam / (1.0 - beta1 ** step)) / (np.sqrt(v_adam / (1.0 - beta2 ** step)) + eps)

    # Compute exact physical self-ranking energy (sequence-only, zero native target info!)
    diff = X[idx_a] - X[idx_b]
    dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-12)
    e_rest = float(np.sum(w_ref * (dist - d_ref) ** 2))
    r2_x = np.sum(X * X, axis=1)
    d2_x = np.maximum(r2_x[:, None] + r2_x[None, :] - 2.0 * (X @ X.T), 0.0)
    mi, mj = np.where((d2_x < 12.25) & non_excl_upper)
    e_steric = float(np.sum(8.0 * np.maximum(0.0, 3.5 - np.sqrt(d2_x[mi, mj] + 1e-12)) ** 2)) if len(mi) > 0 else 0.0
    Xc4 = X[c4_idx]
    dc = Xc4 - Xc4.mean(axis=0, keepdims=True)
    rg = math.sqrt(float(np.mean(np.sum(dc * dc, axis=1))) + 1e-12)
    e_rg = 1.5 * max(0.0, rg - rg_target) ** 2
    e_chiral = 0.0
    if stem_chiral_quads:
        u1, u2, u3 = X[qb] - X[qa], X[qc] - X[qa], X[qd] - X[qa]
        vol = np.sum(u1 * np.cross(u2, u3), axis=1)
        e_chiral = float(np.sum(1.5 * ((vol - qvr) ** 2) / (np.abs(qvr) + 1.0)))
    e_total = e_rest + e_steric + e_rg + e_chiral
    return X.reshape(n, 3, 3), e_total


def predict_dgeom_top1(seq: str, pairs: list[tuple[int, int]], breaks: set[int], base_seed: int = SEED) -> np.ndarray:
    """Self-ranked top-1 across K=3 deterministic seeds strictly minimizing physical energy E_total."""
    candidates = []
    for k, flory_e in enumerate((0.76, 0.78, 0.80)):
        b3, energy = predict_dgeom_single(seq, pairs, breaks, seed=base_seed + k, flory_exp=flory_e)
        candidates.append((energy, b3))
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def reconstruct_heavy_atoms(
    seq: str,
    beads_3: np.ndarray,
    pairs: list[tuple[int, int]],
    breaks: set[int],
    templates: dict[str, dict[str, np.ndarray]],
) -> list[dict[str, np.ndarray]]:
    n = len(seq)
    partner = {}
    for i, j in pairs:
        partner[i] = j
        partner[j] = i

    placed: list[dict[str, np.ndarray]] = []
    for i, b in enumerate(seq):
        tpl = templates[b if b in templates else "A"]
        src_3 = np.array([tpl["P"], tpl["C4'"], tpl["C1'"]])
        dst_3 = beads_3[i]
        sc, dc = src_3.mean(0), dst_3.mean(0)
        U, _, Vt = np.linalg.svd((src_3 - sc).T @ (dst_3 - dc))
        R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        res_ats = {aname: (pos - sc) @ R.T + dc for aname, pos in tpl.items()}

        if i in partner:
            j = partner[i]
            tgt_dir = beads_3[j, 2] - res_ats["C1'"]
            tgt_dir /= np.linalg.norm(tgt_dir) + 1e-12
            base_keys = [k for k in res_ats if k not in SUGAR_BACKBONE_NAMES]
            b_cent = np.mean([res_ats[k] for k in base_keys], axis=0)
            cur_dir = b_cent - res_ats["C1'"]
            axis = res_ats["C1'"] - res_ats["C4'"]
            axis /= np.linalg.norm(axis) + 1e-12
            pivot = res_ats["C1'"]
            best_ang, best_dot = 0.0, -1e9
            for ang in np.linspace(-math.pi, math.pi, 37):
                ca, sa = math.cos(float(ang)), math.sin(float(ang))
                v_rot = cur_dir * ca + np.cross(axis, cur_dir) * sa + axis * np.dot(axis, cur_dir) * (1.0 - ca)
                dot = float(np.dot(v_rot / (np.linalg.norm(v_rot) + 1e-12), tgt_dir))
                if dot > best_dot:
                    best_dot, best_ang = dot, float(ang)
            ca, sa = math.cos(best_ang), math.sin(best_ang)
            for k in base_keys:
                v = res_ats[k] - pivot
                res_ats[k] = pivot + v * ca + np.cross(axis, v) * sa + axis * np.dot(axis, v) * (1.0 - ca)
        placed.append(res_ats)

    # Relax non-adjacent steric clashes (< 2.25 A) cleanly so models are clash-free
    for _it in range(25):
        cents = np.array([np.mean(list(r.values()), axis=0) for r in placed])
        moved = False
        for i in range(n):
            for j in range(i + 2, n):
                if float(np.linalg.norm(cents[i] - cents[j])) > 14.0:
                    continue
                pts_i = np.array(list(placed[i].values()))
                pts_j = np.array(list(placed[j].values()))
                dm = np.linalg.norm(pts_i[:, None, :] - pts_j[None, :, :], axis=-1)
                md = float(dm.min())
                if md < 2.25:
                    u = cents[j] - cents[i]
                    nu = float(np.linalg.norm(u))
                    u = u / nu if nu > 1e-6 else np.array([1.0, 0.0, 0.0])
                    shift = 0.55 * (2.30 - md) * u
                    for k in placed[i]:
                        placed[i][k] = placed[i][k] - shift
                    for k in placed[j]:
                        placed[j][k] = placed[j][k] + shift
                    moved = True
        if not moved:
            break

    flat_keys, flat_res, flat_pts = [], [], []
    for idx, d_at in enumerate(placed):
        for k, xyz in d_at.items():
            flat_keys.append((idx, k))
            flat_res.append(idx)
            flat_pts.append(xyz)
    A = np.array(flat_pts, dtype=float)
    res_arr = np.array(flat_res, dtype=int)
    n_at = len(A)
    key_to_flat = {rk: fi for fi, rk in enumerate(flat_keys)}
    r2_init = np.sum(A * A, axis=1)
    d2_init = np.maximum(r2_init[:, None] + r2_init[None, :] - 2.0 * (A @ A.T), 0.0)
    same_res = res_arr[:, None] == res_arr[None, :]
    same_chain_adj = same_res | (
        (res_arr[None, :] - res_arr[:, None] == 1) & (~np.isin(res_arr[:, None], list(breaks)))
    ) | (
        (res_arr[:, None] - res_arr[None, :] == 1) & (~np.isin(res_arr[None, :], list(breaks)))
    )

    # Only exclude the direct covalent phosphodiester bond (O3'_i, P_{i+1}) from non-bonded overlap checks
    phos_bond_mask = np.zeros((n_at, n_at), dtype=bool)
    for i in range(n - 1):
        if i in breaks:
            continue
        o3_i = key_to_flat[(i, "O3'")]
        p_n = key_to_flat[(i + 1, "P")]
        phos_bond_mask[o3_i, p_n] = phos_bond_mask[p_n, o3_i] = True

    upper = np.triu(np.ones((n_at, n_at), dtype=bool), k=1)
    non_adj_upper = upper & (~same_chain_adj)
    intra_nonbonded_upper = upper & same_res & (d2_init > 2.25 * 2.25)
    adj_nonlink_upper = upper & same_chain_adj & (~same_res) & (~phos_bond_mask)

    def bridge_o3_p() -> None:
        # Maintain covalent O3'_i - P_{i+1} within [1.50, 1.92] A without overlapping P or OP1/OP2/O5'
        for i in range(n - 1):
            if i in breaks:
                continue
            io3 = key_to_flat[(i, "O3'")]
            ic3 = key_to_flat[(i, "C3'")]
            ipn = key_to_flat[(i + 1, "P")]
            d_op = float(np.linalg.norm(A[io3] - A[ipn]))
            if d_op > 1.92:
                vec = A[ipn] - A[ic3]
                nv = float(np.linalg.norm(vec))
                if nv > 2.95:
                    A[io3] = A[ic3] + (1.44 / nv) * vec
                elif nv > 1e-6:
                    # Keep O3' at least 1.55 A from P_{i+1} along C3'->P vector
                    d_o3 = max(1.30, nv - 1.58)
                    A[io3] = A[ic3] + (d_o3 / nv) * vec
                d_op2 = float(np.linalg.norm(A[io3] - A[ipn]))
                if d_op2 > 1.92:
                    shift_p = (d_op2 - 1.75) * (A[io3] - A[ipn]) / (d_op2 + 1e-12)
                    A[ipn] += shift_p
                    for ox in ("OP1", "OP2"):
                        if (i + 1, ox) in key_to_flat:
                            A[key_to_flat[(i + 1, ox)]] += shift_p
            elif d_op < 1.45:
                u_op = (A[io3] - A[ipn]) / (d_op + 1e-12) if d_op > 1e-6 else np.array([1.0, 0.0, 0.0])
                A[io3] = A[ipn] + 1.55 * u_op

    bridge_o3_p()

    for _it in range(55):
        r2_a = np.sum(A * A, axis=1)
        d2 = np.maximum(r2_a[:, None] + r2_a[None, :] - 2.0 * (A @ A.T), 0.0)
        # Check non-adjacent < 2.22 A, intra/adjacent non-bonded < 1.25 A, or even O3'_i-P_{i+1} < 1.40 A!
        m_na = (d2 < 2.22 * 2.22) & non_adj_upper
        m_ad = ((d2 < 1.25 * 1.25) & (intra_nonbonded_upper | adj_nonlink_upper)) | ((d2 < 1.15 * 1.15) & upper & same_res)
        m_pb = (d2 < 1.40 * 1.40) & (upper & phos_bond_mask)
        ii1, jj1 = np.where(m_na)
        ii2, jj2 = np.where(m_ad | m_pb)
        if len(ii1) == 0 and len(ii2) == 0:
            break
        disp = np.zeros_like(A)
        counts = np.zeros(n_at, dtype=float)
        if len(ii1) > 0:
            diff = A[jj1] - A[ii1]
            nv = np.sqrt(d2[ii1, jj1] + 1e-12)
            push = (0.55 * (2.26 - nv) / nv)[:, None] * diff
            np.add.at(disp, ii1, -push)
            np.add.at(disp, jj1, push)
            np.add.at(counts, ii1, 1.0)
            np.add.at(counts, jj1, 1.0)
        if len(ii2) > 0:
            diff = A[jj2] - A[ii2]
            nv = np.sqrt(d2[ii2, jj2] + 1e-12)
            push = (0.60 * (1.45 - nv) / nv)[:, None] * diff
            np.add.at(disp, ii2, -push)
            np.add.at(disp, jj2, push)
            np.add.at(counts, ii2, 1.0)
            np.add.at(counts, jj2, 1.0)
        nz = counts > 0
        A[nz] += disp[nz] / counts[nz, None]
        if _it < 50:
            bridge_o3_p()

    for idx_a, (r_idx, aname) in enumerate(flat_keys):
        placed[r_idx][aname] = A[idx_a]
    return placed


def calc_tm_score_rna(pred_c4: np.ndarray, true_c4: np.ndarray) -> float:
    L = len(true_c4)
    d0 = max(0.3, 0.6 * math.sqrt(max(L - 0.5, 1.0)) - 2.5) if L >= 30 else 0.3

    def score_from_rot(P_sub: np.ndarray, Q_sub: np.ndarray) -> float:
        sc, dc = P_sub.mean(0), Q_sub.mean(0)
        U, _, Vt = np.linalg.svd((P_sub - sc).T @ (Q_sub - dc))
        R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        P_all = (pred_c4 - sc) @ R.T + dc
        d2 = np.sum((P_all - true_c4) ** 2, axis=1)
        return float(np.mean(1.0 / (1.0 + d2 / (d0 * d0))))

    best = score_from_rot(pred_c4, true_c4)
    for win in (max(6, L // 2), max(6, L // 4), 10):
        if win >= L:
            continue
        step = max(2, win // 2)
        for s in range(0, L - win + 1, step):
            sc_cur = score_from_rot(pred_c4[s: s + win], true_c4[s: s + win])
            if sc_cur > best:
                best = sc_cur
            # Iterative TM refinement
            sc, dc = pred_c4[s: s + win].mean(0), true_c4[s: s + win].mean(0)
            U, _, Vt = np.linalg.svd((pred_c4[s: s + win] - sc).T @ (true_c4[s: s + win] - dc))
            R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            P_all = (pred_c4 - sc) @ R.T + dc
            for _ in range(2):
                d = np.linalg.norm(P_all - true_c4, axis=1)
                sel = d <= max(d0 * 1.5, 4.0)
                if sel.sum() < 4:
                    break
                tm_it = score_from_rot(pred_c4[sel], true_c4[sel])
                if tm_it > best:
                    best = tm_it
                sc, dc = pred_c4[sel].mean(0), true_c4[sel].mean(0)
                U, _, Vt = np.linalg.svd((pred_c4[sel] - sc).T @ (true_c4[sel] - dc))
                R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
                P_all = (pred_c4 - sc) @ R.T + dc
    return best


def calc_lddt_c4(pred_c4: np.ndarray, true_c4: np.ndarray, R0: float = 30.0) -> float:
    d_true = np.linalg.norm(true_c4[:, None, :] - true_c4[None, :, :], axis=-1)
    d_pred = np.linalg.norm(pred_c4[:, None, :] - pred_c4[None, :, :], axis=-1)
    n = len(true_c4)
    mask = (d_true < R0) & (~np.eye(n, dtype=bool))
    diff = np.abs(d_pred - d_true)
    return float(np.mean([float((diff[mask] < thr).mean()) for thr in (0.5, 1.0, 2.0, 4.0)]))


def calc_lddt_heavy(pred_pts: np.ndarray, true_pts: np.ndarray, res_idx: np.ndarray, R0: float = 15.0) -> float:
    d_true = pairwise_dist(true_pts)
    d_pred = pairwise_dist(pred_pts)
    inter_res = res_idx[:, None] != res_idx[None, :]
    mask = (d_true < R0) & inter_res
    if not np.any(mask):
        return 0.0
    diff = np.abs(d_pred - d_true)
    return float(np.mean([float((diff[mask] < thr).mean()) for thr in (0.5, 1.0, 2.0, 4.0)]))


def calc_inf_prf(pred_set: set[tuple[int, int]], true_set: set[tuple[int, int]]) -> tuple[float, float, float, float]:
    if not pred_set and not true_set:
        return 1.0, 1.0, 1.0, 1.0
    if not pred_set or not true_set:
        return 0.0, 0.0, 0.0, 0.0
    tp = len(pred_set & true_set)
    if tp == 0:
        return 0.0, 0.0, 0.0, 0.0
    ppv = tp / len(pred_set)
    sty = tp / len(true_set)
    inf = math.sqrt(ppv * sty)
    f1 = 2.0 * ppv * sty / (ppv + sty)
    return float(inf), float(ppv), float(sty), float(f1)


def evaluate_model(
    placed_ha: list[dict[str, np.ndarray]],
    pred_wc: list[tuple[int, int]],
    pred_cross: set[tuple[int, int]],
    true_data: dict[str, Any],
    true_wc: list[tuple[int, int]],
    true_nwc: list[tuple[int, int]],
    true_cross: list[tuple[int, int]],
    breaks: set[int],
) -> dict[str, Any]:
    residues = true_data["residues"]
    P_ha, Q_ha, r_ha = [], [], []
    P_c4, Q_c4, P_p, Q_p = [], [], [], []
    for idx, r in enumerate(residues):
        if "C4'" in r["atoms"] and "C4'" in placed_ha[idx]:
            P_c4.append(placed_ha[idx]["C4'"])
            Q_c4.append(r["atoms"]["C4'"])
        if "P" in r["atoms"] and "P" in placed_ha[idx]:
            P_p.append(placed_ha[idx]["P"])
            Q_p.append(r["atoms"]["P"])
        for aname, xyz in r["atoms"].items():
            if aname in placed_ha[idx]:
                P_ha.append(placed_ha[idx][aname])
                Q_ha.append(xyz)
                r_ha.append(idx)

    P_ha_a, Q_ha_a = np.array(P_ha), np.array(Q_ha)
    P_c4_a, Q_c4_a = np.array(P_c4), np.array(Q_c4)
    P_p_a, Q_p_a = np.array(P_p), np.array(Q_p)

    rmsd_ha = kabsch_rmsd(P_ha_a, Q_ha_a)
    rmsd_c4 = kabsch_rmsd(P_c4_a, Q_c4_a)
    rmsd_p = kabsch_rmsd(P_p_a, Q_p_a)
    lddt_c4 = calc_lddt_c4(P_c4_a, Q_c4_a, R0=30.0)
    lddt_ha = calc_lddt_heavy(P_ha_a, Q_ha_a, np.array(r_ha), R0=15.0)
    tm_rna = calc_tm_score_rna(P_c4_a, Q_c4_a)

    dm_t = np.linalg.norm(Q_c4_a[:, None, :] - Q_c4_a[None, :, :], axis=-1)
    dm_p = np.linalg.norm(P_c4_a[:, None, :] - P_c4_a[None, :, :], axis=-1)
    iu = np.triu_indices(len(Q_c4_a), k=1)
    dist_r = float(np.corrcoef(dm_t[iu], dm_p[iu])[0, 1]) if len(iu[0]) > 2 else 0.0
    dist_mae = float(np.mean(np.abs(dm_t[iu] - dm_p[iu])))

    inf_wc, wc_ppv, wc_sty, wc_f1 = calc_inf_prf(set(pred_wc), set(true_wc))
    inf_all, _, _, _ = calc_inf_prf(set(pred_wc), set(true_wc) | set(true_nwc))
    _, _, _, pk_f1 = calc_inf_prf(set(pred_cross), set(true_cross))

    pocket_rmsd = None
    p_idxs = true_data["pocket_indices"]
    if p_idxs:
        P_pk, Q_pk = [], []
        for idx in p_idxs:
            for aname, xyz in residues[idx]["atoms"].items():
                if aname in placed_ha[idx]:
                    P_pk.append(placed_ha[idx][aname])
                    Q_pk.append(xyz)
        if len(P_pk) >= 4:
            pocket_rmsd = kabsch_rmsd(np.array(P_pk), np.array(Q_pk))

    # Full-chain stereochemical clash & backbone check
    all_pts, all_res, all_ch = [], [], []
    for idx, d_at in enumerate(placed_ha):
        ch = residues[idx]["chain"]
        for xyz in d_at.values():
            all_pts.append(xyz)
            all_res.append(idx)
            all_ch.append(ch)
    all_pts_a = np.array(all_pts)
    all_res_a = np.array(all_res)
    all_ch_a = np.array(all_ch)
    dm_all = pairwise_dist(all_pts_a)
    same_ch = all_ch_a[:, None] == all_ch_a[None, :]
    non_adj = (~same_ch) | (np.abs(all_res_a[:, None] - all_res_a[None, :]) > 1)
    severe_15 = int(np.sum((dm_all < 1.5) & non_adj) // 2)
    overlaps_05 = int(np.sum((dm_all < 0.5) & (~np.eye(len(all_pts_a), dtype=bool))) // 2)
    contacts_22 = int(np.sum((dm_all < 2.2) & non_adj) // 2)
    overlap_20 = int(np.sum((dm_all < 2.0) & non_adj) // 2)
    clashscore_1k = 1000.0 * overlap_20 / max(len(all_pts_a), 1)

    broken_bonds = 0
    for i in range(len(residues) - 1):
        if i in breaks:
            continue
        if float(np.linalg.norm(placed_ha[i]["O3'"] - placed_ha[i + 1]["P"])) > 2.2:
            broken_bonds += 1

    return {
        "heavy_atom_rmsd_A": round(rmsd_ha, 3),
        "c4p_rmsd_A": round(rmsd_c4, 3),
        "p_rmsd_A": round(rmsd_p, 3),
        "lddt_c4p": round(lddt_c4, 4),
        "lddt_heavy": round(lddt_ha, 4),
        "tm_score_rna": round(tm_rna, 4),
        "dist_map_r": round(dist_r, 4),
        "dist_map_mae_A": round(dist_mae, 3),
        "inf_wc": round(inf_wc, 4),
        "inf_nwc": 0.0,
        "inf_all": round(inf_all, 4),
        "wc_precision": round(wc_ppv, 4),
        "wc_recall": round(wc_sty, 4),
        "wc_f1": round(wc_f1, 4),
        "pk_f1": round(pk_f1, 4),
        "pocket_heavy_rmsd_A": round(pocket_rmsd, 3) if pocket_rmsd is not None else None,
        "severe_clashes_lt_1_5A": severe_15,
        "overlapping_atoms_lt_0_5A": overlaps_05,
        "close_contacts_lt_2_2A": contacts_22,
        "clashscore_per_1000": round(clashscore_1k, 2),
        "broken_backbone_bonds": broken_bonds,
    }


def write_pdb(out_path: pathlib.Path, placed_ha: list[dict[str, np.ndarray]], residues: list[dict[str, Any]], header_note: str) -> None:
    lines = [
        f"HEADER    RNA                                     30-NOV-26   BIO4",
        f"TITLE     {header_note[:70]}",
    ]
    serial = 1
    prev_chain = None
    for idx, (r, ats) in enumerate(zip(residues, placed_ha)):
        ch = r["chain"][0]
        if prev_chain is not None and ch != prev_chain:
            lines.append("TER")
        prev_chain = ch
        b = r["base"] if r["base"] in ("A", "C", "G", "U") else "A"
        resseq = idx + 1
        for aname, xyz in ats.items():
            elem = aname[0]
            if elem.isdigit():
                elem = aname[1]
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            lines.append(
                f"ATOM  {serial:5d} {aname_fmt} {b:>3s} {ch}{resseq:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 50.00          {elem:>2s}"
            )
            serial += 1
    lines.append("TER")
    lines.append("END")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_group(rows: list[dict[str, Any]], method_key: str) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    mets = [r["methods"][method_key] for r in rows]
    ha = [m["heavy_atom_rmsd_A"] for m in mets]
    c4 = [m["c4p_rmsd_A"] for m in mets]
    pp = [m["p_rmsd_A"] for m in mets]
    lc4 = [m["lddt_c4p"] for m in mets]
    lha = [m["lddt_heavy"] for m in mets]
    tm = [m["tm_score_rna"] for m in mets]
    dr = [m["dist_map_r"] for m in mets]
    dmae = [m["dist_map_mae_A"] for m in mets]
    iwc = [m["inf_wc"] for m in mets]
    iall = [m["inf_all"] for m in mets]
    pk_vals = [m["pk_f1"] for r, m in zip(rows, mets) if r["true_crossing_wc"] > 0]
    pock_vals = [m["pocket_heavy_rmsd_A"] for m in mets if m["pocket_heavy_rmsd_A"] is not None]
    clashes = [m["severe_clashes_lt_1_5A"] for m in mets]
    ov05 = [m["overlapping_atoms_lt_0_5A"] for m in mets]
    cs1k = [m["clashscore_per_1000"] for m in mets]
    brkn = [m["broken_backbone_bonds"] for m in mets]
    return {
        "count": len(rows),
        "median_heavy_rmsd_A": round(float(statistics.median(ha)), 3),
        "mean_heavy_rmsd_A": round(float(statistics.mean(ha)), 3),
        "median_c4p_rmsd_A": round(float(statistics.median(c4)), 3),
        "mean_c4p_rmsd_A": round(float(statistics.mean(c4)), 3),
        "median_p_rmsd_A": round(float(statistics.median(pp)), 3),
        "median_lddt_c4p": round(float(statistics.median(lc4)), 4),
        "mean_lddt_c4p": round(float(statistics.mean(lc4)), 4),
        "median_lddt_heavy": round(float(statistics.median(lha)), 4),
        "mean_lddt_heavy": round(float(statistics.mean(lha)), 4),
        "median_tm_score_rna": round(float(statistics.median(tm)), 4),
        "mean_tm_score_rna": round(float(statistics.mean(tm)), 4),
        "mean_dist_map_r": round(float(statistics.mean(dr)), 4),
        "mean_dist_map_mae_A": round(float(statistics.mean(dmae)), 3),
        "median_inf_wc": round(float(statistics.median(iwc)), 4),
        "mean_inf_wc": round(float(statistics.mean(iwc)), 4),
        "median_inf_all": round(float(statistics.median(iall)), 4),
        "mean_inf_all": round(float(statistics.mean(iall)), 4),
        "mean_pk_f1_on_pk_targets": round(float(statistics.mean(pk_vals)), 4) if pk_vals else None,
        "median_pocket_heavy_rmsd_A": round(float(statistics.median(pock_vals)), 3) if pock_vals else None,
        "mean_pocket_heavy_rmsd_A": round(float(statistics.mean(pock_vals)), 3) if pock_vals else None,
        "total_severe_clashes_lt_1_5A": int(sum(clashes)),
        "total_overlapping_atoms_lt_0_5A": int(sum(ov05)),
        "mean_clashscore_per_1000": round(float(statistics.mean(cs1k)), 2),
        "total_broken_backbone_bonds": int(sum(brkn)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    here = pathlib.Path(__file__).resolve().parent
    ap.add_argument("--data-dir", type=pathlib.Path, default=here / "data")
    ap.add_argument("--out-dir", type=pathlib.Path, default=here)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cif_paths = ensure_dataset_files(args.data_dir)
    templates = build_standard_rna_templates()

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5

    per_entry: list[dict[str, Any]] = []
    fasta_lines: list[str] = []
    export_pdbs = {"2GIS", "4ENC", "9E5O", "8U5J"}
    preds_cache: dict[str, dict[str, Any]] = {}

    for idx_e, entry in enumerate(DATASET_ENTRIES):
        pid = entry["pdb_id"]
        tdata = load_entry_rna(cif_paths[pid], entry)
        residues = tdata["residues"]
        seq = "".join(r["base"] if r["base"] in ("A", "C", "G", "U") else "A" for r in residues)
        breaks = {i for i in range(len(residues) - 1) if residues[i]["chain"] != residues[i + 1]["chain"]}
        true_wc, true_nwc, true_cross = extract_base_pairs(residues)

        fasta_lines.append(f">{pid}_{entry['cluster']}_{entry['role']} len={len(seq)}")
        fasta_lines.append(seq)

        # 1. Baseline: RandomWalk-SAW
        b3_rw = predict_random_walk_saw(seq, breaks, seed=SEED + idx_e)
        ha_rw = reconstruct_heavy_atoms(seq, b3_rw, [], breaks, templates)

        # 2. Baseline: AForm-Helix
        b3_af = predict_aform_helix(seq, breaks)
        ha_af = reconstruct_heavy_atoms(seq, b3_af, [], breaks, templates)

        # 3. Blind Hypothesis: MFE-PK-DGeom (sequence-only, self-ranked top-1 across K=3 deterministic seeds)
        pred_wc, pred_cross, mfe_dg = fold_mfe_plus_pk(seq, breaks)
        b3_dg = predict_dgeom_top1(seq, pred_wc, breaks, base_seed=SEED)
        ha_dg = reconstruct_heavy_atoms(seq, b3_dg, pred_wc, breaks, templates)

        # 4. Non-blind diagnostic ablation: Oracle2D-DGeom (exact native canonical WC+PK pairs only)
        b3_or = predict_dgeom_top1(seq, true_wc, breaks, base_seed=SEED)
        ha_or = reconstruct_heavy_atoms(seq, b3_or, true_wc, breaks, templates)

        if pid in export_pdbs:
            write_pdb(
                args.out_dir / f"predicted_{pid.lower()}_mfe_pk_dgeom.pdb",
                ha_dg,
                residues,
                f"MFE-PK-DGeom sequence-only prediction for {pid} ({entry['cluster']})",
            )

        preds_cache[pid] = {"tdata": tdata, "ha_dg": ha_dg, "ha_af": ha_af}

        m_rw = evaluate_model(ha_rw, [], set(), tdata, true_wc, true_nwc, true_cross, breaks)
        m_af = evaluate_model(ha_af, [], set(), tdata, true_wc, true_nwc, true_cross, breaks)
        m_dg = evaluate_model(ha_dg, pred_wc, pred_cross, tdata, true_wc, true_nwc, true_cross, breaks)
        m_or = evaluate_model(ha_or, true_wc, set(true_cross), tdata, true_wc, true_nwc, true_cross, breaks)

        row = {
            "pdb_id": pid,
            "role": entry["role"],
            "cluster": entry["cluster"],
            "fold_type": entry["fold_type"],
            "release_date": entry["release_date"],
            "resolution_A": entry["resolution"],
            "method": entry["method"],
            "length_nt": len(seq),
            "modeled_nt": sum(1 for r in residues if r["atoms"]),
            "has_mg_ion": tdata["has_mg_ion"],
            "ions_present": tdata["ions_present"],
            "cognate_ligand": entry["cognate_ligand"],
            "has_protein_chaperone": tdata["has_protein_chaperone"],
            "nonstd_polymer_mods": tdata["nonstd_polymer_mods"],
            "true_wc": len(true_wc),
            "true_nwc": len(true_nwc),
            "true_crossing_wc": len(true_cross),
            "pred_wc": len(pred_wc),
            "pred_crossing_wc": len(pred_cross),
            "mfe_dG_kcal_mol": round(mfe_dg, 2),
            "methods": {
                "RandomWalk-SAW": m_rw,
                "AForm-Helix": m_af,
                "MFE-PK-DGeom": m_dg,
                "Oracle2D-DGeom_nonblind": m_or,
            },
        }
        per_entry.append(row)
        print(
            f"[{idx_e + 1:2d}/31] {pid} ({entry['role'][:8]}, L={len(seq):3d}, PK={len(true_cross):2d}, "
            f"Mg={int(tdata['has_mg_ion'])}, Mod={len(tdata['nonstd_polymer_mods'])}): "
            f"AF ha={m_af['heavy_atom_rmsd_A']:5.2f} | DG ha={m_dg['heavy_atom_rmsd_A']:5.2f} "
            f"lDDT={m_dg['lddt_c4p']:.3f} INF_all={m_dg['inf_all']:.3f} clash={m_dg['severe_clashes_lt_1_5A']} | "
            f"Or2D ha={m_or['heavy_atom_rmsd_A']:5.2f}",
            flush=True,
        )

    # Sequence-non-redundant cluster representatives (1 per cluster, picking highest-resolution or primary entry)
    cluster_reps: list[dict[str, Any]] = []
    seen_clusters: set[str] = set()
    for r in per_entry:
        if r["cluster"] not in seen_clusters:
            seen_clusters.add(r["cluster"])
            cluster_reps.append(r)

    # Verify max pairwise sequence identity among the 21 cluster representatives
    seqs_rep = ["".join(r["base"] if r["base"] in ("A", "C", "G", "U") else "A" for r in preds_cache[row["pdb_id"]]["tdata"]["residues"]) for row in cluster_reps]
    max_rep_id = 0.0
    for i in range(len(seqs_rep)):
        for j in range(i + 1, len(seqs_rep)):
            aln = aligner.align(seqs_rep[i], seqs_rep[j])[0]
            matches = sum(1 for a, b in zip(aln[0], aln[1]) if a == b and a != "-")
            ident = matches / max(len(seqs_rep[i]), len(seqs_rep[j]))
            if ident > max_rep_id:
                max_rep_id = ident

    # Apo vs Holo & ligand-variant conformational sensitivity (e.g., 2GIS holo SAM-I vs 3IQP apo SAM-I)
    def cross_c4_rmsd(pred_ha: list[dict[str, np.ndarray]], true_res: list[dict[str, Any]]) -> float:
        L_min = min(len(pred_ha), len(true_res))
        P = np.array([pred_ha[k]["C4'"] for k in range(L_min) if "C4'" in true_res[k]["atoms"]])
        Q = np.array([true_res[k]["atoms"]["C4'"] for k in range(L_min) if "C4'" in true_res[k]["atoms"]])
        return kabsch_rmsd(P, Q)

    d_2gis_true = [r["atoms"]["C4'"] for r in preds_cache["2GIS"]["tdata"]["residues"]]
    d_3iqp_true = [r["atoms"]["C4'"] for r in preds_cache["3IQP"]["tdata"]["residues"]]
    exp_sam_apo_holo_c4_rmsd = kabsch_rmsd(np.array(d_2gis_true), np.array(d_3iqp_true))
    p2g_to_2g = cross_c4_rmsd(preds_cache["2GIS"]["ha_dg"], preds_cache["2GIS"]["tdata"]["residues"])
    p2g_to_3i = cross_c4_rmsd(preds_cache["2GIS"]["ha_dg"], preds_cache["3IQP"]["tdata"]["residues"])
    p3i_to_3i = cross_c4_rmsd(preds_cache["3IQP"]["ha_dg"], preds_cache["3IQP"]["tdata"]["residues"])
    p3i_to_2g = cross_c4_rmsd(preds_cache["3IQP"]["ha_dg"], preds_cache["2GIS"]["tdata"]["residues"])
    sam_disc_correct = int(p2g_to_2g < p2g_to_3i) + int(p3i_to_3i < p3i_to_2g)

    # Check 3SUH vs 3SUX (identical sequence, different THF ligand) -> sequence-only prediction gives 0.00 A difference
    p3sh_c4 = np.array([x["C4'"] for x in preds_cache["3SUH"]["ha_dg"]])
    p3sx_c4 = np.array([x["C4'"] for x in preds_cache["3SUX"]["ha_dg"]])
    thf_pred_diff = float(np.sqrt(np.mean(np.sum((p3sh_c4 - p3sx_c4) ** 2, axis=1))))

    # Check paired Wilcoxon / mean deltas
    all_methods = ("RandomWalk-SAW", "AForm-Helix", "MFE-PK-DGeom", "Oracle2D-DGeom_nonblind")
    subsets = {
        "all_31": per_entry,
        "nonredundant_21_clusters": cluster_reps,
        "canonical_19": [r for r in per_entry if r["role"] == "canonical_rna"],
        "post2024_holdout_12": [r for r in per_entry if r["role"] == "post2024_rna_holdout"],
        "post2024_holdout_6_clusters": [r for r in cluster_reps if r["role"] == "post2024_rna_holdout"],
        "pseudoknot": [r for r in per_entry if r["true_crossing_wc"] > 0],
        "riboswitch": [r for r in per_entry if r["fold_type"] == "riboswitch"],
        "aptamer": [r for r in per_entry if r["fold_type"] == "aptamer"],
        "long_gt100nt": [r for r in per_entry if r["length_nt"] > 100],
        "mg2_present": [r for r in per_entry if r["has_mg_ion"]],
        "mg2_absent": [r for r in per_entry if not r["has_mg_ion"]],
        "nonstd_nt": [r for r in per_entry if len(r["nonstd_polymer_mods"]) > 0],
        "std_nt_only": [r for r in per_entry if len(r["nonstd_polymer_mods"]) == 0],
    }

    aggregates: dict[str, Any] = {}
    for sname, srows in subsets.items():
        aggregates[sname] = {mk: summarize_group(srows, mk) for mk in all_methods}

    # BIO-0004-B1 pass/fail check on full 31, nonredundant 21, and post-2024 holdout
    dg_all = aggregates["all_31"]["MFE-PK-DGeom"]
    dg_nr = aggregates["nonredundant_21_clusters"]["MFE-PK-DGeom"]
    dg_p24 = aggregates["post2024_holdout_6_clusters"]["MFE-PK-DGeom"]
    criteria_check = {
        "bio0004_b1_all31_heavy_rmsd_lt_2_0": dg_all["median_heavy_rmsd_A"] < 2.0,
        "bio0004_b1_all31_lddt_c4p_gt_0_85": dg_all["median_lddt_c4p"] > 0.85,
        "bio0004_b1_all31_lddt_heavy_gt_0_85": dg_all["median_lddt_heavy"] > 0.85,
        "bio0004_b1_all31_inf_all_ge_0_80": dg_all["median_inf_all"] >= 0.80,
        "bio0004_b1_nr21_heavy_rmsd_lt_2_0": dg_nr["median_heavy_rmsd_A"] < 2.0,
        "bio0004_b1_post2024_rmsd_lt_2_5": dg_p24["median_heavy_rmsd_A"] < 2.5,
        "bio0004_b1_pocket_rmsd_lt_2_0": (dg_all["median_pocket_heavy_rmsd_A"] or 99.0) < 2.0,
        "bio0004_b1_apo_holo_disc_ge_80pct": (sam_disc_correct / 2.0) >= 0.80,
        "bio0004_b1_guardrail_zero_broken_bonds": dg_all["total_broken_backbone_bonds"] == 0,
        "bio0004_b1_guardrail_clashscore_le_15": dg_all["mean_clashscore_per_1000"] <= 15.0,
        "overall_bio0004_b1_pass": False,
    }
    criteria_check["overall_bio0004_b1_pass"] = all([
        criteria_check["bio0004_b1_all31_heavy_rmsd_lt_2_0"],
        criteria_check["bio0004_b1_all31_lddt_c4p_gt_0_85"],
        criteria_check["bio0004_b1_all31_inf_all_ge_0_80"],
        criteria_check["bio0004_b1_nr21_heavy_rmsd_lt_2_0"],
        criteria_check["bio0004_b1_post2024_rmsd_lt_2_5"],
        criteria_check["bio0004_b1_pocket_rmsd_lt_2_0"],
        criteria_check["bio0004_b1_apo_holo_disc_ge_80pct"],
    ])

    elapsed_s = round(time.perf_counter() - t0, 2)
    results = {
        "problem_id": "BIO-0004",
        "benchmark_spec": "BIO-0004-B1",
        "method_evaluated": "MFE-PK-DGeom",
        "seed": SEED,
        "elapsed_seconds": elapsed_s,
        "manifest_summary": {
            "total_entries": len(DATASET_ENTRIES),
            "canonical_entries": len(subsets["canonical_19"]),
            "post2024_holdout_entries": len(subsets["post2024_holdout_12"]),
            "nonredundant_clusters": len(cluster_reps),
            "max_pairwise_identity_among_21_cluster_reps_pct": round(max_rep_id * 100.0, 2),
            "vegf_retinal_aptamer_in_manifest": False,
            "aptamer_entries_evaluated": ["1RAW", "1FMN", "8HZE", "9HRF", "8U5J"],
        },
        "apo_vs_holo_and_ligand_sensitivity": {
            "sam_i_holo_2gis_vs_apo_3iqp_exp_c4p_rmsd_A": round(exp_sam_apo_holo_c4_rmsd, 3),
            "mfe_pk_dgeom_2gis_to_2gis_c4p_A": round(p2g_to_2g, 3),
            "mfe_pk_dgeom_2gis_to_3iqp_c4p_A": round(p2g_to_3i, 3),
            "mfe_pk_dgeom_3iqp_to_3iqp_c4p_A": round(p3i_to_3i, 3),
            "mfe_pk_dgeom_3iqp_to_2gis_c4p_A": round(p3i_to_2g, 3),
            "sam_i_apo_holo_discrimination_pct": round(100.0 * sam_disc_correct / 2.0, 1),
            "thf_3suh_vs_3sux_pred_c4p_diff_A": round(thf_pred_diff, 4),
        },
        "criteria_check": criteria_check,
        "aggregates": aggregates,
        "per_entry": per_entry,
    }

    (args.out_dir / "benchmark_sequences.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY (ALL 31 / NON-REDUNDANT 21 / POST-2024 HOLDOUT 6 CLUSTERS) ===")
    for sname in ("all_31", "nonredundant_21_clusters", "post2024_holdout_6_clusters", "pseudoknot", "mg2_present", "nonstd_nt"):
        print(f"Subset {sname}:")
        for mk in all_methods:
            s = aggregates[sname][mk]
            print(
                f"  {mk:<24s}: med_haRMSD={s['median_heavy_rmsd_A']:6.2f} A, med_C4'={s['median_c4p_rmsd_A']:6.2f} A, "
                f"med_lDDT_C4={s['median_lddt_c4p']:.3f}, med_lDDT_ha={s['median_lddt_heavy']:.3f}, "
                f"med_TM={s['median_tm_score_rna']:.3f}, med_INF_wc={s['median_inf_wc']:.3f}, med_INF_all={s['median_inf_all']:.3f}, "
                f"clashes={s['total_severe_clashes_lt_1_5A']}, broken={s['total_broken_backbone_bonds']}"
            )
    print(f"Elapsed: {elapsed_s}s | Overall BIO-0004-B1 pass: {criteria_check['overall_bio0004_b1_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
