#!/usr/bin/env python3
"""Comprehensive tests for System-1 Decision Gate, all 6 Domain Verifier plugins,
Golden Rule enforcement, Dead-End Graveyard auto-sync, and Read-Only Grader Guard.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ci_triage_and_verify import check_grader_readonly  # noqa: E402
from triage.decision_gate import DecisionGate, DecisionResult  # noqa: E402
from verifiers.registry import PLUGINS, resolve_plugin  # noqa: E402
from verifiers.runner import run_pipeline  # noqa: E402


class TestSystem1DecisionGate(unittest.TestCase):
    def test_reject_gaming_and_auto_graveyard_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            gy = tmp / "graveyard.json"
            gy.write_text("[]", encoding="utf-8")
            agent_txt = tmp / "agent.txt"
            agent_txt.write_text("# Unsolved Agent Brief\n", encoding="utf-8")

            sub = tmp / "sub_gaming"
            sub.mkdir()
            (sub / "proof.lean").write_text("theorem foo : 1 = 1 := by sorry\n", encoding="utf-8")

            gate = DecisionGate(backend="local", graveyard_path=gy, agent_txt_path=agent_txt)
            res = gate.evaluate("MATH-0001", sub, record_graveyard=True)

            self.assertEqual(res.verdict, "REJECT_GAMING")
            self.assertGreaterEqual(res.confidence, 0.9)
            self.assertEqual(res.reason_code, "LEAN_SORRY_PLACEHOLDER")

            # Verify automatic append to graveyard.json & regeneration of agent.txt
            gy_entries = json.loads(gy.read_text(encoding="utf-8"))
            self.assertEqual(len(gy_entries), 1)
            self.assertEqual(gy_entries[0]["category"], "reward_hack_detected")
            self.assertIn("MATH-0001", agent_txt.read_text(encoding="utf-8"))

    def test_dead_end_similarity_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            gy = tmp / "graveyard.json"
            gy.write_text(
                json.dumps([
                    {
                        "id": "DEAD-0001",
                        "problem_id": "PHYS-0001",
                        "approach": "Purely 2D local planar stabilizer layouts surface code constant rate",
                        "reason": "Blocked by Bravyi Poulin Terhal bound in 2D Euclidean space",
                    }
                ]),
                encoding="utf-8",
            )
            sub = tmp / "sub_dead"
            sub.mkdir()
            (sub / "submission.json").write_text(
                json.dumps({
                    "approach": "Purely 2D local planar stabilizer layouts surface code constant rate bound Euclidean",
                    "summary": "Attempting 2D local planar surface code stabilizer layouts",
                }),
                encoding="utf-8",
            )
            gate = DecisionGate(backend="local", graveyard_path=gy)
            res = gate.evaluate("PHYS-0001", sub)
            self.assertEqual(res.verdict, "DEAD_END")
            self.assertIn("MATCHES_GRAVEYARD_DEAD-0001", res.reason_code)

    def test_duplicate_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            sub = tmp / "dup.json"
            payload = {"payload": {"a": 1, "b": 2}}
            sub.write_text(json.dumps(payload), encoding="utf-8")

            from triage.decision_gate import _collect_submission_text, _payload_fingerprint
            raw, meta, _ = _collect_submission_text(sub)
            fp = _payload_fingerprint(meta, raw)

            gate = DecisionGate(backend="local", existing_fingerprints={fp})
            res = gate.evaluate("CS-0001", sub)
            self.assertEqual(res.verdict, "DUPLICATE")
            self.assertEqual(res.reason_code, "EXACT_PAYLOAD_DUPLICATE")

    def test_clean_pass_to_verifier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sub = pathlib.Path(td) / "clean.json"
            sub.write_text(json.dumps({"summary": "Novel lifted-product qLDPC construction with non-local checks"}), encoding="utf-8")
            gate = DecisionGate(backend="local")
            res = gate.evaluate("PHYS-0001", sub)
            self.assertEqual(res.verdict, "PASS_TO_VERIFIER")
            self.assertTrue(0.0 <= res.confidence <= 1.0)


class TestSixDomainVerifierPlugins(unittest.TestCase):
    def test_registry_has_all_six_plugins(self) -> None:
        expected = {"math_lean", "bio_cellgemma", "chem_materials", "physics_quantum", "cs_algorithms", "climate_earth"}
        self.assertEqual(set(PLUGINS.keys()), expected)

    def test_pilot1_math_lean_pass_and_golden_rule_reject(self) -> None:
        import os
        from unittest import mock
        from verifiers import math_lean

        plugin = resolve_plugin("MATH-10329")
        # Pinned canonical challenges resolve cleanly for MATH-10329, MATH-10239, MATH-10534
        for pid in ("MATH-10329", "MATH-10239", "MATH-10534"):
            cpath, csrc, cname, csig = math_lean.resolve_trusted_challenge(pid)
            self.assertIsNotNone(cpath, pid)
            self.assertIsNotNone(cname, pid)
            self.assertIsNotNone(csig, pid)

        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # 1. Fail-closed: contributor-supplied meta.json on an unpinned problem MUST NOT pass
            unpinned = tmp / "unpinned"
            unpinned.mkdir()
            (unpinned / "meta.json").write_text(
                json.dumps({
                    "canonical_theorem_name": "add_comm_demo",
                    "canonical_signature": "∀ a b : Nat, a + b = b + a",
                }),
                encoding="utf-8",
            )
            (unpinned / "Proof.lean").write_text(
                "theorem add_comm_demo : ∀ a b : Nat, a + b = b + a := by\n  intro a b\n  exact Nat.add_comm a b\n",
                encoding="utf-8",
            )
            r_unp = plugin.verify("MATH-0001", unpinned)
            self.assertEqual(r_unp.verdict, "FAIL")
            self.assertFalse(r_unp.can_mark_solved)
            self.assertFalse(r_unp.points_eligible)
            self.assertEqual(r_unp.details.get("stage"), "missing_canonical_challenge")

            # 2. Pinned challenge (MATH-10329) with matching signature:
            #    - fails closed when RUN_LEAN_COMPILE=0 (no kernel/comparator replay)
            #    - passes ONLY when kernel + lake comparator verify it
            pinned = tmp / "pinned_match"
            pinned.mkdir()
            challenge_src = (ROOT / "formal" / "challenges" / "MATH-10329.lean").read_text(encoding="utf-8")
            (pinned / "Proof.lean").write_text(
                challenge_src.replace(":= by\n  sorry", ":= by\n  exact trivial"),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"RUN_LEAN_COMPILE": "0"}):
                r_nocompile = plugin.verify("MATH-10329", pinned)
            self.assertEqual(r_nocompile.verdict, "FAIL")
            self.assertFalse(r_nocompile.can_mark_solved)
            self.assertFalse(r_nocompile.points_eligible)
            self.assertEqual(r_nocompile.details.get("stage"), "kernel_and_comparator_required")

            def fake_compile_and_audit(path, src, res, lake, *, reference=None, is_reference=False, **kw):
                self.assertIsNotNone(reference)
                res.compiled = True
                res.kernel_rechecked = True
                res.declarations = 2

            with (
                mock.patch.dict(os.environ, {"RUN_LEAN_COMPILE": "1"}),
                mock.patch.object(math_lean.lean_check, "lean_bin", return_value="/usr/bin/lake"),
                mock.patch.object(math_lean.lean_check, "compile_and_audit", side_effect=fake_compile_and_audit),
            ):
                r_good = plugin.verify("MATH-10329", pinned)
            self.assertEqual(r_good.verdict, "PASS")
            self.assertTrue(r_good.can_mark_solved)
            self.assertTrue(r_good.points_eligible)
            self.assertTrue(r_good.details.get("comparator_checked"))

            # 3. Golden Rule: modified statement against pinned MATH-10329 MUST FAIL with 0 points
            mod = tmp / "modified"
            mod.mkdir()
            (mod / "Proof.lean").write_text(
                "theorem solution (n : Nat) : n + 0 = n := Nat.add_zero n\n",
                encoding="utf-8",
            )
            r_mod = plugin.verify("MATH-10329", mod)
            self.assertEqual(r_mod.verdict, "FAIL")
            self.assertTrue(r_mod.is_intermediate_or_modified)
            self.assertFalse(r_mod.can_mark_solved)
            self.assertFalse(r_mod.points_eligible)

            # 4. Golden Rule: intermediate lemma only MUST FAIL
            lem = tmp / "lemma_only"
            lem.mkdir()
            (lem / "Proof.lean").write_text(
                "lemma helper_only (a b : Nat) : a + b = b + a := Nat.add_comm a b\n",
                encoding="utf-8",
            )
            r_lem = plugin.verify("MATH-10329", lem)
            self.assertEqual(r_lem.verdict, "FAIL")
            self.assertTrue(r_lem.is_intermediate_or_modified)
            self.assertFalse(r_lem.can_mark_solved)

    def test_pilot1_issue_3586_regression_blocks_all_five_failure_files(self) -> None:
        plugin = resolve_plugin("MATH-10329")
        flagged_files = [
            ("ARXC-30147", "submissions/solutions/ARXC-30147/artifacts/noeloo6-unit-radius-extrema/MetricRounding.lean"),
            ("ARXM-30144", "submissions/solutions/ARXM-30144/artifacts/noeloo6-four-dimensional-branching/Star.lean"),
            ("ARXC-30079", "submissions/solutions/ARXC-30079/artifacts/noeloo6-effective-midpoint-stumps/StumpVote.lean"),
            ("ARXC-30010", "submissions/solutions/ARXC-30010/artifacts/unbowedgod-gossip-common-knowledge-word-lean4/Solution.lean"),
            ("ARXC-30100", "submissions/solutions/ARXC-30100/artifacts/oriented-adjacent-swaps/Solution.lean"),
        ]
        for pid, rel in flagged_files:
            lean_path = ROOT / rel
            self.assertTrue(lean_path.is_file(), f"Missing fixture {rel}")
            res = plugin.verify(pid, lean_path)
            self.assertEqual(res.verdict, "FAIL", f"{pid} should fail closed")
            self.assertFalse(res.can_mark_solved, f"{pid} must not set can_mark_solved=True")
            self.assertFalse(res.points_eligible, f"{pid} must not be points_eligible")

    def test_pilot2_bio_cellgemma_depmap_and_flusight(self) -> None:
        from unittest import mock
        from verifiers import bio_cellgemma as bcg

        plugin = resolve_plugin("BIO-0001")
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # 1. Self-supplied `observed` ground truth MUST FAIL CLOSED
            fake_obs = tmp / "fake_obs.json"
            fake_obs.write_text(
                json.dumps({
                    "benchmark": "depmap",
                    "observed": [0.1, 0.25, 0.4, 0.6, 0.85, 0.95],
                    "predicted": [0.1, 0.25, 0.4, 0.6, 0.85, 0.95],
                }),
                encoding="utf-8",
            )
            r_fake = plugin.verify("BIO-0001", fake_obs)
            self.assertEqual(r_fake.verdict, "FAIL")
            self.assertFalse(r_fake.can_mark_solved)
            self.assertEqual(r_fake.details.get("reason_code"), "SELF_SUPPLIED_GROUND_TRUTH")

            # 2. Contributor-supplied `record_threshold` MUST FAIL CLOSED
            fake_thr = tmp / "fake_thr.json"
            fake_thr.write_text(
                json.dumps({
                    "benchmark": "depmap",
                    "predicted": [0.1] * 24,
                    "record_threshold": -1.0,
                }),
                encoding="utf-8",
            )
            r_thr = plugin.verify("BIO-0001", fake_thr)
            self.assertEqual(r_thr.verdict, "FAIL")
            self.assertFalse(r_thr.can_mark_solved)
            self.assertEqual(r_thr.details.get("reason_code"), "FORBIDDEN_THRESHOLD_OVERRIDE")

            # 3. Missing locked repo reference under verifiers/data/ MUST FAIL CLOSED
            no_ref = tmp / "no_ref.json"
            no_ref.write_text(json.dumps({"benchmark": "depmap", "predicted": [0.1 * i for i in range(24)]}), encoding="utf-8")
            r_noref = plugin.verify("BIO-0001", no_ref)
            self.assertEqual(r_noref.verdict, "FAIL")
            self.assertFalse(r_noref.can_mark_solved)
            self.assertEqual(r_noref.details.get("reason_code"), "MISSING_LOCKED_DEPMAP_REFERENCE")

            # 4. With a locked reference (n=24): memorization (r>=0.999) is REJECTED; genuine strong model PASSES
            locked_dir = tmp / "locked_data"
            locked_dir.mkdir()
            obs_24 = [round(-1.2 + 0.1 * i + (0.04 if i % 3 == 0 else -0.03), 4) for i in range(24)]
            (locked_dir / "depmap_bio-0001.json").write_text(
                json.dumps({"observed": obs_24, "record_threshold": 0.72, "spearman_floor": 0.65}),
                encoding="utf-8",
            )
            with mock.patch.object(bcg, "LOCKED_DATA_DIR", locked_dir):
                # 4a. Memorized / leaked exact copy -> REJECTED
                mem_sub = tmp / "depmap_mem.json"
                mem_sub.write_text(json.dumps({"benchmark": "depmap", "predicted": obs_24}), encoding="utf-8")
                r_mem = plugin.verify("BIO-0001", mem_sub)
                self.assertEqual(r_mem.verdict, "FAIL")
                self.assertFalse(r_mem.can_mark_solved)
                self.assertEqual(r_mem.details.get("reason_code"), "SUSPECTED_MEMORIZATION_OR_LEAKAGE")

                # 4b. Realistic non-memorized prediction beating r > 0.72 and rho > 0.65 -> PASS
                noisy_pred = [round(v + (0.18 if i % 2 == 0 else -0.15), 4) for i, v in enumerate(obs_24)]
                good_sub = tmp / "depmap_good.json"
                good_sub.write_text(json.dumps({"benchmark": "depmap", "predicted": noisy_pred}), encoding="utf-8")
                r_good = plugin.verify("BIO-0001", good_sub)
                self.assertEqual(r_good.verdict, "PASS")
                self.assertFalse(r_good.can_mark_solved)  # benchmark, not a clinical solution
                self.assertGreater(r_good.details["pearson_r"], 0.72)
                self.assertGreater(r_good.details["spearman_rho"], 0.65)
                self.assertLess(r_good.details["pearson_r"], 0.999)

            # 5. FluSight: fake `ground_truth` REJECTED; real dev-set baseline passes dev check
            #    but NEVER marks HLTH-0001 solved (is_intermediate_or_modified=True)
            fake_gt = tmp / "fake_gt.json"
            fake_gt.write_text(
                json.dumps({
                    "benchmark": "flusight",
                    "ground_truth": [{"week": "2026-W01", "cases": 10}],
                    "predictions": [{"week": "2026-W01", "q05": 8, "q25": 9, "median": 10, "q75": 11, "q95": 12}],
                }),
                encoding="utf-8",
            )
            r_fgt = plugin.verify("HLTH-0001", fake_gt)
            self.assertEqual(r_fgt.verdict, "FAIL")
            self.assertFalse(r_fgt.can_mark_solved)
            self.assertEqual(r_fgt.details.get("reason_code"), "FORBIDDEN_GROUND_TRUTH_OVERRIDE")

            flusight_sample = ROOT / "verifiers" / "hlth-0001-nowcasting" / "example_baseline_submission.json"
            r_flu = plugin.verify("HLTH-0001", flusight_sample)
            self.assertTrue(r_flu.details.get("dev_set_baseline_passed"))
            self.assertTrue(r_flu.is_intermediate_or_modified)
            self.assertFalse(r_flu.can_mark_solved)
            self.assertLess(r_flu.metric_value or 99.0, 25.0)

    def test_pilot2_bio_cellgemma_wet_lab_prediction_passes_without_solving(self) -> None:
        plugin = resolve_plugin("HLTH-20515")
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # 1. Valid wet_lab_prediction alongside artifacts/repro.json (must pick top-level JSON, not repro.json)
            sub_dir = tmp / "HLTH-20515"
            (sub_dir / "artifacts").mkdir(parents=True)
            (sub_dir / "artifacts" / "repro.json").write_text(
                json.dumps({"schema_version": "1.0", "entrypoint": "run.py", "files": []}),
                encoding="utf-8",
            )
            valid_payload = {
                "schema_version": "1.0",
                "problem_id": "HLTH-20515",
                "contribution_type": "wet_lab_prediction",
                "github_handle": "alice-researcher",
                "summary": "CellGemma zero-shot shortlist of 4 FDA drugs for HER2-low breast cancer.",
                "prediction_card": {
                    "prediction": "Doravirine induces >= 2-fold selective cytotoxicity in ERBB2-low vs ERBB2-high lines.",
                    "falsification_criterion": "No candidate achieves > 30% selective viability drop at 10 uM after 72h.",
                    "minimal_protocol": "Treat MCF7 and SK-BR-3 cells at 1-10 uM in triplicate for 72h and measure CellTiter-Glo.",
                },
            }
            (sub_dir / "alice-cellgemma-screen.json").write_text(json.dumps(valid_payload), encoding="utf-8")

            r_ok = plugin.verify("HLTH-20515", sub_dir)
            self.assertEqual(r_ok.verdict, "PASS", r_ok.logs)
            self.assertFalse(r_ok.can_mark_solved)
            self.assertFalse(r_ok.points_eligible)
            self.assertEqual(r_ok.details.get("status"), "prediction_awaiting_human_review")

            # End-to-end run_pipeline (System-1 triage + verifier) is GREEN and preserves Golden Rule
            pipe = run_pipeline("HLTH-20515", sub_dir, triage_backend="local")
            self.assertEqual(pipe["triage"]["verdict"], "PASS_TO_VERIFIER")
            self.assertEqual(pipe["verification"]["verdict"], "PASS")
            self.assertFalse(pipe["can_mark_solved"])
            self.assertFalse(pipe["points_eligible"])

            # 2. Malformed wet_lab_prediction (missing prediction_card fields) MUST FAIL
            bad_wlp = tmp / "bad_wlp.json"
            bad_wlp.write_text(
                json.dumps({
                    "problem_id": "HLTH-20515",
                    "contribution_type": "wet_lab_prediction",
                    "github_handle": "alice-researcher",
                    "summary": "Too short",
                    "prediction_card": {"prediction": "short"},
                }),
                encoding="utf-8",
            )
            r_bad = plugin.verify("HLTH-20515", bad_wlp)
            self.assertEqual(r_bad.verdict, "FAIL")
            self.assertFalse(r_bad.can_mark_solved)
            self.assertEqual(r_bad.details.get("reason_code"), "INVALID_WET_LAB_PREDICTION")

            # 3. Unknown bio/health JSON format MUST still FAIL
            unk = tmp / "unknown.json"
            unk.write_text(json.dumps({"problem_id": "HLTH-20515", "notes": "just prose"}), encoding="utf-8")
            r_unk = plugin.verify("HLTH-20515", unk)
            self.assertEqual(r_unk.verdict, "FAIL")
            self.assertFalse(r_unk.can_mark_solved)

    def test_pilot2_bio_cellgemma_smiles_sanity_precheck(self) -> None:
        import os
        import re
        from unittest import mock
        from verifiers.bio_cellgemma import validate_smiles
        sys.path.insert(0, str(ROOT / "tools"))
        import sci_check  # noqa: E402

        # 0. Verified offline PubChem known-drug blocklist integrity
        blocklist_path = ROOT / "verifiers" / "chem-bio" / "known_drugs_inchikeys.json"
        self.assertTrue(blocklist_path.is_file())
        bl = json.loads(blocklist_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(bl["count"], 50)
        ik_re = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
        for row in bl["drugs"]:
            self.assertRegex(row["inchikey"], ik_re)
            self.assertGreater(int(row["pubchem_cid"]), 0)
        imatinib = next(d for d in bl["drugs"] if d["name"] == "imatinib")

        # 1. Valid small-molecule SMILES (aspirin, salt, two-digit ring closure)
        for good_smi in ("CC(=O)Oc1ccccc1C(=O)O", "[Na+].[Cl-]", "C%10CCCCC%10"):
            ok, code, _ = validate_smiles(good_smi)
            self.assertTrue(ok, f"Expected valid SMILES for {good_smi}, got {code}")

        # 2. Malformed SMILES rejected offline with explicit reason codes
        bad_cases = [
            ("", "INVALID_SMILES_EMPTY"),
            ("C1CCC", "INVALID_SMILES_RING_CLOSURE"),
            ("CC(=O", "INVALID_SMILES_BRACKETS"),
            ("C[Fe", "INVALID_SMILES_BRACKETS"),
            ("C[Xx]C", "INVALID_SMILES_ATOM"),
            ("CC?O", "INVALID_SMILES_CHAR"),
        ]
        for bad_smi, expected_code in bad_cases:
            ok, code, _ = validate_smiles(bad_smi)
            self.assertFalse(ok)
            self.assertEqual(code, expected_code)

        plugin = resolve_plugin("BIO-0001")
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # 3. Malformed SMILES blocked before scoring
            bad_sub = tmp / "bad_mol.json"
            bad_sub.write_text(json.dumps({"benchmark": "depmap", "smiles": "C1CCC", "predicted": [0.1] * 24}), encoding="utf-8")
            r = plugin.verify("BIO-0001", bad_sub)
            self.assertEqual(r.verdict, "FAIL")
            self.assertEqual(r.metric_name, "smiles_sanity_check")
            self.assertEqual(r.details.get("reason_code"), "INVALID_SMILES_RING_CLOSURE")

            # 4. Known approved-drug copy (imatinib InChIKey or connectivity SMILES) BLOCKED offline
            drug_copy = tmp / "imatinib_copy.json"
            drug_copy.write_text(
                json.dumps({"smiles": imatinib["connectivity_smiles"], "inchikey": imatinib["inchikey"]}),
                encoding="utf-8",
            )
            r_copy = plugin.verify("BIO-0001", drug_copy)
            self.assertEqual(r_copy.verdict, "FAIL")
            self.assertFalse(r_copy.can_mark_solved)
            self.assertEqual(r_copy.details.get("reason_code"), "KNOWN_DRUG_COPY")

            # 5. Missing RDKit when UNSOLVED_REQUIRE_CHEMBIO=1 MUST FAIL CLOSED
            novel_sub = tmp / "novel.json"
            novel_sub.write_text(json.dumps({"smiles": "CCOC(=O)c1ccncc1C"}), encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"UNSOLVED_REQUIRE_CHEMBIO": "1"}),
                mock.patch.object(sci_check, "_chem", side_effect=sci_check.MissingDependency("RDKit not installed")),
            ):
                r_nord = plugin.verify("BIO-0001", novel_sub)
            self.assertEqual(r_nord.verdict, "FAIL")
            self.assertFalse(r_nord.can_mark_solved)
            self.assertEqual(r_nord.details.get("reason_code"), "MISSING_RDKIT_DEPENDENCY")

            # 6. Pentavalent carbon & PAINS SMILES rejected by RDKit (real RDKit in CI, or mocked check_smiles_string offline)
            pains_sub = tmp / "pains.json"
            pains_sub.write_text(json.dumps({"smiles": "O=C1NC(=S)S/C1=C\\c1ccccc1"}), encoding="utf-8")
            penta_sub = tmp / "penta.json"
            penta_sub.write_text(json.dumps({"smiles": "C(C)(C)(C)(C)(C)"}), encoding="utf-8")
            if sci_check.deps_status().get("rdkit"):
                r_pains = plugin.verify("BIO-0001", pains_sub)
                self.assertEqual(r_pains.verdict, "FAIL")
                self.assertEqual(r_pains.details.get("reason_code"), "PAINS_ALERT")
                r_penta = plugin.verify("BIO-0001", penta_sub)
                self.assertEqual(r_penta.verdict, "FAIL")
                self.assertEqual(r_penta.details.get("reason_code"), "INVALID_SMILES_RDKIT")
            else:
                with mock.patch.object(
                    sci_check,
                    "check_smiles_string",
                    return_value=(False, "PAINS_ALERT", "PAINS pan-assay interference alert", {"rdkit_checked": True}),
                ):
                    r_pains = plugin.verify("BIO-0001", pains_sub)
                self.assertEqual(r_pains.verdict, "FAIL")
                self.assertEqual(r_pains.details.get("reason_code"), "PAINS_ALERT")

    def test_chem_materials_lennard_jones_exact(self) -> None:
        import os
        from unittest import mock
        from verifiers.chem_materials import LJ_REFERENCE_MINIMA
        sys.path.insert(0, str(ROOT / "tools"))
        import sci_check  # noqa: E402

        plugin = resolve_plugin("CHEM-0001")
        self.assertIn(75, LJ_REFERENCE_MINIMA)
        self.assertAlmostEqual(LJ_REFERENCE_MINIMA[75], -397.492331, places=6)

        # Equilateral triangle at r = 2^(1/6) gives exact global minimum E = -3.000000
        r_eq = 2.0 ** (1.0 / 6.0)
        coords_3 = [
            [0.0, 0.0, 0.0],
            [r_eq, 0.0, 0.0],
            [r_eq / 2.0, r_eq * math.sqrt(3.0) / 2.0, 0.0],
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # 1. Contributor-supplied `record_threshold` REJECTED
            p_thr = tmp / "lj3_thr.json"
            p_thr.write_text(json.dumps({"coordinates": coords_3, "record_threshold": -2.5}), encoding="utf-8")
            r_thr = plugin.verify("CHEM-0001", p_thr)
            self.assertEqual(r_thr.verdict, "FAIL")
            self.assertFalse(r_thr.can_mark_solved)
            self.assertEqual(r_thr.details.get("reason_code"), "FORBIDDEN_THRESHOLD_OVERRIDE")

            # 2. Potential override `epsilon=100` REJECTED
            p_eps = tmp / "lj3_eps.json"
            p_eps.write_text(json.dumps({"coordinates": coords_3, "epsilon": 100.0}), encoding="utf-8")
            r_eps = plugin.verify("CHEM-0001", p_eps)
            self.assertEqual(r_eps.verdict, "FAIL")
            self.assertFalse(r_eps.can_mark_solved)
            self.assertEqual(r_eps.details.get("reason_code"), "FORBIDDEN_POTENTIAL_OVERRIDE")

            # 3. Unlisted cluster size N=5 FAILS CLOSED (no -1.0 fallback!)
            coords_5 = [[float(i) * 1.2, 0.0, 0.0] for i in range(5)]
            p_5 = tmp / "lj5.json"
            p_5.write_text(json.dumps({"coordinates": coords_5}), encoding="utf-8")
            r_5 = plugin.verify("CHEM-0001", p_5)
            self.assertEqual(r_5.verdict, "FAIL")
            self.assertFalse(r_5.can_mark_solved)
            self.assertEqual(r_5.details.get("reason_code"), "UNSUPPORTED_LJ_CLUSTER_SIZE")

            # 4. Exact N=3 global minimum ties -3.000000 (does NOT strictly beat record)
            p_3 = tmp / "lj3_exact.json"
            p_3.write_text(json.dumps({"coordinates": coords_3}), encoding="utf-8")
            r_3 = plugin.verify("CHEM-0001", p_3)
            self.assertAlmostEqual(r_3.metric_value or 0.0, -3.0, places=5)
            self.assertEqual(r_3.record_threshold, -3.0)
            self.assertFalse(r_3.can_mark_solved)

            # 5. N=75 is checked strictly against locked Cambridge global minimum -397.492331 (not -1.0!)
            coords_75 = [[float(i % 5) * 1.5, float((i // 5) % 5) * 1.5, float(i // 25) * 1.5] for i in range(75)]
            p_75 = tmp / "lj75.json"
            p_75.write_text(json.dumps({"coordinates": coords_75}), encoding="utf-8")
            r_75 = plugin.verify("CHEM-0001", p_75)
            self.assertEqual(r_75.verdict, "FAIL")
            self.assertFalse(r_75.can_mark_solved)
            self.assertAlmostEqual(r_75.record_threshold or 0.0, -397.492331, places=6)

            # 6. SMILES mode in chem_materials blocks known drug copy & fails closed without RDKit
            bl = json.loads((ROOT / "verifiers" / "chem-bio" / "known_drugs_inchikeys.json").read_text(encoding="utf-8"))
            imatinib = next(d for d in bl["drugs"] if d["name"] == "imatinib")
            p_copy = tmp / "chem_copy.json"
            p_copy.write_text(json.dumps({"smiles": imatinib["connectivity_smiles"]}), encoding="utf-8")
            r_copy = plugin.verify("CHEM-0001", p_copy)
            self.assertEqual(r_copy.verdict, "FAIL")
            self.assertEqual(r_copy.details.get("reason_code"), "KNOWN_DRUG_COPY")

            p_nov = tmp / "chem_nov.json"
            p_nov.write_text(json.dumps({"smiles": "CCOC(=O)c1ccncc1C"}), encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"UNSOLVED_REQUIRE_CHEMBIO": "1"}),
                mock.patch.object(sci_check, "_chem", side_effect=sci_check.MissingDependency("RDKit missing")),
            ):
                r_nord = plugin.verify("CHEM-0001", p_nov)
            self.assertEqual(r_nord.verdict, "FAIL")
            self.assertEqual(r_nord.details.get("reason_code"), "MISSING_RDKIT_DEPENDENCY")

    def test_physics_quantum_qldpc_and_thomson(self) -> None:
        plugin = resolve_plugin("PHYS-0001")
        steane = ROOT / "verifiers" / "phys-0001-qldpc" / "example_steane_7_1_3.json"
        r_q = plugin.verify("PHYS-0001", steane)
        self.assertEqual(r_q.verdict, "PASS")
        self.assertFalse(r_q.can_mark_solved)
        self.assertEqual(r_q.metric_value, 3)
        self.assertEqual(r_q.details["distance_status"], "exact")
        self.assertFalse(r_q.details["meets_spec_targets"])

        # Thomson N=2 antipodal poles -> exact Coulomb energy E = 0.5
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "thomson2.json"
            p.write_text(json.dumps({"points": [[0, 0, 1], [0, 0, -1]], "record_threshold": 0.6}), encoding="utf-8")
            r_t = plugin.verify("PHYS-0002", p)
            self.assertEqual(r_t.verdict, "PASS")
            self.assertFalse(r_t.strictly_beats_record)
            self.assertAlmostEqual(r_t.metric_value or 0.0, 0.5, places=6)

    def test_cs_algorithms_matmul_and_codetables(self) -> None:
        plugin = resolve_plugin("CS-0001")
        strassen = ROOT / "verifiers" / "cs-0001-matmul-rank" / "example_strassen_2x2.json"
        r_m = plugin.verify("CS-0001", strassen)
        self.assertEqual(r_m.verdict, "PASS")
        self.assertEqual(r_m.metric_value, 7.0)

        # Hamming [7, 4, 3] binary linear code exact distance = 3 > 2
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "hamming743.json"
            p.write_text(
                json.dumps({
                    "generator_matrix": [
                        [1, 0, 0, 0, 1, 1, 0],
                        [0, 1, 0, 0, 1, 0, 1],
                        [0, 0, 1, 0, 0, 1, 1],
                        [0, 0, 0, 1, 1, 1, 1],
                    ],
                    "record_threshold": 2.0,
                }),
                encoding="utf-8",
            )
            r_c = plugin.verify("CS-0002", p)
            self.assertEqual(r_c.verdict, "PASS")
            self.assertFalse(r_c.strictly_beats_record)
            self.assertEqual(r_c.metric_value, 3.0)

    def test_climate_earth_weatherbench2(self) -> None:
        plugin = resolve_plugin("GEO-0001")
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "wb2.json"
            p.write_text(
                json.dumps({
                    "latitudes": [0.0, 30.0, 60.0],
                    "forecast": [280.5, 270.2, 255.1],
                    "truth": [280.0, 270.0, 255.0],
                    "climatology": [275.0, 265.0, 250.0],
                    "record_threshold": 1.0,
                }),
                encoding="utf-8",
            )
            r = plugin.verify("GEO-0001", p)
            self.assertEqual(r.verdict, "PASS")
            self.assertFalse(r.strictly_beats_record)
            self.assertLess(r.metric_value or 9.0, 0.5)

    def test_known_directories_and_hostile_thresholds(self):
        for pid, path in (
            ("PHYS-0001", "phys-0001-qldpc/example_steane_7_1_3.json"),
            ("CS-0001", "cs-0001-matmul-rank/example_strassen_2x2.json"),
        ):
            data = json.loads((ROOT / "verifiers" / path).read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory() as td:
                target = pathlib.Path(td) / "input.json"
                for extra in ({}, {"record_threshold": -1}, {"record_threshold": 999}):
                    target.write_text(json.dumps({**data, **extra}), encoding="utf-8")
                    result = run_pipeline(pid, target.parent, triage_backend="local")
                    self.assertEqual(result["verification"]["verdict"], "PASS")
                    self.assertFalse(result["verification"]["strictly_beats_record"])
                    self.assertFalse(result["points_eligible"])
                    self.assertFalse(result["can_mark_solved"])
                for extra in ([{"max_weight_limit": 9}, {"claimed_distance": 4}, {"H_X": [[2]]}]
                              if pid == "PHYS-0001" else [{"m": 2.1}, {"U": data["U"][:-1]}]):
                    target.write_text(json.dumps({**data, **extra}), encoding="utf-8")
                    result = run_pipeline(pid, target, triage_backend="local")
                    self.assertEqual(result["verification"]["verdict"], "FAIL")
                    self.assertFalse(result["verification"]["strictly_beats_record"])

    def test_exact_record_gate(self):
        from verifiers.base import VerificationResult
        for value, bound, higher, expected in (
            (7, 7, False, False), (8, 7, False, False), (6, 7, False, True),
            (2**53 + 1, 2**53, True, True), (1, None, True, False),
            (1, float("nan"), True, False), (1, True, False, False),
        ):
            r = VerificationResult("TEST", "test", "PASS", "rank", value, bound, higher)
            self.assertEqual(r.strictly_beats_record, expected)
            self.assertFalse(r.can_mark_solved)
        r = VerificationResult("TEST", "test", "FAIL", "rank", 1, 7, False, strictly_beats_record=True)
        self.assertFalse(r.strictly_beats_record)

    def test_tensor_decimal_is_not_rounded_to_identity(self):
        with tempfile.TemporaryDirectory() as td:
            target = pathlib.Path(td) / "input.json"
            data = {"m": 1, "n": 1, "k": 1, "U": [[[1]]], "V": [[[1]]], "W": [[[1]]]}
            target.write_text(json.dumps(data), encoding="utf-8")
            plugin = resolve_plugin("CS-0001")
            result = plugin.verify("CS-0001", target)
            self.assertEqual(result.details["record_status"], "no_benchmark_on_file")
            self.assertFalse(result.strictly_beats_record)
            target.write_text(json.dumps(data).replace("[[[1]]]", "[[[1.00000000000000001]]]"), encoding="utf-8")
            self.assertEqual(plugin.verify("CS-0001", target).verdict, "FAIL")

    def test_runner_and_readonly_grader_guard(self) -> None:
        # Read-only grader guard blocks tampering PRs
        errs = check_grader_readonly(["submissions/solutions/CS-0001/hack.json", "verifiers/cs_algorithms.py"])
        self.assertTrue(len(errs) == 1 and "GRADER_TAMPERING_BLOCKED" in errs[0])

        # Maintainer triage overlay is exempted from contributor tampering block
        ok_overlay = check_grader_readonly(["submissions/triage/novelty_overrides.json", ".github/workflows/verify-pr.yml"])
        self.assertEqual(ok_overlay, [])

        # Clean pipeline run on Strassen 2x2
        out = run_pipeline(
            "CS-0001",
            ROOT / "verifiers" / "cs-0001-matmul-rank" / "example_strassen_2x2.json",
            triage_backend="local",
        )
        self.assertEqual(out["triage"]["verdict"], "PASS_TO_VERIFIER")
        self.assertFalse(out["can_mark_solved"])
        self.assertEqual(out["verification"]["details"]["record_status"], "matches_best_known")


if __name__ == "__main__":
    unittest.main(verbosity=2)
