#!/usr/bin/env python3
"""Unit tests for the HLTH-20006 CGM hypoglycemia & Parkes Error Grid verifier (pure stdlib)."""
from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFIER_DIR = ROOT / "verifiers" / "hlth-20006-cgm-hypoglycemia"
VERIFY_PY = VERIFIER_DIR / "verify.py"
UNSOLVED_PY = ROOT / "tools" / "unsolved.py"

sys.path.insert(0, str(VERIFIER_DIR))
import verify as hlth20006  # noqa: E402


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


class TestHLTH20006Verifier(unittest.TestCase):
    def test_baseline_passes_direct_and_unsolved_cli(self) -> None:
        sub = VERIFIER_DIR / "example_baseline_submission.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(res.stdout)
        self.assertTrue(report["verified"])
        self.assertEqual(report["problem_id"], "HLTH-20006")
        self.assertEqual(report["benchmark_mode"], "public_dev_set")
        self.assertLess(report["mean_wis"], report["persistence_baseline_wis"])
        self.assertGreaterEqual(report["l1_event_sensitivity"], 0.85)
        self.assertGreaterEqual(report["l2_event_sensitivity"], 0.85)
        self.assertEqual(report["parkes_hypo_zone_de_count"], 0)
        self.assertFalse(report["suspected_overfit"])

        res_cli = _run_cli([sys.executable, str(UNSOLVED_PY), "verify", "HLTH-20006", str(sub)])
        self.assertEqual(res_cli.returncode, 0, res_cli.stdout + res_cli.stderr)

    def test_persistence_fails(self) -> None:
        sub = VERIFIER_DIR / "example_persistence_fails.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 1)
        report = json.loads(res.stdout)
        self.assertFalse(report["verified"])
        self.assertEqual(report["l1_events_hit"], 0)
        self.assertEqual(report["l2_events_hit"], 0)
        self.assertLess(report["effective_time_gain_min"], hlth20006.EFFECTIVE_GAIN_MIN)

    def test_constant_bias_fails(self) -> None:
        sub = VERIFIER_DIR / "example_constant_bias_fails.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 1)
        report = json.loads(res.stdout)
        self.assertFalse(report["verified"])
        self.assertGreater(abs(report["mean_bias_mg_dl"]), hlth20006.BIAS_ABS_MAX)
        self.assertGreater(report["false_alerts_per_day"], hlth20006.FALSE_ALERTS_PER_DAY_MAX)
        self.assertLess(report["effective_time_gain_min"], hlth20006.EFFECTIVE_GAIN_MIN)

    def test_memorized_overfit_fails(self) -> None:
        sub = VERIFIER_DIR / "example_memorized_overfit_fails.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 1)
        report = json.loads(res.stdout)
        self.assertFalse(report["verified"])
        self.assertTrue(report["suspected_overfit"])

    def test_parkes_t1_zones(self) -> None:
        self.assertEqual(hlth20006.parkes_t1_zone(100.0, 105.0), "A")
        self.assertEqual(hlth20006.parkes_t1_zone(100.0, 155.0), "B")
        self.assertEqual(hlth20006.parkes_t1_zone(70.0, 160.0), "C")
        self.assertEqual(hlth20006.parkes_t1_zone(50.0, 140.0), "D")
        self.assertEqual(hlth20006.parkes_t1_zone(300.0, 50.0), "D")
        self.assertEqual(hlth20006.parkes_t1_zone(40.0, 320.0), "E")

    def test_compression_low_excluded(self) -> None:
        cohort = hlth20006.generate_dev_cohort()
        p05 = next(p for p in cohort if p["patient_id"] == "P05_compression_artifact_and_hypo")
        events = hlth20006.detect_hypo_events(p05["cgm_mg_dl"], 70.0)
        self.assertEqual(len(events), 1)
        self.assertGreater(events[0][0], 100)

    def test_malformed_inputs_rejected(self) -> None:
        cohort = hlth20006.generate_dev_cohort()
        base = json.loads((VERIFIER_DIR / "example_baseline_submission.json").read_text(encoding="utf-8"))

        # Missing patient
        p1 = copy.deepcopy(base)
        del p1["predictions"]["P01_meal_bolus_stack"]
        ok, rep = hlth20006.verify_submission(p1, cohort)
        self.assertFalse(ok)
        self.assertIn("missing predictions list", rep["error"])

        # Missing step
        p2 = copy.deepcopy(base)
        p2["predictions"]["P01_meal_bolus_stack"].pop()
        ok, rep = hlth20006.verify_submission(p2, cohort)
        self.assertFalse(ok)
        self.assertIn("missing step", rep["error"])

        # Non-monotone quantiles
        p3 = copy.deepcopy(base)
        row = p3["predictions"]["P01_meal_bolus_stack"][0]
        row["q25"] = row["q75"] + 1.0
        ok, rep = hlth20006.verify_submission(p3, cohort)
        self.assertFalse(ok)
        self.assertIn("non-monotone", rep["error"])

        # Narrow 90% interval (< 4.0)
        p4 = copy.deepcopy(base)
        row = p4["predictions"]["P01_meal_bolus_stack"][0]
        med = row["median"]
        row.update({"q05": med - 1.0, "q25": med - 0.5, "q75": med + 0.5, "q95": med + 1.0})
        ok, rep = hlth20006.verify_submission(p4, cohort)
        self.assertFalse(ok)
        self.assertIn("90% interval width", rep["error"])

        # Non-boolean alert flag
        p5 = copy.deepcopy(base)
        p5["predictions"]["P01_meal_bolus_stack"][0]["alert_l1"] = 1
        ok, rep = hlth20006.verify_submission(p5, cohort)
        self.assertFalse(ok)
        self.assertIn("must be boolean", rep["error"])

        # NaN value
        p6 = copy.deepcopy(base)
        p6["predictions"]["P01_meal_bolus_stack"][0]["median"] = float("nan")
        ok, rep = hlth20006.verify_submission(p6, cohort)
        self.assertFalse(ok)
        self.assertIn("out-of-range", rep["error"])

    def test_dump_cohort_and_custom_cohort(self) -> None:
        dump = _run_cli([sys.executable, str(VERIFY_PY), "--dump-cohort"])
        self.assertEqual(dump.returncode, 0, dump.stderr)
        doc = json.loads(dump.stdout)
        self.assertEqual(len(doc["cohort"]), 6)
        self.assertEqual(len(doc["cohort"][0]["cgm_mg_dl"]), hlth20006.N_STEPS)

        with tempfile.TemporaryDirectory() as tmp:
            cohort_path = pathlib.Path(tmp) / "cohort.json"
            cohort_path.write_text(dump.stdout, encoding="utf-8")
            sub = VERIFIER_DIR / "example_baseline_submission.json"
            res = _run_cli([sys.executable, str(VERIFY_PY), str(sub), "--cohort", str(cohort_path)])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            rep = json.loads(res.stdout)
            self.assertEqual(rep["benchmark_mode"], "custom_cohort")
            self.assertTrue(rep["verified"])


if __name__ == "__main__":
    unittest.main()
