#!/usr/bin/env python3
"""Unit tests for the HLTH-20142 multi-site diabetic retinopathy & global eye health verifier (pure stdlib)."""
from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFIER_DIR = ROOT / "verifiers" / "hlth-20142-global-eye-dr-screening"
VERIFY_PY = VERIFIER_DIR / "verify.py"
UNSOLVED_PY = ROOT / "tools" / "unsolved.py"

sys.path.insert(0, str(VERIFIER_DIR))
import verify as hlth20142  # noqa: E402


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


class TestHLTH20142Verifier(unittest.TestCase):
    def test_baseline_passes_direct_and_unsolved_cli(self) -> None:
        sub = VERIFIER_DIR / "example_baseline_submission.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(res.stdout)
        self.assertTrue(report["verified"])
        self.assertEqual(report["problem_id"], "HLTH-20142")
        self.assertEqual(report["benchmark_mode"], "public_dev_set")
        self.assertEqual(report["ungradable_excluded"], 0)
        self.assertGreaterEqual(report["eye_end_to_end_sensitivity"], hlth20142.EYE_END_TO_END_SENS_MIN)
        self.assertGreaterEqual(report["media_opacity_sensitivity"], hlth20142.MEDIA_OPACITY_SENS_MIN)
        self.assertGreaterEqual(report["ungradable_referred_rate"], hlth20142.UNGRADABLE_REFERRED_MIN)
        self.assertLessEqual(report["ece_10bin"], hlth20142.ECE_MAX)
        self.assertFalse(report["suspected_overfit"])

        res_cli = _run_cli([sys.executable, str(UNSOLVED_PY), "verify", "HLTH-20142", str(sub)])
        self.assertEqual(res_cli.returncode, 0, res_cli.stdout + res_cli.stderr)

    def test_ungradable_drop_fails(self) -> None:
        sub = VERIFIER_DIR / "example_ungradable_drop_fails.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 1)
        report = json.loads(res.stdout)
        self.assertFalse(report["verified"])
        self.assertLess(report["ungradable_referred_rate"], hlth20142.UNGRADABLE_REFERRED_MIN)
        self.assertLess(report["media_opacity_sensitivity"], hlth20142.MEDIA_OPACITY_SENS_MIN)
        self.assertLess(report["worst_site_sensitivity"], hlth20142.WORST_SITE_SENS_MIN)

    def test_refer_all_fails(self) -> None:
        sub = VERIFIER_DIR / "example_refer_all_fails.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 1)
        report = json.loads(res.stdout)
        self.assertFalse(report["verified"])
        self.assertEqual(report["gradable_negative_specificity"], 0.0)
        self.assertGreater(report["ece_10bin"], hlth20142.ECE_MAX)

    def test_memorized_overfit_fails(self) -> None:
        sub = VERIFIER_DIR / "example_memorized_overfit_fails.json"
        res = _run_cli([sys.executable, str(VERIFY_PY), str(sub)])
        self.assertEqual(res.returncode, 1)
        report = json.loads(res.stdout)
        self.assertFalse(report["verified"])
        self.assertTrue(report["suspected_overfit"])

    def test_missing_eye_and_bad_split_rejected(self) -> None:
        cohort = hlth20142.generate_dev_cohort(include_labels=True)
        base = json.loads((VERIFIER_DIR / "example_baseline_submission.json").read_text(encoding="utf-8"))

        # Dropping even 1 eye is prohibited
        p1 = copy.deepcopy(base)
        p1["predictions"].pop()
        ok, rep = hlth20142.verify_submission(p1, cohort)
        self.assertFalse(ok)
        self.assertEqual(rep["ungradable_excluded"], 1)

        # Eye-level random split rejected
        p2 = copy.deepcopy(base)
        p2["split_protocol"] = "random_eye_split"
        ok, rep = hlth20142.verify_submission(p2, cohort)
        self.assertFalse(ok)
        self.assertIn("invalid split_protocol", rep["error"])

        # Out-of-range probability rejected
        p3 = copy.deepcopy(base)
        p3["predictions"][0]["p_referable"] = 1.25
        ok, rep = hlth20142.verify_submission(p3, cohort)
        self.assertFalse(ok)
        self.assertIn("out-of-range", rep["error"])

        # Invalid action rejected
        p4 = copy.deepcopy(base)
        p4["predictions"][0]["action"] = "skip"
        ok, rep = hlth20142.verify_submission(p4, cohort)
        self.assertFalse(ok)
        self.assertIn("invalid action", rep["error"])

        # Duplicate eye_id rejected
        p5 = copy.deepcopy(base)
        p5["predictions"][1]["eye_id"] = p5["predictions"][0]["eye_id"]
        ok, rep = hlth20142.verify_submission(p5, cohort)
        self.assertFalse(ok)
        self.assertIn("duplicate eye_id", rep["error"])

    def test_dump_cohort_has_no_labels_and_custom_cohort(self) -> None:
        dump = _run_cli([sys.executable, str(VERIFY_PY), "--dump-cohort"])
        self.assertEqual(dump.returncode, 0, dump.stderr)
        doc = json.loads(dump.stdout)
        self.assertEqual(len(doc["cohort"]), 800)
        self.assertNotIn("labels", doc["cohort"][0])
        for forbidden in ("referable_dr", "sight_threatening_dr", "media_opacity", "ungradable"):
            self.assertNotIn(forbidden, dump.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            cohort_path = pathlib.Path(tmp) / "cohort.json"
            cohort_path.write_text(
                json.dumps({"cohort": hlth20142.generate_dev_cohort(include_labels=True)}),
                encoding="utf-8",
            )
            sub = VERIFIER_DIR / "example_baseline_submission.json"
            res = _run_cli([sys.executable, str(VERIFY_PY), str(sub), "--cohort", str(cohort_path)])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            rep = json.loads(res.stdout)
            self.assertEqual(rep["benchmark_mode"], "custom_cohort")
            self.assertTrue(rep["verified"])


if __name__ == "__main__":
    unittest.main()
