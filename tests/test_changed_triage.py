"""Exercise PR routing with real schema, catalog, checker and claim guards in a temporary tree."""
import json
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import ci_triage_and_verify as ci, verify_submissions as vs  # noqa: E402


class ChangedTriage(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        submissions = self.root / "submissions"
        ci.sl.catalog()
        ci.sl.milestones()
        for module in (ci, vs, ci.sl):
            stack.enter_context(patch.object(module, "ROOT", self.root))
        stack.enter_context(patch.multiple(ci.sl, SUBMISSIONS=submissions,
                                          SOLUTIONS_DIR=submissions / "solutions",
                                          GRAVEYARD_DIR=submissions / "graveyard"))
        stack.enter_context(patch.dict(os.environ, RUN_LEAN_COMPILE="0", UNSOLVED_LEAN_STATIC_ONLY="1"))
        self.tensor = json.loads((ROOT / "verifiers/cs-0001-matmul-rank/example_strassen_2x2.json").read_bytes())

    def put(self, pid, name, text):
        rel = f"submissions/solutions/{pid}/{name}"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return rel

    def submit(self, pid="MAT-0001", name="test", **fields):
        doc = dict(problem_id=pid, github_handle="alice", schema_version="1.0", date="2026-11-29",
                   contribution_type="solution", models_or_engines=["test"],
                   summary="Proof notes admit that the method has limitations.")
        doc.update(fields)
        return self.put(pid, f"alice-{name}.json", json.dumps(doc))

    def check(self, paths, expected):
        results = ci.inspect_changes(paths, None, "alice")
        self.assertEqual([r.verdict for r in results], expected, results)
        for item in results:
            self.assertFalse(item.can_mark_solved or item.points_eligible or item.cleared)
        return results

    def test_only_related_proof_and_no_prefix_guess(self):
        self.put("MAT-0001", "old-invalid.json", "{")
        self.put("MAT-0001", "artifacts/old.lean", "theorem x : False := by sorry")
        proof = self.put("MAT-0001", "artifacts/current.lean", "-- sorry in a comment\ntheorem z : 1 + 1 = 2 := rfl")
        path = self.submit(proof_file="artifacts/current.lean")
        item, = self.check([path, proof], ["NEEDS_HUMAN_REVIEW"])
        self.assertIn("No pinned", item.reason)
        self.put("MAT-0001", "artifacts/current.lean", "theorem z : False := by sorry")
        self.check([proof], ["FAIL"])

    def test_non_applicable_and_missing_evidence(self):
        self.put("MAT-0001", "artifacts/notes.md", "This report does not admit the claimed interpretation.")
        path = self.submit(proof_file="artifacts/notes.md")
        self.check([path], ["NOT_APPLICABLE"])
        self.check([self.submit(proof_file="artifacts/missing.lean")], ["INSUFFICIENT_EVIDENCE"])
        self.check([self.submit(proof_file="artifacts/../alice-test.json")], ["FAIL"])

    def test_incomplete_recognizable_input_is_not_skipped(self):
        path = self.submit(payload={"coordinates": []})
        item, = self.check([path], ["FAIL"])
        self.assertEqual(item.verifier, "chem_materials")

    def test_reproduction_cannot_claim_solution(self):
        path = self.submit(payload={"notes": "a result"})
        target = self.root / path
        doc = json.loads(target.read_bytes())
        doc["novelty"] = {"class": "reproduction"}
        target.write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(ci.DecisionGate(backend="local").evaluate("MAT-0001", target).reason_code,
                         "ZERO_POINT_REPRODUCTION_AS_SOLUTION")

    def test_pinned_mismatch_is_failure(self):
        self.put("MATH-10329", "artifacts/current.lean", "theorem wrong : 1 + 1 = 2 := rfl")
        self.check([self.submit("MATH-10329", proof_file="artifacts/current.lean")], ["FAIL"])

    def test_registered_payload_and_duplicate(self):
        def milestone(name, payload):
            return self.submit("CS-0001", name, contribution_type="milestone",
                               milestone_id="CS-0001.M2", payload=payload)

        path = milestone("candidate", self.tensor)
        self.check([path], ["PASS"])
        self.check([milestone("copy", self.tensor)], ["FAIL"])
        self.check([milestone("bad", dict(self.tensor, U=[]))], ["FAIL"])
        self.check([milestone("incomplete", {"U": []})], ["FAIL"])
        self.check([self.submit("CS-0001", "false-solve", payload=self.tensor)], ["FAIL"])

    def test_mixed_grader_or_wrong_author(self):
        path = self.submit(github_handle="bob", payload={"notes": "independent claim"})
        for protected in ("tools/submission_lib.py", "formal/challenges/MAT-0001.lean",
                          "verifiers/runner.py", "submissions/triage/novelty_overrides.json"):
            outcome, = self.check([path, protected], ["FAIL"])
            self.assertIn("GRADER_TAMPERING_BLOCKED", outcome.reason)
        self.check([path], ["FAIL"])

    def test_review_never_emits_clearance(self):
        with patch.object(ci, "changed_files", return_value=["submissions/solutions/MAT-0001/artifacts/a.md"]), \
                patch.dict(os.environ, GITHUB_OUTPUT=str(self.root / "outputs")):
            self.put("MAT-0001", "artifacts/a.md", "standalone notes")
            self.assertEqual(ci.main(["--base", "base"]), 0)
            self.assertEqual((self.root / "outputs").read_text().strip(), "cleared=false")


if __name__ == "__main__":
    unittest.main()
