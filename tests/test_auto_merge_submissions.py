#!/usr/bin/env python3
"""Unit tests for the auto-merge eligibility guards (no network)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".github" / "scripts"))
import auto_merge_submissions as am  # noqa: E402


def _file(path: str, status: str = "added", sha: str = "abc") -> dict:
    return {"filename": path, "status": status, "sha": sha}


def _pr(**overrides) -> dict:
    data = {
        "number": 42,
        "state": "open",
        "draft": False,
        "locked": False,
        "mergeable": True,
        "mergeable_state": "clean",
        "title": "Add MATH-10170 proof",
        "user": {"login": "alice"},
        "base": {"ref": "main"},
        "head": {"sha": "deadbeef"},
    }
    data.update(overrides)
    return data


def _check(name: str, conclusion: str = "success", status: str = "completed", id_: int = 1) -> dict:
    return {"name": name, "conclusion": conclusion, "status": status, "id": id_}


def _green_checks(*extra: dict) -> list[dict]:
    return [
        _check("validate-and-verify", id_=10),
        _check("triage-and-verify", id_=11),
        _check("scientific-clearance-v1", id_=12),
        *extra,
    ]


SAFE_PY = '''\
"""A tiny helper used by the verifier."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def score(xs):
    return sum(xs)

def main():
    out = ROOT / "result.txt"
    out.write_text("ok\\n", encoding="utf-8")
'''

SAFE_LEAN = """
theorem two_plus_two : 2 + 2 = 4 := by
  native_decide -- this comment should be ignored
  -- axiom Nat
  -- sorry
  rfl
"""

# The comment-stripped version of SAFE_LEAN must not contain native_decide.
SAFE_LEAN_CLEAN = """
theorem two_plus_two : 2 + 2 = 4 := by
  rfl
"""

SAFE_JSON = """
{
  "problem_id": "MATH-10170",
  "contribution_type": "solution",
  "github_handle": "alice",
  "summary": "machine-verified solution claim"
}
"""

SPEC_AUDIT_JSON = """
{
  "problem_id": "MATH-10170",
  "contribution_type": "spec_audit",
  "github_handle": "alice",
  "summary": "already known result",
  "spec_issue": {
    "loophole": "distinct loophole description for test",
    "proposed_fix": "fix description for test"
  }
}
"""

DEAD_END_JSON = """
{
  "problem_id": "PHYS-0001",
  "contribution_type": "dead_end",
  "approach": "tried small cycle code",
  "reason": "fails distance bound"
}
"""


class PathGuardTests(unittest.TestCase):
    def test_valid_solution_and_graveyard_paths(self) -> None:
        good = [
            "submissions/solutions/MATH-10170/alice-solution.json",
            "submissions/solutions/MATH-10170/artifacts/proof.lean",
            "submissions/graveyard/ARXM-30144/alice-dead-end.json",
            "submissions/graveyard/CS-0001/artifacts/notes.md",
            "submissions/solutions/PHYS-0005/artifacts/nested/verify.py",
        ]
        for path in good:
            self.assertTrue(am.allowed_submission_path(path), path)

    def test_rejects_core_infra_and_escape_paths(self) -> None:
        bad = [
            ".github/workflows/verify-pr.yml",
            "scripts/verify_submissions.py",
            "tools/unsolved.py",
            "web/index.html",
            "README.md",
            "submissions/README.md",
            "submissions/solutions/README.md",
            "submissions/solutions/MATH-10170",
            "submissions/other/MATH-10170/file.json",
            "submissions/solutions/../tools/evil.py",
            "submissions/solutions/MATH-10170/../../tools/evil.py",
            "/submissions/solutions/MATH-10170/x.json",
            "submissions\\solutions\\MATH-10170\\x.json",
            "submissions/solutions/not-an-id/x.json",
            "artifacts/foo.py",
        ]
        for path in bad:
            self.assertFalse(am.allowed_submission_path(path), path)


class FileListTests(unittest.TestCase):
    def test_safe_spec_audit_is_eligible(self) -> None:
        files = [
            _file("submissions/solutions/MATH-10500/0jz-solution.json"),
            _file("submissions/solutions/MATH-10500/artifacts/check.py"),
        ]
        self.assertTrue(am.evaluate_files(files))

    def test_safe_graveyard_is_eligible(self) -> None:
        files = [_file("submissions/graveyard/PHYS-0001/alice-dead-end.json")]
        self.assertTrue(am.evaluate_files(files))

    def test_safe_lean_submission_is_eligible(self) -> None:
        files = [
            _file("submissions/solutions/ARXM-30144/alice-solution.json"),
            _file("submissions/solutions/ARXM-30144/artifacts/Proof.lean"),
        ]
        self.assertTrue(am.evaluate_files(files))
        self.assertTrue(am.has_lean_files(files))

    def test_modified_existing_file_is_rejected(self) -> None:
        files = [_file("submissions/solutions/MATH-10170/alice-solution.json", status="modified")]
        decision = am.evaluate_files(files)
        self.assertFalse(decision)
        self.assertIn("modified", decision.reason)

    def test_deleted_file_is_rejected(self) -> None:
        files = [_file("submissions/solutions/MATH-10170/old.json", status="removed")]
        decision = am.evaluate_files(files)
        self.assertFalse(decision)
        self.assertIn("removed", decision.reason)

    def test_core_infra_is_rejected(self) -> None:
        files = [
            _file("submissions/solutions/MATH-10170/alice-solution.json"),
            _file(".github/workflows/auto-merge.yml"),
        ]
        decision = am.evaluate_files(files)
        self.assertFalse(decision)
        self.assertIn(".github/workflows/auto-merge.yml", decision.reason)

    def test_empty_and_renamed_are_rejected(self) -> None:
        self.assertFalse(am.evaluate_files([]))
        decision = am.evaluate_files([
            _file("submissions/solutions/MATH-10170/new.json", status="renamed"),
        ])
        self.assertFalse(decision)


class CheckGuardTests(unittest.TestCase):
    def test_scientific_clearance_must_be_explicit(self):
        for name in ("triage-and-verify", "scientific-clearance-v1"):
            for conclusion in ("missing", "skipped", "neutral", "failure"):
                runs = [c for c in _green_checks() if c["name"] != name]
                if conclusion != "missing":
                    runs.append(_check(name, conclusion))
                self.assertFalse(am.evaluate_checks(runs, has_lean=False, requires_chembio=False))

    def test_green_plain_pr_is_eligible(self) -> None:
        decision = am.evaluate_checks(_green_checks(), has_lean=False, requires_chembio=False)
        self.assertTrue(decision)

    def test_lean_pr_requires_lean_verify_success(self) -> None:
        missing = am.evaluate_checks(_green_checks(), has_lean=True, requires_chembio=False)
        self.assertFalse(missing)
        self.assertIn("lean-verify", missing.reason)
        ok = am.evaluate_checks(
            _green_checks(_check("lean-verify", id_=11)),
            has_lean=True,
            requires_chembio=False,
        )
        self.assertTrue(ok)

    def test_chembio_required_or_present_must_succeed(self) -> None:
        missing = am.evaluate_checks(_green_checks(), has_lean=False, requires_chembio=True)
        self.assertFalse(missing)
        present_failed = am.evaluate_checks(
            _green_checks(_check("chem-bio-verify", conclusion="failure", id_=12)),
            has_lean=False,
            requires_chembio=False,
        )
        self.assertFalse(present_failed)
        ok = am.evaluate_checks(
            _green_checks(_check("chem-bio-verify", id_=12)),
            has_lean=False,
            requires_chembio=True,
        )
        self.assertTrue(ok)

    def test_failed_cancelled_timeout_queued_in_progress_rejected(self) -> None:
        cases = [
            _check("validate-and-verify", conclusion="failure", id_=1),
            _check("validate-and-verify", conclusion="cancelled", id_=1),
            _check("validate-and-verify", conclusion="timed_out", id_=1),
            _check("validate-and-verify", status="queued", conclusion="", id_=1),
            _check("validate-and-verify", status="in_progress", conclusion="", id_=1),
            _check("some-other-check", conclusion="failure", id_=99),
        ]
        for run in cases:
            decision = am.evaluate_checks([run, _check("validate-and-verify", id_=10)] if run["name"] != "validate-and-verify" else [run],
                                          has_lean=False, requires_chembio=False)
            # The first five replace validate-and-verify; the last keeps it and adds a failure.
            if run["name"] == "validate-and-verify":
                decision = am.evaluate_checks([run], has_lean=False, requires_chembio=False)
            self.assertFalse(decision, run)

    def test_latest_check_run_wins_over_a_previous_failure(self) -> None:
        runs = [
            _check("validate-and-verify", conclusion="failure", id_=1),
            _check("validate-and-verify", conclusion="success", id_=2),
            _check("triage-and-verify"), _check("scientific-clearance-v1"),
        ]
        self.assertTrue(am.evaluate_checks(runs, has_lean=False, requires_chembio=False))

    def test_artifacts_folder_requires_chembio(self) -> None:
        files = [_file("submissions/solutions/CHEM-10008/artifacts/mol.sdf")]
        self.assertTrue(am.requires_chem_bio_check(files))
        json_only = [_file("submissions/solutions/MATH-10170/alice-solution.json")]
        self.assertFalse(am.requires_chem_bio_check(json_only))


class SafetyScanTests(unittest.TestCase):
    def test_safe_python_json_and_commented_lean_pass(self) -> None:
        files = [
            (_file("submissions/solutions/MATH-10170/alice-solution.json"), SAFE_JSON),
            (_file("submissions/solutions/MATH-10170/artifacts/helper.py"), SAFE_PY),
            (_file("submissions/solutions/MATH-10170/artifacts/Proof.lean"), SAFE_LEAN_CLEAN),
        ]
        self.assertTrue(am.evaluate_file_contents(files))
        # Comments mentioning sorry/axiom/native_decide are ignored.
        lean_with_comments = (
            "theorem t : True := by\n"
            "  -- sorry\n"
            "  /- axiom Nat -/\n"
            "  -- native_decide\n"
            "  trivial\n"
        )
        self.assertEqual(am.scan_text_safety("Proof.lean", lean_with_comments), [])

    def test_unsafe_python_is_rejected(self) -> None:
        cases = {
            "subprocess": "import subprocess\nsubprocess.run(['ls'])\n",
            "eval(": "print(eval('1+1'))\n",
            "os.system": "import os\nos.system('rm -rf /')\n",
        }
        for label, src in cases.items():
            reasons = am.scan_text_safety("submissions/solutions/MATH-10170/artifacts/x.py", src)
            self.assertTrue(any(label in r for r in reasons), (label, reasons))

    def test_secret_like_tokens_are_rejected(self) -> None:
        secrets = [
            "token = 'ghp_" + ("a" * 36) + "'\n",
            "token = 'github_pat_" + ("b" * 22) + "'\n",
            "token = 'sk-" + ("c" * 20) + "'\n",
            "key = 'AKIA" + ("D" * 16) + "'\n",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK\n",
        ]
        for src in secrets:
            reasons = am.scan_text_safety("submissions/solutions/MATH-10170/artifacts/notes.md", src)
            self.assertTrue(reasons, src)

    def test_shell_script_is_rejected(self) -> None:
        reasons = am.scan_text_safety("submissions/solutions/MATH-10170/artifacts/run.sh", "echo hi\n")
        self.assertTrue(any("shell" in r for r in reasons), reasons)
        reasons = am.scan_text_safety("submissions/solutions/MATH-10170/artifacts/run.py", "#!/bin/bash\necho hi\n")
        self.assertTrue(any("shebang" in r for r in reasons), reasons)

    def test_lean_sorry_and_axiom_are_rejected(self) -> None:
        sorry_src = "theorem t : True := by\n  sorry\n"
        axiom_src = "axiom magic : True\n"
        admit_src = "theorem t : True := by\n  admit\n"
        decide_src = "theorem t : 1 + 1 = 2 := by\n  native_decide\n"
        for src, needle in (
            (sorry_src, "sorry"),
            (axiom_src, "axiom"),
            (admit_src, "admit"),
            (decide_src, "native_decide"),
        ):
            reasons = am.scan_text_safety("Proof.lean", src)
            self.assertTrue(any(needle in r for r in reasons), (needle, reasons))

    def test_parent_directory_writes_are_rejected(self) -> None:
        src = "from pathlib import Path\nPath('../escape.txt').write_text('x')\n"
        reasons = am.scan_text_safety("submissions/solutions/MATH-10170/artifacts/x.py", src)
        self.assertTrue(any("outside" in r for r in reasons), reasons)

    def test_spec_audit_and_dead_end_are_held_for_maintainer_review(self) -> None:
        spec_files = [(_file("submissions/solutions/MATH-10170/alice-audit.json"), SPEC_AUDIT_JSON)]
        decision = am.evaluate_file_contents(spec_files)
        self.assertFalse(decision)
        self.assertIn("spec_audit", decision.reason)

        dead_files = [(_file("submissions/graveyard/PHYS-0001/alice-dead-end.json"), DEAD_END_JSON)]
        decision = am.evaluate_file_contents(dead_files)
        self.assertFalse(decision)
        self.assertIn("dead_end", decision.reason)

        full_spec = am.evaluate_eligibility(
            _pr(),
            [_file("submissions/solutions/MATH-10170/alice-audit.json")],
            _green_checks(),
            spec_files,
        )
        self.assertFalse(full_spec)
        self.assertIn("maintainer review", full_spec.reason)

        full_dead = am.evaluate_eligibility(
            _pr(),
            [_file("submissions/graveyard/PHYS-0001/alice-dead-end.json")],
            _green_checks(),
            dead_files,
        )
        self.assertFalse(full_dead)
        self.assertIn("maintainer review", full_dead.reason)


class PrStateAndEligibilityTests(unittest.TestCase):
    def test_open_mergeable_pr_passes_state_guard(self) -> None:
        self.assertTrue(am.evaluate_pr_state(_pr()))

    def test_draft_closed_conflicted_behind_rejected(self) -> None:
        self.assertFalse(am.evaluate_pr_state(_pr(draft=True)))
        self.assertFalse(am.evaluate_pr_state(_pr(state="closed")))
        self.assertFalse(am.evaluate_pr_state(_pr(mergeable=False, mergeable_state="dirty")))
        self.assertFalse(am.evaluate_pr_state(_pr(mergeable=True, mergeable_state="behind")))
        self.assertFalse(am.evaluate_pr_state(_pr(base={"ref": "dev"})))

    def test_list_payload_without_mergeable_is_not_skipped(self) -> None:
        """GET /pulls (list) never includes mergeable / mergeable_state."""
        listed = _pr()
        listed.pop("mergeable", None)
        listed.pop("mergeable_state", None)
        self.assertTrue(am.evaluate_pr_state(listed), "omitted mergeable must not skip")
        self.assertTrue(am.cheap_list_skip(listed) is None)

        pending = _pr(mergeable=None, mergeable_state="unknown")
        self.assertTrue(am.evaluate_pr_state(pending), "unknown mergeable must not skip")
        self.assertTrue(am.needs_mergeability_refresh(listed))
        self.assertTrue(am.needs_mergeability_refresh(pending))
        self.assertFalse(am.needs_mergeability_refresh(_pr(mergeable=True, mergeable_state="clean")))
        self.assertFalse(am.needs_mergeability_refresh(_pr(mergeable=False, mergeable_state="dirty")))

    def test_full_eligibility_for_safe_lean_pr(self) -> None:
        files = [
            _file("submissions/solutions/ARXM-30144/alice-solution.json"),
            _file("submissions/solutions/ARXM-30144/artifacts/Proof.lean"),
        ]
        contents = [
            (files[0], SAFE_JSON),
            (files[1], "theorem t : True := by\n  trivial\n"),
        ]
        checks = _green_checks(_check("lean-verify", id_=11), _check("chem-bio-verify", id_=12))
        decision = am.evaluate_eligibility(_pr(), files, checks, contents)
        self.assertTrue(decision, decision.reason)

    def test_full_eligibility_rejects_unsafe_or_incomplete(self) -> None:
        files = [_file("submissions/solutions/MATH-10170/artifacts/x.py")]
        contents = [(files[0], "import subprocess\n")]
        checks = _green_checks(_check("chem-bio-verify", id_=12))
        decision = am.evaluate_eligibility(_pr(), files, checks, contents)
        self.assertFalse(decision)
        self.assertIn("subprocess", decision.reason)

        decision = am.evaluate_eligibility(
            _pr(),
            [_file(".github/workflows/verify-pr.yml")],
            checks,
            [],
        )
        self.assertFalse(decision)

        decision = am.evaluate_eligibility(
            _pr(),
            [_file("submissions/solutions/MATH-10170/alice-solution.json")],
            [_check("validate-and-verify", status="in_progress", conclusion="")],
            [(_file("submissions/solutions/MATH-10170/alice-solution.json"), SAFE_JSON)],
        )
        self.assertFalse(decision)
        self.assertIn("in_progress", decision.reason)


class ThankYouAndTitleTests(unittest.TestCase):
    def test_display_title_includes_number(self) -> None:
        self.assertEqual(am.display_title(_pr()), "Add MATH-10170 proof (#42)")
        self.assertEqual(am.display_title(_pr(title="Add MATH-10170 proof (#42)")), "Add MATH-10170 proof (#42)")

    def test_thank_you_marker_and_dedup(self) -> None:
        body = am.thank_you_body(_pr())
        self.assertIn("@alice", body)
        self.assertIn(am.MARKER, body)
        self.assertTrue(am.already_thanked([{"body": body, "user": {"login": "github-actions[bot]"}}]))
        self.assertFalse(am.already_thanked([{"body": "looks good", "user": {"login": "bob"}}]))


class ChemBioPathTests(unittest.TestCase):
    def test_repro_manifest_requires_chembio(self) -> None:
        self.assertTrue(am.requires_chem_bio_check([
            _file("submissions/solutions/CHEM-10008/repro.json"),
        ]))
        self.assertTrue(am.requires_chem_bio_check([
            _file("submissions/solutions/CHEM-10008/bundle.repro.json"),
        ]))



class _FakeClient:
    """Minimal GitHub client stub for queue / select_prs / process_pr tests."""

    def __init__(self) -> None:
        self.prs: dict[int, dict] = {}
        self.open_list: list[dict] = []
        self.sha_index: dict[str, list[dict]] = {}
        self.head_index: dict[str, list[dict]] = {}
        self.head_calls: list[str] = []
        self.files: dict[int, list[dict]] = {}
        self.checks: dict[str, list[dict]] = {}
        self.blobs: dict[str, str] = {}
        self.comments: dict[int, list[dict]] = {}
        self.merged: list[int] = []
        self.merge_methods: list[str] = []
        self.updated: list[int] = []
        self.problem_submissions: dict[str, list[tuple[str, dict]]] = {}
        self.author_merges_today: dict[str, int] = {}
        self.get_pr_calls = 0
        self.check_calls = 0
        self.file_calls = 0
        self.merge_calls = 0
        self.problem_sub_calls = 0

    def get_pr(self, number: int) -> dict:
        self.get_pr_calls += 1
        return self.prs[number]

    def list_open_prs(self) -> list[dict]:
        return list(self.open_list)

    def prs_for_sha(self, sha: str) -> list[dict]:
        return list(self.sha_index.get(sha, []))

    def open_prs_for_head(self, head: str) -> list[dict]:
        self.head_calls.append(head)
        return list(self.head_index.get(head, []))

    def list_files(self, number: int) -> list[dict]:
        self.file_calls += 1
        return list(self.files.get(number, []))

    def list_check_runs(self, sha: str) -> list[dict]:
        self.check_calls += 1
        if (
            getattr(self, "_raise_rate_limit_after_checks", None) is not None
            and self.check_calls >= self._raise_rate_limit_after_checks
        ):
            raise am.RateLimitBudgetExhausted(42, 1730000000)
        return [{"head_sha": sha, "check_suite": {"id": 40}, "app": {"slug": "github-actions"}, **run}
                for run in self.checks.get(sha, [])]

    def list_issue_comments(self, number: int) -> list[dict]:
        return list(self.comments.get(number, []))

    def list_problem_submissions(self, problem_id: str) -> list[tuple[str, dict]]:
        self.problem_sub_calls += 1
        return list(self.problem_submissions.get(problem_id, []))

    def count_automation_merges_since(self, since_iso, stop_at):
        return 0

    def count_author_merges_since(self, author_login: str, since_iso: str) -> int:
        return int(self.author_merges_today.get(author_login.lower(), 0))

    def get_blob(self, blob_sha: str) -> str:
        return self.blobs[blob_sha]

    def post_comment(self, number: int, body: str) -> None:
        self.comments.setdefault(number, []).append({"body": body, "user": {"login": "github-actions[bot]"}})

    def rebase_merge(self, number: int, *, sha: str) -> dict:
        self.merge_calls += 1
        self.merge_methods.append("rebase")
        self.merged.append(number)
        return {"merged": True, "sha": sha}

    def squash_merge(self, number: int, *, sha: str, title: str) -> dict:
        self.merge_calls += 1
        self.merge_methods.append("squash")
        self.merged.append(number)
        return {"merged": True, "sha": sha}

    def update_branch(self, number: int, sha: str) -> None:
        self.updated.append(number)


def _list_pr(number: int, sha: str, **overrides) -> dict:
    data = _pr(number=number, head={"sha": sha})
    data.pop("mergeable", None)
    data.pop("mergeable_state", None)
    data.update(overrides)
    return data


def _ready_submission(client: _FakeClient, number: int, sha: str, *, lean: bool = False) -> None:
    pid = f"MATH-{10170 + number}"
    files = [_file(f"submissions/solutions/{pid}/alice-{number}.json", sha=f"blob-{number}")]
    if lean:
        files.append(_file(f"submissions/solutions/{pid}/artifacts/p{number}.lean", sha=f"blob-lean-{number}"))
    client.files[number] = files
    checks = _green_checks()
    if lean:
        checks = _green_checks(_check("lean-verify", id_=11), _check("chem-bio-verify", id_=12))
    elif any("artifacts" in (f["filename"]) for f in files):
        checks = _green_checks(_check("chem-bio-verify", id_=12))
    client.checks[sha] = checks
    client.blobs[f"blob-{number}"] = (
        f'{{"problem_id": "{pid}", "contribution_type": "reduction", '
        f'"github_handle": "alice", "summary": "reduction {number}"}}'
    )
    if lean:
        client.blobs[f"blob-lean-{number}"] = "theorem t : 1 + 1 = 2 := rfl\n"
    listed = _list_pr(number, sha)
    detailed = _pr(number=number, head={"sha": sha}, mergeable=True, mergeable_state="clean")
    client.prs[number] = detailed
    client.open_list.append(listed)
    client.sha_index.setdefault(sha, []).append(listed)


class SelectAndBudgetTests(unittest.TestCase):
    def test_targeted_sha_lookup_does_not_sweep(self) -> None:
        client = _FakeClient()
        _ready_submission(client, 10, "aaa")
        _ready_submission(client, 11, "bbb")
        prs, targeted = am.select_prs(client, sha="aaa", numbers=[])
        self.assertTrue(targeted)
        self.assertEqual([p["number"] for p in prs], [10])
        self.assertEqual(client.get_pr_calls, 0)

    def test_missing_sha_does_not_fall_back_to_full_sweep(self) -> None:
        client = _FakeClient()
        _ready_submission(client, 10, "aaa")
        prs, targeted = am.select_prs(client, sha="missing", numbers=[])
        self.assertTrue(targeted)
        self.assertEqual(prs, [])

    def test_fork_pr_found_by_head_when_sha_lookup_is_empty(self) -> None:
        # commits/{sha}/pulls returns [] for fork PRs; the head lookup finds them.
        client = _FakeClient()
        _ready_submission(client, 12, "fork-sha")
        listed = client.sha_index.pop("fork-sha")
        client.head_index["alice:submit/x"] = listed
        prs, targeted = am.select_prs(client, sha="fork-sha", numbers=[], head="alice:submit/x")
        self.assertTrue(targeted)
        self.assertEqual([p["number"] for p in prs], [12])
        self.assertEqual(client.head_calls, ["alice:submit/x"])

    def test_head_lookup_ignores_pr_whose_head_moved(self) -> None:
        client = _FakeClient()
        _ready_submission(client, 13, "new-sha")
        client.head_index["alice:submit/y"] = client.sha_index.pop("new-sha")
        prs, targeted = am.select_prs(client, sha="old-sha", numbers=[], head="alice:submit/y")
        self.assertTrue(targeted)
        self.assertEqual(prs, [])

    def test_head_lookup_skipped_when_sha_lookup_finds_pr(self) -> None:
        client = _FakeClient()
        _ready_submission(client, 14, "same-repo-sha")
        prs, _ = am.select_prs(client, sha="same-repo-sha", numbers=[], head="Okidoki9903:feature")
        self.assertEqual([p["number"] for p in prs], [14])
        self.assertEqual(client.head_calls, [])

    def test_sweep_stops_at_max_merges_and_max_inspect(self) -> None:
        client = _FakeClient()
        for i in range(1, 8):
            _ready_submission(client, i, f"sha-{i}")
        # Two additional red PRs at the front should consume inspect budget,
        # not merge budget, and must not trigger file/blob fetches.
        red = _list_pr(99, "sha-red")
        client.open_list.insert(0, red)
        client.checks["sha-red"] = [_check("validate-and-verify", conclusion="failure", id_=1)]
        red2 = _list_pr(98, "sha-red2")
        client.open_list.insert(1, red2)
        client.checks["sha-red2"] = [_check("validate-and-verify", status="in_progress", conclusion="", id_=2)]

        results = am.process_queue(
            client,
            client.open_list,
            dry_run=False,
            limits=am.RunLimits(max_merges=2, max_inspect=5),
            update_behind=False,
        )
        merged = [r.number for r in results if r.merged]
        self.assertEqual(merged, [1, 2])
        self.assertEqual(client.merge_calls, 2)
        # inspect budget: 2 red + 2 merged = 4, plus we may inspect the next
        # green one and stop at max-merges before/at 5. Either way, not all 9.
        self.assertLessEqual(client.check_calls, 5)
        self.assertGreaterEqual(client.check_calls, 4)
        self.assertEqual(client.file_calls, 2)
        self.assertNotIn(99, [r.number for r in results if r.merged])

    def test_list_payload_pr_is_merged_after_refresh(self) -> None:
        client = _FakeClient()
        _ready_submission(client, 42, "deadbeef")
        listed = client.open_list[0]
        self.assertNotIn("mergeable", listed)
        results = am.process_queue(
            client,
            [listed],
            dry_run=False,
            limits=None,
            update_behind=False,
        )
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].merged, results[0].reason)
        self.assertGreaterEqual(client.get_pr_calls, 1)
        self.assertEqual(client.merged, [42])

    def test_red_checks_are_skipped_without_fetching_files(self) -> None:
        client = _FakeClient()
        listed = _list_pr(7, "ccc")
        client.checks["ccc"] = [_check("validate-and-verify", conclusion="failure", id_=1)]
        client.files[7] = [_file("submissions/solutions/MATH-10170/alice.json")]
        results = am.process_queue(
            client,
            [listed],
            dry_run=False,
            limits=am.RunLimits(max_merges=25, max_inspect=60),
            update_behind=False,
        )
        self.assertFalse(results[0].merged)
        self.assertIn("validate-and-verify", results[0].reason)
        self.assertEqual(client.file_calls, 0)
        self.assertEqual(client.merge_calls, 0)
        self.assertEqual(client.get_pr_calls, 0)


class GlobalBudgetTests(unittest.TestCase):
    @staticmethod
    def client():
        client = _FakeClient()
        for n in range(1, 4):
            _ready_submission(client, n, f"sha{n}")
        return client

    def test_targeted_numbers_and_sweep_use_same_limits(self):
        from unittest.mock import patch
        import os
        for args in (["--pr", "1", "--pr", "2", "--targeted-only"], []):
            client = self.client()
            with patch.object(am, "GitHubClient", return_value=client), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(am.main(["--token", "unused", *args]), 0)
            self.assertEqual(client.merge_calls, 1)

    def test_shared_daily_limit_across_separate_runs_and_authors(self):
        from unittest.mock import Mock
        for prior, expected in [(4, 1), (5, 0), (6, 0)]:
            client = self.client()
            client.count_automation_merges_since = Mock(return_value=prior)
            am.process_queue(client, client.open_list, limits=am.RunLimits(max_merges=3),
                             dry_run=False, update_behind=True)
            self.assertEqual(client.merge_calls, expected)
            client.count_automation_merges_since.assert_called_once_with(am.utc_day(), 5)

    def test_unavailable_or_invalid_counter_blocks_every_write(self):
        from unittest.mock import Mock
        for count in (None, -1, True, am.GitHubError(503, "unavailable")):
            client = self.client()
            client.count_automation_merges_since = Mock(side_effect=[count])
            results = am.process_queue(client, client.open_list, limits=None, dry_run=False, update_behind=False)
            self.assertEqual(client.merge_calls, 0)
            self.assertIn("unavailable", results[0].reason)

    def test_dry_run_and_zero_cap_never_mutate(self):
        from unittest.mock import patch
        import os
        for env, flags in [({}, ["--dry-run"]), ({"AUTO_MERGE_DRY_RUN": "true"}, []),
                           ({"MAX_MERGES_PER_DAY": "0"}, []), ({}, ["--max-merges", "0"])]:
            client = self.client()
            with patch.object(am, "GitHubClient", return_value=client), patch.dict(os.environ, env, clear=True), \
                    patch.object(am, "save_status_cache") as save, patch.object(client, "post_comment") as comment:
                self.assertEqual(am.main(["--token", "unused", "--pr", "1", *flags]), 0)
                save.assert_not_called()
                comment.assert_not_called()
                self.assertEqual(client.updated, [])
                self.assertEqual(client.merge_calls, 0)

    def test_simulation_spends_only_virtual_slots(self):
        client = self.client()
        results = am.process_queue(client, client.open_list, limits=None, dry_run=True, update_behind=False)
        self.assertEqual(len(results), 1)
        self.assertIn("would rebase", results[0].reason)
        self.assertEqual(client.merge_calls, 0)

    def test_counter_pages_and_utc_cutoff(self):
        from unittest.mock import Mock
        client = am.GitHubClient("unused", "test/repo")
        def row(n, actor, date="2026-12-12"):
            return dict(number=n, mergedBy=actor, mergedAt=date+"T00:00:00Z", updatedAt=date+"T10:00:00Z")
        def page(rows, more):
            return {"repository": {"pullRequests": {"nodes": rows, "pageInfo": {
                "hasNextPage": more, "endCursor": "abc"}}}}
        bot = {"__typename": "Bot", "login": "github-actions"}
        human = {"__typename": "User", "login": "alice"}
        first = page([row(1, human), row(2, bot)], True)
        last = page([row(3, None), row(4, bot, "2026-12-11")], False)
        client.graphql = Mock(side_effect=[first, last])
        self.assertEqual(client.count_automation_merges_since("2026-12-12T00:00:00Z", 5), 2)
        self.assertEqual(client.graphql.call_args.args[1]["after"], "abc")
        for bad in ({}, page([], True), page([row(1, bot), row(1, bot)], False)):
            client.graphql = Mock(return_value=bad)
            with self.assertRaises(am.GitHubError):
                client.count_automation_merges_since("2026-12-12T00:00:00Z", 5)

    def test_midnight_and_uncertain_write_stop_the_run(self):
        from unittest.mock import patch
        client = self.client()
        budget = am.MergeBudget(am.RunLimits())
        with patch.object(am, "utc_day", return_value="other"):
            self.assertIn("rollover", budget.reserve(client))
        with patch.object(client, "rebase_merge", side_effect=am.GitHubError(502, "unknown")) as write:
            am.process_queue(client, client.open_list, limits=None, dry_run=False, update_behind=False)
            self.assertEqual(write.call_count, 1)


class RateLimitGuardTests(unittest.TestCase):
    def test_defaults_match_the_higher_throughput_sweep(self) -> None:
        self.assertEqual(am.DEFAULT_MAX_MERGES_PER_RUN, 1)
        self.assertEqual(am.DEFAULT_MAX_MERGES_PER_DAY, 5)
        self.assertEqual(am.DEFAULT_MAX_INSPECT_PER_RUN, 200)
        self.assertEqual(am.RATE_LIMIT_STOP_REMAINING, 100)

    def test_parse_rate_limit_headers_case_insensitive(self) -> None:
        remaining, reset = am.parse_rate_limit_headers(
            {"X-RateLimit-Remaining": "99", "X-RateLimit-Reset": "1730000000"}
        )
        self.assertEqual(remaining, 99)
        self.assertEqual(reset, 1730000000)
        remaining, reset = am.parse_rate_limit_headers({"x-ratelimit-remaining": "5000"})
        self.assertEqual(remaining, 5000)
        self.assertIsNone(reset)

    def test_parse_missing_or_invalid_headers(self) -> None:
        self.assertEqual(am.parse_rate_limit_headers({}), (None, None))
        self.assertEqual(am.parse_rate_limit_headers(None), (None, None))
        self.assertEqual(
            am.parse_rate_limit_headers({"X-RateLimit-Remaining": "nope"}),
            (None, None),
        )

    def test_budget_exhausted_only_when_remaining_is_known_and_below_threshold(self) -> None:
        self.assertTrue(am.rate_limit_budget_exhausted(99))
        self.assertTrue(am.rate_limit_budget_exhausted(0))
        self.assertFalse(am.rate_limit_budget_exhausted(100))
        self.assertFalse(am.rate_limit_budget_exhausted(5000))
        self.assertFalse(am.rate_limit_budget_exhausted(None))

    def test_client_stops_before_the_next_request_when_remaining_is_low(self) -> None:
        client = am.GitHubClient("token", "Okidoki9903/unsolved-science")
        client.rate_remaining = 99
        with self.assertRaises(am.RateLimitBudgetExhausted) as ctx:
            client.ensure_rate_limit_budget()
        self.assertEqual(ctx.exception.remaining, 99)
        client.rate_remaining = 100
        client.ensure_rate_limit_budget()  # exactly at the threshold is still allowed
        client.rate_remaining = None
        client.ensure_rate_limit_budget()  # unknown remaining: first request is allowed

    def test_process_queue_stops_cleanly_when_budget_is_exhausted(self) -> None:
        client = _FakeClient()
        for i in range(1, 6):
            _ready_submission(client, i, f"sha-{i}")
        client._raise_rate_limit_after_checks = 2
        results = am.process_queue(
            client,
            client.open_list,
            dry_run=False,
            limits=am.RunLimits(max_merges=80, max_inspect=200),
            update_behind=False,
        )
        self.assertEqual([r.number for r in results if r.merged], [1])
        self.assertEqual(client.merge_calls, 1)
        self.assertEqual(client.check_calls, 2)
        # We stop immediately; later green PRs are not inspected or merged.
        self.assertEqual([r.number for r in results], [1, 2])
        self.assertIn("X-RateLimit-Remaining=42", results[1].reason)
        self.assertFalse(results[1].merged)

    def test_is_rate_limit_response_detects_primary_and_secondary_limits(self) -> None:
        self.assertTrue(am.GitHubClient._is_rate_limit_response(403, "API rate limit exceeded"))
        self.assertTrue(am.GitHubClient._is_rate_limit_response(403, "You have exceeded a secondary rate limit"))
        self.assertTrue(am.GitHubClient._is_rate_limit_response(429, "too many requests"))
        self.assertFalse(am.GitHubClient._is_rate_limit_response(403, "Resource not accessible by integration"))
        self.assertFalse(am.GitHubClient._is_rate_limit_response(502, "rate limit mentioned in a 502 is ignored"))


class AttributionRateLimitAndClaimGuardTests(unittest.TestCase):
    def test_ssh_intake_requires_exact_receipt_and_obeys_shared_limit(self):
        from unittest.mock import patch
        client = _FakeClient()
        client.repo = "owner/repo"
        sha, key = "a" * 40, "b" * 24
        _ready_submission(client, 1, sha)
        pr = client.prs[1]
        pr["user"] = {"login": "github-actions[bot]"}
        pr["head"].update(ref="ssh-intake/23/" + key, repo={"full_name": client.repo})
        client.files[1][0]["filename"] = f"submissions/solutions/MATH-10171/alice-api-{key}.json"
        with patch.object(am.intake_provenance, "verified", return_value=False):
            self.assertIn("receipt", am.process_pr(client, pr, dry_run=True).reason)
        with patch.object(am.intake_provenance, "verified", return_value=True):
            self.assertIn("would rebase", am.process_pr(client, pr, dry_run=True).reason)
            budget = am.MergeBudget(am.RunLimits(), used_today=5)
            self.assertIn("limit reached", am.process_pr(client, pr, dry_run=False, budget=budget).reason)

    def test_mismatched_github_handle_is_rejected_ap3(self) -> None:
        files = [_file("submissions/solutions/MATH-10170/terencetao-fake.json")]
        spoofed = (
            '{"problem_id": "MATH-10170", "contribution_type": "solution", '
            '"github_handle": "TerenceTao", "summary": "spoofed handle"}'
        )
        decision = am.evaluate_eligibility(
            _pr(user={"login": "mallory"}),
            files,
            _green_checks(),
            [(files[0], spoofed)],
        )
        self.assertFalse(decision)
        self.assertIn("attribution mismatch", decision.reason)

    def test_case_insensitive_handle_match_passes(self) -> None:
        files = [_file("submissions/solutions/MATH-10170/alice-ok.json")]
        body = (
            '{"problem_id": "MATH-10170", "contribution_type": "solution", '
            '"github_handle": "Alice", "summary": "matching handle"}'
        )
        decision = am.evaluate_eligibility(
            _pr(user={"login": "alice"}),
            files,
            _green_checks(),
            [(files[0], body)],
        )
        self.assertTrue(decision, decision.reason)

    def test_per_author_daily_rate_limit_blocks_excess_merges(self) -> None:
        client = _FakeClient()
        client.author_merges_today["alice"] = 1
        _ready_submission(client, 1, "sha-1")
        _ready_submission(client, 2, "sha-2")
        results = am.process_queue(
            client,
            client.open_list,
            dry_run=False,
            limits=am.RunLimits(max_merges=10, max_inspect=10, max_per_author_day=2),
            update_behind=False,
        )
        self.assertEqual([r.number for r in results if r.merged], [1])
        self.assertFalse(results[1].merged)
        self.assertIn("daily auto-merge limit", results[1].reason)

    def test_existing_claim_review_stops_rebase(self):
        for key in ("replication_of", "supersedes"):
            client = _FakeClient()
            _ready_submission(client, 1, "head")
            client.problem_submissions["MATH-10171"] = [
                ("submissions/solutions/MATH-10171/bob-first.json",
                 {"problem_id": "MATH-10171", "contribution_type": "solution"})]
            client.blobs["blob-1"] = (
                '{"problem_id":"MATH-10171","contribution_type":"solution",'
                '"github_handle":"alice","' + key + '":"MATH-10171/bob-first"}')
            result = am.process_pr(client, client.open_list[0], dry_run=False)
            self.assertIn("requires review", result.reason)
            self.assertEqual(client.merge_calls, 0)

    def test_unreadable_or_truncated_claim_history_cannot_look_empty(self):
        from unittest.mock import patch
        client = am.GitHubClient("unused", "org/project")
        entry = {"type": "file", "name": "previous.json", "sha": "abc"}
        with patch.object(client, "_request", return_value=[entry]):
            for bad in (am.GitHubError(502, "offline"), "invalid", "[]"):
                with patch.object(client, "get_blob", side_effect=[bad]):
                    with self.assertRaises(am.GitHubError):
                        client.list_problem_submissions("MATH-10171")
        for items in ([entry] * 1000, {}, [dict(entry, sha="")]):
            with patch.object(client, "_request", return_value=items), patch.object(client, "get_blob", return_value="{}"):
                with self.assertRaises(am.GitHubError):
                    client.list_problem_submissions("MATH-10171")

    def test_partial_search_does_not_reset_author_count(self):
        from unittest.mock import patch
        client = am.GitHubClient("unused", "org/project")
        for data in ({}, {"incomplete_results": True, "total_count": 0}, {"total_count": -1}):
            with patch.object(client, "_request", return_value=data):
                with self.assertRaises(am.GitHubError):
                    client.count_author_merges_since("alice", "2026-01-01")

    def test_concurrent_solution_prs_blocked_at_merge_time_ap6(self) -> None:
        client = _FakeClient()
        for num, author in ((101, "alice"), (102, "bob")):
            sha = f"sha-{num}"
            files = [_file(f"submissions/solutions/ARXC-30100/{author}-sol.json", sha=f"b-{num}")]
            client.files[num] = files
            client.checks[sha] = _green_checks()
            client.blobs[f"b-{num}"] = (
                f'{{"problem_id": "ARXC-30100", "contribution_type": "solution", '
                f'"github_handle": "{author}", "summary": "solution claim {num}"}}'
            )
            listed = _list_pr(num, sha, user={"login": author})
            detailed = _pr(number=num, head={"sha": sha}, user={"login": author}, mergeable=True, mergeable_state="clean")
            client.prs[num] = detailed
            client.open_list.append(listed)
        results = am.process_queue(
            client,
            client.open_list,
            dry_run=False,
            limits=am.RunLimits(max_merges=10, max_inspect=10, max_per_author_day=20),
            update_behind=False,
        )
        self.assertEqual([r.number for r in results if r.merged], [101])
        self.assertFalse(results[1].merged)
        self.assertIn("merge-time claim guard", results[1].reason)


class GraphQLCacheAndRebaseTests(unittest.TestCase):
    def test_rebase_merge_is_used_instead_of_squash(self) -> None:
        client = _FakeClient()
        _ready_submission(client, 42, "deadbeef")
        results = am.process_queue(
            client,
            client.open_list,
            dry_run=False,
            limits=None,
            update_behind=False,
        )
        self.assertTrue(results[0].merged, results[0].reason)
        self.assertEqual(client.merge_methods, ["rebase"])

    def test_missing_rebase_never_falls_back(self):
        client = _FakeClient()
        _ready_submission(client, 1, "safe")
        client.rebase_merge = None
        result = am.process_pr(client, client.open_list[0], dry_run=False)
        self.assertFalse(result.merged)
        self.assertIn("rebase unavailable", result.reason)
        self.assertEqual(client.merge_methods, [])
        self.assertFalse(hasattr(am.GitHubClient, "squash_merge"))

    def test_head_changed_between_inspection_and_merge(self):
        client = _FakeClient()
        _ready_submission(client, 1, "safe")
        client.prs[1]["head"]["sha"] = "uninspected"
        result = am.process_pr(client, client.open_list[0], dry_run=False)
        self.assertIn("head changed", result.reason)
        self.assertEqual(client.merge_methods, [])

    def test_retry_never_uses_new_head(self):
        from unittest.mock import patch
        client = _FakeClient()
        _ready_submission(client, 1, "safe")

        def race(number, *, sha):
            client.prs[number]["head"]["sha"] = "uninspected"
            raise am.GitHubError(409, "transient")

        with patch.object(client, "rebase_merge", side_effect=race) as merge, patch.object(am.time, "sleep"):
            result = am.process_pr(client, client.open_list[0], dry_run=False)
        merge.assert_called_once_with(1, sha="safe")
        self.assertIn("head changed", result.reason)
        self.assertFalse(result.merged)
        self.assertEqual(client.merge_methods, [])

    def test_graphql_prefetched_red_and_graveyard_prs_use_zero_rest_calls(self) -> None:
        client = _FakeClient()
        red_node = {
            "number": 201,
            "title": "Red PR",
            "state": "OPEN",
            "isDraft": False,
            "locked": False,
            "mergeable": "MERGEABLE",
            "mergeStateStatus": "CLEAN",
            "baseRefName": "main",
            "headRefOid": "sha-red-gql",
            "author": {"login": "alice"},
            "files": {"pageInfo": {"hasNextPage": False}, "nodes": [{"path": "submissions/solutions/MATH-10170/alice-x.json", "changeType": "ADDED"}]},
            "commits": {"nodes": [{"commit": {"oid": "sha-red-gql", "statusCheckRollup": {"contexts": {"nodes": [
                {"__typename": "CheckRun", "databaseId": 1, "name": "validate-and-verify", "status": "COMPLETED", "conclusion": "FAILURE"},
            ]}}}}]},
        }
        dead_node = {
            "number": 202,
            "title": "Dead end PR",
            "state": "OPEN",
            "isDraft": False,
            "locked": False,
            "mergeable": "MERGEABLE",
            "mergeStateStatus": "CLEAN",
            "baseRefName": "main",
            "headRefOid": "sha-dead-gql",
            "author": {"login": "alice"},
            "files": {"pageInfo": {"hasNextPage": False}, "nodes": [{"path": "submissions/graveyard/PHYS-0001/alice-dead.json", "changeType": "ADDED"}]},
            "commits": {"nodes": [{"commit": {"oid": "sha-dead-gql", "statusCheckRollup": {"contexts": {"nodes": [
                {"__typename": "CheckRun", "databaseId": 2, "name": "validate-and-verify", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"__typename": "CheckRun", "databaseId": 3, "name": "triage-and-verify", "status": "COMPLETED", "conclusion": "SUCCESS"},
                {"__typename": "CheckRun", "databaseId": 4, "name": "scientific-clearance-v1", "status": "COMPLETED", "conclusion": "SUCCESS"},
            ]}}}}]},
        }
        prs = [am.normalize_graphql_pr(red_node), am.normalize_graphql_pr(dead_node)]
        cache: dict[str, str] = {}
        results = am.process_queue(client, prs, dry_run=False, limits=am.RunLimits(), update_behind=False, status_cache=cache)
        self.assertEqual([r.merged for r in results], [False, False])
        self.assertEqual(client.check_calls, 0)
        self.assertEqual(client.file_calls, 0)
        self.assertEqual(client.get_pr_calls, 0)
        self.assertIn("202:sha-dead-gql", cache)
        self.assertNotIn("201:sha-red-gql", cache)  # transient CI failure is not permanently cached

    def test_clearance_is_bound_to_actions_suite_and_head(self):
        for change in ({"head_sha": "other"}, {"app": {"slug": "other"}}, {"check_suite": {"id": 99}}):
            client = _FakeClient()
            _ready_submission(client, 3, "head")
            client.checks["head"][-1].update(change)
            result = am.process_pr(client, client.open_list[0], dry_run=False)
            self.assertFalse(result.merged)
            self.assertEqual(client.merge_calls, 0)

    def test_status_cache_skips_spec_audit_with_zero_rest_calls_on_second_sweep(self) -> None:
        client = _FakeClient()
        files = [_file("submissions/solutions/MATH-10170/alice-audit.json", sha="blob-sa")]
        client.files[301] = files
        client.checks["sha-sa-1"] = _green_checks()
        client.blobs["blob-sa"] = SPEC_AUDIT_JSON
        listed = _list_pr(301, "sha-sa-1")
        client.prs[301] = _pr(number=301, head={"sha": "sha-sa-1"})

        cache: dict[str, str] = {}
        r1 = am.process_queue(client, [listed], dry_run=False, limits=am.RunLimits(), update_behind=False, status_cache=cache)
        self.assertFalse(r1[0].merged)
        self.assertIn("spec_audit", r1[0].reason)
        self.assertIn("301:sha-sa-1", cache)
        calls_after_first = (client.check_calls, client.file_calls)

        # Second sweep with same SHA must make 0 REST calls.
        r2 = am.process_queue(client, [listed], dry_run=False, limits=am.RunLimits(), update_behind=False, status_cache=cache)
        self.assertFalse(r2[0].merged)
        self.assertIn("cached skip", r2[0].reason)
        self.assertEqual((client.check_calls, client.file_calls), calls_after_first)

        # New SHA invalidates the cache entry.
        client.checks["sha-sa-2"] = _green_checks()
        listed_v2 = _list_pr(301, "sha-sa-2")
        r3 = am.process_queue(client, [listed_v2], dry_run=False, limits=am.RunLimits(), update_behind=False, status_cache=cache)
        self.assertFalse(r3[0].merged)
        self.assertNotIn("cached skip", r3[0].reason)

    def test_targeted_only_never_falls_back_to_full_sweep(self) -> None:
        client = _FakeClient()
        _ready_submission(client, 10, "aaa")
        prs, targeted = am.select_prs(client, sha=None, numbers=[], targeted_only=True)
        self.assertTrue(targeted)
        self.assertEqual(prs, [])

    def test_workflow_concurrency_schedule_and_targeted_flags(self) -> None:
        wf = (ROOT / ".github" / "workflows" / "auto-merge-submissions.yml").read_text(encoding="utf-8")
        self.assertIn("group: auto-merge-submissions\n", wf)
        self.assertIn("cancel-in-progress: false", wf)
        self.assertIn('cron: "*/15 * * * *"', wf)
        self.assertIn("--targeted-only", wf)
        self.assertIn("--status-cache", wf)


if __name__ == "__main__":
    unittest.main()
