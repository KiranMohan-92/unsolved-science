#!/usr/bin/env python3
"""Unit tests for scripts/ingest_submissions.py (SSH-signed review queue)."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import scripts.ingest_submissions as ingest  # noqa: E402


IDENTITY = {"name": "Unsolved Maintainer", "email": "maintainers@unsolved.science"}


class TestIngestSubmissions(unittest.TestCase):
    def test_batch_holds_passing_items_with_attribution_and_rejects_invalid_items(self) -> None:
        strassen_payload = json.loads(
            (ROOT / "verifiers" / "cs-0001-matmul-rank" / "example_strassen_2x2.json").read_text(encoding="utf-8")
        )

        # Two valid submissions from two distinct authors + three invalid submissions
        pending = [
            {
                "submission_id": "11111111-aaaa-bbbb-cccc-000000000001",
                "github_user": "alice-dev",
                "problem_id": "CS-0001",
                "created_at": "2026-12-05T10:00:00Z",
                "payload": {
                    "contribution_type": "milestone",
                    "milestone_id": "CS-0001.M1",
                    "models_or_engines": ["local-solver"],
                    "summary": "Strassen 2x2 exact rank-7 tensor verification via SSH-signed API.",
                    "payload": strassen_payload,
                    "novelty": {
                        "class": "reproduction",
                        "searched": ["github_repo", "arxiv"],
                        "claim_delta": "Reproduces known Strassen 2x2 rank-7 baseline via signed API batch test.",
                    },
                    "impact": {
                        "what": "Checks the exact 2x2 matrix multiplication rank-7 decomposition.",
                        "why_it_matters": "Exercises automated tensor-rank verification end-to-end.",
                        "honest_size": "ant",
                        "honest_size_reason": "Reproduces a known 1969 decomposition for pipeline validation.",
                        "if_scaled": "If extended to 4x4 with rank below 49, it could speed up dense linear algebra.",
                        "limits": "Applies only to 2x2 matrices and does not improve any frontier record.",
                    },
                },
            },
            {
                "submission_id": "22222222-aaaa-bbbb-cccc-000000000002",
                "github_user": "bob-researcher",
                "problem_id": "PHYS-0001",
                "created_at": "2026-12-05T10:05:00Z",
                "payload": {
                    "contribution_type": "dead_end",
                    "category": "theoretical_barrier",
                    "models_or_engines": ["local-analysis"],
                    "approach": "Purely 2D local planar stabilizer layout on square lattice without non-local checks",
                    "reason": "Blocked by the Bravyi-Poulin-Terhal bound k*d^2 = O(n) for geometrically local 2D stabilizer codes.",
                    "summary": "Documented 2D local qLDPC obstruction submitted via SSH-signed API.",
                },
            },
            # Invalid #1: fails real CS-0001 verifier (bad tensor decomposition)
            {
                "submission_id": "33333333-aaaa-bbbb-cccc-000000000003",
                "github_user": "charlie-bad",
                "problem_id": "CS-0001",
                "created_at": "2026-12-05T10:06:00Z",
                "payload": {
                    "contribution_type": "milestone",
                    "milestone_id": "CS-0001.M1",
                    "models_or_engines": ["local-solver"],
                    "summary": "Invalid rank-1 tensor decomposition that must fail the real CS-0001 verifier.",
                    "payload": {"n": 2, "U": [[[1, 0], [0, 0]]], "V": [[[1, 0], [0, 0]]], "W": [[[1, 0], [0, 0]]]},
                    "novelty": {
                        "class": "reproduction",
                        "searched": ["github_repo"],
                        "claim_delta": "Intentionally broken tensor to verify rejection path.",
                    },
                    "impact": {
                        "what": "Tests verifier rejection of an invalid tensor decomposition.",
                        "why_it_matters": "Ensures invalid API submissions never enter main.",
                        "honest_size": "ant",
                        "honest_size_reason": "Negative test payload only.",
                        "if_scaled": "Could catch malformed automated submissions before merge.",
                        "limits": "Synthetic failure case.",
                    },
                },
            },
            # Invalid #2: handle spoofing (payload.github_handle != SSH-authenticated github_user)
            {
                "submission_id": "44444444-aaaa-bbbb-cccc-000000000004",
                "github_user": "dave-spoof",
                "problem_id": "PHYS-0001",
                "created_at": "2026-12-05T10:07:00Z",
                "payload": {
                    "github_handle": "someone-else",
                    "contribution_type": "dead_end",
                    "category": "theoretical_barrier",
                    "models_or_engines": ["local-analysis"],
                    "approach": "Spoofed handle attempt",
                    "reason": "Should be rejected immediately because handle does not match SSH identity.",
                },
            },
            # Invalid #3: duplicate of item #1 payload in the same batch
            {
                "submission_id": "55555555-aaaa-bbbb-cccc-000000000005",
                "github_user": "eve-dup",
                "problem_id": "CS-0001",
                "created_at": "2026-12-05T10:08:00Z",
                "payload": {
                    "contribution_type": "milestone",
                    "milestone_id": "CS-0001.M1",
                    "models_or_engines": ["local-solver"],
                    "summary": "Duplicate Strassen 2x2 tensor payload submitted in the same batch.",
                    "payload": strassen_payload,
                    "novelty": {
                        "class": "reproduction",
                        "searched": ["github_repo"],
                        "claim_delta": "Duplicate test payload.",
                    },
                    "impact": {
                        "what": "Tests duplicate payload rejection within one ingest batch.",
                        "why_it_matters": "Prevents duplicate claims entering in the same batch.",
                        "honest_size": "ant",
                        "honest_size_reason": "Duplicate test case.",
                        "if_scaled": "Could stop spam duplicates automatically.",
                        "limits": "Test only.",
                    },
                },
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            tmp_repo = pathlib.Path(td)
            result = ingest.process_batch(pending, repo_root=tmp_repo)
            self.assertEqual(result["processed"], 5)
            self.assertEqual(result["accepted_count"], 0)
            self.assertEqual(result["review_count"], 2, result["rejected"])
            self.assertEqual(result["rejected_count"], 3)
            self.assertIsNone(result["commit_sha"])
            self.assertFalse(list(tmp_repo.iterdir()))
            self.assertEqual({u["status"] for u in result["updates"]}, {"rejected"})
            alice, bob = result["reviews"]
            self.assertEqual(alice["document"]["github_handle"], "alice-dev")
            api = mock.Mock(side_effect=[{"tree": {"sha": "base"}}, {"sha": "tree"},
                {"sha": "a" * 40, "author": IDENTITY, "committer": IDENTITY}])
            branch, sha = ingest.prepare([alice, bob], "b" * 40, "42", api)
            self.assertEqual(sha, "a" * 40)
            self.assertEqual(branch, f"ssh-intake/42/{alice['key']}-{bob['key']}")
            tree, commit = [c.args[1] for c in api.call_args_list[1:]]
            self.assertEqual([e["path"] for e in tree["tree"]], [alice["path"], bob["path"]])
            self.assertEqual(commit["parents"], ["b" * 40])
            self.assertEqual(commit["author"], IDENTITY)
            self.assertEqual(commit["committer"], IDENTITY)
            self.assertTrue(alice["machine_checked"])
            self.assertFalse(bob["machine_checked"])
            self.assertIn("graveyard/PHYS-0001/bob-researcher-", bob["path"])
            self.assertEqual(ingest.process_batch(pending[:2], repo_root=tmp_repo, dry_run=True)["updates"], [])
            self.assertEqual(ingest.process_batch([pending[0]] * 2, repo_root=tmp_repo)["reviews"], [alice])
            path = tmp_repo / alice["path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"preserve existing content")
            with self.assertRaises(ValueError):
                ingest.process_batch(pending[:1], repo_root=tmp_repo)
            self.assertEqual(path.read_bytes(), b"preserve existing content")

            # Verify rejection reasons are populated and descriptive
            rej_by_id = {r["submission_id"]: r["reason"] for r in result["rejected"]}
            self.assertIn("verifier rejected", rej_by_id["33333333-aaaa-bbbb-cccc-000000000003"].lower())
            self.assertIn("does not match", rej_by_id["44444444-aaaa-bbbb-cccc-000000000004"])
            self.assertIn("duplicate", rej_by_id["55555555-aaaa-bbbb-cccc-000000000005"].lower())

    def test_preserve_supplied_date_and_block_identity_path_override(self):
        item = {"github_user": "alice", "problem_id": "CS-0001", "created_at": "2026-12-10T00:00:00Z",
                "payload": {"date": "2026-01-01", "contribution_type": "solution"}}
        doc, _, _ = ingest.normalize_submission_record(item)
        self.assertEqual(doc["date"], "2026-01-01")
        self.assertEqual(ingest.normalize_submission_record(dict(item, payload={}))[0]["date"], "2026-12-10")
        for field in ("github_user", "problem_id"):
            self.assertIsNone(ingest.normalize_submission_record({**item, field: "../outside"})[0])

    def test_trusted_execution_only(self):
        workflow = (ROOT / ".github/workflows/ingest.yml").read_text(encoding="utf-8")
        self.assertNotIn("--push", workflow)
        self.assertIn("persist-credentials: false", workflow)
        self.assertIn("github.ref == 'refs/heads/main'", workflow)
        self.assertIn("needs: [ingest-batch, receipt]", workflow)
        self.assertIn("pull-requests: write", workflow)

    @mock.patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo")
    def test_publication_and_retry_never_update_an_existing_ref(self):
        branch, sha = "ssh-intake/23/" + "e" * 24, "f" * 40
        ref = {"ref": "refs/heads/" + branch, "object": {"sha": sha}}
        pr = {"head": {"sha": sha}}
        api = mock.Mock(side_effect=[[], ref, [], pr, [ref], [pr]])
        ingest.publish(branch, sha, api)
        ingest.publish(branch, sha, api)
        writes = [c.args for c in api.call_args_list if len(c.args) == 2]
        self.assertEqual([path for path, body in writes], ["git/refs", "pulls"])
        self.assertEqual(writes[0][1], {"ref": ref["ref"], "sha": sha})
        self.assertEqual(writes[1][1]["base"], "main")
        self.assertEqual(writes[1][1]["head"], branch)
        with self.assertRaises(ValueError):
            ingest.publish(branch, "0" * 40, mock.Mock(return_value=[ref]))
        with self.assertRaises(ValueError):
            ingest.publish("main", sha, api)

    @mock.patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo")
    def test_reconcile_waits_for_merge_and_checks_content(self):
        item = {"github_user": "alice", "submission_id": "a" * 16, "problem_id": "CS-0001",
                "payload": {"contribution_type": "milestone"}, "created_at": "2026-12-10T00:00:00Z"}
        doc, area, _ = ingest.normalize_submission_record(item)
        plan = ingest.review_plan(item, doc, area)
        branch, sha = "ssh-intake/23/" + plan["key"], "f" * 40
        ref = {"ref": "refs/heads/" + branch, "object": {"sha": sha}}
        pr = {"head": {"sha": sha}, "state": "open"}
        repo = {"full_name": "owner/repo"}
        run = {"id": 23, "event": "schedule", "head_branch": "main", "repository": repo,
               "head_repository": repo, "path": ".github/workflows/ingest.yml"}
        job = {"name": f"SSH batch {sha} {branch}", "conclusion": "success", "run_id": 23}

        def check():
            api = mock.Mock(side_effect=[[ref], run, {"jobs": [job]}, [pr]])
            return ingest.reconcile([item, dict(item, submission_id="b" * 16)], root, api)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            queued, updates = check()
            self.assertEqual([r["submission_id"] for r in queued], ["b" * 16])
            self.assertEqual(updates, [])
            pr.update(state="closed", merged_at=None)
            self.assertEqual(check()[1][0]["status"], "rejected")
            pr.update(merged_at="2026-12-11", merge_commit_sha="b" * 40)
            with self.assertRaises(ValueError):
                check()
            path = root / plan["path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(ingest.sl.canonical_json(doc))
            self.assertEqual(check()[1], [{"submission_id": item["submission_id"],
                                           "status": "accepted", "commit_sha": "b" * 40}])
            for field, bad in (("head_branch", "other"), ("event", "pull_request"), ("path", "other.yml")):
                with mock.patch.dict(run, {field: bad}), self.assertRaises(ValueError):
                    check()
            with mock.patch.dict(job, name="SSH batch " + "0" * 40), self.assertRaises(ValueError):
                check()
            with mock.patch.dict(repo, full_name="fork/repo"), self.assertRaises(ValueError):
                check()

    def test_interrupted_resolution_and_partial_acknowledgement(self):
        queue = [{"submission_id": "eeee1111", "github_user": "alice", "problem_id": "CS-0001",
                  "payload": {"github_handle": "bob"}}]
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, INGEST_API_URL="https://example.invalid", INGEST_API_TOKEN="fixture"),
            mock.patch.object(ingest, "fetch_pending", return_value=queue),
            mock.patch.object(ingest, "reconcile", return_value=(queue, [])),
            mock.patch.object(ingest, "post_resolve", side_effect=[
                ingest.urllib.error.URLError("offline"), {"ok": True, "updated": 0}, {"ok": True, "updated": 1}
            ]) as send,
            mock.patch.object(ingest, "ROOT", pathlib.Path(td)),
        ):
            self.assertEqual(ingest.main([]), 1)
            self.assertEqual(ingest.main([]), 1)
            self.assertEqual(ingest.main([]), 0)
            self.assertEqual(send.call_args_list[0], send.call_args_list[2])
            self.assertEqual(send.call_args.args[2][0]["status"], "rejected")

    def test_missing_pending_page_does_not_report_an_empty_queue(self):
        for page in ({}, {"submissions": [], "count": 1}, {"submissions": [None], "count": 1}):
            with mock.patch.object(ingest, "_http_json", return_value=page):
                with self.assertRaises(ValueError):
                    ingest.fetch_pending("https://example.invalid", "fixture")
        with mock.patch.object(ingest, "_http_json", return_value={"submissions": [], "count": 0}):
            self.assertEqual(ingest.fetch_pending("https://example.invalid", "fixture"), [])

    def test_fetch_errors_do_not_echo_transport_details(self):
        import io
        with (
            mock.patch.dict(os.environ, INGEST_API_URL="https://example.invalid", INGEST_API_TOKEN="fixture"),
            mock.patch.object(ingest, "fetch_pending", side_effect=TimeoutError("private transport details")),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stream,
        ):
            self.assertEqual(ingest.main([]), 1)
            self.assertNotIn("private transport details", stream.getvalue())

    def test_skip_gracefully_when_env_not_configured(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k not in ("INGEST_API_URL", "INGEST_API_TOKEN")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            rc = ingest.main([])
        self.assertEqual(rc, 0)

    def test_disallow_external_file_references_in_api_payload(self) -> None:
        doc, area, err = ingest.normalize_submission_record(
            {
                "submission_id": "abc",
                "github_user": "alice-dev",
                "problem_id": "CS-0001",
                "payload": {"contribution_type": "solution", "proof_file": "artifacts/evil.lean"},
            }
        )
        self.assertIsNone(doc)
        self.assertIn("proof_file", err or "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
