#!/usr/bin/env python3
"""Tests for deploy-time web/data/live.json generation and no-commit live-counter.yml."""
from __future__ import annotations

import datetime as dt
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import update_live_counter as ulc  # noqa: E402


class LiveCounterTests(unittest.TestCase):
    def test_compute_live_metrics_counts_real_community_activity_and_excludes_maintainers(self) -> None:
        now = dt.datetime(2026, 12, 1, 14, 30, 0, tzinfo=dt.timezone.utc)
        payload = {
            "data": {
                "repository": {
                    "defaultBranchRef": {
                        "target": {
                            "history": {
                                "nodes": [
                                    {"author": {"user": {"login": "alice"}}},
                                    {"author": {"user": {"login": "Okidoki9903"}}},
                                ]
                            }
                        }
                    },
                    "pullRequests": {
                        "nodes": [
                            {
                                "updatedAt": "2026-12-01T14:10:00Z",
                                "author": {"login": "bob"},
                                "commits": {"nodes": [{"commit": {"statusCheckRollup": {"state": "PENDING"}}}]},
                            },
                            {
                                "updatedAt": "2026-12-01T12:00:00Z",
                                "author": {"login": "carol"},
                                "commits": {"nodes": [{"commit": {"statusCheckRollup": {"state": "EXPECTED"}}}]},
                            },
                            {
                                "updatedAt": "2026-12-01T14:20:00Z",
                                "author": {"login": "Okidoki9903"},
                                "commits": {"nodes": [{"commit": {"statusCheckRollup": {"state": "PENDING"}}}]},
                            },
                        ]
                    },
                }
            }
        }
        metrics = ulc.compute_live_metrics(payload, now)
        self.assertEqual(metrics["updated_at"], "2026-12-01T14:30:00Z")
        self.assertEqual(metrics["window_minutes"], 60)
        # alice (commit < 60m) + bob (PR updated < 60m); carol > 60m; maintainer excluded
        self.assertEqual(metrics["active_contributors_60m"], 2)
        # bob (PENDING) + carol (EXPECTED); maintainer PR excluded
        self.assertEqual(metrics["open_prs_in_ci"], 2)

    def test_only_deploy_schedules_refresh_and_main_still_triggers_it(self) -> None:
        workflows = ROOT / ".github" / "workflows"
        deploy = (workflows / "deploy.yml").read_text(encoding="utf-8")
        manual = (workflows / "live-counter.yml").read_text(encoding="utf-8")
        self.assertEqual(deploy.count("- cron:"), 1)
        self.assertIn('cron: "*/15 * * * *"', deploy)
        self.assertIn("push:\n    branches: [main]", deploy)
        self.assertNotIn("schedule:", manual)
        self.assertIn("workflow_dispatch:", manual)

    def test_live_counter_workflow_dispatches_deploy_without_pushing_to_main(self) -> None:
        wf = (ROOT / ".github" / "workflows" / "live-counter.yml").read_text(encoding="utf-8")
        self.assertIn("deploy.yml/dispatches", wf)
        self.assertIn("actions: write", wf)
        self.assertNotIn("git push", wf)
        self.assertNotIn("git commit", wf)
        self.assertNotIn("contents: write", wf)
        self.assertIn("< 100", wf)

    def test_deploy_workflow_generates_live_json_before_cloudflare_deploy(self) -> None:
        wf = (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
        gen_idx = wf.find("python scripts/update_live_counter.py --out web/data/live.json")
        dep_idx = wf.find("pages deploy web")
        self.assertGreater(gen_idx, 0, "deploy.yml must run update_live_counter.py")
        self.assertGreater(dep_idx, gen_idx, "update_live_counter.py must run before Cloudflare deploy")

    def test_frontend_hides_stale_live_json_over_45_minutes(self) -> None:
        app = (ROOT / "web" / "assets" / "app.js").read_text(encoding="utf-8")
        self.assertIn("ageMin > 45", app)
        self.assertIn('fetch("/data/live.json"', app)


if __name__ == "__main__":
    unittest.main()
