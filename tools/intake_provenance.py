"""Bind SSH signers to the exact commit prepared by the trusted intake workflow."""
from __future__ import annotations

import json
import os
import re
import subprocess

BATCH = re.compile(r"ssh-intake/([1-9][0-9]{0,19})/([0-9a-f]{24}(?:-[0-9a-f]{24}){0,4})")
SHA = re.compile(r"[0-9a-f]{40}")


def verified(repo, head, get):
    """Ignore branch names, PR text and commit metadata as standalone evidence."""
    ref = BATCH.fullmatch(head.get("ref") or "")
    sha = head.get("sha") or ""
    if (not ref or not SHA.fullmatch(sha) or not repo
            or (head.get("repo") or {}).get("full_name") != repo):
        return False
    run_id = ref[1]
    path = f"/repos/{repo}/actions/runs/{run_id}"
    run = get(path)
    if (str(run["id"]) != run_id or run["path"] != ".github/workflows/ingest.yml"
            or run["event"] not in ("schedule", "workflow_dispatch")
            or run["head_branch"] != "main" or run["repository"]["full_name"] != repo
            or run["head_repository"]["full_name"] != repo):
        return False
    jobs = get(path + "/jobs?per_page=100")["jobs"]
    return any(str(job["run_id"]) == run_id and job["name"] == f"SSH batch {sha} {ref[0]}"
               and job["conclusion"] == "success" for job in jobs)


def signed_path(path, handle):
    return bool(handle and re.fullmatch(
        rf"submissions/(?:solutions|graveyard)/[A-Z]+-[0-9]+/{re.escape(handle.lower())}-api-[0-9a-f]{{24}}\.json",
        path,
    ))


if __name__ == "__main__":
    # Run from the trusted base in a separate read-only step before PR code.
    def request(path):
        return json.loads(subprocess.check_output(["gh", "api", path], timeout=30))

    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as stream:
        pr = json.load(stream)["pull_request"]
    if pr["base"]["ref"] != "main" or not verified(os.environ["GITHUB_REPOSITORY"], pr["head"], request):
        raise SystemExit("Unverified SSH intake head")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print("verified=true", file=stream)
