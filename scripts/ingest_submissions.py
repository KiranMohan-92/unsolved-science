#!/usr/bin/env python3
"""Prepare one review PR per batch and acknowledge only confirmed merges.

Offline: python scripts/ingest_submissions.py --input-file pending.json --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import tempfile
import sys
import urllib.error
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import intake_provenance as receipt  # noqa: E402
import submission_lib as sl  # noqa: E402
from unsolved import VERIFIER_MAP  # noqa: E402

USER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
PROBLEM = re.compile(r"[A-Z]{2,10}-[0-9]{1,8}")
ITEM_ID = re.compile(r"[a-fA-F0-9-]{8,64}")


def _default_verifier_for(pid: str) -> pathlib.Path | None:
    script = VERIFIER_MAP.get(pid.upper())
    return script if script and script.is_file() else None


def _http_json(
    url: str,
    *,
    token: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "unsolved-ingest/1.0",
        "Accept": "application/json",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("expected a Worker response object")
    return data


def fetch_pending(api_url: str, token: str, limit: int = 50) -> list[dict[str, Any]]:
    base = api_url.rstrip("/")
    res = _http_json(f"{base}/internal/pending?limit={limit}", token=token, method="GET")
    items = res.get("submissions")
    if (not isinstance(items, list) or not all(isinstance(item, dict) for item in items)
            or type(res.get("count")) is not int or res["count"] != len(items)):
        raise ValueError("incomplete pending page")
    return items


def post_resolve(api_url: str, token: str, updates: list[dict[str, Any]]) -> dict[str, Any]:
    if not updates:
        return {"ok": True, "updated": 0}
    base = api_url.rstrip("/")
    return _http_json(
        f"{base}/internal/resolve",
        token=token,
        method="POST",
        body={"updates": updates},
    )


def _existing_payload_hashes(repo_root: pathlib.Path) -> set[str]:
    hashes: set[str] = set()
    sub_root = repo_root / "submissions"
    for area in ("solutions", "graveyard"):
        base = sub_root / area
        if not base.is_dir():
            continue
        for p in base.rglob("*.json"):
            if "artifacts" in p.parts:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("payload") is not None:
                    hashes.add(sl.sha256_hex(sl.canonical_json(data["payload"])))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
    return hashes


def normalize_submission_record(item: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Build a schema-conformant submission dict from a queued API item.

    Returns (submission_dict, area, error_message).
    """
    github_user = str(item.get("github_user") or "").strip()
    problem_id = str(item.get("problem_id") or "").strip().upper()
    raw_payload = item.get("payload")
    if not USER.fullmatch(github_user) or not PROBLEM.fullmatch(problem_id) or not isinstance(raw_payload, dict):
        return None, None, "Malformed queued submission (missing github_user, problem_id, or payload object)"

    doc = dict(raw_payload)
    # Prevent handle or problem_id spoofing inside the payload
    declared_handle = doc.get("github_handle")
    if declared_handle is not None and str(declared_handle).strip().lower() != github_user.lower():
        return (
            None,
            None,
            f"payload.github_handle ({declared_handle!r}) does not match SSH-authenticated github_user ({github_user!r})",
        )
    declared_pid = doc.get("problem_id")
    if declared_pid is not None and str(declared_pid).strip().upper() != problem_id:
        return (
            None,
            None,
            f"payload.problem_id ({declared_pid!r}) does not match envelope problem_id ({problem_id!r})",
        )

    doc["github_handle"] = github_user
    doc["problem_id"] = problem_id
    doc.setdefault("schema_version", "1.0")
    created_at = str(item.get("created_at") or "")
    default_date = created_at[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", created_at) else dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    doc.setdefault("date", default_date)
    doc.pop("slug", None)

    # Disallow unbundled file path references in JSON-only API submissions
    for file_key in ("artifact_file", "proof_file"):
        if file_key in doc:
            return (
                None,
                None,
                f"API submissions are self-contained JSON and cannot reference external {file_key!r}; open a pull request for multi-file artifacts",
            )

    area = "graveyard" if doc.get("contribution_type") == "dead_end" else "solutions"
    return doc, area, None


def review_plan(item: dict[str, Any], doc: dict[str, Any], area: str) -> dict[str, str]:
    """Stable key and path for an authenticated queue item."""
    sid = item["submission_id"]
    user, pid = doc["github_handle"], doc["problem_id"]
    if (area not in {"solutions", "graveyard"} or not ITEM_ID.fullmatch(sid)
            or not USER.fullmatch(user) or not PROBLEM.fullmatch(pid)):
        raise ValueError("invalid queue identity")
    key = sl.sha256_hex(sid.encode("utf-8"))
    return {
        "submission_id": sid, "github_user": user, "problem_id": pid,
        "key": key[:24], "document": doc,
        "path": f"submissions/{area}/{pid}/{user.lower()}-api-{key[:24]}.json",
    }


def github(path: str, body=None):
    """Use the runner's gh credential without putting it in URLs or arguments."""
    repo = os.environ["GITHUB_REPOSITORY"]
    args = ["gh", "api", f"/repos/{repo}/{path}"]
    if body is not None:
        args += ["--method", "POST", "--input", "-"]
    result = subprocess.run(args, input=json.dumps(body).encode() if body is not None else None,
                            capture_output=True, timeout=45, check=True)
    return json.loads(result.stdout)


def prepare(reviews, base, run_id, api=github):
    """Create immutable Git objects only. The publish job owns branch creation."""
    keys = "-".join(r["key"] for r in reviews)
    branch = f"ssh-intake/{run_id}/{keys}"
    if not receipt.BATCH.fullmatch(branch) or not receipt.SHA.fullmatch(base):
        raise ValueError("invalid batch")
    parent = api(f"git/commits/{base}")
    entries = []
    for r in reviews:
        if (not receipt.signed_path(r["path"], r["document"]["github_handle"])
                or not r["path"].endswith(f'-{r["key"]}.json')):
            raise ValueError("invalid submission path")
        entries.append({"path": r["path"], "mode": "100644", "type": "blob",
                        "content": sl.canonical_json(r["document"]).decode("utf-8")})
    tree = api("git/trees", {"base_tree": parent["tree"]["sha"], "tree": entries})
    identity = {"name": "Unsolved Maintainer", "email": "maintainers@unsolved.science"}
    commit = api("git/commits", {"tree": tree["sha"], "parents": [base],
                                "message": "Submit SSH-verified contributions for review",
                                "author": identity, "committer": identity})
    if (not receipt.SHA.fullmatch(commit["sha"]) or
            not all(commit[role][k] == v for k, v in identity.items() for role in ("author", "committer"))):
        raise ValueError("invalid batch identity")
    return branch, commit["sha"]


def publish(branch, sha, api=github):
    """Create a new ref and one ordinary PR. Never update a ref, even on retry."""
    if not receipt.BATCH.fullmatch(branch) or not receipt.SHA.fullmatch(sha):
        raise ValueError("invalid publication")
    refs = api(f"git/matching-refs/heads/{branch}")
    if not refs:
        refs = [api("git/refs", {"ref": f"refs/heads/{branch}", "sha": sha})]
    if (len(refs) != 1 or refs[0]["ref"] != f"refs/heads/{branch}"
            or refs[0]["object"]["sha"] != sha):
        raise ValueError("unexpected intake ref")
    pulls = find_pulls(branch, api)
    if not pulls:
        pulls = [api("pulls", {"head": branch, "base": "main", "title": "Review SSH-signed submissions",
                               "body": "Signed batch awaiting standard triage, validation and review."})]
    if len(pulls) != 1 or pulls[0]["head"]["sha"] != sha:
        raise ValueError("unexpected intake PR")


def find_pulls(branch, api):
    owner = os.environ["GITHUB_REPOSITORY"].split("/")[0]
    return api(f"pulls?state=all&base=main&head={owner}:{branch}")


def reconcile(items, repo_root, api=github):
    """Recover partial publications and keep in-flight items out of later batches."""
    waiting = {}
    for item in items:
        sid = item["submission_id"]
        if not isinstance(sid, str) or not ITEM_ID.fullmatch(sid):
            raise ValueError("invalid queued id")
        waiting[sl.sha256_hex(sid.encode())[:24]] = item
    updates = []
    for ref in api("git/matching-refs/heads/ssh-intake/"):
        branch = ref["ref"].removeprefix("refs/heads/")
        match = receipt.BATCH.fullmatch(branch)
        if not match:
            continue
        keys = set(match[2].split("-")) & waiting.keys()
        if not keys:
            continue
        repo = os.environ["GITHUB_REPOSITORY"]
        sha = ref["object"]["sha"]
        head = {"ref": branch, "sha": sha, "repo": {"full_name": repo}}
        if not receipt.verified(repo, head, lambda p: api(p.removeprefix(f"/repos/{repo}/"))):
            raise ValueError("unconfirmed batch provenance")
        pulls = find_pulls(branch, api)
        if not pulls:
            publish(branch, sha, api)
        elif len(pulls) != 1 or pulls[0]["head"]["sha"] != sha:
            raise ValueError("ambiguous batch")
        for key in keys:
            item = waiting.pop(key)
            if not pulls or pulls[0]["state"] == "open":
                continue
            pr = pulls[0]
            if pr["state"] != "closed":
                raise ValueError("unknown PR state")
            sid = item["submission_id"]
            if not pr["merged_at"]:
                updates.append({"submission_id": sid, "status": "rejected",
                                "reason": "Review PR closed without merging."})
                continue
            doc, area, error = normalize_submission_record(item)
            if error or not receipt.SHA.fullmatch(pr["merge_commit_sha"]):
                raise ValueError("invalid merge record")
            target = repo_root / review_plan(item, doc, area)["path"]
            if not target.is_file() or target.read_bytes() != sl.canonical_json(doc):
                raise ValueError("merged content not confirmed on main")
            updates.append({"submission_id": sid, "status": "accepted", "commit_sha": pr["merge_commit_sha"]})
    return list(waiting.values()), updates



def process_batch(
    items: list[dict[str, Any]],
    *,
    repo_root: pathlib.Path = ROOT,
    verifier_for=None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Never write a contributor path into the checkout or authorize a merge."""
    vfn = verifier_for or _default_verifier_for
    hashes = _existing_payload_hashes(repo_root)
    seen: set[str] = set()
    reviews, rejected, updates = [], [], []
    for item in items:
        sid = item.get("submission_id")
        if not isinstance(sid, str) or not ITEM_ID.fullmatch(sid):
            raise ValueError("invalid queue identifier")
        if sid in seen:
            continue
        seen.add(sid)
        doc, area, error = normalize_submission_record(item)
        if doc and area and not error:
            plan = review_plan(item, doc, area)
            if (repo_root / plan["path"]).exists():
                raise ValueError("existing path requires reconciliation")
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                dest = root / plan["path"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(sl.canonical_json(doc))
                result = sl.check_submission(dest, vfn, submission_root=root / "submissions")
            # A verifier outage must leave the item pending for a later retry.
            if any("timed out" in e or "exit 124" in e for e in result.errors):
                raise RuntimeError("verifier timeout; no decisions published")
            if result.ok and result.payload_sha256 in hashes and result.contribution_type in sl.MACHINE_CHECKED_TYPES:
                result.fail("payload is identical to an existing submission (duplicate claim)")
            if result.ok:
                if result.payload_sha256:
                    hashes.add(result.payload_sha256)
                # An earlier held claim is not a merged result. Recheck against
                # main at review time, including concurrent and competing claims.
                reviews.append({**plan, "status": "needs_review", "type": result.contribution_type,
                                "review": result.human_review, "machine_checked": result.machine_verified})
                continue
            error = " | ".join(result.errors)
        rejected.append({"submission_id": sid, "status": "rejected", "reason": error or "Invalid input"})
        # Do not publish exception details, local paths or submitted content.
        updates.append({"submission_id": sid, "status": "rejected",
                        "reason": "Validation failed. Check identity, schema, novelty, evidence and prior claims."})
    return {
        "processed": len(seen), "accepted_count": 0, "commit_sha": None,
        "review_count": len(reviews), "reviews": reviews,
        "rejected_count": len(rejected), "rejected": rejected,
        "updates": [] if dry_run else updates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Route SSH-signed submissions through PR review.")
    parser.add_argument("--publish", action="store_true", help="Publish a recorded batch")
    parser.add_argument("--api-url", default=os.environ.get("INGEST_API_URL", ""), help="Worker base URL")
    parser.add_argument("--limit", type=int, default=50, help="Max pending items per batch (default 50)")
    parser.add_argument("--input-file", help="Offline JSON file containing pending submissions (skips HTTP fetch)")
    parser.add_argument("--report-file", help="Optional path to write JSON batch report")
    parser.add_argument("--dry-run", action="store_true", help="Verify without publishing queue updates")
    args = parser.parse_args(argv)

    if args.publish:
        if args.input_file or args.dry_run:
            parser.error("publication is incompatible with offline validation")
        publish(os.environ["BATCH_BRANCH"], os.environ["BATCH_SHA"])
        return 0

    token = os.environ.get("INGEST_API_TOKEN", "") if not args.input_file else ""
    if args.input_file:
        raw = json.loads(pathlib.Path(args.input_file).read_text(encoding="utf-8"))
        items = raw["submissions"] if isinstance(raw, dict) and "submissions" in raw else raw
        if not isinstance(items, list):
            print("ERROR: --input-file must contain a JSON array or {'submissions': [...]}", file=sys.stderr)
            return 2
    else:
        if not args.api_url or not token:
            print("[SKIP] INGEST_API_URL or INGEST_API_TOKEN not set; nothing to ingest.")
            return 0
        try:
            items = fetch_pending(args.api_url, token, limit=args.limit)
        except (urllib.error.URLError, TimeoutError, ValueError):
            print("ERROR: failed to fetch pending submissions. Retry later.", file=sys.stderr)
            return 1

    if not items:
        print("No pending submissions to ingest.")
        return 0

    offline = args.dry_run or bool(args.input_file)
    updates = []
    if not offline:
        items, updates = reconcile(items, ROOT)
        items = items[:5]
    # Verifier subprocesses must not inherit the workflow credentials.
    credentials = {key: os.environ.pop(key) for key in
                   ("GH_TOKEN", "INGEST_API_TOKEN", "GITHUB_TOKEN") if key in os.environ}
    try:
        summary = process_batch(items, repo_root=ROOT, dry_run=offline)
    finally:
        os.environ.update(credentials)
    if summary["reviews"] and not offline:
        branch, sha = prepare(summary["reviews"], os.environ["GITHUB_SHA"], os.environ["GITHUB_RUN_ID"])
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print(f"branch={branch}\nsha={sha}", file=stream)
    summary["updates"].extend(updates)
    print(f"Prepared {summary['review_count']} for review, reporting {len(summary['updates'])} decisions.")

    if args.report_file:
        pathlib.Path(args.report_file).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if not args.dry_run and not args.input_file and summary["updates"]:
        try:
            response = post_resolve(args.api_url, token, summary["updates"])
            if (response.get("ok") is not True or type(response.get("updated")) is not int
                    or response["updated"] != len(summary["updates"])):
                print("Queue changed or incompatible Worker. Re-fetch pending items.", file=sys.stderr)
                return 1
        except (urllib.error.URLError, TimeoutError, ValueError):
            print("ERROR: status update unconfirmed. Re-fetch pending items.", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        sys.exit("Batch not confirmed. Check workflow permissions and retry.")
