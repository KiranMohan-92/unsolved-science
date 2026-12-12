#!/usr/bin/env python3
"""Auto-merge eligible Unsolved Science submission pull requests.

This script is intended to run from a trusted workflow on the default branch.
It never checks out or executes pull-request code. All inspection uses the
GitHub REST API (PR metadata, file lists, blobs, and check runs).

Unsafe, incomplete, or out-of-scope PRs are skipped for human review; the
script exits 0 in those cases so CI is not marked as failed.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable

_TOOLS_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import claim_guard  # noqa: E402
import intake_provenance  # noqa: E402

API_ROOT = "https://api.github.com"
DEFAULT_REPO = os.environ.get("GITHUB_REPOSITORY", "Okidoki9903/unsolved-science")
MARKER = "<!-- unsolved-auto-merge -->"
BOT_LOGINS = frozenset({"github-actions[bot]", "github-actions"})
REQUIRED_CHECK = "validate-and-verify"
TRIAGE_CHECK = "triage-and-verify"
CLEARANCE_CHECK = "scientific-clearance-v1"
CHEM_BIO_CHECK = "chem-bio-verify"
LEAN_CHECK = "lean-verify"
ALLOWED_CHECK_CONCLUSIONS = frozenset({"success", "skipped", "neutral"})
BLOCKING_CHECK_STATUSES = frozenset({
    "queued", "in_progress", "pending", "waiting", "requested", "waiting_for_deployment",
})
BLOCKING_CHECK_CONCLUSIONS = frozenset({
    "failure", "cancelled", "canceled", "timed_out", "stale", "action_required",
    "startup_failure",
})
SUBMISSION_KIND = frozenset({"solutions", "graveyard"})
NON_AUTOMERGE_CONTRIBUTION_TYPES = frozenset({
    "spec_audit", "dead_end", "cell_response_prediction", "wet_lab_prediction", "lab_confirmation",
})
PROBLEM_ID_RE = re.compile(r"^[A-Z]+-[0-9]+$")
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("github token", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("github token", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("openai-like token", re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9]{10,}")),
    ("aws access key", re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]
SHELL_SUFFIXES = frozenset({".sh", ".bash", ".zsh", ".ksh", ".bat", ".cmd", ".ps1", ".exe"})
SHELL_SHEBANG_RE = re.compile(
    r"^#!\s*(?:/usr/bin/env\s+)?(?:ba)?sh(?:\s|$)|#!\s*/bin/(?:ba)?sh(?:\s|$)",
    re.IGNORECASE,
)
PYTHON_SUFFIXES = frozenset({".py", ".pyw"})
LEAN_SUFFIXES = frozenset({".lean"})
TEXT_SCAN_SUFFIXES = PYTHON_SUFFIXES | LEAN_SUFFIXES | frozenset({
    ".json", ".md", ".txt", ".yml", ".yaml", ".toml", ".ini", ".cfg",
    ".sh", ".bash", ".zsh",
})
CHEM_BIO_SUFFIXES = frozenset({
    ".smi", ".smiles", ".sdf", ".mol", ".fasta", ".fa", ".faa", ".fna",
    ".pdb", ".ent", ".cif", ".mmcif",
})
CHEM_BIO_NAMES = frozenset({"repro.json"})
MAX_BLOB_BYTES = 2 * 1024 * 1024
TRANSIENT_MERGE_RETRIES = 3
RETRY_SLEEP_SECONDS = 3
MERGEABILITY_RETRY_SECONDS = 2
DEFAULT_MAX_MERGES_PER_RUN = 1
DEFAULT_MAX_MERGES_PER_DAY = 5
DEFAULT_MAX_INSPECT_PER_RUN = 200
DEFAULT_MAX_MERGES_PER_AUTHOR_DAY = 200
GRAPHQL_PAGE_SIZE = 50
MAX_CACHE_ENTRIES = 4000

OPEN_PRS_GRAPHQL_QUERY = """
query($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(
      states: OPEN
      first: $first
      after: $after
      orderBy: {field: UPDATED_AT, direction: DESC}
    ) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        state
        isDraft
        locked
        mergeable
        mergeStateStatus
        baseRefName
        headRefOid
        headRefName
        headRepository { nameWithOwner }
        author { login }
        files(first: 25) {
          pageInfo { hasNextPage }
          nodes { path changeType }
        }
        commits(last: 1) {
          nodes {
            commit {
              oid
              statusCheckRollup {
                contexts(first: 25) {
                  pageInfo { hasNextPage }
                  nodes {
                    __typename
                    ... on CheckRun {
                      databaseId
                      name
                      status
                      conclusion
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
"""

CACHEABLE_SKIP_SUBSTRINGS = (
    "spec_audit",
    "dead_end",
    "graveyard",
    "outside submissions/",
    "only new files are auto-merged",
    "attribution mismatch",
    "shell/executable script",
    "shell shebang",
    "contains a possible ",
    "may write files outside",
    "is not valid JSON",
    "must be a JSON object",
    "missing github_handle",
    "(non-comment)",
)
# Stop a sweep while we still have headroom; never ride the limiter down to a 403.
RATE_LIMIT_STOP_REMAINING = 100
# List payloads and freshly opened PRs omit mergeable / use "unknown".
UNCOMPUTED_MERGE_STATES = frozenset({"", "unknown", "checking"})
OUT_OF_DATE_HINTS = (
    "was not up-to-date",
    "was not up to date",
    "not up-to-date",
    "not up to date",
    "required status check is expected",
    "required status checks have not succeeded",
    "base branch was modified",
    "must be up to date",
    "head branch must be up to date",
    "update your branch",
)

# Dangerous Python constructs. Matches both "import subprocess" and "os.system(".
PYTHON_DANGER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("subprocess", re.compile(r"\bsubprocess\b")),
    ("os.system", re.compile(r"\bos\.system\b|\bfrom\s+os\s+import\b[^\n]*\bsystem\b")),
    ("os.popen", re.compile(r"\bos\.popen\b|\bfrom\s+os\s+import\b[^\n]*\bpopen\b")),
    ("eval(", re.compile(r"\beval\s*\(")),
    ("exec(", re.compile(r"\bexec\s*\(")),
    ("compile(", re.compile(r"\bcompile\s*\(")),
    ("ctypes", re.compile(r"\bctypes\b")),
    ("pty", re.compile(r"(?<![\w.])pty\b")),
    ("socket", re.compile(r"(?<![\w.])socket\b")),
    ("shutil.rmtree", re.compile(r"\bshutil\.rmtree\b")),
    ("__import__", re.compile(r"\b__import__\b")),
    ("importlib", re.compile(r"\bimportlib\b")),
]
ABSOLUTE_WRITE_RE = re.compile(
    r"""(?:open|write_text|write_bytes|makedirs|mkdir|mkdtemp|NamedTemporaryFile|chmod|copy|copy2|copytree|move|unlink|remove|rmtree|chdir)\s*\(\s*['"]/(?:tmp|home|etc|var|usr|root|dev|proc|sys|private|Users)/"""
)
PARENT_PATH_RE = re.compile(r"""['"](?:[^'"]*/)?\.\.(?:/[^'"]*)?['"]""")
LEAN_FORBIDDEN: list[tuple[str, re.Pattern[str]]] = [
    ("sorry", re.compile(r"(?<![\w.'])sorry(?![\w'])")),
    ("admit", re.compile(r"(?<![\w.'])admit(?![\w'])")),
    ("axiom", re.compile(r"(?m)^[ \t]*(?:@\[[^\]]*\][ \t]*)?(?:(?:private|protected|noncomputable|unsafe|partial|scoped)[ \t]+)*axiom(?![\w'])")),
    ("native_decide", re.compile(r"(?<![\w.'])native_decide(?![\w'])")),
]


@dataclass(frozen=True)
class Decision:
    eligible: bool
    reason: str

    def __bool__(self) -> bool:
        return self.eligible


@dataclass
class MergeResult:
    number: int
    merged: bool
    reason: str
    sha: str = ""


def is_cacheable_skip_reason(reason: str) -> bool:
    """True when a skip reason depends solely on the PR's immutable (number, head_sha) content."""
    low = (reason or "").lower()
    if any(t in low for t in ("rate-limit", "x-ratelimit", "behind", "in_progress", "queued", "pending", "claim guard", "daily auto-merge limit", "github api", "dry-run")):
        return False
    return any(needle.lower() in low for needle in CACHEABLE_SKIP_SUBSTRINGS)


def load_status_cache(path: str | pathlib.Path | None) -> dict[str, str]:
    if not path:
        return {}
    p = pathlib.Path(path)
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def save_status_cache(path: str | pathlib.Path | None, cache: dict[str, str]) -> None:
    if not path:
        return
    p = pathlib.Path(path)
    trimmed = dict(list(cache.items())[-MAX_CACHE_ENTRIES:])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(trimmed, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def normalize_graphql_pr(node: dict[str, Any]) -> dict[str, Any]:
    """Convert a GraphQL PullRequest node into the REST-compatible dict + prefetched files/checks."""
    mergeable_raw = (node.get("mergeable") or "").upper()
    mergeable: bool | None
    if mergeable_raw == "MERGEABLE":
        mergeable = True
    elif mergeable_raw == "CONFLICTING":
        mergeable = False
    else:
        mergeable = None

    pr: dict[str, Any] = {
        "number": int(node["number"]),
        "title": node.get("title") or "",
        "state": (node.get("state") or "open").lower(),
        "draft": bool(node.get("isDraft")),
        "locked": bool(node.get("locked")),
        "mergeable": mergeable,
        "mergeable_state": (node.get("mergeStateStatus") or "").lower(),
        "base": {"ref": node.get("baseRefName") or ""},
        "head": {"sha": node.get("headRefOid") or "", "ref": node.get("headRefName"),
                 "repo": {"full_name": (node.get("headRepository") or {}).get("nameWithOwner")}},
        "user": {"login": ((node.get("author") or {}).get("login")) or ""},
    }

    files_conn = node.get("files") or {}
    file_nodes = files_conn.get("nodes") or []
    if file_nodes and not ((files_conn.get("pageInfo") or {}).get("hasNextPage")):
        pr["_prefetched_files"] = [
            {
                "filename": f.get("path") or "",
                "status": (f.get("changeType") or "").lower(),
            }
            for f in file_nodes
            if isinstance(f, dict)
        ]

    commits = ((node.get("commits") or {}).get("nodes")) or []
    if commits:
        commit = (commits[-1] or {}).get("commit") or {}
        rollup = commit.get("statusCheckRollup") or {}
        contexts = ((rollup.get("contexts") or {}).get("nodes")) or []
        runs = []
        for idx, ctx in enumerate(contexts, 1):
            if not isinstance(ctx, dict) or ctx.get("__typename") != "CheckRun":
                continue
            runs.append({
                "id": int(ctx.get("databaseId") or idx),
                "name": ctx.get("name") or "",
                "status": (ctx.get("status") or "").lower(),
                "conclusion": (ctx.get("conclusion") or "").lower(),
            })
        if (commit.get("oid") == pr["head"]["sha"]
                and not (rollup.get("contexts") or {}).get("pageInfo", {}).get("hasNextPage")):
            pr["_prefetched_check_runs"] = runs
    return pr


def allowed_submission_path(path: str) -> bool:
    """True iff path is a new file under submissions/{solutions,graveyard}/<ID>/..."""
    if not path or path.startswith("/") or "\\" in path:
        return False
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    if len(parts) < 4:
        return False
    return (
        parts[0] == "submissions"
        and parts[1] in SUBMISSION_KIND
        and PROBLEM_ID_RE.fullmatch(parts[2]) is not None
    )


def evaluate_pr_state(pr: dict[str, Any]) -> Decision:
    """Judge PR metadata. A missing/None `mergeable` field is NOT a skip:

    `GET /repos/{owner}/{repo}/pulls` (the list endpoint) never includes
    `mergeable` or `mergeable_state`. Those exist only on
    `GET /pulls/{number}`. Even that single-PR endpoint may return
    `mergeable: null` / `mergeable_state: unknown` while GitHub computes
    conflicts. In that case the caller should refresh once, then let
    `PUT /pulls/{number}/merge` be the source of truth.
    """
    if pr.get("state") not in (None, "open"):
        # List payloads are open by construction; a missing state is tolerated.
        return Decision(False, "pr is not open")
    if pr.get("draft") or pr.get("isDraft"):
        return Decision(False, "pr is a draft")
    if pr.get("locked"):
        return Decision(False, "pr is locked")
    raw_labels = pr.get("labels") or []
    label_names = {
        (lb.get("name") if isinstance(lb, dict) else str(lb)).strip().lower()
        for lb in raw_labels
        if lb
    }
    if "needs-novelty-review" in label_names:
        return Decision(False, "pr has label 'needs-novelty-review' (requires maintainer or registered reviewer)")
    base = pr.get("base") or {}
    if base and (base.get("ref") or "") not in ("", "main"):
        return Decision(False, f"base branch is {base.get('ref')!r}, not main")
    if pr.get("mergeable") is False:
        return Decision(False, "pr has merge conflicts")
    state = (pr.get("mergeable_state") or "").lower()
    if state in {"dirty", "invalid"}:
        return Decision(False, f"mergeable_state is {state}")
    if state == "behind":
        return Decision(False, "pr is behind main")
    # mergeable True, or None / missing (list payload or still computing).
    return Decision(True, "pr state is mergeable")


def cheap_list_skip(pr: dict[str, Any]) -> str | None:
    """Reject reasons visible on the list endpoint (no extra API call)."""
    if pr.get("draft") or pr.get("isDraft"):
        return "pr is a draft"
    if pr.get("state") not in (None, "open"):
        return "pr is not open"
    if pr.get("locked"):
        return "pr is locked"
    base = pr.get("base") or {}
    if base and (base.get("ref") or "") not in ("", "main"):
        return f"base branch is {base.get('ref')!r}, not main"
    return None


def needs_mergeability_refresh(pr: dict[str, Any]) -> bool:
    """True when mergeable was omitted (list payload) or is still computing."""
    if pr.get("mergeable") is False:
        return False
    state = (pr.get("mergeable_state") or "").lower()
    if state == "behind" or state in {"dirty", "invalid"}:
        return False
    if "mergeable" not in pr or pr.get("mergeable") is None:
        return True
    return state in UNCOMPUTED_MERGE_STATES


def prefilter_validate_check(check_runs: Iterable[dict[str, Any]]) -> Decision:
    """Cheap gate using only head.sha check runs: validate-and-verify must be green.

    Failed / in-progress / cancelled checks also fail this gate so we do not
    spend file/blob requests on red PRs. Lean / chem-bio requirements are
    applied later once the file list is known.
    """
    return evaluate_checks(check_runs, has_lean=False, requires_chembio=False)


def evaluate_files(files: Iterable[dict[str, Any]]) -> Decision:
    rows = list(files)
    if not rows:
        return Decision(False, "pr changes no files")
    for item in rows:
        path = item.get("filename") or item.get("path") or ""
        status = (item.get("status") or item.get("changeType") or "").lower()
        if status in {"moved", "renamed_added"}:
            status = "renamed"
        if status != "added":
            return Decision(False, f"{path or '<unknown>'} is {status or 'not added'} (only new files are auto-merged)")
        if not allowed_submission_path(path):
            return Decision(False, f"{path} is outside submissions/solutions/<ID>/ or submissions/graveyard/<ID>/")
    return Decision(True, "all files are new submission paths")


def has_lean_files(files: Iterable[dict[str, Any]]) -> bool:
    return any(_suffix(item) in LEAN_SUFFIXES for item in files)


def requires_chem_bio_check(files: Iterable[dict[str, Any]]) -> bool:
    for item in files:
        path = item.get("filename") or item.get("path") or ""
        name = path.rsplit("/", 1)[-1].lower()
        if name in CHEM_BIO_NAMES or name.endswith(".repro.json"):
            return True
        if _suffix(item) in CHEM_BIO_SUFFIXES:
            return True
        parts = path.split("/")
        if "artifacts" in parts and path.startswith("submissions/"):
            return True
    return False


def _suffix(item: dict[str, Any]) -> str:
    path = item.get("filename") or item.get("path") or ""
    dot = path.rfind(".")
    return path[dot:].lower() if dot >= 0 else ""


def latest_check_runs(check_runs: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep the newest check run for each name (highest id, then started_at)."""
    latest: dict[str, dict[str, Any]] = {}
    for run in check_runs:
        name = run.get("name") or ""
        if not name:
            continue
        prev = latest.get(name)
        if prev is None:
            latest[name] = run
            continue
        if int(run.get("id") or 0) > int(prev.get("id") or 0):
            latest[name] = run
    return latest


def evaluate_checks(
    check_runs: Iterable[dict[str, Any]],
    *,
    has_lean: bool,
    requires_chembio: bool,
) -> Decision:
    latest = latest_check_runs(check_runs)
    required = {REQUIRED_CHECK, TRIAGE_CHECK, CLEARANCE_CHECK}
    if has_lean:
        required.add(LEAN_CHECK)
    if requires_chembio or CHEM_BIO_CHECK in latest:
        required.add(CHEM_BIO_CHECK)

    for name, run in latest.items():
        status = (run.get("status") or "").lower()
        conclusion = (run.get("conclusion") or "").lower()
        if status in BLOCKING_CHECK_STATUSES or status != "completed":
            return Decision(False, f"check {name!r} is {status or 'incomplete'}")
        if conclusion in BLOCKING_CHECK_CONCLUSIONS or conclusion not in ALLOWED_CHECK_CONCLUSIONS:
            return Decision(False, f"check {name!r} concluded {conclusion or 'unknown'}")

    for name in sorted(required):
        run = latest.get(name)
        if run is None:
            return Decision(False, f"required check {name!r} is missing")
        conclusion = (run.get("conclusion") or "").lower()
        if conclusion != "success":
            return Decision(False, f"required check {name!r} concluded {conclusion or 'unknown'}")
    return Decision(True, "all required checks passed")


def verify_clearance_source(runs: list[dict[str, Any]], sha: str) -> Decision:
    """Recheck REST metadata before merging. A green, same-named external check is insufficient."""
    latest = latest_check_runs(runs)
    suites = set()
    for name in (TRIAGE_CHECK, CLEARANCE_CHECK):
        run = latest.get(name) or {}
        suite = (run.get("check_suite") or {}).get("id")
        if (run.get("head_sha") != sha or not suite or (run.get("app") or {}).get("slug") != "github-actions"
                or run.get("status") != "completed" or run.get("conclusion") != "success"):
            return Decision(False, f"missing trusted {name} clearance for this head")
        suites.add(suite)
    return Decision(len(suites) == 1, "triage and clearance must be from the same Actions suite")


def strip_lean_comments_and_strings(src: str) -> str:
    """Remove Lean comments and string/char literals, keeping newlines."""
    out: list[str] = []
    i, n, depth = 0, len(src), 0
    while i < n:
        two = src[i:i + 2]
        if depth:
            if two == "/-":
                depth += 1
                i += 2
                continue
            if two == "-/":
                depth -= 1
                i += 2
                continue
            out.append("\n" if src[i] == "\n" else " ")
            i += 1
            continue
        if two == "/-":
            depth = 1
            i += 2
            continue
        if two == "--":
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src[i] == '"':
            i += 1
            while i < n and src[i] != '"':
                i += 2 if src[i] == "\\" else 1
            i = i + 1 if i < n else i
            out.append('""')
            continue
        if src[i] == "'" and i + 2 < n and (
            src[i + 2] == "'" or (src[i + 1] == "\\" and i + 3 < n and src[i + 3] == "'")
        ):
            prev = src[i - 1] if i else " "
            if not (prev.isalnum() or prev in "_'."):
                i += 4 if src[i + 1] == "\\" else 3
                out.append("' '")
                continue
        out.append(src[i])
        i += 1
    return "".join(out)


def scan_text_safety(path: str, content: str) -> list[str]:
    """Return human-readable rejection reasons, or an empty list if the file looks safe."""
    reasons: list[str] = []
    lower_path = path.lower()
    suffix = lower_path[lower_path.rfind("."):] if "." in lower_path.rsplit("/", 1)[-1] else ""

    if suffix in SHELL_SUFFIXES:
        reasons.append(f"{path} is a shell/executable script")
    elif SHELL_SHEBANG_RE.search(content[:120] or ""):
        reasons.append(f"{path} starts with a shell shebang")

    for label, rx in SECRET_PATTERNS:
        if rx.search(content):
            reasons.append(f"{path} contains a possible {label}")
            break

    if suffix in PYTHON_SUFFIXES:
        for label, rx in PYTHON_DANGER_PATTERNS:
            if rx.search(content):
                reasons.append(f"{path} uses {label}")
        if ABSOLUTE_WRITE_RE.search(content) or (
            PARENT_PATH_RE.search(content) and re.search(r"\b(open|write_text|write_bytes|makedirs|mkdir|copy|copy2|copytree|move|chdir)\s*\(", content)
        ):
            reasons.append(f"{path} may write files outside its own directory")

    if suffix in LEAN_SUFFIXES:
        code = strip_lean_comments_and_strings(content)
        for label, rx in LEAN_FORBIDDEN:
            if rx.search(code):
                reasons.append(f"{path} contains `{label}` (non-comment)")
    return reasons


def is_submission_json_path(path: str) -> bool:
    """True for submissions/{solutions,graveyard}/<ID>/<file>.json (artifacts/ excluded)."""
    if not allowed_submission_path(path):
        return False
    parts = path.split("/")
    return len(parts) == 4 and parts[3].endswith(".json")


def parse_submission_blobs(
    files_with_content: Iterable[tuple[dict[str, Any], str]],
) -> Decision | list[tuple[str, dict[str, Any]]]:
    """Parse all top-level submission JSON files from loaded blobs."""
    parsed: list[tuple[str, dict[str, Any]]] = []
    for item, content in files_with_content:
        path = item.get("filename") or item.get("path") or ""
        if not is_submission_json_path(path):
            continue
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            return Decision(False, f"{path} is not valid JSON: {exc}")
        if not isinstance(data, dict):
            return Decision(False, f"{path} must be a JSON object")
        parsed.append((path, data))
    return parsed


def evaluate_attribution(
    pr: dict[str, Any],
    submissions: list[tuple[str, dict[str, Any]]],
) -> Decision:
    """Require github_handle == pr.user.login (case-insensitive) for every submission JSON."""
    if not submissions:
        return Decision(True, "no submission JSON files")
    author = ((pr.get("user") or {}).get("login") or "").strip()
    if not author:
        return Decision(False, "PR author login is missing (cannot verify attribution)")
    for path, data in submissions:
        handle = str(data.get("github_handle") or "").strip()
        if not handle:
            return Decision(False, f"{path} is missing github_handle")
        if handle.lower() != author.lower():
            return Decision(
                False,
                f"attribution mismatch in {path}: github_handle '{handle}' != PR author '@{author}'",
            )
    return Decision(True, "attribution matches PR author")


def evaluate_merge_time_claim_guard(
    submissions: list[tuple[str, dict[str, Any]]],
    existing: list[tuple[str, dict[str, Any]]],
) -> Decision:
    """Re-run first-verified-wins claim_guard at merge time against current main + earlier merges."""
    accepted: list[tuple[str, dict[str, Any]]] = []
    for path, data in sorted(submissions, key=lambda pair: pair[0]):
        if "/solutions/" not in f"/{path}":
            continue
        errors, review = claim_guard.check(path, data, existing + accepted)
        if errors:
            return Decision(False, f"merge-time claim guard rejected {path}: {errors[0]}")
        if review:
            return Decision(False, f"merge-time claim guard requires review for {path}")
        accepted.append((path, data))
    return Decision(True, "merge-time claim guard passed")


def evaluate_contribution_types(files_with_content: Iterable[tuple[dict[str, Any], str]]) -> Decision:
    """Hold spec_audit and dead_end submissions (including graveyard/) for maintainer review.

    Only machine-checked contributions may auto-merge; spec audits and dead ends require
    a human reviewer before merge (matching CONTRIBUTING.md).
    """
    for item, content in files_with_content:
        path = item.get("filename") or item.get("path") or ""
        parts = path.split("/")
        if len(parts) >= 2 and parts[0] == "submissions" and parts[1] == "graveyard":
            return Decision(False, f"{path} is a graveyard/dead_end submission (requires maintainer review)")
        if len(parts) == 4 and parts[0] == "submissions" and parts[1] == "solutions" and parts[3].endswith(".json"):
            try:
                data = json.loads(content)
            except json.JSONDecodeError as exc:
                return Decision(False, f"{path} is not valid JSON: {exc}")
            if not isinstance(data, dict):
                return Decision(False, f"{path} must be a JSON object")
            ctype = str(data.get("contribution_type") or "").strip()
            if ctype in NON_AUTOMERGE_CONTRIBUTION_TYPES:
                return Decision(
                    False,
                    f"{path} has contribution_type={ctype!r} (not auto-merged; requires maintainer review)",
                )
            nov = data.get("novelty") if isinstance(data.get("novelty"), dict) else {}
            if str(nov.get("class") or "").strip() == "new_result":
                return Decision(False, f"{path} declares new_result (requires scientific review)")
            if str(nov.get("class") or "").strip() == "record_improvement":
                return Decision(
                    False,
                    f"{path} declares novelty.class='record_improvement' (new_record headline; requires maintainer + external check)",
                )
    return Decision(True, "contribution types eligible for auto-merge")


def evaluate_file_contents(files_with_content: Iterable[tuple[dict[str, Any], str]]) -> Decision:
    rows = list(files_with_content)
    reasons: list[str] = []
    for item, content in rows:
        path = item.get("filename") or item.get("path") or "<unknown>"
        reasons.extend(scan_text_safety(path, content))
    if reasons:
        return Decision(False, "; ".join(reasons))
    return evaluate_contribution_types(rows)


def already_thanked(comments: Iterable[dict[str, Any]]) -> bool:
    for comment in comments:
        body = comment.get("body") or ""
        if MARKER in body:
            return True
        login = ((comment.get("user") or {}).get("login") or "").lower()
        if login in {x.lower() for x in BOT_LOGINS} and "merged" in body.lower() and "thank" in body.lower():
            return True
    return False


def thank_you_body(pr: dict[str, Any]) -> str:
    login = ((pr.get("user") or {}).get("login") or "").strip()
    mention = f"@{login} " if login else ""
    return (
        f"Thanks for the submission, {mention}— merged.\n\n"
        f"Welcome to Unsolved Science.\n"
        f"{MARKER}\n"
    )


def display_title(pr: dict[str, Any]) -> str:
    title = (pr.get("title") or f"#{pr.get('number')}").strip()
    number = pr.get("number")
    if number is not None and not title.endswith(f"(#{number})"):
        title = f"{title} (#{number})"
    return title[:255]


# ---------------------------------------------------------------------------
# GitHub REST client
# ---------------------------------------------------------------------------

def _header_int(headers: Any, name: str) -> int | None:
    """Read an integer HTTP header, case-insensitively. Missing/invalid -> None."""
    if headers is None:
        return None
    raw = None
    getter = getattr(headers, "get", None)
    if callable(getter):
        raw = getter(name) or getter(name.lower()) or getter(name.upper())
    if raw is None and isinstance(headers, dict):
        lowered = {str(key).lower(): value for key, value in headers.items()}
        raw = lowered.get(name.lower())
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def parse_rate_limit_headers(headers: Any) -> tuple[int | None, int | None]:
    """Return (X-RateLimit-Remaining, X-RateLimit-Reset) from response headers."""
    return (
        _header_int(headers, "X-RateLimit-Remaining"),
        _header_int(headers, "X-RateLimit-Reset"),
    )


def rate_limit_budget_exhausted(
    remaining: int | None,
    threshold: int = RATE_LIMIT_STOP_REMAINING,
) -> bool:
    """True when GitHub has told us fewer than `threshold` requests remain.

    None (unknown / not yet observed) is not treated as exhausted, so the
    first request of a run is always allowed.
    """
    return remaining is not None and remaining < threshold


class RateLimitBudgetExhausted(RuntimeError):
    """Raised to stop a sweep cleanly before we hit a 403 rate-limit response."""

    def __init__(self, remaining: int, reset: int | None = None):
        self.remaining = remaining
        self.reset = reset
        message = (
            f"X-RateLimit-Remaining={remaining} is below the stop threshold "
            f"of {RATE_LIMIT_STOP_REMAINING}; stopping cleanly to avoid a 403"
        )
        if reset is not None:
            message += f" (reset at {reset})"
        super().__init__(message)


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str, body: str = ""):
        super().__init__(f"GitHub API {status}: {message}")
        self.status = status
        self.body = body


class GitHubClient:
    def __init__(self, token: str, repo: str, api_root: str = API_ROOT):
        if "/" not in repo:
            raise ValueError(f"repo must be owner/name, got {repo!r}")
        self.token = token
        self.repo = repo
        self.api_root = api_root.rstrip("/")
        self.rate_remaining: int | None = None
        self.rate_reset: int | None = None
        self.min_remaining = RATE_LIMIT_STOP_REMAINING

    def _record_rate_limit(self, resp_or_err: Any) -> None:
        remaining, reset = parse_rate_limit_headers(getattr(resp_or_err, "headers", None))
        if remaining is not None:
            self.rate_remaining = remaining
        if reset is not None:
            self.rate_reset = reset

    def ensure_rate_limit_budget(self) -> None:
        if rate_limit_budget_exhausted(self.rate_remaining, self.min_remaining):
            assert self.rate_remaining is not None
            raise RateLimitBudgetExhausted(self.rate_remaining, self.rate_reset)

    @staticmethod
    def _is_rate_limit_response(status: int, payload: str) -> bool:
        if status == 429:
            return True
        if status != 403:
            return False
        text = payload.lower()
        return "rate limit" in text or "secondary rate" in text

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Any:
        url = path if path.startswith("http") else f"{self.api_root}{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "unsolved-science-auto-merge",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        last_error: Exception | None = None
        for attempt in range(4):
            self.ensure_rate_limit_budget()
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    self._record_rate_limit(resp)
                    raw = resp.read()
                    if not raw:
                        return None
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as exc:
                payload = exc.read().decode("utf-8", errors="replace")
                self._record_rate_limit(exc)
                if self._is_rate_limit_response(exc.code, payload):
                    remaining = self.rate_remaining if self.rate_remaining is not None else 0
                    raise RateLimitBudgetExhausted(remaining, self.rate_reset) from exc
                if exc.code in {502, 503, 504}:
                    last_error = GitHubError(exc.code, exc.reason, payload)
                    time.sleep(RETRY_SLEEP_SECONDS * (attempt + 1))
                    req = urllib.request.Request(url, data=data, headers=headers, method=method)
                    continue
                raise GitHubError(exc.code, exc.reason, payload) from exc
            except urllib.error.URLError as exc:
                last_error = exc
                time.sleep(RETRY_SLEEP_SECONDS * (attempt + 1))
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
        raise GitHubError(0, f"request failed after retries: {last_error}")

    def _paginate(self, path: str, key: str | None = None) -> list[Any]:
        items: list[Any] = []
        url = f"{self.api_root}{path}"
        sep = "&" if "?" in path else "?"
        if "per_page=" not in path:
            url = f"{url}{sep}per_page=100"
        while url:
            parsed = urllib.parse.urlparse(url)
            req = urllib.request.Request(
                url,
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {self.token}",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "unsolved-science-auto-merge",
                },
                method="GET",
            )
            self.ensure_rate_limit_budget()
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    self._record_rate_limit(resp)
                    raw = json.loads(resp.read().decode("utf-8"))
                    if key:
                        chunk = raw.get(key) or []
                    elif isinstance(raw, list):
                        chunk = raw
                    else:
                        chunk = [raw]
                    items.extend(chunk)
                    link = resp.headers.get("Link") or resp.headers.get("link") or ""
                    url = _next_link(link)
            except urllib.error.HTTPError as exc:
                payload = exc.read().decode("utf-8", errors="replace")
                self._record_rate_limit(exc)
                if self._is_rate_limit_response(exc.code, payload):
                    remaining = self.rate_remaining if self.rate_remaining is not None else 0
                    raise RateLimitBudgetExhausted(remaining, self.rate_reset) from exc
                raise GitHubError(exc.code, exc.reason, payload) from exc
        return items

    def get_pr(self, number: int) -> dict[str, Any]:
        return self._request("GET", f"/repos/{self.repo}/pulls/{number}")

    def list_open_prs(self) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{self.repo}/pulls?state=open&sort=updated&direction=desc")

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        """Execute a GitHub GraphQL query (separate 5,000 pts/hr budget from REST)."""
        url = f"{self.api_root}/graphql"
        data = json.dumps({"query": query, "variables": variables}).encode("utf-8")
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "User-Agent": "unsolved-science-auto-merge",
        }
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            payload = exc.read().decode("utf-8", errors="replace")
            if self._is_rate_limit_response(exc.code, payload):
                raise RateLimitBudgetExhausted(0, None) from exc
            raise GitHubError(exc.code, exc.reason, payload) from exc
        except urllib.error.URLError as exc:
            raise GitHubError(0, f"graphql request failed: {exc}") from exc
        if raw.get("errors"):
            raise GitHubError(200, f"graphql errors: {raw['errors'][:2]}")
        return raw.get("data") or {}

    def list_open_prs_graphql(self, *, max_prs: int = DEFAULT_MAX_INSPECT_PER_RUN) -> list[dict[str, Any]]:
        """Fetch up to `max_prs` open PRs with metadata, files, and check runs in 1 GraphQL call per 50 PRs."""
        owner, name = self.repo.split("/", 1)
        prs: list[dict[str, Any]] = []
        cursor: str | None = None
        while len(prs) < max_prs:
            batch = min(GRAPHQL_PAGE_SIZE, max_prs - len(prs))
            data = self.graphql(
                OPEN_PRS_GRAPHQL_QUERY,
                {"owner": owner, "name": name, "first": batch, "after": cursor},
            )
            conn = ((data.get("repository") or {}).get("pullRequests")) or {}
            nodes = conn.get("nodes") or []
            for node in nodes:
                if isinstance(node, dict):
                    prs.append(normalize_graphql_pr(node))
            page_info = conn.get("pageInfo") or {}
            if not page_info.get("hasNextPage") or not page_info.get("endCursor") or not nodes:
                break
            cursor = str(page_info["endCursor"])
        return prs

    def prs_for_sha(self, sha: str) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            f"/repos/{self.repo}/commits/{sha}/pulls",
            extra_headers={"Accept": "application/vnd.github.groot-preview+json"},
        ) or []

    def open_prs_for_head(self, head: str) -> list[dict[str, Any]]:
        """Open PRs whose head is `owner:branch` (works for fork PRs)."""
        query = urllib.parse.quote(head, safe=":")
        return self._request("GET", f"/repos/{self.repo}/pulls?state=open&head={query}") or []

    def list_files(self, number: int) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{self.repo}/pulls/{number}/files")

    def list_check_runs(self, sha: str) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{self.repo}/commits/{sha}/check-runs", key="check_runs")

    def list_issue_comments(self, number: int) -> list[dict[str, Any]]:
        return self._paginate(f"/repos/{self.repo}/issues/{number}/comments")

    def list_problem_submissions(self, problem_id: str) -> list[tuple[str, dict[str, Any]]]:
        """Load merged submission JSONs on main for one problem_id via Contents + Blobs API."""
        dir_path = f"submissions/solutions/{problem_id}"
        try:
            entries = self._request("GET", f"/repos/{self.repo}/contents/{dir_path}?ref=main")
        except GitHubError as exc:
            if exc.status == 404:
                return []
            raise
        # The Contents API caps a directory at 1,000 entries.
        if not isinstance(entries, list) or len(entries) >= 1000:
            raise GitHubError(200, "incomplete main claim directory")
        out: list[tuple[str, dict[str, Any]]] = []
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("name"):
                raise GitHubError(200, "malformed main claim directory entry")
            if entry.get("type") != "file":
                continue
            name = str(entry.get("name") or "")
            if not name.endswith(".json"):
                continue
            sha = str(entry.get("sha") or "")
            rel_path = str(entry.get("path") or f"{dir_path}/{name}")
            if not sha:
                raise GitHubError(200, "missing main claim blob ID")
            try:
                data = json.loads(self.get_blob(sha))
            except json.JSONDecodeError as exc:
                raise GitHubError(200, "unreadable main claim") from exc
            if not isinstance(data, dict) or data.get("problem_id") != problem_id:
                raise GitHubError(200, "malformed main claim")
            out.append((rel_path, data))
        return out

    def count_automation_merges_since(self, since_iso: str, stop_at: int) -> int:
        """Count bot merges to main by merge time, never by the age of the PR.

        All triggers run in one non-cancelling concurrency group. Read the
        repository directly, not Search or a runner cache. A missing actor
        consumes a slot. Stop on incomplete or inconsistent pagination.
        """
        owner, name = self.repo.split("/", 1)
        query = """
        query($owner:String!, $name:String!, $after:String) {
          repository(owner:$owner, name:$name) {
            pullRequests(states:[MERGED], baseRefName:"main", first:100, after:$after,
                         orderBy:{field:UPDATED_AT,direction:DESC}) {
              nodes { number mergedAt updatedAt mergedBy { __typename login } }
              pageInfo { hasNextPage endCursor }
            }
          }
        }
        """
        start = dt.datetime.fromisoformat(since_iso)
        seen: set[int] = set()
        cursors: set[str] = set()
        cursor = None
        previous = None
        count = 0
        try:
            while True:
                data = self.graphql(query, {"owner": owner, "name": name, "after": cursor})
                conn = data["repository"]["pullRequests"]
                nodes, page = conn["nodes"], conn["pageInfo"]
                if not isinstance(nodes, list) or type(page["hasNextPage"]) is not bool:
                    raise ValueError
                for node in nodes:
                    number = node["number"]
                    at = dt.datetime.fromisoformat(node["mergedAt"])
                    updated = dt.datetime.fromisoformat(node["updatedAt"])
                    if (type(number) is not int or number in seen or updated < at
                            or (previous is not None and updated > previous)):
                        raise ValueError
                    seen.add(number)
                    previous = updated
                    if updated < start:
                        return count
                    actor = node["mergedBy"]
                    if at >= start and (actor is None or actor["__typename"] != "User"
                                        or actor["login"].lower() in BOT_LOGINS):
                        count += 1
                        if count >= stop_at:
                            return count
                if not page["hasNextPage"]:
                    return count
                cursor = page["endCursor"]
                if not nodes or not cursor or cursor in cursors:
                    raise ValueError
                cursors.add(cursor)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise GitHubError(200, "incomplete daily merge count") from exc

    def count_author_merges_since(self, author_login: str, since_iso: str) -> int:
        """Count PRs by `author_login` merged on or after `since_iso` (ISO-8601 UTC)."""
        q = urllib.parse.quote(
            f"repo:{self.repo} is:pr is:merged author:{author_login} merged:>={since_iso}",
            safe="",
        )
        data = self._request("GET", f"/search/issues?q={q}&per_page=1") or {}
        count = data.get("total_count")
        if data.get("incomplete_results") or type(count) is not int or count < 0:
            raise GitHubError(200, "incomplete author limit search")
        return count

    def get_blob(self, blob_sha: str) -> str:
        data = self._request("GET", f"/repos/{self.repo}/git/blobs/{blob_sha}")
        if not data:
            return ""
        size = int(data.get("size") or 0)
        if size > MAX_BLOB_BYTES:
            raise GitHubError(0, f"blob {blob_sha} is {size} bytes (limit {MAX_BLOB_BYTES})")
        encoding = data.get("encoding")
        content = data.get("content") or ""
        if encoding == "base64":
            raw = base64.b64decode("".join(content.split()))
        else:
            raw = str(content).encode("utf-8")
        return raw.decode("utf-8", errors="replace")

    def post_comment(self, number: int, body: str) -> None:
        self._request("POST", f"/repos/{self.repo}/issues/{number}/comments", body={"body": body})

    def rebase_merge(self, number: int, *, sha: str) -> dict[str, Any]:
        return self._request(
            "PUT",
            f"/repos/{self.repo}/pulls/{number}/merge",
            body={"merge_method": "rebase", "sha": sha},
        )

    def update_branch(self, number: int, sha: str) -> None:
        try:
            self._request(
                "PUT",
                f"/repos/{self.repo}/pulls/{number}/update-branch",
                body={"expected_head_sha": sha},
            )
        except GitHubError as exc:
            # 422 = cannot update (fork without maintainer edits, or already up to date)
            if exc.status in {405, 422}:
                return
            raise


def _next_link(link_header: str) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        if 'rel="next"' in part:
            start = part.find("<")
            end = part.find(">")
            if start >= 0 and end > start:
                return part[start + 1:end]
    return None


def load_file_contents(client: GitHubClient, files: list[dict[str, Any]]) -> Decision | list[tuple[dict[str, Any], str]]:
    loaded: list[tuple[dict[str, Any], str]] = []
    for item in files:
        path = item.get("filename") or item.get("path") or ""
        suffix = path[path.rfind("."):].lower() if "." in path.rsplit("/", 1)[-1] else ""
        name = path.rsplit("/", 1)[-1].lower()
        should_scan = (
            suffix in TEXT_SCAN_SUFFIXES
            or suffix in SHELL_SUFFIXES
            or suffix in PYTHON_SUFFIXES
            or suffix in LEAN_SUFFIXES
            or name.endswith(".repro.json")
        )
        # Always peek at small blobs' first bytes for shebangs/secrets when the
        # file looks textual; skip clearly huge or extension-less binaries later.
        if not should_scan and suffix:
            # Still scan other text-ish files for secret patterns via blob if small.
            should_scan = suffix not in {
                ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".zip", ".gz",
                ".tgz", ".bz2", ".xz", ".7z", ".whl", ".pyc", ".so", ".dylib",
                ".o", ".a", ".wasm",
            }
        if not should_scan:
            continue
        blob_sha = item.get("sha")
        if not blob_sha:
            return Decision(False, f"{path} is missing a blob sha")
        try:
            content = client.get_blob(str(blob_sha))
        except GitHubError as exc:
            return Decision(False, f"could not read {path}: {exc}")
        loaded.append((item, content))
    return loaded


def evaluate_eligibility(
    pr: dict[str, Any],
    files: list[dict[str, Any]],
    check_runs: list[dict[str, Any]],
    file_contents: Iterable[tuple[dict[str, Any], str]] | None = None,
) -> Decision:
    state = evaluate_pr_state(pr)
    if not state:
        return state
    paths = evaluate_files(files)
    if not paths:
        return paths
    checks = evaluate_checks(
        check_runs,
        has_lean=has_lean_files(files),
        requires_chembio=requires_chem_bio_check(files),
    )
    if not checks:
        return checks
    if file_contents is not None:
        loaded = list(file_contents)
        safety = evaluate_file_contents(loaded)
        if not safety:
            return safety
        parsed = parse_submission_blobs(loaded)
        if isinstance(parsed, Decision):
            return parsed
        attr = evaluate_attribution(pr, parsed)
        if not attr:
            return attr
    return Decision(True, "eligible")


def refresh_mergeability(client: GitHubClient, pr: dict[str, Any], *, wait_seconds: float = MERGEABILITY_RETRY_SECONDS) -> dict[str, Any]:
    """Fetch GET /pulls/{number} when the list payload omitted mergeable.

    If the single-PR endpoint still returns mergeable=None, wait briefly and
    retry once. A still-unknown result is returned as-is so the caller can
    let PUT /merge decide (it returns 405/409 on a real conflict).
    """
    if not needs_mergeability_refresh(pr):
        return pr
    number = int(pr["number"])
    detailed = client.get_pr(number)
    if not needs_mergeability_refresh(detailed):
        return detailed
    if wait_seconds > 0:
        time.sleep(wait_seconds)
        detailed = client.get_pr(number)
    return detailed


def merge_blocked_reason(exc: GitHubError) -> str | None:
    body = (exc.body or "").lower() + " " + str(exc).lower()
    if exc.status == 405 and ("review" in body or "approving" in body):
        return (
            "blocked by required reviews: GITHUB_TOKEN cannot satisfy a required "
            "approval on main"
        )
    if exc.status in {405, 409} and any(hint in body for hint in OUT_OF_DATE_HINTS):
        return (
            "blocked because the branch is out of date with main (required status "
            "checks have strict: true). Flip strict to false for submissions-only "
            "PRs, or this script would have to update-branch + re-run CI on every PR."
        )
    return None


def process_pr(
    client: GitHubClient,
    pr: dict[str, Any],
    *,
    dry_run: bool,
    check_runs: list[dict[str, Any]] | None = None,
    update_behind: bool = False,
    accepted_in_run: list[tuple[str, dict[str, Any]]] | None = None,
    author_merges_today: dict[str, int] | None = None,
    max_per_author_day: int | None = None,
    today_utc_iso: str | None = None,
    budget: MergeBudget | None = None,
    problem_cache: dict[str, list[tuple[str, dict[str, Any]]]] | None = None,
    status_cache: dict[str, str] | None = None,
) -> MergeResult:
    number = int(pr["number"])
    sha = ((pr.get("head") or {}).get("sha")) or ""
    cache_key = f"{number}:{sha}" if sha else ""

    def _skip(reason: str) -> MergeResult:
        if status_cache is not None and cache_key and is_cacheable_skip_reason(reason):
            status_cache[cache_key] = reason
        return MergeResult(number, False, reason, sha)

    if status_cache is not None and cache_key and cache_key in status_cache:
        return MergeResult(number, False, f"cached skip: {status_cache[cache_key]}", sha)

    # Do not require mergeable here: list payloads omit it. Conflicts / behind
    # are re-checked after a targeted GET /pulls/{number} later, just before merge.
    cheap = cheap_list_skip(pr)
    if cheap:
        return _skip(cheap)
    state = evaluate_pr_state(pr)
    if not state and state.reason == "pr is behind main":
        if update_behind and sha and not dry_run:
            print(f"PR #{number}: behind main — requesting branch update", flush=True)
            client.update_branch(number, sha)
            return MergeResult(number, False, "pr is behind main (update requested)", sha)
        return _skip(state.reason)
    if not state:
        return _skip(state.reason)

    if not sha:
        return MergeResult(number, False, "missing head sha", sha)

    if check_runs is None:
        prefetched_runs = pr.get("_prefetched_check_runs")
        check_runs = prefetched_runs if isinstance(prefetched_runs, list) else client.list_check_runs(sha)
    pre = prefilter_validate_check(check_runs)
    if not pre:
        return _skip(pre.reason)

    # Zero-REST precheck using GraphQL-prefetched files (paths, graveyard/dead_end, lean/chembio checks).
    prefetched_files = pr.get("_prefetched_files")
    if isinstance(prefetched_files, list):
        pre_paths = evaluate_files(prefetched_files)
        if not pre_paths:
            return _skip(pre_paths.reason)
        for item in prefetched_files:
            p = item.get("filename") or item.get("path") or ""
            parts = p.split("/")
            if len(parts) >= 2 and parts[0] == "submissions" and parts[1] == "graveyard":
                return _skip(f"{p} is a graveyard/dead_end submission (requires maintainer review)")
        pre_checks = evaluate_checks(
            check_runs,
            has_lean=has_lean_files(prefetched_files),
            requires_chembio=requires_chem_bio_check(prefetched_files),
        )
        if not pre_checks:
            return _skip(pre_checks.reason)

    files = client.list_files(number)
    paths = evaluate_files(files)
    if not paths:
        return _skip(paths.reason)

    checks = evaluate_checks(
        check_runs,
        has_lean=has_lean_files(files),
        requires_chembio=requires_chem_bio_check(files),
    )
    if not checks:
        return _skip(checks.reason)

    # GraphQL is only a negative filter. Fetch provenance once per
    # potential merge and never trust an external or cross-suite check.
    if pr.get("_prefetched_check_runs") is check_runs:
        check_runs = client.list_check_runs(sha)
        current = evaluate_checks(check_runs, has_lean=has_lean_files(files),
                                  requires_chembio=requires_chem_bio_check(files))
        if not current:
            return _skip(current.reason)
    trusted = verify_clearance_source(check_runs, sha)
    if not trusted:
        return _skip(trusted.reason)

    contents = load_file_contents(client, files)
    if isinstance(contents, Decision):
        return _skip(contents.reason)
    safety = evaluate_file_contents(contents)
    if not safety:
        return _skip(safety.reason)

    submissions = parse_submission_blobs(contents)
    if isinstance(submissions, Decision):
        return _skip(submissions.reason)
    if not submissions:
        return _skip("no submission descriptor; requires maintainer review")
    attr = evaluate_attribution(pr, submissions)
    head = pr.get("head") or {}
    if (head.get("ref") or "").startswith("ssh-intake/"):
        if not (all(intake_provenance.signed_path(path, str(data.get("github_handle") or ""))
                    for path, data in submissions)
                and intake_provenance.verified(client.repo, head, lambda path: client._request("GET", path))):
            return MergeResult(number, False, "unconfirmed SSH intake receipt", sha)
        attr = Decision(True, "verified SSH batch signers")
    if not attr:
        return _skip(attr.reason)

    author_login = ((pr.get("user") or {}).get("login") or "").strip()
    if max_per_author_day is not None and max_per_author_day > 0 and author_login:
        author_key = author_login.lower()
        cache = author_merges_today if author_merges_today is not None else {}
        if author_key not in cache:
            since = today_utc_iso or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT00:00:00Z")
            cache[author_key] = client.count_author_merges_since(author_login, since)
        if cache[author_key] >= max_per_author_day:
            return MergeResult(
                number,
                False,
                f"author @{author_login} reached daily auto-merge limit ({cache[author_key]}/{max_per_author_day})",
                sha,
            )

    sol_pids = sorted({
        str(data.get("problem_id") or "")
        for path, data in submissions
        if "/solutions/" in f"/{path}" and data.get("problem_id")
    })
    if sol_pids:
        existing_main: list[tuple[str, dict[str, Any]]] = []
        pcache = problem_cache if problem_cache is not None else {}
        for pid in sol_pids:
            if pid not in pcache:
                pcache[pid] = client.list_problem_submissions(pid)
            existing_main.extend(pcache[pid])
        cg_decision = evaluate_merge_time_claim_guard(
            submissions,
            existing_main + list(accepted_in_run or []),
        )
        if not cg_decision:
            return MergeResult(number, False, cg_decision.reason, sha)

    # Re-read review labels and the exact head after inspecting files and claims.
    pr = refresh_mergeability(client, client.get_pr(number))
    if (pr.get("head") or {}).get("sha") != sha:
        return MergeResult(number, False, "head changed after inspection; recheck required", sha)
    state = evaluate_pr_state(pr)
    if not state and state.reason == "pr is behind main":
        if update_behind and sha and not dry_run:
            print(f"PR #{number}: behind main — requesting branch update", flush=True)
            client.update_branch(number, sha)
            return MergeResult(number, False, "pr is behind main (update requested)", sha)
        return MergeResult(number, False, state.reason, sha)
    if not state:
        return MergeResult(number, False, state.reason, sha)

    # Reserve before writing. Lost responses still consume this run's slot.
    # Retries of this same SHA share one reservation.
    budget = budget or MergeBudget(RunLimits())
    reason = budget.reserve(client)
    if reason:
        return MergeResult(number, False, reason, sha)
    title = display_title(pr)
    if dry_run:
        return MergeResult(number, False, f"dry-run: would rebase-merge {title!r}", sha)

    last_error = "merge failed"
    current_sha = sha
    for attempt in range(1, TRANSIENT_MERGE_RETRIES + 1):
        try:
            if not callable(getattr(client, "rebase_merge", None)):
                return MergeResult(number, False, "rebase unavailable; maintainer review required", sha)
            if utc_day() != budget.day:
                return MergeResult(number, False, "UTC rollover, retry in next run", sha)
            result = client.rebase_merge(number, sha=current_sha)
            if result and result.get("merged"):
                if accepted_in_run is not None:
                    accepted_in_run.extend(submissions)
                if problem_cache is not None:
                    for path, data in submissions:
                        pid = str(data.get("problem_id") or "")
                        if pid and pid in problem_cache and "/solutions/" in f"/{path}":
                            problem_cache[pid].append((path, data))
                if author_merges_today is not None and author_login:
                    akey = author_login.lower()
                    author_merges_today[akey] = author_merges_today.get(akey, 0) + 1
                if not already_thanked(client.list_issue_comments(number)):
                    try:
                        client.post_comment(number, thank_you_body(pr))
                    except GitHubError as exc:
                        print(f"PR #{number}: merged but thank-you comment failed: {exc}", flush=True)
                return MergeResult(number, True, "merged", current_sha)
            last_error = f"merge returned merged=false: {result}"
        except GitHubError as exc:
            last_error = str(exc)
            blocked = merge_blocked_reason(exc)
            if blocked:
                return MergeResult(number, False, blocked, current_sha)
            body = (exc.body or "").lower()
            # Only retry genuine transient SHA / "base moved mid-request" races.
            transient = exc.status == 409 or "base branch was modified" in body
            if not transient or attempt == TRANSIENT_MERGE_RETRIES:
                return MergeResult(number, False, last_error, current_sha)
            time.sleep(RETRY_SLEEP_SECONDS * attempt)
            pr = client.get_pr(number)
            if (pr.get("head") or {}).get("sha") != current_sha:
                return MergeResult(number, False, "head changed during retry; recheck required", current_sha)
            state = evaluate_pr_state(pr)
            if not state:
                if state.reason == "pr is behind main" and update_behind:
                    client.update_branch(number, current_sha)
                    return MergeResult(number, False, "pr is behind main (update requested)", current_sha)
                return MergeResult(number, False, state.reason, current_sha)
    return MergeResult(number, False, last_error, current_sha)


def select_prs(
    client: GitHubClient,
    *,
    sha: str | None,
    numbers: list[int],
    head: str | None = None,
    targeted_only: bool = False,
    max_inspect: int = DEFAULT_MAX_INSPECT_PER_RUN,
) -> tuple[list[dict[str, Any]], bool]:
    """Return (prs, targeted).

    targeted=True for --pr / --sha / --targeted-only (workflow_run): inspect only those PRs.
    commits/{sha}/pulls returns [] for fork PRs, so when `head`
    (`owner:branch` from the workflow_run payload) is given, look the PR up
    by head as well, keeping only PRs whose head is still `sha`.
    If a head SHA has no open PR (or --targeted-only is set without --sha/--pr),
    return an empty list — NEVER fall back to a full sweep.
    Full sweeps use batched GraphQL pagination (50 PRs/page with files + checks)
    when available, falling back to REST list_open_prs() otherwise.
    """
    if numbers:
        return [client.get_pr(n) for n in numbers], True
    if sha:
        found = [pr for pr in client.prs_for_sha(sha) if pr.get("state") in (None, "open")]
        if not found and head:
            found = [
                pr
                for pr in client.open_prs_for_head(head)
                if pr.get("state") in (None, "open") and (pr.get("head") or {}).get("sha") == sha
            ]
        if found:
            # commits/{sha}/pulls may omit mergeable; process_pr refreshes later.
            return found, True
        print(f"No open PR found for sha {sha}; not falling back to a full sweep", flush=True)
        return [], True
    if targeted_only:
        print("--targeted-only set without --sha or --pr; skipping sweep", flush=True)
        return [], True
    if hasattr(client, "list_open_prs_graphql"):
        try:
            return client.list_open_prs_graphql(max_prs=max_inspect), False
        except GitHubError as exc:
            print(f"GraphQL sweep unavailable ({exc}); falling back to REST list_open_prs", flush=True)
    return client.list_open_prs(), False


@dataclass
class RunLimits:
    max_merges: int = DEFAULT_MAX_MERGES_PER_RUN
    max_per_day: int = DEFAULT_MAX_MERGES_PER_DAY
    max_inspect: int = DEFAULT_MAX_INSPECT_PER_RUN
    max_per_author_day: int = DEFAULT_MAX_MERGES_PER_AUTHOR_DAY


def utc_day() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT00:00:00Z")


@dataclass
class MergeBudget:
    limits: RunLimits
    used_today: int | None = None
    reserved: int = 0

    def __post_init__(self) -> None:
        self.day = utc_day()

    @property
    def full(self) -> bool:
        return (self.reserved >= self.limits.max_merges or
                (self.used_today or 0) + self.reserved >= self.limits.max_per_day)

    def reserve(self, client: GitHubClient) -> str | None:
        if utc_day() != self.day:
            return "UTC rollover, retry in next run"
        if self.used_today is None:
            try:
                count = client.count_automation_merges_since(self.day, self.limits.max_per_day)
                if type(count) is not int or count < 0:
                    raise ValueError
            except (GitHubError, ValueError, OSError):
                self.used_today = self.limits.max_per_day
                return "daily auto-merge count unavailable, refusing writes"
            self.used_today = count
            print(f"UTC day {self.day} automated merges={count} cap={self.limits.max_per_day}", flush=True)
        if self.full:
            return "daily or per-run auto-merge limit reached"
        self.reserved += 1
        return None


def env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def process_queue(
    client: GitHubClient,
    prs: list[dict[str, Any]],
    *,
    dry_run: bool,
    limits: RunLimits | None,
    update_behind: bool,
    status_cache: dict[str, str] | None = None,
) -> list[MergeResult]:
    """Walk PRs, prefiltering on status cache + prefetched GraphQL checks before any REST calls.

    `limits` caps how many PRs we inspect (check-run lookup) and how many we
    merge, so a 1,000+ backlog cannot exhaust the GITHUB_TOKEN rate limit.
    Targeted workflow_run jobs and scheduled sweeps share the same limits.
    """
    results: list[MergeResult] = []
    inspected = 0
    accepted_in_run: list[tuple[str, dict[str, Any]]] = []
    author_merges_today: dict[str, int] = {}
    problem_cache: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    limits = limits or RunLimits()
    budget = MergeBudget(limits)
    max_per_author_day = limits.max_per_author_day
    today_utc_iso = budget.day
    for pr in prs:
        if budget.full:
            leftover = len(prs) - prs.index(pr)
            print(
                f"stopped at merge budget (reserved={budget.reserved}, run={limits.max_merges}, day={limits.max_per_day}); "
                f"{leftover} PR(s) left for the next sweep",
                flush=True,
            )
            break
        if inspected >= limits.max_inspect:
            leftover = len(prs) - prs.index(pr)
            print(
                f"reached max-inspect={limits.max_inspect}; "
                f"{leftover} PR(s) left for the next sweep",
                flush=True,
            )
            break

        number = int(pr.get("number") or 0)
        sha = ((pr.get("head") or {}).get("sha")) or ""
        cheap = cheap_list_skip(pr)
        if cheap:
            results.append(MergeResult(number, False, cheap, sha))
            continue

        cache_key = f"{number}:{sha}" if sha else ""
        if status_cache is not None and cache_key and cache_key in status_cache:
            results.append(MergeResult(number, False, f"cached skip: {status_cache[cache_key]}", sha))
            continue

        inspected += 1
        try:
            prefetched_runs = pr.get("_prefetched_check_runs")
            if isinstance(prefetched_runs, list):
                check_runs = prefetched_runs
            else:
                check_runs = client.list_check_runs(sha) if sha else []
            pre = prefilter_validate_check(check_runs) if sha else Decision(False, "missing head sha")
            if not pre:
                results.append(MergeResult(number, False, pre.reason, sha))
                continue
            result = process_pr(
                client,
                pr,
                dry_run=dry_run,
                check_runs=check_runs,
                update_behind=update_behind,
                accepted_in_run=accepted_in_run,
                author_merges_today=author_merges_today,
                max_per_author_day=max_per_author_day,
                today_utc_iso=today_utc_iso,
                budget=budget,
                problem_cache=problem_cache,
                status_cache=status_cache,
            )
        except RateLimitBudgetExhausted as exc:
            print(f"rate-limit guard: {exc}; pausing sweep so we never hit a 403", flush=True)
            results.append(MergeResult(number, False, str(exc), sha))
            break
        except GitHubError as exc:
            result = MergeResult(number, False, str(exc), sha)
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebase-merge eligible submissions/ PRs.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="owner/name")
    parser.add_argument("--sha", default=os.environ.get("WORKFLOW_HEAD_SHA") or "", help="only PRs whose head is this commit")
    parser.add_argument(
        "--head",
        default=os.environ.get("WORKFLOW_HEAD_REF") or "",
        help="owner:branch of the --sha PR (finds fork PRs that commits/{sha}/pulls misses)",
    )
    parser.add_argument("--pr", action="append", type=int, default=[], help="specific PR number (repeatable)")
    parser.add_argument("--targeted-only", action="store_true", help="never run a full sweep; only inspect --sha / --pr")
    parser.add_argument("--status-cache", default=os.environ.get("AUTOMERGE_STATUS_CACHE") or "",
                        help="JSON file caching permanent skip decisions keyed by pr_number:head_sha")
    parser.add_argument("--max-per-day", type=int, default=None,
                        help="Global UTC cap on automated PR merges to main")
    parser.add_argument("--dry-run", action="store_true", help="evaluate only; do not merge or comment")
    parser.add_argument("--token", default="", help="override token (default: GITHUB_TOKEN env)")
    parser.add_argument(
        "--max-merges",
        type=int,
        default=None,
        help=f"max rebase-merges per run (default {DEFAULT_MAX_MERGES_PER_RUN}, or MAX_MERGES_PER_RUN)",
    )
    parser.add_argument(
        "--max-inspect",
        type=int,
        default=None,
        help=f"max PR inspections per sweep (default {DEFAULT_MAX_INSPECT_PER_RUN}, or MAX_INSPECT_PER_RUN)",
    )
    parser.add_argument(
        "--max-per-author-day",
        type=int,
        default=None,
        help=f"max auto-merges per PR author per UTC day (default {DEFAULT_MAX_MERGES_PER_AUTHOR_DAY}, or MAX_MERGES_PER_AUTHOR_DAY)",
    )
    args = parser.parse_args(argv)
    args.dry_run = args.dry_run or os.environ.get("AUTO_MERGE_DRY_RUN", "").strip().lower() not in ("", "false", "0")
    try:
        run_cap = args.max_merges if args.max_merges is not None else int(os.getenv("MAX_MERGES_PER_RUN", DEFAULT_MAX_MERGES_PER_RUN))
        day_cap = args.max_per_day if args.max_per_day is not None else int(os.getenv("MAX_MERGES_PER_DAY", DEFAULT_MAX_MERGES_PER_DAY))
        if min(run_cap, day_cap) < 0:
            raise ValueError
    except ValueError:
        parser.error("merge caps must be non-negative integers")
    if not run_cap or not day_cap:
        print("auto-merge paused by zero cap", flush=True)
        return 0

    token = args.token or os.environ.get("GITHUB_TOKEN") or os.environ.get("AUTO_MERGE_TOKEN") or ""
    if not token:
        print("error: GITHUB_TOKEN is not set", file=sys.stderr)
        return 2

    max_inspect = args.max_inspect or env_int("MAX_INSPECT_PER_RUN", DEFAULT_MAX_INSPECT_PER_RUN)
    status_cache = load_status_cache(args.status_cache)
    client = GitHubClient(token, args.repo)
    try:
        prs, targeted = select_prs(
            client,
            sha=args.sha or None,
            numbers=args.pr,
            head=args.head or None,
            targeted_only=args.targeted_only,
            max_inspect=max_inspect,
        )
    except RateLimitBudgetExhausted as exc:
        print(f"rate-limit guard: {exc}", flush=True)
        print("done: merged=0 skipped=0", flush=True)
        return 0
    except GitHubError as exc:
        print(f"error listing PRs: {exc}", file=sys.stderr)
        return 1

    limits = RunLimits(
        max_merges=run_cap,
        max_per_day=day_cap,
        max_inspect=max_inspect,
        max_per_author_day=args.max_per_author_day or env_int("MAX_MERGES_PER_AUTHOR_DAY", DEFAULT_MAX_MERGES_PER_AUTHOR_DAY),
    )
    print(f"targeted={targeted} simulation={args.dry_run} run={run_cap} day={day_cap} "
          f"max-inspect={max_inspect} cached-skips={len(status_cache)}", flush=True)

    results = process_queue(
        client,
        prs,
        dry_run=args.dry_run,
        limits=limits,
        update_behind=targeted and not args.dry_run,
        status_cache=status_cache,
    )
    if not args.dry_run:
        save_status_cache(args.status_cache, status_cache)
    merged = sum(1 for r in results if r.merged)
    skipped = sum(1 for r in results if not r.merged)
    for result in results:
        if result.merged:
            print(f"PR #{result.number}: MERGED {result.sha[:12]}".strip(), flush=True)
        else:
            print(f"PR #{result.number}: skip — {result.reason}", flush=True)
    print(f"done: merged={merged} skipped={skipped}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
