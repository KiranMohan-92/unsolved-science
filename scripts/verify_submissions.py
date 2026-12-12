#!/usr/bin/env python3
"""Verify contributor submissions exactly like CI does.

Modes
  python scripts/verify_submissions.py                 every file under submissions/ (push / local)
  python scripts/verify_submissions.py --base origin/main
                                                       only files added or modified vs that ref (PRs)
  python scripts/verify_submissions.py path/a.json ... explicit files

For every submission file it checks: folder layout and file name, JSON schema
(schemas/submission.schema.json or schemas/graveyard-entry.schema.json), that the
problem_id (and milestone_id) exist, that referenced artifacts exist inside the problem's artifacts/ folder, and that
no artifact file was added at the repo root (artifacts/) or another disallowed path.
When the problem has a machine verifier registered in tools/unsolved.py, it RUNS
that verifier on the contributor's own payload. "solution" claims must also reach
record_status == "new_record" when the verifier reports one.

In --base mode, verifier scripts are taken from the base ref, so a pull request cannot
weaken a verifier and pass with it in the same PR. PRs that touch verification
infrastructure are flagged for maintainer review.

Exit code 1 if any submission fails. Contributions that a machine cannot fully judge
(spec audits, reductions, dead ends, proofs, problems without verifiers) pass the
automatic checks but are listed as "needs human review".
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import claim_guard  # noqa: E402
import intake_provenance  # noqa: E402
import submission_lib as sl  # noqa: E402
from unsolved import VERIFIER_MAP  # noqa: E402

INFRA_PREFIXES = ("verifiers/", "tools/", "scripts/", "schemas/", ".github/", "submissions/triage/")
CONTRIBUTOR_SUBMISSION_PREFIXES = ("submissions/solutions/", "submissions/graveyard/")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def changed_files(base: str) -> list[str]:
    # Include deletions and both ends of renames in the integrity guard.
    args = ("diff", "--name-only", "-z", "--no-renames")
    try:
        out = git(*args, f"{base}...HEAD")
    except subprocess.CalledProcessError:
        out = git(*args, base, "HEAD")
    return [path for path in out.split("\0") if path]


def affected_submissions(changed: list[str]) -> list[pathlib.Path]:
    """Revalidate descriptors that changed or reference a changed artifact."""
    targets: set[pathlib.Path] = set()
    artifacts: dict[pathlib.Path, set[str]] = {}
    for name in changed:
        if not name.startswith(CONTRIBUTOR_SUBMISSION_PREFIXES):
            continue
        parts = name.split("/")
        if len(parts) < 4 or any(x in ("", ".", "..") for x in parts) or "\\" in name:
            raise ValueError("invalid submission path")
        path = ROOT / name
        if not path.is_file() or path.resolve() != path or path.is_symlink():
            raise ValueError(f"removed or linked submission path requires separate review: {name!r}")
        if parts[3] == "artifacts":
            artifacts.setdefault(ROOT.joinpath(*parts[:3]), set()).add("/".join(parts[3:]))
        elif path.suffix == ".json":
            targets.add(path)
    for folder, names in artifacts.items():
        for path in folder.glob("*.json"):
            if path in targets or path.is_symlink() or path.stat().st_size > sl.MAX_FILE_BYTES:
                continue
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue  # an unrelated old malformed file must not veto this change
            if isinstance(doc, dict) and any(doc.get(k) in names for k in ("proof_file", "artifact_file")
                                            if isinstance(doc.get(k), str)):
                targets.add(path)
    return sorted(targets)


class BaseRefVerifiers:
    """Resolve verifier scripts from the base ref. Never run a PR-only verifier."""

    def __init__(self, base: str | None):
        self.base = base
        self.tmp = tempfile.TemporaryDirectory() if base else None
        self.notes: list[str] = []

    def __call__(self, pid: str) -> pathlib.Path | None:
        script = VERIFIER_MAP.get(pid.upper())
        if not script or not script.exists():
            return None
        if not self.base:
            return script
        relpath = script.relative_to(ROOT).as_posix()
        try:
            content = subprocess.run(["git", "show", f"{self.base}:{relpath}"], cwd=ROOT,
                                     capture_output=True, check=True).stdout
        except subprocess.CalledProcessError:
            raise RuntimeError(f"missing trusted verifier on base: {relpath}")
        out = pathlib.Path(self.tmp.name) / relpath  # type: ignore[union-attr]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(content)
        return out


def find_duplicates(results: list[sl.Result], targets: set[str]) -> None:
    """Fail a targeted file whose payload duplicates an earlier (or untouched) submission."""
    every = {sl.rel(p): p for p in sl.all_submission_files()}
    seen: dict[str, str] = {}
    for path in sorted(every):
        if path in targets:
            continue
        try:
            data = json.loads(every[path].read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("payload") is not None:
                seen.setdefault(sl.sha256_hex(sl.canonical_json(data["payload"])), path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
    for r in sorted(results, key=lambda x: x.path):
        if r.payload_sha256 and r.contribution_type in sl.MACHINE_CHECKED_TYPES:
            other = seen.get(r.payload_sha256)
            if other and other != r.path:
                r.fail(f"payload is identical to {other} (duplicate claim)")
            else:
                seen.setdefault(r.payload_sha256, r.path)


def _base_submission(base: str | None, path: str) -> dict | None:
    """Parsed submission JSON of `path` on the base ref, or None when new in this PR."""
    if not base:
        return None
    try:
        blob = git("show", f"{base}:{path}")
    except subprocess.CalledProcessError:
        return None
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _base_handle(base: str | None, path: str) -> str | None:
    """github_handle of `path` on the base ref, or None when the file is new in this PR."""
    data = _base_submission(base, path)
    return str(data.get("github_handle") or "").strip() if data is not None else None


def apply_attribution_guard(results: list[sl.Result], pr_author: str | None, base: str | None = None) -> None:
    """Require github_handle == pr_author (case-insensitive) on pull requests.

    Files that already exist on the base ref keep their original credit: a maintainer
    correcting someone else's merged submission passes as long as github_handle is unchanged.
    """
    author = (pr_author or "").strip()
    if not author:
        return
    for r in results:
        if not r.data or "github_handle" not in r.data:
            continue
        handle = str(r.data.get("github_handle") or "").strip()
        original = _base_handle(base, r.path)
        if original is not None and original.lower() == handle.lower():
            continue
        if (original is None and os.environ.get("SSH_INTAKE_VERIFIED") == "true"
                and intake_provenance.signed_path(r.path, handle)):
            continue
        if handle.lower() != author.lower():
            r.fail(
                f"attribution mismatch: github_handle '{handle}' does not match PR author '@{author}' "
                "(submissions must use the PR author's own GitHub handle)"
            )


def apply_claim_guard(results: list[sl.Result], base: str | None = None) -> None:
    """First-verified-wins guard (PR / explicit mode): compare each new file with the
    submissions already on main. Merged history is never re-judged."""
    rejudged: set[str] = set()
    for r in results:
        if not r.data or "/solutions/" not in f"/{r.path}":
            continue
        orig = _base_submission(base, r.path)
        if (
            orig is not None
            and orig.get("contribution_type") == r.data.get("contribution_type")
            and orig.get("problem_id") == r.data.get("problem_id")
            and orig.get("milestone_id") == r.data.get("milestone_id")
        ):
            # Maintainer metadata edit (e.g. adding triage) on an already-merged submission.
            continue
        rejudged.add(r.path)
    existing = claim_guard.load_existing((sl.rel(p), p) for p in sl.all_submission_files() if sl.rel(p) not in rejudged)
    cat = sl.catalog()
    accepted: list[tuple[str, dict]] = []
    for r in sorted(results, key=lambda x: x.path):
        if r.path not in rejudged:
            continue
        pid = r.data.get("problem_id")
        prob = cat.get(pid) or {}
        if r.contribution_type in ("solution", "milestone") and prob.get("status") == "resolved_elsewhere":
            r.fail(
                f"{pid} is marked resolved_elsewhere (already solved in the external literature); "
                "new solution/milestone claims are closed. Submit a spec_audit or exposition instead."
            )
            continue
        errors, review = claim_guard.check(r.path, r.data, existing + accepted)
        for e in errors:
            r.fail(e)
        r.human_review += review
        if not errors:
            accepted.append((r.path, r.data))


def check_no_web_data_in_submission_pr(changed: list[str]) -> list[sl.Result]:
    """Fail submission PRs that also modify generated files under web/data/."""
    if not any(f.startswith(CONTRIBUTOR_SUBMISSION_PREFIXES) for f in changed):
        return []
    out: list[sl.Result] = []
    for path in sorted(f for f in changed if f.startswith("web/data/")):
        res = sl.Result(path=path)
        res.data = {"contribution_type": "disallowed_web_data_edit"}
        res.fail(
            f"submission PRs must not modify '{path}' (web/data/ feeds are generated at deploy time). "
            "Revert web/data/ changes and commit only files inside submissions/."
        )
        out.append(res)
    return out


def write_summary(results: list[sl.Result], notes: list[str]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = ["## Submission verification", "", "| Result | File | Type | Verifier | Human review |", "|---|---|---|---|---|"]
    for r in results:
        rep = r.verifier_report or {}
        ver = rep.get("record_status") or ("pass" if r.verifier_report and r.ok else "n/a")
        lines.append(f"| {'PASS' if r.ok else 'FAIL'} | `{r.path}` | {r.contribution_type} | {ver} | {'; '.join(r.human_review) or '-'} |")
        for e in r.errors:
            first, *rest = e.splitlines() or [e]
            lines.append(f"|  | ↳ {first} | | | |")
            for line in rest:
                lines.append(f"|  | `{line.strip()}` | | | |")
    if notes:
        lines += ["", "### Maintainer attention", *[f"- {n}" for n in notes]]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--base", help="git ref to diff against (pull request mode)")
    ap.add_argument("--pr-author", default=os.environ.get("PR_AUTHOR", ""),
                    help="GitHub login of the PR author; enforces github_handle == pr_author (case-insensitive)")
    ap.add_argument("--json", help="write a machine-readable report here")
    args = ap.parse_args()

    notes: list[str] = []
    changed: list[str] = []
    if args.files:
        targets = [pathlib.Path(f).resolve() for f in args.files]
        layout_paths = [sl.rel(p) if p.exists() else pathlib.Path(f).as_posix()
                        for p, f in zip(targets, args.files)]
    elif args.base:
        changed = changed_files(args.base)
        infra = sorted(f for f in changed if f.startswith(INFRA_PREFIXES))
        if infra:
            notes.append("PR modifies verification infrastructure (maintainer must review): " + ", ".join(infra))
        try:
            targets = affected_submissions(changed)
        except ValueError as exc:
            print(f"Submission integrity check failed: {exc}", file=sys.stderr)
            return 1
        # Keep reporting misplaced JSON outside the two contribution trees.
        targets.extend(ROOT / f for f in changed if f.startswith("submissions/") and f.endswith(".json")
                       and not f.startswith((*CONTRIBUTOR_SUBMISSION_PREFIXES, "submissions/triage/")))
        layout_paths = changed
    else:
        targets = sl.all_submission_files()
        layout_paths = sl.stray_artifact_paths()

    resolver = BaseRefVerifiers(args.base if not args.files else None)
    layout_results = sl.check_artifact_layout(layout_paths)
    web_data_results = check_no_web_data_in_submission_pr(changed) if args.base and not args.files else []
    flagged = {r.path for r in layout_results} | {r.path for r in web_data_results}

    def _as_rel(p: pathlib.Path) -> str:
        return sl.rel(p) if p.exists() else p.as_posix()

    results = layout_results + web_data_results + [
        sl.check_submission(p, resolver) for p in targets if _as_rel(p) not in flagged
    ]
    find_duplicates(results, {r.path for r in results})
    if args.base or args.files:
        base_ref = args.base if not args.files else None
        apply_attribution_guard(results, args.pr_author, base_ref)
        apply_claim_guard(results, base_ref)
    notes += resolver.notes

    mode = f"diff vs {args.base}" if args.base and not args.files else ("explicit files" if args.files else "all submissions")
    print(f"Submission verification ({mode}): {len(results)} file(s)")
    for r in results:
        print(f"[{'PASS' if r.ok else 'FAIL'}] {r.path} ({r.contribution_type})")
        for e in r.errors:
            first, *rest = e.splitlines() or [e]
            print(f"   x {first}")
            for line in rest:
                print(f"     {line}")
            if os.environ.get("GITHUB_ACTIONS"):
                hint = next((ln.strip() for ln in rest if "git mv" in ln), first)
                print(f"::error file={r.path}::{hint}")
        for h in r.human_review:
            print(f"   ~ needs human review: {h}")
        if r.verifier_report:
            rep = r.verifier_report
            keys = ("record_status", "rank", "best_known_rank_Q", "code_parameters", "distance_status", "mean_wis", "benchmark_mode")
            print("   verifier: " + json.dumps({k: rep[k] for k in keys if k in rep}, ensure_ascii=False))
    for n in notes:
        print(f"! {n}")
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::warning::{n}")

    failed = [r for r in results if not r.ok]
    review = [r for r in results if r.ok and r.human_review]
    print(f"Summary: {len(results) - len(failed)} passed, {len(failed)} failed, {len(review)} need human review")
    write_summary(results, notes)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps([{
            "path": r.path, "ok": r.ok, "type": r.contribution_type, "errors": r.errors,
            "human_review": r.human_review, "verifier_report": r.verifier_report,
        } for r in results], indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
