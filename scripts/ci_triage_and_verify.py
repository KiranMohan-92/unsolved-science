#!/usr/bin/env python3
"""CI entrypoint for System-1 Triage -> Domain Verifier Dispatch + Read-Only Grader Guard.

Security invariants:
  1. Read-Only Grader Guard: Any PR that modifies both `submissions/` and any grader/triage
     file (`verifiers/`, `triage/`, `.github/workflows/`, `scripts/ci_triage_and_verify.py`)
     is rejected immediately so agents cannot tamper with the grader.
  2. System-1 Decision Gate runs first on every changed submission directory.
  3. Passing submissions are dispatched to their domain verifier under a hard timeout.
  4. Golden Rule: `can_mark_solved` is True ONLY when `verdict == "PASS"`,
     `strictly_beats_record == True`, and `not is_intermediate_or_modified`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.decision_gate import DecisionGate  # noqa: E402
from verifiers.runner import run_pipeline  # noqa: E402

NON_SOLVING_CONTRIBUTION_TYPES = frozenset({
    "wet_lab_prediction",
    "cell_response_prediction",
    "lab_confirmation",
    "spec_audit",
    "reduction",
})

GRADER_PROTECTED_PREFIXES = (
    "verifiers/",
    "triage/",
    "tools/lean_check.py",
    "tools/cell_response_check.py",
    "scripts/ci_triage_and_verify.py",
    ".github/workflows/",
)


def changed_files(base_ref: str) -> list[str]:
    try:
        out = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=AMR", f"{base_ref}...HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except subprocess.CalledProcessError:
        out = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=AMR", base_ref, "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    return [line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()]


MAINTAINER_SUBMISSION_EXEMPT_PREFIXES = (
    "submissions/triage/",
)


def check_grader_readonly(files: list[str]) -> list[str]:
    touched_subs = [
        f for f in files
        if f.startswith("submissions/") and not f.startswith(MAINTAINER_SUBMISSION_EXEMPT_PREFIXES)
    ]
    touched_graders = [f for f in files if f.startswith(GRADER_PROTECTED_PREFIXES)]
    if touched_subs and touched_graders:
        return [
            f"GRADER_TAMPERING_BLOCKED: PR modifies submissions ({touched_subs[:3]}) "
            f"and protected verifier/triage code ({touched_graders[:3]}) in the same PR."
        ]
    return []


def discover_changed_submission_targets(files: list[str]) -> list[tuple[str, pathlib.Path]]:
    targets: dict[str, pathlib.Path] = {}
    for rel in files:
        if not rel.startswith("submissions/solutions/"):
            continue
        parts = rel.split("/")
        if len(parts) >= 3:
            pid = parts[2].upper()
            sub_dir = ROOT / "submissions" / "solutions" / parts[2]
            if sub_dir.exists():
                targets[pid] = sub_dir
    return sorted(targets.items())


def _read_submission_manifest(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def discover_changed_submission_items(
    files: list[str],
    *,
    root: pathlib.Path = ROOT,
) -> list[tuple[str, pathlib.Path, list[pathlib.Path]]]:
    """Discover changed submission manifests (or fallback problem dirs) with changed artifacts."""
    grouped: dict[str, dict[str, Any]] = {}
    for rel in files:
        if not rel.startswith("submissions/solutions/"):
            continue
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        pid_dir = parts[2]
        pid = pid_dir.upper()
        entry = grouped.setdefault(pid, {"dir_name": pid_dir, "manifests": [], "artifacts": []})
        if len(parts) == 4 and parts[3].endswith(".json"):
            m_path = root / "submissions" / "solutions" / pid_dir / parts[3]
            if m_path.is_file() and m_path not in entry["manifests"]:
                entry["manifests"].append(m_path)
        elif len(parts) >= 5 and parts[3] == "artifacts":
            a_path = root / pathlib.PurePosixPath(rel)
            if a_path.exists() and a_path not in entry["artifacts"]:
                entry["artifacts"].append(a_path)

    items: list[tuple[str, pathlib.Path, list[pathlib.Path]]] = []
    for pid in sorted(grouped):
        entry = grouped[pid]
        manifests = sorted(entry["manifests"])
        artifacts = sorted(entry["artifacts"])
        if manifests:
            for m_path in manifests:
                items.append((pid, m_path, artifacts))
        else:
            sub_dir = root / "submissions" / "solutions" / entry["dir_name"]
            if sub_dir.exists():
                items.append((pid, sub_dir, []))
    return items


def _collect_non_solving_scan_paths(
    manifest_path: pathlib.Path,
    manifest: dict[str, Any],
    artifact_paths: list[pathlib.Path] | None,
) -> list[pathlib.Path]:
    scan_paths: list[pathlib.Path] = [manifest_path]
    sub_root = manifest_path.parent.resolve()
    artifacts_root = (sub_root / "artifacts").resolve()

    for key in ("artifact_file", "proof_file", "paper"):
        rel = manifest.get(key)
        if not isinstance(rel, str) or not rel.strip():
            continue
        candidate = (sub_root / rel).resolve()
        if not (candidate == artifacts_root or candidate.is_relative_to(artifacts_root)):
            continue
        if candidate.exists():
            scan_target = candidate.parent if candidate.parent != artifacts_root else candidate
            if scan_target not in scan_paths:
                scan_paths.append(scan_target)

    for a_path in artifact_paths or []:
        resolved = a_path.resolve()
        if resolved.exists() and resolved not in scan_paths:
            scan_paths.append(resolved)
    return scan_paths


def evaluate_changed_submission(
    problem_id: str,
    target_path: pathlib.Path,
    *,
    artifact_paths: list[pathlib.Path] | None = None,
    timeout_seconds: int = 120,
    triage_backend: str | None = None,
    root: pathlib.Path = ROOT,
) -> tuple[dict[str, Any], bool]:
    """Run triage-only gate on non-solving manifests; full domain verifier on solving payloads."""
    manifest = _read_submission_manifest(target_path)
    ctype = manifest.get("contribution_type") if manifest is not None else None
    if manifest is not None and isinstance(ctype, str) and ctype in NON_SOLVING_CONTRIBUTION_TYPES:
        gate = DecisionGate(backend=triage_backend)
        scan_paths = _collect_non_solving_scan_paths(target_path, manifest, artifact_paths)
        first_dec = None
        rel_target = str(target_path.relative_to(root)) if target_path.is_relative_to(root) else str(target_path)
        for scan_path in scan_paths:
            dec = gate.evaluate(problem_id=problem_id, submission_dir=scan_path)
            if first_dec is None:
                first_dec = dec
            if dec.verdict != "PASS_TO_VERIFIER":
                return (
                    {
                        "stage": "triage",
                        "problem_id": problem_id,
                        "target": rel_target,
                        "contribution_type": ctype,
                        "triage": dec.to_dict(),
                        "verification": None,
                        "can_mark_solved": False,
                        "points_eligible": False,
                    },
                    False,
                )
        assert first_dec is not None
        return (
            {
                "stage": "triage_only_non_solving",
                "problem_id": problem_id,
                "target": rel_target,
                "contribution_type": ctype,
                "triage": first_dec.to_dict(),
                "verification": None,
                "can_mark_solved": False,
                "points_eligible": False,
                "note": "Non-solving contribution_type validated by validate-and-verify / chem-bio-verify; domain solver verifier skipped (cannot mark problem Solved).",
            },
            True,
        )

    res = run_pipeline(
        problem_id=problem_id,
        submission_dir=target_path,
        triage_backend=triage_backend,
        timeout_seconds=timeout_seconds,
    )
    passed = (
        res["triage"]["verdict"] == "PASS_TO_VERIFIER"
        and bool(res["verification"] and res["verification"]["verdict"] == "PASS")
    )
    return res, passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CI System-1 Triage & Universal Verifier Dispatcher")
    parser.add_argument("--base", default=None, help="Git base ref (e.g. origin/main)")
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("VERIFIER_TIMEOUT_S", "120")))
    args = parser.parse_args(argv)

    if not args.base:
        print("No --base specified; running plugin registry self-check only.")
        from verifiers.registry import PLUGINS
        print(f"Loaded {len(PLUGINS)} domain verifier plugins: {sorted(PLUGINS.keys())}")
        return 0

    files = changed_files(args.base)
    tamper_errs = check_grader_readonly(files)
    if tamper_errs:
        for e in tamper_errs:
            print(e, file=sys.stderr)
        return 1

    items = discover_changed_submission_items(files)
    if not items:
        print("No changed submissions under submissions/solutions/ — triage & verifier dispatch skipped cleanly.")
        return 0

    failed = False
    for pid, target_path, art_paths in items:
        res, passed = evaluate_changed_submission(
            pid,
            target_path,
            artifact_paths=art_paths,
            timeout_seconds=args.timeout,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not passed:
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
