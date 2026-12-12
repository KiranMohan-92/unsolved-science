#!/usr/bin/env python3
"""Triage changed descriptors and referenced evidence, separately from merge eligibility.

The PR validation job remains mandatory for catalog, attribution and claim checks.
Lean compilation and comparator replay belong to the sandboxed lean-verify job.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import subprocess
import tempfile
from dataclasses import asdict, dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.verify_submissions import (  # noqa: E402
    BaseRefVerifiers, CONTRIBUTOR_SUBMISSION_PREFIXES, INFRA_PREFIXES, VERIFIER_MAP,
    affected_submissions, apply_attribution_guard, apply_claim_guard, changed_files,
    find_duplicates, sl,
)
from triage.decision_gate import DecisionGate  # noqa: E402
from verifiers.math_lean import MathLeanVerifier  # noqa: E402
from verifiers.registry import resolve_plugin  # noqa: E402

GRADER_PROTECTED_PREFIXES = INFRA_PREFIXES + ("triage/", "formal/", "web/data/", "seed/", "tests/")
MAINTAINER_SUBMISSION_EXEMPT_PREFIXES = ("submissions/triage/",)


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


@dataclass(frozen=True)
class Outcome:
    path: str
    verdict: str
    verifier: str
    reason: str
    review_required: bool = True
    can_mark_solved: bool = False
    points_eligible: bool = False

    @property
    def cleared(self) -> bool:
        return self.verdict == "PASS" and not self.review_required


def check_optional_payload(result: sl.Result) -> Outcome | None:
    """Validate recognizable inputs only. Optional checks never authorize a merge."""
    pid = result.data["problem_id"]
    payload = result.data.get("payload")
    artifact = result.data.get("artifact_file", "")
    if payload is None and artifact.endswith(".json"):
        payload = json.loads((ROOT / result.path).parent.joinpath(artifact).read_bytes())
    if not isinstance(payload, dict):
        return None
    plugin = resolve_plugin(pid).name
    keys = {
        "physics_quantum": {"H_X", "H_Z", "sphere_points", "points"},
        "cs_algorithms": {"U", "V", "W", "generator_matrix"},
        "climate_earth": {"latitudes", "forecast", "climatology"},
        "bio_cellgemma": {"predicted", "predictions", "observed", "smiles"},
        "chem_materials": {"coordinates", "coords", "smiles"},
    }
    if not keys.get(plugin, set()).intersection(payload):
        return None
    # Use a child process for a wall-clock limit even if a plugin thread stalls.
    with tempfile.TemporaryDirectory() as tmp:
        target = pathlib.Path(tmp) / "input.json"
        target.write_text(json.dumps(payload), encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(pathlib.Path(__file__).resolve().parents[1] / "verifiers/runner.py"),
                 "--problem-id", pid, "--submission-dir", str(target), "--backend", "local"],
                capture_output=True, text=True, timeout=sl.VERIFIER_TIMEOUT_S,
            )
            # The runner exit code describes solved status, not artifact validity.
            report = json.loads(proc.stdout).get("verification") or {}
        except (subprocess.TimeoutExpired, ValueError, OSError):
            return Outcome(result.path, "FAIL", plugin, "Verifier failed or timed out.")
    if report.get("verdict") != "PASS":
        return Outcome(result.path, "FAIL", plugin, " | ".join(report.get("logs", []))[:600]
                       or "The supplied payload failed its domain check.")
    return Outcome(result.path, "NEEDS_HUMAN_REVIEW", plugin,
                   "Domain computation passed. Review whether it supports the stated claim.")


def evaluate(result: sl.Result, gate: DecisionGate) -> Outcome:
    """The envelope has already been through the same validator as verify-pr."""
    path, data = ROOT / result.path, result.data
    checker = result.verifier_script or "submission schema"
    if not result.ok:
        missing = any("include the verifier input" in msg or "not found:" in msg for msg in result.errors)
        return Outcome(result.path, "INSUFFICIENT_EVIDENCE" if missing else "FAIL",
                       checker, " | ".join(result.errors)[:800])

    pid = data["problem_id"]
    refs = tuple(path.parent / data[k] for k in ("proof_file", "artifact_file") if data.get(k))
    decision = gate.evaluate(pid, path, attachments=refs)
    if decision.verdict != "PASS_TO_VERIFIER":
        return Outcome(result.path, "FAIL", "decision_gate", decision.reason_code)

    optional = None if result.machine_verified else check_optional_payload(result)
    if optional and optional.verdict == "FAIL":
        return optional

    proof = data.get("proof_file", "")
    if proof.endswith(".lean"):
        # Dispatch by artifact, even for e.g. a computer science theorem.
        lean = MathLeanVerifier().verify(pid, path.parent / proof)
        stage = lean.details.get("stage")
        if stage == "missing_canonical_challenge":
            return Outcome(result.path, "NEEDS_HUMAN_REVIEW", "math_lean",
                           "Static checks passed. No pinned statement. Check formalization against the source "
                           "and consult lean-verify for compilation and kernel replay.")
        if stage == "kernel_and_comparator_required":
            return Outcome(result.path, "NEEDS_HUMAN_REVIEW", "math_lean",
                           "Static signature matched. Check lean-verify for kernel and comparator results.")
        if lean.verdict != "PASS":
            return Outcome(result.path, "FAIL", "math_lean", " | ".join(lean.logs)[-800:])
        return Outcome(result.path, "PASS", "math_lean", "Kernel replay succeeded. Review scientific scope.")

    if result.machine_verified:
        report = result.verifier_report
        review = list(result.human_review)
        novelty = (data.get("novelty") or {}).get("class")
        if (report.get("record_status") == "new_record" or novelty in {"new_result", "record_improvement"}
                or result.contribution_type == "solution"):
            review.append("Review scope and prior art before accepting a discovery claim.")
        if report.get("claimed_distance_unverified") or report.get("spec_targets_not_checked"):
            review.append("Some targets remain unverified. Supply independent evidence.")
        return Outcome(result.path, "PASS", checker, " | ".join(review) or "Registered payload check passed.",
                       review_required=bool(review))

    if optional:
        return optional

    if data.get("contribution_type") in {"cell_response_prediction", "wet_lab_prediction", "lab_confirmation"}:
        return Outcome(result.path, "NEEDS_HUMAN_REVIEW", checker, "Review the evidence and experimental scope.")
    return Outcome(result.path, "NOT_APPLICABLE", checker,
                   "No applicable registered machine check for this contribution. Review the claim and artifacts.")


def inspect_changes(files: list[str], base: str | None, author: str | None) -> list[Outcome]:
    errors = check_grader_readonly(files)
    if errors:
        return [Outcome("PR", "FAIL", "read-only guard", e) for e in errors]
    targets = affected_submissions(files)
    if not targets:
        if any(f.startswith(CONTRIBUTOR_SUBMISSION_PREFIXES) for f in files):
            return [Outcome("PR", "NEEDS_HUMAN_REVIEW", "layout", "No matching submission descriptor.")]
        return []

    resolver = BaseRefVerifiers(base)
    results = [sl.check_submission(path, resolver) for path in targets]
    find_duplicates(results, {r.path for r in results})
    apply_attribution_guard(results, author, base)
    apply_claim_guard(results, base)
    gate = DecisionGate(backend="local")
    outcomes = [evaluate(result, gate) for result in results]
    referenced = {str(pathlib.PurePosixPath(r.path).parent / r.data[k])
                  for r in results for k in ("proof_file", "artifact_file") if isinstance(r.data.get(k), str)}
    known_paths = {r.path for r in results}
    unmatched = [f for f in files if f.startswith(CONTRIBUTOR_SUBMISSION_PREFIXES)
                 and f not in referenced and f not in known_paths]
    if unmatched:
        outcomes.append(Outcome(unmatched[0], "NEEDS_HUMAN_REVIEW", "layout",
                                "Review additional files outside the declared evidence."))
    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base")
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("VERIFIER_TIMEOUT_S", "120")))
    args = parser.parse_args(argv)
    if not args.base:
        print("Registered problem checkers:", sorted(VERIFIER_MAP))
        return 0
    # No compilation of PR code in this job. The dedicated sandbox handles Lean.
    os.environ["UNSOLVED_LEAN_STATIC_ONLY"] = "1"
    os.environ["RUN_LEAN_COMPILE"] = "0"
    sl.VERIFIER_TIMEOUT_S = max(1, args.timeout)
    try:
        outcomes = inspect_changes(changed_files(args.base), args.base, os.environ.get("PR_AUTHOR"))
    except (ValueError, OSError) as exc:
        outcomes = [Outcome("PR", "FAIL", "layout", str(exc))]
    for item in outcomes:
        print(json.dumps(asdict(item), ensure_ascii=True))
    cleared = bool(outcomes) and all(item.cleared for item in outcomes)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            print(f"cleared={str(cleared).lower()}", file=out)
    return int(any(item.verdict in {"FAIL", "INSUFFICIENT_EVIDENCE"} for item in outcomes))


if __name__ == "__main__":
    sys.exit(main())
