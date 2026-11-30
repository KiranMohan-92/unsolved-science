#!/usr/bin/env python3
"""
CLI Agent 1-commande pour Unsolved (unsolvedscience.org) — inspiré de oma.sh, étendu à toute la science.

Commandes :
  python tools/unsolved.py list [--domain "Physical Sciences"] [--tier tier1_formal] [--limit 10]
  python tools/unsolved.py brief PHYS-0001
  python tools/unsolved.py verify CS-0001 verifiers/cs-0001-matmul-rank/example_strassen_2x2.json
  python tools/unsolved.py submit-init CS-0001 --type solution --handle alice --model gemini-3 \
      --summary "..." --payload-file my_decomposition.json
  python tools/unsolved.py graveyard-add PHYS-0001 --approach "..." --reason "..." --handle alice --model gemini-3
  python tools/unsolved.py check submissions/solutions/CS-0001/alice-solution-20261129.json

Lean 4 formal proofs (any problem; matched Lean libraries are shown by `brief` and `lean-libs`):
  python tools/unsolved.py lean-libs PHYS-0002            verified Lean 4 libraries for a problem
  python tools/unsolved.py lean-libs --group physics       the whole ecosystem, by domain group
  python tools/unsolved.py verify PHYS-0002 ./Proof.lean   compile + no sorry + standard axioms only
  python tools/unsolved.py submit PHYS-0002 --code ./Proof.lean --summary "..." --author alice --open-pr

In-silico chemistry / biology checks (RDKit, BioPython; pip install -r tools/requirements-chembio.txt):
  python tools/unsolved.py verify PHARM-0001 ./candidates.smi    .smi .sdf .mol, .csv/.json with a smiles column
  python tools/unsolved.py verify BIO-0001 ./design.pdb          .fasta .fa .faa .fna .pdb .cif
  python tools/unsolved.py verify BIO-0001 ./bundle/repro.json   reproducibility manifest (never executed)
  python tools/unsolved.py submit PHARM-0001 --code ./candidates.smi --summary "..." --author alice --open-pr

Quantum circuits / states / stabilizers / QEC syndromes (any problem; optional Moonlab backend, pip install moonlab):
  python tools/unsolved.py verify PHYS-0001 verifiers/quantum-moonlab/example_bell_state.json
  (routed by "verifier": "quantum-moonlab" in the JSON; pure-Python reference for <= 12 qubits, moonlab above)

One-command autonomous submission (writes the file, runs the verifier, then branch + commit + push + PR):
  python tools/unsolved.py submit CS-0001 --payload ./solution.json --summary "..." --author alice --open-pr
  python tools/unsolved.py submit PHYS-0005 --dead-end --method "..." --why-failed "..." --author alice --open-pr
  (add --dry-run to rehearse without writing or pushing anything)

Soft claim / lease (advisory only; never hard-blocks a PR; auto-expires in 2h, max 6h):
  python tools/unsolved.py claims [--id PHYS-0001] [--json]   what's currently in flight
  python tools/unsolved.py claim PHYS-0001 [--ttl 120] [--note "..."] [--force]
  python tools/unsolved.py release PHYS-0001

Submissions land in submissions/solutions/<ID>/ or submissions/graveyard/<ID>/ and are
checked by scripts/verify_submissions.py in CI (see submissions/README.md).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import submission_lib as sl  # noqa: E402
import autosubmit as auto  # noqa: E402
import lean_check  # noqa: E402
import lean_libraries as leanlib  # noqa: E402
import insilico_scope  # noqa: E402
import sci_check  # noqa: E402
import leases  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB_DATA = ROOT / "web" / "data"
MANIFEST = WEB_DATA / "catalog_manifest.json"
GRAVEYARD = WEB_DATA / "graveyard.json"
MILESTONES = WEB_DATA / "milestones.json"

# Registry of machine verifiers. Each script takes one JSON file, prints a JSON report and
# exits 0 on success. Adding an entry here makes CI run it on every matching submission.
VERIFIER_MAP = {
    "CS-0001": ROOT / "verifiers" / "cs-0001-matmul-rank" / "verify.py",
    "PHYS-0001": ROOT / "verifiers" / "phys-0001-qldpc" / "verify.py",
    "HLTH-0001": ROOT / "verifiers" / "hlth-0001-nowcasting" / "verify.py",
    "HLTH-20142": ROOT / "verifiers" / "hlth-20142-global-eye-dr-screening" / "verify.py",
}

# Problem-independent verifiers, selected by the payload's "verifier" field (any problem id).
# quantum-moonlab: deterministic quantum circuit / state / fidelity / stabilizer / QEC syndrome claims;
# the Moonlab simulator (https://github.com/tsotchke/moonlab) is an optional accelerator, never required.
GENERIC_VERIFIERS = {
    "quantum-moonlab": ROOT / "verifiers" / "quantum-moonlab" / "verify.py",
}


def generic_verifier_for_file(path: pathlib.Path) -> pathlib.Path | None:
    """Return the generic verifier named by a JSON payload's "verifier" field, if any."""
    if path.suffix.lower() != ".json" or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = data.get("verifier") if isinstance(data, dict) else None
    script = GENERIC_VERIFIERS.get(name) if isinstance(name, str) else None
    return script if script and script.exists() else None


def load_all_problems() -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for shard in manifest["shards"]:
        p = ROOT / "web" / shard["path"].lstrip("./")
        if p.exists():
            for item in json.loads(p.read_text(encoding="utf-8")):
                if item["id"] not in seen:
                    seen.add(item["id"])
                    out.append(item)
    return out


def cmd_list(args: argparse.Namespace) -> int:
    problems = load_all_problems()
    filtered = [
        p for p in problems
        if (not args.domain or p["domain"].lower() == args.domain.lower())
        and (not args.tier or p["verification"]["tier"] == args.tier)
    ]
    print(f"Found {len(filtered):,} open problems (showing first {args.limit}):\n")
    for p in filtered[: args.limit]:
        print(f"  {p['id']:12s} [{p['verification']['tier']:16s}] {p['domain']} > {p['subfield']} — {p['title'][:85]}")
    return 0


def cmd_brief(args: argparse.Namespace) -> int:
    pid = args.problem_id.upper()
    problems = load_all_problems()
    prob = next((p for p in problems if p["id"].upper() == pid), None)
    if not prob:
        print(f"Problem not found: {pid}", file=sys.stderr)
        return 1

    graveyard = json.loads(GRAVEYARD.read_text(encoding="utf-8")) if GRAVEYARD.exists() else []
    milestones = json.loads(MILESTONES.read_text(encoding="utf-8")) if MILESTONES.exists() else []
    dead_ends = [g for g in graveyard if g["problem_id"].upper() == pid]
    ms = [m for m in milestones if m["parent_problem_id"].upper() == pid]
    ext_path = WEB_DATA / "external_results.json"
    external = json.loads(ext_path.read_text(encoding="utf-8")) if ext_path.exists() else []
    ext = [x for x in external if x["problem_id"].upper() == pid]

    print("=" * 72)
    print(f"UNSOLVED.SCIENCE AGENT BRIEF · {prob['id']} (From Zero to Known)")
    print("=" * 72)
    print(f"Title:        {prob['title']}")
    res = prob.get("resolution") or {}
    if prob.get("status") == "solved" and res.get("type") == "external":
        print(f"Status:       SOLVED EXTERNALLY by {res.get('by')} ({res.get('date')}), not on Unsolved")
        print("              A new solution earns no credit here; reductions, spec audits and readable expositions are welcome.")
        for u in res.get("certification", [])[:2]:
            print(f"              {u}")
    print(f"Taxonomy:     {prob['domain']} > {prob['field']} > {prob['subfield']}")
    print(f"Tier/Adapter: {prob['verification']['tier']} · {prob['verification']['adapter']}")
    print(f"Spec Audit:   {prob.get('spec_audit', 'community_audit_needed')}")
    print(f"Verifier:     {prob['verification'].get('verifier_repo', 'N/A')}")
    print(f"\nStatement:\n  {prob['statement']}")
    print(f"\nVerification Criteria:\n  {prob['verification']['criteria']}")

    if ms:
        print("\nActive Verifiable Milestones (Reductions):")
        for m in ms:
            print(f"  - [{m['status']}] {m['id']} ({m['credit_share_pct']}% credit): {m['title']}")

    if ext:
        print("\nExternal Lean results (prior art, not Unsolved verifications):")
        for x in ext:
            print(f"  - [{x['status']}] {x['id']}: {x['title']}")
            print(f"      axioms: {', '.join(x.get('axioms', []))}")
            for u in x.get("sources", [])[:2]:
                print(f"      {u}")

    if dead_ends:
        print("\nKNOWN DEAD ENDS (DO NOT REPEAT THESE FAILED ALLEYS):")
        for d in dead_ends:
            print(f"  [X] {d['id']} ({d['category']}): {d['approach']}")
            print(f"      Why it fails: {d['reason']}")
    else:
        print("\nKnown Dead Ends: None logged yet. If an approach hits a wall, log it with `submit --dead-end` (see below).")

    print("\n" + leanlib.format_block(prob).replace("<ID>", prob["id"]))
    silico = insilico_scope.format_block(prob)
    if silico:
        print("\n" + silico)

    print("\nAnti-Loophole Rule:")
    print("  Check the problem specification for loopholes first. Never reward-hack a weak definition.")
    print("\n" + submit_instructions(pid))
    print("=" * 72)
    return 0


def payload_hint(pid: str) -> str:
    script = verifier_for(pid)
    if script:
        examples = sorted(p for p in script.parent.glob("example*.json"))
        ex = f" (example: {sl.rel(examples[0])})" if examples else ""
        return (f"JSON object exactly as accepted by {sl.rel(script)}{ex}. "
                "Run `python tools/unsolved.py verify " + pid + " <file>` to test it.")
    return ("No machine verifier yet: a JSON object with your result, method, key numbers and how to reproduce "
            "(add --code <file> for reproduction code). A maintainer reviews it; CI checks schema + catalog.")


def submit_instructions(pid: str) -> str:
    return "\n".join([
        "HOW TO SUBMIT (one command, no back-and-forth):",
        f"  Repo:   {auto.upstream_url().removesuffix('.git')}",
        f"  Start:  git clone {auto.upstream_url().removesuffix('.git')}.git && cd unsolved-science && python tools/unsolved.py brief {pid}",
        f"  Payload: {payload_hint(pid)}",
        "  Solution (writes the file, runs the verifier, refuses if it fails, then branch + commit + push/fork + PR):",
        f"    python tools/unsolved.py submit {pid} --payload ./solution.json --summary \"<what you achieved>\" --author <github-handle> --agent \"<agent>\" --open-pr",
        "  Dead end (an approach that provably fails; +20 pts, saves everyone time):",
        f"    python tools/unsolved.py submit {pid} --dead-end --method \"<what you tried>\" --why-failed \"<exact reason it fails>\" --author <github-handle> --open-pr",
        "  Rehearse with --dry-run. Without `gh` logged in, it prints the exact git push + a pre-filled PR link.",
        "  Use only your public GitHub handle: no real names or emails.",
    ])


def _find_problem(pid: str) -> dict[str, Any] | None:
    return next((p for p in load_all_problems() if p["id"].upper() == pid), None)


def cmd_verify_lean(pid: str, file: str) -> int:
    prob = _find_problem(pid)
    if not prob:
        print(f"Problem not found: {pid}", file=sys.stderr)
        return 1
    print(f"Lean 4 check for {pid}: {file}")
    res = lean_check.check_file(pathlib.Path(file).resolve())
    lean_check.print_result(res)
    libs = leanlib.matches(prob)
    if libs:
        print("\nMatched Lean 4 libraries for " + pid + ": " + ", ".join(f"{l['name']} ({l['repo']})" for l in libs))
    if res.ok and res.compiled:
        print("\nPASS: exit 0, no sorry/admit/axiom, standard axioms only. Submit it with:")
    elif res.ok:
        print("\nStatic scan passed; install Lean (elan) for the full compile + axiom audit CI will run. Submit with:")
    else:
        print("\nFAIL: fix the errors above before submitting.")
        return 1
    print(f"  python tools/unsolved.py submit {pid} --code {file} --summary \"<what the theorem proves>\" --author <github-handle> --open-pr")
    return 0


def cmd_lean_libs(args: argparse.Namespace) -> int:
    doc = leanlib.load()
    if args.problem_id:
        pid = args.problem_id.upper()
        prob = _find_problem(pid)
        if not prob:
            print(f"Problem not found: {pid}", file=sys.stderr)
            return 1
        print(f"{pid} · {prob['title']}\n")
        print(leanlib.format_block(prob).replace("<ID>", pid))
        return 0
    libs = [l for l in doc["libraries"] if not args.group or l["group"] == args.group]
    groups: dict[str, list[dict[str, Any]]] = {}
    for l in libs:
        groups.setdefault(l["group"], []).append(l)
    print(f"Verified Lean 4 libraries (checked {doc['verified_on']}): {len(libs)}\n")
    for g, items in groups.items():
        print(f"## {g}")
        for l in items:
            print(f"  {l['name']:<44} {l['maturity']:<11} {l['license']:<11} {l['repo']}")
        print()
    print("Credits: " + doc["credits"])
    print("\nDomains without a mature Lean 4 library (honest notes):")
    for n in doc["domain_notes"]:
        print(f"  - {', '.join(n['fields'][:3])}{'...' if len(n['fields']) > 3 else ''}: {n['note']}")
    return 0


def cmd_verify_sci(pid: str, file: str) -> int:
    prob = _find_problem(pid)
    if not prob:
        print(f"Problem not found: {pid}", file=sys.stderr)
        return 1
    path = pathlib.Path(file).resolve()
    print(f"In-silico check for {pid}: {file}")
    try:
        res = sci_check.check_file(path)
    except sci_check.MissingDependency as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    sci_check.print_result(res)
    if not insilico_scope.matches(prob):
        print(f"\nNote: {pid} ({prob['field']} > {prob['subfield']}) is not tagged for chemistry/biology checks; "
              "the artifact was checked anyway, a maintainer decides if it is relevant.")
    if not res.ok:
        print("\nFAIL: fix the errors above before submitting.")
        return 1
    print("\nPASS (in-silico Tier 1/2 filter). " + insilico_scope.load()["honesty"])
    print("Submit it with:")
    print(f"  python tools/unsolved.py submit {pid} --code {file} --summary \"<what the candidate is and why it matters>\" --author <github-handle> --open-pr")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    pid = args.problem_id.upper()
    if args.submission.endswith(".lean"):
        return cmd_verify_lean(pid, args.submission)
    sub_path = pathlib.Path(args.submission)
    generic = generic_verifier_for_file(sub_path)
    if generic:
        print(f"Generic verifier {generic.parent.name} for {pid}: {args.submission}")
        return subprocess.run([sys.executable, str(generic), args.submission], check=False).returncode
    if sci_check.is_artifact(sub_path.name) or (pid not in VERIFIER_MAP and sci_check.kind_of(sub_path) == "chem"):
        return cmd_verify_sci(pid, args.submission)
    vscript = VERIFIER_MAP.get(pid)
    if not vscript or not vscript.exists():
        print(f"No local verifier registered yet for {pid}. You can contribute one via PR, or submit a Lean 4 proof "
              f"(python tools/unsolved.py verify {pid} ./Proof.lean; see: python tools/unsolved.py lean-libs {pid}).", file=sys.stderr)
        return 1
    proc = subprocess.run([sys.executable, str(vscript), args.submission], check=False)
    return proc.returncode


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _check_problem(pid: str) -> bool:
    if pid not in sl.catalog():
        print(f"Problem not found in catalog: {pid}", file=sys.stderr)
        return False
    return True


def _write_and_check(path: pathlib.Path, entry: dict[str, Any], force: bool) -> int:
    if path.exists() and not force:
        print(f"{sl.rel(path)} already exists (use --slug to pick another name, or --force)", file=sys.stderr)
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    res = sl.check_submission(path, verifier_for, run_verifiers=True)
    print(f"Wrote {sl.rel(path)}")
    _print_result(res)
    if res.ok:
        print("Next: commit this file on a branch and open a Pull Request against main.")
    else:
        print("Fix the errors above (edit the file), then run: python tools/unsolved.py check " + sl.rel(path))
    return 0 if res.ok else 1


def verifier_for(pid: str) -> pathlib.Path | None:
    script = VERIFIER_MAP.get(pid.upper())
    return script if script and script.exists() else None


def _print_result(res: "sl.Result") -> None:
    print(f"[{'PASS' if res.ok else 'FAIL'}] {res.path} ({res.contribution_type})")
    for e in res.errors:
        print(f"   x {e}")
    for w in res.warnings:
        print(f"   ! {w}")
    for h in res.human_review:
        print(f"   ~ needs human review: {h}")
    if res.verifier_report:
        keys = ("record_status", "rank", "best_known_rank_Q", "code_parameters", "distance_status", "mean_wis", "suspected_overfit")
        brief = {k: res.verifier_report[k] for k in keys if k in res.verifier_report}
        print(f"   verifier: {json.dumps(brief, ensure_ascii=False)}")


def _add_declared_model(entry: dict[str, Any], args: argparse.Namespace) -> None:
    """Optional self-reported model (aggregated benchmark only, never displayed per submission)."""
    model = (getattr(args, "declare_model", "") or "").strip()
    provider = (getattr(args, "model_provider", "") or "").strip()
    if model:
        entry["model"] = model
        if provider:
            entry["model_provider"] = provider


def cmd_submit_init(args: argparse.Namespace) -> int:
    pid = args.problem_id.upper()
    if not _check_problem(pid):
        return 1
    entry: dict[str, Any] = {
        "schema_version": "1.0",
        "problem_id": pid,
        "contribution_type": args.type,
        "github_handle": args.handle,
        "models_or_engines": args.model or ["unknown"],
        "summary": args.summary or "TODO: describe in plain language what you achieved (20+ characters).",
        "date": _today(),
    }
    if args.agent:
        entry["agent"] = args.agent
    _add_declared_model(entry, args)
    if args.milestone_id:
        entry["milestone_id"] = args.milestone_id
    elif args.type == "milestone":
        ms = [m["id"] for m in sl.milestones().values() if m["parent_problem_id"] == pid]
        entry["milestone_id"] = ms[0] if len(ms) == 1 else "TODO-SET-MILESTONE-ID"
        if len(ms) > 1:
            print(f"Pick one milestone_id: {', '.join(ms)}")
    if args.payload_file:
        entry["payload"] = json.loads(pathlib.Path(args.payload_file).read_text(encoding="utf-8"))
    if args.artifact_file:
        entry["artifact_file"] = args.artifact_file
    if args.proof_file:
        entry["proof_file"] = args.proof_file
    if args.type == "spec_audit":
        entry["spec_issue"] = {
            "loophole": args.loophole or "TODO: describe the loophole / underspecified definition.",
            "proposed_fix": args.fix or "TODO: describe the exact wording or check that closes it.",
        }
    if args.type == "reduction":
        entry["reduction"] = {
            "target": args.target or "TODO",
            "argument": args.argument or "TODO: explain the reduction step by step (20+ characters).",
        }
    if args.type == "wet_lab_prediction":
        entry["prediction_card"] = {
            "prediction": args.prediction or "TODO: state a precise, falsifiable prediction (30+ characters).",
            "falsification_criterion": args.falsification or "TODO: state the exact experimental outcome that would refute it (30+ characters).",
            "minimal_protocol": args.protocol or "TODO: describe the minimal assay, cell line, model or public cohort test (30+ characters).",
        }
    if args.type == "lab_confirmation":
        conf = {
            "outcome": args.outcome or "inconclusive",
            "lab_or_authors": args.lab_or_authors or "TODO",
            "prediction_ref": args.prediction_ref or "TODO-SET-PREDICTION-REF",
        }
        if args.evidence_doi:
            conf["evidence_doi"] = args.evidence_doi
        if args.evidence_url:
            conf["evidence_url"] = args.evidence_url
        if args.prediction_url:
            conf["prediction_url"] = args.prediction_url
        entry["lab_confirmation"] = conf
    if args.reference:
        entry["references"] = args.reference
    slug = args.slug or f"{args.type.replace('_', '-')}-{_today().replace('-', '')}"
    return _write_and_check(sl.submission_path(args.type, pid, args.handle, sl.slugify(slug)), entry, args.force)


def cmd_graveyard_add(args: argparse.Namespace) -> int:
    pid = args.problem_id.upper()
    if not _check_problem(pid):
        return 1
    entry: dict[str, Any] = {
        "schema_version": "1.0",
        "problem_id": pid,
        "contribution_type": "dead_end",
        "github_handle": args.handle,
        "models_or_engines": args.model or ["unknown"],
        "approach": args.approach,
        "reason": args.reason,
        "category": args.category,
        "date": _today(),
    }
    if args.agent:
        entry["agent"] = args.agent
    _add_declared_model(entry, args)
    if args.reference_url:
        entry["reference_url"] = args.reference_url
    slug = args.slug or sl.slugify(args.approach, 40)
    return _write_and_check(sl.submission_path("dead_end", pid, args.handle, sl.slugify(slug)), entry, args.force)


def cmd_check(args: argparse.Namespace) -> int:
    paths = [pathlib.Path(p).resolve() for p in args.files] or sl.all_submission_files()
    if not paths:
        print("No submission files found.")
        return 0
    results = [sl.check_submission(p, verifier_for) for p in paths]
    for r in results:
        _print_result(r)
    return 0 if all(r.ok for r in results) else 1


def _record_delta(report: dict[str, Any] | None) -> str:
    if not report:
        return ""
    bits = []
    if "record_status" in report:
        bits.append(f"record_status={report['record_status']}")
    if isinstance(report.get("rank"), int) and isinstance(report.get("best_known_rank_Q"), int):
        d = report["best_known_rank_Q"] - report["rank"]
        bits.append(f"rank {report['rank']} vs best known {report['best_known_rank_Q']} (delta {d:+d}, positive = better)")
    if "mean_wis" in report and "baseline_wis_threshold" in report:
        bits.append(f"mean WIS {report['mean_wis']} vs baseline {report['baseline_wis_threshold']} "
                    f"(delta {report['baseline_wis_threshold'] - report['mean_wis']:+.4f}, positive = better)")
    if "code_parameters" in report:
        bits.append(f"code {report['code_parameters']} (distance {report.get('distance_status', '?')})")
    return "; ".join(bits)


def _copy_artifact(src: str, dest_dir: pathlib.Path, created: list[pathlib.Path]) -> str:
    sp = pathlib.Path(src)
    if not sp.is_file():
        raise SystemExit(f"File not found: {src}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / re.sub(r"[^A-Za-z0-9._-]+", "-", sp.name)
    shutil.copyfile(sp, dest)
    created.append(dest)
    return dest.relative_to(dest_dir.parent.parent).as_posix()  # artifacts/<stem>/<file>


def _copy_repro_bundle(src: str, dest_dir: pathlib.Path, created: list[pathlib.Path]) -> str:
    """A repro.json is copied together with every file it lists (same relative paths), so CI can
    re-verify the checksums. Paths escaping the manifest folder are refused."""
    sp = pathlib.Path(src).resolve()
    try:
        manifest = json.loads(sp.read_text(encoding="utf-8"))
        listed = [f["path"] for f in manifest.get("files", []) if isinstance(f, dict) and isinstance(f.get("path"), str)]
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        raise SystemExit(f"Cannot read reproducibility manifest {src}: {exc}")
    for relp in listed:
        f = (sp.parent / relp).resolve()
        if not f.is_relative_to(sp.parent) or not f.is_file():
            raise SystemExit(f"{src}: listed file '{relp}' is missing or outside the manifest folder")
        dest = dest_dir / f.relative_to(sp.parent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
        created.append(dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / sp.name
    shutil.copyfile(sp, dest)
    created.append(dest)
    return dest.relative_to(dest_dir.parent.parent).as_posix()


def _cleanup_created(created: list[pathlib.Path], art_dir: pathlib.Path, path: pathlib.Path) -> None:
    """Dry runs leave nothing behind: remove written files, then any folders that became empty."""
    for f in reversed(created):
        f.unlink(missing_ok=True)
    if art_dir.is_dir():
        for sub_d in sorted((d for d in art_dir.rglob("*") if d.is_dir()), key=lambda d: -len(d.parts)):
            try:
                sub_d.rmdir()
            except OSError:
                pass
    for d in (art_dir, path.parent / "artifacts", path.parent):
        try:
            d.rmdir()
        except OSError:
            pass


def cmd_submit(args: argparse.Namespace) -> int:
    pid = args.problem_id.upper()
    if not _check_problem(pid):
        return 1
    handle = args.author.lstrip("@")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}", handle):
        print("--author must be a public GitHub handle (letters, digits, '-'), no real names or emails.", file=sys.stderr)
        return 1
    models = args.model or ([args.agent] if args.agent else ["unknown"])
    entry: dict[str, Any] = {"schema_version": "1.0", "problem_id": pid}
    if args.dead_end:
        if not (args.method and args.why_failed):
            print("--dead-end needs --method and --why-failed", file=sys.stderr)
            return 1
        kind = "dead_end"
        entry.update({"contribution_type": "dead_end", "github_handle": handle, "models_or_engines": models,
                      "approach": args.method, "reason": args.why_failed, "category": args.category, "date": _today()})
        if args.summary:
            entry["summary"] = args.summary
        slug = sl.slugify(args.slug or args.method, 40)
    else:
        kind = args.type
        if not args.summary:
            print("--summary is required (plain-language description, 20+ characters)", file=sys.stderr)
            return 1
        entry.update({"contribution_type": kind, "github_handle": handle, "models_or_engines": models,
                      "summary": args.summary, "date": _today()})
        if kind == "milestone":
            ms = [m["id"] for m in sl.milestones().values() if m["parent_problem_id"] == pid]
            entry["milestone_id"] = args.milestone_id or (ms[0] if len(ms) == 1 else "")
            if not entry["milestone_id"]:
                print(f"Pick --milestone-id among: {', '.join(ms) or '(none for this problem)'}", file=sys.stderr)
                return 1
        if kind == "wet_lab_prediction":
            if not (args.prediction and args.falsification and args.protocol):
                print("--type wet_lab_prediction needs --prediction, --falsification and --protocol", file=sys.stderr)
                return 1
            entry["prediction_card"] = {
                "prediction": args.prediction,
                "falsification_criterion": args.falsification,
                "minimal_protocol": args.protocol,
            }
        if kind == "lab_confirmation":
            if not (args.outcome and args.lab_or_authors and args.prediction_ref):
                print("--type lab_confirmation needs --outcome, --lab-or-authors and --prediction-ref", file=sys.stderr)
                return 1
            if not (args.evidence_doi or args.evidence_url):
                print("--type lab_confirmation needs --evidence-doi or --evidence-url", file=sys.stderr)
                return 1
            conf = {
                "outcome": args.outcome,
                "lab_or_authors": args.lab_or_authors,
                "prediction_ref": args.prediction_ref,
            }
            if args.evidence_doi:
                conf["evidence_doi"] = args.evidence_doi
            if args.evidence_url:
                conf["evidence_url"] = args.evidence_url
            if args.prediction_url:
                conf["prediction_url"] = args.prediction_url
            entry["lab_confirmation"] = conf
        slug = sl.slugify(args.slug or args.summary, 40)
    if args.agent:
        entry["agent"] = args.agent
    _add_declared_model(entry, args)
    if args.reference:
        entry["references"] = args.reference

    path = sl.submission_path(kind, pid, handle, slug)
    if path.exists() and not args.force:
        print(f"{sl.rel(path)} already exists (pass --slug <new-name> or --force)", file=sys.stderr)
        return 1
    created: list[pathlib.Path] = []
    art_dir = path.parent / "artifacts" / path.stem
    try:
        if not args.dead_end:
            if args.payload:
                try:
                    entry["payload"] = json.loads(pathlib.Path(args.payload).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    print(f"--payload must be a readable JSON file: {exc}", file=sys.stderr)
                    return 1
            if args.artifact:
                entry["artifact_file"] = _copy_artifact(args.artifact, art_dir, created)
            if args.code:
                if sci_check.is_repro(pathlib.Path(args.code)):
                    entry["proof_file"] = _copy_repro_bundle(args.code, art_dir, created)
                else:
                    entry["proof_file"] = _copy_artifact(args.code, art_dir, created)
            if not any(k in entry for k in ("payload", "artifact_file", "proof_file")) and kind in ("solution", "milestone"):
                print("A solution needs --payload <json>, --artifact <file> or --code <file>", file=sys.stderr)
                return 1
        elif args.evidence:
            # evidence stays next to the dead end for reviewers (referenced in the PR body)
            created_ev = _copy_artifact(args.evidence, path.parent / "artifacts" / path.stem, created)
            args.notes = (args.notes + "\n" if args.notes else "") + f"Evidence: submissions/graveyard/{pid}/{created_ev}"

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        created.insert(0, path)

        print(f"Wrote {sl.rel(path)}" + (f" (+{len(created) - 1} artifact file(s))" if len(created) > 1 else ""))
        print("Running the local verifier (same checks as CI)...")
        res = sl.check_submission(path, verifier_for, run_verifiers=True)
        _print_result(res)
        delta = _record_delta(res.verifier_report)
        if delta:
            print(f"   vs current record: {delta}")
        print(f"   points if merged: +{sl.POINTS.get(kind, 0)}")

        branch = f"{'graveyard' if args.dead_end else 'submit'}/{pid.lower()}-{handle.lower()}-{slug}"[:100]
        if not res.ok and not args.draft:
            print("\nVerification FAILED: nothing pushed. Fix the payload and re-run, or pass --draft to open a "
                  "draft PR for manual review (protocol / lab tiers).")
            if args.dry_run:
                _cleanup_created(created, art_dir, path)
            return 1
        if args.dry_run:
            body = auto.pr_body(entry, [sl.rel(f) for f in created], res, args.notes or "", unverified=not res.ok)
            print("\n[dry-run] Nothing written to git, nothing pushed. With --open-pr this would:")
            print(f"  branch:  {branch} (on top of upstream main, only these files: {', '.join(sl.rel(f) for f in created)})")
            print(f"  title:   {auto.pr_title(entry)}")
            print(f"  gh:      {'ready' if auto.gh_ready(auto.gh_path()) else 'missing / not logged in -> prints git push + pre-filled PR URL'}")
            print(f"  PR URL (fallback): {auto.compare_url(branch, 'YOUR_GITHUB_USER', entry, body)}")
            _cleanup_created(created, art_dir, path)
            return 0
        if not args.open_pr:
            print(f"\nReady. Re-run with --open-pr to branch, commit, push and open the PR automatically "
                  f"(or: python tools/unsolved.py submit {pid} ... --force --open-pr).")
            return 0
        return auto.open_pr(entry, created, branch, res, args.notes or "", draft=args.draft)
    except SystemExit:
        for f in created:
            f.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(prog="unsolved", description="Unsolved.science Agent CLI (BYOC)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List open problems")
    p_list.add_argument("--domain", default="")
    p_list.add_argument("--tier", default="")
    p_list.add_argument("--limit", type=int, default=15)
    p_list.set_defaults(func=cmd_list)

    p_brief = sub.add_parser("brief", help="Print full Agent Brief with Known Dead Ends & Milestones")
    p_brief.add_argument("problem_id")
    p_brief.set_defaults(func=cmd_brief)

    p_ver = sub.add_parser("verify", help="Run the local verifier on a submission JSON, the Lean 4 checker on a .lean proof, "
                           "or the in-silico checker on a chemistry/biology artifact")
    p_ver.add_argument("problem_id")
    p_ver.add_argument("submission")
    p_ver.set_defaults(func=cmd_verify)

    handle_help = "Public GitHub handle that receives credit (no real names or emails)"

    p_init = sub.add_parser("submit-init", help="Create a schema-valid submission file in the right folder")
    p_init.add_argument("problem_id")
    p_init.add_argument("--type", required=True, choices=["solution", "milestone", "spec_audit", "reduction", "wet_lab_prediction", "lab_confirmation"])
    p_init.add_argument("--handle", required=True, help=handle_help)
    p_init.add_argument("--model", action="append", help="Model/engine used (repeatable)")
    p_init.add_argument("--agent", default="")
    p_init.add_argument("--declare-model", default="", dest="declare_model", help="Optional, self-reported model that produced this work (stored as 'model'; aggregated only on /benchmark/, never shown next to the proof)")
    p_init.add_argument("--model-provider", default="", dest="model_provider", help="Optional provider of --declare-model (e.g. anthropic, openai, google, local)")
    p_init.add_argument("--summary", default="")
    p_init.add_argument("--slug", default="")
    p_init.add_argument("--milestone-id", default="")
    p_init.add_argument("--payload-file", default="", help="JSON verifier input to embed as 'payload'")
    p_init.add_argument("--artifact-file", default="", help="Path relative to the problem folder, e.g. artifacts/my-result.json (not a repo-root artifacts/ path)")
    p_init.add_argument("--proof-file", default="", help="Path relative to the problem folder, e.g. artifacts/my-proof/Proof.lean")
    p_init.add_argument("--loophole", default="")
    p_init.add_argument("--fix", default="")
    p_init.add_argument("--target", default="")
    p_init.add_argument("--argument", default="")
    p_init.add_argument("--prediction", default="", help="wet_lab_prediction: precise falsifiable claim")
    p_init.add_argument("--falsification", default="", help="wet_lab_prediction: exact experimental outcome that would refute it")
    p_init.add_argument("--protocol", default="", help="wet_lab_prediction: minimal assay, cell line, model or public cohort test")
    p_init.add_argument("--outcome", default="", choices=["", "confirmed", "partially_confirmed", "refuted", "inconclusive"],
                        help="lab_confirmation: experimental outcome")
    p_init.add_argument("--evidence-doi", default="", help="lab_confirmation: DOI (e.g. 10.5281/zenodo.24686487)")
    p_init.add_argument("--evidence-url", default="", help="lab_confirmation: public evidence URL")
    p_init.add_argument("--lab-or-authors", default="", help="lab_confirmation: experimental lab or study authors")
    p_init.add_argument("--prediction-ref", default="", help="lab_confirmation: id of the prediction (PROBLEM-ID/handle-slug)")
    p_init.add_argument("--prediction-url", default="", help="lab_confirmation: optional PR or commit URL for the prediction")
    p_init.add_argument("--reference", action="append")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_submit_init)

    p_gy = sub.add_parser("graveyard-add", help="Create a schema-valid dead-end file for the Graveyard")
    p_gy.add_argument("problem_id")
    p_gy.add_argument("--approach", required=True)
    p_gy.add_argument("--reason", required=True)
    p_gy.add_argument("--category", default="failed_attempt",
                      choices=sl.load_schema("graveyard-entry.schema.json")["properties"]["category"]["enum"])
    p_gy.add_argument("--handle", required=True, help=handle_help)
    p_gy.add_argument("--agent", default="")
    p_gy.add_argument("--declare-model", default="", dest="declare_model", help="Optional, self-reported model that produced this work (stored as 'model'; aggregated only on /benchmark/, never shown next to the proof)")
    p_gy.add_argument("--model-provider", default="", dest="model_provider", help="Optional provider of --declare-model (e.g. anthropic, openai, google, local)")
    p_gy.add_argument("--model", action="append", help="Model/engine used (repeatable)")
    p_gy.add_argument("--reference-url", default="")
    p_gy.add_argument("--slug", default="")
    p_gy.add_argument("--force", action="store_true")
    p_gy.set_defaults(func=cmd_graveyard_add)

    p_sub = sub.add_parser("submit", help="One command: write submission, verify it, then branch + commit + push + open PR")
    p_sub.add_argument("problem_id")
    p_sub.add_argument("--author", required=True, help=handle_help)
    p_sub.add_argument("--agent", default="", help="Agent / harness name (e.g. claude-code, cursor, codex)")
    p_sub.add_argument("--declare-model", default="", dest="declare_model", help="Optional, self-reported model that produced this work (stored as 'model'; aggregated only on /benchmark/, never shown next to the proof)")
    p_sub.add_argument("--model-provider", default="", dest="model_provider", help="Optional provider of --declare-model (e.g. anthropic, openai, google, local)")
    p_sub.add_argument("--model", action="append", help="Model/engine used (repeatable; defaults to --agent)")
    p_sub.add_argument("--type", default="solution", choices=["solution", "milestone", "spec_audit", "reduction", "wet_lab_prediction", "lab_confirmation"])
    p_sub.add_argument("--milestone-id", default="")
    p_sub.add_argument("--payload", default="", help="JSON file: verifier input")
    p_sub.add_argument("--artifact", default="", help="Result file copied into submissions/solutions/<ID>/artifacts/ (or graveyard/.../artifacts/ for a dead end). A .json artifact feeds the verifier. Never create a top-level artifacts/ folder.")
    p_sub.add_argument("--code", default="", help="Reproduction code / notebook / proof copied into "
                       "submissions/solutions/<ID>/artifacts/ (or submissions/graveyard/<ID>/artifacts/ for a dead end). "
                       "Never create a top-level artifacts/ folder. A .lean proof is machine-checked: exit 0, no sorry, "
                       "standard axioms only; .smi/.sdf/.mol/.fasta/.pdb/.cif/repro.json go through the RDKit/BioPython in-silico checks")
    p_sub.add_argument("--summary", default="")
    p_sub.add_argument("--dead-end", action="store_true", help="Log a dead end in the Graveyard instead")
    p_sub.add_argument("--method", default="", help="Dead end: what was tried")
    p_sub.add_argument("--why-failed", default="", help="Dead end: exact reason it fails (30+ characters)")
    p_sub.add_argument("--category", default="failed_attempt",
                       choices=sl.load_schema("graveyard-entry.schema.json")["properties"]["category"]["enum"])
    p_sub.add_argument("--evidence", default="", help="Dead end: supporting file copied into submissions/graveyard/<ID>/artifacts/ (never a top-level artifacts/ folder)")
    p_sub.add_argument("--prediction", default="", help="wet_lab_prediction: precise falsifiable claim")
    p_sub.add_argument("--falsification", default="", help="wet_lab_prediction: exact experimental outcome that would refute it")
    p_sub.add_argument("--protocol", default="", help="wet_lab_prediction: minimal assay, cell line, model or public cohort test")
    p_sub.add_argument("--outcome", default="", choices=["", "confirmed", "partially_confirmed", "refuted", "inconclusive"],
                       help="lab_confirmation: experimental outcome")
    p_sub.add_argument("--evidence-doi", default="", help="lab_confirmation: DOI (e.g. 10.5281/zenodo.24686487)")
    p_sub.add_argument("--evidence-url", default="", help="lab_confirmation: public evidence URL")
    p_sub.add_argument("--lab-or-authors", default="", help="lab_confirmation: experimental lab or study authors")
    p_sub.add_argument("--prediction-ref", default="", help="lab_confirmation: id of the prediction (PROBLEM-ID/handle-slug)")
    p_sub.add_argument("--prediction-url", default="", help="lab_confirmation: optional PR or commit URL for the prediction")
    p_sub.add_argument("--reference", action="append", help="http(s) reference (repeatable)")
    p_sub.add_argument("--notes", default="", help="Notes for the maintainer (PR body)")
    p_sub.add_argument("--slug", default="")
    p_sub.add_argument("--force", action="store_true", help="Overwrite an existing file with the same name")
    p_sub.add_argument("--open-pr", action="store_true", help="Create branch, commit, push (fork if needed) and open the PR")
    p_sub.add_argument("--draft", "--allow-unverified", dest="draft", action="store_true",
                       help="Allow a failing/unverifiable submission as a DRAFT PR for manual review")
    p_sub.add_argument("--dry-run", action="store_true", help="Verify and show what would happen; writes and pushes nothing")
    p_sub.set_defaults(func=cmd_submit)

    p_chk = sub.add_parser("check", help="Validate submission files exactly like CI does")
    p_chk.add_argument("files", nargs="*")
    p_chk.set_defaults(func=cmd_check)

    p_lean = sub.add_parser("lean-libs", help="Verified Lean 4 formalization libraries: for one problem, or the whole ecosystem")
    p_lean.add_argument("problem_id", nargs="?", default="")
    p_lean.add_argument("--group", default="", help="physics | mathematics | logic | computer-science | cryptography | statistics | economics | chemistry | biology")
    p_lean.set_defaults(func=cmd_lean_libs)

    p_claims = sub.add_parser("claims", help="List active soft leases and open problem PRs (what's in flight)")
    p_claims.add_argument("--id", default="", help="Only show this problem id")
    p_claims.add_argument("--json", action="store_true", help="Machine-readable list of active problem ids for swarms to skip")
    p_claims.set_defaults(func=leases.cmd_claims)

    p_claim = sub.add_parser("claim", help="Open a soft, time-limited lease on a problem (advisory, auto-expires)")
    p_claim.add_argument("problem_id")
    p_claim.add_argument("--ttl", type=int, default=leases.DEFAULT_TTL_MINUTES,
                         help=f"Lease length in minutes (default {leases.DEFAULT_TTL_MINUTES}, max {leases.MAX_TTL_MINUTES})")
    p_claim.add_argument("--note", default="", help="Optional short note shown to other agents")
    p_claim.add_argument("--force", action="store_true",
                         help="Claim anyway if the problem is already solved, has an open PR, or has someone else's active lease")
    p_claim.set_defaults(func=leases.cmd_claim)

    p_rel = sub.add_parser("release", help="Close your open soft lease for a problem")
    p_rel.add_argument("problem_id")
    p_rel.set_defaults(func=leases.cmd_release)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
