#!/usr/bin/env python3
"""Shared, dependency-free helpers for contributor submissions.

Used by tools/unsolved.py (submit-init, graveyard-add, check),
scripts/verify_submissions.py (CI) and scripts/build_community.py (leaderboard).

Layout (see submissions/README.md):
  submissions/solutions/<PROBLEM-ID>/<handle>-<slug>.json   solution | milestone | spec_audit | reduction | wet_lab_prediction | lab_confirmation
  submissions/graveyard/<PROBLEM-ID>/<handle>-<slug>.json   dead_end
  submissions/{solutions,graveyard}/<PROBLEM-ID>/artifacts/...  optional proofs/scripts (never a top-level artifacts/ folder)
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB_DATA = ROOT / "web" / "data"
SUBMISSIONS = ROOT / "submissions"
SOLUTIONS_DIR = SUBMISSIONS / "solutions"
GRAVEYARD_DIR = SUBMISSIONS / "graveyard"
SCHEMAS = ROOT / "schemas"

POINTS = {
    "solution": 500,
    "milestone": 150,
    "lab_confirmation": 150,
    "wet_lab_prediction": 80,
    "spec_audit": 50,
    "reduction": 40,
    "cell_response_prediction": 30,
    "dead_end": 20,
    "replication": 40,
}
EMPIRICAL_TYPES = frozenset({"wet_lab_prediction", "cell_response_prediction", "lab_confirmation"})
EMPIRICAL_STATUSES = (
    "open",
    "computational_candidates",
    "wet_lab_ready",
    "experimentally_confirmed",
    "experimentally_refuted",
)
CONFIRMATION_OUTCOMES = ("confirmed", "partially_confirmed", "refuted", "inconclusive")
OUTCOME_LABEL = {
    "confirmed": "Confirmed",
    "partially_confirmed": "Partially confirmed",
    "refuted": "Refuted",
    "inconclusive": "Inconclusive",
}

# Canonical evidence ladder ordered from strongest formal evidence to open,
# plus external resolutions tracked outside platform scoring.
EVIDENCE_LADDER = (
    "machine_checked_solution",
    "machine_checked_partial",
    "formalized_known_result",
    "milestone",
    "claimed_unverified",
    "open",
    "resolved_elsewhere",
)
EVIDENCE_LABELS = {
    "machine_checked_solution": "Machine-checked solution",
    "machine_checked_partial": "Machine-checked partial",
    "formalized_known_result": "Formalized known result",
    "milestone": "Milestone",
    "claimed_unverified": "Claimed (unverified)",
    "open": "Open",
    "resolved_elsewhere": "Resolved elsewhere",
}


def evidence_level_for(
    data: dict[str, Any],
    kind: str | None = None,
    report: dict[str, Any] | None = None,
) -> str:
    """Return the canonical evidence-ladder level for a single submission."""
    triage = data.get("triage") if isinstance(data.get("triage"), dict) else None
    triage_status = str((triage or {}).get("status") or "").strip()
    claim_type = str((report or {}).get("claim_type") or triage_status).strip()
    checked = kind in ("lean4", "machine")

    if triage_status == "formalized_known_result":
        return "formalized_known_result"
    if triage_status in ("supporting_lemmas", "partial_progress"):
        return "machine_checked_partial" if checked else "claimed_unverified"
    if claim_type == "dev_set_benchmark":
        return "milestone"
    if triage_status in ("claimed_unverified", "retracted"):
        return "claimed_unverified"

    ctype = data.get("contribution_type")
    if ctype == "solution":
        return "machine_checked_solution" if checked else "claimed_unverified"
    if ctype == "milestone":
        return "milestone"
    return "open"


NOVELTY_CUTOVER_DATE = "2026-12-02"
NOVELTY_REQUIRED_TYPES = frozenset({"solution", "milestone", "reduction"})
IMPACT_REQUIRED_TYPES = frozenset({"solution", "milestone", "reduction", "cell_response_prediction"})
HONEST_SIZES = ("ant", "brick", "wall", "landmark")
_IMPACT_OVERCLAIM_RE = re.compile(
    r"\b(?:solved|breakthrough|cures?|first\s+ever|guaranteed\s+to|proves?\s+forever)\b",
    re.I,
)
_POSSIBILITY_RE = re.compile(
    r"\b(?:could|may|might|would|potential(?:ly)?|if\s+extended|if\s+repeated|if\s+scaled|can\s+help|opens?\s+a\s+path)\b",
    re.I,
)
_PROMISE_RE = re.compile(
    r"\b(?:will\s+cure|will\s+solve\s+all|guarantees?\s+that|definitely\s+will|proves?\s+clinical)\b",
    re.I,
)
NOVELTY_CLASSES = (
    "record_improvement",
    "new_result",
    "contested_claim_check",
    "special_case",
    "reproduction",
    "known_reformalization",
    "assumed_core_step",
    "unlabeled",
)
NOVELTY_CLAIM_DELTA_REQUIRED = frozenset({"new_result", "record_improvement", "contested_claim_check"})
DEFAULT_NOVELTY_MULTIPLIERS: dict[str, float] = {
    "record_improvement": 1.5,
    "new_result": 1.0,
    "contested_claim_check": 0.8,
    "special_case": 0.1,
    "reproduction": 0.0,
    "known_reformalization": 0.0,
    "assumed_core_step": 0.0,
    "unlabeled": 1.0,
}
NOVELTY_LABELS: dict[str, str] = {
    "record_improvement": "Beats the record",
    "new_result": "New result",
    "contested_claim_check": "Checks a disputed claim",
    "special_case": "Small case",
    "reproduction": "Reproduction",
    "known_reformalization": "Known result, re-checked",
    "assumed_core_step": "Assumes the hard step",
    "unlabeled": "Unlabeled (pre-cutover)",
}
NOVELTY_OVERRIDES_PATH = SUBMISSIONS / "triage" / "novelty_overrides.json"
_TEMPLATE_ONLY_SPEC_RE = re.compile(
    r"(?:duplicate-of-a01|peer-reviewed open frontier|template statement|missing statement|statement_status\s*=\s*missing)",
    re.I,
)


def load_novelty_multipliers(path: pathlib.Path | None = None) -> dict[str, float]:
    """Load novelty multipliers from web/data/tiers.json (single config)."""
    target = path or (WEB_DATA / "tiers.json")
    out = dict(DEFAULT_NOVELTY_MULTIPLIERS)
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            nm = raw.get("novelty_multipliers") if isinstance(raw, dict) else None
            if isinstance(nm, dict):
                for cls, cfg in nm.items():
                    if isinstance(cfg, dict) and isinstance(cfg.get("multiplier"), (int, float)):
                        out[str(cls)] = float(cfg["multiplier"])
                    elif isinstance(cfg, (int, float)):
                        out[str(cls)] = float(cfg)
        except (OSError, json.JSONDecodeError):
            pass
    return out


def load_novelty_overrides(path: pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    """Load reversible maintainer novelty overrides keyed by posix submission_path."""
    target = path or NOVELTY_OVERRIDES_PATH
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    rows = raw.get("overrides") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("submission_path"), str) and row["submission_path"].strip():
            out[_posix(row["submission_path"])] = row
    return out


def is_template_only_spec_audit(data: dict[str, Any]) -> bool:
    """True when a spec_audit is marked duplicate-of-A01 (template-only finding, 0 pts per #3640)."""
    if data.get("contribution_type") != "spec_audit":
        return False
    triage = data.get("triage") if isinstance(data.get("triage"), dict) else {}
    if str(triage.get("status") or "").strip().lower() == "duplicate-of-a01":
        return True
    if str(triage.get("label") or "").strip().lower() == "duplicate-of-a01":
        return True
    if str(data.get("duplicate_of") or "").strip().upper() == "A01":
        return True
    return False


def _special_case_is_zero(
    data: dict[str, Any] | None,
    report: dict[str, Any] | None,
    problem: dict[str, Any] | None,
) -> bool:
    """True when a special_case earns 0: already in literature, or toy_risk below known frontier."""
    d = data or {}
    triage = d.get("triage") if isinstance(d.get("triage"), dict) else {}
    if triage.get("status") == "formalized_known_result":
        return True
    nov = d.get("novelty") if isinstance(d.get("novelty"), dict) else {}
    for item in nov.get("prior_art") or []:
        if isinstance(item, dict) and item.get("relation") == "same_result":
            return True
    if isinstance(problem, dict) and problem.get("toy_risk"):
        rec = (report or {}).get("record_status")
        if rec != "new_record":
            return True
    return False


def resolve_novelty_class(
    data: dict[str, Any],
    report: dict[str, Any] | None = None,
    override: dict[str, Any] | None = None,
    problem: dict[str, Any] | None = None,
) -> str:
    """Determine the effective novelty class for a submission.

    Machine verifier outcomes and reversible maintainer overrides take precedence
    over self-declared novelty classes.
    """
    if isinstance(override, dict) and override.get("class") in NOVELTY_CLASSES:
        return str(override["class"])

    rec = (report or {}).get("record_status") if isinstance(report, dict) else None
    claim_type = (report or {}).get("claim_type") if isinstance(report, dict) else None
    if rec == "matches_best_known":
        return "reproduction"
    if rec == "new_record":
        return "record_improvement"

    triage = data.get("triage") if isinstance(data.get("triage"), dict) else {}
    tstatus = str(triage.get("status") or "").strip()
    if tstatus == "assumed_core_step":
        return "assumed_core_step"
    if tstatus == "formalized_known_result":
        return "known_reformalization"
    if tstatus == "dev_set_benchmark" or claim_type == "dev_set_benchmark":
        return "reproduction"

    nov = data.get("novelty") if isinstance(data.get("novelty"), dict) else None
    declared = str(nov.get("class") or "").strip() if nov else ""
    if declared in NOVELTY_CLASSES:
        if declared == "record_improvement" and rec != "new_record":
            # record_improvement is machine-checked only; cannot be self-declared
            return "new_result"
        if tstatus in ("supporting_lemmas", "partial_progress") and declared == "new_result":
            return "special_case"
        return declared

    if tstatus in ("supporting_lemmas", "partial_progress"):
        return "special_case"
    return "unlabeled"


def novelty_multiplier_for(
    novelty_class: str,
    data: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    problem: dict[str, Any] | None = None,
    multipliers: dict[str, float] | None = None,
    override: dict[str, Any] | None = None,
) -> float:
    """Return the effective novelty multiplier for a resolved novelty class."""
    table = multipliers if multipliers is not None else load_novelty_multipliers()
    cls = str(novelty_class or "unlabeled")
    if cls == "record_improvement":
        rec = (report or {}).get("record_status") if isinstance(report, dict) else None
        is_override_approved = isinstance(override, dict) and override.get("class") == "record_improvement"
        if rec != "new_record" and not is_override_approved:
            return float(table.get("new_result", 1.0))
        return float(table.get("record_improvement", 1.5))
    if cls == "contested_claim_check":
        nov = (data or {}).get("novelty") if isinstance((data or {}).get("novelty"), dict) else {}
        cc = nov.get("contested_claim") if isinstance(nov.get("contested_claim"), dict) else {}
        has_citation = bool(str(cc.get("ref") or "").strip() and str(cc.get("why_contested") or "").strip())
        is_override_approved = isinstance(override, dict) and override.get("class") == "contested_claim_check"
        if not has_citation and not is_override_approved:
            return 0.0
        return float(table.get("contested_claim_check", 0.8))
    if cls == "special_case":
        if _special_case_is_zero(data, report, problem):
            return 0.0
        return float(table.get("special_case", 0.1))
    return float(table.get(cls, 1.0))


def check_novelty_fields(
    data: dict[str, Any],
    report: dict[str, Any] | None = None,
) -> list[str]:
    """Validate novelty presence (for submissions >= cutover) and internal consistency."""
    errs: list[str] = []
    ctype = str(data.get("contribution_type") or "")
    date_str = str(data.get("date") or "")
    nov = data.get("novelty") if isinstance(data.get("novelty"), dict) else None

    if ctype in NOVELTY_REQUIRED_TYPES and date_str >= NOVELTY_CUTOVER_DATE and nov is None:
        errs.append(
            f"missing required 'novelty' object for {ctype} dated >= {NOVELTY_CUTOVER_DATE} "
            "(declare novelty.class, searched sources, and claim_delta; see docs/novelty.md)"
        )
        return errs

    if nov is None:
        return errs

    cls = str(nov.get("class") or "").strip()
    if cls in NOVELTY_CLAIM_DELTA_REQUIRED and not str(nov.get("claim_delta") or "").strip():
        errs.append(f"novelty.claim_delta is required when novelty.class is '{cls}'")
    if cls == "contested_claim_check":
        cc = nov.get("contested_claim") if isinstance(nov.get("contested_claim"), dict) else None
        if not cc or not str(cc.get("ref") or "").strip() or not str(cc.get("why_contested") or "").strip():
            errs.append("novelty.contested_claim (ref and why_contested) is required for contested_claim_check")

    rec = (report or {}).get("record_status") if isinstance(report, dict) else None
    if rec == "matches_best_known" and cls in ("new_result", "record_improvement"):
        errs.append(
            "verifier reported record_status='matches_best_known': novelty.class must be 'reproduction' (0 points), "
            f"not '{cls}'"
        )
    if cls == "record_improvement" and isinstance(report, dict) and rec is not None and rec != "new_record":
        errs.append(
            f"novelty.class='record_improvement' requires machine record_status='new_record' (got '{rec}')"
        )
    return errs


def check_impact_fields(
    data: dict[str, Any],
    report: dict[str, Any] | None = None,
    tier_rank: int = 1,
) -> list[str]:
    """Validate plain-language impact block (required from cutover date for discovery/empirical types)."""
    errs: list[str] = []
    ctype = str(data.get("contribution_type") or "")
    date_str = str(data.get("date") or "")
    imp = data.get("impact") if isinstance(data.get("impact"), dict) else None

    if ctype in IMPACT_REQUIRED_TYPES and date_str >= NOVELTY_CUTOVER_DATE and imp is None:
        errs.append(
            f"missing required 'impact' object for {ctype} dated >= {NOVELTY_CUTOVER_DATE} "
            "(include what, why_it_matters, honest_size, honest_size_reason, if_scaled, limits)"
        )
        return errs
    if imp is None:
        return errs

    limits_map = {
        "what": 280,
        "why_it_matters": 400,
        "honest_size_reason": 240,
        "if_scaled": 400,
        "limits": 300,
    }
    for k, max_len in limits_map.items():
        val = str(imp.get(k) or "").strip()
        if not val:
            errs.append(f"impact.{k} must be non-empty")
        elif len(val) > max_len:
            errs.append(f"impact.{k} exceeds {max_len} characters (got {len(val)})")

    if imp.get("honest_size") not in HONEST_SIZES:
        errs.append(f"impact.honest_size must be one of {list(HONEST_SIZES)}")

    # Reuse OVERCLAIM_RE from scripts/compute_tiers.py + explicit forbidden words
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import compute_tiers as ct  # noqa: E402

    nov_cls = resolve_novelty_class(data, report=report)
    allow_strong_claim = tier_rank >= 4 and nov_cls in ("new_result", "record_improvement")
    check_text = " ".join(str(imp.get(k) or "") for k in ("what", "why_it_matters", "honest_size_reason", "if_scaled"))
    if ct.OVERCLAIM_RE.search(check_text) and not allow_strong_claim:
        errs.append("impact contains overstated claim phrasing (reused OVERCLAIM_RE) not supported by class/tier")
    m_over = _IMPACT_OVERCLAIM_RE.search(check_text)
    if m_over and not allow_strong_claim:
        errs.append(
            f"impact contains disallowed overclaim term {m_over.group(0)!r} "
            "(avoid 'solved', 'breakthrough', 'cures', 'first ever' unless confirmed at T4+)"
        )

    # Possibility phrasing check on if_scaled
    if_scaled = str(imp.get("if_scaled") or "").strip()
    if if_scaled:
        if _PROMISE_RE.search(if_scaled):
            errs.append("impact.if_scaled must be phrased as a possibility, not a guaranteed promise")
        elif not _POSSIBILITY_RE.search(if_scaled):
            errs.append("impact.if_scaled should use cautious possibility phrasing (e.g. 'could', 'may', 'might', 'if extended')")

    # Simple word-length readability heuristic on `what` (dependency-free)
    what = str(imp.get("what") or "").strip()
    words = re.findall(r"[A-Za-z]{2,}", what)
    if words:
        avg_len = sum(len(w) for w in words) / len(words)
        long_ratio = sum(1 for w in words if len(w) >= 13) / len(words)
        if avg_len > 9.0 or long_ratio >= 0.45:
            errs.append(
                f"impact.what is too jargon-heavy for plain-language display "
                f"(avg word length {avg_len:.1f}, long-word ratio {long_ratio:.0%}; rewrite in plain words)"
            )
    return errs


def points_for(data: dict[str, Any]) -> int:
    """Points for one merged contribution. Independent replications of an existing claim
    ("replication_of") are credited as replications, not as a second claim."""
    if is_template_only_spec_audit(data):
        return 0
    if data.get("replication_of") and data.get("contribution_type") in ("milestone", "solution"):
        return POINTS["replication"]
    return POINTS[data["contribution_type"]]
MACHINE_CHECKED_TYPES = {"solution", "milestone"}
RESERVED_HANDLES = {"unsolved-ci-reference", "reference-audit", "anonymous", "unknown"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,60}$")
MAX_FILE_BYTES = 5 * 1024 * 1024
VERIFIER_TIMEOUT_S = 300


# --------------------------------------------------------------------------- schema
def _type_ok(value: Any, t: str) -> bool:
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }.get(t, False)


def validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Minimal JSON Schema validator (the subset used in schemas/*.json)."""
    errs: list[str] = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, t) for t in types):
            return [f"{path}: expected {'/'.join(types)}"]
    if "const" in schema and value != schema["const"]:
        errs.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: must be one of {schema['enum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append(f"{path}: needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append(f"{path}: at most {schema['maxItems']} item(s)")
        if "items" in schema:
            for i, item in enumerate(value):
                errs += validate_schema(item, schema["items"], f"{path}[{i}]")
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errs.append(f"{path}: missing required field '{req}'")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                errs += validate_schema(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unknown field '{k}'")
    for sub in schema.get("allOf", []):
        errs += validate_schema(value, sub, path)
    if "anyOf" in schema and not any(not validate_schema(value, s, path) for s in schema["anyOf"]):
        alts = [", ".join(s.get("required", [])) or "?" for s in schema["anyOf"]]
        errs.append(f"{path}: needs one of: {' | '.join(alts)}")
    if "if" in schema:
        if not validate_schema(value, schema["if"], path):
            errs += validate_schema(value, schema.get("then", {}), path)
        elif "else" in schema:
            errs += validate_schema(value, schema["else"], path)
    return errs


def load_schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMAS / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- catalog
_CATALOG: dict[str, dict[str, Any]] | None = None


def load_toy_risk_map(path: pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    """Load hand-checked toy_risk + do_not warnings from seed/toy_risk_problems.json."""
    target = path or (ROOT / "seed" / "toy_risk_problems.json")
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    probs = raw.get("problems") if isinstance(raw, dict) else None
    return {str(k).upper(): dict(v) for k, v in probs.items() if isinstance(v, dict)} if isinstance(probs, dict) else {}


def catalog() -> dict[str, dict[str, Any]]:
    """All problems by id (flagship shard + every domain shard, enriched with toy_risk seed)."""
    global _CATALOG
    if _CATALOG is None:
        manifest = json.loads((WEB_DATA / "catalog_manifest.json").read_text(encoding="utf-8"))
        paths = [manifest.get("flagship_path")] + [s["path"] for s in manifest["shards"]]
        out: dict[str, dict[str, Any]] = {}
        for rel in filter(None, paths):
            p = ROOT / "web" / rel.lstrip("./")
            if p.exists():
                for item in json.loads(p.read_text(encoding="utf-8")):
                    out.setdefault(item["id"], item)
        toy_map = load_toy_risk_map()
        for pid, meta in toy_map.items():
            if pid in out:
                out[pid].setdefault("toy_risk", bool(meta.get("toy_risk")))
                if meta.get("do_not") and not out[pid].get("do_not"):
                    out[pid]["do_not"] = list(meta["do_not"])
        _CATALOG = out
    return _CATALOG


def milestones() -> dict[str, dict[str, Any]]:
    path = WEB_DATA / "milestones.json"
    return {m["id"]: m for m in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}


# --------------------------------------------------------------------------- helpers
def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].rstrip("-") or "entry")


def submission_path(kind: str, problem_id: str, handle: str, slug: str) -> pathlib.Path:
    base = GRAVEYARD_DIR if kind == "dead_end" else SOLUTIONS_DIR
    return base / problem_id / f"{handle.lower()}-{slug}.json"


def is_empirical_problem(prob: dict[str, Any] | None) -> bool:
    """True for problems whose stated verification is experimental / hybrid-lab.

    Formal Lean and exact-numeric problems stay outside this track: a computational
    result must never be treated as a wet-lab solution.
    """
    if not isinstance(prob, dict):
        return False
    ver = prob.get("verification") or {}
    return ver.get("tier") == "tier3_hybrid_lab" or ver.get("adapter") == "protocol_peer_review"


def has_complete_prediction_card(data: dict[str, Any] | None) -> bool:
    """True iff `data` includes a complete Testable Prediction Card (all 3 non-empty fields)."""
    if not isinstance(data, dict):
        return False
    card = data.get("prediction_card")
    if not isinstance(card, dict):
        return False
    return all(isinstance(card.get(k), str) and card.get(k, "").strip() for k in ("prediction", "falsification_criterion", "minimal_protocol"))


def confirmation_credit(prediction_handle: str, outcome: str, lab_or_authors: str) -> str:
    """Public co-credit line: Predicted by X · Confirmed/Refuted by Y."""
    label = OUTCOME_LABEL.get(outcome, str(outcome).replace("_", " ").title())
    pred = (prediction_handle or "").strip() or "unknown"
    lab = (lab_or_authors or "").strip() or "unknown"
    return f"Predicted by {pred} · {label} by {lab}"


def prediction_ref_path(ref: str, base: pathlib.Path | None = None) -> pathlib.Path | None:
    """Resolve a prediction_ref ('PROBLEM-ID/file-stem') to a solutions JSON path."""
    ref = str(ref or "").strip().removesuffix(".json")
    if "/" not in ref:
        return None
    pid, stem = ref.split("/", 1)
    if not pid or not stem:
        return None
    return (base or SOLUTIONS_DIR) / pid / f"{stem}.json"



def is_submission_file(path: pathlib.Path, *, submission_root: pathlib.Path | None = None) -> bool:
    """True for submissions/{solutions,graveyard}/<ID>/<file>.json (artifacts/ excluded)."""
    try:
        rel = path.resolve().relative_to((submission_root or SUBMISSIONS).resolve())
    except ValueError:
        return False
    parts = rel.parts
    return len(parts) == 3 and parts[0] in ("solutions", "graveyard") and parts[2].endswith(".json")


def all_submission_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for base in (SOLUTIONS_DIR, GRAVEYARD_DIR):
        if base.exists():
            files += [p for p in base.glob("*/*.json") if p.is_file()]
    return sorted(files)


def rel(path: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


# Repo-root `artifacts/` (and a few nearby mistakes) is the #1 Day-1 CI/review loop:
# contributors and agents drop scripts there instead of inside the submission folder.
# Paths are posix and relative to the repository root.
_STRAY_ARTIFACT_PREFIXES = (
    "artifacts/",
    "artifact/",
    "submissions/artifacts/",
    "submissions/solutions/artifacts/",
    "submissions/graveyard/artifacts/",
)
_STRAY_ARTIFACT_EXACT = frozenset(p.rstrip("/") for p in _STRAY_ARTIFACT_PREFIXES)
_PROBLEM_FOLDER_RE = re.compile(r"^submissions/(solutions|graveyard)/([^/]+)/")
_KEEP_BESIDE_JSON = frozenset({".gitkeep", "README.md"})


def _posix(path: str) -> str:
    relpath = pathlib.PurePath(path).as_posix()
    while relpath.startswith("./"):
        relpath = relpath[2:]
    return relpath


def is_disallowed_artifact_path(path: str) -> bool:
    """True if this repo-relative path is an artifact sitting outside the submission folder."""
    relpath = _posix(path)
    if relpath in _STRAY_ARTIFACT_EXACT or any(relpath.startswith(p) for p in _STRAY_ARTIFACT_PREFIXES):
        return True
    parts = relpath.split("/")
    if (
        len(parts) == 4
        and parts[0] == "submissions"
        and parts[1] in ("solutions", "graveyard")
        and parts[3] not in _KEEP_BESIDE_JSON
        and not parts[3].endswith(".json")
    ):
        return True
    return False


def submission_homes(paths: list[str]) -> list[tuple[str, str]]:
    """Unique (kind, problem_id) folders touched by a file list, in first-seen order."""
    homes: list[tuple[str, str]] = []
    for path in paths:
        m = _PROBLEM_FOLDER_RE.match(_posix(path))
        if m:
            home = (m.group(1), m.group(2))
            if home not in homes:
                homes.append(home)
    return homes


def _artifact_suffix(relpath: str) -> str:
    """The portion of a misplaced path that should be kept under .../artifacts/."""
    for prefix in _STRAY_ARTIFACT_PREFIXES:
        if relpath == prefix.rstrip("/"):
            return ""
        if relpath.startswith(prefix):
            return relpath[len(prefix):]
    parts = relpath.split("/")
    if len(parts) == 4 and parts[0] == "submissions" and parts[1] in ("solutions", "graveyard"):
        return parts[3]
    return pathlib.PurePosixPath(relpath).name


def expected_artifact_path(misplaced: str, homes: list[tuple[str, str]]) -> str | None:
    """Best-effort destination when the PR also touches a submission folder (or the filename contains an id)."""
    relpath = _posix(misplaced)
    suffix = _artifact_suffix(relpath) or pathlib.PurePosixPath(relpath).name or "<file>"
    if len(homes) == 1:
        kind, pid = homes[0]
        return f"submissions/{kind}/{pid}/artifacts/{suffix}"
    upper = relpath.upper()
    matches = [h for h in homes if h[1].upper() in upper]
    if len(matches) == 1:
        kind, pid = matches[0]
        return f"submissions/{kind}/{pid}/artifacts/{suffix}"
    ids = list(dict.fromkeys(m.upper() for m in re.findall(r"[A-Za-z]{2,6}-\d{4,}", relpath)))
    if len(ids) == 1:
        pid = ids[0]
        for kind, hpid in homes:
            if hpid.upper() == pid:
                return f"submissions/{kind}/{pid}/artifacts/{suffix}"
    return None


def artifact_layout_error(misplaced: str, expected: str | None) -> str:
    """Unambiguous, copy-pasteable rejection for a file in a disallowed artifacts/ location."""
    relpath = _posix(misplaced)
    name = pathlib.PurePosixPath(relpath).name or "<file>"
    if expected:
        dest_dir = expected.rsplit("/", 1)[0]
        return (
            f"artifact files must live inside the submission folder, not at '{relpath}'. "
            "A top-level artifacts/ directory is not allowed.\n"
            "Put it here:\n"
            f"  {expected}\n"
            "Fix (copy-paste):\n"
            f"  mkdir -p {dest_dir} && git mv {relpath} {expected}"
        )
    return (
        f"artifact files must live inside the submission folder, not at '{relpath}'. "
        "A top-level artifacts/ directory is not allowed.\n"
        "Solutions, milestones, spec audits and reductions:\n"
        f"  mkdir -p submissions/solutions/<PROBLEM-ID>/artifacts && git mv {relpath} submissions/solutions/<PROBLEM-ID>/artifacts/{name}\n"
        "Dead ends:\n"
        f"  mkdir -p submissions/graveyard/<PROBLEM-ID>/artifacts && git mv {relpath} submissions/graveyard/<PROBLEM-ID>/artifacts/{name}\n"
        f"Or let the CLI place the file: python tools/unsolved.py submit <ID> --code ./{name} --open-pr"
    )


def check_artifact_layout(paths: list[str]) -> list["Result"]:
    """Build a failing Result for every disallowed artifact path in `paths` (PR diff or working tree)."""
    homes = submission_homes(paths)
    results: list[Result] = []
    for path in paths:
        relpath = _posix(path)
        if not is_disallowed_artifact_path(relpath):
            continue
        res = Result(path=relpath)
        res.data = {"contribution_type": "misplaced_artifact"}
        res.fail(artifact_layout_error(relpath, expected_artifact_path(relpath, homes)))
        results.append(res)
    return results


def stray_artifact_paths(root: pathlib.Path | None = None) -> list[str]:
    """Working-tree scan used in full-repo mode (push to main / local verify)."""
    root = (root or ROOT).resolve()
    submissions = root / "submissions"
    solutions, graveyard = submissions / "solutions", submissions / "graveyard"
    found: list[str] = []

    def rel_to(p: pathlib.Path) -> str:
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            return str(p)

    def add(p: pathlib.Path) -> None:
        if p.is_file():
            found.append(rel_to(p))
        elif p.is_dir():
            found.extend(rel_to(q) for q in p.rglob("*") if q.is_file())

    for name in ("artifacts", "artifact"):
        add(root / name)
    add(submissions / "artifacts")
    add(solutions / "artifacts")
    add(graveyard / "artifacts")
    for base in (solutions, graveyard):
        if not base.is_dir():
            continue
        for pid_dir in base.iterdir():
            if not pid_dir.is_dir() or pid_dir.name == "artifacts":
                continue
            for child in pid_dir.iterdir():
                if child.is_file() and child.name not in _KEEP_BESIDE_JSON and not child.name.endswith(".json"):
                    found.append(rel_to(child))
    return list(dict.fromkeys(found))


# --------------------------------------------------------------------------- result
@dataclass
class Result:
    path: str
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    human_review: list[str] = field(default_factory=list)
    verifier_report: dict[str, Any] | None = None
    verifier_script: str | None = None
    verifier_sha256: str | None = None
    submission_sha256: str | None = None
    payload_sha256: str | None = None

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    @property
    def contribution_type(self) -> str:
        return self.data.get("contribution_type", "?")

    @property
    def machine_verified(self) -> bool:
        return self.ok and self.verifier_report is not None


VerifierResolver = Callable[[str], pathlib.Path | None]


def _resolve_inside(base: pathlib.Path, relpath: str) -> pathlib.Path | None:
    parts = relpath.split("/")
    if (not parts or parts[0] != "artifacts" or any(p in ("", ".", "..") for p in parts)
            or "\\" in relpath or ":" in relpath):
        return None
    target = base.resolve().joinpath(*parts)
    if target.resolve() != target or target.is_symlink():
        return None
    try:
        target.relative_to(base.resolve() / "artifacts")
    except ValueError:
        return None
    return target


def run_verifier(script: pathlib.Path, payload: Any) -> tuple[int, dict[str, Any] | None, str]:
    with tempfile.TemporaryDirectory() as td:
        inp = pathlib.Path(td) / "submission_payload.json"
        inp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script), str(inp)],
                capture_output=True, text=True, timeout=VERIFIER_TIMEOUT_S, check=False,
            )
        except subprocess.TimeoutExpired:
            return 124, None, f"verifier timed out after {VERIFIER_TIMEOUT_S}s"
    report = None
    try:
        report = json.loads(proc.stdout)
    except (json.JSONDecodeError, ValueError):
        pass
    return proc.returncode, report, (proc.stderr or proc.stdout)[-800:]


# Optional self-reported model ("model" / "model_provider"). Aggregated only (web/data/benchmark.json);
# never copied onto individual proofs, /verified entries, the graveyard or solver profiles.
MODEL_FIELDS = ("model", "model_provider")
_MODEL_HTML_RE = re.compile(r"[<>]|&(?:#[0-9]+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);|javascript:", re.IGNORECASE)


def model_field_errors(data: dict[str, Any]) -> list[str]:
    """Extra checks on the optional self-reported model fields (schema covers type and length)."""
    errs: list[str] = []
    for key in MODEL_FIELDS:
        if key not in data:
            continue
        value = data[key]
        if not isinstance(value, str):
            errs.append(f"{key} must be a plain string")
            continue
        if not value.strip():
            errs.append(f"{key} must not be blank (omit the field instead)")
        elif _MODEL_HTML_RE.search(value):
            errs.append(f"{key} must be plain text (no HTML, entities or URL schemes)")
    if "model_provider" in data and "model" not in data:
        errs.append("model_provider needs a model")
    return errs


def normalize_model(value: str) -> str:
    """Grouping key for the aggregated benchmark: case-folded, whitespace collapsed."""
    return " ".join(str(value).split()).casefold()


def declared_model(data: dict[str, Any]) -> tuple[str, str] | None:
    """(model, provider) as declared and cleaned, or None when the submission declares no model."""
    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        return None
    provider = data.get("model_provider")
    provider = " ".join(provider.split()) if isinstance(provider, str) else ""
    return " ".join(model.split()), provider


def _walk_strings(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    if isinstance(obj, str):
        return [(prefix or "$", obj)]
    if isinstance(obj, dict) and prefix != "payload":
        return [kv for k, v in obj.items() for kv in _walk_strings(v, f"{prefix}.{k}" if prefix else k)]
    if isinstance(obj, list) and not prefix.startswith("payload"):
        return [kv for i, v in enumerate(obj) for kv in _walk_strings(v, f"{prefix}[{i}]")]
    return []


_CATALOG_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "from", "this", "are", "into", "over", "open",
    "problem", "problems", "conjecture", "theorem", "proof", "peer", "reviewed", "frontier",
    "citations", "ready", "anti", "loophole", "formalization", "every", "some", "all",
    "not", "can", "does", "has", "have", "any", "show", "prove", "find", "exists", "there",
    "such", "where", "when", "which", "whose", "given", "using", "under", "between", "about",
    "non", "via", "new", "two", "one", "three",
})
_LEAN_IDENT_SKIP = frozenset({
    "theorem", "lemma", "def", "Prop", "Type", "Sort", "True", "False", "Nat", "Int", "Real",
    "forall", "exists", "where", "import", "open", "namespace", "section", "variable", "by",
})


def required_catalog_objects(prob: dict[str, Any] | None) -> list[str]:
    """Return explicit Lean catalog symbols required by a problem record, if pinned."""
    if not isinstance(prob, dict):
        return []
    explicit = prob.get("catalog_objects")
    if isinstance(explicit, list) and explicit:
        return [str(sym).strip() for sym in explicit if str(sym).strip()]
    formal = prob.get("formal_statement")
    if isinstance(formal, str) and formal.strip():
        syms: list[str] = []
        for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_.']{2,}\b", formal):
            short = tok.split(".")[-1]
            if short not in _LEAN_IDENT_SKIP and tok not in _LEAN_IDENT_SKIP and short not in syms:
                syms.append(short)
        return syms
    return []


def _check_catalog_objects(target: pathlib.Path, res: "Result", pid: str, prob: dict[str, Any] | None) -> None:
    """Verify the Lean proof references pinned catalog objects (or warn if catalog lacks a formal statement)."""
    import lean_check  # tools/lean_check.py

    try:
        code = lean_check.strip_comments_and_strings(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return
    required = required_catalog_objects(prob)
    if required:
        missing = [sym for sym in required if not re.search(rf"(?<![\w.']){re.escape(sym)}(?![\w'])", code)]
        if missing:
            res.fail(
                f"Lean proof does not reference required catalog object(s) for {pid}: "
                + ", ".join(missing[:8])
            )
        return
    if isinstance(prob, dict):
        text = " ".join([
            str(prob.get("title") or ""),
            str(prob.get("statement") or ""),
            str(prob.get("subfield") or ""),
            " ".join(str(t) for t in (prob.get("tags") or [])),
        ]).lower()
        tokens = {t for t in re.findall(r"[a-z]{4,}", text) if t not in _CATALOG_STOPWORDS}
        low_code = code.lower()
        if tokens and not any(t in low_code for t in tokens):
            res.human_review.append(
                f"Lean proof has no lexical overlap with {pid}'s catalog text (catalog lacks formal_statement): "
                "reviewer must verify the theorem matches the problem"
            )


def _check_lean_proof(target: pathlib.Path, res: "Result", pid: str, prob: dict[str, Any] | None = None) -> None:
    """Lean 4 proof gate: static scan always; full compile + axiom audit when Lean is installed.
    The authoritative compile runs in .github/workflows/lean-verify.yml on the PR."""
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import lean_check  # tools/lean_check.py

    static_only = os.environ.get("UNSOLVED_LEAN_STATIC_ONLY") == "1"
    lr = lean_check.check_file(target, static_only=static_only, soft_missing_mathlib=True)
    for e in lr.errors:
        res.fail(f"Lean proof rejected: {e}")
    if not lr.ok:
        return
    _check_catalog_objects(target, res, pid, prob)
    if not res.ok:
        return
    if lr.compiled:
        res.warnings.append(f"Lean proof compiled with exit 0, no sorry, standard axioms only ({lr.declarations} declarations)")
    else:
        res.warnings.append("Lean proof passed the static scan (no sorry/admit/axiom); full compile + axiom audit "
                            "runs in the lean-verify CI job")
    res.human_review.append(f"Lean proof: maintainer confirms the theorem statement faithfully formalizes {pid} "
                            "(a clean proof of a weaker statement is not a solution)")


def _sci_kind(target: pathlib.Path) -> str | None:
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import sci_check  # tools/sci_check.py (stdlib import; RDKit/BioPython load lazily)
    return sci_check.kind_of(target)


def _check_sci_artifact(target: pathlib.Path, res: "Result", key: str) -> None:
    """In-silico gate for chemistry / biology artifacts (RDKit, BioPython, repro manifest).
    The authoritative run is .github/workflows/chem-bio-verify.yml on the PR."""
    import sci_check

    try:
        sr = sci_check.check_file(target)
    except sci_check.MissingDependency as exc:
        if os.environ.get("UNSOLVED_REQUIRE_CHEMBIO") == "1":
            res.fail(f"{key}: in-silico check could not run: {exc}")
        else:
            res.warnings.append(f"{key}: RDKit/BioPython not installed, in-silico check skipped locally "
                                "(pip install -r tools/requirements-chembio.txt); it runs in the chem-bio-verify CI job")
        return
    for e in sr.errors[:20]:
        res.fail(f"{key} rejected by in-silico check ({sr.kind}): {e}")
    if len(sr.errors) > 20:
        res.fail(f"{key}: ... {len(sr.errors) - 20} more in-silico error(s) (run python tools/sci_check.py {rel(target)})")
    if not sr.ok:
        return
    res.warnings.append(f"{key} passed the in-silico {sr.kind} check: {json.dumps(sr.summary, ensure_ascii=False)}")
    res.warnings += [f"{key}: {w}" for w in sr.warnings[:10]]
    res.human_review.append(f"{key} ({sr.kind}): in-silico checks passed; a domain reviewer still assesses the scientific claim "
                            "(synthesis, assays, wet-lab or clinical validation are not machine-checked)")


def check_submission(
    path: pathlib.Path,
    verifier_for: VerifierResolver,
    run_verifiers: bool = True,
    *,
    submission_root: pathlib.Path | None = None,
) -> Result:
    """Validate one submission file end to end (layout, schema, catalog, verifier)."""
    res = Result(path=rel(path))
    if not is_submission_file(path, submission_root=submission_root):
        res.fail("wrong location: expected submissions/{solutions,graveyard}/<PROBLEM-ID>/<handle>-<slug>.json")
        return res
    if path.stat().st_size > MAX_FILE_BYTES:
        res.fail(f"file larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
        return res
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        res.fail(f"invalid JSON: {exc}")
        return res
    if not isinstance(data, dict):
        res.fail("top-level JSON must be an object")
        return res
    res.data = data
    res.submission_sha256 = sha256_hex(canonical_json(data))

    todo = [k for k, v in _walk_strings(data) if v.strip().upper().startswith("TODO")]
    if todo:
        res.fail(f"fill in the TODO placeholder(s): {', '.join(todo)}")
    area = path.parent.parent.name  # solutions | graveyard
    schema_name = "graveyard-entry.schema.json" if area == "graveyard" else "submission.schema.json"
    for e in validate_schema(data, load_schema(schema_name)):
        res.fail(f"schema ({schema_name}): {e}")
    for e in model_field_errors(data):
        res.fail(e)
    if not res.ok:
        return res

    pid, handle = data["problem_id"], data["github_handle"]
    if handle.lower() in RESERVED_HANDLES:
        res.fail(f"github_handle '{handle}' is reserved; use your own public GitHub handle")
    if path.parent.name != pid:
        res.fail(f"folder '{path.parent.name}' must match problem_id '{pid}'")
    prefix = handle.lower() + "-"
    if not path.stem.startswith(prefix) or not SLUG_RE.match(path.stem[len(prefix):]):
        res.fail(f"file name must be '{handle.lower()}-<slug>.json' (slug: lowercase letters, digits, dashes)")
    if pid not in catalog():
        res.fail(f"problem_id '{pid}' does not exist in the catalog")
    ctype = data["contribution_type"]
    prob = catalog().get(pid) or {}
    if ctype in ("solution", "milestone") and prob.get("status") == "solved" and (prob.get("resolution") or {}).get("type") == "external":
        res.fail(f"{pid} was already solved externally by {prob['resolution'].get('by')} ({prob['resolution'].get('date')}); "
                 "solution/milestone credit is closed. Submit a reduction, spec audit or exposition instead.")
    if ctype == "milestone":
        ms = milestones().get(data["milestone_id"])
        if not ms:
            res.fail(f"milestone_id '{data['milestone_id']}' not found in web/data/milestones.json")
        elif ms["parent_problem_id"] != pid:
            res.fail(f"milestone {ms['id']} belongs to {ms['parent_problem_id']}, not {pid}")
    if ctype == "lab_confirmation":
        conf = data.get("lab_confirmation") or {}
        pref = str(conf.get("prediction_ref") or "").strip().removesuffix(".json")
        if pref and not pref.startswith(pid + "/"):
            res.fail(f"lab_confirmation.prediction_ref must refer to a wet_lab_prediction of {pid} (got '{pref}')")
        elif pref:
            target = prediction_ref_path(pref, SOLUTIONS_DIR)
            if target is None or not target.is_file():
                stem = pref.split("/", 1)[1] if "/" in pref else pref
                res.fail(f"lab_confirmation.prediction_ref '{pref}' not found at submissions/solutions/{pid}/{stem}.json")
            else:
                try:
                    pred = json.loads(target.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    res.fail(f"lab_confirmation.prediction_ref '{pref}' is not valid JSON: {exc}")
                    pred = None
                if isinstance(pred, dict):
                    pred_type = pred.get("contribution_type")
                    if pred_type != "wet_lab_prediction" and not (
                        pred_type == "cell_response_prediction" and has_complete_prediction_card(pred)
                    ):
                        res.fail(
                            "lab_confirmation.prediction_ref must point to a wet_lab_prediction "
                            "or a cell_response_prediction carrying a complete prediction_card "
                            f"(got {pred_type!r})"
                        )
                    if pred.get("problem_id") != pid:
                        res.fail(f"lab_confirmation.prediction_ref belongs to {pred.get('problem_id')}, not {pid}")
    card_obj = data.get("prediction_card") if isinstance(data.get("prediction_card"), dict) else None
    if card_obj and card_obj.get("computational_support_ref"):
        cref = str(card_obj["computational_support_ref"]).strip().removesuffix(".json")
        if not cref.startswith(pid + "/"):
            res.fail(f"prediction_card.computational_support_ref must refer to a cell_response_prediction of {pid} (got '{cref}')")
        else:
            ctarget = prediction_ref_path(cref, SOLUTIONS_DIR)
            if ctarget is None or not ctarget.is_file():
                stem = cref.split("/", 1)[1] if "/" in cref else cref
                res.fail(f"prediction_card.computational_support_ref '{cref}' not found at submissions/solutions/{pid}/{stem}.json")
            else:
                try:
                    csup = json.loads(ctarget.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    res.fail(f"prediction_card.computational_support_ref '{cref}' is not valid JSON: {exc}")
                    csup = None
                if isinstance(csup, dict):
                    if csup.get("contribution_type") != "cell_response_prediction":
                        res.fail(
                            "prediction_card.computational_support_ref must point to a cell_response_prediction "
                            f"(got {csup.get('contribution_type')!r})"
                        )
                    if csup.get("problem_id") != pid:
                        res.fail(f"prediction_card.computational_support_ref belongs to {csup.get('problem_id')}, not {pid}")

    payload = data.get("payload")
    tensor_source = raw if pid == "CS-0001" and payload is not None else None
    payload_is_inline = payload is not None
    for key in ("artifact_file", "proof_file"):
        if key in data:
            target = _resolve_inside(path.parent, data[key])
            if target is None:
                res.fail(f"{key} must stay inside submissions/{area}/{pid}/artifacts/ (use a path relative to the problem folder, e.g. artifacts/my-proof/Proof.lean)")
            elif not target.is_file():
                res.fail(f"{key} not found: {rel(target)}")
            elif target.stat().st_size > MAX_FILE_BYTES:
                res.fail(f"{key} larger than 5 MB")
            elif key == "artifact_file" and payload is None and target.suffix == ".json":
                try:
                    source = target.read_bytes()
                    payload = json.loads(source.decode("utf-8"))
                    if pid == "CS-0001":
                        tensor_source = source
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    res.fail(f"artifact_file is not valid JSON: {exc}")
            if target is not None and target.is_file() and target.stat().st_size <= MAX_FILE_BYTES:
                if key == "proof_file" and target.suffix == ".lean":
                    _check_lean_proof(target, res, pid, prob)
                elif _sci_kind(target):
                    _check_sci_artifact(target, res, key)
                elif key == "proof_file":
                    res.human_review.append("proof_file is not machine-checked (only .lean proofs and chemistry/biology "
                                            "artifacts are): a maintainer must run/inspect it")
    if payload is not None:
        res.payload_sha256 = sha256_hex(canonical_json(payload))
    if not res.ok:
        return res

    if ctype in MACHINE_CHECKED_TYPES:
        script = verifier_for(pid)
        if script is None:
            res.human_review.append(f"no machine verifier registered for {pid}: maintainer review required")
        elif payload is None:
            res.fail(f"{pid} has a machine verifier: include the verifier input as 'payload' or a .json 'artifact_file'")
        elif run_verifiers:
            res.verifier_script = rel(script) if script.is_relative_to(ROOT) else script.name
            res.verifier_sha256 = sha256_hex(script.read_bytes())
            # Preserve decimal tokens through the verifier subprocess without
            # changing canonical payload hashes used for duplicate detection.
            if tensor_source is not None:
                exact = json.loads(tensor_source.decode("utf-8"), parse_float=str)
                payload = exact["payload"] if payload_is_inline else exact
            code, report, tail = run_verifier(script, payload)
            res.verifier_report = report
            if code != 0:
                res.fail(f"verifier rejected the payload (exit {code}): {json.dumps(report, ensure_ascii=False)[:600] if report else tail}")
            elif report is None:
                res.fail("verifier did not print a JSON report")
            elif ctype == "milestone":
                res.human_review.append(f"verifier passed; maintainer confirms the result meets {data.get('milestone_id')} criteria")
                if report.get("suspected_overfit") or report.get("claimed_distance_unverified"):
                    res.human_review.append("verifier raised a flag (see report)")
            elif ctype == "solution":
                unchecked = report.get("spec_targets_not_checked")
                if isinstance(unchecked, list) and unchecked:
                    res.fail(
                        "solution claim rejected: verifier does not check required specification target(s): "
                        + ", ".join(str(x) for x in unchecked)
                        + "; submit as a milestone instead"
                    )
                elif report.get("claim_type") == "dev_set_benchmark" or report.get("benchmark_mode") == "public_dev_set":
                    res.fail(
                        "solution claim rejected: verifier only checks a public dev-set benchmark "
                        "(holdout pending); submit as a milestone instead"
                    )
                status = report.get("record_status")
                if status is not None and status != "new_record":
                    res.fail(f"solution claims must beat the best known result (verifier says record_status='{status}'); "
                             "submit it as a milestone or keep improving")
                elif status is None and res.ok:
                    res.human_review.append("verifier checks validity only: maintainer must confirm it solves the open problem")
                for flag in ("suspected_overfit", "claimed_distance_unverified"):
                    if report.get(flag):
                        res.human_review.append(f"verifier flag: {flag}")
    elif ctype == "wet_lab_prediction":
        res.human_review.append(
            "Testable Prediction Card is schema-valid; a domain reviewer confirms the claim is specific "
            "and the minimal protocol is runnable. This is not a formal solution: computational or "
            "in-silico results never mark an empirical problem solved."
        )
    elif ctype == "cell_response_prediction":
        here = str(pathlib.Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import cell_response_check as crc  # tools/cell_response_check.py

        cr_errs, cr_notes = crc.check_cell_response(path, data)
        for e in cr_errs:
            res.fail(e)
        res.human_review.extend(cr_notes)
    elif ctype == "lab_confirmation":
        res.human_review.append(
            "Lab confirmation is schema-valid; a maintainer confirms the evidence (DOI or public URL) "
            "supports the stated outcome. The original prediction author and the experimental lab are "
            "co-credited. This does not change Lean or machine-verified 'solved' status."
        )
    else:
        res.human_review.append(f"{ctype} contributions are reviewed by a maintainer (schema + catalog checked automatically)")
    for e in check_novelty_fields(data, report=res.verifier_report):
        res.fail(e)
    for e in check_impact_fields(data, report=res.verifier_report):
        res.fail(e)
    return res
