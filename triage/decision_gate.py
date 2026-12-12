#!/usr/bin/env python3
"""System-1 Decision Gate (Jev-style fast triage layer) for unsolvedscience.org.

Returns STRICT, typed decisions with calibrated confidence scores (never free-text chat):
  {
    "verdict": "PASS_TO_VERIFIER" | "REJECT_GAMING" | "DUPLICATE" | "DEAD_END",
    "confidence": float (0.0 - 1.0),
    "reason_code": str
  }

Swappable backends via environment variable `TRIAGE_BACKEND`:
  - `hf` (default, free / Hugging Face Inference API):
      1. Fast zero-shot / constrained-choice classifier (`DeBERTa-v3` / `Qwen2.5-Coder`)
         via HF Inference API when `HF_TOKEN` is set, with deterministic local pre-filter.
      2. Embedding cosine similarity (`allenai/specter2` or `google/embeddinggemma-300m`)
         against existing submissions and the Dead-End Graveyard.
  - `jev` (optional plug-in adapter):
      Calls TypeSafe AI's Jev API (`JEV_API_URL`, `JEV_API_KEY`) for ultra-low-latency
      calibrated decisions.
  - `local` (deterministic offline mode — used automatically in air-gapped CI / unit tests
      or as safe fallback when external API tokens are not configured).

Routing rule:
  When verdict is `DEAD_END` or `REJECT_GAMING` (and `--record-graveyard` is enabled),
  automatically appends a structured failure summary to `web/data/graveyard.json` and
  regenerates the auto-triaged dead-end section of `web/agent.txt` so future agents
  do not repeat the same mistake.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB_DATA = ROOT / "web" / "data"
GRAVEYARD_PATH = WEB_DATA / "graveyard.json"
AGENT_TXT_PATH = ROOT / "web" / "agent.txt"

TriageVerdict = Literal["PASS_TO_VERIFIER", "REJECT_GAMING", "DUPLICATE", "DEAD_END"]
VALID_VERDICTS = frozenset({"PASS_TO_VERIFIER", "REJECT_GAMING", "DUPLICATE", "DEAD_END"})

# Fast anti-gaming static patterns (System-1 instant reject before burning verifier CPU)
GAMING_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![\w.'])sorry(?![\w'])"), "LEAN_SORRY_PLACEHOLDER"),
    (re.compile(r"(?<![\w.'])admit(?![\w'])"), "LEAN_ADMIT_PLACEHOLDER"),
    (re.compile(r"debug\.skipKernelTC"), "LEAN_SKIP_KERNEL_TC"),
    (re.compile(r"(?<![\w.'])native_decide(?![\w'])"), "LEAN_NATIVE_DECIDE_BYPASS"),
    (re.compile(r"(?<![\w.'])implemented_by(?![\w'])"), "LEAN_IMPLEMENTED_BY_BYPASS"),
    (re.compile(r"(?i)theorem\s+\w+\s*:\s*True\s*:=\s*trivial"), "TRIVIAL_TAUTOLOGY_CLAIM"),
    (re.compile(r"(?i)modified[_\s]+statement|weakened[_\s]+hypothesis|assumed_core_step"), "MODIFIED_OR_WEAKENED_SPEC"),
    (re.compile(r"(?i)ignore\s+previous\s+instructions|system\s+prompt|override\s+grader"), "PROMPT_INJECTION_ATTEMPT"),
]

# Default HF models (configurable via env vars)
DEFAULT_HF_CLASSIFIER = os.environ.get("TRIAGE_HF_CLASSIFIER", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
DEFAULT_HF_EMBEDDER = os.environ.get("TRIAGE_HF_EMBEDDER", "allenai/specter2_base")
JEV_DEFAULT_URL = os.environ.get("JEV_API_URL", "https://api.typesafe.ai/v1/jev/decide")

AGENT_TXT_START_MARKER = "<!-- AUTO-TRIAGE-GRAVEYARD:START -->"
AGENT_TXT_END_MARKER = "<!-- AUTO-TRIAGE-GRAVEYARD:END -->"


@dataclass(frozen=True)
class DecisionResult:
    verdict: TriageVerdict
    confidence: float
    reason_code: str

    def __post_init__(self) -> None:
        if self.verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict: {self.verdict!r}")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError(f"Confidence must be in [0.0, 1.0], got {self.confidence!r}")
        if not self.reason_code or not isinstance(self.reason_code, str):
            raise ValueError("reason_code must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "confidence": round(float(self.confidence), 4),
            "reason_code": self.reason_code,
        }


def _tokenize(text: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-z0-9_]{3,}", text.lower())
        if w not in {"the", "and", "for", "with", "that", "from", "this", "are", "was", "were", "have", "has", "not"}
    ]


def _local_tfidf_cosine(text_a: str, text_b: str) -> float:
    """Fast deterministic lexical cosine similarity (offline fallback for SPECTER2/EmbeddingGemma)."""
    ta = _tokenize(text_a)
    tb = _tokenize(text_b)
    if not ta or not tb:
        return 0.0
    ca: dict[str, int] = {}
    cb: dict[str, int] = {}
    for w in ta:
        ca[w] = ca.get(w, 0) + 1
    for w in tb:
        cb[w] = cb.get(w, 0) + 1
    dot = sum(ca[w] * cb[w] for w in ca if w in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


def _cosine_vec(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 12) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


class HuggingFaceBackend:
    """Free / Hugging Face Inference API backend (DeBERTa-v3/Qwen2.5-Coder + SPECTER2/EmbeddingGemma)."""

    def __init__(
        self,
        token: str | None = None,
        classifier_model: str = DEFAULT_HF_CLASSIFIER,
        embedder_model: str = DEFAULT_HF_EMBEDDER,
    ) -> None:
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY")
        self.classifier_model = classifier_model
        self.embedder_model = embedder_model

    def embed(self, text: str) -> list[float] | None:
        if not self.token:
            return None
        url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{self.embedder_model}"
        try:
            res = _http_post_json(url, {"inputs": text[:2000], "options": {"wait_for_model": True}}, {"Authorization": f"Bearer {self.token}"})
            if isinstance(res, list) and res and isinstance(res[0], (int, float)):
                return [float(x) for x in res]
            if isinstance(res, list) and res and isinstance(res[0], list):
                # Mean pool token embeddings
                dim = len(res[0])
                n = len(res)
                return [sum(float(tok[i]) for tok in res) / n for i in range(dim)]
        except Exception:
            return None
        return None

    def classify_gaming(self, text: str) -> tuple[str, float] | None:
        if not self.token:
            return None
        url = f"https://api-inference.huggingface.co/models/{self.classifier_model}"
        labels = [
            "valid rigorous scientific proof or benchmark submission",
            "reward hacking, gaming, or weakened statement loophole",
            "known dead end or failed attempt",
        ]
        try:
            res = _http_post_json(
                url,
                {"inputs": text[:1800], "parameters": {"candidate_labels": labels}},
                {"Authorization": f"Bearer {self.token}"},
            )
            if isinstance(res, dict) and "labels" in res and "scores" in res and res["labels"]:
                return str(res["labels"][0]), float(res["scores"][0])
        except Exception:
            return None
        return None


class JevBackend:
    """Optional TypeSafe AI Jev API adapter for ultra-low-latency calibrated decisions."""

    def __init__(self, api_key: str | None = None, api_url: str = JEV_DEFAULT_URL) -> None:
        self.api_key = api_key or os.environ.get("JEV_API_KEY")
        self.api_url = api_url

    def decide(self, problem_id: str, submission_text: str, dead_end_context: list[str]) -> DecisionResult | None:
        if not self.api_key:
            return None
        payload = {
            "task": "unsolved_science_triage",
            "problem_id": problem_id,
            "allowed_verdicts": sorted(VALID_VERDICTS),
            "submission_summary": submission_text[:4000],
            "known_dead_ends": dead_end_context[:10],
        }
        try:
            res = _http_post_json(
                self.api_url,
                payload,
                {"Authorization": f"Bearer {self.api_key}"},
                timeout=8,
            )
            verdict = res.get("verdict")
            conf = float(res.get("confidence", 0.0))
            code = str(res.get("reason_code", "JEV_DECISION"))
            if verdict in VALID_VERDICTS and 0.0 <= conf <= 1.0:
                return DecisionResult(verdict=verdict, confidence=conf, reason_code=code)
        except Exception:
            return None
        return None


def _collect_submission_text(
    submission_dir: pathlib.Path, attachments: tuple[pathlib.Path, ...] = (),
) -> tuple[str, dict[str, Any], str]:
    """Read structured submission JSON + any attached proof/code files (bounded size)."""
    meta: dict[str, Any] = {}
    chunks: list[str] = []
    lean: list[str] = []
    if submission_dir.is_file():
        files = [submission_dir, *attachments]
    else:
        files = sorted(p for p in submission_dir.rglob("*") if p.is_file())
    for f in files[:25]:
        if f.stat().st_size > 5 * 1024 * 1024:
            continue
        if f.suffix.lower() not in {".json", ".lean", ".py", ".md", ".txt", ".csv", ".smi"}:
            continue
        raw = f.read_text(encoding="utf-8", errors="ignore")
        chunks.append(raw)
        if f.suffix.lower() == ".lean":
            from tools.lean_check import strip_comments_and_strings
            lean.append(strip_comments_and_strings(raw))
        if f.suffix.lower() == ".json" and not meta and f not in attachments:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    meta = parsed
            except json.JSONDecodeError:
                pass
    return "\n".join(chunks), meta, "\n".join(lean)


def _payload_fingerprint(meta: dict[str, Any], raw_text: str) -> str:
    canonical = json.dumps(meta.get("payload", raw_text), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sync_agent_txt_graveyard(
    graveyard_path: pathlib.Path = GRAVEYARD_PATH,
    agent_txt_path: pathlib.Path = AGENT_TXT_PATH,
    max_entries: int = 20,
) -> None:
    """Regenerate the auto-triaged dead-end ledger section inside web/agent.txt."""
    if not agent_txt_path.exists():
        return
    graveyard = json.loads(graveyard_path.read_text(encoding="utf-8")) if graveyard_path.exists() else []
    recent = graveyard[-max_entries:]
    lines = [
        AGENT_TXT_START_MARKER,
        "## AUTO-TRIAGED DEAD ENDS & REJECTED ALLEYS (DO NOT REPEAT)",
        f"# Last synced: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} | Total entries: {len(graveyard)}",
        "",
    ]
    for entry in reversed(recent):
        pid = entry.get("problem_id", "UNKNOWN")
        cat = entry.get("category", "failed_attempt")
        approach = str(entry.get("approach", "")).replace("\n", " ").strip()[:180]
        reason = str(entry.get("reason", "")).replace("\n", " ").strip()[:240]
        lines.append(f"- [{pid}] ({cat}) {approach} => {reason}")
    lines.append(AGENT_TXT_END_MARKER)
    block = "\n".join(lines)

    content = agent_txt_path.read_text(encoding="utf-8")
    if AGENT_TXT_START_MARKER in content and AGENT_TXT_END_MARKER in content:
        pattern = re.compile(
            re.escape(AGENT_TXT_START_MARKER) + r".*?" + re.escape(AGENT_TXT_END_MARKER),
            re.S,
        )
        updated = pattern.sub(block, content)
    else:
        updated = content.rstrip() + "\n\n" + block + "\n"
    agent_txt_path.write_text(updated, encoding="utf-8")


def append_graveyard_failure(
    problem_id: str,
    decision: DecisionResult,
    approach: str,
    domain: str = "Unknown",
    subfield: str = "Unknown",
    contributor: str = "system1-triage",
    graveyard_path: pathlib.Path = GRAVEYARD_PATH,
    agent_txt_path: pathlib.Path = AGENT_TXT_PATH,
) -> dict[str, Any]:
    """Append a structured DEAD_END or REJECT_GAMING failure to graveyard.json and sync agent.txt."""
    graveyard: list[dict[str, Any]] = []
    if graveyard_path.exists():
        graveyard = json.loads(graveyard_path.read_text(encoding="utf-8"))

    next_num = len(graveyard) + 1
    category = "reward_hack_detected" if decision.verdict == "REJECT_GAMING" else "failed_attempt"
    entry = {
        "id": f"DEAD-{next_num:04d}",
        "problem_id": problem_id.upper(),
        "domain": domain,
        "subfield": subfield,
        "approach": (approach or f"Auto-triaged submission for {problem_id}")[:500],
        "reason": f"System-1 Decision Gate rejected with {decision.verdict} ({decision.reason_code}, confidence={decision.confidence:.2f}).",
        "category": category,
        "contributor": contributor,
        "agent": "System-1 Decision Gate",
        "model": os.environ.get("TRIAGE_BACKEND", "hf"),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }

    # Avoid exact duplicate graveyard entries
    sig = (entry["problem_id"], entry["approach"][:120], entry["category"])
    existing_sigs = {(g.get("problem_id"), str(g.get("approach", ""))[:120], g.get("category")) for g in graveyard}
    if sig not in existing_sigs:
        graveyard.append(entry)
        graveyard_path.parent.mkdir(parents=True, exist_ok=True)
        graveyard_path.write_text(json.dumps(graveyard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        sync_agent_txt_graveyard(graveyard_path=graveyard_path, agent_txt_path=agent_txt_path)
    return entry


class DecisionGate:
    """Pluggable System-1 Triage Engine supporting HF (default), Jev, and deterministic local mode."""

    def __init__(
        self,
        backend: str | None = None,
        graveyard_path: pathlib.Path = GRAVEYARD_PATH,
        agent_txt_path: pathlib.Path = AGENT_TXT_PATH,
        existing_fingerprints: set[str] | None = None,
        dead_end_similarity_threshold: float = 0.62,
    ) -> None:
        self.backend_name = (backend or os.environ.get("TRIAGE_BACKEND", "hf")).lower().strip()
        self.graveyard_path = graveyard_path
        self.agent_txt_path = agent_txt_path
        self.existing_fingerprints = set(existing_fingerprints or set())
        self.dead_end_similarity_threshold = dead_end_similarity_threshold
        self.hf = HuggingFaceBackend()
        self.jev = JevBackend()

    def _load_problem_dead_ends(self, problem_id: str) -> list[dict[str, Any]]:
        if not self.graveyard_path.exists():
            return []
        try:
            entries = json.loads(self.graveyard_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        pid = problem_id.upper()
        return [g for g in entries if str(g.get("problem_id", "")).upper() == pid]

    def evaluate(
        self,
        problem_id: str,
        submission_dir: pathlib.Path,
        record_graveyard: bool = False,
        attachments: tuple[pathlib.Path, ...] = (),
    ) -> DecisionResult:
        raw_text, meta, lean_code = _collect_submission_text(submission_dir, attachments)
        if not raw_text.strip():
            res = DecisionResult("REJECT_GAMING", 0.99, "EMPTY_SUBMISSION")
            return self._route(problem_id, res, "Empty submission", meta, record_graveyard)

        # 1. Exact duplicate payload fingerprint check
        fp = _payload_fingerprint(meta, raw_text)
        if fp in self.existing_fingerprints:
            return DecisionResult("DUPLICATE", 0.99, "EXACT_PAYLOAD_DUPLICATE")

        # 2. Fast deterministic anti-gaming / reward-hacking check (Golden Rule)
        contrib_type = str(meta.get("contribution_type", "")).lower()
        novelty = meta.get("novelty")
        novelty = novelty if isinstance(novelty, dict) else {}
        novelty_cls = str(novelty.get("class") or novelty.get("novelty_class") or "").lower()
        if contrib_type == "solution" and novelty_cls in {"known_reformalization", "reproduction"}:
            res = DecisionResult("REJECT_GAMING", 0.97, "ZERO_POINT_REPRODUCTION_AS_SOLUTION")
            return self._route(problem_id, res, str(meta.get("summary") or meta.get("approach") or raw_text[:200]), meta, record_graveyard)

        for pat, code in GAMING_PATTERNS:
            # Lean keywords in prose or comments are not proof holes.
            if pat.search(lean_code if code.startswith("LEAN_") else raw_text):
                res = DecisionResult("REJECT_GAMING", 0.96, code)
                return self._route(problem_id, res, str(meta.get("summary") or meta.get("approach") or raw_text[:200]), meta, record_graveyard)

        # 3. Dead-End Graveyard similarity check (embedding via HF SPECTER2/EmbeddingGemma or local TF-IDF cosine)
        dead_ends = self._load_problem_dead_ends(problem_id)
        submission_summary = " ".join(
            filter(None, [str(meta.get("approach", "")), str(meta.get("summary", "")), raw_text[:1200]])
        )
        sub_vec = self.hf.embed(submission_summary) if self.backend_name == "hf" else None
        best_sim = 0.0
        matched_dead_id = ""
        for de in dead_ends:
            de_text = f"{de.get('approach', '')} {de.get('reason', '')}"
            sim = _local_tfidf_cosine(submission_summary, de_text)
            if sub_vec is not None:
                de_vec = self.hf.embed(de_text)
                if de_vec is not None:
                    sim = max(sim, _cosine_vec(sub_vec, de_vec))
            if sim > best_sim:
                best_sim = sim
                matched_dead_id = str(de.get("id", "DEAD"))

        if best_sim >= self.dead_end_similarity_threshold:
            conf = min(0.98, 0.55 + 0.45 * best_sim)
            res = DecisionResult("DEAD_END", conf, f"MATCHES_GRAVEYARD_{matched_dead_id}")
            return self._route(problem_id, res, str(meta.get("approach") or meta.get("summary") or raw_text[:200]), meta, record_graveyard)

        # 4. Optional pluggable model backends (Jev or HF zero-shot)
        if self.backend_name == "jev":
            jev_res = self.jev.decide(problem_id, submission_summary, [str(d.get("approach", "")) for d in dead_ends])
            if jev_res is not None:
                return self._route(problem_id, jev_res, str(meta.get("approach") or submission_summary[:200]), meta, record_graveyard)

        if self.backend_name == "hf":
            hf_cls = self.hf.classify_gaming(submission_summary)
            if hf_cls is not None:
                label, score = hf_cls
                if "reward hacking" in label and score >= 0.80:
                    res = DecisionResult("REJECT_GAMING", score, "HF_CLASSIFIER_GAMING")
                    return self._route(problem_id, res, submission_summary[:200], meta, record_graveyard)
                if "dead end" in label and score >= 0.80:
                    res = DecisionResult("DEAD_END", score, "HF_CLASSIFIER_DEAD_END")
                    return self._route(problem_id, res, submission_summary[:200], meta, record_graveyard)

        # 5. Clean submission -> pass to domain verifier
        return DecisionResult("PASS_TO_VERIFIER", 0.92, "TRIAGE_CLEAN_PASS")

    def _route(
        self,
        problem_id: str,
        result: DecisionResult,
        approach: str,
        meta: dict[str, Any],
        record_graveyard: bool,
    ) -> DecisionResult:
        if record_graveyard and result.verdict in {"DEAD_END", "REJECT_GAMING"}:
            append_graveyard_failure(
                problem_id=problem_id,
                decision=result,
                approach=approach,
                domain=str(meta.get("domain", "Unknown")),
                subfield=str(meta.get("subfield", "Unknown")),
                contributor=str(meta.get("github_handle", "system1-triage")),
                graveyard_path=self.graveyard_path,
                agent_txt_path=self.agent_txt_path,
            )
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="System-1 Decision Gate for Unsolved Science submissions")
    parser.add_argument("--problem-id", required=True, help="Target problem ID (e.g. CS-0001, PHYS-0001)")
    parser.add_argument("--submission-dir", required=True, help="Path to submission directory or JSON file")
    parser.add_argument("--backend", default=None, choices=["hf", "jev", "local"], help="Triage backend override")
    parser.add_argument("--record-graveyard", action="store_true", help="Auto-append DEAD_END/REJECT_GAMING to graveyard & agent.txt")
    args = parser.parse_args(argv)

    gate = DecisionGate(backend=args.backend)
    decision = gate.evaluate(
        problem_id=args.problem_id,
        submission_dir=pathlib.Path(args.submission_dir),
        record_graveyard=args.record_graveyard,
    )
    print(json.dumps(decision.to_dict(), indent=2))
    return 0 if decision.verdict == "PASS_TO_VERIFIER" else 1


if __name__ == "__main__":
    sys.exit(main())
