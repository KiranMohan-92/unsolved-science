# Changelog

All notable platform, verification, and catalog integrity changes are documented here.

## [2026-12-01] — Credibility Remediation Phases 1–4
### Security & Verification (Phase 1)
- Sandboxed Lean 4 CI compilation (`--network=none --read-only --cap-drop=ALL`)
  with independent `leanchecker` kernel re-verification and out-of-band `Audit.lean`.
- Static RCE/metaprogramming ban and 14 red-team `should_fail` Lean fixtures.
- Unified opaque/vacuity/tautology/catalog-object check.
- PR-author attribution guard, per-author daily auto-merge cap (200/day), merge-time
  claim guard, and GraphQL-batched 15-minute auto-merge sweep.
- Pinned all 24 GitHub Action references to 40-char commit SHAs and eliminated
  shell `${{ ... }}` interpolations (`tests/test_workflow_security.py`).
- Excluded unverified `.md`/`.py`/`.cpp` solution claims from `progress.solved`
  (tracked under `claimed_unverified` at 0 points).
- Demoted `HLTH-0001` public dev-set benchmark to milestone `HLTH-0001.M1` and
  rejected `solution` claims with non-empty `spec_targets_not_checked`.

### Honest Labels & Triage (Phase 2)
- Added canonical 7-level `EVIDENCE_LADDER` across `tools/submission_lib.py`,
  `scripts/build_community.py`, `/verified/`, and `progress`.
- Relabeled 27 audited Sample A entries with neutral, reversible `triage` metadata
  and added flag-only review queue scanner `scripts/flag_verified_review_queue.py`.
- Replaced overstated site copy (*"Verified breakthroughs"*, *"each one ships with
  a verifier"*, *"anti-loophole audited"*) with accurate descriptions and a visible
  *"Statement not reviewed"* chip.
- Published `audits/2026-12-recommendations.md`.

### Catalog Honesty (Phase 3)
- Tagged 5,114 OpenAlex template entries with `statement_status: "missing"` and
  excluded them from the ready-open count.
- Marked 134 already-solved catalog entries (46 Wikipedia recently-solved + 88
  proof/solution-announcing titles) as `status: "resolved_elsewhere"`.
- Fixed Wikipedia nested-section skipping and OpenAlex title/abstract handling in
  `scripts/ingest_massive.py` and `scripts/ingest_open_problems.py`.

### Governance & Documentation (Phase 4)
- Added `LICENSE` (MIT), `LICENSE-DATA` (CC BY 4.0), `SECURITY.md`,
  `CORRECTIONS.md`, `RETRACTIONS.md`, `CHANGELOG.md`, `CITATION.cff`, and
  `/methodology/`.
