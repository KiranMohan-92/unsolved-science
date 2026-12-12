# Reading PR triage

Run `python scripts/ci_triage_and_verify.py --base origin/main` on the committed PR branch. Look for the JSON line with your submission path, checker and reason. Always consult validate-and-verify and the dedicated Lean and chemistry checks too.

| Verdict | Meaning | Next step |
| --- | --- | --- |
| FAIL | A validation or integrity check failed | Fix the named issue in the existing PR. Split infrastructure edits out of a submission PR. |
| INSUFFICIENT_EVIDENCE | Required input or a declared artifact is missing | Supply the referenced file or the registered checker's payload. |
| NOT_APPLICABLE | No registered check establishes this claim | Keep the PR open for review. Include the exact statement, source and reproducible evidence. |
| NEEDS_HUMAN_REVIEW | Scope, supporting files or experimental evidence need inspection | Identify the exact claim, hypotheses, limitations and supporting results. |
| PASS | A named computation passed | Check review_required. A computation alone cannot establish novelty or resolution. |

Changing one artifact rechecks its referring descriptors. A changed descriptor does not rerun every other submission about the problem. Duplicate, attribution and competing claim checks retain wider context. An unreferenced artifact requires inspection. Move or delete historical work only through separate maintainer review.

The PR triage job performs static Lean checks. Compilation and kernel replay belong to lean-verify. Where there is no trusted canonical challenge, reviewers must compare the formal statement, definitions, hypotheses and scope against the primary source. A green compile alone cannot close that gap.

## Merge policy and rollout

The default-branch merge worker requires explicit success from both triage-and-verify and scientific-clearance-v1 on the same head and Actions suite. Old runs, skipped or neutral jobs, absent provenance and pending reviews do not qualify. A green triage job only means the inputs were handled. Review cases may complete CI with a skipped clearance job. Neither job issues points or edits the catalog.

Keep the workflow and consumer changes together. Integrate the inspected-head rebase guard before rollout. Under current rules all registered milestones require maintainer confirmation, solution claims need review, and there is no automatic clearance for unpinned Lean. Expect manual processing even after a green check. Before enabling any wider eligibility, run the trusted merger in dry-run mode, audit the decisions, and agree a bounded rollout with maintainers. Never remove the clearance requirement to clear a backlog.
