# Automatic submission merges

Scheduled sweeps, manual runs and targeted workflow completions share a
single non-cancelling concurrency group. Keep all triggers in that group.

The defaults live together in .github/scripts/auto_merge_submissions.py.
DEFAULT_MAX_MERGES_PER_RUN limits each run to one PR. DEFAULT_MAX_MERGES_PER_DAY
limits all runs to five automated PR merges per UTC calendar day. A zero cap
pauses merging. The separate limit of 200 merges per PR author per UTC
day still applies. The global budget takes precedence whenever it is lower.
Raising either global limit requires an owner decision.

For a simulation, dispatch the workflow with dry_run checked (the default).
Set the repository variable AUTO_MERGE_DRY_RUN to true to simulate every
trigger. Simulation issues no merge, branch update or PR comment. Locally,
use --dry-run. The command also accepts --max-merges and --max-per-day.

Before the first eligible PR, the worker reads merged PRs on main from
GitHub and checks mergedAt. Merges by other bots and unknown actors also
consume capacity. The worker uses the Actions bot identity. Revisit the
counter before switching it to a personal token. An incomplete count blocks
merging. Each attempted PR reserves one slot for this run, even if the
result is uncertain. A UTC day change requires a fresh run.
