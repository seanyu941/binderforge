---
description: Full binderforge audit — dispatches the specialist review agents and writes a ranked report to docs/audits/
---

Run a full binderforge audit.

Invoke the `audit-orchestrator` agent. Pass it:

- the current branch and `git log --oneline -10`
- `$ARGUMENTS` as the focus, if any was given; otherwise audit the whole repo
- the path of the most recent file in `docs/audits/`, if one exists, so it can
  report what changed rather than repeating itself

When it returns, print only: the counts per severity, the three highest-value
fixes, anything that has now persisted across three or more audits, and the
path of the report it wrote. Do not restate the report — it is on disk.

Fix nothing. This command reports.
