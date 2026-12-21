# Review agents

Nine specialists and one orchestrator, each with its own context window. The
split follows the work plan: binderforge's defects fall into classes that need
different files read in different orders, and a single reviewer holding all of
them does none of them well.

| agent | owns | writes? |
|---|---|---|
| `audit-orchestrator` | dispatch, reconcile, rank, `docs/audits/` | report only |
| `repro-auditor` | pinning, provenance, determinism, schemas, checksums | no |
| `portability-auditor` | site coupling, Lmod, containers, Kubernetes | no |
| `job-script-reviewer` | `jobs/`, `_common.sh`, Slurm semantics | no |
| `repo-conventions-auditor` | layout, docs/code agreement, packaging, ADRs | no |
| `vendor-steward` | `design/esmfold2.py` attribution and patches | yes |
| `efficiency-analyst` | GPU-hours, queue latency, caching, resume | no |
| `science-record-reviewer` | metrics, controls, formats, data dictionary | no |
| `test-triage` | suite health, platform artefacts, harness fixes | yes |
| `plan-auditor` | cold-reads a plan: is it actionable, is it accurate | no |

Most are read-only on purpose. An auditor that fixes what it finds stops being
an auditor: the finding never gets discussed, and the fix never gets reviewed.
Two exceptions are deliberate — `vendor-steward` has to apply patches to do its
job, and `test-triage` has to fix the harness to tell you whether the suite is
really red.

## Running them

A full pass:

```
> run a full binderforge audit
```

That reaches `audit-orchestrator`, which fans out to the other eight in
parallel, merges overlapping findings, and writes `docs/audits/<date>.md`.

One area:

```
> have the portability auditor check whether stage 6 can run without an AF3 module
```

Periodically, self-paced:

```
/loop /audit
```

## The elephant and the goldfish

`plan-auditor` is used differently from the rest, and the difference is the
whole method.

The **elephant** is whoever wrote the plan — full context, every constraint the
conversation surfaced, every reason behind every choice. That memory is exactly
what disqualifies the elephant from judging whether the plan can be read by
anyone else.

The **goldfish** is a fresh `plan-auditor` instance with no memory of the plan,
of the conversation, or of any previous audit. It reads the plan cold and
reports what it could not work out. A question it would have had to ask the
author is a defect in the plan, not in the goldfish.

The loop:

1. Elephant writes the plan.
2. **A brand-new** goldfish reads it and reports.
3. If the verdict is `READY`, work starts.
4. Otherwise the elephant implements the feedback and goes back to step 2
   **with a new goldfish** — never the same one, never `SendMessage` to the
   previous one.

Reusing a goldfish defeats it: the second read is no longer cold, because it
remembers what it asked and will fill the gap from memory instead of reporting
it again. Every revision gets a reader who has never seen the plan. Record each
verdict in the plan file, so the audit history travels with the plan rather
than living in a transcript.

## Conventions

- Agents report file:line and a concrete failure mode, never a style opinion.
- Agents overlap at the edges; the orchestrator deduplicates. Overlap is
  cheaper than a gap.
- A finding that survives three audits is a finding about priorities, and the
  orchestrator is told to say so.
- Severity is about consequence: *blocking* means a result cannot be
  reproduced or traced; *serious* means a run fails or overspends on a system
  the repo claims to support; *hygiene* is everything else.

## Keeping them current

These agents encode the repo's invariants — the torch-isolation rule, the
sticky failure markers, the four `BINDERFORGE PATCH` markers, arrays never
submit loops. When an invariant changes, change it here too, or the agents
will keep enforcing a rule the code has abandoned. Once `docs/decisions/`
exists, each agent should cite the ADR rather than restating it.
