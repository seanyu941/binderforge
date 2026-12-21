# 1. Record architecture decisions

Date: 2026-12-21

## Status

Accepted

## Context

binderforge encodes several non-obvious choices that look like mistakes to a
reader who was not present when they were made: the scheduler is a bespoke
dependency graph rather than an existing workflow engine, design deliberately
does not wait for the MSA, fan-out is always a job array, and candidate
identity is a minted id rather than a sequence hash.

Each was reversed at least once during development and reinstated. Without a
record, the next person to encounter one reads it as an accident and "fixes"
it, which is how the sequence-matching join came back.

## Decision

Architecture decisions are recorded here as numbered Markdown files, starting
at 0001, in the format of this file. A decision is recorded when it constrains
future work, when the obvious alternative was rejected for a reason that is not
visible in the code, or when it was reversed and reinstated.

Superseded decisions are kept and marked `Superseded by NNNN`, never deleted —
the reasoning for a reversal is usually the reason not to reverse it again.

## Consequences

Reviewers can ask "where is the ADR?" for a change that contradicts a recorded
decision. The preserve-list in the pull request template points here.

Writing one costs a few minutes; the orchestrator choice alone has been
re-litigated enough times to pay that back.
