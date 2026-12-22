"""The dependency controller for the Kubernetes scheduler.

Kubernetes Jobs cannot wait for each other, so binderforge creates a Job
with dependencies suspended and this process releases it. It is deliberately
thin: one loop, no state of its own, no watches to resume. Each pass lists
binderforge's Jobs, decides from their current state alone, applies the
decisions and sleeps. It can be killed and restarted at any point and will
reach the same decisions, which is what makes a single replica with no
leader election safe enough: two replicas would issue the same idempotent
patches.

The rules are Slurm's, as the local scheduler already applies them:

* ``afterok``  -- release when every such dependency SUCCEEDED; if one FAILED
  or was CANCELLED, the dependent can never run, so cancel it (which then
  cascades to its own dependents on the next pass).
* ``afterany`` -- release once the dependency is terminal, however it ended.
  This is fold -> score: two dead array tasks must not hide 126 good
  results.

A dependency that cannot be found is waited on, not treated as failed: a
Job is listed only once the API has it, and an over-eager cancel cannot be
undone. A dependency deleted by hand is reported every pass, so it is not
silent.

Run it with ``python -m binderforge.schedulers.k8s_controller``; the
Deployment in deploy/kubernetes/binderforge.yaml does.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from binderforge.schedulers.k8s_sched import (
    KubeAPI,
    KubernetesError,
    dependencies,
    job_state,
    mark_cancelled,
    release,
)
from binderforge.schedulers.protocol import DependencyType, State


@dataclass(frozen=True)
class Action:
    verb: str            # "release" | "cancel" | "wait"
    job: str
    reason: str


def decide(jobs: list[dict[str, Any]]) -> list[Action]:
    """What to do about each suspended, uncancelled Job with dependencies.

    Pure: the Jobs in, the actions out. Every rule above is tested against
    this function directly in tests/test_k8s_controller.py.
    """
    by_name = {j["metadata"]["name"]: j for j in jobs}
    actions: list[Action] = []
    for job in jobs:
        name = job["metadata"]["name"]
        deps = dependencies(job)
        # Only a Job that is waiting is ours to act on. A cancelled Job is
        # also suspended, and must stay that way.
        if not deps or job_state(job) is not State.PENDING:
            continue
        if not job.get("spec", {}).get("suspend"):
            continue

        blocked_by: list[str] = []
        doomed_by: list[str] = []
        for dep in deps:
            upstream = by_name.get(dep.job_id)
            if upstream is None:
                blocked_by.append(f"{dep.job_id} (not found)")
                continue
            st = job_state(upstream)
            if dep.kind is DependencyType.AFTER_OK:
                if st is State.SUCCESS:
                    continue
                if st in (State.FAILED, State.CANCELLED):
                    doomed_by.append(f"{dep.job_id} {st.value}")
                else:
                    blocked_by.append(f"{dep.job_id} {st.value}")
            elif not st.is_terminal:          # afterany
                blocked_by.append(f"{dep.job_id} {st.value}")

        if doomed_by:
            why = "afterok dependency did not succeed: " + ", ".join(doomed_by)
            actions.append(Action("cancel", name, why))
        elif blocked_by:
            actions.append(Action("wait", name, "waiting on " + ", ".join(blocked_by)))
        else:
            actions.append(Action("release", name, "dependencies met"))
    return actions


def apply(api: KubeAPI, actions: list[Action],
          log: Callable[[str], None] = print) -> None:
    for a in actions:
        if a.verb == "wait":
            continue
        log(f"[controller] {a.verb} {a.job}: {a.reason}")
        try:
            if a.verb == "release":
                release(api, a.job)
            elif a.verb == "cancel":
                mark_cancelled(api, a.job)
        except KubernetesError as exc:
            # One bad patch must not stop the others; the next pass retries.
            log(f"[controller] {a.verb} {a.job} failed, will retry: {exc}")


def run_once(api: KubeAPI, log: Callable[[str], None] = print) -> list[Action]:
    actions = decide(api.list_jobs())
    apply(api, actions, log)
    return actions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m binderforge.schedulers.k8s_controller",
        description="Release binderforge's suspended Kubernetes Jobs when "
                    "their dependencies are met.")
    parser.add_argument("--namespace", default=None,
                        help="default: BINDERFORGE_KUBERNETES_NAMESPACE, then the pod's own")
    parser.add_argument("--api-url", default=None,
                        help="default: BINDERFORGE_KUBERNETES_API_URL, then in-cluster")
    parser.add_argument("--poll-seconds", type=float, default=None)
    parser.add_argument("--once", action="store_true",
                        help="one pass, then exit -- for debugging")
    args = parser.parse_args(argv)

    from binderforge.settings import KubernetesBackend

    k = KubernetesBackend.from_env()
    api = KubeAPI(api_url=args.api_url if args.api_url is not None else k.api_url,
                  namespace=args.namespace or k.namespace)
    poll = args.poll_seconds if args.poll_seconds is not None else k.poll_seconds
    print(f"[controller] namespace={api.namespace} api={api.base} poll={poll}s",
          flush=True)

    def log(msg: str) -> None:
        print(msg, flush=True)

    while True:
        try:
            run_once(api, log)
        except KubernetesError as exc:
            # The API being briefly unreachable is not a reason to exit and
            # be restarted with backoff; try again next pass.
            log(f"[controller] list failed, will retry: {exc}")
        if args.once:
            return 0
        time.sleep(poll)


if __name__ == "__main__":
    sys.exit(main())
