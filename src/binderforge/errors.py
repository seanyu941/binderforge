"""Exception hierarchy.

One base class so a future HTTP layer can map the whole tree to status codes
without importing every module:

    UserError      -> 400  the caller asked for something impossible
    NotFoundError  -> 404
    StateError     -> 409  the run is not in a state where this makes sense
    NotReadyError  -> 412  the environment is not set up
    ExternalError  -> 502  RCSB, Slurm, or Modal misbehaved

`exit_code` is what the CLI returns, so a shell script can branch on the
failure kind without parsing messages.
"""

from __future__ import annotations


class BinderforgeError(Exception):
    """Base for everything this package raises deliberately."""

    exit_code = 1
    http_status = 500


class UserError(BinderforgeError):
    """Bad input. The message is shown verbatim to the user, so write it well."""

    exit_code = 2
    http_status = 400


class NotReadyError(BinderforgeError):
    """Environment/preflight failure. Carries the list of problems."""

    exit_code = 3
    http_status = 412

    def __init__(self, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.problems = problems or []


class NotFoundError(BinderforgeError):
    exit_code = 4
    http_status = 404


class StateError(BinderforgeError):
    """e.g. asking to score a run whose fold stage has not finished."""

    exit_code = 5
    http_status = 409


class ExternalError(BinderforgeError):
    """A third party failed: RCSB, sbatch, sacct, Modal."""

    exit_code = 6
    http_status = 502
