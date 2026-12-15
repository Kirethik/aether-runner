"""Pure decision logic: given what Kaggle reports for a job's parts, what next?

No I/O here, so every branch is unit-tested (tests/test_decide.py). The runner
is stateless: everything it needs is re-read from Kaggle (part statuses, the
DONE marker) and from GitHub issues (whether a part was already retried or a
job already announced), so a missed or duplicated tick is harmless.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

RUNNING_STATES = {"QUEUED", "RUNNING", "NEW", "CANCEL_REQUESTED"}
FAILED_STATES = {"ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"}


class Action(str, Enum):
    WAIT = "wait"                # a part is queued or running
    LAUNCH = "launch"            # push part `part` (first launch or next part)
    RETRY = "retry"              # re-push part `part` once after a failure
    FINISHED = "finished"        # DONE marker found -> announce once
    GIVE_UP = "give_up"          # failed after a retry, or out of parts -> announce once
    SKIP = "skip"                # disabled, blocked by dependency, or account busy


@dataclass(frozen=True)
class Decision:
    action: Action
    part: int = 0
    reason: str = ""


def decide(*, enabled: bool, deps_done: bool, max_parts: int,
           statuses: dict[int, str], done: bool, retried: set[int],
           announced: bool, account_busy: bool) -> Decision:
    """statuses: part number -> Kaggle status ('COMPLETE', 'RUNNING', ...) for parts that exist."""
    if not enabled:
        return Decision(Action.SKIP, reason="disabled")
    if done:
        if announced:
            return Decision(Action.SKIP, reason="finished and announced")
        return Decision(Action.FINISHED, max(statuses, default=0), "DONE marker found")
    if not statuses:
        if not deps_done:
            return Decision(Action.SKIP, reason="waiting for dependencies")
        if account_busy:
            return Decision(Action.SKIP, reason="account already has a GPU job")
        return Decision(Action.LAUNCH, 1, "first part")

    n = max(statuses)
    st = statuses[n]
    if st in RUNNING_STATES:
        return Decision(Action.WAIT, n, st.lower())
    if st in FAILED_STATES:
        if n in retried:
            if announced:
                return Decision(Action.SKIP, n, "failed after retry; already announced")
            return Decision(Action.GIVE_UP, n, f"part {n} failed again after a retry")
        if account_busy:
            return Decision(Action.SKIP, n, "retry waits: account busy")
        return Decision(Action.RETRY, n, f"part {n} status {st}")
    if st == "COMPLETE":
        if n >= max_parts:
            if announced:
                return Decision(Action.SKIP, n, "out of parts; already announced")
            return Decision(Action.GIVE_UP, n, f"{max_parts} parts finished without DONE")
        if account_busy:
            return Decision(Action.SKIP, n, "next part waits: account busy")
        return Decision(Action.LAUNCH, n + 1, f"part {n} stopped at the time guard")
    return Decision(Action.WAIT, n, f"unknown status {st}")


MIN_SESSION_H = 2.0      # a shorter session is mostly start-up cost
QUOTA_MARGIN_H = 0.5     # stop cleanly before Kaggle kills the session (its output would be lost)


def session_hours(wanted: float, remaining: float) -> float | None:
    """Time guard for a new part given the account's GPU quota; None = wait for the weekly reset."""
    if wanted + QUOTA_MARGIN_H <= remaining:
        return wanted
    hours = remaining - QUOTA_MARGIN_H
    return round(hours, 2) if hours >= MIN_SESSION_H else None


STARTED_STATES = {"RUNNING", "COMPLETE", "ERROR"}


def race_leaders(members: list[str], statuses: dict[str, dict[int, str]],
                 done: dict[str, bool]) -> str | None:
    """First job (queue order) of a race group that is done, else that has started.

    A race submits the same job on several accounts and keeps only the copy that
    gets a GPU first. Returns None while every copy is still queued.
    """
    for jid in members:
        if done.get(jid):
            return jid
    for jid in members:
        st = statuses.get(jid, {})
        if any(s in STARTED_STATES for s in st.values()):
            return jid
    return None
