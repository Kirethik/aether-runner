from runner.decide import Action, decide, session_hours

BASE = dict(enabled=True, deps_done=True, max_parts=3, statuses={}, done=False,
            retried=set(), announced=False, account_busy=False)


def d(**kw):
    return decide(**{**BASE, **kw})


def test_disabled_job_is_skipped():
    assert d(enabled=False).action is Action.SKIP


def test_new_job_launches_part_one():
    r = d()
    assert (r.action, r.part) == (Action.LAUNCH, 1)


def test_new_job_waits_for_dependencies_and_busy_account():
    assert d(deps_done=False).action is Action.SKIP
    assert d(account_busy=True).action is Action.SKIP


def test_running_part_waits():
    assert d(statuses={1: "RUNNING"}).action is Action.WAIT
    assert d(statuses={1: "COMPLETE", 2: "QUEUED"}).action is Action.WAIT


def test_completed_part_without_done_launches_next():
    r = d(statuses={1: "COMPLETE"})
    assert (r.action, r.part) == (Action.LAUNCH, 2)


def test_done_marker_finishes_once():
    assert d(statuses={2: "COMPLETE"}, done=True).action is Action.FINISHED
    assert d(statuses={2: "COMPLETE"}, done=True, announced=True).action is Action.SKIP


def test_failure_is_retried_once_then_given_up():
    r = d(statuses={1: "COMPLETE", 2: "ERROR"})
    assert (r.action, r.part) == (Action.RETRY, 2)
    r = d(statuses={1: "COMPLETE", 2: "ERROR"}, retried={2})
    assert (r.action, r.part) == (Action.GIVE_UP, 2)
    assert d(statuses={2: "ERROR"}, retried={2}, announced=True).action is Action.SKIP


def test_out_of_parts_gives_up():
    assert d(statuses={3: "COMPLETE"}).action is Action.GIVE_UP


def test_next_part_waits_when_account_busy():
    assert d(statuses={1: "COMPLETE"}, account_busy=True).action is Action.SKIP


from runner.decide import race_leaders  # noqa: E402

M = ["s-A", "s-P", "s-K"]


def test_race_has_no_leader_while_all_queued():
    assert race_leaders(M, {m: {1: "QUEUED"} for m in M}, {}) is None


def test_race_leader_is_first_started():
    st = {"s-A": {1: "QUEUED"}, "s-P": {1: "RUNNING"}, "s-K": {1: "QUEUED"}}
    assert race_leaders(M, st, {}) == "s-P"


def test_race_leader_prefers_done():
    st = {"s-A": {1: "RUNNING"}, "s-P": {2: "COMPLETE"}, "s-K": {}}
    assert race_leaders(M, st, {"s-P": True}) == "s-P"


def test_session_is_full_length_when_quota_allows():
    assert session_hours(11.0, 30.0) == 11.0


def test_session_is_shortened_to_fit_remaining_quota():
    assert session_hours(11.0, 5.5) == 5.0


def test_no_session_when_too_little_quota_is_left():
    assert session_hours(11.0, 2.4) is None
