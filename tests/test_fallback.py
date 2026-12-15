"""A job moves to its fallback_account, from its last checkpoint, when the GPU quota runs out."""
import json
import subprocess
from pathlib import Path

import pytest

from runner import runner
from runner.decide import Action, Decision

ACCOUNTS = {"P": "pp", "S": "ss"}
JOB = {"id": "c2", "slug": "c2", "account": "P", "fallback_account": "S", "train_args": "", "max_hours": 11.0}
LAUNCH = Decision(Action.LAUNCH, 3)


@pytest.fixture
def env(monkeypatch):
    calls = {"copied": [], "pushed": [], "ready": True, "quota": {"P": 0.4, "S": 30.0}}
    monkeypatch.setattr(runner, "gpu_hours_left", lambda a: calls["quota"][a])
    monkeypatch.setattr(runner, "copy_checkpoint",
                        lambda job, part, src, dst, acc: calls["copied"].append((part, src, dst)) or calls["ready"])
    monkeypatch.setattr(runner, "push_part",
                        lambda job, owner, part, h, rd=None: calls["pushed"].append((owner, part, h, rd)))
    return calls


def launch(job=JOB, hosts=None, busy=None):
    return runner.act(job, ACCOUNTS, hosts or {1: "P", 2: "P"}, LAUNCH, runner.titles_for("c2"),
                      busy or {"P": False, "S": False}, False)


def test_stays_on_main_account_while_quota_lasts(env):
    env["quota"]["P"] = 5.3
    launch()
    assert env["pushed"] == [("pp", 3, 4.8, None)] and not env["copied"]


def test_moves_with_checkpoint_when_quota_is_used_up(env):
    launch()
    assert env["copied"] == [(2, "P", "S")]
    assert env["pushed"] == [("ss", 3, 11.0, "c2-p2-ckpt")]


def test_waits_while_checkpoint_is_processing(env):
    env["ready"] = False
    launch()
    assert env["pushed"] == []


def test_waits_when_fallback_is_busy_or_empty(env):
    launch(busy={"P": False, "S": True})
    env["quota"]["S"] = 1.0
    launch()
    assert env["pushed"] == [] and env["copied"] == []


def test_continues_on_fallback_from_its_own_notebook(env):
    launch(job={**JOB, "account": "S"}, hosts={1: "P", 2: "S"})
    assert env["pushed"] == [("ss", 3, 11.0, None)] and not env["copied"]


def test_job_without_fallback_waits(env):
    launch(job={k: v for k, v in JOB.items() if k != "fallback_account"})
    assert env["pushed"] == []


def test_survey_finds_parts_on_both_accounts(monkeypatch):
    live = {"pp/c2-p1": "COMPLETE", "pp/c2-p2": "COMPLETE", "ss/c2-p3": "RUNNING"}
    monkeypatch.setattr(runner, "part_status", lambda a, ref: live.get(ref))
    st, hosts = runner.survey([{**JOB, "max_parts": 6}], ACCOUNTS)
    assert st["c2"] == {1: "COMPLETE", 2: "COMPLETE", 3: "RUNNING"}
    assert hosts["c2"] == {1: "P", 2: "P", 3: "S"}


def fake_kaggle(uploaded, files):
    def run(account, *args, cwd=None):
        out, rc = "", 0
        if args[:2] == ("datasets", "status"):
            out, rc = "403 Client Error: Forbidden", 1
        elif args[:2] == ("kernels", "output"):
            ck = Path(args[args.index("-p") + 1], "ck_c2")
            ck.mkdir(parents=True)
            for f in files:
                (ck / f).write_text("x")
        elif args[:2] == ("datasets", "create"):
            d = Path(args[args.index("-p") + 1])
            uploaded.append((account, {p.name for p in d.iterdir()},
                             json.loads((d / "dataset-metadata.json").read_text())["id"]))
        return subprocess.CompletedProcess(args, rc, out, "")
    return run


def test_copy_uploads_flat_checkpoint(monkeypatch):
    up = []
    monkeypatch.setattr(runner, "kaggle", fake_kaggle(up, ["last.pt", "best.pt", "history.csv"]))
    assert runner.copy_checkpoint(JOB, 2, "P", "S", ACCOUNTS) is False
    assert up == [("S", {"last.pt", "best.pt", "history.csv", "dataset-metadata.json"}, "ss/c2-p2-ckpt")]


def test_copy_refuses_an_incomplete_checkpoint(monkeypatch):
    up = []
    monkeypatch.setattr(runner, "kaggle", fake_kaggle(up, ["best.pt"]))
    with pytest.raises(RuntimeError):
        runner.copy_checkpoint(JOB, 2, "P", "S", ACCOUNTS)
    assert up == []
