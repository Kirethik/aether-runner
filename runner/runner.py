"""One runner tick: read queue.yaml, ask Kaggle and GitHub, act, report.

Run by .github/workflows/runner.yml on a schedule, so nothing depends on a
laptop. Tokens come from env vars KAGGLE_TOKEN_<ACCOUNT> (Actions secrets) and
are only passed to the Kaggle CLI's environment, never printed.

    python -m runner.runner tick [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from runner.decide import FAILED_STATES, RUNNING_STATES, Action, decide, race_leaders, session_hours

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).with_name("part_template.py")
ISSUE_PREFIX = "[aether-runner]"
# Kaggle's only GPU is now "NvidiaTeslaT4" (= GPU T4 x2). P100 is retired and
# silently falls back to T4 x2 (kaggle CLI _RETIRED_ACCELERATORS), so request
# T4 x2 explicitly. AETHER trains on one of the two GPUs.
DEFAULT_MACHINE = "NvidiaTeslaT4"
# Manifest caches are private per account (pr4neeth's notebook cannot be
# attached by A or K), so each account has its own copy.
CACHES = {
    "P": ["kernel:pr4neeth/aether-v2-pipeline-checks"],
    "A": ["dataset:browneyeskirethik/aether-manifest-cache"],
    "K": ["dataset:kapilkannaa/aether-manifest-cache"],
}
STATUS_RE = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"')


# ------------------------------------------------------------- Kaggle I/O --
def kaggle(account: str, *args: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    token = os.environ.get(f"KAGGLE_TOKEN_{account}")
    if not token:
        raise SystemExit(f"missing secret KAGGLE_TOKEN_{account}")
    env = {**os.environ, "KAGGLE_API_TOKEN": token.strip()}
    return subprocess.run(["kaggle", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)


def part_status(account: str, ref: str) -> str | None:
    """Kaggle status of a notebook, or None if it does not exist yet."""
    r = kaggle(account, "kernels", "status", ref)
    out = r.stdout + r.stderr
    m = STATUS_RE.search(out)
    if m:
        return m.group(1)
    if re.search(r"not found|404|Cannot access kernel|was denied", out, re.I):
        return None
    # Anything else (CLI crash, network error) must NOT read as "missing",
    # or the runner would launch a duplicate part.
    raise RuntimeError(f"kaggle status {ref}: unexpected output: {out.strip()[-300:]}")


def gpu_hours_left(account: str) -> float:
    """Remaining weekly GPU quota of the account, in hours."""
    r = kaggle(account, "quota", "--format", "json")
    try:
        row = next(q for q in json.loads(r.stdout) if q["resource"] == "GPU")
        return float(str(row["remaining"]).rstrip("h"))
    except (ValueError, KeyError, StopIteration, TypeError) as e:
        raise RuntimeError(f"cannot read GPU quota of account {account}: {(r.stdout + r.stderr).strip()[-300:]}") from e


def has_done_marker(account: str, ref: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        kaggle(account, "kernels", "output", ref, "-p", d, "--file-pattern", r"(^|/)DONE$", "-q")
        return any(p.name == "DONE" for p in Path(d).rglob("DONE"))


def delete_kernel(account: str, ref: str) -> None:
    r = kaggle(account, "kernels", "delete", ref, "-y")
    if r.returncode != 0:
        raise RuntimeError(f"delete {ref} failed: {(r.stdout + r.stderr).strip()[-300:]}")


def log_tail(account: str, ref: str, lines: int = 50) -> str:
    with tempfile.TemporaryDirectory() as d:
        kaggle(account, "kernels", "output", ref, "-p", d, "--file-pattern", r"\.log$", "-q")
        logs = sorted(Path(d).rglob("*.log"))
        if not logs:
            return "(no log available)"
        text = logs[0].read_text(errors="replace")
        try:  # Kaggle's kernel log is a JSON list of stream records
            text = "".join(rec.get("data", "") for rec in json.loads(text))
        except (ValueError, AttributeError):
            pass
        return "\n".join(text.splitlines()[-lines:])


def dataset_status(account: str, ref: str) -> str | None:
    """'ready', 'pending', ... or None if the account has no such dataset."""
    r = kaggle(account, "datasets", "status", ref)
    out = (r.stdout + r.stderr).strip()
    if r.returncode == 0 and out:
        return out.splitlines()[-1].strip().lower()
    if re.search(r"40[34] Client Error|not found", out, re.I):
        return None
    raise RuntimeError(f"kaggle dataset status {ref}: unexpected output: {out[-300:]}")


def checkpoint_dataset(job: dict, part: int) -> str:
    return f"{job['slug']}-p{part}-ckpt"


def copy_checkpoint(job: dict, part: int, src: str, dst: str, accounts: dict) -> bool:
    """Copy a part's checkpoint from account src to a private dataset of account dst.

    A private notebook's output cannot be attached by another account. Returns
    True once the dataset is ready; False = still processing, look again next tick.
    """
    ref = f"{accounts[dst]}/{checkpoint_dataset(job, part)}"
    status = dataset_status(dst, ref)
    if status is not None:
        return status == "ready"
    with tempfile.TemporaryDirectory() as d:
        got, up = Path(d, "got"), Path(d, "up")
        up.mkdir()
        kaggle(src, "kernels", "output", f"{accounts[src]}/{job['slug']}-p{part}", "-p", str(got), "--file-pattern",
               r"(^|/)ck_[^/]+/(last\.pt|best\.pt|history\.csv|config\.json)$", "-q")
        for f in got.glob("ck_*/*"):
            shutil.move(f, up / f.name)
        if not (up / "last.pt").is_file() or not (up / "best.pt").is_file():
            raise RuntimeError(f"checkpoint of {job['slug']}-p{part} could not be downloaded from account {src}")
        title = checkpoint_dataset(job, part)
        (up / "dataset-metadata.json").write_text(
            json.dumps({"title": title, "id": ref, "licenses": [{"name": "other"}]}))
        r = kaggle(dst, "datasets", "create", "-p", str(up), "-q", "-t")      # private by default
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or "error" in out.lower():
        raise RuntimeError(f"creating {ref} failed: {out[-300:]}")
    print(f"{job['id']}: copied the part {part} checkpoint to {ref}")
    return False


def push_part(job: dict, owner: str, part: int, max_hours: float, resume_dataset: str | None = None) -> str:
    slug = f"{job['slug']}-p{part}"
    cfg = {"name": job["id"], "part": part, "repo": job.get("repo"), "commit": job.get("commit"),
           "train_args": job["train_args"], "max_hours": max_hours,
           "dataset_marker": job.get("dataset_marker", "aether_nepal"),
           **{k: job[k] for k in ("code_dataset", "dataset_root", "extra_roots") if k in job}}
    kernel_sources = list(job.get("kernel_sources", []))
    dataset_sources = list(job.get("dataset_sources", []))
    if job.get("code_dataset"):                    # private per-account bundle; holds the caches too
        dataset_sources.append(f"{owner}/{job['code_dataset']}")
    for src in [] if job.get("code_dataset") else CACHES.get(job["account"], []):
        kind, ref = src.split(":", 1)
        (kernel_sources if kind == "kernel" else dataset_sources).append(ref)
    if resume_dataset:
        cfg["resume_dataset"] = resume_dataset
        dataset_sources.append(f"{owner}/{resume_dataset}")
    elif part > 1:
        kernel_sources.append(f"{owner}/{job['slug']}-p{part - 1}")
    meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": job.get("machine_shape", DEFAULT_MACHINE), "dataset_sources": dataset_sources,
            "kernel_sources": kernel_sources, "competition_sources": [], "model_sources": []}
    with tempfile.TemporaryDirectory() as d:
        code = TEMPLATE.read_text().replace("__CFG__", json.dumps(cfg))
        Path(d, "run.py").write_text(code)
        Path(d, "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        r = kaggle(job["account"], "kernels", "push", "-p", d)
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or "error" in out.lower():
        raise RuntimeError(f"push {owner}/{slug} failed: {out[-500:]}")
    return f"{owner}/{slug}"


# ------------------------------------------------------------- GitHub I/O --
def gh(*args: str) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:2])} failed: {r.stderr.strip()[-300:]}")
    return r.stdout


def issue_titles() -> set[str]:
    out = gh("issue", "list", "--state", "all", "--limit", "500", "--json", "title")
    return {i["title"] for i in json.loads(out)}


def open_issue(title: str, body: str, dry: bool) -> None:
    print(f"ISSUE: {title}")
    if not dry:
        gh("issue", "create", "--title", title, "--body", body)


def titles_for(job_id: str) -> dict[str, str]:
    p = f"{ISSUE_PREFIX} {job_id}"
    return {"finished": f"{p} finished", "gave_up": f"{p} needs attention",
            "retry": f"{p} part %d failed, retried"}


# ------------------------------------------------------------------- tick --
def load_queue(path: Path) -> tuple[dict, list[dict]]:
    q = yaml.safe_load(path.read_text())
    return q["accounts"], q.get("jobs", [])


def survey(jobs: list[dict], accounts: dict) -> tuple[dict[str, dict[int, str]], dict[str, dict[int, str]]]:
    """(part statuses, account key each part ran on), per job id."""
    statuses, hosts = {}, {}
    for job in jobs:
        st, host = {}, {}
        keys = [job["account"], *job.get("fallback_accounts", [])]
        if job.get("enabled", True):
            for p in range(1, job.get("max_parts", 3) + 1):
                for key in keys:
                    s = part_status(key, f"{accounts[key]}/{job['slug']}-p{p}")
                    if s is not None:
                        st[p], host[p] = s, key
                        if s not in FAILED_STATES:     # a failed part may have been retried elsewhere
                            break
                if p not in st:
                    break
        statuses[job["id"]], hosts[job["id"]] = st, host
    return statuses, hosts


def tick(queue_path: Path, dry: bool) -> int:
    accounts, jobs = load_queue(queue_path)
    try:
        statuses, hosts = survey(jobs, accounts)
    except RuntimeError as e:   # cannot see Kaggle reliably: do nothing this tick
        print(f"survey failed, no action this tick: {e}")
        return 1
    # From here on a job's account is the one its latest part ran on.
    jobs = [{**j, "account": hosts[j["id"]].get(max(hosts[j["id"]], default=0), j["account"])} for j in jobs]
    titles = issue_titles()
    busy = {a: False for a in accounts}
    for j in jobs:
        st = statuses[j["id"]]
        if st and st[max(st)] in RUNNING_STATES:
            busy[j["account"]] = True
    done_by = {}
    for job in jobs:
        st, owner = statuses[job["id"]], accounts[job["account"]]
        last = max(st, default=0)
        done_by[job["id"]] = bool(st) and st[last] == "COMPLETE" and \
            has_done_marker(job["account"], f"{owner}/{job['slug']}-p{last}")
    finished = {j for j, d in done_by.items() if d}
    losers = race_losers(jobs, statuses, done_by, accounts, dry)
    reserved = reservations(jobs, finished, losers, titles)
    failures = 0
    for job in jobs:
        st, t = statuses[job["id"]], titles_for(job["id"])
        done = done_by[job["id"]]
        if job["id"] in losers:
            print(f"{job['id']}: skip (lost race '{job['race']}')")
            continue
        retried = {p for p in st if (t["retry"] % p) in titles}
        announced = t["finished"] in titles if done else t["gave_up"] in titles
        dec = decide(enabled=job.get("enabled", True),
                     deps_done=all(dep in finished for dep in job.get("depends_on", [])),
                     max_parts=job.get("max_parts", 3), statuses=st, done=done, retried=retried,
                     announced=announced, account_busy=busy[job["account"]])
        print(f"{job['id']}: {dec.action.value} part {dec.part} ({dec.reason})")
        try:
            failures += act(job, accounts, hosts[job["id"]], dec, t, busy, reserved, dry)
        except RuntimeError as e:
            failures += 1
            open_issue(f"{ISSUE_PREFIX} {job['id']} runner error", f"```\n{e}\n```", dry)
    return 1 if failures else 0


def race_losers(jobs: list[dict], statuses: dict, done_by: dict, accounts: dict, dry: bool) -> set[str]:
    """Jobs that lost their race. Their still-queued part is deleted so it never takes a GPU."""
    groups: dict[str, list[dict]] = {}
    for j in jobs:
        if j.get("race") and j.get("enabled", True):
            groups.setdefault(j["race"], []).append(j)
    losers = set()
    for name, members in groups.items():
        leader = race_leaders([m["id"] for m in members], statuses, done_by)
        if leader is None:
            continue
        for m in members:
            if m["id"] == leader:
                continue
            losers.add(m["id"])
            st = statuses[m["id"]]
            if st and st[max(st)] == "QUEUED":
                ref = f"{accounts[m['account']]}/{m['slug']}-p{max(st)}"
                print(f"race '{name}': {leader} started first; deleting queued {ref}")
                if not dry:
                    delete_kernel(m["account"], ref)
    return losers


def reservations(jobs: list[dict], finished: set[str], losers: set[str], titles: set[str]) -> dict[str, set[str]]:
    """Account -> unfinished jobs living on it. Another job may not use such an
    account as its fallback, so it cannot take the quota that run still needs."""
    res: dict[str, set[str]] = {}
    for j in jobs:
        over = j["id"] in finished or j["id"] in losers or titles_for(j["id"])["gave_up"] in titles
        if j.get("enabled", True) and not over:
            res.setdefault(j["account"], set()).add(j["id"])
    return res


def pick_account(job: dict, busy: dict, reserved: dict) -> tuple[str, float] | None:
    """(account, session hours) for the next part: the current account while its weekly
    quota lasts, then the first free one of the job's fallback_accounts. None = wait."""
    for key in dict.fromkeys([job["account"], *job.get("fallback_accounts", [])]):
        if key != job["account"] and (busy[key] or reserved.get(key, set()) - {job["id"]}):
            print(f"{job['id']}: fallback account {key} is in use by another run")
            continue
        left = gpu_hours_left(key)
        hours = session_hours(job.get("max_hours", 11.0), left)
        if hours is not None:
            return key, hours
        print(f"{job['id']}: account {key} cannot take the next part ({left:.1f} GPU-h left)")
    return None


def act(job: dict, accounts: dict, hosts: dict, dec, t: dict, busy: dict, reserved: dict, dry: bool) -> int:
    ref = f"{accounts[job['account']]}/{job['slug']}-p{dec.part}"
    if dec.action in (Action.LAUNCH, Action.RETRY):
        picked = pick_account(job, busy, reserved)
        if picked is None:
            print(f"{job['id']}: waits for GPU quota")
            return 0
        key, hours = picked
        previous = hosts.get(dec.part - 1, key)
        moved = previous != key
        if moved and not dry and not copy_checkpoint(job, dec.part - 1, previous, key, accounts):
            print(f"{job['id']}: checkpoint is still processing on account {key}; launches next tick")
            busy[key] = True
            return 0
        if dec.action is Action.RETRY:
            open_issue(t["retry"] % dec.part,
                       f"`{ref}` ended with an error; retrying once.\n\n```\n{log_tail(job['account'], ref)}\n```", dry)
        if not dry:
            print("pushed", push_part({**job, "account": key}, accounts[key], dec.part, hours,
                                      checkpoint_dataset(job, dec.part - 1) if moved else None))
        busy[key] = True
    elif dec.action is Action.FINISHED:
        open_issue(t["finished"], f"`{job['id']}` wrote DONE in `{ref}`. Checkpoints are in that notebook's output "
                                  f"(`ck_{job['id']}/best.pt`).", dry)
    elif dec.action is Action.GIVE_UP:
        open_issue(t["gave_up"], f"{dec.reason}.\n\n```\n{log_tail(job['account'], ref)}\n```", dry)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tick"])
    ap.add_argument("--queue", type=Path, default=ROOT / "queue.yaml")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    return tick(a.queue, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
