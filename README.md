# aether-runner

Keeps AETHER's Kaggle training moving with no laptop involved.

A full AETHER run takes 15–19 h, but a Kaggle session stops at 12 h and loses
its outputs if killed. So each run is split into **parts**:

1. The runner pushes part 1 (`<slug>-p1`) as a private Kaggle script that
   clones the pinned AETHER commit and trains with `--max-hours`.
2. Before the session limit, `train.py` stops cleanly after an epoch, leaving
   `last.pt`, `best.pt` and `history.csv` in the notebook output.
3. On a later tick the runner sees the part is `COMPLETE` without a `DONE`
   marker and pushes part 2, attaching part 1's output. Part 2 resumes from
   `last.pt` with optimizer, scheduler, RNG and best score intact.
4. When `train.py` finishes the last epoch it writes `DONE`; the runner opens
   a GitHub issue "… finished" (GitHub notifies you by email / app).

Failures: a failed part is retried once (issue "… part N failed, retried");
a second failure, or running out of parts, opens "… needs attention" with the
last log lines.

## Pieces
- `queue.yaml` — accounts and approved jobs. Push a change and the runner ticks immediately.
- `runner/decide.py` — pure decision logic (unit-tested in `tests/`).
- `runner/runner.py` — Kaggle CLI + `gh` I/O; stateless (re-reads Kaggle and issues every tick).
- `runner/part_template.py` — the script each Kaggle part runs.
- `.github/workflows/heartbeat.yml` — ticks every 15 min in a self-renewing ~6 h job (GitHub's cron never fired here). **To pause everything:** `gh workflow disable heartbeat.yml`; to resume: `gh workflow enable heartbeat.yml && gh workflow run heartbeat.yml`.
- `.github/workflows/runner.yml` — one immediate tick when `queue.yaml` changes, or manually.

## Secrets
`KAGGLE_TOKEN_P` (pr4neeth), `KAGGLE_TOKEN_A` (browneyeskirethik),
`KAGGLE_TOKEN_K` (kapilkannaa). Rotate a token on Kaggle and update it with
`gh secret set KAGGLE_TOKEN_X --repo Kirethik/aether-runner < token_file`.

## Rules
- One GPU job per account at a time (protects the ~30 GPU-h/week quota).
- Only approved runs go into `queue.yaml`; the runner never invents work.
- Kaggle's weekly quota is not visible to the CLI: if a push is refused, the
  runner opens an issue and retries on the next tick.
