# Working on CLEA

Read [README](README.md), [the plan](docs/plan.md) and [the architecture](docs/architecture.md). The next planned work is the Streamlit interface, offline integration and demo. Confirm current state from the checkout before editing.

## Repository workflow

- Inspect `git status --short --branch`, `git log -1 --oneline`, existing files under `dashboard/` and relevant tests. Preserve the developer’s staged, unstaged and untracked changes.
- The team uses direct pushes to `main`. Leave staging, commits and pushes to the developer unless explicitly requested. Coordinate with teammates before editing shared files. Avoid force pushes, hard resets, automatic branch creation and PRs.
- Scope work to the requested task. Keep the backend API and CLI compatible. Discuss changes to scoring, frozen fixtures or experiment semantics with the team. Update dependency declarations and `uv.lock` together when adding a dependency.
- Keep new dashboard code under `dashboard/` unless the existing project uses a different layout. Document the actual entry point once it exists.

## Data and execution

- Use the complete local `traces/dashboard-live-handoff-aa5d3e3d/` folder. Keep traces, SQLite files, environment files and generated archives out of Git. Use temporary paths in tests. Never modify the original evidence to make validation pass.
- Use `analytics.load_analytics` and the public replay interfaces. Display validation failures or missing data explicitly. Derive displayed values from loaded records. The reported counts in the docs are acceptance checks for this dataset.
- Default to playback. No provider calls on import, page load, widget changes, automatic reruns or tests. Fresh model execution needs an explicit request and a bounded budget. Never expose credentials, raw provider responses or authorization headers.
- Keep the answer key and verifier data outside the agent and guard. The model receives only the question and the delivered conversation. Faults modify copies before delivery. Preserve parent state, siblings, original observations and the difference between missing and null.
- Maintain separate views for held-out discovery, fresh confirmation, S01 mitigation and scripted reduction. Playback describes how evidence is viewed. Preserve its original source and any unavailable provenance fields.
- Treat reviews separately from approvals and rejections. A candidate flip requires a valid comparison. [Confirmation](docs/plan.md#confirmation-rule) requires fresh trials. Preserve partial, technical and invalid results. Never count a shared request twice.
- The guard measures policy consistency. Repeated stale responses can agree. Keep that limitation visible. Preserve the original serialized payload through checksum validation before applying defaults.

## Verification

Run the focused tests for the change and the repository checks from the root.

```powershell
uv sync --locked
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
git diff --check
git status --short --branch
```

Inspect untracked files separately. For UI tasks, also run the [seven-playback check](docs/development.md#verify-the-evidence), test a missing file and check offline behavior after dependencies are installed. Report the files changed, checks performed, any remaining gaps and whether a live request occurred. Never report historical test counts as a fresh run.
