# CLEA

**Can a stale tool response cost an eligible student a scholarship?** CLEA runs a model twice from the same checkpoint, changes a tool response on one branch, and checks both decisions against independent rules. Every applicant and policy in this project is fictional.

For applicant S01, the current income cap is ₹2,50,000 and annual income is ₹2,40,000. The applicant satisfies every other condition. The experiment changed the first policy index response from v2 to v1, which points to an older ₹2,00,000 cap. The unguarded agent got two of three faulted decisions wrong. With a fresh policy check, it got all three right. Six clean controls were correct. This small test measures one case and one failure mode.

## Start with recorded playback

**Next task · M5.1, Streamlit dashboard.** The backend team reported 267 passing tests and seven successful credential-free playbacks on 31 December 2026. Verify the receiving checkout includes the stabilization changes. The handoff requires three separate items.

| Item | What to do with it |
| --- | --- |
| Private repository | Use the shared revision of `main` with `src/`, `fixtures/`, `tests/`, `pyproject.toml` and `uv.lock`. |
| Evidence folder | Extract the complete 13-file `dashboard-live-handoff-aa5d3e3d/` under `traces/`. Git ignores this directory. Preserve all relative paths. |
| Documentation | Place these five Markdown files at repository-relative paths after checking for local changes. |

From the repository root in PowerShell, with Python 3.11+ and uv installed, run the following. Dependency installation may need a network connection. Recorded playback needs neither an API key nor the original SQLite databases.

```powershell
git status --short --branch
git log -1 --oneline
uv sync --locked
$handoff = '.\traces\dashboard-live-handoff-aa5d3e3d'
uv run --no-sync python -m replay.cli playback --bundle "$handoff\experiment\evidence\representative.json"
```

Open [the development guide](docs/development.md) to verify all seven bundles and load the dashboard report. Start the UI with the exported data. The Streamlit entry point and dependency setup are part of the remaining frontend work.

## What the dashboard should show

The recorded live search used `gpt-4.1-mini`, three held-out synthetic cases (S03, S05, S06), seed 7 and 12 candidate attempts per method per case. All nine screening runs passed.

| Search measure | Random | Genetic |
| --- | ---: | ---: |
| Confirmed case–seed pairs / tested pairs | 3/3 | 3/3 |
| Candidate flips / valid discovery trials | 14/34 | 16/34 |
| Candidate attempts | 36 | 36 |
| Search / confirmation model requests | 192 / 78 | 196 / 66 |

**Both methods confirmed a flip on all three cases.** Genetic search produced two more candidate flips. The sample is too small to establish general superiority. The six selected single-fault schedules each passed three fresh paired checks. The S01 safeguard study used separate development runs. It is excluded from these rates.

| Guide | Use it for |
| --- | --- |
| [Execution plan](docs/plan.md) | Dashboard acceptance checks, figures for the demo, recording sequence and release gates |
| [Development](docs/development.md) | Transfer, clean setup, offline checks, integration and troubleshooting |
| [Architecture](docs/architecture.md) | Checkpoint behavior, data contracts, scoring and provenance |
| [Agent instructions](AGENTS.md) | Working rules for coding assistants |

**Evidence limits.** Source files changed during the historical search. The exact code loaded throughout that run cannot be established. The mitigation record lacks revision and loaded-source fingerprints. The separate reduction example was described as scripted by the team. Its original execution-source field is unavailable. Keep these qualifications visible when presenting the results.
