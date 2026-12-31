# Development and handoff

[README](../README.md) · [Architecture](architecture.md) · [Demo plan](plan.md)

Run PowerShell commands from the CLEA repository root. The team reported that the final checkout was one commit ahead of its local `origin/main` reference. Refresh that reference before deciding what to push.

## Sender checklist

### Publish the backend revision

```powershell
Set-Location C:\Users\panda\Projects\clea
git fetch origin
git status --short --branch
git log --oneline origin/main..main
git log --oneline main..origin/main
git diff --stat origin/main..main
```

Confirm you are on `main`. Review the outgoing commit and check for unexpected files. If the remote has new work, coordinate with its author before integrating. If the only difference is the intended local work, publish and share the resulting revision.

```powershell
git push origin main
git rev-parse HEAD
git status --short --branch
```

The documentation archive can be distributed separately. If you also want the docs tracked, review the existing files before copying or merging them. Stage only the five intended paths, inspect the staged diff and publish the documentation commit.

```powershell
git add -- README.md AGENTS.md docs/plan.md docs/architecture.md docs/development.md
git diff --cached --check
git diff --cached --stat
git diff --cached
```

```powershell
git commit -m "docs: add CLEA dashboard integration and demo guide"
git push origin main
```

### Transfer the evidence

The source folder is Git-ignored. A push alone leaves the receiving developer without data. Review the 13 relative paths before creating the archive. Keep the archive in `traces/` so it stays ignored. The previous scan found no recognized credential patterns. Review the files again if they have changed.

```powershell
$handoff = '.\traces\dashboard-live-handoff-aa5d3e3d'
$files = @(Get-ChildItem -LiteralPath $handoff -File -Recurse -Force)
$files | Select-Object FullName, Length
if ($files.Count -ne 13) { throw 'Unexpected file count. Inspect the handoff before sharing.' }
```

After review, compress the **directory itself** to preserve its top-level name. Create a new archive on each attempt.

```powershell
$archive = ".\traces\CLEA-evidence-$(Get-Date -Format 'yyyyMMdd-HHmmss').zip"
Compress-Archive -LiteralPath $handoff -DestinationPath $archive -ErrorAction Stop
Get-FileHash -LiteralPath $archive -Algorithm SHA256
```

Send the archive privately with its digest, the revision and the documentation. Exclude the rest of `traces/`, the virtual environment, any API keys and the original experiment databases. A digest lets the recipient compare copies. It cannot establish the authorship of a bundle.

## Receiving checkout

Use an authorized copy of the private repository. In a clean checkout on `main`, compare your revision with the one the sender shared. Resolve local work before updating.

```powershell
git status --short --branch
git pull --ff-only origin main
git rev-parse HEAD
git ls-files -- src/analytics/integrity.py src/experiments/provenance.py
uv sync --locked
uv run --no-sync python --version
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

The project declares Python 3.11+. The stabilization report recorded 267 passing tests. The preceding audit used Python 3.13.11. Python 3.11 and 3.12 coverage was not established in the handoff.

Replace the example archive path below with the file you received. Compare the printed digest with the sender's before extracting into a fresh location.

```powershell
$archive = 'C:\path\to\CLEA-evidence-YYYYMMDD-HHMMSS.zip'
Get-FileHash -LiteralPath $archive -Algorithm SHA256
```

```powershell
New-Item -ItemType Directory -Force -Path .\traces | Out-Null
$handoff = '.\traces\dashboard-live-handoff-aa5d3e3d'
if (Test-Path -LiteralPath $handoff) { throw 'Existing evidence directory. Use a clean checkout.' }
Expand-Archive -LiteralPath $archive -DestinationPath .\traces -ErrorAction Stop
```

## Verify the evidence

This check uses the published interfaces described by the backend team. Run it in a fresh shell without model credentials. The script clears provider settings only in its child Python process. After setup, disconnect the network for the offline rehearsal.

```powershell
@'
import os
from pathlib import Path
for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CLEA_MODEL"):
    os.environ.pop(key, None)

from analytics import load_analytics
from replay import load_bundle, playback

root = Path("traces/dashboard-live-handoff-aa5d3e3d")
report = load_analytics(root / "analytics.json")
print("Loaded", type(report).__name__)
bundles = [root / "experiment/evidence/representative.json"]
bundles.extend(
    root / "mitigation/bundles" / f"{arm}-{i:03d}.json"
    for arm in ("unguarded", "guarded")
    for i in range(1, 4)
)
for path in bundles:
    bundle = load_bundle(path)
    playback(bundle)
    print("Playback OK", path.relative_to(root))
print("Completed", len(bundles), "recorded playbacks")
'@ | uv run --no-sync python -
if ($LASTEXITCODE -ne 0) { throw 'Evidence check failed. Inspect the first error.' }
```

Expected result for this snapshot is one loaded analytics report and seven successful playbacks. Check any warnings about absent references or provenance before presenting. The single-bundle CLI is useful for inspecting a timeline independently.

```powershell
uv run --no-sync python -m replay.cli playback --bundle .\traces\dashboard-live-handoff-aa5d3e3d\mitigation\bundles\guarded-001.json
```

## Integrate Streamlit

The following entry point is a proposed convention. Inspect `dashboard/` and `pyproject.toml` first. If Streamlit is absent, the UI developer can add it with `uv add streamlit` and include the resulting dependency and lockfile changes. After implementing `dashboard/app.py`, launch it from the project root.

```powershell
uv run streamlit run dashboard/app.py
```

Resolve the evidence root from a configured local directory or the project root. Use the analytics model to discover actual fields. This inspection prints top-level keys without dumping the full evidence.

```python
from pathlib import Path
from analytics import load_analytics

root = Path("traces/dashboard-live-handoff-aa5d3e3d")
report = load_analytics(root / "analytics.json")
print(sorted(report.model_dump(mode="json").keys()))
```

Use a fixed list of local bundle paths as in the smoke check. On selection, load the chosen bundle and render the recorded timeline. Keep live execution out of automatic Streamlit reruns. A fresh replay would create new downstream requests and may produce a different result. The recorded demo works without it.

| Symptom | First check |
| --- | --- |
| Missing referenced files | Extract the complete folder. Check for a duplicated folder name or flattened archive. |
| Legacy bundle checksum error | Check that the receiving revision contains the stabilization fix. Compare original file bytes. Never recalculate the checksum to silence an error. |
| Analytics rejects a report | Confirm the report and inputs belong to the same export. Preserve the error and the original files. |
| Wrong `analytics` import | Run `uv run --no-sync python -c "import analytics; print(analytics.__file__)"` and confirm it resolves to the project. |
| Playback asks for a key | Check that the action calls `playback` and that the UI has no provider initialization at import time. |
| Missing rate or provenance | Show the exported status and warning. Preserve null values. |
