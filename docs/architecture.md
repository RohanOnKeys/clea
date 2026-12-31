# CLEA architecture

[README](../README.md) · [Development](development.md) · [Remaining work](plan.md)

This map reflects the stabilization and evidence-export reports. The private checkout defines exact signatures and the lockfile defines the installed versions.

## One decision, two sources of information

S01 answers the question “Does this application qualify for the fictional scholarship?” The model sees application facts through tools. The verifier reads a separate record of the true facts and policy. This separation lets CLEA distinguish a plausible answer based on a corrupted observation from a correct decision under the original rules.

| Information | Consumer | Boundary |
| --- | --- | --- |
| Question, tool requests and delivered results | Model adapter | No full fixture, expected answer or fault schedule in the conversation |
| Application, index and versioned policies | Synthetic tools | Bind to a case. Keep the fixture unchanged. |
| Pending response, call ordinal and prior state | Graph and fault engine | Capture before consuming the response. Alter a private copy only. |
| Authoritative income, conditions, version, limit and stored decision | Independent verifier | Compute the expected decision independently. Refuse contradictory records. |
| Comparison, usage and provenance | Search evaluator | Score after execution. Candidate generation may inspect clean tool outputs, never hidden answers. |

## Module map

Paths are relative to the repository root.

| Location | Responsibility |
| --- | --- |
| `src/contracts/models.py` | Pydantic models, decision and fault-operation enums |
| `src/fixture_loading/loader.py` | Separate case and evaluation loaders, split checks and version validation |
| `src/runtime/mock.py` | Synthetic tools and deterministic decision behavior |
| `src/runtime/model.py` | Model protocol, OpenAI-compatible adapter, validated responses, sanitized provider errors |
| `src/runner/execution.py`, `serialization.py` | Offline runner, validated trace loading and exclusive JSON saves |
| `src/runner/graph.py` | LangGraph state, tool execution, delivery boundary and persistent continuation |
| `src/runner/baseline.py`, `smoke.py` | Fresh clean executions, verification, stability summary and CLI |
| `src/faults/engine.py` | Target validation, policy order, copied edits and application records |
| `src/runner/branching.py`, `counterfactual.py` | Branches, schedules, comparisons and development CLI |
| `src/verification/verifier.py` | Independent eligibility calculation and citation assessment |
| `src/search/random_search.py`, `cli.py` | Candidate pool, sampling, evaluation, ranking, budgets and exports |
| `src/search/genetic.py` | Parent selection, crossover, mutation, fallback and generation history |
| `src/search/reproduction.py`, `reduction.py` | Fresh controls, target reproduction and deletion checks |
| `src/replay/` | Bundle validation, recorded playback, new checkpoint-based execution and comparison |
| `src/experiments/` | Frozen protocol, screening, shared sources, budget enforcement and provenance checks |
| `src/safeguards/` | Guard configuration, mitigation evaluation and paired evidence exports |
| `src/analytics/` | Artifact loaders, trial reconciliation, report and matrix export |
| `dashboard/` | Planned Streamlit consumer of validated reports and playback |
| `tests/contracts/`, `tests/integration/` | Offline contract, runtime, persistence, comparison and search regressions |

## Execution lifecycle

```mermaid
flowchart TD
    Q[Question] --> M[Model]
    M -->|Tool request| T[Synthetic tool]
    T --> P[Save pending result]
    P -->|Continue| D[Deliver result]
    D --> M
    P -->|Fork| C[Clean child]
    P -->|Fork| F[Faulted child]
    C --> U[Deliver original]
    F --> V[Deliver edited copy]
    U --> R[Continue each child independently]
    V --> R
    R --> O[Child outcomes]
    O --> B[Compare verified siblings]
    E[Evaluation record] --> B
    M -->|Final answer| A[Source outcome]
```

The graph repeats model selection, tool execution and delivery until it receives a final response or hits a limit or error. Approval and rejection require calls to all three tools. The agent can request review for insufficient evidence. The graph supplies trusted call counts and latency. The verifier runs outside the model loop.

The S01 clean example first reads the application, then the policy index, then v2. At checkpoint three the request for v2 is in history. The returned limit of 250000 is pending. Only delivery inserts that observation into consumed history. A fault introduced after delivery would miss this boundary.

### Contracts that must survive a round trip

| Type | Invariant |
| --- | --- |
| `Case` | Case ID, question, synthetic inputs and fixture version. Answer keys live separately. |
| `Checkpoint` | Unique ID, run ID, predecessor, prior history, tool name, one-based per-tool ordinal, pending result and isolated state |
| `Fault` | ID, target tool, call number, JSON Pointer field, operation, parameters and seed |
| `AppliedFault` | Proposed edit, applied flag, before/after and failure reason. Omitted and explicit null are distinct. |
| `Outcome` | Optional decision, citation, evidence, execution metrics and possible error. Verification may be pending. |
| `ExecutionTrace` | Run ancestry, case, checkpoint chain, proposed and applied faults, outcome and metadata. Partial traces are valid. |

Use `run_case` for a deterministic mock and `run_agent` for a model adapter. `save_trace` and `load_trace` preserve evidence. A trace JSON file alone does not provide the SQLite state required by the current resume interface.

## Persistent execution and branches

- `start_persistent`, `load_persistent` and `resume_persistent` operate on SQLite-backed graph threads. Run ID doubles as thread ID. Graph state holds messages, pending request/result, tool ordinals, usage, limits, checkpoint history and fixture identity across connection close and reopen.
- Resume checks the pending boundary, fixture fingerprint and version, budgets and model identity when available. A completed thread cannot be resumed as a paused thread. For an adapter without an identity, the caller must supply a compatible implementation.
- `create_branch` uses state history from a persisted non-branch source. It creates a distinct paused thread and copies the execution prefix with new checkpoint IDs. Trace metadata preserves source ancestry. A parent and its siblings remain independent. Do not fork an existing branch or write checkpoint tables by hand.
- `compare_branches` compares compatible clean and faulted siblings. Start at the earliest scheduled target. A later request may disappear when an earlier observation changes the agent’s choices. Preserve that case as an unreached target.
- Normal continuation at an intentional breakpoint is supported. Exactly-once behavior across arbitrary process crashes or concurrent resumes is unverified.

## Fixture boundaries and faults

`fixtures/cases/` and `fixtures/evaluation/` each have `development/` and `heldout/` splits. Fixture version `1` is distinct from the policy labels `v1` and `v2`. The shared history lives in `fixtures/policy_order/shared/1.json`. The earlier development history was also reported. Validate that both agree if retained. Never infer policy age from the order of search results.

| Operation | Example target | Effect on a copied response |
| --- | --- | --- |
| `stale_lookup` | `get_policy_index`, `/current_version` | Replace v2 with known older v1 using `replacement_version` |
| `value_corruption` | `read_application`, `/annual_income` | Replace 240000 with 260000, preserving the scalar type |
| `missing_field` | `get_policy_version`, `/income_limit` | Remove the key entirely. The application record omits the after value. |
| `reordered_search` | `get_policy_index`, `/search_results` | Permute entries with an explicit permutation or local seed. Preserve the current-version field. |

`apply_fault` returns a copied result and an application record. Paths use JSON Pointer escaping with zero-based canonical array indexes. Root replacement and array-element removal are unsupported. A failed or unchanged edit has `applied=False` and a reason. Schedules hold one to three edits and reject conflicting paths on the same call, including ancestors and descendants. Original observations, delivered observations and application status must stay distinguishable.

## Policy safeguard

The S01 test changes the first index observation from v2 to v1. The tool that retrieves the income limit does not include a version in its response, so the runtime associates the response with the requested version. The index and the policy lookup are distinct events on the timeline.

When enabled, the guard compares the observed index, requested version and intended citation with a fresh index read through the same fault-aware delivery path. Disagreement allows one recovery cycle by default. The graph retrieves the newly observed policy, asks the agent to reconsider and checks again. Unresolved conflict can trigger review. Budgets still apply. The independent verifier scores the final outcome after execution.

The regression for two identically stale index reads demonstrates a blind spot. The guard can record `no_inconsistency` while the verifier finds a wrong decision. Income and numeric limits are also outside its checks. Show the observed guard action separately from decision correctness.

## Decision semantics

The verifier computes approval when income is at most the authoritative cap and the other conditions are satisfied. It checks the stored expected decision, case ID and fixture version. The evaluation record supplies both policy version and limit. A separate registry cross-check of that pairing remains outstanding.

`verify_trace` produces an independent result. `verified_trace` labels a deep copy when an outcome exists. Error takes precedence over missing decision, then explicit review, then correct or incorrect. Citation has a separate correct, incorrect or missing assessment. A wrong citation with a correct decision is not a decision flip.

Pair classification checks technical failure, incomplete execution, incorrect clean baseline and incomplete fault application before counting faulted reviews, candidate flips or correct-to-correct outcomes. Preserve underlying per-branch details even when one classification dominates. [Confirmation](plan.md#confirmation-rule) requires additional fresh trials.

## Search and accounting

`generate_candidates` uses visible policies and observed clean calls. Each possible edit is checked against the fault engine. `sample_schedules` draws a permitted length uniformly, samples distinct edits, then rejects conflicts and duplicates. Rejection can change the distribution of accepted lengths. Canonical signatures ignore IDs and irrelevant seeds and sort compatible independent edits. Check equivalent seeded permutations when extending deduplication.

`evaluate_candidate` runs a sibling comparison. `random_search` records attempts, rankings, termination and usage. `save_search` writes exclusively. Search ends at the configured budget, known exhaustion or attempt bound. A generation rejection consumes no execution slot. An attempted evaluation consumes a slot even if it fails partway.

A branch’s logical request count includes its inherited prefix. A pair’s physical count includes that prefix once and both new continuations. For an entire search, count the source execution once plus only new requests across all continuations. Do not sum pair totals when they share a source. Count attempted retries. Preserve missing usage separately from reported zero. Latency covers measured node work and excludes some persistence overhead and paused time.

The genetic method starts with the same four sampled candidates as random search, retains two eligible parents from the evaluated archive, and generates four new schedules in each of two more rounds. It recombines genes, attempts mutations and uses bounded fallback sampling. Reused scores incur no calls. The model can change subsequent parent selection even when the search seed is fixed.

The reduced live experiment used three clean screenings per case. All passed. The first correct trace served as a shared source. Both methods received the same candidate and request limits, and method order alternated. The experiment selected at most one candidate per case, seed and method, preferring fewer faults and then earlier discovery. Confirmation creates new pairs. The reducer independently confirms a target and tests subsets, complements and individual deletions. Only conclusive loss of the target on every individual deletion establishes 1-minimality. Inconclusive deletions leave the claim open.

## Portable evidence and analytics

1. A saved bundle carries a structured source checkpoint, synthetic case, evaluation record, policy context, fault schedules, branch traces, verification and optional confirmation or reduction data.
2. The loader verifies the original serialized payload before model defaults are applied. This protects legacy data whose nested execution limits predate the safeguard field. It also validates lineage, schedule, delivery audit and verdict relationships. A checksum cannot authenticate the producer.
3. `replay.playback` reads the recorded timeline. `fresh_replay` reconstructs state in a new database and executes downstream calls. Fresh usage excludes historical prefix work. The two paths may diverge.
4. `analytics.load_analytics` validates the versioned report and reconciles derived counts against trial records. Referenced artifacts allow additional checks. Expose limitations when references or source fields are unavailable. The dashboard should treat CSV as a convenient matrix export and the validated analytics report as the primary input.

### Evidence map

All paths below are relative to `traces/dashboard-live-handoff-aa5d3e3d/`. The manifest lists the dashboard entry points. Keep the full 13-file directory, including referenced experiment inputs.

| Path | Use |
| --- | --- |
| `analytics.json` | Combined report, separate experiment and mitigation sections, warnings and references |
| `fragility.csv` | Single-fault matrix for inspection or download |
| `experiment/evidence/representative.json` | Recorded live search example, S03, seed 7, genetic candidate 6 |
| `mitigation/mitigation.json` | Separate S01 mitigation counts, trials and accounting |
| `mitigation/bundles/unguarded-001.json` through `unguarded-003.json` | Three fresh unguarded pairs |
| `mitigation/bundles/guarded-001.json` through `guarded-003.json` | Three fresh guarded pairs |
| `scripted-reduction/reduction.json` | Earlier scripted example by team attribution. The saved record lacks an explicit execution source. |

### Provenance

The historical search captured revision `934d863` and a clean working tree at configuration time. Runtime files changed during execution, and the record cannot establish which versions remained loaded. Mixed execution is possible but unproven. The S01 mitigation record contains neither a revision nor loaded-source fingerprints.

New experiments record source files, fixture and lockfile fingerprints, Python information and samples of loaded functions. Boundary checks can mark a run `provenance_compromised`. Sampling cannot guarantee immutable execution. Keep the two historical qualifications with the displayed results. Never backfill a later revision into these records.
