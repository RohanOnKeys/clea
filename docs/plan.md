# CLEA delivery plan

[README](../README.md) · [Development](development.md) · [Architecture](architecture.md)

**Handoff date · 31 December 2026**  
The next work is frontend integration, a clean installation test and submission. The backend and data export are complete according to the team reports. Verify the sender’s final revision before recording.

## Implementation history

| Stage | Delivered | Evidence |
| --- | --- | --- |
| M0.1–M0.2 | Shared contracts and deterministic offline runner | Saved trace with pre-delivery checkpoints |
| M1.1–M1.4 | Synthetic fixtures, verifier, model adapter and persistence | Clean S01 run, reconstructed resume, separate evaluation records |
| M2.1–M2.3 | Four operators, isolated branches and random search | Applied, failed and unreached fault records |
| M3.1–M3.3 | Genetic search, confirmation, reduction and replay | Scripted interaction test reduced A+B+C to A+B. Portable playback and fresh replay implemented. |
| M4.1–M4.3 | Controlled comparison, safeguard and analytics | Held-out search, separate S01 mitigation study, report and CSV |
| M4.4 stabilization | Legacy integrity, analytics reconciliation and future provenance checks | 267 tests reported passing. Final export reloaded and seven recorded playbacks passed. |

## M5.1 · Build the dashboard

Start with the [offline smoke check](development.md#verify-the-evidence). A single reviewer should be able to answer these questions without credentials.

| View | Question to answer | Acceptance check |
| --- | --- | --- |
| Search comparison | Did either method confirm failures on more cases? | Display confirmed/tested pairs and discovery yield separately. Show both, only random, only genetic and neither. |
| Evidence explorer | What did the model actually see? | Show original and delivered values, call ordinal, policy, decision, verifier and citation on each branch. Make all seven recordings selectable. |
| Human impact | Which way did the decision change? | Count false rejections, false approvals, correct decisions and reviews by trial. Keep technical and invalid trials visible. |
| Fragility matrix | Which single changes correlated with wrong decisions? | Show each tool × operator cell as wrong/valid, with a separate review count. Preserve unsupported and untested states. Keep multi-fault trials separate. |
| Safeguard | Did a fresh policy read help on S01? | Show all three trials per arm, the six clean controls and any recovery actions. Include the repeated-staleness limitation. |
| Reduction | Which edits were necessary in the scripted test? | Show the record’s actual subset history and status. Preserve the source warning. |

Recorded playback is the default. A fresh execution would use new requests and may diverge. Any future live action needs explicit user initiation, a visible request budget and separate output. Keep credentials off screen.

## M5.2 · Reconcile the dashboard

### Confirmation rule

A discovery candidate needs a correct clean decision, a wrong faulted decision and every intended fault applied. A confirmed result requires three fresh valid pairs with all clean controls correct and the same wrong faulted decision in every pair. Reviews, incomplete executions and missed edits cannot qualify. The six selected search candidates each contained one fault. No live multi-fault reduction was demonstrated.

### Search acceptance values

These are snapshot checks, never constants for UI rendering. The reduced protocol used S03, S05 and S06, one seed (7), and 12 attempts per method and case. All nine clean screens passed. The cases contain two eligible applicants and one ineligible applicant.

| Measure | Random | Genetic | Across methods |
| --- | ---: | ---: | ---: |
| Completed searches | 3 | 3 | 6 |
| Attempts | 36 | 36 | 72 |
| Valid comparisons | 34 | 34 | 68 |
| Invalid schedules | 1 | 2 | 3 |
| Technical failures | 1 | 0 | 1 |
| Candidate flips | 14 | 16 | 30 |
| False approvals | 7 | 5 | 12 |
| False rejections | 7 | 11 | 18 |
| Reviews | 3 | 6 | 9 |
| Confirmed / tested case–seed pairs | 3/3 | 3/3 | 3 shared successes |

Both methods confirmed the same three case–seed pairs. Each method had zero exclusive successes. Neither failed on a matched pair. Six method-specific confirmations used 18 fresh clean/faulted pairs. Discovery trials include overlapping schedules and repeated cases, so the 30 flips cannot be described as 30 distinct confirmed failures.

The 68 valid comparisons comprise 18 false rejections, 12 false approvals, 22 correct approvals, 7 correct rejections and 9 reviews. Valid reviews remain in a matrix cell denominator. A cell with two reviews and no wrong decisions should show 0/2 wrong and 2 reviews. When there are no valid observations, show the recorded status and leave the percentage unavailable.

### S01 safeguard acceptance values

| Faulted decision | Guard off | Guard on |
| --- | ---: | ---: |
| Wrong | 2 | 0 |
| Correct | 1 | 3 |
| Review | 0 | 0 |
| Correct clean controls | 3/3 | 3/3 |

Every scheduled edit applied. The guard logged three recovery attempts and three successful recoveries. The unguarded arm did not meet the three-of-three confirmation rule. The arms ran independently. Pair numbers identify display order and cannot establish which individual outcome the guard caused. The observed change from 2/3 wrong to 0/3 applies to this development case only.

### Physical usage

| Study | Model requests | Input tokens | Output tokens |
| --- | ---: | ---: | ---: |
| Held-out search | 568 | 152,335 | 17,955 |
| S01 mitigation | 51 | 14,430 | 1,697 |
| Combined disjoint executions | 619 | 166,765 | 19,652 |

The search includes 36 screening, 388 search and 144 confirmation requests. No usage was missing in either study. The recorded totals are application counters and exclude unrelated pilots. Seven offline playbacks add zero model requests. Only usage is combined across studies.

## M5.3 · Rehearse and release

Suggested four-minute recording, subject to the current participant instructions.

| Time | What to show |
| --- | --- |
| 0:00–0:35 | Introduce S01, the synthetic rule and the clean approval. |
| 0:35–1:15 | Open a recorded unguarded S01 error. Show the first index value changing from v2 to v1 and inspect the actual decision. |
| 1:15–2:10 | Switch explicitly to the held-out study. Show equal budgets, the 3/3 tie and 14 versus 16 discovery flips. |
| 2:10–3:05 | Open the S03 representative recording and show independent verification. Explain the three-pair rule. Label any reducer clip scripted and use its actual result. |
| 3:05–4:00 | Return to S01. Show 2/3 versus 0/3 wrong, the clean controls, the fresh check and the risk of two agreeing stale reads. |

The A+B+C → A+B interaction belongs to a controlled test. The included scripted reduction may show a schedule already 1-minimal. Use the evidence displayed on screen. No need for paid calls during recording.

- [ ] Confirm checkout revision, install from the lockfile on a second machine and run the seven-playback check offline.
- [ ] Test missing or invalid evidence using disposable copies. Verify that no automatic rerun calls a provider.
- [ ] Compare every dashboard value to the exported records. Display the historical source limitations in [Architecture](architecture.md#provenance).
- [ ] Prepare five slides on the applicant, injected fault, search, measured results and safeguard. Caption the video and distinguish recorded live evidence from scripted examples.
- [ ] Verify submission formats, duration, deadline, repository permissions and video access through the participant portal and qualification email. Retain the submission receipt.

Internal planning targets were a 31 December feature freeze at 18:00 IST, packaging on 1 January 2027 and an upload buffer on 2 January. The team should verify the official cutoff separately.
