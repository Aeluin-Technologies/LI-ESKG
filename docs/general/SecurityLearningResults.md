# Independent defensive implementation review of U1

**One admission-order blocker at ca955dc.** Scope covers 14f41b9 through ca955dc, LearningProtocol.md, both pending general_learning JSONL files and supplied BuildBuddy logs. I inspected existing evidence without running tests. Local tracked staging matched 560/560 files at 0ba7843, 561/561 at ccd0f72 and 563/563 at ca955dc.

## U1-S1 — validate forecast rows before training enumeration

In crates/li-inference/src/population/general/learning.rs, learn_predict checks forecast length and queries at line 290. It enumerates training worlds at lines 294–300 before replacing rows and compiling the forecast at lines 314–318. A malformed field count, invalid source or document reference, unsupported time or mismatched field type can therefore survive until after all training work. This violates the protocol's pre-enumeration shape requirement. The aggregate budget still applies and no partial prediction is returned.

Validate forecast rows against the shared schema, trajectories and every scenario before the first training update. Keep forecast values out of the training likelihood. Require a regression combining an invalid forecast with contradictory training reviews and verify that invalid input wins before infeasibility. Recheck cancellation and forecast isolation after the correction.

## Other controls

- The private binding has a closed request schema, bounded decoded JSON, no guides or forecast reviews, a single projection, sanitized errors and a 2 MiB limit on both encoding passes. The existing encoder retains its global ceiling. Results carry private_learning_v1 and publishable=false. They include confidential worlds, weights and evidence. Host authorization, independent populations, review provenance and downstream fencing remain external obligations.
- Admission covers roster sizes, exact coverage, local pair ordering, integer review rates, fixed documents across scenarios, prior compatibility and combined solver costs including contradictory worlds. Compilation and wire allocations have separate bounds. Charges are admission estimates. No peak-memory guarantee follows. Prior normalization includes all worlds. Impossible responses are excluded separately from numeric loss. Historical exact traversal retains canonical ordering.
- The Rust callback checks compilation, subset construction, world visits, evidence recovery and final return. The small native fixture verifies withdrawal at every observed poll. Python checks signals periodically and at entry and exit. This is cooperative cancellation. No distributed revocation or publication contract was exercised.

## Execution evidence

[native9a](https://app.buildbuddy.io/invocation/1e67814f-025d-42eb-98b9-23c2ea85f614) passed two targets. [oracle9a](https://app.buildbuddy.io/invocation/443345d7-3190-431f-a888-653007e861aa) passed three including the historical oracle and literal suite. [run9a](https://app.buildbuddy.io/invocation/992a9a1c-f152-4230-b1de-66c61a5cee5c) passed four including native and workspace tests. Both pending JSON objects matched the run9a results. The 35-case oracle reported maximum error 7.82e-14. Six arms each scored 15,000 pairs with 2,103 positives across 1,000 experiments and 2,000 paired whole-experiment resamples. Both artifacts contain aggregate results, retain abstention and deny publication and eligibility. These successful executions do not resolve U1-S1 or establish external validity.

## Follow-up at c9191bc — U1-S1 resolved

Forecast compilation now checks the shared schema and all scenarios before the first training traversal. The separate training law alone determines the posterior weights. The compiled forecast subsequently accepts only a validated replacement weight vector on unchanged support. Aggregate admission and cancellation remain in place.

Local staging matched 565/565 tracked files for each revision. [red9c](https://app.buildbuddy.io/invocation/c04162c2-384e-4632-975d-adedd0ddcfe3) reproduced the admission-order failure at 25be3f0. [fix9a](https://app.buildbuddy.io/invocation/ffeee62a-2910-4f60-abbe-c40a7572eb64) executed and passed all five targets at c9191bc, including malformed forecast precedence over contradictory reviews, reweighting, cancellation, budget and evidence checks. The gate preserves the original ca955dc provenance and scientific vetoes. I separately compared both rerun JSON objects with those snapshots. The oracle matched exactly. Only worker, usage and seconds differed in the simulation. No remaining blocker within this review scope.
