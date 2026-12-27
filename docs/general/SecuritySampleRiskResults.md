# Independent defensive implementation review of X2

**No outstanding blocker for private empirical research. All 500 sampler runs remain indeterminate.** Reviewed 017fea0 through 70ba0a8 against SampleRiskProtocol.md and its clarifications. I read existing artifacts without running builds. Local staging matched 591/591 tracked files at 66d1794, 592/592 at caf6a56 and 594/594 at 70ba0a8.

## Boundaries and arithmetic

The separate general_sample_risk_v1 route accepts only equal-weight draws, costs and allowances through the bounded decoder. It marks results private_sample_risk_v1, requires abstention, denies publication and caps both encoding passes at 16 KiB. Hypothetical labels are confidential and carry no authority. The host remains responsible for authorization, provenance and downstream fencing. No ordinary decision, receipt or publication path changes.

Rust validates 1–8,192 canonical draws of equal length 2–12 and costs in [0.001,1000] before masks or solver allocation. The protocol maximum is 3,928,769,280 work units and 8,651,264 bytes per call. Integer counts preserve repetitions and reconcile with per-row and total incidence. Empirical structural zeros are isolated from the positive X1 path. Ordered error counts remain below 2^53. Reconstruction requires a gap above 1e-12, anchored disjoint blocks, canonical labels and agreement with the minimum within 1e-10. Cooperative cancellation covers validation, tally, intersections, optimization, reconstruction and final return.

## Evidence and limits

[native10b](https://app.buildbuddy.io/invocation/7e91dc32-3ea1-4c0f-98ed-ee891bde0960) passed the native target including malformed draws, numerical ties, maximum dimensions, short budgets and cancellation at every observed poll of a small fixture. [oracle10d](https://app.buildbuddy.io/invocation/671427db-fb9e-4408-9f7c-2977bac786d2) passed all four targets including both X1 oracles and workspace tests. X2 agreed with direct enumeration for sizes 2–8, with maximum error below 1.12e-16 across original and replicated reversed samples.

[run10b](https://app.buildbuddy.io/invocation/1e0158fc-527d-4610-b661-b71ab1ced135) passed all five targets. X1 study results matched run10a except worker, usage and seconds. The X2 archive matched the worker log. Each of five methods accounted for 100 fresh rosters and 7,300 diagnostic components. Maximum independent rescoring error was below 1.05e-13. One restricted Binder tie under uniform split left 499 jointly unique Binder comparisons. Both other losses had 500 each. All reported intervals retained 2,000 resamples. Under the assumed exact law global empirical choices were worse in three Binder comparisons, one asymmetric comparison and nine VI comparisons. These are paired outcomes on shared populations. They justify no winner or convergence claim.

No draws or labels appear in aggregate reports. Parent telemetry excludes full child-process costs. The study retains abstention, ineligibility and publication denial.
