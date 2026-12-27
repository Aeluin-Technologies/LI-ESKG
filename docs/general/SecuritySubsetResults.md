# Independent defensive implementation review of X1

**No outstanding blocker for the private reference at a90266d.** Reviewed 4b37504 through a90266d against SubsetProtocol.md including the binding clarifications. I read existing artifacts without running builds. This review covers the solver, private adapter, study code and preliminary execution evidence. The 100-population outcomes are outside this disposition.

## Admission, isolation and resources

The closed binding uses the existing bounded decoder, an explicit private_subset_v1 origin, publishable=false, sanitized errors and a 256 KiB ceiling on both encoding passes. The host must authorize the complete population, protect the returned statistics and revalidate later use. The response exposes no inferred labels or publication capability. The study keeps simulated truth separate from solver requests, checks provenance and abstention, deduplicates action sets and preserves missing choices on ties.

Before compilation the reference validates 2–12 rows, 1–64 trajectories, 1–4 scenarios, the population prior, finite costs in [0.001,1000] and up to 512 canonical actions of exactly n labels. Both reservations match the frozen formulas. At maximum dimensions they reach 8,309,669,888 work units and 8,323,584 bytes per call. The intersection charge applies even without submitted actions. Scenario tables are reused sequentially and intersections are streamed. Compiler, codec and host costs remain separate. The study uses up to three child processes. Parent telemetry cannot establish total process-tree costs.

## Arithmetic and withdrawal

The centered log bound of 280 precedes solver exponentiation and includes the scenario weight, a trajectory prior and rate allowance per row, and worst row contrasts. With Bell(12) below exp(16), the bound leaves binary64 headroom for positive normalized terms and loss scaling. Structural zeros in impossible counts remain separate. Compensated reductions, positive normal checks, independent tail sums and consistency checks cover row, count, scenario and block masses. Absolute offsets are restored for evidence only. Distinct partitions retain equal runner-up costs.

The Rust callback covers phase boundaries, mask loops, long split and intersection traversals, action scoring and final return. Python checks signals periodically and at entry and exit. Cancellation is cooperative. The every-poll regression covers a two-row fixture.

## Evidence

Local staging matched 576/576 tracked files at eca9995 for [native10a](https://app.buildbuddy.io/invocation/6b17361f-da32-42f7-9291-486a8ede7ac6) and 579/579 at a4f6152 for [oracle10c](https://app.buildbuddy.io/invocation/cfc85079-4e3b-4908-b9a1-42ea2d5b626f). The former passed both executed targets including native budget, cancellation, canonicality and tie checks. The latter passed all three targets including both earlier oracles. Four X1 preliminary tests passed. The 35 exhaustive cases reported maximum error 7.82e-14 and the five twelve-row profile checks 3.34e-16 or less. The reviewed solver and binding are unchanged from their respective tested revisions. The subsequent study harness requires separate execution evidence.

## Follow-up through 04a9602 — no remaining private-study blocker

[run10a](https://app.buildbuddy.io/invocation/92c65a79-596c-4f67-abad-c09e291b3dd9) executed and passed five targets at a90266d. [all10a](https://app.buildbuddy.io/invocation/0e51e36c-00eb-4e03-a5eb-7c4ef408c779) executed and passed two at 04a9602, including expanded oracle checks for state symmetry and malformed typed inputs. Local tracked staging matched 580/580 and 581/581 files respectively. All three pending JSON objects matched the corresponding worker results. Both oracle reruns agreed.

All 100 complete rosters and five methods are accounted for. Each method retained 7,300 component checks, with constant components preserving indeterminate status throughout. All 500 runs abstained. Restricted sets missed the exact Binder optimum in 350 comparisons at the specified risk tolerance. The draws do not constitute independent populations. All reported regret intervals retained 2,000 whole-roster resamples. The study telemetry labels parent usage separately.

The added independent Python verifier materializes a fixed 4,213,597 × 12 uint16 mask table for synthetic roster zero, traverses worlds in chunks of 32,768 and checks 512 supplied actions. This allocation belongs to the standalone oracle. The Rust reference remains unchanged. Maximum absolute discrepancy was 2.56e-15 or less. Oracle peak RSS was 378,012 KiB. No labels or worlds appear in the three aggregate reports. All preserve abstention, ineligibility and publication denial. This check covers one informative twelve-row fixture and confers no production or convergence assurance.
