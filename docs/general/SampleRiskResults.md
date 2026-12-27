# X2 — Does global empirical minimization reduce exact risk?

**Yes on average in this matched simulation. Individual outcomes can
worsen.** The [prospective design](SampleRiskProtocol.md) was fixed
after [X1](SubsetResults.md) and uses 100 fresh synthetic populations.
The only change within a comparison is which actions the decision
procedure may consider. Both use the same draws, costs, data and
diagnostic gate. Both abstain. See the [mathematical review](MathSampleRiskResults.md)
and [defensive review](SecuritySampleRiskResults.md).

## What the two searches optimize

For each population of 12 records and each of the five samplers, the
existing decision routine scores two extremes and 64 evenly spaced
draws after deduplication. The [new private solver](../../crates/li-inference/src/population/general/subset/empirical.rs)
searches all 4,213,597 partitions by dynamic programming. It can select
an action absent from all draws. The distribution for evaluating both
searches includes every one of the 4,096 draws with its multiplicity.
Neither search knows the exact posterior or the generating labels.

The solver counts whole blocks and verifies row incidence and total
block counts. Integral contributions to Binder are accumulated before
scaling. The whole-block table also suffices for expected normalized VI.
Unobserved blocks have zero empirical mass. The positive-support checks
for the exact posterior remain separate. The second-best partition
retains multiplicity. A gap at most 10⁻¹² suppresses labels.
A unique choice is reconstructed in least-row order and rescored.
The Python `general_sample_risk_v1` binding accepts unverified private
draws, costs and limits. It denies publication. Callers must protect
any hypothetical labels. No change to ordinary decisions, MAP, priors,
journal, receipts or production defaults.

## Outcomes under the exact law

For each action the [study](supplements/general_sample_risk_study.jsonl)
distinguishes empirical risk from expected risk under the exact X1 law.
The table reports exact posterior risk of the global empirical choice
relative to the restricted empirical choice, using tolerance 10⁻¹⁰.
All methods share the 100 populations. Their totals count comparisons.

| Loss | Jointly unique | Lower | Higher | Equal | Global choice outside restricted set | Restricted set misses exact optimum out of 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Binder | 499 | 338 | 3 | 158 | 341 | 339 |
| Binder 2 to 1 | 500 | 90 | 1 | 409 | 91 | 91 |
| Normalized VI | 500 | 245 | 9 | 246 | 254 | 250 |

A global empirical action outside the restricted set need not improve
exact risk. For example, collapsed Gibbs with Binder produced 65 such
actions, 64 improvements and one reversal. On the full 500 runs the
restricted choices showed 11 Binder, 6 asymmetric and 7 VI within-set
ranking errors, conditional on 499, 500 and 500 unique restricted
choices respectively.

| Method | Binder | Binder 2 to 1 | Normalized VI |
| --- | ---: | ---: | ---: |
| Auxiliary | −.006331 | −.001937 | −.009604 |
| Partial | −.006306 | −.002011 | −.008760 |
| Collapsed | −.005886 | −.002208 | −.009589 |
| Uniform split | −.005443 | −.002273 | −.008266 |
| Guided split | −.006226 | −.002322 | −.009135 |

Entries are mean paired differences in exact risk, global minus restricted.
All 15 pointwise 95% intervals lie below zero using 2,000 paired
whole-population resamples each. No adjustment for simultaneous inference.
The sole tie involved the restricted uniform split Binder choice. Its
paired mean uses 99 populations with interval [−.006415, −.004500].
On those 99 the mean excess over the exact optimum fell from .005471
to .00002777. The global-only estimate using all 100 was .00002750.
Both denominators remain in the aggregate. No tie was resolved by fiat.

There was no best-sampler selection. These results concern expected
loss under a known simulated law. They say nothing conclusive about
realized identity error, performance on larger populations or a risk
bound for automatic merges. Five empirical interchain gaps exceeded .10.
There were 26,768 constant-component vetoes among 36,500 monitored traces,
including the unavoidable binary scenario veto. **All 500 runs remain
indeterminate.** The retained telemetry covers parent resource use and
wall time. It does not measure total child CPU or simultaneous peak RSS.

## Checks and reproducibility

Use the [BuildBuddy archive recipe](Implementation.md) with the
[manifest](supplements/manifest.json) and pinned Linux targets. All runs
below disabled test-result reuse.

* After the expected [missing Rust interface](https://app.buildbuddy.io/invocation/c8357bd6-e202-4794-b050-0dff382556aa)
  failure, [66d1794](https://app.buildbuddy.io/invocation/7e91dc32-3ea1-4c0f-98ed-ee891bde0960)
  passed `//:native`, including cancellation, invalid shapes, cost bounds,
  maximum dimensions and ties. [caf6a56](https://app.buildbuddy.io/invocation/671427db-fb9e-4408-9f7c-2977bac786d2)
  passed `//:general_sample_risk_oracle //:general_subset_oracle //:general_subset_exhaustive //:workspace_tests`.
  The [empirical oracle](supplements/general_sample_risk_oracle.jsonl)
  enumerated all actions for sizes 2 through 8 on 119 draws and reversed
  triplicates. Both optimum values agreed within 1.12 × 10⁻¹⁶. All
  unique labels and tie decisions agreed.
* After the [missing harness](https://app.buildbuddy.io/invocation/a6101d41-0552-4558-9fa3-43ea9fed3dd1)
  failure, [70ba0a8](https://app.buildbuddy.io/invocation/1e0158fc-527d-4610-b661-b71ab1ced135)
  passed `//:general_sample_risk_tests //:general_sample_risk_study //:general_sample_risk_oracle //:general_subset_study //:native`.
  Direct rescoring over all retained draws of both unique choices
  differed by less than 1.05 × 10⁻¹³.
* The math review identified a missing guard for a restricted tie
  contradicting a unique global member of the restricted set. A
  [negative fixture](https://app.buildbuddy.io/invocation/bb6f9ea8-d76c-431d-b5d3-ad85d34880c3)
  confirmed the issue at 78cd2ed. [80b34bb](https://app.buildbuddy.io/invocation/3d908d04-df25-4827-9454-9d4896d699fb)
  requires agreement even in this case. It passed both X1 oracles, the
  X2 unit tests, oracle and study. The rerun matched the two frozen X2
  reports exactly after excluding worker, usage and elapsed seconds.
  The one restricted tie was consistent with a global choice outside
  the restricted set.
* [0f4f827](https://app.buildbuddy.io/invocation/feb833fd-9f1e-499f-9dae-99f3e4da8a76)
  passed `//:supplement_evidence`, including hashes, tie denominators,
  paired decompositions, individual reversals and required abstention.
