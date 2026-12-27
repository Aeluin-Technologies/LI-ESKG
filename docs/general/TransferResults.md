# K5 · What transfers from synthetic pairs to real rosters?

Learning continuous rates improves log loss relative to the K3 grid
on 19 of 24 previously inspected field/panel combinations and 6 of 6
new combinations. Brier improves on only 11 and 3, respectively.
**No collective fit clears the paired 2% allowance on both losses
against Splink.** Keep abstention. The [mathematical assessment](MathTransferResults.md)
and [boundary assessment](SecurityTransferResults.md) address the
actual implementation and results.

| Compared with the fine collective fit | Both point losses lower, inspected / new | Both upper endpoints below zero, inspected / new |
|---|---:|---:|
| Grid collective | 10/24 · 3/6 | 5/24 · 2/6 |
| Fine pair | 11/24 · 3/6 | 9/24 · 2/6 |
| Mean collective | 22/24 · 5/6 | 11/24 · 2/6 |
| Coarse collective | 22/24 · 4/6 | 15/24 · 2/6 |

Each cell counts wins by the fine collective fit. The intervals are
pointwise percentile intervals on paired loss differences with 2,000
entity draws per panel, conditional on training. The fields share
reports and the panels within a dataset share training. These counts
are descriptive. The extra panels are disjoint by reference component
from earlier panels. They provide no independent domain replication.
All 30 fine collective fits have ECE ≤ 0.03. Only one inspected fit
and no new fit has slope in [0.90, 1.10].

## Three additional panels

The 12 original panels contain 822,682 queries with 2,206 reference
links. The additional three contain 124,018 queries with 446 links.
Each entry below is Brier / log loss, both multiplied by 1,000.
The same Splink fit is repeated for each of the two projections.

| New panel and field | Splink | K3 grid | K5 fine | K5 fine pair | Integrated pair | Fine slope |
|---|---:|---:|---:|---:|---:|---:|
| Abt–Buy first | 15.764 / 91.781 | 12.379 / 57.265 | 12.107 / 55.091 | 12.021 / 55.218 | 12.021 / 55.318 | 0.809 |
| Abt–Buy second | 15.764 / 91.781 | 14.511 / 82.301 | 14.601 / 81.695 | 14.494 / 80.538 | 14.494 / 80.712 | 0.439 |
| Amazon–Google first | 2.613 / 18.200 | 2.674 / 17.712 | 2.671 / 17.595 | 2.721 / 17.780 | 2.721 / 17.808 | 0.508 |
| Amazon–Google second | 2.613 / 18.200 | 2.897 / 22.233 | 2.898 / 22.118 | 2.853 / 20.234 | 2.854 / 20.279 | 0.301 |
| DBLP–ACM first | 0.353 / 2.899 | 1.487 / 7.577 | 1.399 / 7.036 | 1.821 / 8.708 | 1.822 / 8.713 | 0.820 |
| DBLP–ACM second | 0.353 / 2.899 | 2.553 / 18.482 | 2.623 / 18.086 | 3.450 / 20.502 | 3.451 / 20.508 | 0.487 |

Abt–Buy has only 64 links in 4,032 queries. On Amazon–Google,
choosing the first field would improve log loss relative to Splink
but worsen Brier. On DBLP–ACM, collective evidence helps both fields
relative to their pair controls and still falls far behind Splink.

### Why more flexible rates are insufficient

Spend Network illustrates the distinction between effects. With the
first field, holding the K5 rate measure fixed, using all 504 reports
lowers log loss from 0.011588 for the pair restriction to 0.010918.
Changing from grid to fine in that same collective experiment raises
log loss from 0.010483 to 0.010918. The paired 95% interval for this
increase is [0.000239, 0.000668]. Splink scores 0.003129. With the
second field the grid-to-fine increase also has a positive interval
[0.000148, 0.000592]. Training has 140 labelled reports and all 504
test reports come from the same single source. The unused second
rate is informed only through its prior dependence. Neither field
provides a two-source comparison on this population.

The first-field K5 ECE is only 0.002322 while its slope is 0.391.
There are 88 positives among 126,756 queries. A small average
calibration error can coexist with a badly mis-scaled prediction.
The slope and loss checks remain separate vetoes.

## What the estimates mean

The [prospective plan](TransferProtocol.md) fixes the two fields,
priors, projections, order of integration and paired contrasts.
Each field keeps one three-scalar key when the other is redrawn.
Both retain the same joint fine key, the dictionary learned only on A
and the complete six-scalar report background. Each verified T group
has one latent key. Its likelihood uses all its reports once, even
when it contains several reports from the same source. The calculations
condition on correct training membership, a fixed dictionary and the
published reference closure. None of the evaluation memberships
enters fitting.

- **Grid** repeats the four K3 cells. **Coarse** and **fine** use
  depths two and three of the K5 compression. They start from the
  same continuous distribution learned on T. **Mean** plugs in its two
  posterior means. No rate weights change after seeing U in these
  collective predictions. A posterior mean for a source absent from
  training reflects the shared prior. Its presence in the summary
  does not imply identification.
- **Pair** restricts the evidence for each query to its two reports
  and holds the roster prior odds at 1/n. The grid and both compressed
  fits average conditional pair probabilities with those same T
  weights. The **integrated** pair instead averages the likelihood
  ratio before applying Bayes. It uses uncompressed polynomial moments
  and the two reports inform its rate weights. Each query is a separate
  experiment. These pair estimates supply no partition.
- The roster calculation at a fixed rate is exact up to floating-point
  error. Both compressions approximate continuous modular prediction.
  Their difference measures sensitivity. It cannot certify either
  approximation. Comparing fine with grid changes both prior and
  approximation. Fine pair versus integrated changes compression
  and rate feedback.

### Before panel scoring

The private [Rust entry point](../../python/src/nested.rs) consumes
explicit rates as two bounded JSON numbers. It retains the historical
parsing of dictionary masses and parses the rate tokens separately
to ensure an exact round trip. A failed echo check on centroids
caught the rounding problem. The [small-case oracle](../../benchmarks/identity/general/transfer_oracle.py)
then found a log-tail error of 1.11 × 10⁻⁸ near the upper boundary.
For reports with unique parents, computing the small redraw probability
directly as (1−f)(1−c) avoids cancellation. There is a dedicated
regression for a pair of different parents at the upper endpoint.

Both code reviews requested positive coefficients for integrated
pairs as well. The host now sums them at the nodes and verifies the
raw moment identities separately. Finite log masses guarantee an
interior mean split for every interval with multiple distinct nodes.
If the mean rounds to an endpoint, isolate the end atom. A regression
uses a log-weight difference of 1,000 in each direction.

The [pre-scoring checks](https://app.buildbuddy.io/invocation/d53bc56f-ef98-4f9f-b5ef-0a854b4a10f4)
ran on `0503a1a85c612828b9a91f8b44e9876992f1b3f1`. The independent
calculation used explicit latent support and a shared reflected beta
state, 14 fixtures, 11,453 enumerated partitions and 812 fixed-rate
evaluations. The largest absolute discrepancy was 1.71 × 10⁻¹³ for
the training log ratio and 1.14 × 10⁻¹³ for fixed log tails.
The maximum absolute marginal error at fixed rates was 2.94 × 10⁻¹⁴.
The saturated control remains admissible for fixed rates and refused
for K3 structural claims. All four checks passed before scoring.

## Reproduction and limits

The [19-target study](https://app.buildbuddy.io/invocation/73c6dc4f-bf13-44d6-af85-1208bcf0bbeb)
uses the same signed revision as the pre-scoring check. Use the
[BuildBuddy procedure](Implementation.md#reproduction-on-buildbuddy)
with that revision, 19 jobs and the 16 keys of the
[manifest](supplements/manifest.json) entry `0503a1a` as root test
targets, plus `//:general_transfer_tests`, `//:general_resolution_oracle`
and `//:general_continuous_oracle`. The [archive gate](https://app.buildbuddy.io/invocation/316f494c-0980-4077-aba1-72de2331c3ae)
checks digests and scientific invariants. Test caching was disabled.

All 15 guests reported eight CPUs and 32 GiB. Maximum process
RSS was 490,860 KiB. The longest panel took 570.1 seconds in the
worker and 641.2 seconds as a remote test. The complete study made
2,142 serial native calls across panels. The maximum training-control
discrepancy was 6.94 × 10⁻¹². The maximum absolute probability change
between resolutions was 0.01742. Neither is a continuous posterior
error bound. Across the native calls 3,708 exponentiations, 144
normalization divisions and 1,755,729,281 positive products rounded
to zero. Instrumented host reductions counted 16 weight and 44 product
underflows. These counters do not cover every library intermediate or
measure discarded probability. Every required tail remained positive.
The model is a diagnostic of field selection, source uncertainty and
collective prediction. Its fixed vocabulary and verified training
assumptions limit transfer.
