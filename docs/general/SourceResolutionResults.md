# K3 · What the observation design can identify

**A verified pair with one row per source cannot distinguish the two
mixed rate assignments in this model.** Repeating that experiment
more often preserves the symmetry. At the same data volume, verified
pairs within each source distinguish the two rates. This conclusion
assumes a common known background, the four fixed rate cells and the
[K2 observation law](NestedProtocol.md). No rate or decision is
qualified for deployment.

[Prospective design and proof](SourceResolutionProtocol.md) ·
[Mathematical review](MathResolutionResults.md) ·
[Boundary review](SecurityResolutionResults.md)

## Reading the diagnostic

The [Rust solver](../../crates/li-inference/src/population/general/nested/resolution.rs)
computes three separate design classifications. First use the labelled
training groups T. Then consider the reports on the prediction roster U
without its labels. Finally combine the information in the two designs
without allowing a table to span rosters. For example, a training pair
from source 0 and a prediction pair from source 1 can distinguish both
rates together. A singleton in each independent roster cannot supply a
cross pair. These checks are linear in row count and precede the marked
elimination. The [v2 wire](../../python/src/nested.rs) requires the same
validated data and quotas as v1, restricts the allowed rate cells and
refuses unconfirmed nonconstant support. The v1 interface remains available.

| Code | What can differ in the distribution of observable reports |
| --- | --- |
| `none` | No distinction between cells |
| `source_0` or `source_1` | Only the named source's rate |
| `unordered` | Which two rates occur, with no evidence about their ordering |
| `ordered` | All four cells induce different distributions |

These confidential design codes can reveal the presence of a verified
within-source group. Even `ordered` permits a tie in the realized evidence.
Precision, reliability and transfer require separate validation.

## Does more verification resolve the order?

The [simulation](../../benchmarks/identity/general/resolution_recovery.py)
draws reports from four latent categories, with fine retention probabilities
of 1/4 or 3/4. Each design uses two independent streams of m verified
pairs. The cross design has one report per source in every pair. In
the repeated design, the first stream contains pairs from source 0
and the second contains pairs from source 1. Both designs have 4m
reports from 2m entities and the same number of reports per source.
All fits use the known background and integrate over the hidden category.
Only verified reports contribute to the rate estimates.

There are 1,000 independent repetitions for each of four true cells
and two designs. Sizes within one repetition use nested prefixes.
The table combines the two mixed truths only, giving 2,000 trials
at each size and design. Success requires a strictly correct ordering
of posterior means outside the 1e−10 tie tolerance.

| Pairs per stream | Total reports | Cross ties | Repeated correct | Repeated ties | Repeated wrong |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 2,000 | 1,202 | 382 | 416 |
| 4 | 16 | 2,000 | 1,672 | 32 | 296 |
| 16 | 64 | 2,000 | 1,959 | 0 | 41 |
| 64 | 256 | 2,000 | 2,000 | 0 | 0 |
| 128 | 512 | 2,000 | 2,000 | 0 | 0 |

At m=128, the cross design's mean posterior mass on the correct mixed
cell is 0.470 or 0.479 according to direction. Both masses are
mathematically bounded above by 1/2. With repeated sources, the median
standardized absolute bias across the two rates ranges from 0.044 to
0.065 across all four truths. The nominal 95% intervals cover 100%
of the repeated-source truths there. **None of the 40 strata qualifies.**
All observed coverages exceed 98%. On this grid an interval can
contain both possible values, and high coverage can coexist with
uninformative ordering. No credible level, interval or threshold was
adjusted. See the [complete recovery record](supplements/general_resolution_recovery.jsonl)
for both biases, errors, concentration and all denominators.

## What changes when unlabelled reports update the rates?

All eight evaluations per panel use the same Rust elimination over
the complete roster within each grid cell, four for each choice of
partially preserved field. The partition prior and likelihood stay
fixed. The [study host](../../benchmarks/identity/general/source_resolution.py)
compares the K2 hierarchical **joint** update against a **cut** that
uses only T to weight the four rate cells. Both still infer links
conditional on all U reports in each cell. The cut is a sensitivity
analysis. It does not have the same joint posterior as K2.

The [panel worker](../../benchmarks/identity/general/resolution_panel.py)
reconstructs the authorized frames, including a check on reference
component counts. Neither estimation nor sensitivity uses U membership.
The worker recomputes prevalence, two-field Splink and both K2
hierarchical fits, including their intervals. All use the same 822,682
admissible queries and 2,206 positive queries across twelve previously
inspected frames. Fixed-fit paired resampling by entity yields 2,000
valid draws per loss for each of eight contrasts on each frame.
Repeated frames share training folds. Intervals are pointwise.

**Unidentified quantities and influential quantities can differ.**
For each T equivalence class keep its total prior mass, allowing any
allocation inside the class. The [proved bounds](SourceResolutionProtocol.md)
hold coordinate by coordinate within that prior family. The width of
a pair's probability across these priors is different from the change
between the cut and joint estimates under the original prior.

* On the three single-source frames the posterior mean for the absent
  source can range from 0.25 to 0.75. Its apparent value under the
  hierarchical prior reflects borrowing. The predictions agree across
  all such redistributions. On Restaurant with the first field retained,
  the observed source's posterior mean falls from 0.750 to 0.250 after
  including U. The largest change in a link probability is 0.423.
* The three DBLP–ACM training frames distinguish only unordered rates.
  The unrestricted U model can distinguish the order by permitting
  repeats within a source. Nevertheless the largest cut pair width
  is only 0.0000762 rounded up. Both high rates dominate the joint
  fit. The mixed log weights are all below −49.86. Zero computed
  joint widths on these frames do not establish mathematical equality.
* The six product frames already distinguish ordered cells under T.
  Each equivalence class is a singleton, so these envelopes have zero
  width by construction. The original prior can still yield different
  estimates depending on feedback. On first-field Amazon–Google the
  maximum absolute probability changes are 0.101, 0.181 and 0.085.
  The source ordering reverses on the second and third frames relative
  to T. No stable quality ranking follows.

## Prediction and abstention

For each choice of field the counts below are out of twelve. They
use strict comparisons before rounding, including very small changes.
The first-field log loss difference on Cora is −1.39e−17, within
roundoff. The first-field Brier differences on DBLP–ACM are all
below 1e−11 in absolute value.

| Partially preserved | Loss | Cut lower | 95% interval below zero | 95% interval above zero |
| --- | --- | ---: | ---: | ---: |
| First | Brier | 9 | 3 | 1 |
| First | Log loss | 11 | 7 | 0 |
| Second | Brier | 1 | 1 | 7 |
| Second | Log loss | 11 | 9 | 0 |

Only four cut fits have negative upper endpoints for both losses
against joint. On Restaurant with first-field preservation the cut
lowers Brier by 26.9% and log loss by 34.4%, yet both losses remain
more than four times those of Splink. With second-field preservation
on the additional Amazon–Google frame, log loss falls by 2.13% and
Brier rises by 1.03%. Both paired intervals exclude zero.

Against Splink, two cut fits meet both 2% point comparisons. Both use
the first field on third frames. Neither qualifies. The table gives
cut-to-Splink ratios and intervals for cut minus 1.02 times Splink,
in absolute loss units.

| Frame | Brier ratio | Log loss ratio | Brier interval | Log loss interval | Slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Abt–Buy III](supplements/resolution_third_abt_buy.jsonl) | 0.9645 | 0.7838 | [−0.000571, 0.000330] | [−0.010440, 0.001596] | 0.708 |
| [Amazon–Google III](supplements/resolution_third_amazon_google.jsonl) | 1.0192 | 0.8746 | [−0.000358, 0.000419] | [−0.004963, 0.000028] | 0.627 |

None of the 24 cut fits meets both upper bounds even at 5%. Maximum
ECE is 0.004167 rounded up. Slopes range from −0.042 to 0.883, all
below 0.90. No selection, transfer, simultaneous four-domain claim,
source ranking, default change or automatic identity is justified.

## Reproduction and numerical limits

Use the [BuildBuddy procedure](Implementation.md#reproduction-on-buildbuddy)
on signed revision `4556753afc9b357765b50be054a28a9fb0917a58`, tree
`e589c0d8bf8dcb1b483b225f99edd4a5b6ea6608`. All 803 tracked files and
modes and 178 external pins were checked. The [red test](https://app.buildbuddy.io/invocation/a18f644a-0091-487d-b7a8-11d3b2465132)
used a test-only overlay on 7a9baa7 and found the missing v2 binding.
[Wire controls](https://app.buildbuddy.io/invocation/6018c7e1-e740-4e8e-a6fa-834657642a45)
passed 5/5. Review identified incomplete relabelling coverage, so
the [final pre-scoring check](https://app.buildbuddy.io/invocation/926c57da-12d7-45ee-b532-ae01e0c088f4)
reran native, nested and resolution tests and both oracles.

The [independent oracle](supplements/general_resolution_oracle.jsonl)
compares 24,192 combinations of training and prediction designs by
summing complete report distributions. The other 16 cases cover
11,416 partition entries through eight observations, including rare
keys, source reversal, recanonicalized labels and both opposing tails.
The maximum discrepancy is below 1.14e−13. The constant-key case
still passes v1 and is refused by v2. In simulation the 160 Rust
T evidence comparisons differ from direct pair sums by less than
7.42e−12.

The [measured revision](https://app.buildbuddy.io/invocation/ef4a1bed-bf18-4de9-b4ad-a6cb1f178334)
passed 17 targets, including the 14 entries under `4556753` in the
[manifest](supplements/manifest.json). Simulation and real panels
verified guest sizing at eight CPUs and 32 GiB. Real frames took
3.64–31.22 s including data preparation, excluding build and queue
time, with peak process RSS 482,568 KiB. All 96 real solver calls
recorded at least one product rounded to zero, 79,590,660 in total.
Exponentiation, normalization and host mixture counters reported
no losses. Required tails stayed positive. No uniform error bound
or scalability beyond the 512-row limit follows.

On revisions containing the archive, `//:supplement_evidence`
rechecks the [frozen controls](../../qualification/general/supplements.py),
the class intersections, both updates and vertex parameter bounds.
The scientific checks preserve abstention independently of test status.

The [archive replay](https://app.buildbuddy.io/invocation/75f7b203-2032-429f-8db4-18f006a82d34)
on signed revision `4033cb6a8ab9201dc08ec35342dd074c58eba3cf` passed
16 targets without cached test results. All 9,074 numeric fields in
the 14 scientific records matched the measured revision exactly after
excluding worker metadata, resource usage and elapsed times.
