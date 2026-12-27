# Set histories, exact inference and sampler comparisons

**Private experiments only.** A typed set history can express coexisting
values, conflicting observations and retrospective corrections.
Inference recovers the requested conditional probabilities on small
closed examples. None of the sampled procedures passes all diagnostics.

The [usage guide](SetTruthUsage.md) explains the entry points.
Read the [model](SetTruthProtocol.md), [method design](SetTruthMethods.md),
[order study](SetTruthComparison.md), [scale protocol](SetTruthScale.md),
[mathematical review](MathSetTruthResults.md) and
[boundary review](SecuritySetTruthResults.md) together.

## Exact behavior

The [independent oracle](supplements/general_truth_oracle.jsonl) checked
100 emission configurations and 5,294 partition probabilities on prefixes
of two through eight reports. The largest absolute discrepancy was
1.07 × 10⁻¹⁴. The checks include normalization, absolute evidence,
individual partitions, pair, history, change and membership marginals.
They concern the declared finite law. They cannot establish that the
offered hypotheses cover the real world.

In a two-report intervention the query concerns the second report's
entity. Each number is a probability conditional on the specified
support and reporting mechanisms.

| Design | Multiple now | Changed | Disagrees | Same entity | Observed tie |
|---|---:|---:|---:|---:|---|
| Consistent single | 0.0150 | 0.0007 | 0.0157 | 0.4659 | No |
| Both reported together | 0.9838 | 0.0087 | 0.0162 | 0.6580 | Yes |
| Different values, reliable instruments | 0.0130 | 0.9862 | 0.0135 | 0.4667 | No |
| Same difference, unreliable second instrument | 0.0946 | 0.0479 | 0.9521 | 0.4304 | No |
| Unchecked, constant missingness | 0.2365 | 0.2957 | Undefined | 0.3333 | Yes |

Two reliable reports can support coexistence without identifying a
unique history. Changing only the later source's first-field reliability
shifts most mass from change to disagreement. Neither intervention
establishes how to learn that reliability. With all fields unchecked and
constant absence the pair retains the M-EP prior probability of 1/3.
These fixtures identify responses to inputs, without authorizing a fact.

## Matched posterior at eight observations

The [paired comparison](supplements/general_truth_comparison.jsonl) uses
all 28 pairs, 4,140 partitions and two scenarios. T2 checks each of 24
permutations by reversing the permutation and canonicalizing the labels.
The largest exact joint discrepancy is 1.05 × 10⁻¹⁶. That invariance
concerns this exchangeable law with report times attached. It gives no
such guarantee for the separate ordered model.

| Rust kernel | Mean absolute pair error | Maximum | Maximum conditional error | Undefined tail ESS / 33 |
|---|---:|---:|---:|---:|
| Auxiliary | 0.003859 | 0.016744 | 0.002145 | 29 |
| Collapsed | 0.004384 | 0.010884 | 0.002113 | 30 |
| Guided split–merge | 0.004569 | 0.012430 | 0.002175 | 30 |
| Indexed collapsed | 0.003209 | 0.011916 | 0.002149 | 30 |
| Partially collapsed | 0.004161 | 0.013822 | 0.003138 | 29 |
| Uniform split–merge | 0.002926 | 0.008164 | 0.003167 | 30 |

The first two columns use retained draws. The third uses the conditional
update probabilities. Each kernel ran four 512 + 1,024 chains. Uniform
split–merge has the lowest empirical mean error here. Collapsed Gibbs
has the lowest maximum conditional error here. Joint total variation
ranges from 0.265 to 0.272. No sampler wins a qualification screen.

Structured VI gave a mean pair error of 0.000417 and joint total
variation of 0.02567 in seven iterations. It visits the enumerated
table and cannot establish large-population performance. The 1,024
particle SMC control gave mean pair errors of 0.01446 in natural order
and 0.01384 in permuted order across the 24 streams. The paired change
was −0.000627 with descriptive 95% interval [−0.002381, 0.001127].
Mean within-stream joint TV between the two orders reached 0.60065.
A small change in average error can therefore conceal very different
empirical joint distributions. Work units differ across algorithms.

## Long histories and resources

Each run uses four chains with 512 warmup and 1,024 retained sweeps,
16 fields and 16 instruments. Timing includes preparation, guides,
encoding, inference, decoding and evaluation. Peak RSS is for the Linux
worker process. Each verified guest has eight CPUs and 32 GiB.

| Reports | Entities with 320 reports | Guides | Worker seconds | Peak KiB | Constant traces / 21 | Positive queries / 16 |
|---|---:|---:|---:|---:|---:|---:|
| [504](supplements/truth_scale_504.jsonl) | 1 | 8,000 | 5.69 | 306,512 | 13 | 8 |
| [864](supplements/truth_scale_864.jsonl) | 1 | 8,000 | 10.43 | 388,340 | 16 | 2 |
| [4,096](supplements/truth_scale_4096.jsonl) | 6 | 200,000 | 91.41 | 1,140,596 | 18 | 0 |

All three resource checks pass. Diagnostics remain indeterminate.
The indexed sampler retains all possible destinations. Guide counts
do not establish retrieval quality. At 4,096 both conditional losses
exceed the prior scores and no positive query is present. This cannot
establish recall or calibration. The [population protocol](SetTruthPopulation.md)
addresses the selection limitation using complete draws.

## Evidence

The [nine-target study](https://app.buildbuddy.io/invocation/24c6e7de-6508-4417-99bd-06137c9e9df3)
and [six-target integration check](https://app.buildbuddy.io/invocation/ae2e30a5-e4d3-42a2-a134-a48d034a3b2e)
used signed revision `6154352ee7390effb9621a93da8d5175e8680d83`,
tree `0e422889c767cd4bcf4ee76fe89302464c0c535a`.
The [evidence check](https://app.buildbuddy.io/invocation/e3923f75-09ab-41e3-a8cb-18f44fe4580a)
verifies the [manifest](supplements/manifest.json) and negative decisions.
Use the [BuildBuddy procedure](Implementation.md#reproduction-on-buildbuddy)
with the measured revision, `//:general_truth_{oracle,comparison}`,
`//:general_truth_{tests,methods_tests,comparison_tests,scale_tests}`
and `//:truth_scale_{504,864,4096}` with shell brace expansion.
