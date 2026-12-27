# F4 — What labels and unlabelled features teach the copying model

**Keep abstention on every panel.** Learning from the labelled partition
conditional on the reports, then freezing the parameter weights (CC),
reduces both pair losses against the joint fit and update (JJ) on all
twelve panels. It also assigns greater probability to the held-out whole
partition than any of the other three updates on each panel. Its calibration
slope exceeds 1.10 everywhere. The other three updates have slopes below
0.90 everywhere. All 48 ECE values pass the 0.03 ceiling.

The [prospective design](ConditionalProtocol.md) was signed in 2ba750c
following independent [mathematical](MathConditional.md) and
[boundary](SecurityConditional.md) reviews. See also the
[mathematical findings](MathConditionalResults.md) and
[defensive findings](SecurityConditionalResults.md). The design holds
the [F3](FittedCopyResults.md) prior support, channel, input projections,
dictionary, order design and scoring rules fixed. It varies which
populations inform the weights of 16 parameter combinations.

## Two different uses of feature evidence

All four models use the unlabelled evaluation reports U to infer
co-reference **within** every parameter combination. Their 100 order
hypotheses are weighted by the likelihood of those reports. What differs
is whether the marginal distribution of the features also influences
the weights **between** parameter combinations. All models see the
same labelled training partition T.

| Update | T informs weights through | U also updates weights |
| --- | --- | --- |
| CC | Conditional partition probability | No |
| JC | Joint partition and report probability | No |
| CJ | Conditional partition probability | Yes |
| JJ | Joint partition and report probability | Yes |

For either intervention alone starting from CC, the estimated mass on
the strongest distortion setting γ=2 rises from at most 5.20% to more
than 99.99999% on every panel. The same holds for both interventions
together. Feature likelihood in either population is sufficient here
to concentrate this grid at its upper γ boundary. This finding is
conditional on the channel, its limited support and the sampling design.
It gives no general reason to disregard unlabelled data.

| Total variation between weight vectors | Minimum | Maximum |
| --- | ---: | ---: |
| CC and JC | 0.94805 | 1 |
| CC and CJ | 0.99999 | 1 |
| CC and JJ | 0.99999 | 1 |
| JC and CJ | 2.96 × 10⁻¹⁴ | 0.99921 |
| JC and JJ | 8.88 × 10⁻²⁸ | ≈1 |
| CJ and JJ | 2.18 × 10⁻⁵⁸ | ≈1 |

The effective number of cells (reciprocal sum of squared weights) reaches
2.199 for CC, 1.079 for JC, 1.000036 for CJ and 1.000006 for JJ, rounded
up. CC assigns between-cell variance above 0.01 to 225 admissible link
probabilities. The other three assign it to none. These summaries omit
uncertainty in the dictionary, feature design, supported orders, collection
process and reference closure. A weight reported as one can still have
a finite competing log weight. Even nearly identical pair predictions
can assign different probabilities to a rare whole partition.

## Calibration and partition probability

The six original and three additional (II) frames repeat [F3](FittedCopyResults.md).
The three new samples (III) exclude all components of the prior training
and evaluation rosters within their respective datasets. They reuse both
training folds. Across all frames there are 822,682 admissible queries
and 2,206 annotated links. These observations are dependent. Repeated
samples supply neither new domains nor independent fits.

| Third sample | Rows | Reference units | Queries | Links |
| --- | ---: | ---: | ---: | ---: |
| Abt–Buy | 511 | 254 | 65,278 | 257 |
| Amazon–Google | 510 | 356 | 54,824 | 154 |
| DBLP–ACM | 512 | 276 | 65,311 | 236 |

The first four columns below give the logistic calibration slope on
admissible pairs. The last four give negative log probability of the
**whole partition** divided by roster size, in nats. The latter is a
single outcome per roster and includes implied within-file relations.
It assumes published cross-file components are complete. Dividing by
the number of rows does not justify a row-wise confidence interval.

| Panel | CC slope | JC slope | CJ slope | JJ slope | CC loss | JC loss | CJ loss | JJ loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spend | 1.401 | 0.791 | 0.852 | 0.852 | 0.2004 | 0.3147 | 0.5485 | 0.5909 |
| Cora | 1.114 | 0.582 | 0.582 | 0.582 | 0.2266 | 0.6735 | 0.6730 | 0.6735 |
| Restaurant | 1.422 | 0.829 | 0.826 | 0.826 | 0.1054 | 0.1422 | 0.2392 | 0.2392 |
| Abt–Buy | 1.267 | 0.761 | 0.761 | 0.761 | 2.2315 | 2.4822 | 3.1738 | 3.2736 |
| Amazon–Google | 1.263 | 0.661 | 0.661 | 0.707 | 0.9998 | 1.2244 | 1.4518 | 1.4778 |
| DBLP–ACM | 1.398 | 0.799 | 0.795 | 0.795 | 0.1933 | 0.4821 | 0.6089 | 0.7151 |
| Abt–Buy II | 1.322 | 0.708 | 0.708 | 0.708 | 1.9281 | 2.1782 | 2.8377 | 2.8434 |
| Amazon–Google II | 1.243 | 0.699 | 0.699 | 0.743 | 1.0544 | 1.3083 | 1.5537 | 1.5989 |
| DBLP–ACM II | 1.273 | 0.802 | 0.801 | 0.801 | 0.1494 | 0.4015 | 0.5264 | 0.6267 |
| Abt–Buy III | 1.221 | 0.635 | 0.635 | 0.635 | 2.1008 | 2.3514 | 3.2726 | 3.3587 |
| Amazon–Google III | 1.230 | 0.766 | 0.766 | 0.828 | 1.0740 | 1.2906 | 1.4613 | 1.5060 |
| DBLP–ACM III | 1.300 | 0.746 | 0.745 | 0.745 | 0.1600 | 0.4321 | 0.5626 | 0.6477 |

## Paired comparisons

All entries are multiplied by 1,000. Negative differences favor CC.
Intervals are pointwise 95% percentiles over 2,000 paired entity
resamples per panel, conditional on the fitted models. Every resample
was valid for each score and contrast.

| Panel | CC Brier | CC log-loss | Brier CC−JJ | Log-loss CC−JJ |
| --- | ---: | ---: | ---: | ---: |
| Spend | 0.3851 | 1.7062 | −0.384 [−0.689, −0.085] | −3.283 [−4.720, −2.082] |
| Cora | 1.6854 | 10.0624 | −2.155 [−7.491, −0.137] | −24.052 [−56.388, −8.940] |
| Restaurant | 0.1015 | 0.4792 | −0.339 [−0.650, −0.144] | −1.226 [−2.320, −0.535] |
| Abt–Buy | 3.3355 | 16.0784 | −2.172 [−3.358, −1.397] | −13.637 [−18.608, −10.570] |
| Amazon–Google | 2.1258 | 9.2612 | −1.080 [−1.972, −0.442] | −8.307 [−12.696, −5.025] |
| DBLP–ACM | 0.2358 | 1.2187 | −1.603 [−2.325, −1.084] | −8.305 [−11.236, −6.235] |
| Abt–Buy II | 3.1646 | 14.6183 | −2.475 [−3.580, −1.571] | −13.829 [−17.782, −10.529] |
| Amazon–Google II | 2.0372 | 9.1442 | −1.242 [−1.916, −0.677] | −7.759 [−10.322, −5.513] |
| DBLP–ACM II | 0.2294 | 1.2896 | −1.959 [−3.027, −1.208] | −9.105 [−12.941, −6.332] |
| Abt–Buy III | 3.3362 | 15.7021 | −4.428 [−6.357, −2.896] | −24.441 [−32.998, −17.817] |
| Amazon–Google III | 2.1741 | 9.5638 | −1.735 [−2.728, −0.917] | −10.098 [−13.592, −6.957] |
| DBLP–ACM III | 0.3090 | 1.2332 | −1.245 [−1.797, −0.783] | −9.132 [−13.003, −6.522] |

The two upper endpoints are negative for CC−JC in nine panels, for CC−CJ
in ten and for CC−JJ in all twelve. The interaction (CC−JC)−(CJ−JJ)
is positive for both point losses on all three Amazon–Google rosters
and negative on the other nine. The shift from joint to conditional
training thus depends on how prediction uses U. An interval excluding
zero can have negligible practical significance. On Abt–Buy the CC
and fixed differences have magnitudes below 6 × 10⁻¹⁵ for Brier
and 2 × 10⁻¹³ for log-loss.

Against Splink, both intervals favor CC in eight panels. Against
full-training F2 they do so only on Restaurant and DBLP–ACM II.
The counts stay at eight and two respectively for the 2% margin.
On Amazon–Google and Amazon–Google II the Brier intervals for
CC−1.05 F2 lie wholly above zero. On Spend the CC log-loss is 45.3%
lower than F2 but its Brier score is 42.3% higher. No claim of
noninferiority across four domains survives these comparisons.
The [aggregate records](supplements/manifest.json) include all eight
sets of proper scores, reliability bins, risk–coverage, average
precision, uncertainty summaries and all 18 contrasts per panel.
No alternative was chosen from these results. The original simulation,
MCMC and identity risk criteria remain binding.

## Numerical controls

The [small-case experiment](https://app.buildbuddy.io/invocation/0a31c94f-9d9b-40c9-a8a3-d78afef16a5b)
preceded all panels. The [oracle](supplements/general_conditional_oracle.jsonl)
enumerated 4,452,672 pointer forests and 517,344 partition entries
including multiplicities. It checked 896 native event cases and 168
held-out scores. The 42,352 mixed partition masses use forecast weights
and the reference tables. The largest observed absolute discrepancy
was below 1.25 × 10⁻¹⁴. Uniform averaging of conditional probabilities
instead of weighting orders by feature likelihood changes a probability
by 0.04243 in the negative control. The maximum differences from F3 on
the panels were below 6.83 × 10⁻¹³ for training, 1.82 × 10⁻¹² for
prediction evidence and 2.27 × 10⁻²⁴ for JJ weights and marginal tails.
All pair tail sums were within 3.34 × 10⁻¹⁵ of one.

The native score retains the smaller event's log probability and its
side. Each of the two event reductions starts from the original log
weights. A cell negligible in a marginal forecast may matter to the
entire reference outcome. On uninformative 512-row examples even a
log probability below −2,300 is retained. The other probability is
represented symbolically. The 48 reported losses are representable
on the linear scale.

Across all panels the shared F3 calculations omitted 158 scaled weights
and 69,795 positive products. F4 omitted another 759 and 156,788
respectively. There were three symbolic approximations on T and
68 on U.
Let E be the sum of the two reported omitted mass budgets
(count of scaled omissions times exp(−700) plus count of omitted
positive products times 2⁻¹⁰²²), plus 2 exp(−700) for each symbolic
dominant log neglected in reductions. The largest E was below 1.69 × 10⁻³⁰².

For clarity, these are absolute truncation allowances in exact arithmetic.
A scaled sum contains at least one unit term, so a dropped sum d ≤ E
moves the log by at most 2d. The forecast log weights use at most one
such log order average from the shared control and one symbolic
conversion. A bound of 3E covers their perturbation. Before normalization
each scored log sum then incurs at most 3E + E + 2E by adding the
held-out log tail and reducing. The difference of the two log sums
moves by at most 12E. Applying log-sigmoid to either sign cannot increase
this bound. The log-only loss branch, when needed, separately uses the
small-complement approximation in the protocol.

For a forecast, normalization of shifted log weights changes event
probabilities by at most exp(6E)−1, bounded by 7E here. Allow another E
for the cell cutoff, 2E for the shared order average and E for final
products. As in [F3](FittedCopyResults.md), 16E per pair tail and
64E for link variance are conservative. For the latter, allow 8E
for the weight perturbation on bounded squared deviations, twice
the sum of cell and mean perturbations for shifting both arguments,
and E for final products. These bounds exclude roundoff, native math
library saturation, scalar products in moment summaries and downstream
sensitivity of log-loss, slopes and reciprocal concentration.

## Scope and reproducibility

Each successful worker uses 17 bounded channel calls including the
full-training F2 control, and 1,700 prediction recurrences. The private
Rust scorer reserves up to 23,957,995,520 work units and 25,354,240
solver bytes per call. The wire response is capped at 8 KiB. At 512
rows the 16 reduced cell tail pairs use 33,488,896 bytes. Four additional
F4 forecast pairs need 8,372,224 bytes. Even allowing 40 dense 512²
float64 buffers, 32 extra two-tail vectors and 32 MiB for masks,
parameters and orders, application arrays remain below 512 MiB.
This excludes the interpreter, native workspaces, acquisition and
bootstrap. Dense work stays confined to the small research worker.
The host owns roster provenance, authorization and confidentiality.
No automatic identity, receipt, journal entry or publication is issued.

The [first comparison](https://app.buildbuddy.io/invocation/df5bc0f4-e01e-45a5-bcd9-d623d9754517)
passed 19/19 at 5fa8074 with no refusal. Both independent reviewers
examined these aggregates. An upstream support failure could have been
classified as exhaustion of the third sample. A [regression test](https://app.buildbuddy.io/invocation/31c4aa32-d3f7-44b6-ada2-8f1bc801f674)
failed at aa11ff2. The correction validates the training folds first,
restricts the recoverable shortage to the third sample and reports
the shared F3 omission counters separately. Review of the correction
was static. The [four gates](https://app.buildbuddy.io/invocation/127b43e2-ae20-42a4-b032-629dc2406258)
passed before repeating the panels.

The [corrected study](https://app.buildbuddy.io/invocation/f093e285-a9e4-4f4f-8ff0-fe3d26519df6)
passed 19/19 at `a14f63bc74cc9ab6d8213ac69d5eea6309cfe799`.
All 684 files and modes matched tree `987aa0fb5414351cfb6c9c46da68d02499254abe`.
The 177 GOL inputs and one Galadril schema matched their pins.
All twelve panels completed without refusal. The thirteen aggregate
records agreed exactly over 10,787 common numerical comparisons with
the first run after excluding worker, timing, resource metadata and
the newly added F3 counters. Those counters match the nine historical
controls. Evaluation took 5.24–72.45 seconds per worker with peak
process RSS at most 490,216 KiB. These timings omit test setup. These
workers do not qualify the eight-CPU scale profile.

Use the [BuildBuddy procedure](Implementation.md) with the corrected
commit, no test-result reuse, 19 jobs and the targets below.
The delivery revision adds the frozen checks in `//:supplement_evidence`.

```text
//:general_conditional_oracle //:conditional_original_sn
//:conditional_original_cora //:conditional_original_restaurant
//:conditional_original_abt_buy //:conditional_original_amazon_google
//:conditional_original_dblp_acm //:conditional_additional_abt_buy
//:conditional_additional_amazon_google //:conditional_additional_dblp_acm
//:conditional_third_abt_buy //:conditional_third_amazon_google
//:conditional_third_dblp_acm //:general_conditional_tests
//:general_conditional_wire //:general_fitted_tests //:general_fitted_oracle
//:general_token_wire //:native
```
