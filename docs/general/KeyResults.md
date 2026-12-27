# K1 · Literal agreement, discrimination and calibrated losses

**Keep abstaining.** A longer shared prefix removes many accidental
agreements. It can also make two observations of the same entity
look implausibly different. Extending both prefixes from three to six
Unicode scalars raised log loss on every frame at each rate treatment.
Only two of twelve pointwise intervals excluded zero in each case.
No fit established both loss margins against the structured control
even on a single frame at 2%.

## What changed

The [prospective law](KeyProtocol.md) responds to the finite trajectory
ceiling in [I2](CollisionResults.md). Each entity draws a pair of
latent literals. Reports can preserve their projected value or redraw
from the same joint background. Different entities can agree. A redraw
can also agree by chance. We keep M-EP(1,0) with θ=n, fix the full
six-scalar observations and vary which prefix each report can retain.
Zero ignores a field and its mask. Both retained fields share one event.
The likelihood integrates that event once per report. No pair energy,
blocking exclusion, label-based order or posterior threshold is used.

The private Rust solver sums over retained counts and table sizes
analytically, up to 512 rows per labelled and prediction roster.
It returns grouped pair tails. We compare fixed retention 1/2 with a
shared rate integrated under Beta(1,1). The latter updates on labelled
T **and** unlabelled U. Its difference from fixed retention includes
both adaptation and uncertainty. All results condition on the dictionary
fitted to A. They do not model dictionary uncertainty, full strings,
source-specific error rates, temporal change or general MNAR.

The twelve [F4 frames](ConditionalProtocol.md) cover six data sets in
four domains. Abt–Buy, Amazon–Google and DBLP–ACM each contribute three
evaluation frames with shared training data. The same entity splits,
component closure assumptions, streams, admissible universes, training
prevalence and two-field Splink scores and intervals were verified
before comparison. See the [split design](FittedCopyProtocol.md).
These are reused, inspected populations. Each contrast has 2,000 valid
paired entity bootstrap draws conditional on the fitted predictions.
The 1,032 intervals (43 contrasts × two losses × twelve frames) are
pointwise 95% intervals. They provide neither simultaneous coverage nor
a fresh validation population.

## Agreement and prediction answer different questions

All ten settings score the same 822,682 admissible pair queries,
including 2,206 reference links. Equality counts describe the projected
values. They never filter a pair or constitute a linkage decision.

| Prefix lengths | Equal on links | Equal on other pairs |
| --- | ---: | ---: |
| 1,1 | 739 | 9,245 |
| 3,0 | 1,885 | 15,190 |
| 0,3 | 724 | 6,821 |
| 3,3 | 654 | 1,778 |
| 6,6 | 625 | 1,174 |

Adding the second three-scalar field to (3,0) reduced collisions by
13,412 but also removed equality on 1,231 links. Brier fell on all
twelve frames at each treatment, with two intervals below zero each.
Log loss fell on only three frames in each treatment. Extending both
prefixes to six removed another 604 collisions and 29 link agreements.
Log loss rose on all twelve frames at both treatments. The two
intervals wholly above zero were Cora and original Abt–Buy each time.
For the integrated rate, Brier fell on seven frames, with only Spend
Network wholly below zero.

Below are medians of frame-specific loss ratios to Splink. Lower is
better. Frames count equally. The last two columns count slopes in
[0.90,1.10] and frames with **both point losses** at most 1.02 times
Splink. Each count is out of twelve.

| Rate | Prefix | Brier ratio | Log loss ratio | Slope | Both points |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed | 1,1 | 1.8085 | 1.5732 | 3 | 0 |
| Fixed | 3,0 | 2.4125 | 1.9620 | 1 | 0 |
| Fixed | 0,3 | 1.8402 | 1.7708 | 1 | 2 |
| Fixed | 3,3 | 1.0482 | 2.1651 | 1 | 0 |
| Fixed | 6,6 | 1.0522 | 2.5839 | 0 | 0 |
| Integrated | 1,1 | 1.7271 | 1.5846 | 2 | 0 |
| Integrated | 3,0 | 2.3364 | 1.6743 | 0 | 0 |
| Integrated | 0,3 | 1.8190 | 1.7420 | 0 | 1 |
| Integrated | 3,3 | 1.0459 | 2.1699 | 1 | 0 |
| Integrated | 6,6 | 1.0500 | 2.6441 | 0 | 0 |

All 120 ECE values were below 0.007391. Only nine slopes passed.
Seven were negative, all on Abt–Buy. Only fixed (0,3) on additional
Abt–Buy passed both point comparisons and the slope check. Its slope
was 0.947 and the loss ratios were 0.99959 and 0.99627 respectively.
For log loss the paired interval for K1 − 1.02 × Splink extended from
−0.001313 to +0.0000717. A point pass cannot establish noninferiority.

Restaurant illustrates the cost of judging by a single score. With
integrated (3,3), the rate mean moved from 0.871 given T to 0.504
given T and U. The slope was 0.958. Brier was 19.56% lower than Splink,
but the absolute difference interval crossed zero [−0.0000948,
+0.0000504]. Log loss was 3.030 times Splink, with an absolute
difference of +0.001261 [+0.000897, +0.001705]. A shared exact key
cannot explain partial preservation within the retained branch. A
field-specific corruption experiment would need a separate prospective
law and fresh evaluation. We select no depth, rate or family here.

## Numerical checks and limits

A [pre-scoring failure](https://app.buildbuddy.io/invocation/a44803e3-da8c-4e62-960d-bae04d625bd6)
exposed a missing diagonal M in the squared table sizes for two fresh
rows. The [amendment](MathKeyCorrection.md) adds M once at the terminal
count. The independent Python sum now integrates rare latent states in
log space to avoid intermediate overflow. The model and gates stayed
fixed. The [corrected gate](https://app.buildbuddy.io/invocation/f64ef422-4272-4216-ae6f-01351111d30b)
passed 3/3 before panel scoring.

The [independent oracle](supplements/general_key_oracle.jsonl) summed
10,592 canonical partition entries across 16 cases through eight rows,
using finite emissions and Gauss–Legendre integration. Maximum absolute
errors were below 3.78e−15 for normalization, 9.11e−15 for evidence and
moments, 2.67e−15 for pair probabilities and 3.39e−15 for log tails.
The tests include saturation, permutation and rare support at 1e−190.

Both output tails remained positive. In 74 of 120 fits intermediate
values rounded to zero. Counters recorded 197,339 exponential terms,
952 normalized weights and 17,437,065 products. Counts include repeated
operations. They bound neither lost mass nor relative error at scale.
The [mathematical review](MathKeyResults.md) and [boundary review](SecurityKeyResults.md)
cover the corrected private study. They grant no operational authority.

## Reproduction on BuildBuddy

Follow the [archive and authority procedure](Implementation.md) with
test-result reuse disabled. The [original run](https://app.buildbuddy.io/invocation/41a3fc2f-e050-4315-aa1f-0b15bdcb5de0)
passed 16/16 at `7d8d2a7c6ea8e734dc97952f3749b05438a78ea9`.
All 746 tracked paths and modes matched tree
`34f01ddb20223d100e0c33422cdd2ca55f6e5428`. The pinned 177 GOL inputs
and Galadril schema matched as well. Its three-CPU workers provided
the [frozen aggregates](supplements/manifest.json) without reference
hardware status.

The [reference replay](https://app.buildbuddy.io/invocation/c23bba87-385b-446c-ab56-8f336db0cb01)
passed 15/15 at `eb10ec065b5a9cf6318993fe22dd3b41c6de6362`
with 759 tracked files at tree `61cef2cb1d659483839338e20ef0468eb117e226`
and the same 178 external inputs. All twelve panel workers verified
8 vCPU and 32 GiB. All 17,442 numerical fields across the oracle and
panels agreed exactly outside worker, usage and elapsed time. Each
panel took 2.33–15.03 seconds including preparation, controls, all ten
fits, scoring and bootstrap. Peak RSS was at most 468,060 KiB. Queue,
build and tool installation are excluded. This measures a bounded
qualification procedure, with no large-roster throughput claim.

Replay with eight jobs and the following targets.

```text
//:general_key_tests //:general_key_oracle //:supplement_evidence
//:key_original_sn //:key_original_restaurant //:key_original_cora
//:key_original_abt_buy //:key_original_amazon_google //:key_original_dblp_acm
//:key_additional_abt_buy //:key_additional_amazon_google //:key_additional_dblp_acm
//:key_third_abt_buy //:key_third_amazon_google //:key_third_dblp_acm
```
