# Which agreements help when two fields are copied together?

**The clearest improvements are confined to the two product panels.**
On Abt–Buy and Amazon–Google both token overlap and joint weighting improve
both losses in the paired comparisons. The joint law also improves on
marginal overlap on Spend. Relative to the full-field Splink control it
performs worse on Restaurant. **None of its six calibration slopes meets
the target.** Keep abstention and publication denial.

[Prespecified model](TokenProtocol.md) · [Rust channel](../../crates/li-inference/src/population/general/token.rs) ·
[Independent probability review](MathTokenResults.md) · [Boundary review](SecurityTokenResults.md)

## What changes between predictions

The three channels use a common normalized distribution over sequences
of tokens. Each child starts a new entity or copies from one of the
earlier records. Multiple candidates are alternative parents. Only the
chosen parent affects the child's emission. Integrate the possible
reports from each parent separately for every pattern of observed
fields. A missing field contributes no comparison. Empty sequences,
repeated tokens and unseen Unicode strings remain in the support.

* **Equality** uses projected sequence equality in each field.
* **Overlap** distinguishes no overlap, low overlap, high overlap and
  equality. A token can match at a different position. The direction
  matters when a child repeats a token.
* **Joint** shrinks each two-field training table halfway toward the
  product of its margins. This preserves its training margins. After
  weighting the child distribution and normalizing at the parent, the
  predictive margins can change.

All three hold the partition prior M-EP(1,0), masks, training components,
roster, 100 order hypotheses and query set fixed. Full-field Splink
compares the two original fields by exact agreement. The prevalence
control uses training links only. Both controls reproduce the frozen
[F1](ForestResults.md) scores and loss intervals. F1 uses a different
background and distortion law. Only the contrast inside F2 isolates
the change from equality to overlap.

## Joint-channel results against Splink

Relative changes use the unrounded scores. Negative is better. Each
linked file includes all five sets of scores, reliability bins, average
precision, risk and coverage, order sensitivity and paired uncertainty.

| Panel | Links / queries | Brier | Δ Brier | Log-loss | Δ log-loss | ECE | Slope |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Spend](supplements/token_sn.jsonl) | 88 / 126,756 | .000271 | −25.28% | .003117 | −0.39% | .002211 | 1.344 |
| [Restaurant](supplements/token_restaurant.jsonl) | 43 / 126,756 | .000235 | +134.61% | .002252 | +262.46% | .001911 | 1.390 |
| [Cora](supplements/token_cora.jsonl) | 169 / 13,530 | .002324 | +6.30% | .016287 | +18.14% | .011117 | 1.238 |
| [Abt–Buy](supplements/token_abt_buy.jsonl) | 257 / 65,280 | .003226 | −17.26% | .015578 | −39.10% | .001478 | 1.203 |
| [Amazon–Google](supplements/token_amazon_google.jsonl) | 138 / 54,300 | .001831 | −24.43% | .008385 | −50.70% | .001139 | 1.312 |
| [DBLP–ACM](supplements/token_dblp_acm.jsonl) | 228 / 65,095 | .000286 | −23.90% | .002854 | −4.44% | .002251 | 1.349 |

Four panels have lower point estimates on both losses. Only the two
product panels have both paired 95% difference intervals below zero.
For Abt–Buy the joint minus Splink intervals are [−.000829, −.000505]
for Brier and [−.010842, −.009236] for log-loss. For Amazon–Google
they are [−.000789, −.000375] and [−.009635, −.007565]. On Restaurant
both intervals lie above zero even after allowing a 5% degradation.
Spend, Cora and DBLP–ACM include zero in both contrasts at both margins.
The two product panels count as one domain. Each interval uses the same
2,000 paired entity resamples conditional on the fitted models, roster
and order multiset. The [independent review](MathTokenResults.md)
gives the interval signs for the other contrasts. These reused panels
cannot establish simultaneous noninferiority against all baselines.

Low ECE on a sparse set of positives is insufficient. At the .90
confidence cutoff on Amazon–Google, the joint law covers 99.66% of pairs
when counting both predicted links and predicted separations. **40% of
the positive predictions are false.** At .995 neither product panel
receives any positive prediction. An undefined false discovery fraction
does not establish the 0.5% risk guarantee. No link is accepted here.

## Sensitivity to ordering and projection

The largest weight refers to one of 100 order hypotheses. Effective
orders is the reciprocal sum of squared weights. Range is the difference
between the highest and lowest conditional probability for a given pair
after undoing each permutation. These are descriptive statistics for the
joint arm.

| Panel | Largest weight | Effective orders | Max range | Range > .10 |
|---|---:|---:|---:|---:|
| Spend | .088 | 23.13 | .941 | 236 |
| Restaurant | .226 | 6.44 | .856 | 463 |
| Cora | .225 | 11.57 | .646 | 229 |
| Abt–Buy | .484 | 3.10 | .802 | 677 |
| Amazon–Google | .521 | 3.11 | .937 | 397 |
| DBLP–ACM | .742 | 1.75 | .877 | 446 |

Of 451,717 queries, 157 exceed a .10 range under equality, 4,704 under
overlap and 2,448 under joint weighting. One order alone receives 98.9%
of overlap weight on DBLP–ACM. Exact marginalization holds for this
finite design. It cannot certify invariance to other order sets, temporal
validity or convergence of any earlier MCMC experiment.

The six rosters contain 2,708 observations. Of 5,416 possible field
values 138 are absent and 2,822 exceed five tokens. Of the retained
tokens 3,229 exceed eight scalars. Training comparisons share records
and weight large groups more heavily. Restaurant contributes only 19
complete positive training pairs. The pooled fit assumes ancillary masks
and treats published cross-file components as complete. Parameter
uncertainty, source-specific distortions, changes in collection regime
and unseen populations remain outside this contrast.

## Reproduction and limits

The [initial failing Rust test](https://app.buildbuddy.io/invocation/af1e210a-fd13-4384-85b0-2d55a4088370)
preceded implementation. The [five-target oracle run](https://app.buildbuddy.io/invocation/d78739de-f53f-4949-9df1-3084b765aee4)
at `831455b` preceded all panel runs. The [oracle](../../benchmarks/identity/general/token_oracle.py)
uses rational sums over the parent tokens and one residual atom. For
each mask, every potential child belongs to exactly one comparison class.
Across 24 checks the maximum unit-mass error was 2.23 × 10⁻¹⁶ or less.
Omitting the normalizer gave deviations above .0056 in all six
arm/design combinations. The [42 problems](supplements/general_token_oracle.jsonl)
through eight observations enumerate 832,176 pointer vectors and
95,292 canonical partition entries counting repeated orders. Maximum
absolute error was below 1.62 × 10⁻¹³ for log evidence and 5.56 × 10⁻¹⁶
for partition probabilities and both tails. Relative error on the rare
single-field masses was below 3.20 × 10⁻¹⁴. These are finite checks.

The [first panel run](https://app.buildbuddy.io/invocation/4982cbcb-ab57-44aa-a038-9111864b488d)
at `d0df2dc` passed 16 targets. A [further boundary test](https://app.buildbuddy.io/invocation/097e77d9-7a65-4a35-a245-3a1c0ac49288)
exposed positional decoding and two alternative unit tags. The corrected
binding requires named fields, a literal arm and the declared training
design. It never grants authority to publish.

The [18-target replay](https://app.buildbuddy.io/invocation/ad6a052b-bbc7-4605-8f9d-2be477458732)
at `45cc03b1a0b24dd79fd1b70f28bf92cfafadabe7` passed including the new
rejections, Rust and workspace tests. All 614 staged files match Git tree
`d4bfbafbe7e6ceb1aa6de3f50c1c293e1c86efdb` by mode and content. The
177 GOL inputs and one schema matched their pinned sources. Across
2,922 F2 numerical comparisons all values matched the first run exactly
after excluding resources and timings. The 1,920 F1 comparisons differed
from their original snapshots by at most 2.23 × 10⁻¹⁶. The independent
reviews examined the first results and the corrected source. The replay
supplies the separate execution evidence for the correction.

Follow the [pinned procedure](Implementation.md) with the revision above,
no test-result reuse and these targets.

```text
//:native //:workspace_tests //:general_token_wire //:general_token_tests
//:general_token_oracle //:general_forest_tests
//:forest_sn //:forest_restaurant //:forest_cora
//:forest_abt_buy //:forest_amazon_google //:forest_dblp_acm
//:token_sn //:token_restaurant //:token_cora
//:token_abt_buy //:token_amazon_google //:token_dblp_acm
```

The [manifest](supplements/manifest.json) records the seven F2 aggregates.
On the replay each token worker took 1.95–14.83 seconds including data
preparation, controls and resampling. Maximum reported RSS was 411,316 KiB.
These counters exclude tool setup, compilation and remote scheduling.
This private experiment uses square scratch only on bounded panels and
cubic recurrence work. It gives no large-population throughput guarantee.
