# What changes when the collection process is known?

**Retain explicit selection and abstention.** The source constraints are informative
on the synthetic design that generated them. The isolated channel gains miss the
10% criterion. The literal-prefix experiment fails badly on all six observed
panels. The high-recall retrieval experiment can retain an entire admissible
frame. These findings do not establish a default, convergence, four-domain
noninferiority or a safe decision. Keep [the original report](Results.md).

## D1 — separating the two effects

[Protocol](DesignProtocol.md) · [Control 2](supplements/design_2.jsonl) ·
[Control 6](supplements/design_6.jsonl) · [Independent review](MathDesignResults.md)

Each row below holds the observation process and partition support fixed
while changing the treatment of dependence. For each control, 1,000 fresh
rosters with eight rows give 28 pairs each. The 2,000 paired bootstrap draws
resample entire rosters. Expected loss integrates the missing assignment given
the observations, source labels and known simulator design. Realized loss uses
the generated truth. Relative gains are ratios of means.

| Control and support | Expected v1 | Expected v2 | Expected gain with 95% interval | Realized gain |
| --- | ---: | ---: | ---: | ---: |
| 2, all partitions | 0.19439 | 0.17665 | 9.12% [7.44, 10.81] | 9.04% |
| 2, one per source | 0.04387 | 0.04196 | 4.37% [3.08, 5.77] | 3.04% |
| 6, all partitions | 0.28699 | 0.28097 | 2.10% [1.73, 2.47] | 2.22% |
| 6, one per source | 0.11417 | 0.10944 | 4.14% [3.88, 4.41] | 4.70% |

The known-channel v2 under the true source constraint minimizes conditional
expected log-loss for this simulation. Against unrestricted v1 the estimated
joint ceilings are 78.42% and 61.87%. They change both the observation law
and the prior support. They cannot be attributed to the channel improvement.
Even with the correct constraint, very little of that gain is available from
changing the observation model alone. The 10% point gate fails for both
controls. The unrestricted interval for control 2 contains 10%. The first
100-roster M1 result of 12.26% remains a separate observation.

The independent products over 24 possible bijections agree with conditioning
the 4,140 canonical Rust worlds. Maximum recorded D1 discrepancy across
mass, co-reference and numerical consistency checks is below 2.28 × 10⁻¹⁵.
The original unrestricted Rust tail comparison separately requires strict
absolute error below 10⁻¹⁰. Neither oracle uses latent labels as predictors.
The matched design conditions on a structural fact supplied by the
simulator. Applying that constraint to a source that can contain duplicates
would discard plausible worlds.

### Cross-source calibration

The 16 admissible pairs per roster include four positives. The 12 structurally
negative pairs still enter the 28-pair losses above. The following table uses
realized outcomes and only the 16 cross-source pairs.

| Control | Unrestricted Brier v1 → v2 | Matched Brier v1 → v2 | v2 ECE unrestricted → matched | v2 slope unrestricted → matched |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0.08069 → 0.08168 | 0.02531 → 0.02467 | 0.0767 → 0.0024 | 0.949 → 0.990 |
| 6 | 0.12928 → 0.13022 | 0.06344 → 0.06092 | 0.1019 → 0.0057 | 0.949 → 0.954 |

Unrestricted v2 lowers the cross-source log-loss while slightly worsening
Brier. Structural knowledge changes this picture. The estimates assume the
known simulator parameters. They do not measure recovery from unknown sources.

## L1 — a normalized model can still fail

[Protocol](LiteralProtocol.md) · [Rust model](../../crates/li-inference/src/population/general/literal.rs) ·
[Panel worker](../../benchmarks/identity/general/literal.py) · [Initial review](MathLiteralResults.md)

The alternative law gives positive probability to any prefix of at most three
Unicode scalars. It distinguishes missing and empty strings, tracks repetition
within an entity and cancels the independent reference in partition odds.
It conditions on a fixed training estimate. Its independent fields and
position-wise base can strongly overweight a rare common prefix. It is
a private alternative to the existing finite trajectory model. The latter
may also use other attributes. Comparing their results changes representation.

All panels were previously observed. Use the same disjoint folds, M-EP,
four collapsed chains, 128 warmup and 256 saved sweeps. The table shows
conditional estimates for the three sampled laws and the unchanged structured
comparator. Lower log-loss is better. The last column is the number of urn
tail series meeting the individual diagnostic screens, out of 64 series
for 32 monitored queries. A passing series cannot qualify a chain.

| Dataset | Splink | v2 | iid redraw | L1 urn | Tail screens |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Spend](supplements/literal_sn.jsonl) | 0.003129 | 0.006301 | 0.006305 | 0.031651 | 4 |
| [Restaurant](supplements/literal_restaurant.jsonl) | 0.000621 | 0.004097 | 0.004099 | 0.004998 | 36 |
| [Cora](supplements/literal_cora.jsonl) | 0.013787 | 0.069663 | 0.069800 | 0.118844 | 0 |
| [Abt–Buy](supplements/literal_abt_buy.jsonl) | 0.025581 | 0.026501 | 0.026501 | 0.113490 | 8 |
| [Amazon–Google](supplements/literal_amazon_google.jsonl) | 0.017008 | 0.017716 | 0.017804 | 0.037019 | 6 |
| [DBLP–ACM](supplements/literal_dblp_acm.jsonl) | 0.002987 | 0.022286 | 0.023793 | 0.041188 | 0 |

All six empirical urn losses are infinite. Each urn run has a maximum
conditional interchain gap above 0.99999. The allowed limit is 0.10.
All 24 binary and structural screens are indeterminate. The v1 controls
and both estimators are preserved in the linked aggregates. The conditional
means of the two update orientations reduce the problem of unobserved events
in finite samples. They do not repair poor mixing. Paired entity intervals
condition on these fitted runs, omit Monte Carlo uncertainty and withhold
log-loss intervals for infinite point estimates. None ranks the exact laws.

Two Cora v2 mean tails and one DBLP–ACM L1 mean tail are below the 53-bit
uniform generator step. That count cannot bound the number of unresolved
individual transitions. No claim is made about sampling such extreme events.
After the review, threshold-one coverage requires an exactly zero opposing
tail. No conditional result now reports certainty. Cancellation tests cover
admission, fitting, warmup and retained sweeps. The optional traces are
available only in the bounded private `general_study_v1` interface and never
enter the journal. [Defensive follow-up](SecurityDesignResults.md).

## R1 — the cost of retaining true links

[Protocol](RetrievalSupplement.md) · [Fixed profile](supplements/population_candidates.jsonl) ·
[Names](supplements/rescue_names.jsonl) · [Categorical scenarios](supplements/rescue_fields.jsonl)

The earlier union gave 76.01% reduction on Restaurant. A separate, pre-existing
population-index/v1 worker caps document and context postings at 64 while
preserving all five structured rules. It retains 43/43 links in 14,972
Restaurant candidates (88.19% reduction) and 88/88 in 39,140 Spend candidates
(69.12%). Both pass the direct-link thresholds. There are no missing primary
names on these projections. R1 adds no edge on either. These are repeated
measurements on the original 504-row frames.

The indexed profile misses 11 of 360 and 5 of 180 true links on the original
two synthetic panels. Offering all edges incident to a missing name restores
those 16 links. On 100 new triples panels and 100 new pairs panels it recovers
1,222 and 385 previously missed links. All 54,000 true links are present at
an additional cost of 1,548,097 candidate comparisons. Mean reduction falls
from 88.19% to 73.47% for triples and from 89.61% to 80.38% for pairs.
These are implied costs. The new edges were never scored or treated as evidence.

For three categorical fields, 511 of 1,600 fresh panels initially miss the
98% recall target. All reach the target after rescue, with minimum recall
98.046875%. Missed links fall from 14,647 to 130 out of 569,600. Comparisons
rise from 112,383,391 to 177,301,903 of 206,148,000. Applying known simulation
constraints then retains 94,748,927 of 110,653,600 admissible comparisons with
the same recall. The serialized `full_frame` counts refer to all pairs.
The `unpruned` count refers to the admissible frame. It is 446, including
every correlated-distortion panel. In that case the source restriction
accounts for the entire reduction. The MCAR and missing-identifier controls
remove only 1.95% and 0.34% of admissible comparisons on average. These results
give no production guarantee or reason to skip a global inference hypothesis.

## Evidence and reproduction

[Manifest](supplements/manifest.json) · [Numerical review](MathRetrievalResults.md) ·
[Boundary review](SecurityRetrievalResults.md) · [Private interface review](SecurityLiteralResults.md)

Use the [BuildBuddy staging instructions](Implementation.md) with the revision
in the manifest. The [D1 and L1 run](https://app.buildbuddy.io/invocation/23187582-ef9b-447b-a14f-6f9d288ee618)
uses `//... //:magellan_catalogue` at `1ce6680`.
The [R1 run](https://app.buildbuddy.io/invocation/7ef7a5a1-4195-460c-b5ec-59bcbf83c6a0)
uses `//:rescue_names //:rescue_fields //:general_oracle //:population_candidates`
at `a803f16`. Both disable test-result reuse. The manifest hashes canonical
JSON lines with sorted keys, compact separators, ASCII escaping and trailing
newlines. Costs and process measurements vary across workers.
`//:supplement_evidence` checks the frozen aggregate files, including negative
outcomes. The scientific workers run independently of this integrity check.
A [separate lookup control](LookupControl.md) documents the performance alert.
