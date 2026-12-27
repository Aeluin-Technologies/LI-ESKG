# K2 · When only one field survives a shared distortion

**Partial preservation breaks a specific limit of K1 on DBLP–ACM.
It does not qualify a linkage model.** In all three frames allowing
one retained title prefix gives a lower Brier score than even the
optimistic lower bound for K1 with the joint (3,3) key. The log loss
crosses that bound twice. Splink still has smaller losses in every
one of those comparisons. On Restaurant the same change raises Brier
by 573%. These are diagnostics on previously inspected data.

## What changed

The [protocol](NestedProtocol.md) fixed the experiment at `ef7a425`
after [mathematical](MathNested.md) and [boundary](SecurityNested.md)
review. The original control either retains a joint key or redraws
the entire report. K2 lets the retained prefix of one field constrain
the redraw of the whole report. For example, two records with
different author prefixes can now report the same latent title prefix
without a full redraw. Their masks and other field remain part of the
observation. This changes the normalized likelihood.

* `first_partial` holds joint retention at 1/2 and changes half of the
  remaining draws to first-field retention. `first_equal` holds the
  probability of any retention at 1/2 and divides that mass equally
  between joint and first-field retention. Repeat for the second field.
* Pooled and hierarchical experiments both integrate uncertain fine
  retention on the same two-point grid, with matched source marginals.
  Fit the background on A. Condition on verified T groups, then update
  with unlabelled U evidence. Only evaluation uses U truth.
* Keep M-EP(1,0) with θ equal to the full prediction roster size,
  the same dictionary, intervals, comparisons and fixed query frame.
  [Rust](../../crates/li-inference/src/population/general/nested.rs)
  integrates latent seating counts and marked moments on bounded
  rosters, without a sampled partition or an observation order prior.
  [Python](../../benchmarks/identity/general/nested_model.py) combines
  the two tails across rate cells through the private
  [wire](../../python/src/nested.rs). No mixing of incompatible targets.

## Comparing attainable and observed losses

The [K1 bound](NestedProtocol.md#motivation-and-a-k1-limit) uses only
discordant positive pairs. It grants perfect predictions everywhere
else. It applies to this joint key, prior and roster even if shared
retention is reestimated. The columns below show absolute losses.
The K2 columns preserve the first field when retaining only one.
On DBLP–ACM the first field is title and the second is authors.

| DBLP–ACM frame | Loss | K1 fixed33 | K1 floor | K2 equal | K2 partial | Splink |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Brier | 0.002056 | 0.001928 | 0.001603 | 0.001485 | 0.000376 |
| Additional | Brier | 0.002113 | 0.002001 | 0.001882 | 0.001761 | 0.000247 |
| Third | Brier | 0.002020 | 0.001832 | 0.001586 | 0.001478 | 0.000491 |
| Original | Log loss | 0.015026 | 0.008506 | 0.008149 | 0.007188 | 0.002987 |
| Additional | Log loss | 0.015618 | 0.009108 | 0.011075 | 0.009846 | 0.002109 |
| Third | Log loss | 0.014489 | 0.007672 | 0.006975 | 0.006107 | 0.003933 |

The intervals compare actual fits. They do not measure uncertainty
about the analytic floor. For partial minus fixed33 the paired 95%
intervals are as follows.

| Frame | Brier difference | Log loss difference |
| --- | ---: | ---: |
| Original | [−0.000857, −0.000206] | [−0.010126, −0.003760] |
| Additional | [−0.000764, +0.000246] | [−0.009526, +0.001760] |
| Third | [−0.000841, −0.000173] | [−0.009916, −0.006821] |

Across all twelve frames, first-field partial preservation lowers
point log loss on nine and Brier on four relative to fixed33.
The respective counts with intervals entirely below zero are five
and two. Second-field partial preservation increases log loss on
all twelve, with eight intervals entirely above zero. The choice of
preserved field matters. These scores cannot choose it for future use.

## Source effects and calibration

On Amazon–Google, with the first field retained, the hierarchical
means for the two fine retention rates after T are (0.297, 0.340)
for all frames. After including U they become (0.252, 0.683),
(0.691, 0.309) and (0.727, 0.250). Even the ranking reverses.
The hierarchical update raises point log loss relative to pooling
on all three frames with either projection. A posterior rate here
is conditional on the observation law and roster. It cannot certify
a stable source quality. On the three single-source frames, pooled
and hierarchical predictions agree to within 2.23e−16 for both
projections. Unobserved source parameters remain uncertain.

There were 822,682 admissible pair queries and 2,206 positive queries
across the frames. Repeated panels share a design and do not supply
independent domains. The [evaluation](../../benchmarks/identity/general/nested_panel.py)
uses 2,000 valid paired entity resamples with fixed fits for each of
1,344 loss contrasts. The intervals are pointwise. They omit refitting,
model selection, annotation uncertainty and multiplicity.

* Of 96 alternatives, one has both point losses below Splink, four
  fall within 2% and sixteen within 5%. None has both upper endpoints
  within even 5%. Thus the four-domain claim fails.
* Maximum ECE is 0.006641 rounded. Only two slopes pass [0.90, 1.10],
  both first-field equal retention on DBLP–ACM (0.913 and 0.931).
  Neither meets the two loss requirements. Four slopes are negative.
* No model selection, independent calibration, inference about a new
  source, general MNAR recovery or acceptable false-merge risk follows.
  All reports abstain, deny eligibility and deny publication.

## Reproduction and review

Use the [BuildBuddy procedure](Implementation.md#reproduction-on-buildbuddy)
with revision `418c0610bcdf85069b48d4d7edecc728d3dbc3aa` and tree
`ab5c70db7523f6c79dfaa8ca9a236104ac156bb0`.
Before scoring, run [the three controls](https://app.buildbuddy.io/invocation/a7797bd4-4581-45d1-bd56-d05555e847a5)
on `//:general_nested_tests`, `//:native` and `//:general_nested_oracle`,
including the independent [finite oracle](../../benchmarks/identity/general/nested_oracle.py).
Over 14 cases through eight rows it enumerates 11,453 partition
entries. Normalization and pair errors are below 7.13e−14, log tails
and evidence below 1.14e−13, and rate moment errors below 1.46e−14.
The permutation discrepancy is zero. Joint-only and single-source
checks differ by at most 1.12e−16.

The [scoring invocation](https://app.buildbuddy.io/invocation/f7fe0567-d204-4877-b785-4fe05d7a6d7d)
passed 16 targets. Use the oracle and all twelve `nested_*` entries
under `418c061` in the [manifest](supplements/manifest.json) for the
numerical outputs. The three comparator scores and intervals reproduce
the pinned K1 reports. Maximum joint-control log-tail error is below
4.55e−13. Each panel verified guest sizing at eight CPUs and 32 GiB.
Measured panel time ranged from 3.28 to 54.77 seconds, including data
preparation and excluding toolchain and queue time. Peak process RSS
was 540,748 KiB. Per-call solver reservations peaked at 134,015,744
bytes and 20,539,103,488 work units. These are separate from host
storage and measured time. This study covers at most 512 prediction
rows and cannot establish large-roster throughput.

In 164 of 168 rate cells, 116,374,865 instrumented products rounded
to zero in aggregate. Exponential, normalization and host counters
were zero. Required tails stayed positive. These observations and
the finite oracle give no uniform numerical guarantee at larger sizes.

Read the independent [mathematical](MathNestedResults.md) and
[defensive](SecurityNestedResults.md) reviews. The
[archive gate](../../qualification/general/supplements.py) recomputes
the discrete updates and K1 floors, checks controls and enforces
the observed vetoes. Use `//:supplement_evidence` on a revision that
contains the archive.
