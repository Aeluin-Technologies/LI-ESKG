# T4 preregistration — all-pair coassignment by entity size

The sixteen selected T1 queries on the 4,096-report simulation contained
no positive link. This follow-up keeps those queries for diagnostics
and evaluates coassignment on **every unordered pair** using complete
posterior draws. The three populations are reused. The comparison is
exploratory and cannot serve as independent validation.

Adopt the [mathematical](MathSetTruthPopulation.md) and
[boundary](SecuritySetTruthPopulation.md) reviews. Verify the complete
selection separately from the common hash. Reconcile all stratum and
chain totals with wide integers. The Binder score against the generation
labels differs from the posterior risk of choosing an action. Apply
the singleton implication only for an upper bound below 0.5 by more
than 1e−10.

## Paired workloads

Run six isolated BuildBuddy jobs without test-result cache. Target
`truth_population_{n}_{arm}` runs
`python -m general.truth_population {n} {arm}` with n in 504, 864, 4096
and arm in `mep`, `dp`. Use [T1 scale](SetTruthScale.md) unchanged.
Call `truth_scale.sample(n)` and pass only its measured projection to
`truth_scale.prepare`. Keep the separate simulated entity ordinals on
the evaluator side. No training, hyperparameter selection, resampling
of cohorts or new query selection is allowed.

Both arms use the custom partition profile. The sole intervention is
the prior. Arm `mep` uses M-EP with lambda one, discount zero and final
concentration n. Arm `dp` uses the ordinary Dirichlet process with
concentration one and zero discount. Both keep every trajectory,
global scenario, emission, roster position, timestamp, guide, query,
anchor, budget and seed. The two jobs at each size must agree on
`input_sha256`, computed over the synthetic request with only the
top-level selection removed. Use SHA-256 of UTF-8 Python JSON with
sorted keys, comma and colon separators, no extra whitespace and
`allow_nan=False`. This aggregate reproducibility check does not
authenticate a real-world projection. A mismatch or missing arm
precludes a paired comparison.

Use `general.truth_ceiling.bound(projection, selection)` once per arm
without labels. Keep the returned concentration, minimum trajectory
mass and link ceiling in `bound` as specified in
[the probability bound](SetTruthCeiling.md). It bounds a marginal
posterior probability and hence expected draw recall. A finite chain
average or an individual draw may exceed it. Never constrain samples
or filter results using this bound.

## Scoring frame

Let L and S be the numbers of simulated entities with 320 and two reports
respectively. The five disjoint pair populations are fixed independently
of observed values and retrieved guides. The first two columns are pairs
within one entity. The next three are pairs between distinct entities.

| Reports | Long | Short | Long–long | Short–short | Long–short | All pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 504 | 51,040 | 92 | 0 | 16,744 | 58,880 | 126,756 |
| 864 | 51,040 | 272 | 0 | 147,424 | 174,080 | 372,816 |
| 4,096 | 306,240 | 1,088 | 1,536,000 | 2,365,312 | 4,177,920 | 8,386,560 |

The denominators are L times C(320,2), S, 320² times C(L,2),
4 times C(S,2) and 640LS. Their sum must equal C(n,2). A coassigned
pair means two reports are in the same block of a retained partition.
Count each pair once in that draw. Retain repeated partitions with
multiplicity. Never treat draws, pairs or reports as independent test
populations.

For each draw, maintain occupied cells of the contingency table between
true entity and sampled block, plus counts of reports from long and
short entities per sampled block. Each new report contributes the
previous count of its cell as true links, the same-size block count
minus that cell as false same-size links, and the opposite-size block
count as false mixed links. The evaluator processes D draws in expected
O(nD) time with O(n) auxiliary space per draw. No dense pairwise or
entity-by-block matrix is permitted. The existing private retained
worlds consume O(nD) space, accounted separately.

Use `general.truth_overlap.summarize(labels, worlds, chains=4)` for the
pooled result and four consecutive chain summaries. For each of the five
strata report its pair count, mean coassigned count per draw and their
ratio. Sum the first two means for TP and the last three for FP.
Subtract each from its corresponding positive or negative denominator
for FN and TN. Report precision TP/(TP+FP), recall TP/(TP+FN) and
symmetric Binder loss (FP+FN)/C(n,2). These are functions of mean
counts. An empty denominator yields JSON null. Include every retained
world. The long–long rate is undefined at both smaller sizes.

## Execution and refusals

The T1 private entry must return `indexed_collapsed`. Preserve the four
512-warmup, 1,024-retained chains, seed 20270111, 8,000 guides at the
two standard sizes and 200,000 at 4,096. Check exactly 4,096 equally
weighted worlds in chain order and verify each arm's T1 reservations.
Reuse all sixteen original monitored pairs, four critical and twelve
exploratory, and all required scalar, scenario and range diagnostics.
Keep indeterminate or failed diagnostics visible. These checks do not
establish convergence of all-pair summaries.

Preflight the same 100 billion solver units, 512 MiB solver payload,
16 MiB request, 256 MiB private reply and T1 option limits. Each job
records separate preparation, inference and evaluation time, guest
checks and process usage. Evaluate the 1,800 second and 16 GiB maximum
RSS infrastructure screen independently per arm on a verified eight-CPU,
32 GiB guest. Count evaluation inside the elapsed budget. Refuse an
invalid roster, support, world shape, accounting mismatch, lost
numerical support or solver rejection. No fallback, subset rescue,
reranking or outcome-dependent tuning.

Before scoring, compare sparse counts with explicit tiny pair loops and
check permutations, repeated draws, chain pooling, all-singleton and
all-joined partitions, absent strata and invalid shapes. Check that the
canonical digest ignores only selection, both priors are as registered,
and scoring labels cannot affect the request. Emit one private aggregate
JSON line strictly below 256 KiB per job with `protocol=T4_population`,
`eligible=false`, `abstain=true` and `publication=false`. No keys, rows,
individual assignments, pair predictions or traces leave the evaluator.
The results describe posterior draws conditional on this simulation.
They provide no partition decision, calibration proof, production
qualification or permission to publish identities.
