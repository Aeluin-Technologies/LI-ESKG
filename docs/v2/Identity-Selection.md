# Choosing a partition model and a review policy

For the subsequent matched experiment see the [partition registry](Partition-Registry.md).
It keeps the projection fixed across priors. The external references below
compare complete systems with different observation models.

## Recommendation

Keep the bounded constrained solver as the general proposal path. Only
the feasible worlds in its exact distribution qualify for loss-based
review. Retain the historical energy for replay. Require explicit selection,
calibration and versioning for the fixed-roster energy. Use the ordered law
as an experimental filter when the ordering itself has a scientific basis.
SN's alphabetical order has none. None of the tested profiles warrants
automatic publication. A reviewer's decision needs a separate operation,
the authorized complete assignment and renewed rights.

## Which pairs survive?

On the frozen Spend Network (SN) panel, 88 of 126,756 pairs are positive.
All 88 have direct support after global retrieval. Sorting 504 records
into 84 cohorts of six discards 39 before any solver runs. Within those
cohorts the first MAP returns 42 true and 323 false links. Of those false
links, 275 change across maxima, including 270 without direct scores.
[The partition audit](../../benchmarks/identity/metrics.py) separates
selection, support, ambiguity and incorrect links common to every mode.
The old groups of **three** retained 33 positives. Never use a local
log loss on the surviving pairs to claim that global recall improved.

## Whole-panel evidence

All ordered runs use [the same disjoint development folds](Identity-Qualification.md#whole-panel-law).
The null predictor is constant at training positives divided by training
pairs. It sees no test outcomes. AP integrates precision by recall
increments at distinct scores, including all ties together. Log loss uses
natural logs. The stress test blanks floor(n/5) names, keeps every row and
recomputes retrieval and features with frozen calibration.

| Held-out panel | Null log loss | Ordered log loss | Ordered Brier | AP | AP after masking |
| --- | ---: | ---: | ---: | ---: | ---: |
| Triples 71017 | .034470 | .008440 | .001884 | .834 | .665 |
| SN | .005911 | .002439 | .000343 | .671 | .466 |
| Restaurant | .003054 | .000615 | .000115 | .866 | .506 |
| Pairs 513073 | .019170 | .004033 | .000804 | .873 | .691 |

For SN the 95% entity bootstrap intervals are [.001058, .004042] for
log loss, [.000173, .000541] for Brier and [.565, .803] for AP. The
paired log-loss difference from the null is [−.004492, −.002484].
Each of 500 replicates draws whole entities with replacement. A within-entity
pair gets the entity multiplicity, a between-entity pair the product of
both multiplicities. These are fixed-prediction intervals conditional on
the fitted model and selected fold. They exclude refitting, order and
sampler uncertainty. For positive pairs the mean estimated probability
falls from .640 at entity size two (25 links) to .343 at size six (30
links). The latter represents only two entities.

The [stability study](../../benchmarks/identity/stability.py) permutes
one fixed matrix 100 distinct ways with seed 304729. Undo each permutation
before comparing any pair or greedy co-assignment. The largest absolute
change from the original is .511. For 68 pairs the range including the
original reaches .1. Greedy F1 ranges from .671 to .728. Averaging the
100 laws gives .002435 log loss and .655 AP. This small improvement in
one metric comes with lower AP. A later observation cannot revise earlier
marginals given fixed weights. Use explicit re-resolution for corrections.

### Reliability and selective risk

![SN reliability and selective risk, labelled by positive calls](evidence/sn-curves.svg)

The SN reliability curve is far from diagonal. In the lowest bin 125,303
pairs have mean prediction .000000321 and observed frequency .0000878.
In [.25, .50) the respective values are .396 and .100 on only 20 pairs.
For each threshold below, accept a pair decision if its larger class
probability clears the threshold. This differs from filtering greedy
assignments. These diagnostics need not define a transitive partition.

| Confidence | All-pair coverage | Conditional error | Positive calls | Wrong positive calls |
| ---: | ---: | ---: | ---: | ---: |
| .50 | 100% | .0339% | 61 | 8 |
| .75 | 99.961% | .0260% | 32 | 0 |
| .90 | 99.904% | .0213% | 25 | 0 |
| .95 | 99.853% | .0213% | 0 | undefined |
| .99 | 99.830% | .0205% | 0 | undefined |

[Aggregate evidence](evidence/stability.jsonl) includes every populated
reliability bin (bounds, count, predicted and observed frequency), risk
rows (threshold, coverage, error, positive count and positive risk), and
intervals in Brier, log loss, paired Brier and log-loss differences, AP
order. Each permutation row records Brier, log loss, AP, mean absolute
change overall and on true pairs, maximum absolute change, number changing
by at least .1, changed greedy pairs, true and false positives and greedy
F1. Ranges give per-column minima, medians and maxima.

## Exchangeability and decisions

The [independent oracle](../../benchmarks/identity/exchangeable.py)
enumerates all 203 restricted growth strings on six records. Rebuild
the law from the journal's scored union, check both native profiles
to absolute tolerance 1e−12 and recover the same prior-removed log
weights. Compare an ordered law using raw weights and training odds,
and two exchangeable priors tilted by the fixed-roster energy. For
discount d set concentration to (1−d)/r − 1 to match the training pair
rate r. Check the prior normalizer and induced pair rate explicitly.

| Conditional on 1,260 local pairs with 49 positives | Brier | Log loss | AP |
| --- | ---: | ---: | ---: |
| Pooled v1 | .06264 | .27393 | .575 |
| Roster v2 | .06999 | .29668 | .608 |
| Ewens, d=0 | .03666 | .15866 | .589 |
| Pitman–Yor, d=.5 | .03656 | .15750 | .544 |
| Ordered | .02282 | .09942 | .612 |

Both native profiles have 66 tied MAP problems. Across all optimal
assignments 90 links are forced (42 correct), 535 optional and 524
lack direct positive support. The last category can overlap the others.
Before abstention Binder selects one positive on v1, VI seven, all true.
Both select none on v2. Both exchangeable variants choose all singletons
under all four objectives. A low average pair risk can conceal complete
failure to recover links.

[Rust review](../../crates/li-inference/src/partitions/review.rs) minimizes
whole-partition error (MAP), symmetric pair error (Binder), normalized
variation of information or signed posterior disagreement over feasible
actions. An edge of marginal p has disagreement weight |2p−1|. Adding
min(p,1−p) recovers Binder, so the two criteria should agree. The
oracle verifies this identity. VI uses natural-log entropy divided by
log n. Tied actions or risk at or above the declared deferral cost yield
no recommendation. The illustrative cost .20 retains six v1 Binder
cohorts, all without true links. No cost was selected for operational use.

On **all** SN pairs the two Gibbs chains per discount use the same
training bins as the ordered law, subtract prior log odds exactly once
and sum the resulting pair energies within blocks. This deliberately
stresses dependence between comparisons. It can reinforce shared
evidence many times. Forty warmup and 120 retained sweeps per chain
with conditional pair averaging are a fixed budget. On four records
maximum differences from enumeration were .00051 and .00307 after
3,000 retained sweeps. On SN the chains differ by up to .190 and .585.
Treat these estimates as **unconverged**. Log losses are .05384 and
.05513, AP .193 and .193. For 9 and 10 pairs the match estimate rounds
to one. Sum the nonmatch tails separately without clipping or removing
any pair. [Results](evidence/exchangeable.jsonl) include chain diagnostics.
These findings reject use of these two raw tilts for decisions and leave
other exchangeable observation models open.

## Energy scale and roster size

[Fit a separate composite log-energy slope and per-block reward](../../benchmarks/identity/temperature.py)
for each profile and population by minimizing training pair log loss.
Use exact groups of six ordered by normalized name. The training grid
crosses slopes {0, .5, 1, 2, 4, 6} with integer rewards 0 through 5.
The incomplete development tails of 3 SN and 4 Restaurant records are
reported separately. Evaluate every test row. Reconstruct the v1 divisor
from the v2 scored union, verified against both native runs on SN above.
Hold the fitted parameters fixed when reducing group size to three.

| Panel | Group size | Retained positives | v1 raw → fitted loss | v2 raw → fitted loss |
| --- | ---: | ---: | ---: | ---: |
| SN | 6 | 49/88 | .274 → .110 | .297 → .124 |
| SN | 3 | 33/88 | .329 → .214 | .346 → .190 |
| Restaurant | 6 | 32/43 | .282 → .101 | .304 → .111 |
| Restaurant | 3 | 26/43 | .400 → .314 | .433 → .255 |

Both fits choose slope 6 at the grid boundary, with reward 2 for SN and 4
for Restaurant. Each row compares profiles on the same local pairs. The
preferred profile reverses between sizes. Changing size also changes
selection, counts and frequency adjustments. [These results](evidence/temperature.jsonl)
support separate calibration and keeping the feature opt-in. They do
not establish an optimum, transferable scale or a repair for lost links.

## External references

[The isolated R target](../../qualification/references/compare.R) runs
two experiments. On a seeded 20-record two-file example all three
recover four of seven links with no false link. On the full SN roster
the evaluator reuses the historical archive hash, entity fold and order.
All 126,756 pairs enter Brier. Only the evaluator sees test entity keys.
The comparison changes the observation model and the supervision as
well as the inference method. It cannot rank solvers in isolation.

| SN method | Brier | True links called | False links called | Missed |
| --- | ---: | ---: | ---: | ---: |
| LI ordered, conditional greedy | .00034292 | 55 | 8 | 33 |
| exchanger with SALSO Binder | .00050754 | 44 | 21 | 44 |
| exchanger with SALSO VI | .00050754 | 44 | 21 | 44 |
| CHOMPER CAVI with SALSO Binder | .00059878 | 11 | 4 | 77 |

* [exchanger 0.3.0](https://github.com/cleanzr/exchanger/tree/d3646b14bfbf4e2887fac2fe8e68f15fe0dabeee)
  uses a Pitman–Yor prior with random parameters, categorical distortion,
  500 burn-in steps and 400 saved samples with thinning interval two.
  Attributes are first and last tokens, locality, postcode and name
  length. Missing categories are row-specific. One chain provides
  a reference sample without convergence certification.
* [CHOMPER 0.1.5](https://cran.r-project.org/web/packages/chomper/index.html)
  approximates the law by coordinate-ascent variational inference. Use
  a single registry with duplicates and treat name length as a normalized
  continuous measurement. In the small example the fourth field is ordinal
  for CHOMPER and categorical for exchanger. Sparse or extreme similarity
  estimates make a clipped log loss inappropriate.
* [SALSO](https://cran.r-project.org/web/packages/salso/refman/salso.html)
  0.3.80 estimates a partition given draws or a posterior similarity
  matrix. Use eight single-core runs per SN objective. The draw-based
  calls warned that possible zealous attempts exceeded the default limit.
  The matrix call uses sequential allocation without zealous moves.
  These are bounded heuristic actions. Equal counts do not prove equal
  partitions or a shared optimum.

The [reference output](evidence/references.txt) comes from an isolated
R 4.5.2 worker. The [runner](../../qualification/references/run.sh) pins
the package snapshot and checks the exchanger source archive. It builds
against current system dependencies including C++17. No package enters
the production dependency graph. Keep the two GPL projects isolated
([exchanger](https://github.com/cleanzr/exchanger/blob/d3646b14bfbf4e2887fac2fe8e68f15fe0dabeee/DESCRIPTION),
[CHOMPER](https://cran.r-project.org/web/packages/chomper/index.html)).
Check [SALSO metadata](https://cran.r-project.org/web/packages/salso/index.html)
and the exact transitive licenses before any redistribution.

## Signed remote runs

Use the [reproduction procedure](Identity-Qualification.md#reproduce-from-a-signed-revision).
Each target below has a separate BuildBuddy invocation. Repeated samples,
worker costs and floating-point reductions can vary.

| Target | Signed revision and run |
| --- | --- |
| Stability and bootstrap | [ef92b68](https://app.buildbuddy.io/invocation/8d93ab0c-25c5-49b4-b7ce-f60807ce27fd) |
| Native review | [92ca6ae](https://app.buildbuddy.io/invocation/da3c870d-51e8-4753-b495-922b5fa014e0) |
| Exchangeable laws | [7c77df1](https://app.buildbuddy.io/invocation/779d3c43-2280-40e2-895c-a6c038e95880) |
| Temperature and support | [51ef1fe](https://app.buildbuddy.io/invocation/f35e9582-abd8-44e8-879b-752b7102e3e6) |
| External references | [82bcec4](https://app.buildbuddy.io/invocation/cdaaff8d-9f9d-40cb-adc0-677626c75822) |
| PostgreSQL and SpiceDB publication | [626132c](https://app.buildbuddy.io/invocation/7592a3aa-4735-4d74-8020-f2d5dd16de19) |

The [host](../../providers/postgres/README.md) test covers two tenants,
independent approval storage, a failed replacement transaction, lost receipt,
terminated PostgreSQL backend, a separate revocation process using SpiceDB,
and fail-closed recovery from an interrupted policy change. The primary is
the sink. The gate relies on cooperating policy writers. Multi-primary
failover and unrelated external sinks remain outside the evidence.
The GOL identity export remains one-way and adds no causal evidence to LI.
