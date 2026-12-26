# Complete population qualification

**Scope.** We can now compute one joint empirical law over each authorized
panel without deleting cross-cohort links. This establishes a bounded
experimental route. It does not qualify a universal prior or the accuracy of
an automatic identity decision. Keep `standard_entity_resolution` without
an implicit family. See [the target and algorithms](Population.md) and
[the consumer boundary](Consumer.md).

## Selection before inference

The four [direct support records](evidence/candidates.jsonl) cover the
entire evaluation rosters. Candidate generation has no access to the labels.
The [new provider](../../crates/li-factors/src/candidates/indexed.rs)
uses inverted postings with a versioned frequency cap of 64 on additional
trigrams and shared context keys. All five structured passes remain active.
The [panel bridge](../../benchmarks/identity/population_candidates.py)
retains overlapping sources and rule versions, fixes the projection and
scores each selected pair once using Splink 5.0.0 and DuckDB 2.0.0.
No independent cohort classification is involved.

| Panel | Observations | Pairs scored directly | True links retrieved | Pair reduction | Mean degree | Isolates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spend Network | 504 | 39,140 | 88/88 | 69.12% | 155.32 | 1 |
| Restaurant | 504 | 14,972 | 43/43 | 88.19% | 59.41 | 7 |
| Synthetic triples | 360 | 7,829 | 349/360 | 87.88% | 43.49 | 0 |
| Synthetic pairs 513073 | 360 | 6,554 | 175/180 | 89.86% | 36.41 | 0 |

Against [the previous index](../../benchmarks/identity/retrieval_v3.md),
the two public samples use 2,602 and 15,432 fewer direct comparisons.
The document pass uniquely contributes ten Spend Network positives.
A zero unique contribution can indicate redundancy. It does not establish
that removing a strategy is harmless on other populations. Per-strategy
misses, leave-one-out recall, posting work, CPU-independent work counters,
wall time and process high-water RSS are in the data. RSS covers the
whole Python process and prior panels. Reduction excludes inference
and evaluation work. The native index handles 4,096 rows in its own tests.
The public Splink benchmark adapter still has limits of 512 rows and
65,536 selected edges. No claim concerns a whole country or data beyond
the declared panel.

Sorted groups of six used to leave only 49 Spend Network positives
reachable, and even candidate-led grouping lost 19. All 88 are now in
the same question. Both synthetic panels have missed candidates. Their
missing edges have finite energy and are evaluated alongside all other
pairs. This preserves eligibility, without promising recovery of every
true link.

## Inference and calibration

The [aggregate records](evidence/fits.jsonl) include the complete
joint-draw diagnostics and metrics for each fit, without row data.
The [development folds](../../benchmarks/identity/ordered.py) exclude
the evaluation entities. Spend Network development has 267 rows and 46
links, Restaurant 310 and 19. The public data are the pinned
[Spend Network sample](https://doi.org/10.5281/zenodo.15888942)
by Roberto Avogadro, CC BY 4.0, and the [Restaurant records](https://cleanzr.r-universe.dev/restaurant/doc/manual.html)
by Steorts, Kaplan and Sunil, CC0. Restaurant is a sample from two
sources with linked entities excluded from training. Neither experiment
establishes transfer to an unseen time period or source. Two synthetic
generators exercise different cardinalities and corruption. The same
training entity folds, panel order, provider parameters, candidates,
energy table, query order, seeds and compute budgets apply to each group
of five configurations. Three population sizes use frozen parameters
and fresh global retrieval.

For each panel and profile the table gives the range over the five priors.
The comparison baseline forecasts the development link rate on every
evaluation pair. AP is the step integral of precision against recall with
ties grouped. A low loss alone does not demonstrate useful decisions.

| Panel | Baseline log loss | Raw log loss | Budget v1 log loss | Budget v1 AP | Budget v2 log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spend Network | .005911 | .020505–.055242 | .004131–.004728 | .357–.361 | .003218–.003670 |
| Restaurant | .003054 | .001678–.001796 | .000763–.000879 | .837–.847 | .000640–.000719 |
| Synthetic triples | .034470 | .079927–.095187 | .022275–.030181 | .857–.862 | .011096–.017636 |
| Synthetic pairs 513073 | .019170 | .053137–.061307 | .011071–.013769 | .884–.906 | .003519–.004660 |

**Do not rank the unstable estimates.** Four dispersed chains each
discard 64 sweeps and retain 64. Monitor classical split R-hat for
entity count, largest block and log target. Require all three to be
defined and ≤1.05 and maximum queried-pair range across chains ≤.10.
Zero within-chain variance is indeterminate. These are exploratory
screens, without an effective sample size or a proof of convergence.
The maximum is sensitive to query count and Monte Carlo noise. Rejection
can indicate inadequate precision even after reaching stationarity.

* The raw composite sum failed the screen on all 20 full rosters.
  Spend Network produced chain differences near one and clusters up to
  22 in the DP sample. Correlated observations can double count support.
* The first endpoint budget passed on 25/25 including fresh synthetic
  seed 812039. On that replication it retrieved 177/180 direct links and
  achieved .010911–.013615 log loss. Symmetric Binder proposed only
  singletons there. A technically stable result can still underlink.
* The second endpoint budget passed on 0/25 short runs. Its separate
  synthetic replication 930173 retrieved 177/180 and gave .003913–.005154
  log loss before withholding every decision. The two new synthetic panels
  are different replications. Only the four common panels support paired
  comparisons. The changes were motivated by earlier failures. Reusing the
  historical panels makes this exploratory, even with entity-disjoint fits.

Each probability record contains Brier, log loss, AP, calibration bins,
pairwise risk and coverage, and 500 paired entity bootstrap replicates.
Within an entity use its multiplicity once, across entities use the
product of multiplicities. Report the valid count and percentile 95%
intervals in order of Brier, log loss, their two differences from the
baseline, and AP. These intervals condition on fixed predictions. They
exclude refitting, order and chain uncertainty. They are neither
multiple-comparison adjusted nor intervals between priors. For example
the DP first-budget result on Spend Network has Brier .000636 and a log
loss difference from baseline of about −.001780 with interval
[−.002321, −.001171].

## Decisions and revisions

The [decision evaluator](../../benchmarks/identity/population_metrics.py)
uses joint draws with their multiplicities. MAP ranks visited worlds by
their target scores with a conservative rounding tolerance. Its risk
uses empirical frequency. It has no proof of global optimality.
Binder, asymmetric Binder (false merge cost four) and VI search the
visited worlds plus singletons and two feasible greedy clique covers.
A tie, a failed diagnostic or normalized risk ≥.20 triggers abstention.
No first tie is materialized. `before_deferral` is purely diagnostic.
Aggregate reports include pair precision, recall and F1, B³, CEAF-e,
LEA, BLANC, Binder and normalized VI, link and cluster false merge and
split rates. Undefined precision is null. Pairwise risk–coverage is
distinct from partition-level deferral.

Following the [representative estimation approach](https://er-evaluation.readthedocs.io/en/latest/api/er_evaluation.estimators.pairwise_precision_estimator.html),
the separate simulated annotation exercise samples complete entities of
size s with known probability 1−.65^s. Inverse inclusion weights estimate
true, recovered and proposed edge totals. Half the sum of predicted
degrees includes edges to unsampled entities. Ratios of totals need not
be unbiased. Census scores are primary. Do not treat unknown pairs as
negatives on an incompletely annotated deployment.

First-budget DP Binder retains 5/88 true links on Spend Network and
13/43 on Restaurant, without a false link in these samples. For M-EP
the same policy proposes no links on either. Compare the
[ordered sensitivity and external references](../v2/Identity-Selection.md)
only as separate systems. The ordered full-panel log loss of .002439
and AP of .671 on Spend Network come with 68 pair ranges above .10
across the order experiment. The solver is still order-sensitive.
Exchanger, CHOMPER and SALSO keep their own likelihood, training and
search limitations. The [small group comparison](../v2/Partition-Registry.md)
remains conditional. Never mix these posteriors.

The full study recalculates at 75% of each roster, the full roster and
after removing its final row. Compare only the shared pairs. Measured
changes include retrieval, frequencies, prior and sampling variation.
For first-budget M-EP on Spend Network the prior pair rate moves from
.000916 to .000687 between 378 and 504 rows. The mean number of entities
moves from 373.64 to 499.73, then to 498.79 at 503 rows. The largest
sampled block at 504 has four rows. DP retains its prior pair rate while
the observed estimated posterior changes. Each row of evidence includes
elapsed time, work, bytes, occupancy and absolute changes. These finite
measurements do not prove an asymptotic property.

## Longer runs on Spend Network

Hold the second endpoint energy, graph, calibration, all 504 observations
and the .10 and 1.05 diagnostic thresholds fixed. Raise burn-in to 128
and saved sweeps to 1,024 per chain. Use all 4,096 draws for diagnostics
and the conditional marginal estimates. Retain every sixteenth draw in
each chain for the bounded decision search and its empirical risks. Do
not claim a MAP over all 4,096 states from that subset. Every sampled
world in each full run was distinct. MAP abstained on all five fits.

| Prior | Max pair gap | Log loss | AP | Binder true / false links before deferral | Binder after gate |
| --- | ---: | ---: | ---: | ---: | --- |
| DP | .15128 | .003154 | .534 | 27 / 9 | Abstain |
| PY | .13981 | .003276 | .531 | 24 / 4 | Abstain |
| M-EP | .09557 | .003554 | .528 | 16 / 0 | Advisory only |
| ESC geometric | .06658 | .003529 | .512 | 20 / 0 | Advisory only |
| Kolchin Poisson–geometric | .09926 | .003455 | .507 | 21 / 2 | Advisory only |

All five have split R-hat below 1.011 on the three scalar summaries.
Two still disagree on specific pairs. In particular, ranking by the
smallest log loss would select an unresolved result. The Kolchin gap
is within .001 of the threshold. Neither a favorable gap nor zero
observed false merges establishes a safe deployment. The best recovered
count among the three retained Binder actions is only 21 of 88.
Use the outputs for further study. No registered family replaces the
historical solver or the experimental ordered reference.

## Budgets and safety

The [sparse probe](evidence/scale.txt) ran chain graphs at five sizes with
one query across the endpoints, two chains, one burn-in and two saved
sweeps each. At 4,096 rows it reserved 1,446,048 bytes and 100,958,196
work units. The [test](../../qualification/scale/population_scale.rs)
replays with those exact budgets and refuses one byte or one unit less.
Measured solver time was about 379 ms in that run. This illustrates
linear vector storage for that graph and quadratic scan cost, without
a throughput guarantee or a statistical qualification at 4,096.
The 504-row all-query Spend Network comparison instead reserved
21,139,584 bytes and 342,077,440 units per short solve.

The independent mathematical review led to stricter checks for positive
probability tails, common reservation accounting and conservative MAP
ties. The security review led to explicit influence reauthorization on
replay, tenant and issuer checks before lookup and shared anchor lists.
A second review added coverage for multiple transport blocks and an
ambiguous energy setting. These were implementation reviews. They do
not represent formal GitHub approvals.

* The [runtime test](../../crates/li-runtime/tests/population.rs)
  follows anchored observations, merge and split suggestions, noise,
  duplicates, corrections, a late arrival, exact retries, denial and
  two transaction cuts at the same event time. The [storage tests](../../crates/li-storage/tests/population.rs)
  cover substitution, missing approvals, orphaned records, physical
  RocksDB reopening and refusal after approval withdrawal.
* The [Cedar fixture](../../qualification/gol/tests/support/population.rs)
  constructs a separately approved 504-row cut. It checks the complete
  manifest and evidence, blocks unauthorized extraction and transfer,
  and rejects missing read authority on recovery. The [scientific tests](../../qualification/gol/tests/exchange.rs)
  exercise real GOL read and release gates, reordering, duplication,
  substitution, revision identity and all 128 retained draws.
* [SpiceDB](../../qualification/spicedb/check.py) and
  [PostgreSQL](../../qualification/spicedb/publication.py) qualify the
  existing publication bridge. A separate [handoff test](../../qualification/spicedb/handoff.py)
  pauses physical WAL replay, proves lag, waits for recovery to the
  required log position, verifies all four tables, stops the primary,
  confirms shutdown, promotes and rechecks the disabled gate and
  preserved approvals. This tests one supervised, cooperative cluster.
  It cannot exclude split brain under a network partition, a rogue writer,
  or an old primary restarted outside the supervisor. The new Rust
  population journal has no publication port. Its owner must persist
  independent approvals outside the journal. This does not certify a
  PostgreSQL or SpiceDB production adapter for that new journal.

## Reproduction and evidence

Use the [signed BuildBuddy procedure](../v2/Identity-Qualification.md#reproduce-from-a-signed-revision).
Read-only authority fixtures come from the commits pinned in
[stage-authorities.sh](../../build/stage-authorities.sh). No embedding
service, private panel or local training is required. Build and test
only on BuildBuddy. Supply the credential through an external private
rc. Require the exact SHA, clean archive, remote Linux actions, no local
fallback and disabled test result caching for independent reproduction.

| Signed revision | What to inspect |
| --- | --- |
| [f82d8d7](https://app.buildbuddy.io/invocation/790ddba5-2e9a-4472-bc45-eaae1e75c649) | Native tests including enumeration of 900 conditional comparisons, and Python bridge |
| [55a2935](https://app.buildbuddy.io/invocation/cabbae22-d6b7-48a5-92df-7059f3f605bf) | Direct support, timing and ablations |
| [fc34eaf](https://app.buildbuddy.io/invocation/c2462fa2-2ad8-4468-bc46-82d3f5d727e0) | First full-panel comparisons |
| [acc135e](https://app.buildbuddy.io/invocation/f825ae68-0805-4b58-9a3a-d00b12d87ca6) | Sparse recovery and model validation |
| [1fffc13](https://app.buildbuddy.io/invocation/672da0b8-7f0d-48f6-8881-40a5d9fecc73) | Controlled PostgreSQL handoff and multitenant revocations |
| [1f2b57d](https://app.buildbuddy.io/invocation/855cd607-cb04-49e0-bf1c-acd43ece4853) | Runtime and physical restart after security fixes |
| [daea3e0](https://app.buildbuddy.io/invocation/0f906f3c-c03a-433c-a100-1664ca30c12e) | First bounded profile and fresh seed 812039 |
| [c52bd46](https://app.buildbuddy.io/invocation/d5a0c26b-a2db-4356-954d-47ad83305f9b) | Independent population authorization |
| [5ce662a](https://app.buildbuddy.io/invocation/79be4cf4-214d-4bf6-a4c7-77f3b6d31542) | Second bounded profile and fresh seed 930173 |
| [9e27174](https://app.buildbuddy.io/invocation/8ebdf550-4441-48a5-abfc-a52ba32bfb5b) | GOL multiblock and native compatibility |
| [bdab72c](https://app.buildbuddy.io/invocation/e0511215-866b-4d01-ad2a-46efcdee4b3d) | Full comparative study, longer chains and compatibility suite |
| [4b0b896](https://app.buildbuddy.io/invocation/32b6468d-021e-464d-b053-30504b8d20da) | Sparse resource frontier |

The report stores the JSON lines from the population, balanced, odds and
extended test logs at bdab72c, plus the direct-support records at 55a2935
and the SCALE lines at 4b0b896. Filter lines beginning with a left brace
from each benchmark log. Exclude installation output. Collect the raw
study first, then each set of five targets in lexical order. The
[aggregate check](../../qualification/population/check.py) verifies common
graph pins, complete pair counts, prior matching, budgets, diagnostic
and deferral rules, the extra synthetic replications and scale arithmetic.
Timing and peak RSS are worker-dependent. The check is separate from the
original raw-data execution. No green target is a claim of model acceptance.
