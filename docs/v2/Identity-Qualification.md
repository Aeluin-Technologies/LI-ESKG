# Identity resolution qualification

See [partition model selection](Identity-Selection.md) for the later
order, loss, calibration, external comparison and durable publication runs.

The [operating guide](Identity-Resolution.md) specifies supported actions.
The [method comparison](research/LI-Identity-Decisions.md) records the
solver and dependency choices. All studies use generated or publicly
annotated inputs. No private customer authority, embedding model, or
production graph was used.

## Reproduce from a signed revision

Use a clean checkout with access to the pinned GOL and Galadril commits,
Bazel 9.3.3 and a private Bazel rc outside the checkout holding BuildBuddy
credentials. The following runs from the LI repository with absolute paths
in GOL_REPO, GALADRIL_REPO and BB_RC. Use the same profile for a single
target. The two checkouts supply tracked test inputs only.

```sh
set -eu
rev=$(git rev-parse HEAD)
git verify-commit "$rev"
dir=$(mktemp -d)
git archive "$rev" | tar -xf - -C "$dir"
cd "$dir"
build/stage-authorities.sh "$GOL_REPO" "$GALADRIL_REPO"
bazel --bazelrc="$BB_RC" test --config=buildbuddy \
  --build_metadata=COMMIT_SHA="$rev" \
  --build_metadata=REPO_URL=https://github.com/Aeluin-Technologies/LI-ESKG \
  --build_metadata=ROLE=CI --remote_download_regex='.*test[.]log' \
  --nocache_test_results --keep_going //...
```

[The configuration](../../.bazelrc) selects Linux x86-64 remote execution
without local fallback. The [runner](../../build/qualify.sh) builds the
extension, authority fixtures and locked packages on the worker.
External network access is required for public inputs and tool packages.
Source hashes and locks check specific artifacts. The image tag, package
mirrors, CPU sharing and worker cache can change. Absolute timings are
observations, not a hermetic performance guarantee.

[BuildBuddy ran all nine targets](https://app.buildbuddy.io/invocation/7556a041-6517-4c90-ad58-ae4731e992fa)
without test-cache reuse on `e36a820f2ea40fd369f0857dd6e610d704646f0e`.
The aggregate study files below come from that run unless marked otherwise.

| Target | Actual boundary |
| --- | --- |
| `//:workspace_tests` | All-feature workspace Clippy with warnings denied, 300 Rust tests including RocksDB reopening and 28 Python tests. |
| `//:native` | No-default-feature libraries, differential solvers, property and recovery cases, Clippy. Overlaps the all-feature tests. |
| `//:splink` | 25 provider tests and five Python-to-native integration tests. Real locked Splink, multimodal union, SQLite restart, replay and delivery. |
| `//:gol` | [GOL ScientificRead and Cedar](../../qualification/gol/README.md) with a scoped LI proposal. Both tests passed. |
| `//:spicedb` | [Isolated SpiceDB 1.56.2](../../qualification/spicedb/README.md) with the pinned Galadril schema, two tenants, seven relationship revocations, 363 fully consistent checks and one replacement. |
| `//:retrieval` | Seven direct-support panels with per-panel rejection gates. |
| `//:partitions`, `//:cohorts` | Two end-to-end proposal experiments, including false splits across work boundaries. |
| `//:panels` | Disjoint calibration and complete ordered-law marginals, through the research binding. No journal effects. |

## Direct support before inference

[Revision 3](../../benchmarks/identity/retrieval_v3.md) freezes the field
schema and two gates for each panel. Require at least 95% recall and 20%
reduction among unordered pairs. Do not use transitive closure. The
[original aggregate](../../benchmarks/identity/retrieval-v3.jsonl) is from
[BuildBuddy at 86358d2](https://app.buildbuddy.io/invocation/38cfaa49-bc18-450f-bde3-becb8388094a).
It includes per-provider costs, false negatives, marginal contributions,
isolates and maximum degree. Timings below are from that same run.

| Panel | Rows | Direct true links | Recall | Reduction | Union | Degree mean / p95 | Wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic triples 71017 | 360 | 349/360 | 96.94% | 87.88% | 7,829 | 43.5 / 65 | 386 |
| SN historical test | 504 | 88/88 | 100% | 67.07% | 41,742 | 165.6 / 308 | 380 |
| Cora original | 350 | 2,252/2,252 | 100% | 37.99% | 37,870 | 216.4 / 306 | 406 |
| Synthetic pairs 91237 | 360 | 176/180 | 97.78% | 89.76% | 6,620 | 36.8 / 52 | 269 |
| Cora disjoint publications | 165 | 169/169 | 100% | 73.25% | 3,619 | 43.9 / 86 | 249 |
| Synthetic pairs 196613 | 360 | 176/180 | 97.78% | 89.73% | 6,637 | 36.9 / 53 | 279 |
| Restaurant | 504 | 43/43 | 100% | 76.01% | 30,404 | 120.7 / 208 | 427 |

On the **same SN roster** the historical groups of three admitted 33/88.
Splink alone admitted 78/88 on 1,473 pairs. Document keys alone admitted
88/88 on 41,449 pairs and context 42/88 on 981 pairs. Ten positives
relied exclusively on document keys. The gain costs additional comparisons.
Revision 1 failed the reduction target on Cora. Revision 2 missed five
SN links. Keep both historical artifacts and treat reused panels as
regressions. Only Restaurant and seed 196613 were fresh for revision 3.
No temporal generalization follows from these datasets.

## Joint hypotheses and the cost of splitting

The [sorted-six protocol](../../benchmarks/identity/partitions.md) and
[evidence-directed protocol](../../benchmarks/identity/cohorts.md) both
run the scoped bridge. They evaluate the top local partitions offline
without accepting them. Both count **all** inter-group splits. The latter
changes both grouping and comparison parameters. Effects cannot be
attributed to grouping alone.

| Same-panel experiment | Outside positives | Pair F1 | All-pair Brier | Raw log loss | Call p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| SN sorted six | 39/88 | 0.1854 | 0.000930 | ∞ | 404 |
| SN evidence groups | 19/88 | 0.5926 | 0.000386 | ∞ | 186 |
| Triples 71017 sorted six | 278/360 | 0.2070 | 0.005563 | ∞ | 393 |
| Triples 71017 evidence groups | 73/360 | 0.7455 | 0.002109 | ∞ | 178 |

A single cross-group positive makes log loss infinite under the assumed
disjoint labels. The raw [sorted](evidence/partitions.jsonl) and
[scheduled](evidence/cohorts.jsonl) results retain this failure. Their
additional 5% contamination calculation is a sensitivity analysis only.
Never treat call-level coverage as global certainty. The original signed
[seven-target run](https://app.buildbuddy.io/invocation/d0dc94c2-5dec-4b90-9a7e-6c793fc548bc)
at `e779342` is archived [separately](evidence/partitions-v1.jsonl).

## Whole-panel law

[The evaluator](../../benchmarks/identity/ordered.py) feeds the same name
retrieval profile to real Splink and re-scores **every** direct edge in a
single projection with TF. An additional bin represents missing edges.
For each scored pair bin the prior-removed log2 comparison weight at
0 and 3, the Dice similarity of token-sorted name trigrams at 0.40 and
0.75, and the number of shared context keys plus a shared nonempty code
capped at two. Use one **joint** bin. Do not add a separate vote for the
blocking rule, shared fields, or raw Splink posterior.

Fit all-pair bin counts on the development roster only. Given training
link rate r and bin counts M matches and U nonmatches, use
(M + 2r)/(U + 2(1 − r)) as a positive predecessor weight. An unobserved
bin uses r/(1 − r). This is a fixed shrinkage rule and a conditional
modeling assumption. Re-use no validation labels for fitting.

* SN uses the pre-existing hash split by entity, 267 development rows
  with 46 true links and the original 504 test rows with 88 true links.
* Restaurant excludes every entity touching the fixed 504 test rows
  before selecting its 310 development rows with 19 links. Gold is used
  for separation and evaluation only on the test side.
* The three-record generator uses development seed 21419 and test 71017.
  The two-record generator uses 129893 and a new test draw 513073.
  Entity identifiers are local to each independent draw. The other test
  rosters have been inspected in earlier experiments.

For observation j choose one earlier i with its fitted weight or a new
block with unit weight. Normalize within j. The conditional choices use
a fixed input order and induce a coherent distribution on partitions.
For i < j compute P(i ~ j) by summing P(j chooses k) P(i ~ k) over k < j
with diagonal one. For a particular partition, multiply the innovation
probability of each first occurrence and the sum of eligible same-block
parent probabilities for each later occurrence. The [small-forest
tests](../../crates/li-inference/tests/ordered.rs) check both formulas by
enumeration. The reported partition selects the most probable next block
given the preceding selections. It can differ from a global mode. An
append preserves previous marginals only when the old weights stay fixed.

| Test panel | Direct links | Marginals | Pair P / R / F1 | B³ F1 | CEAF-e F1 | LEA F1 | False merge / split |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Triples 71017 | 349/360 | 64,620 | .749 / .694 / .720 | .856 | .678 | .700 | .251 / .306 |
| SN | 88/88 | 126,756 | .873 / .625 / .728 | .975 | .964 | .926 | .127 / .375 |
| Restaurant | 43/43 | 126,756 | .923 / .837 / .878 | .990 | .982 | .960 | .077 / .163 |
| Pairs 513073 | 175/180 | 64,620 | .895 / .756 / .819 | .923 | .820 | .743 | .105 / .244 |

| Test panel | Brier | Log loss | Fit ms | Prediction ms | Of which solver ms | Process RSS high water KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triples 71017 | .001884 | .008440 | 510 | 677 | 248 | 156,488 |
| SN | .000343 | .002439 | 551 | 1,591 | 721 | 183,984 |
| Restaurant | .000115 | .000615 | 472 | 1,275 | 659 | 183,984 |
| Pairs 513073 | .000804 | .004033 | 389 | 677 | 242 | 183,984 |

[Full results](evidence/panels.jsonl) retain precision, recall and F1
triples, the greedy log mass, cluster error rates and risk curves.
False merge is the fraction of proposed links that are wrong. False
split is the fraction of true links missed. Both Brier and natural-log
loss cover every unordered pair. Prediction includes retrieval, rescoring
and inference with Python conversion. It excludes downloads, fitting
and evaluation. RSS accumulates across panels within a worker.

Each ordered risk row lists threshold, fraction of all pairs retained,
error among retained pairs, number of retained positive decisions and
their error fraction. Use the probability of the greedy partition's pair
decision. On SN the 0.80 threshold retained 30 positive decisions with
zero observed errors. At 0.95 it retained **none**, despite 99.85% overall
coverage. Null risk is undefined. These selective pair diagnostics cannot
be composed into an authorized partition. On SN the unfiltered diagnostic
still misses 33 true links and includes eight false links. On the synthetic
triples its F1 is lower than the scheduled study's despite improved
probability support. The appropriate operational default is a proposal
subject to review. These experiments do not establish an automatic merge
threshold, a production service-level objective or transportable calibration.
