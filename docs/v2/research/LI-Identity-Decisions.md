# Identity resolution implementation decisions

This supplements [LI-R1](LI-R1.md) and [LI-R2](LI-R2.md). The decision
criterion is whether the implementation adds a capability that survives
LI's projection, dependence, revision and uncertainty contracts. Licenses
below apply to the named projects. A distribution still needs a review of
the actual transitive closure. The [comparison study](../Identity-Selection.md) also executes SALSO,
exchanger and CHOMPER in an isolated R target. Other alternatives were
reviewed from publications, documentation and source. No timings for
unexecuted third-party code are implied.

## Technology matrix

| Project and maturity evidence | Actual computation and assumptions | Runtime, scaling and license | Decision in this stack |
| --- | --- | --- | --- |
| [Splink 5.0.0](https://github.com/moj-analytical-services/splink/releases/tag/v5.0.0), released and exercised from the locked wheel | Multi-pass SQL blocking, comparison levels, match and nonmatch estimation, TF, model odds, [incremental and chunked prediction](https://github.com/moj-analytical-services/splink/blob/master/docs/blog/posts/2026-09-28-splink-5-release.md). Conditional independence across comparisons can fail. The population of TF and training has to be pinned. | Python 3.13, DuckDB, PyArrow, SQLGlot in the [isolated project](../../../providers/splink/pyproject.toml). [MIT](https://github.com/moj-analytical-services/splink/blob/master/LICENSE). With P selected pairs, d comparisons cost O(Pd) after joins. One dense block still makes P quadratic. | **Adopt** for structured retrieval and scoring. Verify counts, full support and native odds. Re-score extra candidate pairs in the same model. Keep partition selection and authority in LI. |
| [Dedupe](https://github.com/dedupeio/dedupe), [3.0.3 project metadata](https://github.com/dedupeio/dedupe/blob/main/pyproject.toml) | Active learning, supervised matching, learned indexing and [component clustering](https://github.com/dedupeio/dedupe/blob/main/dedupe/clustering.py). Requires informative labels and a labeling policy. Threshold choices can sever ambiguous chains. | Python, NumPy, scikit-learn and compiled matching dependencies. MIT at project level. Dense within-component distances can grow quadratically. Recheck [dependency licensing](https://github.com/dedupeio/dedupe/issues/885) before packaging. | **Defer** until an authorized annotation workflow and same-fold benefit justify another model. A selected clustering cannot recover the alternatives required by the journal. |
| [Python Record Linkage Toolkit](https://github.com/J535D165/recordlinkage), public package, examples and test suite | Explicit index, pair comparison, classification and evaluation stages. Useful for ablations when the matching unit and pair universe agree. | [BSD-3-Clause and Python requirements](https://github.com/J535D165/recordlinkage/blob/master/pyproject.toml) include pandas, NumPy, SciPy, scikit-learn and Jellyfish. Feature tables require space proportional to selected pairs times features. | **Keep outside the runtime.** Direct support counts and held-out labels already supply the needed ablation. A second dataframe representation would duplicate authorized data. |
| [pgmpy](https://github.com/pgmpy/pgmpy), documented exact inference and [junction-tree examples](https://pgmpy.org/examples/Junction_Tree_Inference.html) | [BeliefPropagation](https://pgmpy.org/api/generated/inference/pgmpy.inference.BeliefPropagation.html) calibrates a junction tree. It can provide exact marginals after triangulation. A partition encoding must remove label multiplicity. | [MIT](https://github.com/pgmpy/pgmpy/blob/dev/LICENSE), [Python scientific stack](https://github.com/pgmpy/pgmpy/blob/dev/pyproject.toml) including NetworkX, NumPy and SciPy. A clique of w+1 variables of size d needs up to d^(w+1) cells. | **Use as a design reference.** Retain exact forest messages and bounded enumeration. Consider elimination only with measured low induced width, memory admission and exact joint query semantics. |
| [Google graph-mining](https://github.com/google/graph-mining), research implementation of [parallel correlation clustering](https://github.com/google/graph-mining/tree/main/in_memory/clustering/correlation) accompanying VLDB 2021 | Signed graph optimization on shared memory. Minimizing disagreements gives a point objective. Parallel heuristics have no LI posterior guarantee. | C++ and Bazel, [Apache-2.0](https://github.com/google/graph-mining/blob/main/LICENSE). Parallel sparse passes address graph scale. Cost depends on edges, moves and rounds. | **Compare the objective** on 125 signed triangles. No new native dependency. A fast partition alone cannot express omitted mass, ties or an uncertain history. |
| [Probabilistic Soft Logic](https://github.com/linqs/psl), academic project with [executable examples](https://github.com/linqs/psl-examples) | Weighted relational rules and soft truth values can represent dependencies in [collective resolution](https://drum.lib.umd.edu/items/699e2e14-c5e3-48cf-aa9f-037dbef7a0e2). Optimization of grounded hinge losses does not supply normalized discrete partition masses. | Apache-2.0, JVM and rule grounding. Optional commercial solver has separate terms. The number of groundings can dominate memory for dense relational joins. | **Keep LI n-ary factors.** Encode temporal patterns and exclusions explicitly. Treat a shared relation as one variable or root and reject recursive evidence. |

## Model decisions

* Use [Fellegi–Sunter comparisons](https://doi.org/10.1080/01621459.1969.10501049)
  within one sampling design. The private adapter subtracts the pair prior
  once before a shared log pool. The ordered study uses a **single** joint
  table of comparison bins. Its output replaces the raw odds in that model.
* [Bipartite linkage](https://arxiv.org/abs/1601.06630) requires uniqueness
  within each list. Repeated observations instead motivate [multifile
  partitions](https://arxiv.org/abs/2110.03839). Use canonical labels,
  hard must-link and cannot-link constraints, and typed n-ary equality
  patterns. Exact enumeration grows with Bell numbers even without
  existing references or time variables. The beam reports an upper bound
  on missing probability and can refuse to decide.
* For complete, unconstrained panels compare a sequential variant of
  [distance-dependent partitions](https://www.jmlr.org/papers/volume12/blei11a/blei11a.pdf)
  and [antecedent marginalization](https://aclanthology.org/D17-1018/).
  A normalized categorical predecessor or innovation induces a transitive
  partition. Every predecessor remains possible. Exact pair queries cost
  O(n³) and O(n²) memory. This profile depends on the order and does not
  provide general hard constraints. It is a scientific alternative to
  splitting an authorized panel into independent cohorts.
* [Temporal linkage](https://www.vldb.org/pvldb/vol4/p956-li.pdf) motivates
  separating event order from revision order. [Incremental resolution](https://pmc.ncbi.nlm.nih.gov/articles/PMC7250616/)
  motivates tracking affected questions instead of freezing previous
  assignments. Recheck old and new dependencies before reuse. A global
  frequency change can invalidate an entire projection.
* [Multimodal product matching](https://arxiv.org/abs/2403.11593) illustrates
  a domain-specific trained model. No accuracy transfers to these panels.
  Accept pinned descriptors only within a common encoder and use retrieval
  provenance without converting cosine similarity into a probability.
* [Calibration](https://arxiv.org/abs/1706.04599) and [selective
  classification](https://proceedings.mlr.press/v97/geifman19a.html) require
  separate diagnostics. Measure Brier and log loss on all pair marginals,
  expose coverage at each decision rule, and count both false links and
  splits. Include [one-to-one alignment](https://aclanthology.org/H05-1004/)
  and [LEA](https://aclanthology.org/P16-1060/) alongside pair and B³
  scores. A single high accuracy number is uninformative on sparse links.

## Same-problem checks

The [native method tests](../../../crates/li-inference/tests/methods.rs)
ran in a [BuildBuddy debug build](https://app.buildbuddy.io/invocation/94f325f9-7cf0-4dfc-ac97-409a78ac8a1a)
at `332e72a`. These single wall-clock samples include scratch allocation.
They illustrate costs on this worker only.

* The same four-cell law factors as one table on a tree or two tables
  forming a cycle. The exact marginal was 0.88018636. Tree messages
  matched within 2e-16 after three passes (51 µs). The cycle converged in
  29 passes (114 µs) to 0.99773338, an absolute error of 0.11755. A small
  residual is insufficient to certify accuracy.
* With signed edge weights and no additional terms, the cost of
  disagreement is the sum of positive weights minus the within-block
  signed score. Exhaustively minimizing this cost over the five partitions
  for each triangle recovered a maximum-probability partition, including
  the correct number of ties. A nonconstant block prior or hard constraints
  change this objective.

| Eight ordered births with seven adjacent 1.25-nat edges | Retained | Charged units | Maximum absolute pair error | Omitted mass bound | Single solve (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 4,140 | 166,171 | 0 | 0 | 7.049 |
| Beam 4 | 4 | 528 | 0.68309 | 1 | 0.072 |
| Beam 32 | 32 | 3,965 | 0.41185 | 1 | 0.224 |
| Beam 256 | 256 | 25,590 | 0.14867 | 1 | 1.261 |
| Beam 8,192 | 4,140 | 166,171 | 0 | 0 | 6.818 |

The unconstrained eight-birth test in [finite.rs](../../../crates/li-inference/tests/finite.rs)
also returns 4,140 worlds. Dense enumeration charges 322,560 visits
and canonical prefix search charges 160,877 of its own work units.
Different accounting precludes interpreting that ratio as speedup.
