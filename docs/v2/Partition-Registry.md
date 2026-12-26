# Partition profiles and inference

## Selecting a model

Use **standard_entity_resolution** for deduplication where a typical
entity contributes a small number of records. This is the default profile
for a new statistical specification. Its default family is empty. The
host must choose and authorize an explicit version and parameters before
extraction. A profile alone cannot open a projection, form a proposal or
materialize an identity. An unknown observation process calls for a
host decision or abstention. Never select a family by inspecting the
outcome of a run.

| Profile | Available route |
| --- | --- |
| standard_entity_resolution | Experimental M-EP, geometric ESC or Poisson–geometric Kolchin |
| general_clustering | Experimental Ewens–Pitman, including Dirichlet at zero discount |
| custom_partition_model | Explicit registered family, subject to its input contract |
| multi_file_linkage | Reserved. Refuses until a source-aware model is registered. |
| longitudinal_identity | Reserved. Refuses until an event-time state transition is registered. |

The old unprofiled API remains the v1 block law. It is a compatibility
route, never a fallback for an unresolved or invalid profile. Existing
reviewed operations retain their original semantics. The profile does
not choose an evidence pool. The legacy and fixed-roster energy divisors
remain independently versioned in the [projection contract](../../providers/splink/PROFILES.md).

### Python

The native catalog exposes valid parameter names, properties, supported
profiles and the execution route. Numerical hyperparameters use integer
millionths for exact equality on replay. A positive concentration, rate
or lambda must fit u32. Discounts are in [0, 1) and geometric success is
in (0, 1). The following values illustrate construction only.

```python
import json
from dataclasses import replace
import licorne
from li_splink.bridge import PartitionSpec, resolve, resume

catalog = json.loads(licorne.partition_registry())
assert catalog["default_family"] is None
spec = PartitionSpec("mep-v1", lambda_ppm=500_000, discount_ppm=250_000)
request = replace(plan, partition=spec, block_weight=0.0, accepted=None)
# The host must authorize the new request and its exact projection first.
proposal = resolve(db, authority, request, extract)
recovered = resume(reopened_db, authority, request)
```

For another model submit a new operation with the previous operation as
predecessor. Never transfer the earlier review to the new law. The journal
retains both revisions. The same operation cannot change model, parameters
or projection under resume. The native experiment interface
`licorne.partition_review` accepts a JSON request with selection
(`spec.wire()`), n, pairs (upper-triangle triples with prior-removed log
energies), defer in [0,1] and integer merge_cost ≥ 1. Its return includes
all worlds, marginal links and five advisory decisions. Indices refer to
the returned worlds. A null recommendation means abstain. This read-only
helper takes authorized inputs and has no access to the private journal.

## Boundaries and extension

1. [Domain declarations](../../crates/li-core/src/partition.rs) define the
   typed profile, versioned parameter variants, sizes and evolution.
   Derive properties from the family. Callers cannot override them.
2. Providers nominate candidates. The [runtime](../../crates/li-runtime/src/identity.rs)
   authenticates the same projection, collects the same union and converts
   the same Splink scores to energies exactly once. The prior has no access
   to raw records, selection rules or provider callbacks.
3. [PartitionPrior and InferenceBackend](../../crates/li-inference/src/registry.rs)
   separate statistical weight and computation. Registered laws use the
   existing canonical constrained search with exact or beam budgets.
   The compact ordered backend returns exact conditional marginals without
   enumerating worlds. It also exposes log mass for any canonical world.
   Its input already includes the observations. The exhaustive adapter
   rejects additional soft evidence on that route. It can condition on
   hard constraints. Arrival order, event time and arbitrary row order
   are distinct. The compact API accepts a deliberately frozen order and
   performs no timestamp inference.
4. [Review](../../crates/li-inference/src/partitions/review.rs) receives
   the normalized joint law. It can compare MAP, Binder, VI, posterior
   correlation clustering and asymmetric Binder on two to six records.
   For false-merge cost c and false-split cost one the normalized edge
   risks are 1−p for joining and p/c for separating. Choose a feasible
   partition only when the minimum is unique and below the abstention
   cost. A recommendation has no publication authority. The explicit
   review, transfer, publication and fencing rules still apply.
5. [Storage](../../crates/li-storage/src/ledger/proposals/model.rs)
   validates one scoped `li/partition-model/v1` dependency on each
   registered proposal. Its canonical revision records profile, family
   version, integer parameters, n and evolution. The existing assumptions
   also identify search and budget. Reject conflicting, duplicate,
   malformed or mismatched pins. Original closed-birth proposals keep their
   round-trip block coefficient and v1 shape. Read the effective model
   through `Proposal::partition_model`. An unrelated historical record
   without a model stays unclassified. The GOL fixture authorizes a
   separate registered view. The two old Amarth input digests stay fixed.
   Neither the GOL ontology nor the consumer has a new return channel.

To extend the registry add a versioned parameter variant, its profile
admission, properties, discovery entry and a checked log-weight adapter.
The prior interface is sealed to protect the numeric and beam bounds.
Prove a ceiling for every prefix increment and verify small exact laws,
permutations, update semantics and serialization before exposing a route.
A new backend declares its evidence and result types. Never pass a
marginal-only result as an exhaustive list of worlds.

## Laws and updates

For feasible worlds the log weight is the sum of the shared evidence
energy and one partition log weight. Normalize across those worlds only.
The evidence is a composite score with shared dependencies. This does
not supply comparable marginal likelihoods for Bayesian model averaging.
Keep competing experiments separate.

| Family | Statistical contract | Change of roster |
| --- | --- | --- |
| ep-v1 | Exchangeable. At depth i, a new block gets θ + kd, an existing block of size s gets s−d. Divide by θ+i. Large clusters are possible. | projective_append. Only the prior suffix may be reused with unchanged parameters and an authenticated prefix. |
| mep-v1 | Exchangeable for a fixed roster. Use θ = λn throughout the traversal. | non_projective_roster_update. Rebuild the whole affected law when n changes. |
| esc-geometric-v1 | Exchangeable geometric renewal sizes. Conditional weight k! times the product of s! g(s) over blocks. | non_projective_roster_update. Recompute on resize. |
| kolchin-geometric-v1 | Exchangeable Poisson count with mean ρn. Conditional weight (ρn)^k times the product of s! g(s). | non_projective_roster_update. Recompute on resize. |
| block-v1 | Historical exchangeable weight exp(bk), fixed population. | fixed_population. A new roster requires a new solve. |
| ordered-v1 | Conditional predecessor choices, sensitive to row order. | order_sensitive. Only a strictly extended, unchanged normalized prefix preserves earlier marginals. |

Here k counts blocks and g(s) = p(1−p)^(s−1) for positive sizes.
The count and size formulas condition on total size n. Constants
independent of the partition can be omitted within one run. The two
geometric variants cover specific members of the ESC and Kolchin classes.
See [Beraha and Favaro](https://arxiv.org/abs/2507.18101),
[ESC renewal sampling](https://arxiv.org/abs/2209.02844) and
[Kolchin microclustering](https://proceedings.neurips.cc/paper_files/paper/2016/file/670e8a43b246801ca1eaca97b3e19189-Paper.pdf).

Projectivity of a prior does not imply projectivity of a posterior.
Check `Registered::append_log_ratio` for prior-only extension and
`Law::preserves_prefix` for fixed ordered weights. Recheck identities,
authority and dependencies before any reuse. The journal route recomputes
the affected question, including term frequencies, without assuming
that eligibility of the prior makes an old posterior valid.

## Matched evaluation

Run `//:compare_priors` with the [BuildBuddy procedure](Identity-Qualification.md#reproduce-from-a-signed-revision).
The [evaluator](../../benchmarks/identity/compare_priors.py) keeps the
historical entity-disjoint development and evaluation folds for SN and
Restaurant. Within each fold, sort by normalized name and original index.
Estimate the within-six link rate on complete development groups only.
At six rows match the prior pair rate to that value for each family.
Use discount 0 for DP and .5 for PY and M-EP. Match geometric success
by bisection and fix Kolchin's Poisson rate per record at one. Then
freeze every parameter and repeat at three rows.

For each group extract and score once using Splink with the v2 divisor,
the same document and context candidates and the previously fitted
slope 6. Drop the historical block reward because it would constitute
a second prior. All five configurations see the same weighted edges
and 100,000 work units per exact solve. Require equal work and verify
every native world and marginal against independent factorial formulas
to absolute tolerance 1e−12. Also check the risk, all minimizing actions
and abstention against the independent loss matrices. Use deferral cost
.20 and false-merge multiplier four throughout. Report both forced links
before deferral and retained calls after it. No identity is written.

Pair scores here are conditional on surviving the split. Report positives
outside the cohort separately. Never compare a conditional loss to one
over the full panel, or attribute changes across group sizes entirely
to the prior. Bootstrap 500 times by entity with the same multiplicities
for all models. Use the multiplicity once within an entity and the product
across entities. Percentile intervals describe the sampled panels with
fixed predictions and training. They exclude refitting and order uncertainty.
The [earlier external comparison](Identity-Selection.md#external-references)
retains exchanger, CHOMPER and SALSO as whole-system references.

### Observed conditional results

The [signed comparison run](https://app.buildbuddy.io/invocation/d5f23b25-0cc9-412a-b44c-e03a5400ced0)
at `521d3e3` produced [four aggregate records](evidence/priors.jsonl).
Each evaluation panel has 504 observations. Groups of six leave 1,260
pairs to score. Groups of three leave 504. The link column shows true
links inside groups over all true links. Lower conditional log loss is
better within one row.

| Panel | Group size | Links | DP | PY | M-EP | ESC | Kolchin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spend Network | 6 | 49/88 | 0.117613 | 0.116452 | 0.116452 | 0.118088 | 0.118889 |
| Spend Network | 3 | 33/88 | 0.185763 | 0.187286 | 0.195091 | 0.195582 | 0.196507 |
| Restaurant | 6 | 32/43 | 0.109742 | 0.109979 | 0.109979 | 0.109767 | 0.109638 |
| Restaurant | 3 | 26/43 | 0.257915 | 0.260690 | 0.251230 | 0.248530 | 0.245417 |

At six rows PY and M-EP use exactly the same concentration and discount.
Their equality tests the implementation. At three rows the M-EP
concentration halves while PY stays fixed. The paired 95% interval for
M-EP minus DP at six rows spans zero on Spend Network
[−0.003595, 0.000946] and lies slightly above zero on Restaurant
[0.0000085, 0.0005083]. These exploratory intervals have no multiplicity
correction. Neither panel establishes a generally preferable family.

The decision policy matters even with identical predictions. On Spend
Network at three rows, M-EP with symmetric Binder retained 13 true
links and two false ones. Asymmetric Binder retained 14 true links
and no false links. On Restaurant the same asymmetric rule retained
zero true links and three false links. At six rows on Spend Network,
six true links were common to the M-EP Binder minimizers before deferral
and none survived deferral. A retained partition may contain only
singletons. Count accepted links separately from accepted partitions.
