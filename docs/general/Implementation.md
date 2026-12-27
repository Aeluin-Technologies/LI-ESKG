# Generative v2 as a private research profile

[Protocol amendment 1](Protocol.md) governs the [dependence law](Dependence.md), [observation channels](Channels.md), [inference design](Inference.md), [evaluation plan](Evaluation.md) and [authority boundary](Architecture.md). The signed support code is pinned at `776d0455370d1cf39c0523779c71b069f10c6747`. Review the [mathematical findings](MathImplementation.md) and [disposition](MathFollowup.md), and the [security findings](SecurityImplementation.md) and [disposition](SecurityFollowup.md). The two reviews cover private research with mandatory abstention. They confer no release authority.

## Choosing an experiment

Describe the population, the record and entity size regime, the source files, which time is measured, support coverage, missingness assumptions and validation units. Freeze the authorized roster, field dictionaries, candidate index settings, source quality information, interaction grid and permitted losses before evaluating test labels. If these cannot be justified, retain an unresolved question. There is no data-driven switch on evaluation scores or averaging across incompatible laws.

| Observational design | Admissible comparison | Refusal or limitation |
| --- | --- | --- |
| Many small entities | Explicit `standard_entity_resolution` with M-EP, geometric ESC or Poisson/geometric Kolchin | No default family. Recompute the fixed-roster posterior on roster changes. |
| Large clusters plausible | `general_clustering` with EP at zero or positive discount | Projectivity of a prior does not make an old posterior current after new evidence. |
| Fixed cross-file descriptors | Conditional typed source effects and an explicitly chosen prior | No automatic one-to-one linkage. Dedicated multifile prior remains unavailable. |
| Repeated observations | Prespecified finite trajectories, distinct source regimes and valid times | A trajectory support does not estimate an unrestricted temporal process. The dedicated longitudinal partition profile remains reserved. |
| Historical evidence | Existing ordered, categorical-redraw/v1, roster LLR and capped energy routes | Order, pair dependence, normalization and temperature remain part of those separate targets. |

Keep alternatives as distinct runs. The shared [registry](../../crates/li-core/src/partition.rs) binds the complete selection to the experiment. No change was made to the Splink provider, v1 output, GOL schemas or Amarth consumer.

## Set-valued and time-varying truth

Use the [worked example](SetTruthUsage.md) to choose between simultaneous
membership, competing hypotheses, changing truth and inconsistent reports.
The host can replay a private partition and authorize a separate trajectory
query on its original evidence. The likelihood remains conditional on a
finite vocabulary, an explicit history support and a defensible source
model. No new public identity contract is introduced.

| Question | Experiment | Current finding |
|---|---|---|
| Can an observation support two simultaneous values? | [T1 exact oracle](SetTruthResults.md#exact-behavior) | Yes on controlled support. A high marginal can coexist with a tie. |
| Can a later correction change our view of the past? | [Bitemporal journal and occurrence times](SetTruthUsage.md#follow-one-revision-in-rust) | Replaying the original input reproduces the earlier answer. A new cut can change both attributes and links. |
| Does the inference method matter? | [T2 matched approximation](SetTruthResults.md#matched-posterior-at-eight-observations) | Six MCMC kernels retain diagnostic vetoes. VI uses enumeration. SMC has finite order sensitivity. |
| Can source quality be learned? | [T3 direct audits](SetTruthAuditResults.md) | Twelve rates pass marginal coverage under the simulation prior. Final reports alone cannot separate the stages. |
| Can the same law handle short and long histories? | [T4 all-pair study](SetTruthPopulationResults.md) | The four-state M-EP design imposes a low link ceiling. Switching to DP produces many false links. Neither qualifies. |
| Can a global redraw improve agreement? | [T5 trajectory sweeps](SetTruthReseatingResults.md) | The DP chains agree more closely. False joins and undefined tail diagnostics still rule out promotion. |

The evidence layers are separate. [K5](TransferResults.md) uses real
records with verified training and a different observation law.
T1–T5 are synthetic studies. Their controlled results cannot supply a
missing real-world calibration or transfer guarantee.

## Data path

1. The host supplies a preauthorized [projection](../../crates/li-core/src/dependence.rs). Each trajectory has versioned field values. An event chooses the latest valid version. A separate stale regime may measure its predecessor. A change of source parameters uses a different declared source regime. No information after the event time repairs a past report.
2. The [measurement compiler](../../crates/li-core/src/channels.rs) computes a proper discrete mass for the observed values and masks conditional on the trajectory and one common parameter scenario. A single quality draw and vintage draw per observation sit outside the product of field probabilities. The good regime has probability \((1-b_s)(1-d_j)\). The poor regime changes each source-specific field error rate from \(e\) to \((1+e)/2\). Fixed document quality changes row error rates. Shared uncertain document effects require joint scenarios. Ignorable absence, observed-prefix MAR and current-state MNAR have separate rules. MNAR parameters require sensitivity analysis.
3. [Typed emission laws](../../crates/li-core/src/channels/emission.rs) support categorical redraws, Unicode strings with literal aliases, token order, deletion, truncation and a bounded background, and rounded integer or clock bins with folded geometric tails. An abbreviation or transliteration needs an explicit alias. Geographic grids, finite sets, fixed relation classes and calibrated confusion matrices are prototypes. A relation uses an external anchor, without recursive resolution. No string hash or raw embedding similarity defines a probability.
4. [Training](../../crates/li-core/src/dependence/fit.rs) uses verified entity groups with optional external likelihoods over states. Prespecified interactions tilt base masses on at most 64 trajectories. Linearly dependent features are rejected. The posterior on at most four common scenarios propagates grid uncertainty into all blocks jointly. Gaussian shrinkage is applied before normalizing the grid. It cannot represent uncertainty outside the chosen support. Unlabelled rosters may be inferred under a declared law. They do not become verified training groups. Document-specific effects cannot be transferred as fitted source parameters. Partial pooling in the audited source experiment uses a shared Beta mean and concentration. Unknown hyperparameters, edits and the support itself are not automatically learned.
5. [Inference](../../crates/li-inference/src/population/general.rs) accepts sorted upper-triangle queries and fixed guides. Guides do not exclude partitions. Use exact enumeration up to eight observations. The matched samplers use auxiliary, partial, collapsed, uniform split or guided split updates. Indexed collapse uses a tree of sufficient statistics, including disjoint sibling sums for complementary mass. The retained target is scored in canonical order. Compensated withdrawal protects a surviving slot and empty slots are reset. The centered log contrast limit is 8,192 through eight rows and 131,072 above eight for scenario scoring and fitting. A refusal leaves the question unresolved. The limits are implementation guards, without a universal rounding theorem.
6. [Decision comparison](../../crates/li-inference/src/population/general/decision.rs) consumes the retained joint law. A unique MAP over visited worlds, expected symmetric or asymmetric Binder loss, weighted correlation clustering and VI are advisory. Weighted correlation clustering uses the asymmetric Binder objective. Sampled loss search has restricted support. Ties withhold the labels. Unit-cost realized Binder loss is the fraction of incorrectly classified pairs. The whole-action synthetic curve selects unique proposals with posterior Binder risk below each reported cutoff, divides coverage by all 100 replicates including ties, and reports conditional observed loss and the fraction with at least one false merge. It is descriptive. Actual accepted coverage is zero.

### Host custody

Use an exclusive implementation of [Authority](../../crates/li-runtime/src/research.rs) and a private Book. The host must authorize the entire extraction, including negative reads and every training dependency, and keep the lease through use of the result. The host retains independently authenticated records and latest head. On reopening, verify all records and the head together. A lost prefix, changed input, changed selection or budget, uncertain write, permission withdrawal or disagreement with the independent approval withholds the result. Change the operation and link the predecessor for a new scientific revision. Event validity is half-open and transaction order strictly increases. The [bounded two-pass commitment](../../crates/li-storage/src/ledger/research.rs) includes domain and length. It supplies neither an issuer signature nor a durable store.

The Book is an in-memory prototype. Existing durable v1 pathways retain their own contracts. Durable custody and recovery of the new full records, fencing across hosts, external sink atomicity and real deployment authority remain unproven. No Python result can be submitted as a trusted receipt. The unprivileged JSON bindings `general_fit`, `general_infer` and `general_decide` are research tools only. An input may provide either a typed projection or raw scenario tables to inference. Raw tables always have unverified origin. See [the executable request example](../../benchmarks/identity/general/methods.py) and [the typed experimental projection](../../benchmarks/identity/general/projection.py).

The [supplementary experiments](Supplements.md) add a confidential research interface for conditional traces and literal-prefix models. They leave the receipts and default profile unchanged.

[G1](GroupResults.md) adds two private, explicit study schedules, `GG`
and `FG`, to `general_study_v1`. Both require the collapsed literal urn
and M-EP(1,0). Omitting the schedule preserves L1. Each scheduled result
includes group counts and the number of excessive full-frame gaps.
[H1 and H2](RecoveryResults.md) study separate synthetic parameter recovery
from verified groups without supplying latent truths to the estimator.
[O1](OrbitResults.md) bounds attainable losses for the exact L1 target
by grouping indistinguishable pairs on the six original frames.
[F1](ForestResults.md) evaluates a separate normalized copying experiment
with exact co-reference marginals over a finite set of orders. This
bounded Python comparator has no publication or persistence interface.
[F2](TokenResults.md) tests three [normalized text laws](TokenProtocol.md)
on the same finite order design. Only preauthorized research workers may
use `general_token_v1`. Its directional ratios are confidential alternatives
for a single parent. Keep the ratios, fitted counts and input projections
outside receipts. All six panels retain abstention.
[F3](FittedCopyResults.md) uses the private `general_token_strength_v1`
binding for four separately normalized joint distortions. It integrates
parameter and order uncertainty on disjoint dictionary, labelled and
prediction rosters. All nine calibration slopes fail the joint update.
Keep all [F3 inputs and predictions](FittedCopyProtocol.md) confidential.
[F4](ConditionalResults.md) separates conditional partition learning from
unlabelled parameter updates. The private `general_token_partition_v1`
binding integrates complete partition events over the fixed order design.
All four updates fail the slope gate on all twelve panels. Keep labels,
order inputs and cell results within the [authorized worker](ConditionalProtocol.md).
[U1](LearningResults.md) learns a shared finite parameter from independent
small training populations with uncertain membership. Reviews are optional
measurements with known error rates. The private `general_learn_v1` binding
reports evidence and a separate prediction, without changing verified-group
training or conferring identity authority.
[X1](SubsetResults.md) supplies an exact private posterior and risk
reference for complete populations of two through twelve observations
via `general_subset_v1`. [X2](SampleRiskResults.md) compares restricted
and global empirical decisions on identical draws via
`general_sample_risk_v1`. Keep these exploratory optima confidential.
Neither interface confers permission to link, persist or publish.
[X3](PairConditionResults.md) estimates private co-reference and
separation probabilities by integrating two assignments at a time.
Use `general_pair_condition_v1` only with the host-pinned full roster,
explicit selection and authenticated draws. The original diagnostics
and mandatory abstention remain in force.
[I1](IndependentResults.md) adds a private direct simulation control via
`general_independent_v1` under explicit zero-discount DP and M-EP.
Use only the authorized complete projection, frozen seed, limits and
locked NumPy environment. Keep all generated partitions, conditional
statistics and attempt counts confidential. The controls retain abstention.
[I2](CollisionResults.md) uses the same law to bound exact marginal
losses on six original frames. Even an optimistic Brier floor exceeds
the 5% allowance on four of them. The diagnostic has no selection,
calibration or action route.
[K1](KeyResults.md) tests a separate normalized literal model with
a fixed or integrated shared retention rate. The private
`general_key_v1` bridge accepts a bounded key dictionary and compact
rosters. The host owns the fitted background and restores full report
masses. No fit establishes both loss margins against Splink, and
abstention remains mandatory.
[K2](NestedResults.md) permits a source-specific joint retention rate
and partial retention of one field in the private `general_nested_v1`
study. This breaks a K1 loss bound on DBLP–ACM, but neither a preserved
field nor a source ordering transfers reliably across these panels.
All 96 alternatives retain abstention. The [earlier study notes and
verification records](QualificationHistory.md) preserve the detailed
review history through f341cb8.
[K3](SourceResolutionResults.md) distinguishes the source rates that
can be identified from verified groups and from unlabelled observations.
The private `general_nested_v2` path preserves the four-cell K2 law.
It exposes design classes for prior sensitivity analysis. All 40
recovery strata exceed the coverage ceiling. With feedback from
unlabelled reports removed, none of 24 fits clears both loss margins
and calibration. Abstention remains mandatory.
[K4](ContinuousResults.md) evaluates a matched continuous alternative
against the K3 grid in a synthetic Python reference. All seven continuous
fits meet the recovery screen at 512 verified pairs per source. None
does at 16 or 128. At 512 the better predictive law depends on whether
the true rates are on the grid. The production paths are unchanged.
[K5](TransferResults.md) extends the continuous fit to verified groups
and evaluates both collective and pair-only predictions. None of the
30 primary fits clears both paired 2% allowances against Splink.
The [same-worker control](HistoryControl.md) documents a GitHub performance
alert. All studies withhold publication.

## Reproduction on BuildBuddy

Use a complete LI checkout with the pinned GOL and Galadril objects available read-only. Point `BB_RC` to an external private Bazel configuration containing the BuildBuddy remote header. Never put the header in the repository or command line. Work from a clean Git archive. The authority staging script reads GOL `e27d955f0ba812b97ff6047ca79a2f8abc5fe3ac` and the SpiceDB schema from Galadril `a2be7bb046064c86040136b83f96c89c55a11af2`.

```bash
set -euo pipefail
revision=776d0455370d1cf39c0523779c71b069f10c6747
git verify-commit "$revision"
work=$(mktemp -d)
git archive "$revision" | tar -xf - -C "$work"
cd "$work"
build/stage-authorities.sh "$GOL_REPO" "$GALADRIL_REPO"
bazel --bazelrc="$BB_RC" test --config=buildbuddy \
  --build_metadata=COMMIT_SHA="$revision" \
  --build_metadata=REPO_URL=https://github.com/Aeluin-Technologies/LI-ESKG \
  --build_metadata=ROLE=CI --remote_download_regex='.*test[.]log' \
  --keep_going --nocache_test_results --jobs=20 //... //:magellan_catalogue
```

The general worker uses Rust 1.98.1, CPython 3.13.18, checksum-verified uv 0.13.10 and locked packages. [Bazel targets](../../BUILD.bazel) pin Linux amd64 image manifests for Rust, R and Python. Image pins do not attest the remote service, external package repositories or ongoing data availability. Record the invocation, exact commit and tree, target results and aggregate outputs. Test-result reuse is disabled. Bazel may reuse build inputs.

For the scale and large bibliographic targets, [BuildBuddy resource properties](https://www.buildbuddy.io/docs/rbe-platforms/) are scheduling hints. Firecracker with CPU hint 5 and memory hint 31,250 MiB produced a guest with eight CPUs online, eight in affinity and 34,359,738,368 bytes of physical RAM. Recheck each execution. The worker verifies the Linux x86 RAM map, including the low reserved gap and excluding the PCI hole. Unknown cgroup files are recorded explicitly. Guest capacity does not establish host isolation or an unlimited CPU quota. An unrecognized map cannot qualify. Wall time starts before data preparation. Process accounting includes native and Python copies. Build, tool installation and queue time are in the separate remote test duration.

### Reading evidence

Keep the aggregation and original experiment revisions distinct. The [source inventory](../consolidation/README.md) records the superseded stack. The [qualification report](Results.md) links the measurements. The `general_evidence` target on the documentation revision checks hashes, populations, losses, repeated audits, abstention and the stated failures. It does not rerun or certify the original experiments.
