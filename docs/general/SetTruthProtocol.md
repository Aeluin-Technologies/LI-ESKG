# Set-valued truth and reporting, version 1

## Scope and scientific lineage

Kim, Kaplan and Koslovsky, [A Comprehensive Bayesian Approach to Entity
Resolution for Data with Multiple Truths](https://arxiv.org/abs/2608.20601),
2026 preprint, sections 2 and 2.1, describe a hit component that can
vary locally within an exponential family and a distinct distortion
mechanism. The relevant family here is Bernoulli on membership
indicators. An exponential waiting time would be inappropriate for a
finite set. This extension has explicit simultaneous truth sets,
rather than inferring membership in those sets by proximity to a
single scalar. It does not claim to reproduce CHOMPER.

Reuse the existing finite trajectory law, registered partition priors,
normalized block integrals, solver and private research journal. Leave
the current eight channel families, v1, F1–F4, K1–K5, providers, consumer
contracts and publication policy unchanged. No promotion or automatic
identity. A deployment still needs independent authority and custody.

## Support and time

A typed set_trajectory_v1 projection describes at most 4096 rows,
16 fields, 16 sources, 64 trajectories and four joint parameter
scenarios. Use a predeclared vocabulary of 1–64 options per field.
Each trajectory carries an ordered sequence of at most 64 versions.
Each version has one nonempty sorted set of distinct in-domain options
per field. Singleton support recovers a single-truth model. An
alternative is a distinct possible trajectory. Its values are never
unioned with those of another alternative. Each new block independently
draws a trajectory given the common scenario. Equal trajectories do
not force identity. A merge of companies or component replacement
can change valid relationships. This law never infers legal succession
from a change of value.

For each observation require valid_at ≤ observed_at ≤ recorded_at
≤ known_at. Version intervals start inclusively, end before the next
start and cover every queried time. A source's instrument epoch depends
on observed_at. Select the entity version by valid_at. A changed
recording is a new transaction in the existing Book. The authorized
snapshot contains just the effective version of each report at that
cut. A retrospective correction replaces its earlier counterpart in
the new input without counting it twice or mutating the old revision.
Do not infer a process transition from an edit. Enforce strictly
increasing snapshot cuts along this new private lineage and bind the
model version and complete inputs to independent approval on retry.

## Probability law

Give each trajectory a positive base mass. Multiply by exp of a sum
of declared unary and pairwise log potentials on membership indicators
at declared valid instants. Normalize once over supplied trajectories.
Use distinct fields in a pair and bound the sparse feature list. This
is a finite support prior over plausible histories, conditional on that
support. No full Cartesian probability table, automatic support
discovery, or causal interpretation. Represent city/address/postcode,
author/affiliation/publication, brand/model/manufacturer and
identifier/role/relation as local edges in such a graph.

A shared global scenario draws the source profiles jointly. A source
epoch draws one clean or degraded state per row with declared shock
probability. Conditional on it, fields are independent. Each field
is either unmeasured with probability m or a checked set (including
the empty set). MCAR uses constant m, MAR conditions on a supplied
observed context bit, MNAR on the hidden set having size above one.
For each vocabulary option independently given a checked field,

    P(reported | true)  = sensitivity × (1 − omission)
    P(reported | false) = (1 − specificity) + specificity × introduction.

These are sequential stages. A detected member can be omitted. An
initially correctly rejected nonmember can be introduced afterwards.
All four inputs are stage probabilities. Effective rates differ from
stage rates. Multiply the positive Bernoulli probabilities, using the
direct opposing tails, then integrate the row state once over the
product of fields. This is a normalized mixture of exponential-family
products. A reported contradiction supplies evidence under all
compatible alternatives including measurement error. Keep strict
interior emission probabilities to satisfy the existing finite solver.

Never learn four separate rates from the two effective rates alone.
Provide a separate calibration path for audited stage successes
and trials, sharing a random hyperstate across expressly comparable
source/field/epoch strata. Conditional rates have beta priors with
declared means and concentrations. Weight the common hyperstate by
the product of beta-binomial marginal likelihoods and report posterior
means and uncertainty with explicit no-data and unidentifiable
statuses. Such audits require direct intermediate verification and a
valid sampling design. No silent plug-in from unverified links. A
separate finite scenario analysis propagates coherent joint profiles
to the partition law. Do not equate this discrete scenario analysis
with exact integration over a continuous hyperposterior.

## Inference, interpretation and comparison

Reuse Law and general::infer. Select exhaustive enumeration for at most
eight rows, a partially collapsed chain with a proper coarsening or
an existing collapsed/split kernel on standard populations, and the
indexed collapsed kernel for eligible large populations. Verify
support and charge the existing budgets. No automatic fallback or
method selection on outcomes. Expose which procedure ran and always
retain the experiment veto. For an anchor row recover the distribution
of the block trajectory by marginalizing its conditional probability
over scenarios and partitions. Include set-valued, change and
observation-disagreement probabilities. These are separate events.
When alternative explanations induce the same observational law, keep
both and abstain. A high conditional probability cannot authorize a fact.

Compare against the existing Gibbs, anchored split-merge and partially
collapsed chains on identical requests. For small finite cases include
a structured variational control q(scenario)q(partition) with exact
within-block sums and a sequential importance/resampling control for
M-EP(1,0) with fixed final θ=n. Keep both in the scientific reference
using existing numerical libraries. Contrast exact event probabilities,
errors and work. No inference of large-scale performance from these
controls. Retain all v3 scale and numerical requirements.

## Predeclared checks

Test singleton, simultaneous, changing, independent and correlated
distortions, unequal sources, MCAR/MAR/MNAR, contradictory and absent
values, a long history of hundreds of observations, and mixed cases.
Partition generated reference data by entire entity, source and period.
Keep latent memberships and truth out of fitting. Check normalization
and direct exhaustive posteriors through eight rows to absolute error
below 1e-10. Include temporal correction and denial paths. Keep the
existing retrieval and real populations. Report the scope of any
scale checks separately. Four chains for 504 and 864 observations.
4096 rows within 16 GiB. Keep the original 66879-row retrieval run
under one hour and 32 GiB. Only a separate, prequalified model could
be promoted, with R-hat below 1.01, both ESS at least 400, ECE at most
0.03, slope 0.90–1.10, 90–98% coverage for 95% intervals, median
standardized bias below 0.15 and all previous comparator and risk
gates intact. Indeterminate evidence vetoes promotion.

## Frozen clarifications after independent review

Adopt the [mathematical](MathSetTruth.md) and [boundary](SecuritySetTruth.md)
reviews. Reject duplicate trajectories. Every feature uses one or two
membership indicators at an explicit time. Cap features at 256 per
regime and epochs at 64 per source. Reserve at most 64 million option
evaluations per clean/degraded branch across all dimensions. Poll for
cancellation. Enforce all wire and solver bounds as well. Conditional
MCAR is local to the specified instrument and regime. MAR requires an
exogenous observed context. Each audit cohort must be disjoint from
prediction, measured at a verified shock, and have genuinely known
truth. Use true members, detected true members, nonmembers and
correctly rejected nonmembers as the respective denominators for
sensitivity, omission, specificity and introduction. Unobserved
intermediate stages identify at most effective rates. Report no data
when there are no direct trials. Use one shared hyperstate for a
comparable group with up to 256 strata, integer beta shapes and
bounded counts. Include within-state and between-state uncertainty.

Separate Book transaction ordinals from snapshot cuts. Bind the model
version and cut into new seals and preserve legacy commitments. Check
strictly increasing cuts on append and reopen, reject mixed lineages
in either direction and verify historical retries against their own
operation. The host must authenticate every ordered effective report
and negative read at the requested cut, keep references immutable,
change a corrected occurrence revision and guarantee completeness.
Recheck custody, revocation and authorization through protected use.
The research view has no durable or distributed write guarantee.

Query a single predeclared anchor, field and previous valid instant
per private analysis. Return trajectory probabilities, multi-member
mass at the observation's valid instant, change from the previous
instant and disagreement with the checked report. Missing gives no
disagreement event. For exact runs condition the scenario on every
block given the partition, then condition the trajectory on that
scenario and the anchor block. Average once using partition mass.
For samples use paired scenario and partition draws. Compute this
separate private diagnostic only under its own authorization, never
accept caller-supplied posterior weights or claim a Book receipt for
it. Cap the diagnostic effort and check both tails before reporting.

Use four histories, two scenarios, two fields and eight reports for
the mixed control with seed 20270111. Fit no inputs on those reports.
Run four 512+1024 chains per sampled method. Run at most 128 VI
iterations and four SMC repetitions with 1024 particles each. Report
marginal errors relative to enumeration and method diagnostics. The
scale experiments use four chains with the same warmup and retained
counts, bounded pair queries and an independently defined long-history
population. Keep test entities, sources and periods disjoint from any
training cohorts. All comparisons are conditional on the declared
support. Apply no tuning after scoring.
