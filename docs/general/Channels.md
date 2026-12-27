# Source, distortion and missingness contract for generative v2

This specification awaits independent review before implementation. This
contract is conditional on a complete, authorized population and its pinned
schema. A state is a candidate explanation for an entity's measurements.
The same state may characterize several distinct entities. It is never a
record identifier or a fixed partition label.

## Why this extension

The [v1 Rust channel](../../crates/li-core/src/likelihood.rs) integrates out
uniform categorical attributes. The [v1 study](../latent/Results.md)
conditions on the missingness mask, pools the real sources and hashes
field values. On Restaurant, 39 unrelated pairs agree on multiple fields,
compared with 2.45 expected. Keep v1 for reproduction only. In v2 neither
a modulo hash nor collision equality defines any likelihood. Never adopt
a candidate set as the observation alphabet.

| Alternative | Implication for the contract |
| --- | --- |
| [SMERED](https://proceedings.mlr.press/v33/steorts14.html) and [empirical Bayes linkage](https://arxiv.org/abs/1409.0643) | Treat attributes as latent and model distortion. Separate population frequencies from source emissions. Estimate frequency tables on authorized training entities, with declared smoothing and residual support. |
| [Marchant, Rubinstein and Steorts](https://arxiv.org/abs/2301.02962) | A change-only channel can exclude the input from its distorted support. A resampling mechanism can instead return the input. Report the latter as a noise branch, never an observed disagreement rate. |
| [Stochastic string editing](https://arxiv.org/abs/cmp-lg/9610005) | Sum probabilities of all paths leading to a surface form. A minimum edit distance alone lacks a normalization constant. Start with a bounded mixture of explicit operations. A learned transducer would need a separate version, termination and normalization tests. |
| [Time-aware linkage](https://www.lunadong.com/publication/tempoRL_vldb.pdf) | Changing attributes need event-time semantics. Keep a versioned trajectory and a stale-read channel. Chronological separation alone cannot exclude identity. |
| Independent errors versus a shared quality variable | A shared cause of poor measurement can affect many fields at once. Integrate quality after multiplying those emissions. Independent errors remain available by conditioning on one quality regime. A latent factor asserts statistical dependence only. |
| [Missing fields in data-adaptive Fellegi–Sunter](https://pmc.ncbi.nlm.nih.gov/articles/PMC9562057/), [Rubin](https://doi.org/10.2307/2335739) and [Molenberghs et al.](https://doi.org/10.1111/j.1467-9868.2007.00640.x) | Blank and disagreement have different semantics. A MAR analysis has explicit conditioning assumptions. The observed likelihood cannot in general distinguish MAR from MNAR. Profile sensitivity to externally specified response mechanisms. |

## Latent states and shared uncertainty

For entity e let H_e index a typed trajectory. Let g index a global
scenario containing population, source and shared document parameters.
A draw of g is common to the entire authorized question. The dependence
model supplies normalized state mass π_g(h). The partition prior p_f
is independent of the observation model. For row i the observed design
includes source s, document d and event time t. A trajectory is a strictly
ordered list of versions with inclusive starts and exclusive ends.
Let y(h,t) be the current vector and y⁻(h,t) the previous one, falling
back to the current one before the first change. Reject any time preceding
the first version. Keep corrections, late arrivals and the knowledge
revision outside this event clock, under the existing bitemporal journal.
A source changing its encoding over time must be represented by a new
source regime, with a pinned epoch-to-regime map. No order-of-arrival
feature enters the channel.

Draw a row quality Q_i with P(Q_i=bad)=1−(1−b_s)(1−d_d). Draw a stale
indicator A_i with P(A_i=1)=a_s. These are conditionally independent given
the design and g. A=1 reads y⁻, A=0 reads y. The same Q and A apply to
all fields of this row. Given Q, the residual noise branch of field j
has probability ε_sj for good quality or (1+ε_sj)/2 for bad quality.
A source can therefore have both a high chance of a common failure and
one particularly noisy field. Fixed b_s and d_d are covariates in a
scenario. To model uncertainty shared by multiple rows of one document,
vary d_d once across global scenarios, preserving that draw for every row
of the document. Marginalizing an independent document draw at each row
would remove the intended dependence. Shared document effects crossing
entity boundaries also preclude independent block integration of g.

For presence bit R_ij and observed value x_ij, write m_ij for the
probability of absence. The selected missingness model uses the current
state and recorded history, independently of A and Q given g. Conditional
on a quality and stale pair, define

    G_ij = m_ij                                      if R_ij=0
         = (1−m_ij) C_sj(x_ij | y_j(h,t,A_i), Q_i)   if R_ij=1
    L_ig(h) = Σ_{q,a} P(q | s,d,g) P(a | s,g) ∏_j G_ij(q,a,h,g)
    M_g(B) = Σ_h π_g(h) exp(Σ_{i∈B} log L_ig(h))
    p(Π | observed) ∝ p_f(Π) Σ_g w_g ∏_{B∈Π} M_g(B)

The last line requires comparable normalized absolute likelihoods on
one observed sample space and genuine prior or training-posterior weights
w_g. If g denotes a sensitivity assumption without justified weights,
run separate posteriors. Always retain normalization constants, including
mask factors common to several h. Never treat a scalar cosine similarity,
an unnormalized string score, or a candidate indicator as another emission.

## Missingness and identifiability

* **MCAR** fixes the absence probability by field across the population.
* **MAR** may use the known source, time regime and an earlier observed
  field. For the first implementation use source-specific absence unless
  a designated strictly earlier observed field equals a specified value,
  in which case switch to the declared alternative. A missing driver takes
  the default branch. Reject cycles and forward references.
* **MNAR** allows absence to depend on a specified value of the current
  latent attribute, including when that attribute is unobserved. It is
  a selection model for a latent characteristic. A response process
  depending on an unrecorded *noisy* measurement would instead require
  integrating its emission times the selection probability over all
  unobserved values. Never substitute a fitted point prediction for that
  integral.

For each declared sensitivity set include the no-effect reference and
both signed departures if substantively feasible. For interior baseline
m, a log-odds departure δ sets m′=logistic(logit(m)+δ). Report the range
of relevant co-reference probabilities, posterior changes, losses and
actions. Flag nonidentifiability for assumptions unsupported by auxiliary
data. Withhold an action if the sensitivity set can change its disposition.
Observed nonresponse alone cannot estimate these departures. Structural
non-applicability requires an explicit eligibility design, and an
unauthorized field must never be treated as a missing observation.

For a fixed prefix, sum over all possible present outputs and one missing
symbol. The result is m+(1−m)Σ_x C(x)=1. Summing from the last field
backward proves normalization even for MAR. The outer quality, stale,
trajectory and parameter mixtures then preserve the total probability.
This proof fails for a cycle of conditional response probabilities.

## Normalized typed channels

Pin the units, category map, text transformation table, precision and
all mechanisms before observing test labels. Distinguish the distribution
of true attributes π from reporting frequencies. For quality-specific
noise probability e use the following probability laws.

| Channel | Conditional mass |
| --- | --- |
| Categorical | (1−e)1[x=y]+e u_j(x), with a positive normalized, generally nonuniform table. Redraws can agree. Collapse genuinely out-of-domain values only into a declared residual event. Its likelihood must be state-independent where the latent value is unknown. |
| Text | (1−e)1[x=y]+e D(x|y). D is a normalized mixture of operations defined below. Pin the field's exact alias table and representation. |
| Numeric | (1−e) times rounded two-sided geometric measurement mass plus e times a uniform gross-error probability over reporting bins. Use integer ticks and explicit scale. Measurement noise, coarsening and outliers are different operations. |
| Date and time | The same discrete measurement law on an ordered set of nonoverlapping reported intervals with a declared offset. Compare a UTC tick after applying the pinned offset. Distinguish reporting precision from an outdated value. Variable time zones require explicit resolution by the adapter, including daylight-saving ambiguity. |
| Geographic prototype | Project a checked coordinate to a declared finite grid. Use the product of two normalized coordinate kernels under the correct-geocode branch and a uniform grid redraw for geocoding failure. This does not claim geodesic accuracy. |
| Set-valued prototype | A finite universe with independent omission and inclusion probabilities conditional on quality, one Bernoulli event per member. Canonicalize order, reject duplicate elements, preserve observed empty set versus absent set. |
| Relational prototype | Positive categorical confusion over a frozen external anchor class. Only previously authorized context outside the question is permitted. An unresolved neighbor in the same partition would require a coupled likelihood, outside this prototype. |
| Multimodal prototype | Normalize a calibration table over observed feature bins for each latent class, with an explicit positive noise distribution. Pin the feature extractor and calibration population. Embedding similarity alone is not a probability. |

For the first text law use Unicode scalar sequences of length 0 through
L=256. Inputs beyond the declared bound require a versioned adapter,
never a silent truncation. For a finite alphabet of U=1,112,064 Unicode
scalars the background draws length l with mass 2^−(l+1) for l<L and
2^−L at L, then l independent uniform scalars. This open branch gives
each admissible surface form positive mass. It is a support guarantee,
not a realistic natural-language model. A pinned training vocabulary
with positive residual background may replace it under a declared
mixture. No comparison-level hash is admissible.

The reference error law mixes a background draw, a table-mapped alias
(abbreviation, transliteration or format rewrite), token transformation,
prefix truncation and a single deletion. Give each component equal mass.
The token transformation reverses the order of whitespace-separated
tokens and rejoins them with one space. Prefix truncation draws uniformly
from the strict prefix lengths. Deletion chooses one position uniformly.
An empty input or unavailable operation falls back to the original form.
Sum duplicate outcomes. For example, deleting any scalar from a repeated
one-symbol sequence has a single resulting surface form. Calibrate domain
vocabularies and alternative edit weights before treating this initial
family as a suitable observation model. The adapter may not learn aliases
from evaluation labels.

For integer ticks let Z have mass (1−r)r^|z|/(1+r) on all integers,
0<r<1. Set μ to the canonical tick plus any checked offset. Define

    P(Z≤k) = r^(−k)/(1+r)        for k<0
           = 1−r^(k+1)/(1+r)    otherwise.

Assign μ+Z to one of K bins of width w with first lower edge o. Fold
underflow into the first bin and overflow into the last. For interior
index j, use the CDF difference at o+(j+1)w−1−μ and o+jw−1−μ. Evaluate
far-right differences using survival probabilities. A reported value
is a bin's lower-edge code, with explicit censoring semantics at both
ends. Arbitrary overlapping date intervals are not an alphabet. Reject
invalid precision, overflow and unaligned reports. A source change can
select a different noise regime without implying a change of identity.

## Learning and uncertainty

Use disjoint authorized training samples for the source audit and for the
population state fit. Alternatively use one joint likelihood where every
measurement occurs once. Do not feed fitted posteriors back as priors on
the same audit. On audited events fit partially pooled source-specific rates.
For comparable sources s of a field and error mechanism, use the hierarchy

    μ ~ categorical(grid weights)
    ε_s | μ ~ Beta(κ μ, κ(1−μ))
    k_s | ε_s ~ Binomial(n_s, ε_s).

For positive κ and a declared interior grid, integrate ε_s analytically.
Each grid weight is multiplied by the product over sources of
B(κμ+k_s,κ(1−μ)+n_s−k_s)/B(κμ,κ(1−μ)). Normalize in log space. Conditional
posteriors have the updated Beta shapes. A source with no audit events
retains the group predictive. Only pool comparable populations. See the
[Stan partial pooling case study](https://mc-stan.org/learn-stan/case-studies/pool-binary-trials-rstanarm.html).
Uncertain hyperparameters induce dependence across sources. Sample a
common group mean first and sample conditionals jointly for a scenario.
A finite scenario approximation needs an explicit quadrature or Monte
Carlo sensitivity check. Posterior means alone are insufficient.

Audit events must actually identify the branch. A disagreement count
does not directly observe a redraw indicator. Use validated human
adjudications or branch responsibilities from a separate model. EM
fractional updates are a plug-in approximation, not exact Beta posteriors
for latent labels. When a bad-source rate and a field error produce the
same marginal fit, use repeated measurements, multiple fields and
independent audit data or flag the parameters as nonidentified. Fit
categorical base rates with positive Dirichlet smoothing. Preserve
the fit population, uncertainty, source regimes, missingness assumptions
and data permissions as scientific dependencies.

## Rust interface and acceptance checks

Proposed public types in `li_core::channels` are `Observations`,
`Trajectory`, `Scenario` and `ChannelError`, with strict Serde inputs.
The entry point is
`Observations::compile(&self, states: &[Trajectory], scenario: &Scenario) -> Result<Vec<Vec<f64>>, ChannelError>`.
Return absolute log probabilities in row-major order, one row per
observation, one column per state. Compile separately for each g.
The dependence layer supplies the associated priors. No field ranking,
thresholding, publication or model selection occurs in this compiler.

```json
{
  "observations": {
    "schema": [
      {"kind":{"Category":{"mass":[0.8,0.2]}},"mask":{"Mcar":{"absent":0.05}}}
    ],
    "rows": [
      {"source":0,"document":0,"time":2024,"fields":[{"Category":0}]},
      {"source":0,"document":0,"time":2025,"fields":[null]}
    ]
  },
  "states": [
    {"versions":[{"since":0,"fields":[{"Category":0}]}]},
    {"versions":[{"since":0,"fields":[{"Category":1}]}]}
  ],
  "channel_scenario": {
    "sources":[{"bad":0.1,"stale":0.05,"error":[0.04],"absence":[0.1]}],
    "documents":[0.0]
  }
}
```

Source and document identifiers are dense local indices into an authorized
projection. The mask variants in addition to Mcar are
`{"Mar":{"driver":0,"equals":{"Category":0},"absent":0.2}}` and
`{"Mnar":{"equals":{"Category":0},"absent":0.4}}`. The default branch
uses the current field's source absence rate. Text uses
`{"Text":{"aliases":[["Société","Ste"]]}}` and surface
`{"Text":"Ste"}`. Each alias input has a unique target. A numeric kind
`{"Numeric":{"origin":0,"width":5,"bins":12,"decay":0.3}}` admits a
report `{"Numeric":25}`. Time adds an integer offset in ticks to the
same kind parameters under the tag Time. Grid origins and canonical
ticks are signed integers, widths and bin counts are positive integers.
A latent tick can be finer than an observation. All trajectory fields
are present. A missing event clock requires a declared static design,
never a guessed ordering. Keep each compiled log mass finite in [−1e9,0].

The host must enforce scope, evidence grants and approved
generation before training or compilation. Validate all declared fields,
including those missing in every row. Use positive noise, redraw entries
and interior mask probabilities. Zero-weight quality or stale branches
are allowed individually if the remaining mixture is normalized. Reject
non-finite scores, invalid clocks, unsupported shapes, out-of-domain
values and impossible budgets without leaking the underlying text.

Target ceilings are 4096 rows, 64 shared states, 16 fields and 16 sources.
A single numeric output uses at most 2 MiB of entry payload per scenario.
The remaining input representation and any auxiliary caches require
separate accounting. No square matrix of records. A shared state dictionary
trades expressiveness for scalability, so quantifying omitted states and
out-of-domain distortion remains essential.

Before accepting the implementation, enumerate the complete masks and
observed finite alphabets for small dependent, multi-source fixtures and
require unit mass to absolute error below 1e−10. Compare the text law
with explicit enumeration of operation paths plus the analytically
normalized background. Check numeric and time support including boundary
bins. Compare shared quality effects against factorized controls, test
alternative document scenarios across separate entities, and check
temporal changes separately from staleness. Require the exact partition
oracle through eight rows. Include fixture pairs with equal observed
missing rates obtained under distinct MNAR assumptions to test deferral.
Check source posterior recovery on identified audits, and verify that
test labels, hidden sources, and unauthorized records cannot influence
any learned table.

## Independent simulation protocol

Generate 100 independent replicates per row of this table. Run a small
oracle track and a separate sampled population track. Publish a manifest
with the exact population sizes, scenario constants, seed derivation,
PRNG implementation, generation order, generator revision and schema
digest before fitting. Derive disjoint random streams by scenario,
replicate, track, split and purpose from one committed root seed. A
generator independent of the scoring code must sample the event paths
directly. Store the simulated truth in a separate evaluation artifact,
including entity assignments, trajectory states, source regimes, all
latent failures, mask draws and the full population before blocking.

A reference control draws entities independently from the Cartesian
product of three four-level fields with uniform margins. Use independent
measurement redraws at 5%, field absence at 5%, and no shared quality or
staleness. Repeated trajectories are allowed. Add dedicated typed
measurement fixtures to isolate the text, quantity and time channels.
Each row varies its named mechanism relative to the control.

| Scenario | Intervention |
| --- | --- |
| 1 Independent attributes | Keep product state mass. |
| 2 Dependent attributes | Mix 90% common-index draws with 10% product draws preserving the same margins. |
| 3 Skew | Assign 94%, 3%, 2%, 1% in one field. |
| 4 Long tail | Give one field 64 levels with mass proportional to inverse rank squared. Track omitted states under a bounded fitted dictionary. |
| 5 Independent distortion | Increase independent noise to match marginal rates of scenario 6. |
| 6 Shared distortion | Bad-row probability 0.3, changing noise from 0.05 to 0.525. Also examine a shared-document sensitivity variant separately. |
| 7 Source quality | Use sources with field noise rates 0.01 and 0.35. Include an unseen source prediction. |
| 8 MCAR | Increase absence to 0.4 regardless of value. |
| 9 MAR | Set absence on field two to 0.8 if observed field one is level zero and 0.1 otherwise. |
| 10 MNAR | Set absence on field two to 0.8 if latent field two is level zero and 0.1 otherwise. Include matched-response MAR controls. |
| 11 Evolution | Move field two forward one level modulo four at a known event time and draw a stale version with probability 0.2 after the move. Hold out future records on separate entities. |
| 12 Homonyms | Concentrate mass on repeated visible names across distinct entities and vary the remaining fields. Include indistinguishable states. |
| 13 Missing identifiers | Omit a high-information field in 90% of reports. Never expose simulated IDs. |
| 14 Repeat observations | Place at least two records of one entity in the same source. Avoid a one-to-one linkage constraint. |
| 15 Size heterogeneity | Mix many singletons and pairs with occasional large entities. Use a smaller analogue at oracle size. |
| 16 NIL | Hold out entities with no counterpart in the reference source. Score unmatched outcomes explicitly. |

Keep entity-disjoint calibration, training, validation and evaluation
streams. No reuse of entity labels across streams. Report known-law and
estimated-law results separately. When latent truth lies outside the
fitted dictionary, count it as misspecification and retain the replicate.
For the correlated scenarios compare v1 and v2 on identical populations
and identical decision losses, before and after candidate selection.
Test the required 10% relative log-loss improvement separately for each.
Measure per-parameter 95% interval coverage and bias across replicates
for identified parameters, together with marginal and joint posterior
predictive checks. Include uncertainty on the coverage estimate and
report any missed target, unstable chains and unsupported model classes.
The proposed generator and these criteria are not empirical results.
