# LI-ESKG v2 · Collective inference contract

Specification for independent Rust implementations. The finite target is
defined by [Theory](LI-ESKG-v2-Theory.md) and [Identity](LI-ESKG-v2-Identity.md).
The tests below are proposed acceptance vectors, not reported runs.

## Baseline and capability negotiation

At `99571d2` the [runtime](../../crates/li-runtime/src/pipeline.rs)
already persists evidence, collects candidates across a batch, calls dynamic
providers on the shared domains and solves once. It copies incident
contributions into observation records and decides per marginal.
[FactorTable](../../crates/li-factors/src/provider.rs) checks shape,
distinct axes and finite log potentials. Its contributions can be empty.
[SumProductSolver](../../crates/li-inference/src/solver.rs) uses synchronous
passes, zero damping on forests and one topology flag across the batch.
It returns marginal distributions and diagnostics. The configured
boundary treatment is a declaration. [HotWorkspace](../../crates/li-workspace/src/hot.rs)
is reconstructible state. These interfaces remain characterization targets.

Negotiate required features **before data access**. Distinguish legacy
marginals, constrained finite worlds, auxiliary states and relations,
joint draws, exact boundaries, and approximate inference. Refuse missing
capabilities. A host can provide typed bindings through ports without
linking LI to any host, ontology, model server or index implementation.
Python and Vision callers must preserve the same sealed membership,
ordering semantics, revision pins and rejection conditions as Rust.

## From request to model

1. Bind tenant, issuer, principal, purpose, destinations, live authority,
   operation key and payload digest. Pin one immutable generation of
   observation revisions, time cuts, authorized selectors including empty
   results, providers, model and calibration artifacts, ontology definitions,
   candidate index, host and ledger cuts, inference and loss policies,
   numeric profile, budgets and randomness. Persist a resumable attempt
   with evidence. Provider failure may leave evidence durable. Resume by
   operation identity after reauthorization. No partial resolution.
2. Seal the semantic batch before scheduling. Canonicalize occurrences by
   scoped key and retain meaningful sequence or role order separately.
   Validate exactly one candidate group per occurrence per required
   provider, allowing empty groups. Union by authorized reference,
   canonicalize aliases, sort and deduplicate. Repeated proposals add no
   vote. Apply pinned tie and truncation rules using permitted data alone.
   H3, embeddings and approximate indexes may propose candidates. They
   contribute no implicit likelihood. Report gate type and missed-support
   policy. A failed provider cannot silently become an empty provider.
3. Freeze ordered domains, including typed auxiliary variables, before
   factor emission. Request a bounded plan before allocating. A factor
   binds provider and revision, ordered variable references and domain
   digests, cardinalities, row-major cells with last axis fastest, support
   predicate or mask, origin group, input selectors and transformation
   graph, conditioning context, statistical semantics, calibration and
   validity, assumptions and flow obligations. Revalidate actual output
   against plan, including checked strides, nonempty distinct axes,
   known states, equal dimensions, finite permitted values, nonconflicting
   keys, byte and work totals. Persist realized tables or pinned replayable
   references with integrity checks. Reject mismatched axis order even
   when dimensions agree. Untrusted providers require host-enforced
   confinement and allocation limits. Post-return validation cannot bound
   arbitrary code.
4. Admit each evidence innovation once. Keep disjoint tags for structural
   constraint, prior, likelihood, likelihood ratio, conditional energy and
   calibrated posterior transform. Priors and constraints require explicit
   declarations and dependencies. A provider returning no provenance is
   inadmissible. One factorization can share a root across tables only as
   a reviewed decomposition with declared conditioning and ownership of
   each term. Validate coverage across prior summaries, gating features,
   model training, derived observations and previous decisions. Reject
   unsupported overlap, unknown origins and feedback ancestry. Group
   correlated channels as in Theory. Multiple providers may consume the
   same input for proposal without claiming independent evidence.
5. Compile all dependencies before decomposing. Connect variables through
   factors, implicit partition constraints, shared nuisances, source
   capacities and boundary terms. A possible common birth connects even
   two otherwise isolated observations. Separate components only with a
   witnessed factorization of support and weight over disjoint variables.
   Then distributivity gives B = ∏ B_c and q = ∏ q_c. A global count
   prior can destroy this property. Keep the full component manifest for
   each affected result, including nonincident factors and rejected
   alternatives. A contribution list alone loses remote influence.

## Solvers and exclusions

**Reference.** Enumerate canonical worlds in stable order under a checked
work bound. Eliminate impossible branches only by proved constraints.
Accumulate allowed log weights with log-sum-exp. Maintain a distinct
Boolean support channel throughout. A finite penalty −1000 can be
overcome by a +1001 reward. A forbidden cell must still have probability
zero. Never substitute sentinel scores for impossible states. Reject an
all-forbidden model. Distinguish certified empty support, numeric failure,
unsupported capability, resource exhaustion, cancellation and staleness.
A budget stop cannot certify infeasibility.

**Forest.** For a factorized prior place unary weights bᵢ on variables and
all other prior terms among factors ψ. With each message normalized up
to a positive constant, use

$$
m_{i\to f}(x_i)\propto b_i(x_i)\prod_{g\in N(i)\setminus f}m_{g\to i}(x_i),
\qquad
m_{f\to i}(x_i)\propto
\sum_{x_{f\setminus i}}\psi_f(x_f)
\prod_{j\in f\setminus i}m_{j\to f}(x_j).
$$

The marginal includes all incoming messages and bᵢ. Removing an edge
splits a tree into disjoint subtrees. Induction from leaves identifies each
message with the sum of its side's weights conditional on the separator.
Multiplying at the root and normalizing therefore yields its marginal.
An inward and outward pass covers every root. Isolated variables use
their own normalized weights. Preserve exact zeros in sums and products.
Avoid subtraction of infinities when excluding a recipient. For adjacent
states with equal priors, a 9 to 1 agreement factor and a unary giving A
probability 0.9 imply P(B=1) = 0.9² + 0.1² = 0.82. Removing the factor
restores 0.5. Adding an unrelated cycle must preserve this tree's status
under component scheduling.

**Cycles.** Prefer bounded enumeration or variable elimination with
recorded order and induced width. Sum each eliminated variable out of the
product of every remaining term mentioning it, retaining its conditional
for joint draws. Distributivity proves the same marginal as enumeration.
For larger strictly positive unconstrained components allow explicitly
requested loopy sum-product with pinned initialization, synchronous order,
damping coefficient d in [0,1), tolerance, oscillation check and sweep cap.
Mix normalized messages as d old + (1−d) proposed. Apply the current
Boolean support mask after mixing, then renormalize on allowed states
before reuse. Reject zero allowed mass. Report maximum absolute probability
change before mixing, stopping reason and sensitivity to initialization.
With old mass 0.5, proposed mass zero and d = 0.5, mixing alone leaves
forbidden mass 0.25. Require exactly zero after masking. Local masking
cannot prove global feasibility. Three binary inequalities in an odd
cycle have local support but no joint solution. Disable constrained loopy
approximation in this profile. Use exact methods or refuse the request.
If feasibility or error is unqualified, withhold
automatic decisions and joint export. A converged fixed point can still
be biased. On a zero-field triangle with weights 9 for agreement and 1
otherwise, uniform messages yield edge agreement 0.9. Direct enumeration
gives (2·729 + 2·9)/(2·729 + 6·9) = 41/42. Checking unary probabilities
alone misses this error.

**Numerics and cost.** Use checked cardinality, work and byte arithmetic
before provider allocation, compilation, elimination and sampling. Poll
cancellation within long loops. For factor arity r, cells T and variable
degree d with k states, the baseline sweep costs
O(Σ r²T + Σ d²k), with O(Σ T + Σ dk + Σ k) numeric storage. Prefix and
suffix products can reduce a tree pass to O(Σ rT + Σ dk + Σ k).
Dense elimination with n bounded buckets of width w and maximum domain
k costs O(n k^(w+1)) for bounded terms per bucket. Budget retained
conditionals separately. Four 100-state axes already need 800,000,000
bytes for one f64 table. Keep log weights until output. Underflow in a
probability round trip can lose support. Flag unrepresentable mass and
bound the error or reject. Test extreme opposing log factors, NaN,
overflowing dimensions and cancellation after lease acquisition.

## Local recomputation

For retained variables N multiply internal factors by the joint function
on their boundary obtained by summing the product of **all** exterior
and crossing factors over exterior variables, including priors and
constraints. This reproduces the global marginal by rearranging finite
sums ([paper](../../papers/paper.pdf) §6.5). Require a verified exact
function up to common positive scale, proof of no crossing or constancy
on relevant support, or mark the boundary approximate. Retain the scale
for evidence normalizers. Two boundary bits independently copying one fair
exterior bit with probability 0.9 agree with probability 0.82. Replacing
the exterior by two fair unary marginals gives 0.5.

On change, traverse reverse influence in both old and new cuts, including
previously empty selections, altered normalization, births, negatives and
new graph bridges. Recompute the union of affected components. Reuse an
exterior summary only with identical complete conditioning and dependency
pins. A posterior summary consuming old evidence replaces those factors
under a proved sufficient representation. Combining both counts them twice.
Invalidate the whole view if a smaller region lacks justification. Compare
against deterministic cold replay including explanations and obligations.
Warm starts in cycles can change fixed points. Require cold-equivalent
results or declare a separate algorithm with explicit initialization.

## Joint export and release

Return a scoped run revision, domain and world manifest, candidate coverage,
boundary evidence, method per component, convergence, numeric error,
calibration profile, approximation bounds or unknown status, unresolved
mass, randomness contract, dependencies and result kind. Keep internal
diagnostics private. Never equate tree exactness on supplied factors with
coverage of omitted candidates, global exactness or empirical calibration.

* A finite distribution lists canonical worlds with normalized weights.
  A tree sampler draws the root from its marginal, then each factor's
  remaining children **jointly** conditional on the parent, proportional
  to ψ times the incoming child messages. Recurse on their subtrees.
  The subtree proof above gives the required conditionals. For elimination
  use reverse elimination order. Sample independent components together
  only under the factorization proof. Validate each resulting world.
* Bind each draw to run revision, stable projection-local draw key,
  complete assignments, block membership, states, requested relation
  values, weight, unresolved flags and parent manifest. Record generator
  version, tape and stream derivation by permitted component, stage and
  draw index. Independent posterior samples each carry weight 1/N.
  Multiplying by the posterior again biases the result. For importance
  sampling require proposal support, normalized target/proposal weights,
  effective sample size 1/Σ aᵢ² and error diagnostics. Report dependence
  and mixing diagnostics for correlated draws. Keep Monte Carlo error
  separate from model and approximation uncertainty.
* Marginal-only results must reject a joint request. Two equally likely
  bijections of two records to two identities have fair unary marginals.
  Independent sampling collides with probability 1/2. Every joint draw
  must preserve bijection. Test frequencies against enumeration with a
  predeclared sampling tolerance and zero impossible draws. Check the
  cut and tempered examples in Theory, including rejection of an outcome
  label recycled through an embedding.

For histories with equal authorized projections at every observable step,
fixed query, configuration and random tape, require byte-identical visible
transcripts. Each stage must depend only on that projection and previous
permitted outputs. Induction then preserves equality, conditional on host
isolation. Authorize before indexing, statistics, provider execution,
sampling and allocation decisions affecting answers. Keep independent
logical runtimes and ledgers per tenant and authorized views within each.
Never pool learned state. Scrub transient leases including error exits.
Exclude hidden counters, cache hits, raw errors and private commitments
from IDs, ties, explanations and responses. Isolate timeouts and scheduling
effects. Timing channels require separate host measurement and controls.

The host retains RLS, SpiceDB, applicable Cedar, Gateway permits and GOL
flow checks. Join inherited obligations over every influencing input,
including control and discarded alternatives. Recheck at each transfer,
commit, stream chunk, effect, retry and recovery through a gate serialized
with revocation. A cached grant or version comparison alone is insufficient.
Stage privately. If revocation wins, discard stale output, invalidate all
dependent views and draws, suppress pending publication and reauthorize
before any recomputation. If release wins, preserve its receipt. Prior
disclosures cannot be erased. Refuse strong release without a host fence.

Pair runs with hidden documents, changed protected identities, inaccessible
bridges, different foreign tenant loads, warmed pools and interrupted
replay. Compare transcript bytes including failures. Pause mid-solve and
before release, revoke even a discarded input, and force both serial orders.
Require no stale release after revocation. Repeat after evidence-only
commit, before host receipt and on historical reads.

## Scientific acceptance

Freeze code, candidate rules, calibration, loss, seeds, source versions
and budgets before evaluation. Keep annotations and holdout transforms
outside engines. Split by independent entity families, sources and time.
Separate reappearance from unseen entities. Compare exhaustive and indexed
gates, unary and collective, single and fused modalities, static and
temporal, incremental and cold. Include stock-image reuse, swapped captions,
missing channels, drift, duplicate imports, rare links and shared hubs.
With prior 1/2 and likelihood ratio 9 one capture gives 0.9. Its OCR copy
must preserve 0.9 or fail admission. Independent replication gives 81/82.
Permute observations and factor axes together and compare canonical outputs.

Measure candidate recall at k before decisions. Report duplicate and
identity precision, recall and F1, pairwise F1 over all eligible pairs
including blocked misses, and B³. For each true referent occurrence i use
intersection size of predicted and true clusters divided respectively by
predicted and true sizes, average precision and recall separately, then
take their harmonic mean. Include singletons. Score abstentions as separate
singletons for this full-coverage clustering view and report acceptance,
risk versus coverage and rejected positives separately. Score noise
classification on all records and false attachments to clutter separately.
Mark undefined denominators explicitly. Report multiclass Brier, log loss
and reliability on a fixed common outcome space, with zero assigned truth
mass producing infinite log loss. Resample independent populations or
components, never overlapping pairs as independent units. Predeclare
statistical thresholds. No measured improvement excuses a hard exclusion,
unauthorized influence, duplicate consumption or replay mismatch.

## Cross-review with LI/2 and scientific draft 2

* Use [SealedBatch](LI-ESKG-v2-Architecture.md) and [L/2](LI-ESKG-v2-Ledger.md)
  together. Reject duplicate keys within a submission. Reuse an equal
  occurrence revision across operations by reference. Preserve caller
  order through an explicit permutation. Reserve capacity before durable
  acceptance. Bind definitions to the complete tenant, ontology, symbol,
  source, generation, deployment, archive and verification profile, checked
  against an independently trusted minimum. Retain all host reference
  fields in adapters. The partition-law request must specify complete
  worlds or explicit unresolved allocations. Only the former satisfies a
  complete partition study.
* Across owners require an authenticated causally closed cut. Compare
  semantic outputs and obligations to bounded convergence, excluding fresh
  run identifiers, timestamps and receipts. Allocate custody once at
  acceptance. Compare current inference to cold refitting and custody to
  replay of the same operations. A freshly computed view can be releasable
  when historical results containing a revoked alternative are withheld.
* For paired raw histories align externally supplied steps and permitted
  decisions only. Internal denials, invalidations, epochs, scan counts,
  queue and cache state stay outside the equality premise. Run through
  admission with foreign queues full and after eviction. Require independent
  guaranteed service and per-scope capacity. A hidden change affecting
  observable admission, eviction or retries fails even if timing is excluded.
  Authenticate continuations with scope, view commitment and authorized
  position. Couple randomized envelope tapes in tests. Compare every
  deterministic field without masking.
