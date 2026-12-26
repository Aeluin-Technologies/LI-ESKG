# LI-ESKG v2 · Identity, birth and revision

Proposed finite profile extending [paper](../../papers/paper.pdf) §§4–7.
Use the [probability model](LI-ESKG-v2-Theory.md) and
[admission and solve contract](LI-ESKG-v2-Inference.md). Names below are
semantic alternatives for versioned Rust types, independent of host crates.

## What is identified

| Object | Meaning and invariant |
| --- | --- |
| Observation occurrence | One source occurrence, with immutable revisions. Relinking leaves its key intact. |
| Known reference | An authorized host entity at a pinned cut, with issuer, kind and revision. |
| Latent identity | A revisable LI hypothesis with a durable identity key after creation. Its active representative may change. |
| Unknown physical entity | A possible referent in the world. The number of such entities is generally unknown. |
| Hidden state | A time-indexed property of a hypothesized referent, e.g. location with uncertainty. |
| Hypothetical relation | A typed predicate over ordered endpoint roles with validity, alternative values and uncertainty, including absence. |
| Factor | A compatibility function over variables under a declared model. |
| Latent causal variable | A variable in an Amarth model with separate mechanism assumptions. It has no LI assignment by default. |

Scope every reference by tenant, issuer, kind, stable key and immutable
revision. Check authorized membership before comparison. Equal integer
values across issuers, hashes, similar vectors or shared attributes cannot
unify references. Attach source selectors, capture quality, time basis,
precision and uncertainty to each occurrence. Distinguish exact replay,
two encodings of one capture, separate equal-valued captures, and multiple
records for one referent. Deduplicate replay by occurrence revision and
canonical payload including obligations. Reject conflicting reuse. Preserve
distinct selectors and occurrences sharing one evidence root, accounting
for their dependence once. A duplicate prediction for two records is a
co-reference hypothesis, never authority to delete either record.

## Finite worlds

Freeze the represented authorized universe E. Include eligible reactivated
dormant identities under an explicit policy. Map aliases through the
authorized, time-valid canonical map before constructing candidate domains
Cᵢ ⊆ E. Only equivalences accepted in this projection can collapse labels.
Retain input aliases for reversal. If a previously merged class itself is
under review, reopen its underlying members in a successor design.

For each occurrence i choose exactly one of the following.

1. An existing reference in Cᵢ.
2. A birth in a nonempty block of the partition Π of birth occurrences.
   This proposes one latent identity previously unrepresented in E.
3. Outside, meaning a represented reference omitted by the gate.
4. Noise, meaning no relevant entity assignment.

Outside is an aggregation over unobserved allocations. Use a joint
aggregate weight derived by summation when claiming exact marginalization.
If two outside allocations can coincide or interact with represented
assignments, carry the underlying allocations for any such query or report
the corresponding mass unresolved. An Outside marker is never a common
identity label. Noise occurrences form no cluster. A draw containing
unresolved allocations cannot support a complete partition request.
A complete gate forces Outside mass zero. An unmodeled gate miss demands
deferral of birth unless the admitted profile establishes completeness.
The legacy `AssociationOutcome::New` in
[`li-core`](../../crates/li-core/src/inference.rs) combines unrepresented
possibilities. A lossy marginal view can add birth and Outside mass into
New. Its inverse is unidentified. Never enable automatic creation or
joint export from that projection alone. Omitted display mass is separate
from both alternatives.

Order birth occurrences by stable scoped occurrence key and label the
first block 0. Each subsequent label is any existing label or one plus
the maximum so far. The empty subset has one empty partition. Every
partition determines exactly this sequence by first appearance, and
equal labels reconstruct its blocks. Thus no factorial label multiplicity
enters the prior. Two births give 00 and 01. Three give 000, 001, 010,
011, 012. With equal prior weights on 00 and 01 and likelihoods 3 and 1,
both New marginals are one while co-reference probability is 3/4.
Canonicalize again after a subset projection. Never compare birth label
numbers across draws or generations. Auxiliary state and relation labels
must follow the same permutation.

For kᵢ existing candidates and both Outside and Noise allowed, an upper
bound before state and relation expansion is

$$
\sum_{J\subseteq\{1,\ldots,n\}}
\operatorname{Bell}(|J|)\prod_{i\notin J}(k_i+2).
$$

Choose the birth subset J, then its partition, then a remaining label for
each other occurrence. Hard constraints can only reduce the count. Bound
work before enumeration. Two unique lists of sizes n,m with unmatched
records allowed instead have Σⱼ C(n,j) C(m,j) j! partial bijections by
selecting and pairing matched subsets. For 2 by 2 this gives seven.
Use [partial matching](https://arxiv.org/abs/1601.06630) only when
within-list uniqueness is warranted. For repeated captures use
[source-aware partitions](https://arxiv.org/abs/2110.03839) with explicit
overlap and multiplicities.

## Priors, exclusions and time

A concrete finite prior assigns each i category masses for represented
in-gate, birth, Outside and Noise summing to one. Within a nonempty gate,
divide existing mass proportionally to positive weights. Require zero
in-gate mass for an empty gate, with a predeclared selection model for
redistribution. Conditional on birth subset J, assign each feasible Π
weight proportional to α raised to its block count times a product of
positive block weights for size, source overlap and exposure. Require α > 0
and normalize over partitions **for that J**. An impossible J has zero
support. Apply remaining cross-category constraints and normalize the
joint law. These constraints may change category marginals. This is a
finite design prior with no automatic consistency across batch sizes.
A streaming model needs a specified transition law. Test gate expansion
under neutral evidence. With fixed total existing mass 0.6, one and three
equal candidates give 0.6 and 0.2 per candidate respectively. Legacy equal
log priors give total k/(k+2). Preserve that behavior only under its
declared profile.

Compile reviewed source capacity, role compatibility, valid temporal
exclusions, must-link and cannot-link constraints into support predicates.
A must-link requires both assignments to identify the same referent.
A cannot-link excludes shared referents. Enforce these inside birth blocks
and after alias collapse, including across provider scopes. Reject
must-link closure intersecting cannot-link before scoring. A unique-list
rule may forbid two assignments to one reference, while a repeated
sensor may require exactly those assignments. Uncertain motion or clocks
normally supply soft evidence. A hard exclusion requires impossibility
under every admitted timing and state alternative.

Represent phenomenon and recorded validity as half-open intervals on
declared clocks, with distinct instants, open ends and unknown values.
Keep ingestion time separate. An identifier reused at time t may refer
to different subjects on either side of t. For ordered observations use
a transition p(Sₜ|Sₛ,Δt) and quality-dependent emissions. Integrate
uncertain timestamps or label a documented approximation. Never impose
an order on incomparable clocks by string sorting. Filtering uses evidence
known at the record cut. Late data permit retrospective smoothing in a
successor revision. Keep the prior as-known result accessible only under
current authority.

## Feasible decisions

Let A be admissible partial actions, with assignment, creation per selected
block, noise rejection, deferred review and abstention. Preserve all hard
constraints on the decided subset and require a feasible extension. The
all-abstain option is always available for a valid model. An empty model
is a conflict. A relation decision or host promotion has a separate policy
and authority. Outside may trigger wider authorized retrieval in a new
run or review. It cannot directly select a named identity.

Choose a feasible minimizer of Σᵤ q(u) L(a,u). Pin costs for wrong named
assignment, false creation, false noise rejection, false merges, false
splits, delay and review capacity. Define whether pair and record losses
are additive. For pair loss on resolved referents let pᵢⱼ denote
co-reference probability. Grouping costs c_merge (1 − pᵢⱼ), separating
costs c_split pᵢⱼ. Define noise and unresolved cases separately. Record
loss version, optimization status, operating thresholds and stable tie
order. Use conservative abstention when approximation uncertainty can
reverse a choice. For loss bounded by M and unidentified mass ρ, compute
the unnormalized resolved contribution and bound the unknown contribution
by [0,Mρ]. Select automatically only when the winning upper risk beats
all competing lower risks and policy authorizes it. Unknown approximation
error cannot justify that certificate.

Per-item minimization is valid for additive losses and a Cartesian feasible
set by separation of the sum. [The existing policy](../../crates/li-core/src/decision.rs)
scores explicit entries and initializes the minimum with creation. Strict
comparison leaves creation first on a tie. Pin that characterization in
compatibility tests and reject residual-bearing inputs to this policy
unless the omitted loss is handled. Version a new conservative tie rule
explicitly. For a counterexample to independent pair thresholds, let
AB|C, A|BC, ABC have probabilities 0.4, 0.4, 0.2. Unit pair losses give
risks 1.6 for threshold closure ABC and 1.2 for AB|C. With shared review
capacity even otherwise independent components can require one action
optimization. Keep that coupling separate from probabilistic inference.

## Revision and reversal

The current [runtime](../../crates/li-runtime/src/pipeline.rs) allocates
one ID per create action. A joint creation must allocate one fresh durable
key per accepted block in canonical order, then commit all bindings and
their decision dependencies atomically. Replay returns the same keys.
Distinct blocks receive different keys. Refuse a legacy writer that would
split a common birth. Keep active, dormant, resolved, merged and retired
status distinct. Reactivation and promotion require recorded transitions.
A proposed link cannot update a profile. Rebuild committed summaries from
active supports after changes or use a validated reversible sufficient
statistic retaining its weights and root coverage.

Treat active merge supports as edges. Recompute connected components
after removal, preserving alternate paths as in the
[ledger canonical rebuild](../../crates/li-storage/src/ledger.rs). For a
requested split require an expected predecessor, current supports to close,
a complete disjoint plan over affected members and all active occurrences,
including arrivals during the merge, and a retained or reassigned
decision per occurrence. Validate resulting connectivity, statuses,
cannot-links, host bindings and time intervals before one atomic revision.
In triangle AB, BC, AC closing BC still leaves path BAC. Reject a plan
claiming C is separate. Closing BC and AC isolates C if no other path
survives. Retraction alone never implies a cannot-link.

Supersede decisions without rewriting history. Invalidate affected
summaries, candidate memberships, factors, joint draws, relation endpoints,
analyses and pending effects. Reconcile uncertain effects and require a
fresh authorized compensation for already applied effects. Replay a valid
split twice and compare membership, statuses, occurrence assignments,
old and current views, receipts and pending effects to a cold replay.
A stale or incomplete plan must leave all current pointers unchanged.

## Cross-review with L/2 and scientific draft 2

Adopt the [ledger split rule](LI-ESKG-v2-Ledger.md). Require at least
two nonempty disjoint proposed classes with distinct valid representatives.
If an affected assignment remains undecided, defer the whole split. A
review request cannot leave a partly revised class. Commit all predecessor
closures, surviving residuals and new lines in one change set. Invalidation
alone never schedules an effect.

The issuer binds owner system, installation, workspace and collection
injectively. Two issuers' local key 7 must survive as distinct occurrences.
Preserve repeated role ordinals and original terms through alias collapse.
Select the recorded revision head first, then test phenomenon time.
Replacing [1,5) with [7,9) removes the claim at 2 in a later record cut.
Preserve closed ends as tagged points with one explicit adjacent-window
owner, including a maximum instant without incrementing it.
