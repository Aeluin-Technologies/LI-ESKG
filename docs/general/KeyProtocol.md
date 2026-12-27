# K1 · When does a shared literal distinguish an entity?

Prospective experiment after c0a229b. [I2](CollisionResults.md) rules out
the original finite v2 profile on four specific frames. Merely splitting
a trajectory into indistinguishable labels cannot improve it. Here the
retained information really changes. Give an entity an open literal
attribute and explicitly allow both unrelated collisions and fresh draws
that accidentally agree. This is a separate exchangeable observation
model. Keep M-EP(1,0) at θ=n throughout. No candidate exclusion, ordered
parents, pair factors, sampler, post-hoc recalibration or change to I2.
All prior controls, thresholds, refusals and abstentions stay binding.

## Generative experiment

Use the twelve inspected [F4](ConditionalProtocol.md) populations and
exact dictionary A, labelled entities T and prediction U of that study.
Use the same two normalized surface fields on the same roster. A report X
is a pair of the first **six Unicode scalars** of each supplied string or a
distinct absent symbol. Keep supplied empty strings distinct from absence.
Do not use source, row key, label or position as a predicted feature.
This static model pools sources and treats missingness as part of the
observation. It cannot infer an unrestricted MNAR mechanism.

Fit a proper positive probability Q on X using A only. Mix with equal
weights the empirical law of complete pairs (including absent entries)
and the product of two independent laws. For each field place probability
(number absent + 1)/(N + 2) on absent. Given presence generate scalars
as in [L1](LiteralProtocol.md), with six positions, a stop symbol before
any of the six, no extra stop after position six and A-only counts.
At a reached position give symbol s probability
(count_s + 1/1112065)/(number reaching + 1). Thus Q preserves some
between-field dependence and has a positive background everywhere.
Condition on this fitted Q. No uncertainty claim about that dictionary.

Let g project both fields onto shorter prefixes, zero length meaning
ignore the field **including its mask**. Use (1,1), (3,0), (0,3),
(3,3), (6,6), without selection. Prefixes shorter than a requested
positive length include their stop. q_g is the exact pushforward of Q.
All arms generate the same complete observation space.

An entity independently draws H from Q. A shared r in (0,1) controls
retention. For each row independently given its entity and r,

* with probability r draw X from Q restricted to g(X)=g(H),
* otherwise draw a fresh X from Q.

The ratio of the row mass to Q(X) is 1−r + r 1[g(X)=g(H)]/q_g(g(X)).
Integrating over X gives one for each H. All fields in the projected key
share the retention event. Unlike independent per-field comparison,
conflicting retained keys in one entity have zero joint probability.
Any reports are still possible together through fresh draws. Different
entities can share a key. The (1,1), (3,3) and (6,6) laws are nested
in retained information, not in posterior quality. Compare all five at
fixed r=1/2 to isolate representation. Also compare all five with the
same Beta(1,1) prior for r, integrating T and U. Never average models.

## Exact elimination

Write q_h for the mass of observed key h. Divide every report by Q(X)
throughout. Drop only these positive, arm-independent factors. With s
retained reports in a known T block and k_h occurrences, its polynomial
coefficient is 1 for s=0 and Σ_h choose(k_h,s) q_h^(1−s) for s>0.
Multiply block polynomials to get T_s over t training rows. Write
B(a,b) for the beta function. Then
Z_T=Σ_s T_s B(1+s,1+t−s) is the integrated training ratio.
At fixed retention use the same polynomial at r^s(1−r)^(t−s).

For n prediction rows the zero-discount partition restricted to the M
retained rows is a Chinese restaurant with the **original** θ=n.
Colouring tables independently by q gives probability
∏_h(θq_h) rising m_h divided by (θ) rising M for a specified sequence of
colours. It follows by summing old-table and new-table weights within
each colour. Conditional on the colours, partitions within each colour
are independent restaurants at concentration α_h=θq_h. The input to the
prediction recursion is one polynomial per key with multiplicity k,

D_h(m) = choose(k,m) (α_h rising m) / α_h^m.

Pool all keys appearing once in U into one binomial polynomial. In this
pool retained rows always have different colours. Multiply D factors.
At total M apply the terminal factor

θ^M / (θ rising M) × Σ_s T_s B(1+s+M,1+t−s+n−M) / Z_T.

At fixed retention substitute 2^(−n) for the training-conditioned
integral. Summing gives the U evidence ratio. Restore Σ log Q(X) for
absolute log evidence. Carry the first two moments of r by shifting the
first beta parameter by one or two without shifting the normalizer.
Report moments for T alone and T plus U. This is inference for a
cohort-level rate with known training partition and fixed dictionary.

## Co-reference without enumerating partitions

For fixed m_h and M, D=θ+M. Within a colour with k reports select m
retained positions uniformly. For a retained endpoint the expected
size of its table is A_h=1+(m_h−1)/(1+α_h). Let
J_h=m_h(m_h−1)/(1+α_h). For the singleton pool use A=1 and J=0.

1. Two retained rows link with probability 1/(1+α_h) for the same
   colour and zero otherwise. The same-colour opposite tail is
   α_h/(1+α_h). Distinct members of the singleton pool never share a colour.
2. A retained h and a fresh row link with probability A_h/D.
3. Two fresh rows link with probability 1/(D+1)+(M+Σ_h J_h)/[D(D+1)].
   Seat the first fresh row. It either opens a table or joins a table
   selected by size. The sum of squared sizes averages to M+Σ_h J_h.

For one group use the hypergeometric probabilities of two, one and zero
retentions. For distinct groups multiply the two conditional proportions.
Only a same-colour retained pair can have a near-one probability. Form
its separation term directly. Compute all other separations by complements
of probabilities bounded away from one. Both tails must remain positive.
No clipping of probabilities or losses.

Eliminate counts by backward log-sum-exp on cumulative retained count,
then use the normalized count transitions. Carry suffix conditional
means of 1/D, 1/[D(D+1)] and 1/(D+1)+(M+Σ_future J_h)/[D(D+1)]. Propagate
prefix probability and its past J sum. To correlate a past group with
each subsequent group also propagate prefix mass times its fresh
proportion, that value times past J, and prefix mass times its retained
proportion times A. No independence approximation between counts.
Use bounded group-pair output, not a row matrix in a production engine.
No diagnostic status on a simulation is overridden by this exact law.

## Limits and checks

Use a private Rust research solver and closed JSON bridge only. Admit
the exact version and profile above, positive finite key masses (at
least 1e−200, joint distinct-key sum at most one up to 1e−12 rounding),
canonical compact indices, verified T labels, 2–512 rows each in T and
U. Treat external counts, labels and Q as unverified. Keep all raw
observations inside the host. Require explicit capped work and memory,
periodic cancellation, finite intermediates, 16 MiB input and 32 MiB
output limits. No persistence, provider, default or publication path.
Count exponentials lost in log-sums and normalized weights. Refuse nonfinite
values or a lost required tail. Test quota boundaries, malformed payloads,
permutations, missing, empty, Unicode, unseen and saturated keys.

Independently sum normalized finite emission laws, latent states and
canonical partitions through eight rows under both rate treatments.
Check both tails, evidence ratios, r moments and normalizations with
strict absolute error below 1e−10. Include mixtures of singleton and
repeated keys and training groups with discordant reports. Check repeated
novel keys with tiny masses separately, including a positive opposite tail
below machine epsilon. Stop the study on any failed gate.

## Fixed evaluation

Rebuild the two controls (training prevalence and full two-field Splink
on each of the three frame types where available, with losses and
intervals for each) from the frozen F4 splits. Compare point scores and
intervals to the pinned F4 archive at 1e−10. Use all original admissible
pairs, including retrieved and unretrieved pairs, with the exact F4
streams, 2,000 paired fixed-fit entity bootstrap resamples and published
component assumptions. Report both losses, calibration, average precision,
novelty, agreement counts by truth, fitted rates and exact pair estimates
in aggregate only. Report (3,3) minus (1,1), (3,0) and (0,3), and (6,6)
minus (3,3) within each rate treatment. Compare each integrated fit with
its fixed counterpart and all fits with Splink including 2% and 5%
contrasts. No winner selection. These frames are descriptive. No tuning
on U or reuse of validation labels. An incomplete frame or invalid score
withholds any claim. All outputs abstain. No decision or risk claim.

## Binding review conditions

Follow the [mathematical](MathKey.md) and [boundary](SecurityKey.md)
reviews. The authorized host assigns dense key indices in order of first
occurrence in T followed by U, supplies one mass per key and canonical
T partition labels. A mass vector can omit keys outside both rosters.
Its sum must respect the simplex even when the T and U supports are
disjoint. The host alone restores complete Q factors. The bridge
accepts one of two named rate laws and a closed selection. No U labels,
arbitrary claims, raw strings, alternate masks or file handles enter it.
Only grouped tails for groups of at least two rows or two distinct
groups are needed. Group singleton keys last. If exactly one singleton
exists, its self-pair is not an event and must be absent. Zero marks
have zero retained-size contribution. Always compute the within-key
retained separation term directly. Verify both log tails on rare cases.
Use centered log sums throughout. Report counts of underflowed exponential
and forward weights, without a blanket numerical-accuracy claim.

For T and U lengths t,n in [2,512], reserve work units
64(t+n+1)² + 64(n+1)³ and bytes 1,048,576 + 512(n+1)² + 128(t+n+1)
before elimination. Admission limits are 10¹⁰ units and 256 MiB. The
first term covers training convolution and beta evaluation. The cubic
term includes at most n earlier-group passes over (n+1) times the sum
of (k+1), at most 2n(n+1) count transitions per pass. The live arrays
contain backward summaries and transitions, a triangular answer and
linear work vectors. Reservations cover the solver only. The bounded
wire, Python copies, process RSS, host provenance and cancellation are
separate. Poll throughout, including inside the earlier-group passes.

Use two bootstrap calls, each with a common prevalence and Splink
control plus the five rate-specific arms. Require matching controls
across the two sets of draws before any cross-rate contrast. Record
refusals without substituting a fit. The earlier full-precision
diagnostic vetoes are untouched.

Group repeated U keys in compact dictionary order followed by the
singleton pool. Emit lexicographically sorted group pairs i≤j, omitting
a diagonal only for a group of size one. Require all 43 contrasts,
2,000 valid draws and matching repeated controls to 1e−10. Distinguish
normalized, exponential and product underflows. Keep all linked-pair
counts inside aggregate diagnostics. No annotation or key in exports.

## Pre-scoring correction at 507ab93

The [independent partition sum and saturation check](https://app.buildbuddy.io/invocation/a44803e3-da8c-4e62-960d-bae04d625bd6)
rejected the original expression for two fresh rows before any K1 frame
was scored. It omitted M, the diagonal of the sum of squared sizes.
The expressions above now include M once at the terminal count. The
first fresh row opens a new table with weight θ or joins a table of
size b with weight b. The second can join that table with weight 1 or
b+1 respectively. The numerator is θ+Σ b(b+1) = D+M+Σ b(b−1).
When M=1 this gives 1/(θ+1). The earlier expression gave 1/(θ+2). The correction
does not change the declared model, frame, bootstrap, priors or gates.
The [mathematical correction](MathKeyCorrection.md) supersedes the
two-fresh-row calculation in the original review.
