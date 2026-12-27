# X3 — Integrating both endpoints of a co-reference query

Prospective protocol after b14657e. Keep every earlier result and gate.
The [original screen](Protocol.md) can be indeterminate even when the
error of one pair estimate is small. A binary inclusive quantile indicator
may be constant by construction. Do not repair, jitter or remove it.
Study a separate estimator on the same saved partitions. Preserve the
ordinary estimate, the within-sweep one-row conditional estimator, all
diagnostics and abstention. This is post-processing, with no change of
sampler, observation law, selection, prior, decisions or receipts.

[Conditional Monte Carlo](https://www.sciencedirect.com/science/article/pii/S0378375899000798)
and [diagnostics for entity resolution](https://www.annualreviews.org/content/journals/10.1146/annurev-statistics-040522-114848)
motivate the comparison. The following calculation conditions on a
restriction of the saved partition, independent of any kernel's auxiliary
state or scan order. It estimates the posterior pair probability. At
stationarity the tower property gives the same expectation as the binary
indicator, and total variance bounds its one-draw variance. Neither fact
orders the serial covariance sums for these five kernels. Measure actual
errors, including cases where conditioning is worse.

## Two-row conditional

For each retained partition on the full roster and each query i<j, erase
only the assignments of i and j, dropping empty blocks. Keep the two
reports, observation times, masks, sources and every earlier constraint of
the typed finite observation law. Never reduce n when evaluating the prior.
Sum over both assignments, every latent state and the common scenario.
No guide or retrieval filter limits this sum. The design accepts only the
exchangeable product laws in [X1](SubsetProtocol.md), with positive joint
mass on every partition.

Use its notation g_t(B) = b_t(B) for the centered likelihood of one
nonempty block times its join factors, V(k) for the product of k birth
rates. For scenario t, initialize (A,X,Y,S,D)=(1,0,0,0,0). After a set
of reduced blocks has been processed, the five entries are their total
weights with neither endpoint, only i, only j, both together or both
apart assigned to those blocks. At a new block B, write g, x, y, z
for g_t evaluated on B, B+i, B+j, B+i+j. Update simultaneously

    A' = A g
    X' = X g + A x
    Y' = Y g + A y
    S' = S g + A z
    D' = D g + X y + Y x

For k remaining blocks and u, v, w the analogous factors on {i}, {j}
and {i,j}, the two disjoint masses are

    P_t = V(k) S + V(k+1) A w
    Q_t = V(k) D + V(k+1) (X v + Y u) + V(k+2) A u v

For k=0 only the two all-new terms remain. There is one unordered pair
of new singleton blocks. There is no factor of two. Each completion has
one restriction and one placement pattern, so each appears once.
Multiply P_t and Q_t separately by the shared scenario weight and sum
before dividing both by the combined total. The omitted row offsets
are common across placements and scenarios. Never average conditional
probabilities with the original scenario probabilities. Never infer
the second tail by subtraction.

## Implementation and limits

A separate private Rust operation and general_pair_condition_v1 Python
binding accept a typed projection, explicit prior selection, canonical
full-roster draws with repetitions in their original order, sorted unique
upper triangle queries, work and bytes. The host is responsible for
preauthorization, pinning the exact projection, sampling design, full
roster and draw order and protecting all projections and responses. No
claim that caller-supplied draws are authentic or stationary. No weights,
raw tables, extra edges, parameter or identity labels, decisions, receipts
or materialization. A named closed request must pass the existing bounded
decoder, with no positional top-level encoding. Return private origin,
publishable false, abstain true, both tails in draw-major query order
and deterministic charges. Cap the response at 32 MiB on both passes.
Reject all invalid input, lost tails, exceeded limits and cancellation
without partial results. The solver is independent of the wire and the
separately bounded compiler.

For n=2..864, h=1..64 states, t=1..4 scenarios, d=1..8192 draws and
q=1..66 queries, reserve additionally d q ≤ 300,000 and d n ≤ 1,000,000.
Write m=2^n up to n=12 and zero otherwise. The per-call solver reservation is

    work = 65536 + 128 m (n+1)(h+1)t
           + 128 d (q+1) (n+1) (h+1)t + 128 (n+q+d)
    bytes = 1048576 + 64 m (t+1) + 128 n (h+1)(t+1)
            + 32 d (n+1) + 128 d q + 4096 (n+q+t)

Refuse above 10^12 units or 512 MiB or either caller ceiling. Validate
dimensions before allocation and perform checked budget arithmetic.
Poll cancellation through validation, compilation, factor setup,
per draw and query, long row or block passes and release. No dense
roster-by-roster matrix. Use the existing X1 positive factor cache and
envelope through twelve rows. Products in each recurrence term represent
disjoint partial blocks. The X1 envelope bounds absolute log weights
by 280 before summation. No more than n²+n+2 extensions per scenario.
For larger rosters rebuild the block state from the other rows in
O(n h) per query and scenario. Work in log space including across
scenarios, with an explicit structural zero. Accumulate centered row
contributions once per reduced block. Evaluate the four log block sums
with their own maxima. Check finite intermediate values, reject each
nonrepresentable final tail and inconsistent unit totals. No universal
rounding claim. Inspect numerical constancy separately. No production
or large population claim.

## Independent checks before sampling

At n=2 through 8 reuse the independent X1 oracle inputs and probability
products, all five settings of methods.PRIORS and every canonical world.
Group full worlds by the partition restricted to the other n−2 records.
For each query compare both conditional tails in every group, the
averages under the exact law, and the total variance identity including
the within-group Bernoulli term. Strict absolute error below 1e-10.
Include an uninformative 12 and 13 row transition test against full
insertion enumeration, an informative larger case with multiple sources,
masks and scenarios against independently enumerated placements, common
offsets and row permutations. Exercise near-zero positive tails and
dominant mass, both limits, malformed wire, resource refusal and
cancellation. Run on pinned Linux BuildBuddy without test-result reuse.
The empirical comparisons below require successful oracle checks.

## Simulation

Generate 100 independent complete 12-record populations with
subset_study.design and namespace 20270103/X3. Keep the X1 target, seeds
derived in that namespace, all 66 queries, five methods, four chains,
512 warmup and 1,024 retained draws each, first eight critical monitors.
Evaluate the three estimators on exactly the same runs, with X1 exact
masses for each known projection. Never fit to truth. Record absolute
error, squared error, worst pair, zero tails, proper scores, convergence
and elapsed time. Compare per-roster mean squared errors for both-endpoint
minus empirical and both-endpoint minus within-sweep, including improved,
unchanged and worsened populations. Give paired 95% percentile intervals
over 2,000 resamples of whole rosters with NumPy seed 20270103. Keep
the original diagnostic screen on every run. On the new estimator apply
posterior.trace to each side separately, including rank and folded
split R-hat <1.01, both ESS ≥400, MCSE ≤.01 for the critical pairs or
≤.025 otherwise, and interchain range ≤.10. Retain all undefined or
constant failures. Flag any chain half with range ≤1e-10 separately as
numerically unresolved for this diagnostic. Report the number of pairs
with both sides passing, including how often |error| exceeds twice the
estimated mean MCSE when defined. No confidence guarantee from this
heuristic or reclassification of the historical gate.

## Public controls

Replay all six frozen L1 panels using only their original typed v2
projection, identical full roster, collapsed chains, seed and 32
monitors (first eight critical). Confirm the original empirical and
within-sweep scores on all queries, and compare the three estimators
on those 32 monitors only. Count gaps, constant components, zero tails
and estimator differences. Keep every arithmetic refusal as indeterminate.
No representative calibration or posterior accuracy claim on those
monitors. No panel or model choice based on the results. Only sanitized
aggregates may leave the worker. All earlier experimental vetoes, zero
accepted coverage and the policy of abstention remain.

## Binding clarifications before implementation

Adopt [math review](MathPairCondition.md) and [boundary review](SecurityPairCondition.md).
Use draw order then query order without sorting draws. Traverse reduced
blocks by first surviving row so the result depends only on the restriction.
There are k²+2k+2 completions. In log space use the common g factor of
each reduced block to scale the four contributions and restore all those
factors before summing scenarios. Normalize the final two masses via
their common maximum. Check both tails are positive normal numbers at
most one and their sum differs from one by strictly less than 1e-10.
Test rare positive tails with relative or log error as well. Limit the
absolute sum of worst centered row widths to 131,072 on the larger route.
Reject arithmetic outside the envelope, retaining that panel as a refusal.

Use a 1e-14 absolute band for numerical ties of per-roster MSE differences.
All methods and both contrasts share the same 2,000 resampled rosters.
Count defined positive mean MCSEs and twice-MCSE exceedances for each
side, distinguishing both-side successes. A near-constant half with
range ≤1e-10 vetoes a side for X3. Keep the 32 L1 monitors, seed 20261228,
128 warmup and 256 saved sweeps per chain, in the same order as L1.
No splitting of populations. Only the X3 synthetic experiment uses 66
queries per draw. Evaluate one run at a time in each of at most three
independent workers. Discard all caller-visible traces after summarizing.
No extra privileges or changes to the earlier diagnostics.
