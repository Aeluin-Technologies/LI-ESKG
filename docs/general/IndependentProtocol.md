# I1 · Direct independent simulation of finite shared-scenario posteriors

Prospective addendum to [the v2 protocol](Protocol.md). No training, new
registry entry, change to a threshold, endpoint, decision, release rule or
production path. Test whether a direct posterior reference can separate
Monte Carlo error from likelihood error on the **existing** model. Every
result is private, requires abstention and carries no publication authority.

## Identity and trajectory

Use the typed v2 projection and explicit registered zero-discount ep-v1
or mep-v1 at fixed roster size n. Set θ to the registered concentration
or n times the registered per-row concentration respectively. Hold θ fixed
throughout this calculation. No append claim for M-EP. For the shared
scenario s with prior weight w, let π be its finite trajectory law and
Lᵢₕ the joint probability of row i given trajectory h, including masks,
source and document effects. Rows are conditionally independent given the
scenario and block trajectories. This argument requires the existing
factorization, including sharing of one trajectory per block. It does
not apply to pair energies, nonzero discounts or cross-block constraints.

Write (a)ₘ for a rising factorial and αₕ = θπₕ. For a fixed allocation
of rows to trajectories, each compatible partition has prior mass

    ∏ blocks B [α_{h(B)} (|B|−1)!] / (θ)ₙ .

This is the ordinary Chinese restaurant construction followed by independent
trajectory draws for new tables. Summing over tables within each trajectory
gives ∏ₕ (αₕ)_{nₕ} / (θ)ₙ by induction. At each step the total birth
and join weight in that trajectory is αₕ plus its current occupancy.
Thus given the row trajectories, partitions within h are independent
restaurants with concentration αₕ. Equal trajectories alone do not link.

## Positive envelope

Introduce independent unit-rate Gamma variables xₕ of shape αₕ. The above
rising factorials are their moments. Expanding the product of linear forms
therefore gives the exact evidence by integrating, then summing over s,

    w × ∏ₕ Gamma(xₕ | αₕ, 1) × ∏ᵢ (Lᵢ·x) / (θ)ₙ .

Equivalently the normalized masses have a Dirichlet prior and the radius
after tilting has shape θ+n for a normalized π. Use the moment formula
directly. Keep the original floating point simplex as compiled.

For arbitrary positive zᵢ set Aᵢₕ = Lᵢₕ/zᵢ and bₕ = 1−∑ᵢ Aᵢₕ > 0.
By log r ≤ r−1 this integrand is bounded by

    Mₛ × ∏ₕ Gamma(xₕ | αₕ, rate bₕ),
    log Mₛ = log w + ∑ᵢ log zᵢ − n − ∑ₕ αₕ log bₕ − log (θ)ₙ .

Propose s proportional to Mₛ, draw independent x at these rates and accept
with log probability ∑ᵢ(log rᵢ + 1 − rᵢ), rᵢ = Aᵢ·x. Use log1p near 1.
The envelope includes the scenario weight once. Acceptance probability is
evidence divided by ∑ₛ Mₛ. Conditional on acceptance, draw each trajectory
independently with probabilities pᵢₕ = Aᵢₕ xₕ / rᵢ, then seat the restaurants.
Use the probability αₕ/(αₕ+k) of a new identity after k rows in h, otherwise
copy a uniformly selected previous row of h. Number identities globally
by appearance. For each query record both the sampled event and the
conditional means

    link = ∑ₕ pᵢₕ pⱼₕ / (1 + αₕ)
    separate = ∑ₕ pᵢₕ [pⱼₕ αₕ/(1 + αₕ) + ∑_{g ≠ h} pⱼg] .

This follows by exchangeability and restriction within h with fixed αₕ.
No subtraction from one, no decision on the basis of trajectory alone.
In real arithmetic with independent random inputs the accepted draws are
independent. The attempt ceiling only censors the run by the pattern of
acceptance, independent of the retained values. Numerical failures are
distinct and must be reported. No retrying under a different seed.

## Deterministic construction and boundaries

Use the existing per-row common log offsets and restore their sum in the
absolute log bound. Initialize vₕ=(θ+n)πₕ. Repeat 64 synchronous updates
vₕ ← αₕ + ∑ᵢ vₕ Lᵢₕ/(v·Lᵢ). Take zᵢ=v·Lᵢ and inflate all z in that
scenario by max(1, maxₕ ∑ᵢ Lᵢₕ/zᵢ divided by 0.999999).
Recompute and verify positive rates. Optimality or convergence of this
iteration is unnecessary. Never estimate an envelope from accepted points.

Rust owns the model, envelope, sampler, partitions, conditional tails and
limits. The private PyO3 adapter supplies unit-rate standard Gamma batches
via the locked NumPy default_rng with explicit seed, separate from the
existing Rust stream for uniform choices. Generate all scenario shapes for
each attempt in batches of at most 128. No caller-supplied code, Gamma
values or raw tables on the wire. The in-process trusted host must control
imports, RNG implementation, resources and permissions. Treat all outputs,
including attempt counts, private partitions and timing as sensitive.
No receipt, authentication, logging of row data, journal write or approval.

Preflight before typed compilation. Bound n to 2..4096, states to 16,
scenarios to 4, sorted unique upper-triangle queries to 1..66, draws to
1..4096, attempts to draws..131072. Accept θ in [0.25,100000], each
α at least 0.125, centered row logs in [−100,0], and representable
scenario proposal probabilities. Refuse nonpositive or nonfinite factors,
unresolved normalizers, failed tail checks, cancellation, insufficient
work or storage, malformed requests and exhausted attempts without partial
output. Charge the worst allowed supplied attempt count and all retained
draws before simulation. Bound solver payload by 512 MiB and work by
10¹² units, separate from the bounded codec and compilation, scientific
RNG internals and process RSS. Poll cancellation during setup, batches and
large loops. Roundoff, PRNG resolution, platform math and library versions
limit any numerical claim. No claim of exact physical randomness.

## Locked comparisons

1. Test the allocation identity by summing trajectory assignments through
   n=8 on two-source categorical controls with shared error, correlated
   trajectory probabilities, missing fields and two common scenarios.
   Compare absolute evidence, scenario probabilities, both pair tails
   against X1 and pairs against exhaustive Rust enumeration for each prior.
   Require absolute errors below 1e−10. Check the tangent algebra independently
   and compare the log envelope to Rust. Include a collision control and
   malformed, exhausted, unsupported and replay cases. Monte Carlo draws
   never count toward deterministic tolerance.
2. Use 100 new independent full n=12 rosters **per prior**, namespace
   20270105/I1, two binary fields, scenario weights (.35,.65), trajectory
   laws (.4,.1,.1,.4) and uniform, source parity, MCAR (.10,.20),
   source error pairs (.05,.10) and (.15,.20), common bad-row probability
   .05 or .30 by scenario, error (1+e)/2 on bad rows, uniform replacement.
   Generate by restaurant at θ=2 (DP) or θ=n (M-EP), one scenario per
   roster. Record all 66 queries, use observed first-field agrees only as
   guides. Vary only the sampler within each control. Compare X1 exact
   probabilities with the existing five methods (4 × 512 warmup + 1024
   retained per chain) and I1 (4096 draws, no warmup, 131072 attempt cap).
   Apply the frozen diagnostics to raw worlds, first four pairs critical,
   all others exploratory. For I1 the four contiguous groups are an audit
   only. Report errors on both tails, conditional and empirical MSE,
   Monte Carlo SEs, paired population bootstrap intervals (2000 resamples),
   gaps, resource use and all failures. Test raw event and scenario counts
   using exact binomial tails, failures before the final success using
   negative binomial tails at the analytical acceptance rate, and bounded
   conditional means using two-sided Hoeffding bounds. Bonferroni across
   200 × (66+2+1+66) tests at family level .05. Count both tails as one
   test for a complementary pair. No inference about model calibration
   from these implementation checks. No proposed actions.
3. Reuse scale.sample with 504, 864 and 4096 records under M-EP λ=1,
   16 fields and sources, 8000/8000/200000 indexed guides and the identical
   16 monitored pairs. Compare 4096 direct draws to indexed_collapsed with
   the existing four full chains on the same roster. No guide prunes support.
   Include preparation, indexing, compilation, sampling, diagnostics,
   process RSS, CPU and I/O on the reference BuildBuddy Linux guest.
   No large oracle or general speed claim. Keep historical vetoes, all
   indeterminate outcomes and no release. These are sampler controls,
   outside the frozen scientific acceptance matrix.

Background for the Dirichlet construction and table process is given by
[Taboga](https://new.statlect.com/probability-distributions/Dirichlet-distribution)
and [Sudderth, chapter 2](https://ics.uci.edu/~sudderth/papers/sudderthPhD.pdf#page=102).
The unit-rate primitive uses [NumPy standard_gamma](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_gamma.html).
The envelope and controls above require their own verification.

## Binding implementation details after the two prospective reviews

Read with [mathematical review](MathIndependent.md) and
[defensive review](SecurityIndependent.md). These details govern the run.

* With n rows, h states, t scenarios, q queries, d retained draws, a allowed
  attempts, charge work units
  65536 + 2048tnh + 32a(nh+th+64t) + 128d(tnh+nh+qh+64n)
  and solver bytes
  2097152 + 256tnh + 4096th + 16dn + 128d(q+1). Scratch is independent of a. Units budget
  dimension products, including rare-choice loops and scoring, not machine
  instructions. Limit wire input to 16 MiB and two-pass encoded output to
  128 MiB. Solver accounting excludes the compiler, codec, NumPy internals
  and process copies. Release each decoded run before the next.
* Use compensated column sums. Subtract an extra 1e−12 from each rate and
  subtract the resulting positive slack dotted with x from log acceptance,
  checking each slack in [0.5e−12,1.5e−12]. This is the same bound with
  the dominating linear term increased by slack. Require nonpositive
  residuals (roundoff up to 1e−14 per row maps to zero), normal positive
  factors, normalized sums within 1e−10 and summed worst centered row
  contrast per scenario below the v2 limit (8192 through n=8, else 131072)
  less 1e−6. Normalize the mixture in centered coordinates. Keep original
  trajectory masses. Sum other-state probabilities by prefix and suffix.
* Seed NumPy 2.3.5 default_rng with the request u64 and the Rust stream
  with that seed XOR 0x49315f554e49464d. Generate a rectangular unit-rate
  batch in attempt, scenario, state order with min(128, remaining cap)
  rows. Count proposals consumed through the last success separately from
  generated rows. Reject malformed or invalid batches. Use 53-bit digits,
  extending leading zeros before log U. Choose among positive masses by
  weighted reservoir replacement, comparing the smaller mass fraction
  against uniform digits with refinement on equality of leading digits.
  Limit both refinements to 21 digits and fail closed on ambiguity.
  Copy a previous row on the 53-bit grid (absolute rounding error at most
  2⁻⁵³ per boundary). No cumulative intervals lost for small categories.
  These are numerical controls, without a proof of PRNG independence.
* For study rosters derive a seed from the first eight SHA-256 bytes,
  big endian, of 20270105/I1/{dp,mep}/index/{population,sampler}.
  Use the same sampler seed for all methods, the existing scale seed
  on large fixtures and NumPy seed 20270105 for paired resampling by
  complete roster within each prior. Compute two-sided discrete p-values
  as twice the smaller inclusive tail capped at one. Use the link event
  and conditional link mean with a separate complementary-tail check.
  Count exhaustion (F ≥ a−d+1), numerical failures and missing checks,
  withhold qualification if any is missing and never reduce 27000.
  Emit only aggregate synthetic results, including observed failures,
  never rows or private draws. Scale conclusions concern indexed pairs
  on the specified fixtures only.
