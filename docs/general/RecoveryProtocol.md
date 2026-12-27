# Supplement H1 — recovery from noisy reports with verified groups

Pre-registration after G1. Keep M1–M4 and all refusals. Here labels certify
training co-membership only. No known attributes, error flags, validation
fits, changes to the partition prior or private output privileges. This
is a normalized scientific reference in the pinned NumPy and SciPy harness.
It tests identifiability afforded by a collection design. No new Rust
production interface, general population or real-world performance claim.

## Model

An entity has two balanced binary attributes U,V in {-1,+1}.
P(U=u,V=v)=(1+rho u v)/4. Source s reports (U E_s, V F_s).
Signs E_s and an independent replacement G_s have expectation a_s.
With probability eta the second sign F_s is E_s, else G_s.
Different sources and entities have independent errors given the parameters.
All a_s, rho and eta are interior to (0,1). This orientation is an
assumption about the sources. The estimands are three error probabilities
(1-a_s)/2, latent equality (1+rho)/2 and common-error probability eta.
The last is a mixture weight, distinct from the chance that the two errors
are equal. Missing fields are fixed by design. Never infer MCAR or MNAR
from this design.

Use five independent collections with no entity repeated across them.
For the first three, observe only field one in a verified pair of sources
01, 02 or 12 respectively. For the fourth observe field one of source 0
and field two of source 1 on a verified group. For the fifth observe
both fields of source 0. Each resulting pair has balanced margins, so
the equality count is sufficient. Its probability is p_j=(1+c_j)/2 with

    c = (a0 a1, a0 a2, a1 a2, rho a0 a1, rho (a0² + eta (1-a0²))).

Invert by a0=sqrt(c0 c1/c2), a1=c0/a0, a2=c1/a0, rho=c3/c0
and eta=(c4/rho-a0²)/(1-a0²). A missing study, boundary, invalid
orientation or inconsistent input cannot justify this inversion. Include
two explicit observationally equivalent settings when source 2 is absent.
Use exact distribution checks by independent summation over latent values
and error signs, including the probability of both possible equality outcomes.

## Learning and prediction

Use the uniform prior in the five observable agreement probabilities,
conditioned on an admissible inverse. It is not uniform on physical effects.
Combine each count with a Beta(1,1) prior, independently propose from
the five updated Beta laws, reject inadmissible inverses, and retain the
first 8192 valid draws from 16384 proposals per replicate. A shortage
withholds the replicate and prevents a pass. These are iid rejection
draws with finite simulation error, not MCMC. Never project to a boundary.
Compare the two halves of the accepted draws for mean and endpoint stability.

Hold out fresh entities observed completely by sources 0 and 1. Predict
the 16 ordered four-bit cells by averaging the normalized cell masses
over parameter draws. Also predict the four marginal positive rates and
the two separate within-source joint tables. Report mean total variation
against truth and observed frequencies. As a check on propagation, use
two additional independent entities, one report each from sources 0 and
1, with source 1 randomly permuted. Under this stated collection design
the two bijections have equal prior mass. Multiply the two cell likelihoods
*inside* each parameter draw, average over draws and then normalize over
bijections. Compare both marginal tails with plug-in posterior means and
the known law, recording Brier and log-loss for the true permutation.
Do not score a document twice or use this diagnostic as a new M1 result.

## Frozen design

Run 1000 independent replicates. Each collection has 2048 training
entities. Reserve 2048 independent validation entities for prediction
checks per replicate and a separate two-entity test. Use NumPy default_rng
with SeedSequence entropy [20261230, replicate, purpose], replicate
0 through 999, purpose 0 to 4 for the five training collections, 5 for
posterior simulation, 6 for validation and 7 for test. Simulate the signs
explicitly. Fix a=(0.8,0.7,0.6), rho=0.7 and eta=0.45.
Use equal-tailed 95% intervals, NumPy linear interpolation. Require
90–98% coverage per parameter and median absolute bias divided by the
across-replicate sample SD of each posterior mean below 0.15. Keep the
per-parameter standardized biases as well. A zero denominator or an
incomplete batch is indeterminate. Validate normalization, inversion,
agreement law, both assignment tails and cell moments to absolute
error below 1e-10 on fixed small fixtures. Rejection, loss of a source
or failure of any threshold cannot authorize a merge, model promotion
or any general claim about the full likelihood.

## Binding clarifications

Adopt the [mathematical](MathRecovery.md) and [boundary](SecurityRecovery.md)
reviews. The bias statistic is the median of the five values
|mean of replicate posterior means − truth| / sample SD of replicate
posterior means (ddof 1). The plug-in uses means in physical coordinates.
Restrict learning inputs to five agreement counts with verified denominators.
Reject invalid training designs, including missing counts. Reject individual
Beta proposals outside the feasible inverse, without clipping. A batch
shortage retains its acceptance count and withholds qualification of the
whole batch. Report per-parameter coverage and maximum absolute half-sample
differences of posterior means and both endpoints.

For the report signs x,y from source zero and z,w from source one, write
b_s = a_s² + eta (1 − a_s²). The 16 ordered cell probabilities are

    [1 + rho (b0 xy + b1 zw) + a0 a1 (xz + yw)
       + rho a0 a1 (xw + yz) + b0 b1 xyzw] / 16.

This is the expansion of the four binary event indicators. Odd moments
vanish by sign symmetry. Validate the formula against direct enumeration
including identity and reversed assignments. Realize the error mixture
by drawing both independent signs and the switch for each reported row.
When losing source 2, the nonidentification example concerns training only.
Do not recycle validation or test reports to identify a missing parameter.
