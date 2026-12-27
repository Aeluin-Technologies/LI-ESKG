# Supplement D1 — separating prior misspecification from observation errors

Freeze before computation. Leave the original M1–M4 and L1 results and gates in
force. This experiment diagnoses the achievable gain from observing correlated
fields or distortions under two *declared* designs. No new registered prior,
model selection, deployment, materialization, provider or qualification waiver.

M1 controls 2 and 6 have eight shuffled observations from four independent
entities, one row from each of two sources per entity. For each control draw
1,000 new rosters from the identical generator with replicate numbers 0–999,
track exact and a new split design_test. Keep the original seed derivation
with that split. No fitting. Use known generator parameters, observed sources,
the three reported fields and the observed mask only. Keep the same all-pair
frame of 28 queries. No row identifier, truth, audited corruption flag or
reported result supplies a feature or a tuning signal.

Compare four distributions in a two by two design. First reproduce the
existing unrestricted M-EP(1,0) posterior by the exact v1 and typed Rust v2
paths. Then condition each law on exactly one occurrence per source in
every block. This event is justified here solely by the simulator. The
EPPF is constant across the 24 possible bijections. Compute restricted
masses from independent products of four integrated paired likelihoods
over the 64 possible true triples. Sum both tails over the 24 permutations.
Compare to the corresponding renormalized exact Rust world masses for
both channels using the equivalent independent typed law for v1. Check
absolute errors below 1e-10. No Gibbs step, approximation or sampling
uncertainty about the partition is needed on these rosters.

In control 2 the equality mixture for the first two latent fields has
weight .90. Other latent values are uniform. Each report redraws each
field with probability .05. In control 6 the latent distribution is uniform,
each row mixes .70 good and .30 bad regimes with independent per-field
redraw rates .05 and .525 respectively. Mix regimes after the product over
fields. Distinct rows have independent errors given the entity. The v1
contrast in 2 has independent uniform latent fields and the same redraw law.
In 6 it redraws independently at .1925. MCAR masks are ancillary in both
controls. Thus v2 under the restriction is the conditional truth under this
design, assuming the specified independent draws and uniform shuffle.

For each query let t denote its conditional truth and p a candidate
probability. Score both the realized outcome and the conditional expected
loss \(-t\log p-(1-t)\log(1-p)\) with separate opposing tails and zero
times log zero defined as zero. The last expression has minimum at p=t.
The risk difference is the Bernoulli KL divergence. This supplies a conditional
lower bound on expected pair log-loss under the stated information. Report
conditional and realized means, Brier and calibration on admissible cross-source
pairs, and paired 95% percentile intervals over 2,000 resamples of **whole**
eight-row rosters with NumPy seed [20261229, scenario]. Compare relative
gains 1−mean(v2)/mean(v1) separately within each prior. Also report the
oracle improvement over unrestricted v1 as a ceiling under the simulator.
A simultaneous change of prior and observation law does not measure a channel
gain. A bootstrap interval is not a proof about all populations. Keep the
10% criterion unchanged.

Separately archive the already implemented population-index/v1 worker's
four fixed retrieval panels, including both synthetic failures if reproduced.
Evaluate existing direct-link thresholds (99% real and 98% synthetic,
65% Spend and 85% Restaurant reduction). Report beside the original union
without regrading, new validation claims, selection or changes to Splink.

## Binding clarifications before execution

Adopt [mathematical](MathDesign.md) and [boundary](SecurityDesign.md)
conditions. Compute M1 comparisons on all 28 pairs. Retain the 12
same-source terms in all four losses. The conditional truth gives these
pairs zero positive probability. The 16 cross-source queries are a separate
calibration estimand. The oracle ceiling applies only to expected loss.
Check normalization, uniqueness, both tails and row and column sums. Reject
incomplete replicates, invalid losses or disagreements of at least 1e-10.
