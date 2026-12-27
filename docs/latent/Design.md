# Generative evidence and posterior reliability

Research contract based on [44f3a0a](../v3/Qualification.md). Fix the
population, sources, missingness mask, representation, parameters and
partition prior before inference. No provider, production default,
approval, retry or publication semantics change. The new route has no
journal port. Its input must already be an authorized projection.

## Different scientific objects

* A **generative likelihood** integrates a normalized observation channel
  over latent attributes. It defines a probability on encoded observations
  conditional on the mask and sources. It makes no claim to model raw text.
* A **pair composite** multiplies comparison factors across pairs. Reuse
  of an endpoint can repeat information. The historical raw joint-bin
  score is a composite energy. It is not necessarily a calibrated
  composite likelihood, much less evidence for comparing model families.
* A **tempered** composite scales log contributions. The two
  [endpoint budgets](../v3/Population.md#evidence-studies) redistribute
  positive energy. Each specifies a different target, even under identical
  retrieval. None is a numerical fix for another target.
* The **partition prior** is selected independently from the existing
  registry. Hold M-EP fixed for the comparisons. Changing the sampler
  cannot change its parameters or the evidence model.

Poor mixing is consistent with strong interacting factors. The earlier
chain gaps do not establish that evidence dependence caused them.

## Categorical redraw v1

For field f and block B let Y be uniform on K categories. Independently
given Y, row i from source s copies Y with probability 1−e_sf and
redraws uniformly with probability e_sf. A redraw can reproduce Y.
Different fields are independent given the partition. Missing fields are
integrated out conditional on an ignorable mask. Parameters are fixed,
without hyperpriors. Require positive bounded redraw probabilities.
This is a simplified channel motivated by
[Marchant, Rubinstein and Steorts](https://arxiv.org/abs/2301.02962).
It differs from their distortion model and hyperprior specification.

For observed entries only, write

    L_f(B) = (1/K) Σ_y ∏_{i in B} [e_i/K + (1−e_i) 1(x_i=y)]
    t_y = Σ_{i:x_i=y} log(1 + K(1−e_i)/e_i)
    Z = (1/K) Σ_y exp(t_y)
    L_f(B) / ∏_{i in B} (1/K) = Z ∏_i e_i
    p(x_i | B) / (1/K) = e_i + (1−e_i) exp(t_{x_i}) / Z

The predictive uses the block **after removing i**. A singleton has
relative likelihood one. Integrating a shared Y once couples all rows,
including pairs without a candidate edge. Normalize over partitions
after multiplying the prior and all block likelihoods. Keep log scores
relative to independent singletons, never normalize over sampled states.
Three exact copies do not supply three independent pair likelihoods.

## Inference comparisons

Use the same observed channels, parameter pin, prior and schedule across
samplers. Standard auxiliary Gibbs retains Y for every occupied block,
integrates a singleton birth and samples its attributes on creation.
Partially collapsed Gibbs integrates a fixed subset of fields for all
updates. It never conditions later updates on discarded attributes.
Fully collapsed Gibbs integrates every Y. Compare both against a
split–merge mixture on that same marginal target.

For ordered anchors drawn independently of the current partition, merge
different blocks deterministically. Split a common block by putting one
anchor on each side and independently assigning its other m−2 members
with fair coins. The logarithmic Hastings correction is +(m−2) log 2
for a split and its negative for a merge. Include a global proposal
component even when proposing by noisy agreement. Agreement affects
computation only. Compare a pure uniform anchor control. No graph cut,
second observation of the key or restriction on identities is allowed.
This baseline is simpler than [Jain and Neal](https://doi.org/10.1198/1061860043001).

[d-blink](https://arxiv.org/abs/1909.06039) motivates integrating
uncertainty about blocking. Our first experiment marginalizes a random
choice of proposal neighborhoods through the transition kernel. It is
not d-blink's distributed latent blocking model. A selection mechanism
informative beyond observed fields would need its own observation law.
Parallel tempering would need a temperature ladder and round-trip
diagnostics. Sequential Monte Carlo would need a sequence of targets
correcting the size-dependent M-EP prior and measuring ancestor loss.
Neither is required for the initial matched-kernel comparison.

## Qualification plan

Check normalization, missingness, source variation and stationary
marginals against small exhaustive oracles before comparing panels.
Use the same M-EP prior in a separate finite variational approximation
to the infinite stick representation, following the distinction between
posterior and prior truncation in [Beraha and Favaro](https://arxiv.org/abs/2507.18101).
Assess bias against enumeration, evaluate full-batch and stochastic
updates separately, and do not infer convergence from an ELBO alone.

Use dispersed chains, split rank and folded R-hat, bulk and tail ESS,
MCSE and direct co-reference checks, following
[Vehtari et al.](https://arxiv.org/abs/1903.08008) and the
[entity-resolution diagnostics review](https://doi.org/10.1146/annurev-statistics-040522-114848).
Treat degenerate diagnostics as indeterminate. Use the census and
entity bootstrap separately from Monte Carlo error. Preserve abstention,
including under seemingly competitive predictive loss. No promotion.
