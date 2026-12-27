# I2 · Why exact inference cannot rescue the original finite v2 profile

**The original v2 marginal forecasts cannot meet the Brier target on
Spend, Restaurant, Cora or DBLP–ACM, even with exact inference.**
Their optimistic lower bounds exceed 1.05 times the corresponding
two-field Splink losses. On Restaurant, Cora and DBLP–ACM the same
holds for log-loss. These are pointwise impossibility results on the
existing evaluation frames under the published-component assumptions.
Keep the model unqualified and all decisions abstaining.

[Prospective design](CollisionProtocol.md) · [Frozen public aggregates](supplements/general_collision.jsonl) ·
[Mathematical review](MathCollisionResults.md) · [Boundary review](SecurityCollisionResults.md)

## Why matching observations can still describe distinct entities

Spend has 504 rows and eight possible latent trajectories in this
experiment. Under M-EP(1,0) an additional entity receives one of these
eight values, which may coincide with another entity's value. Conditional
on a fixed scenario and common trajectory h, two records still have
co-reference probability 1/(1+504πₕ). The observations only inform
the allocation and scenario. They supply no evidence that separates
two entities once their shared latent trajectory is known.

Even the rarest available trajectory has concentration 44.069 on Spend.
Giving every true pair this trajectory with certainty would still leave
its probability of identity below 2.22%. Giving every negative pair
probability zero as well yields a Brier floor of 0.000664, versus
0.000362 for Splink. The hypothetical forecaster already knows which
queries are positive. Real inference under the same law cannot beat it.

## Fixed-frame results

| Panel | Links / queries | Link upper bound | Brier floor | Splink Brier | Log-loss floor | Splink log-loss |
|---|---:|---:|---:|---:|---:|---:|
| Spend | 88 / 126,756 | 2.219% | .000664 | .000362 | .002644 | .003129 |
| Restaurant | 43 / 126,756 | 2.219% | .000324 | .000100 | .001292 | .000621 |
| Cora | 169 / 13,530 | 3.350% | .011668 | .002186 | .042423 | .013787 |
| Abt–Buy | 257 / 65,280 | 2.189% | .003766 | .003899 | .015046 | .025581 |
| Amazon–Google | 138 / 54,300 | 2.185% | .002432 | .002423 | .009717 | .017008 |
| DBLP–ACM | 228 / 65,095 | 2.185% | .003351 | .000376 | .013392 | .002987 |

The threshold comparisons at 2% and 5% give the same exclusions.
All 14 excluded contrasts out of 24 also have positive lower percentile
endpoints across 2,000 paired entity resamples each. For Spend the
Brier floor minus 1.05 times the control is .000284 with pointwise
95% interval [.000125, .000451]. The ten other contrasts remain
inconclusive. For example, the Amazon–Google floor exceeds the unscaled
Splink Brier score but falls within the 2% margin. The lower bound
does not say whether any achievable forecast meets it.

These are fixed-model resamples, conditional on the published entity
components and sources. Cross-file components assume no additional
within-file links. Test truth enters evaluation and bootstrap accounting.
The original training folds, channels and parameter grid are unchanged.
The historical files record the support audit and scenario weights.
We reconstructed all trajectory probabilities from training and checked
each against the two analytical exponential tilts. The prior has four
states for Cora and eight for every other frame. The complete historical
vectors themselves were not stored.

The ceiling is specific to this combination of θ, discrete support and
the absence of extra within-block evidence. It does not exclude other
M-EP observation models. Increasing the number of uninformative copies
of a state would loosen the bound without improving the posterior.
Nothing in this experiment supports changing θ or a reported probability
after inspecting test outcomes. Sampling frequencies may exceed the
ceiling by chance. Neither that event nor a different sampler resolves
the structural limitation. The [L1 orbit bound](OrbitResults.md) addresses
a different model. No domain-wide simultaneous result follows here.

## Reproduction

The [missing-module test](https://app.buildbuddy.io/invocation/110d01ee-2e8f-4332-a780-c243bddf9021)
failed on a test overlay at f5bcf06. The [completed study](https://app.buildbuddy.io/invocation/9fe6880c-d9f9-4706-a482-22ebfb7e67ba)
passed 4/4 at `999e5d130a25c4168434eb059ed313308ed21ada`.
All 728 tracked paths and modes matched tree
`fd2e690c57b4b6f28bef5cf2a8d9bed9b11d8997`. The external inputs
matched the 177 GOL pins and one Galadril schema. Follow the
[BuildBuddy procedure](Implementation.md) with five jobs and no
test-result reuse.

```text
//:general_collision_tests //:general_collision
//:general_independent_oracle //:supplement_evidence
```

The reviewed run used a three-CPU Linux worker. It provides the
scientific aggregates, without a reference hardware claim.
A [second run on the reference guest](https://app.buildbuddy.io/invocation/6dacce06-d336-4349-ac3d-d8a0d2305d2f)
at `bb4a5c37fd0f54d919df99b56633d1df74f6c548` executed
`//:general_collision`, `//:general_collision_tests` and the augmented
`//:supplement_evidence` with five jobs. All three passed. The second
worker verified 8 CPUs and 32 GiB. The six panel objects including all
intervals were identical. The panel study took 22.60 seconds and peak
RSS was 443,040 KiB. This timing includes data preparation and scoring
and excludes tool installation, build and queue time.
