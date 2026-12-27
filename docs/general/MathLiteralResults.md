# Independent L1 implementation review

I reviewed `e6b1838..3db7836c9e4406dfea247b34ef357c5ec5316139` against LiteralProtocol and the binding prior review. I read [lit6a](https://app.buildbuddy.io/invocation/1563803a-1d61-4f63-ae19-40857f2250ad) with four passing targets on the earlier implementation and [panels6a](https://app.buildbuddy.io/invocation/8ec3c943-10b4-4f12-889e-918cfb8455bf) with seven passing targets including five unit tests and six panel runs on the reviewed supplement. These are targeted engineering checks.

**Decision.** Accept as descriptive negative evidence with abstention. Withhold the threshold-one risk coverage rows described below. No evidence supports promotion, publication, convergence or a ranking of the exact posteriors.

## Law and estimates

The training alphabet includes stop on short observed reports and distinguishes absent fields from empty reports. Per-field sparse counters apply the integrated concentration-one Dirichlet ratio after removal, with unit relative birth factor. A single centered dummy state retains the reference offsets. Exact scores include the adjustment once. The direct oracle uses ordered rising factorial products, the normalized M-EP prior and an independent enumeration. It checks log evidence, masses, both tails and the iid prior probability 1/(n+1), including reversed and entirely missing rosters. That constant is an analytic control. The finite Gibbs estimates for iid may vary across queries through simulation noise alone.

Both endpoint conditionals use the active scenario after removal and before sampling. The modal complement is summed separately. Nonmodal complements contain the mode. Monitoring consumes no extra random draw and each retained sweep contributes one half per orientation. The replay and mean checks exercise that identity. The same seeded sorted sample is used across the panel methods. v1 supplies conditional means without side traces. The old binary, structural and gap vetoes remain active. Passing side counts below refer to 64 correlated trace series for 32 pairs, never to independent trials.

## Observations

| Panel | Urn conditional log-loss | iid conditional | Splink | Urn Brier | Urn slope | Passing sides |
|---|---:|---:|---:|---:|---:|---:|
| Spend | .031651 | .006305 | .003129 | .006029 | .400 | 4 |
| Restaurant | .004998 | .004099 | .000621 | .000833 | .608 | 36 |
| Cora | .118844 | .069800 | .013787 | .025103 | .525 | 0 |
| Abt–Buy | .113490 | .026501 | .025581 | .024866 | .316 | 8 |
| Amazon–Google | .037019 | .017804 | .017008 | .006642 | .361 | 6 |
| DBLP–ACM | .041188 | .023793 | .002987 | .008423 | .891 | 0 |

All six empirical urn log-losses are infinite. All 24 binary and structural screens are indeterminate. On every panel the maximum conditional chain gap for the urn exceeds .99999. Finite conditional scores do not resolve this extreme disagreement. The paired fixed-fit 95% log-loss intervals for urn minus Splink lie above zero throughout. Against iid, Restaurant spans zero. These intervals resample entities while conditioning on particular fitted predictions and trajectories. They cannot bound the error from unexplored modes. The supplied paired contrasts cover conditional models. To quantify a within-law change of estimator, difference conditional and empirical columns on the same resamples and withhold nonfinite contrasts.

## Correction and precision limits

- `evaluation.py:192–195` accepts a rounded one even when the opposite tail is positive. This produces spurious threshold-one coverage of 2/13,530 for Cora v2 conditional and 1/65,095 for DBLP–ACM urn conditional. Require a zero opposite tail at this endpoint and test both directions. The proper scores above use the two separate tails.
- The inverse categorical draw uses a 53-bit grid. Two matching unseen prefixes with very small base masses can yield separation probabilities far below its resolution. A representable conditional tail does not guarantee a transition can be sampled at that frequency. Do not claim exact extreme-event sampling. This review cannot attribute chain disagreement to rounding alone.
- Reuse of seen panels, the three-scalar projection, and a control with no observation information about identity limit interpretation. Comparisons against finite v2 also change the representation. All six outputs explicitly abstain and deny eligibility and publication.
