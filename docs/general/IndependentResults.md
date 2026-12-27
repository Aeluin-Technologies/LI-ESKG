# I1 · Independent simulation under the finite v2 law

The [derivation](IndependentProtocol.md) separates the identity of a block
from the trajectory it emits. The new [Rust sampler](../../crates/li-inference/src/population/general/independent.rs)
uses a Gamma rejection envelope under explicit zero-discount DP and
M-EP with a fixed, finite support. It accepts typed projections through
a [private research adapter](../../python/src/independent.rs). The host
supplies NumPy 2.3.5 unit-rate draws. There is no API for supplied random
values or row likelihoods on this route. Scenario and trajectory choices,
the restaurant within each trajectory, the conditional estimates,
limits and abstention remain separate from any publication path.

**Decision.** Keep as an independent control for a specified target.
The gain on small controls concerns estimation of posterior marginals
given the accepted Gamma variables and scenario. It does not establish
a better evidence model, calibration or suitability for larger supports.
The stored worlds are private and every result requires abstention.

## Controls with known posteriors

The [allocation oracle](supplements/general_independent_oracle.jsonl)
sums 349,504 scenario-indexed allocations over 14 cases through eight
rows. The X1 subset oracle and 10,588 exhaustively enumerated partitions
give maximum discrepancy 3.20 × 10⁻¹⁴ in log evidence, below 8.89 × 10⁻¹⁶
in either marginal tail. The absolute envelope log integral agrees within
3.56 × 10⁻¹⁵. In a separate one-trajectory case, two rows at θ=2 have
conditional link probability 1/3 and separation 2/3. Neither trajectory
collisions nor agreement on the most likely class establish identity.

Each prior has its own 100 newly generated complete rosters of 12 rows.
The two priors describe different populations. Compare methods **within**
each row. Each roster supplies all 66 pairs with X1 exact targets and
4,096 retained partitions per method. MCMC uses four chains of 512 warmup
and 1,024 retained sweeps each. Direct simulation has no burn-in.
The raw estimate averages the link indicators. The conditional estimates
integrate different variables for different samplers. The table gives
mean squared error against the exact posterior, averaged over queries,
both complementary tails and rosters. Both tails of one pair count as
one observation in the roster average.

| Population | Direct raw | Direct conditional | Five MCMC raw, range | Five MCMC conditional, range |
|---|---:|---:|---:|---:|
| [DP](supplements/independent_dp.jsonl) | 4.679e−5 | 2.461e−6 | 5.231e−5 to 6.572e−5 | 1.509e−5 to 2.456e−5 |
| [M-EP](supplements/independent_mep.jsonl) | 1.689e−5 | 1.274e−7 | 1.659e−5 to 1.775e−5 | 8.188e−7 to 1.254e−6 |

All ten paired 95% bootstrap intervals for direct minus MCMC conditional
MSE are below zero. Raw differences are negative for DP and all five raw
intervals include zero for M-EP. These are pointwise intervals over
2,000 resamples of complete rosters within each prior. The worst direct
conditional absolute errors are 0.00711 and 0.00335 respectively.
The largest estimated conditional standard errors across direct queries
are 0.00271 and 0.00127. They do not measure error in the likelihood.

Each experiment retained 409,600 independent draws. DP consumed 5,003,654
proposals and M-EP 966,034, excluding unused batch entries. No attempt cap
or numerical refusal occurred. All 27,000 prespecified checks completed
with zero rejections at .05/27000. The smallest two-sided binomial
probability was .0001749 rounded. Every Hoeffding upper bound saturated
at 1. Those bounds alone would detect only coarse errors. This check
does not certify randomness, independent pairs or general correctness.

The frozen diagnostic returned **indeterminate in all 1,200 runs**,
including the 200 direct samples grouped into four consecutive parts
for audit. A binary indicator can have an identically true upper
quantile indicator even for independent draws. For direct samples
6,631 of 7,100 traces on DP and 3,962 of 7,100 on M-EP have
constant components. Keep all original vetoes. All methods use the
same retained count but incur different work. Accumulated direct
simulation and decoding took 71.74 and 52.64 seconds across the 100
rosters, versus 6.42–7.61 and 7.45–9.89 per MCMC method respectively.
These are sums of worker times in four parallel processes. The complete
studies took 59.06 and 53.16 seconds elapsed, with largest child peak
RSS 580,180 and 579,148 KiB. See the aggregates for CPU and I/O.

## Indexed workload

Both arms use the same synthetic population, fixed M-EP(1,0) target,
16 fields, 16 sources, 16 queries sampled by stride over indexed guides,
and 4,096 retained draws. No guide excludes a partition. The two
algorithms have separate deterministic work accounting. Each elapsed
time includes the same preparation and indexing, inference, transport
and diagnostics. The direct arm runs first. CPU and peak RSS are for
the whole sequential process. Guest checks found 8 CPUs and 32 GiB.

| Rows | Guides | Direct s | Indexed s | Largest conditional difference | Largest raw difference | CPU s | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [504](supplements/independent_504.jsonl) | 8,000 | 4.85 | 8.38 | 0.000224 | 0.004151 | 17.00 | 322,900 |
| [864](supplements/independent_864.jsonl) | 8,000 | 7.60 | 15.32 | 0.000114 | 0.003907 | 26.30 | 401,412 |
| [4,096](supplements/independent_4096.jsonl) | 200,000 | 49.98 | 87.55 | 0.00002277 | 0.002198 | 141.63 | 1,085,892 |

The process recorded 3,952 input blocks on each scale and 96, 80 and
72 output blocks respectively. At 4,096 rows the direct simulation
consumed 50,925 proposals including rejections. All 16 raw direct pair
monitors had constant components. All six scale diagnostics remain
indeterminate. Agreement concerns these selected pairs only, without
an exact large oracle. Single ordered runs, different algorithms,
separate work budgets and unmeasured acceptance at other supports
prevent general speed or accuracy claims.

## Evidence and reviews

[Mathematical audit](MathIndependentResults.md) ·
[Boundary audit](SecurityIndependentResults.md)

The [initial behavior tests](https://app.buildbuddy.io/invocation/d4e1c479-deef-483c-ba14-7ad48dbdbcf7)
were a test-only overlay on 10186d6 and failed on the missing function.
The [exhaustive gate](https://app.buildbuddy.io/invocation/5a3b9d19-6329-4286-bd4f-fcb6be47345d)
passed before the studies. The [first run](https://app.buildbuddy.io/invocation/28d7fee6-36ab-4264-b895-61d1a8840c15)
at 53c7fa3 completed eight targets but all three indexed comparisons
were unavailable. The harness passed a work limit of 10¹² to indexed
collapse, outside its accepted limit. It also treated unexpected refusals
as solver failures. The correction restores the indexed limit of 10¹¹,
keeps the separate direct and small-study limits, checks reservations
independently and propagates interruptions and unexpected failures.
The rejection formula, seeds, proposal batch schedule and populations
are unchanged. Both small studies reproduced their numerical comparisons.

The [corrected run](https://app.buildbuddy.io/invocation/6e851db1-77f2-4c8a-ae41-710d9ebd9b4e)
passed 9/9 at `c2555fd8214e348a8a054b0c90d80fe0d4d0c43d`.
The 714 tracked files and modes matched tree
`4092883c2cf0d5876b2c8908191b18d6afcc14a9`. The 177 GOL inputs
and Galadril schema matched the authority pins. Follow the
[reproduction procedure](Implementation.md) with that commit, 10 jobs,
no test-result reuse and the targets below. The delivery revision also
verifies the six archived reports through `//:supplement_evidence`.

```text
//:general_independent_oracle //:independent_dp //:independent_mep
//:independent_504 //:independent_864 //:independent_4096
//:native //:general_independent_tests //:workspace_tests
```
