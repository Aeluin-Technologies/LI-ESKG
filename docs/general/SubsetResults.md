# X1 — How much risk is introduced by the decision search?

The [preregistered design](SubsetProtocol.md) separates the risk of
restricting the action set from the risk of choosing poorly within that
set. The action set is distinct from the record pairs returned by a
retrieval system. Every comparison uses a complete population and all
66 pair queries. No cohort cuts, production dispatch, publication or
identity materialization. See the independent [math](MathSubsetResults.md)
and [defensive](SecuritySubsetResults.md) reviews.

## Exact checks

The [Rust reference](../../crates/li-inference/src/population/general/subset.rs)
computes whole-block probabilities and retains the two lowest costs for
each policy, with multiplicity. It scores submitted actions without
returning labels. The private Python entry point is `general_subset_v1`.
Use it only for complete preauthorized populations of two through twelve
observations inside the specified numerical envelope. It cannot safely
be applied to artificial subdivisions of a larger population.

* The [small oracle](supplements/general_subset_oracle.jsonl) checked
  35 cases across five priors and sizes 2 through 8. Maximum absolute
  error was 7.82 × 10⁻¹⁴. At size 12 the five neutral multiplicity
  controls had error below 3.34 × 10⁻¹⁶.
* A [separate verifier](supplements/general_subset_exhaustive.jsonl)
  evaluated **every one of 4,213,597 partitions**
  on the first informative roster, after the study. Its independent
  direct products, co-reference and separation masses, count and scenario
  distributions, log evidence, both optimum values for three losses and
  512 supplied risk triples agreed within 2.56 × 10⁻¹⁵. This check covers
  one informative twelve-row problem. Its dense enumeration is confined
  to a separate synthetic test.

## Risk under the assumed posterior

The [aggregate](supplements/general_subset_study.jsonl) contains 100
independent synthetic populations of twelve rows under the declared
M-EP and four-regime mixture, reused across five methods. There are 500
paired method-by-roster comparisons **per loss**. The restricted set C
contains both extremes and 64 evenly spaced draws before deduplication.
Its average size ranged from 62.74 to 63.50. All sampled preferences were
unique. The exact asymmetric minimum tied on one roster under the 10⁻¹²
rule. No tie was resolved into an identity.

| Loss | Mean exact minimum | No exact optimum in C | Wrong ranking in C | Mean search regret across methods | Mean ranking regret across methods |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binder | 0.192843 | 350 | 20 | 0.004798–0.005411 | 0.000001–0.000047 |
| Binder 2 to 1 | 0.226520 | 101 | 8 | 0.002011–0.002787 | 0–0.000048 |
| Normalized VI | 0.291796 | 287 | 22 | 0.008789–0.009882 | 0.000022–0.000095 |

Ranges are the smallest and largest method means. Count an excess when
it exceeds 10⁻¹⁰. Both errors can occur on one run. For each sampler and
loss, mean search regret explains at least 97.79% of mean total excess
risk. For collapsed Gibbs and Binder, mean search regret was 0.005103
(pointwise 95% interval 0.004153–0.006057) and mean ranking regret
0.00000111 (0–0.00000281). All intervals in the aggregate use 2,000
paired resamples of whole populations. An enlarged set can introduce
new sampling error. [X2](SampleRiskProtocol.md) tests this separately.

## Estimation and veto

The 6,600 pairs contained 1,537 positives. Exact pooled Brier was
0.133835, log loss 0.410819, ECE 0.016150, slope 0.94175 and average
precision 0.57930. These are descriptive realized scores under a known
matched simulator. No transport to other populations is established.

| Method | Empirical MAE | Conditional MAE | Maximum empirical chain gap | Maximum conditional gap |
| --- | ---: | ---: | ---: | ---: |
| Auxiliary | .004519 | .002548 | .11523 | .08296 |
| Partial | .004567 | .002483 | .09668 | .05082 |
| Collapsed | .004536 | .002401 | .10449 | .06145 |
| Uniform split | .004371 | .002143 | .08398 | .04656 |
| Guided split | .004237 | .002039 | .09570 | .05174 |

Each run used four chains of 512 warmup and 1,024 retained sweeps per
chain. No empirical pair tail was zero. Three runs exceeded the empirical
gap limit. Of 36,500 monitored traces, 25,690 had a constant component.
The inclusive upper-tail diagnostic for at least one of the four binary
scenario indicators is necessarily constant. All 500 runs remain
**indeterminate** and abstain. A small estimation error cannot remove a
diagnostic veto. The telemetry covers parent process usage separately
from elapsed study time and cannot certify resource use by all workers.

## Reproduction on pinned BuildBuddy Linux

Use the [archive recipe](Implementation.md) with test-result reuse
disabled and the [snapshot manifest](supplements/manifest.json) for full
commit, tree, test count, duration and output hashes.

* Tests first failed on missing [Rust](https://app.buildbuddy.io/invocation/e52f894e-8d43-4e37-a585-f36852c962cb)
  and [study](https://app.buildbuddy.io/invocation/d63e637e-fd9e-4758-b39f-7addcbd6b697)
  interfaces. [Native checks](https://app.buildbuddy.io/invocation/6b17361f-da32-42f7-9291-486a8ede7ac6)
  passed at eca9995. Two test expectations needed correction, first the
  [reversed pair coordinates](https://app.buildbuddy.io/invocation/deff6f72-6494-4d35-b4a1-244bb3f83b4e)
  and then the [actual mask count](https://app.buildbuddy.io/invocation/39c0acbb-0b0c-44b1-bf6e-65a6d990cd94).
  The [corrected controls](https://app.buildbuddy.io/invocation/cfc85079-4e3b-4908-b9a1-42ea2d5b626f)
  passed at a4f6152 before sampling, without changing the solver.
* [a90266d](https://app.buildbuddy.io/invocation/92c65a79-596c-4f67-abad-c09e291b3dd9)
  passed `//:general_subset_oracle //:general_subset_tests //:general_subset_study //:native //:workspace_tests`.
  [04a9602](https://app.buildbuddy.io/invocation/0e51e36c-00eb-4e03-a5eb-7c4ef408c779)
  passed `//:general_subset_oracle //:general_subset_exhaustive` with
  expanded malformed-input and state permutation checks.
* [1142bb8](https://app.buildbuddy.io/invocation/49359092-e89a-4025-968e-d0183d24ff43)
  passed `//:supplement_evidence` on all three frozen X1 aggregates.
