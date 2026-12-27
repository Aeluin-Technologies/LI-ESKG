# Independent F2 mathematical results review

**Disposition.** No mathematical blocker for the private development study. Retain abstention. I reviewed feeab77..45cc03b and the [pre-panel checks](https://app.buildbuddy.io/invocation/d78739de-f53f-4949-9df1-3084b765aee4) and [16 passing targets](https://app.buildbuddy.io/invocation/4982cbcb-ab57-44aa-a038-9111864b488d). Changed implementation, benchmark and build files staged for run11a match d0df2dc. The subsequent diff tightens request encoding and its tests only. These results establish no execution claim for 45cc03b. I read existing aggregates without rerunning the models.

**Probability and numerical checks.** The trained length, token and empirical mixture laws normalize on the projected support. Child repetitions count individually and parent membership uses distinct tokens. The all-hit correction splits equality from disjoint first mismatches, including present empties. Source restrictions apply only to training pairs. The two orientations contribute one pair in total. The same marginal scores handle a single comparable field, with unit ratio for no comparison. Separate log root terms and nested contractions avoid a product of two tiny field masses. Each parent-specific tilt integrates to one after normalization. Each arm permutes both axes before excluding future parents, restores original coordinates and computes separate tails. Evidence uses the n+i prior denominators and uniform prior over the order multiset. The fixed-order pointer law justifies the recurrence.

The independent rational support oracle collapses outside tokens into one event, valid because comparisons inspect only parent membership and equality. Across 24 support checks, normalization error was at most 2.23e−16. Omitting the normalizer gave a maximum deviation of at least 0.00563 in every arm/design combination. Across 42 small problems, the oracle examined 832,176 pointer vectors and 95,292 partition entries counting repeated orders. Maximum errors were 1.62e−13 for log evidence, 5.56e−16 for partition mass, 3.34e−16 for tails and 3.20e−14 relative for tiny field mass. The support checks use one representative parent with all categories. They do not exhaust all possible training configurations.

## Observed paired contrasts

All six full-field Splink and prevalence score objects matched the concurrent F1 outputs. Control interval endpoints differed by at most 1.25e−15. All contrasts have 2,000 valid entity resamples. Columns below show joint-channel point estimates and the signs of pointwise 95% difference intervals for Brier then log loss. A minus indicates an interval below zero, a plus above zero and a dot includes zero.

| Panel | Brier | Log loss | ECE | Slope | AP | Overlap − equality | Joint − overlap | Joint − Splink |
|---|---:|---:|---:|---:|---:|---|---|---|
| Spend | .000271 | .003117 | .002211 | 1.344 | .815 | · · | − − | · · |
| Restaurant | .000235 | .002252 | .001911 | 1.390 | .923 | · · | · · | + + |
| Cora | .002324 | .016287 | .011117 | 1.238 | .968 | · · | · · | · · |
| Abt–Buy | .003226 | .015578 | .001478 | 1.203 | .285 | − − | − − | − − |
| Amazon–Google | .001831 | .008385 | .001139 | 1.312 | .420 | − − | − − | − − |
| DBLP–ACM | .000286 | .002854 | .002251 | 1.349 | .986 | + − | − · | · · |

For the joint arm, subtracting 1.02 or 1.05 times Splink loss gives the same interval signs as the unadjusted comparison in this table. Restaurant has only 19 complete training links. Spend joint log loss is close to Splink's .003129, with a paired difference interval of [−.002049, .001612]. All F2 ECE values pass .03. Only overlap on Abt–Buy and Cora meets the .90–1.10 slope band. At the .90 threshold Amazon–Google joint covers 99.66% of pairs while 40% of retained positive predictions are false.

**Limits.** Joint maximum order-dependent pair ranges span .646–.941. On DBLP–ACM a single order receives .989 of overlap posterior mass. Exactness concerns the finite design only. Overlap minus equality isolates the specified tilt change within F2. Joint shrinkage preserves training table margins but the parent-specific predictive margins may change. The F1 background differs. Projection, pooled sources, ancillary masks, training pair dependence, reused panels and fixed-fit resampling limit conclusions. These pointwise contrasts cannot qualify a domain, establish simultaneous noninferiority or justify deployment.
