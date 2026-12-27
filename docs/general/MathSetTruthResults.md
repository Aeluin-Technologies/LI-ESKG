# Independent mathematical review of T1 and T2

**Accept for private research. Preserve abstention and all diagnostic vetoes.** I reviewed the mathematical implementation from a98deea through 6154352ee7390effb9621a93da8d5175e8680d83 and checked the five record digests against the manifest for BuildBuddy 24c6e7de-6508-4417-99bd-06137c9e9df3 (9 targets reported passed, test cache disabled). This review used static sources and archived aggregates. No model or test was rerun.

## T1 law and oracle

The compiler normalizes trajectory potentials within each scenario, uses valid time for histories and observation time for instruments, and mixes the shock once after multiplying field emissions. Both Bernoulli paths include unreported options. Missing and checked-empty reports have different likelihoods. Exact anchor integration correctly conditions the scenario on every block of each partition and the history on its own block. Sampled summaries retain the paired scenario draw. A tie compares observed likelihood columns within tolerance for histories differing on the queried sets. It cannot certify equivalence of entire reporting distributions. Its absence cannot establish identification.

The independent oracle covers 100 subset checks and 5,294 partitions across prefixes of sizes two through eight. Largest recorded discrepancy was 1.07e−14. Conditional on the fixed alternatives, the change probability drops from 0.9862 to 0.0479 when the later instrument becomes unreliable, while disagreement rises from 0.0135 to 0.9521. A multiple-set probability of 0.9838 coexists with a tie. These interventions demonstrate model response. They do not recover instrument parameters or validate true changes.

## T2 approximation and order

The exact reference retains 4,140 partitions and two scenarios. All 24 permutations preserve the joint target after inverse mapping and canonical relabelling within 1.05e−16. Structured VI correctly optimizes two categorical factors on enumerated support. Its ELBO gap was 0.00689 and joint total variation 0.02567. Neither the seven iterations nor this error supports a scalability claim.

The SMC proposal uses fixed final concentration eight with incremental block likelihood ratios and shared scenario ancestry. Mean paired discrepancy in joint total variation was 0.60065. The mean change in absolute pair error was −0.000627, with descriptive paired Student interval [−0.002381, 0.001127] across 24 streams. Order affects finite estimates. No direction of average improvement is established. The first four natural runs are reused. All six Rust methods have indeterminate diagnostics, with 29 or 30 missing tail ESS values among 33 monitored traces. Empirical joint total variation of 0.265–0.272 includes finite sampling error. No method is qualified.

## Scale

The indexed jobs took 5.69, 10.43 and 91.41 worker seconds for 504, 864 and 4,096 rows respectively. All passed the resource check. Peak reported RSS at 4,096 was 1,140,596 KiB. Diagnostics remained indeterminate in all three. Only 16 agreement-selected queries were scored per job, with 8, 2 and **zero** positives respectively. At 4,096 the conditional Brier and log loss both exceed the unconditioned prior scores. There is no positive-class sensitivity estimate at that size. The fixed entity sizes differ from the inference prior. These trials establish bounded execution for the prescribed workloads only.
