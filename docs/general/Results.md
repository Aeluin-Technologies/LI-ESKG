# Qualification of the finite generative model

**Disposition — retain v1, require explicit selection and abstain.** The exact oracle and the three audited parameter contrasts pass their local gates. Correlated distortions, retrieval in several populations, calibration, posterior precision and four-domain noninferiority fail or remain indeterminate. No experiment supports an automatic identity, a family promotion or deployment.

[BuildBuddy](https://app.buildbuddy.io/invocation/af444785-b08d-4389-8bde-a2cf88698f2d) executed all 84 tests including the explicit manual catalogue on signed commit `776d0455370d1cf39c0523779c71b069f10c6747`. All 423 tracked files in the staged archive matched this tree by mode and content. [The manifest](evidence/manifest.json) records the exact tree, target durations and SHA-256 of canonical aggregate JSON lines. [Reproduction and numerical limits](Implementation.md) describe the worker and separate the snapshot check from the experiment. Read the [binding amendment](Protocol.md) before interpreting a pass.

## Mathematical checks and inference

[Independent enumeration](evidence/general_oracle.jsonl) checked 35 cases through eight observations under five parameterizations. The maximum absolute error was 7.2831 × 10⁻¹⁴. Native tests additionally cover normalized typed emissions, missingness, shared failures, heterogeneous sources, long strings, offsets, cancellation and repeated removal from a nonempty slot. Nonrepresentable contrasts are refusals. The oracle certifies the enumerated cases, without claiming a floating-point theorem for arbitrary inputs.

[Matched sampling](evidence/general_methods.jsonl) compares auxiliary, partially and fully collapsed Gibbs, uniform split–merge and guided split–merge. Each row keeps the two-bit likelihood, prior, queries and budget fixed across methods. All methods use four chains, 512 warmup and 1,024 retained steps per chain. Errors compare the empirical pair probability with enumeration. The table gives maxima over methods.

| Prior | Largest pair error | Largest interchain gap | Largest conditional gap | Indeterminate |
| --- | --- | --- | --- | --- |
| DP | 0.020223 | 0.086914 | 0.051860 | 5 |
| PY | 0.019728 | 0.064453 | 0.027807 | 5 |
| M-EP | 0.012858 | 0.046875 | 0.009507 | 5 |
| ESC | 0.022046 | 0.058594 | 0.017030 | 5 |
| Kolchin | 0.015421 | 0.058594 | 0.010644 | 5 |

Of 825 monitored traces, 770 have at least one constant component. A binary scenario indicator with more than 5% ones has upper quantile one under the observed design. Its inclusive upper indicator is constant. Monitoring all two to four scenarios necessarily triggers this problem for at least one scenario. The frozen screen therefore withholds precision even for a run that could otherwise mix well. It is not evidence that all chains mix poorly. Rank and folded split R-hat, bulk and tail ESS, mean MCSE, both chain gaps and failure reasons remain in the aggregates when defined. A different discrete diagnostic requires a new reviewed experiment. No jitter, pseudocounts or threshold adjustments were used.

## Synthetic populations

There are 100 independent paired replicates per scenario with separate exact and panel tracks and disjoint train, validation and test streams. The [scenario definitions](Channels.md) and [frozen amendments](Protocol.md) fix the generator. Loss and calibration below are for exact small rosters under M-EP with λ = 1 and zero discount. Recall is measured separately on larger panels. Click through for paired losses, Brier scores, entity-level partition metrics, advisory risk–coverage, field-specific misses, transfer and sensitivity results.

| Scenario | v1 loss | Known v2 loss | ECE | Slope | Mean recall | Replicates below 98% |
| --- | --- | --- | --- | --- | --- | --- |
| [1. Independent](evidence/simulation_1.jsonl) | 0.156166 | 0.156166 | 0.027879 | 0.880561 | 99.55% | 0 |
| [2. Dependent fields](evidence/simulation_2.jsonl) | 0.208890 | 0.183280 | 0.022917 | 0.844688 | 99.60% | 0 |
| [3. Imbalance](evidence/simulation_3.jsonl) | 0.224972 | 0.200527 | 0.022888 | 0.944931 | 99.54% | 1 |
| [4. Rare tail](evidence/simulation_4.jsonl) | 0.246881 | 0.174657 | 0.020799 | 0.909328 | 99.51% | 0 |
| [5. Independent errors](evidence/simulation_5.jsonl) | 0.275419 | 0.275419 | 0.034196 | 0.926345 | 96.45% | 91 |
| [6. Correlated errors](evidence/simulation_6.jsonl) | 0.271363 | 0.264191 | 0.035183 | 1.069405 | 93.26% | 99 |
| [7. Source heterogeneity](evidence/simulation_7.jsonl) | 0.272618 | 0.272618 | 0.050731 | 0.912515 | 95.90% | 95 |
| [8. MCAR](evidence/simulation_8.jsonl) | 0.310409 | 0.310409 | 0.029476 | 0.862142 | 70.96% | 100 |
| [9. MAR](evidence/simulation_9.jsonl) | 0.189145 | 0.189145 | 0.027012 | 0.859791 | 98.73% | 8 |
| [10. MNAR](evidence/simulation_10.jsonl) | 0.162984 | 0.157882 | 0.027929 | 0.946288 | 98.95% | 6 |
| [11. Evolution](evidence/simulation_11.jsonl) | 0.349260 | 0.169571 | 0.029357 | 0.927212 | 97.80% | 43 |
| [12. Homonyms](evidence/simulation_12.jsonl) | 0.430051 | 0.276113 | 0.026441 | 0.914195 | 99.49% | 0 |
| [13. Missing identifiers](evidence/simulation_13.jsonl) | 0.207558 | 0.207558 | 0.019163 | 0.944194 | 97.29% | 72 |
| [14. Repeat source](evidence/simulation_14.jsonl) | 0.149089 | 0.149089 | 0.031790 | 0.913553 | 99.58% | 0 |
| [15. Mixed sizes](evidence/simulation_15.jsonl) | 0.187870 | 0.187870 | 0.040238 | 0.988444 | 99.53% | 0 |
| [16. NIL](evidence/simulation_16.jsonl) | 0.124964 | 0.124964 | 0.011039 | 1.064250 | 99.57% | 0 |

The required joint gain fails. Correlated attributes yield **12.26%** relative log-loss improvement with paired 95% interval 6.96–16.81%. Correlated distortions yield **2.64%** with interval 0.88–4.30%, below 10%. Audited finite-grid estimates give 12.34% and 2.62% respectively. The 2,000 replicates of the paired bootstrap resample whole generated datasets. No test annotation selected the channel, model or cutoff. The small exact truth has a fixed cluster-size design while inference admits other partitions. The rare-tail support is intentionally misspecified. A known observation law does not guarantee a calibrated posterior under that prior.

The direct M4 audit appears under scenarios 2 and 7 and counts once. Coverage of nominal 95% intervals is 96% and 94% for the source redraw rates and 94% for the equality probability. Standardized absolute biases are 0.043, 0.063 and 0.265. Their median meets 0.15. Observed one-field and joint predictive total variation discrepancies average 0.0452 and 0.0794. This uses 400 audited trials per contrast and replicate. Direct access to corruption indicators and latent equality is stronger than routine record linkage. Uncertainty outside the four-point grid, new source regimes and support omitted during fitting remain unresolved. Differences between independent generator draws describe sampling variability only. In scenario 10 the MNAR sensitivity grid moves a marginal by up to 0.6614 and defers 61 of 100 replicates. The missingness law is not identified from the observed data.

## Public retrieval

The [dataset register](Evaluation.md) and [worker pins](../../benchmarks/identity/general/sources.py) specify provenance. The Wisconsin [DeepMatcher Raw mirror](https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md) supplies the direct Leipzig cross-file mappings. The DBLP–ACM edition has two extra distinct DBLP identifiers relative to the 4,908 catalogue count. Both are retained. The DBLP–Scholar direct mapping would gain 126 additional cross-file links under transitive closure. No such link is scored as supplied truth. SN, Restaurant and Cora evaluate the disjoint held-out panels. The tables count direct reference links, with no imputed clustering of a partial gold standard.

| Panel | Rows | Hits / links | Candidates | Recall | Reduction | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| [Spend Network](evidence/public_sn.jsonl) | 504 | 88 / 88 | 41742 | 100.00% | 67.07% | pass |
| [Restaurant](evidence/public_restaurant.jsonl) | 504 | 43 / 43 | 30404 | 100.00% | 76.01% | fail |
| [Cora](evidence/public_cora.jsonl) | 165 | 169 / 169 | 3619 | 100.00% | 73.25% | pass |
| [Abt–Buy](evidence/public_abt_buy.jsonl) | 2173 | 1097 / 1097 | 254493 | 100.00% | 78.44% | pass |
| [Amazon–Google](evidence/public_amazon_google.jsonl) | 4589 | 1298 / 1300 | 356241 | 99.85% | 91.90% | pass |
| [DBLP–ACM](evidence/public_dblp_acm.jsonl) | 4910 | 2224 / 2224 | 676014 | 100.00% | 88.74% | pass |
| [DBLP–Scholar](evidence/public_dblp_scholar.jsonl) | 66879 | 5346 / 5347 | 819026 | 99.98% | 99.51% | pass |

The Restaurant union retains all positives but falls short of 85% reduction. Amazon–Google misses two links and Scholar misses one. On Scholar the title word, title character and secondary word indexes individually miss 52, 2 and 660 links. The union is not the sum of those counts. The provider reports include exclusive hits and missing-field counts. Retrieval uses unlabelled transductive indexes. Similarity scores are not probabilities.

[Mannheim](evidence/general_mannheim.jsonl) recovers 109/109, 128/128, 220/220 and 529/529 listed test positives in the table's last four tasks. The Abt–Buy diagnostic excludes 18 records incident to six conflicting references through component quarantine. DBLP–ACM has insufficient disjoint training pairs after removing validation and test components. The remaining three lack verified training groups. The supervised v2 fit and population-level resampling are withheld. These are conditional checks on [CompERBench](https://data.dws.informatik.uni-mannheim.de/benchmarkmatchingtasks/). No representative inclusion design is available for an [ER-Evaluation](https://er-evaluation.readthedocs.io/en/latest/03-estimating_performance.html) population estimate.

The separate [Magellan catalogue](evidence/magellan_catalogue.jsonl) uses the [Zenodo edition published by George Papadakis](https://zenodo.org/records/8164151) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only aggregate evaluations of the supplied test pairs are retained. Dirty and structured copies do not count as independent domains. No model is trained on these pairs.

| Edition | Listed test pairs | Positive hits / positives | Full index candidates |
| --- | --- | --- | --- |
| structured walmart amazon | 2049 | 193 / 193 | 725156 |
| structured beer | 91 | 14 / 14 | 1161869 |
| dirty dblp acm | 2473 | 444 / 444 | 588413 |
| structured dblp acm | 2473 | 444 / 444 | 675857 |
| dirty itunes amazon | 109 | 27 / 27 | 1623169 |
| dirty dblp scholar | 5742 | 1068 / 1070 | 667591 |
| structured dblp scholar | 5742 | 1070 / 1070 | 794623 |
| structured itunes amazon | 109 | 27 / 27 | 1985500 |
| dirty walmart amazon | 2049 | 193 / 193 | 578048 |

## Public posterior quality

For each bounded test roster all admissible pairs enter the scores, including those omitted by retrieval. Four chains use 128 warmup and 256 retained draws each on both sampled controls. The baselines are smoothed training prevalence, a separately fitted two-field Splink 5 comparator, and v1. The structured comparator has the lowest point Brier and log-loss on these six panels. An infinite empirical log-loss means a realized event had zero retained occurrences. The exact law can still assign it positive mass. Original confidence intervals and nonfinite failures are retained in the linked panels.

| Panel | Test rows | Splink loss | v1 loss | v2 loss | Splink Brier | v2 Brier | v2 ECE | Unrepresented first field |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spend Network | 504 | 0.003129 | ∞ | ∞ | 0.000362 | 0.000697 | 0.001458 | 504 |
| Restaurant | 504 | 0.000621 | ∞ | ∞ | 0.000100 | 0.000344 | 0.001714 | 504 |
| Cora | 165 | 0.013787 | ∞ | 0.070689 | 0.002186 | 0.012379 | 0.006913 | 159 |
| Abt–Buy | 511 | 0.025581 | ∞ | ∞ | 0.003899 | 0.003927 | 0.001986 | 511 |
| Amazon–Google | 512 | 0.017008 | ∞ | ∞ | 0.002423 | 0.002536 | 0.001056 | 512 |
| DBLP–ACM | 512 | 0.002987 | ∞ | ∞ | 0.000376 | 0.003489 | 0.001476 | 512 |

The small training dictionaries leave most principal surface values unsupported. The public noise rates are fixed research assumptions, with no audited redraw indicators. Their failure cannot distinguish intrinsic limits of the family from support and sampling failures. All six panels have undefined calibration slopes. Each fails the combined calibration, bootstrap and precision checks. A small ECE in a sparse population cannot compensate for these failures.

Two additional design limits prevent a positive conclusion. A fixed sample of 32 monitored queries cannot establish precision on all pairs of a frame with at least 30 positives and 30 negatives. No joint resampling design has been established across potentially overlapping tasks within each domain. Thus the four-domain 2% noninferiority claim and 5% maximum regression criterion remain unestablished. No independent adjudication set supports a 0.5% false-merge risk bound. Effective coverage is zero and accepted-action risk is undefined.

## Scale and resource boundaries

The following BuildBuddy guests exposed eight vCPUs and 32 GiB of physical RAM. Cgroup limits were unreadable. Times include preparation, index, inference and diagnostics or, on Scholar, acquisition through similarity scoring. CPU and process RSS include Python and Rust. The aggregate files include I/O counters and phase times. A separate target duration includes tool setup and compilation. Target durations vary by worker load.

| Rows | Guides or candidates | Wall seconds | CPU seconds | Peak RSS MiB | Input / output blocks | Test seconds |
| --- | --- | --- | --- | --- | --- | --- |
| [504](evidence/general_standard_504.jsonl) | 8000 | 10.38 | 14.02 | 294.7 | 3816 / 64 | 54.4 |
| [864](evidence/general_standard_864.jsonl) | 8000 | 29.08 | 34.77 | 366.5 | 3816 / 96 | 95.4 |
| [4096](evidence/general_large.jsonl) | 200000 | 92.85 | 96.61 | 1041.2 | 3816 / 64 | 134.1 |
| [66879](evidence/public_dblp_scholar.jsonl) | 819026 | 6.88 | 6.28 | 443.5 | 3832 / 80 | 45.3 |

All three indexed synthetic runs use 16 fields, 16 sources, four chains, 512 warmup and 1,024 retained sweeps per chain. The 4,096 case meets the 1,800 second and 16 GiB bounds on this workload. It builds 200,000 guides and monitors 16 marginal queries. It does not evaluate 200,000 posterior marginals. No scale run establishes convergence. The 66,879-row case meets the time, memory, pair count, reduction and recall targets for candidate generation and scoring only. These observations establish neither production throughput nor a general acceleration factor.

## Release boundary

[Mathematical review](MathFollowup.md) and [security review](SecurityFollowup.md) accept the corrected research scope. Their findings do not grant production approval. The Rust host must supply exclusive authority and durable authenticated custody for new receipts. External publication atomicity, distributed revocation and population-level calibration remain open. No default, branch protection, Amarth contract or deployment was changed.
