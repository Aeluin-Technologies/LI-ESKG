# Independent H2 implementation review

**Decision.** Accept the registered local recovery result at `4c80cb08f46d840a6c462b51dde37e467bd43065`. H1 remains indeterminate. The fixed synthetic result does not authorize promotion, fusion or publication.

I matched the staged recovery code, tests and runner to the reviewed Git blobs and inspected [fit7b](https://app.buildbuddy.io/invocation/21ffd624-e8dc-46c4-8b35-745ec9b38ead). All three targeted checks passed. The H1 scientific aggregates match [fit7a](https://app.buildbuddy.io/invocation/feaf2f6c-1b15-4f20-aca0-e6f8a7f144f4) exactly after excluding resource and host telemetry. Eight replicates were short and the minimum accepted count was 5,079. This verifies the reported aggregates, without access to individual draws.

H2 uses root 20261231 throughout the eight purposes. The bounded sampler continues one stream, copies accepted rows in arrival order into a fixed buffer and stops after the first sufficient block. The independent stream fixture checks equality with draws from a concatenated proposal batch, the short first block and refusal after sixteen blocks. The revised oracle assertions enforce equal shapes, finite values and strict error below 1e-10. No conditional posterior reweighting is needed because stopping uses the acceptance indicators alone.

Seven H2 first blocks fell short. First-block valid counts averaged 15,611.735 with a minimum of 2,062. The 1,009 blocks correspond to 16,531,456 proposals, at most four blocks per replicate. All 1,000 replicates retained 8,192 draws. I recalculated standardized biases from reported means, truths and sample SDs. Their median is 0.01653, below 0.15.

| Estimand | Coverage | Standardized absolute bias | Mean 95% width |
|---|---:|---:|---:|
| Source 0 error | 94.6% | 0.01653 | 0.0543 |
| Source 1 error | 95.5% | 0.05333 | 0.0477 |
| Source 2 error | 94.3% | 0.01340 | 0.0415 |
| Latent equality | 94.5% | 0.00855 | 0.0815 |
| Shared-error mixture weight | 96.4% | 0.06253 | 0.5960 |

All reported coverages fall inside 90–98%. The shared-error weight remains imprecise. Its largest half-sample differences are 0.01239 for the mean and 0.03279 and 0.03889 for the endpoints. Complete-cell mean total variation is 0.04294 against the generating law and 0.05223 against validation frequencies. Balanced single-field rates are fixed by symmetry. Permutation log-loss is 0.46374 integrated, 0.46418 at the plug-in and 0.46203 under the known law. These small differences are descriptive.

Both the root and budget changed between H1 and H2. Their difference cannot isolate a budget effect. Identification relies on the five disjoint verified collections and orientation assumptions at one parameter setting. Loss of source 2 still defeats identification from the training design. The worker did not meet the reference topology check. No reference performance conclusion follows.
