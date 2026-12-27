# Independent defensive implementation review of F1

**No outstanding blocker for private model development.** Reviewed 021902a through 674d2dc and the six pending forest JSONL files against ForestProtocol.md. I inspected existing artifacts without running builds. Local staging matched 543/543 tracked files at 1fbac99 and 544/544 at 674d2dc. These comparisons cover local inputs only.

## Boundaries and admission

The worker restricts execution to six pinned frames. It checks L1 digests, roster sizes, closed components, full admissible query coverage, both outcomes and frozen control losses. Training alone determines the positional bases, urn strengths and depth distribution. The independent alternative retains both fitted marginals. Test annotations enter evaluation only. The existing legacy loader also computes retrieval summaries, which never reach the copying law. Forecasts use earlier present values only. Errors and warnings are reduced to categories. The supplied artifacts contain aggregate results and worker telemetry, with no row data, labels, fitted tables or sampled orders.

Each roster is bounded at 512 rows, with two fields projected to 12 scalars. Both arms share the same 100 permutations including duplicates. A first pass normalizes evidence separately per arm. The second restores original coordinates and accumulates both positive tails one order at a time. The dimensions bound the two recurrences across both arms to 17,843,302,400 multiply-adds per frame. This excludes preprocessing, weight construction, controls and scoring. No order-by-pair cube is retained. The entity bootstrap processes 2,000 draws in batches of eight.

## Evidence and limits

[oracle8a](https://app.buildbuddy.io/invocation/2d2ad5d2-2a62-4747-a1f2-618137484985) executed the four preliminary tests before panel evaluation. They cover direct enumeration through eight rows, normalization, evidence, both tails, order mixtures and refusal cases. [panels8a](https://app.buildbuddy.io/invocation/01ca10f5-efcc-4c03-b52a-022f1359b7ae) executed and passed all seven targets. All six staged JSON objects matched their worker outputs. I verified the six L1 digests, control denominators and 24 loss comparisons. All paired contrasts retained 2,000 valid resamples. Peak reported worker RSS was 399,680 KiB.

Every frame retained abstention, ineligibility and publication denial. Joint-channel order ranges exceeded 0.10 for 51 to 3,520 queries per frame. Only Cora showed lower point losses on both metrics versus the independent channel. The finite design and reused frames establish no deployment ranking, independent validation or qualification of earlier failures.
