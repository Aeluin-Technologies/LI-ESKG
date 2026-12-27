# Independent defensive implementation review of H2

**No outstanding blocker for the private synthetic reference.** Reviewed 4c80cb08f46d840a6c462b51dde37e467bd43065 against RecoveryExtension.md and the H1 boundary conditions. Local staging matched all 525 tracked files at that revision. I inspected the supplied artifacts without launching builds.

## Admission and isolation

The two Bazel workers explicitly select a registered study. The enum binds H1 to root 20261230 and one block, H2 to root 20261231 and sixteen blocks. The selected root reaches all eight purposes, including validation and permutation. Estimation receives only five checked counts with fixed denominators, the posterior generator and the registered budget. No latent signs, test labels or validation outcomes enter the fit. This separation relies on the fixed harness in one process.

The sampler reuses one generator per replicate. Each block contains 16,384 proposals. It copies admissible draws in order into a fixed 8,192-row buffer and stops after the first complete block of retained draws. Scratch scales with one proposal block. Exhaustion returns no sample and prevents batch qualification. The hard ceiling is 262,144 proposals per replicate or 262,144,000 across H2. The supplied reports expose aggregate diagnostics only. Errors remain sanitized and neither study grants publication or identity authority.

## Evidence and limits

[fit7b](https://app.buildbuddy.io/invocation/21ffd624-e8dc-46c4-8b35-745ec9b38ead) executed and passed all three targets. The four preliminary tests include ordered equality with a concatenated stream across a first-block shortage, refusal at both caps, seed checks for every purpose and finite, strict oracle comparisons. I compared the H1 report with fit7a after removing worker, usage and seconds. All remaining fields matched exactly. H1 remains indeterminate with eight shortages.

H2 completed 1,000 replicates using 1,009 blocks (16,531,456 proposals), at most four per replicate. Seven first blocks fell short. The first-block minimum was 2,062 and the mean was 15,611.735. No terminal shortages occurred. Coverage ranged from 94.3% to 96.4% and median absolute standardized bias was 0.01653. The local criterion passed while abstention remained true, publication false and eligibility false. Peak RSS was 228,808 KiB on an unverified reference topology.

Both root and proposal allowance changed. The two batches cannot isolate a causal effect of the allowance. H2 neither revises the H1 failure nor establishes recovery outside the specified verified-group design.
