# Supplement H2 — bounded independent rejection with more proposals

H1 failed its complete-batch gate on
[9c149e1](https://app.buildbuddy.io/invocation/feaf2f6c-1b15-4f20-aca0-e6f8a7f144f4).
Eight of 1,000 replicates supplied fewer than 8,192 admissible proposals.
The minimum was 5,079 of 16,384. Leave H1 indeterminate. Never fill
in, replace or select its failed replicates.

Keep every model, estimand, design, null example, score, threshold,
diagnostic, draw count and withholding rule of [H1](RecoveryProtocol.md).
Use a new disjoint root 20261231 in place of 20261230 for **all** eight
purposes on all 1,000 replicates. The sole algorithmic difference is the
proposal allowance. Use up to sixteen sequential blocks of 16,384 proposals
from one uninterrupted stream, retaining the first 8,192 admissible in
order. Stop after the block containing acceptance number 8,192. This targets
the same conditional law, since every original proposal is iid and previous
successes cannot affect the proposal distribution. Quantile and coverage
precision still depend on the 8,192 retained draws. Never launch another
block after the fixed cap. Use a fixed buffer for the retained rows and
one block of scratch. Withhold the entire batch if any replicate falls
short. No additional study after a shortage under this protocol.

Report mean and minimum admissible proposals in the first block, number
of first-block shortages, total and maximum blocks, and final shortages.
Validate equivalence to a single concatenated proposal stream on a fixture
with a short first block, refusal at the cap, and exact replay of H1.
Maintain private synthetic scope and aggregate reporting only.

Adopt the [mathematical](MathRecoveryResults.md) and
[boundary](SecurityRecoveryResults.md) conditions. Explicitly require
finite oracle values and strict absolute error below 1e-10. Changes of
both stream root and proposal allowance prevent a causal comparison of
the two batches. Only H2 changes the root and the maximum block count.
