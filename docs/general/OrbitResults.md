# Do identical exact marginals alone rule out the real-data target?

**No point criterion is excluded by this bound.** There is also no pass.
The calculation deliberately gives each group of indistinguishable pairs
the best constant probability using the test labels. Even these optimistic
losses can be positive. The experiment bounds the exact L1 target before
sampling. It cannot separate the remaining effects of model specification
and simulation error.

[Protocol](OrbitProtocol.md) · [Aggregate data](supplements/general_orbit.jsonl) ·
[Mathematical review](MathOrbitResults.md) · [Boundary review](SecurityOrbitResults.md)

Under the L1 urn, a prefix observed once in its field contributes the same
base mass to every partition. Only its presence matters for the remaining
partition-dependent term. For instance, if two rows both have a unique
first prefix and the same repeated second prefix, exchanging them preserves
the exact posterior. Their probabilities of matching a third row must be
equal. If the third row truly matches only one of them, any common prediction
incurs positive loss. This holds even when the unique strings have very
different training frequencies. The calculation uses the exact projected
prefixes before testing uniqueness and preserves absent fields separately.

| Panel | Positives in mixed groups | Brier floor | Splink Brier | Log-loss floor | Splink log-loss |
|---|---:|---:|---:|---:|---:|
| Spend | 32 / 88 | .000164 | .000362 | .000557 | .003129 |
| Restaurant | 0 / 43 | 0 | .000100 | 0 | .000621 |
| Cora | 25 / 169 | .001078 | .002186 | .003218 | .013787 |
| Abt–Buy | 238 / 257 | .003117 | .003899 | .012452 | .025581 |
| Amazon–Google | 71 / 138 | .001030 | .002423 | .004058 | .017008 |
| DBLP–ACM | 26 / 228 | .000246 | .000376 | .000728 | .002987 |

Mixed groups contain at least one positive and one negative query. For
Abt–Buy, the floor already consumes about 80% of the comparator Brier
score. On Restaurant every group is pure. A zero lower bound permits the
test-aware relaxation to assign perfect probabilities. It says nothing about
the ability to infer them from training data. The six full-field Splink
controls match the frozen L1 losses and denominators. All 24 checks across
two scores, two margins and six frames are inconclusive about feasibility.
The [failed sampler diagnostics](GroupResults.md) and four-domain gate
remain in force. No pair frequencies feed training or deployment.

## Reproduction

The initial [wire-up test](https://app.buildbuddy.io/invocation/8eb701dd-ede8-40fe-b5bb-5c88feea5691)
failed before the module was added. The [completed worker](https://app.buildbuddy.io/invocation/f4048423-a136-4572-a708-895befd87b22)
ran `//:general_orbit` at `3b650d50a5e1fe76ee33da29a6b8227541d774d6`
using the [pinned procedure](Implementation.md) with no test-result reuse.
The 534 tracked inputs matched their staged tree. The independent small
oracle checks both tails on both row orders. Additional tests cover
restricted frames, mixed and pure groups, permutation, malformed input
and the decision boundary. Only pooled statistics are exported.
