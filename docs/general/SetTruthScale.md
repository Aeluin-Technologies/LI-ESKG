# T1 scale control for set-valued histories

[SetTruthProtocol](SetTruthProtocol.md) governs this separate simulation.
The three jobs assess the cost of the same private Rust path on independent
synthetic populations. No labels are learned, no calibrated decision is
claimed and no output can authorize a publication.

## Frozen workloads

Run the following modules under separate BuildBuddy targets in the pinned
Python environment, without test-result cache. The numbers below are
design sizes and static reservations, never observed timings.

| Module argument | Reports | Entities with 320 reports | Entities with 2 reports | Guides | Queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| `python -m general.truth_scale 504` | 504 | 1 | 92 | 8,000 | 16 |
| `python -m general.truth_scale 864` | 864 | 1 | 272 | 8,000 | 16 |
| `python -m general.truth_scale 4096` | 4,096 | 6 | 1,088 | 200,000 | 16 |

Each cohort is evaluation-only. There is no fit, support search, trial
selection or transfer of estimates from another cohort. The simulator
namespaces every entity, instrument and time by the workload size.
Entity ordinals are local to the evaluator. Instrument indices 0 through
15 and valid ticks 1 through 320 have meaning only within that size.
The two equiprobable global scenarios are indexed locally by 0 and 1.
The simulator draws one scenario per population. Its realization stays
private. Only the two possible instrument designs and their weights
enter the model. The same separation holds for the four possible
trajectories and the realized history of each entity.

Use CPython Random with string seeds `T1/20270111/{n}/{purpose}` for
`entities`, `events`, `measurement` and `order`. The first draws the shared
scenario and then each history. The second draws times, sources and
independent exogenous context. The third draws shocks and reporting
stages. The last shuffles reports together with their scoring keys.
The solver seed is 20270111. The row payload excludes simulation keys,
realized scenario, latent sets, distortions, shock and entity assignment.
The evaluator retains only a separate vector of entity ordinals for
constructing the sixteen binary outcomes once inference has completed.

## Measurement design

Each long entity contributes one report at every valid tick. Short
entities contribute two reports at different uniformly sampled valid
times. Observation lags are uniform from 0 to 3 ticks, recording lags
from 1 to 4 additional ticks. All effective reports are visible at cut
330. Instrument and entity epochs start at 0 and 161. An instrument can
already have changed while a measured value belongs to the old version.

Each of 16 fields has two options and supports singleton or simultaneous
truth. The four histories have equal base weight. A log potential of
0.35 favors simultaneous membership of option 1 in field 0 and option 0
in field 1 at tick 1. A log potential of −0.15 applies to option 0 in
field 0 at tick 161. The generator samples from this tilted finite
support. See [the generator](../../benchmarks/identity/general/truth_scale.py)
for each fixed history and source profile. One shock is sampled per
report, shared across all fields. A true option must survive detection
and omission. A false option can appear through an initial error or
through introduction after correct rejection. Fields cycle through
conditional MCAR, MAR on the exogenous bit and MNAR on the hidden
cardinality. Unchecked reports are missing. Checked empty sets remain
observations.

Only agreements of checked field-0 sets generate guide pairs. Iterate
posting groups by first appearance in the shuffled roster and keep the
first budgeted combinations. Sort these pairs and take every 500th
pair on the standard workloads or every 12,500th on the large workload,
starting at offset zero. The first four queries are critical and the
remaining twelve exploratory. The private anchor uses the first shuffled
checked field-0 report valid at or after tick 161 and earlier tick 1.
This rule does not use a hidden entity assignment. It need not select
an entity with 320 reports. Neither the anchor nor row-specific
probabilities are exported.

## Reservations and execution controls

The adapter chooses `indexed_collapsed` from the roster and guide counts.
A different route fails the check. This kernel integrates trajectories
and scans the full support through an index. The guide count affects
routing and storage. The guides do not exclude any possible partition.
Four chains each discard 512 sweeps and retain 1,024 worlds. The solver
has 100,000,000,000 work units and 536,870,912 bytes. The table includes
the explicit private-anchor reservation. The emission bound is separate.

| Reports | Option checks per branch | Anchor work | Total reserved work | Total reserved bytes |
| ---: | ---: | ---: | ---: | ---: |
| 504 | 129,024 | 165,166,880 | 2,362,322,544 | 18,365,952 |
| 864 | 221,184 | 283,143,200 | 4,210,001,776 | 30,830,592 |
| 4,096 | 1,048,576 | 1,342,308,384 | 21,508,735,344 | 148,879,360 |

The worker checks these reservations against the Rust response. It
retains separate 16 MiB request, 256 MiB private response and strictly
below 256 KiB aggregate output ceilings. It calls the existing
[scale utilities](../../benchmarks/identity/general/scale.py) to verify
eight online and available CPUs and 32 GiB of physical guest RAM with
no tighter known quota. A scheduler request alone is insufficient.
Process accounting includes peak Linux RSS, CPU time and I/O counters.
Wall time spans guest inspection, simulation, indexing, serialization,
inference, decoding, diagnostics and scoring. It excludes environment
setup, imports and final aggregate printing. The reference flag tests
only verified infrastructure, elapsed time ≤1,800 seconds and peak RSS
≤16 GiB. Published performance gates remain separate. A failed
admission or solve produces a refusal and a nonzero worker exit.

## Interpretation

The comparison uses identical selected queries and a fixed M-EP prior
with lambda one and discount zero. Before measurement the match and
nonmatch probabilities are 1/(n+1) and n/(n+1). The descriptive
`conditional_comparison` uses both positive conditional tails returned
by the sampler. The `empirical_diagnostic` separately scores the same
events using the retained joint worlds. An empirical zero for a realized
event yields the literal string `infinite` and increments the impossible
count. Neither estimator fills in for the other. The Brier loss uses
the opposite tail directly. The output also gives the mean predicted
match probability and the number of positive queried links.

These queries condition on observed agreement, share observations and
can come from one posting group. Entity sizes were fixed by design,
while the solver retains its M-EP prior. Sixteen such queries cannot
support a population calibration or comparative accuracy claim. The
[original M2 rules](Protocol.md) on proper scoring for qualification
remain unchanged. The worker applies `posterior.diagnose` to the required
scalar, scenario and pair traces, preserving indeterminate status and
counts of defined metrics. Each JSONL result has protocol `T1_scale`,
`eligible=false`, `abstain=true` and `publication=false` independently
of runtime and diagnostic outcomes.
