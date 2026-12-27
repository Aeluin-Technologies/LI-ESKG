# T3 preregistration — transfer to unseen instruments

## Paired question

Does a separate stage audit improve prediction on a new six-report
panel when only the shared hyperstate weights transfer? Freeze this
design before scoring. Each of 1,000 independent replicates has its own
audit, population hyperstate and test panel. Within a replicate both
arms use exactly the same observations and possible histories.
The baseline uses (0.5, 0.5). The transfer arm uses only the ordered
pair of posterior weights from Rust `calibrate`. Change no other input.
Call the typed [T1 solver](SetTruthProtocol.md) twice with M-EP(1,0),
final concentration six, all 15 unordered pairs, no guides and the same
anchor. Require exact enumeration of 203 partitions. Integrate the
scenario once across all blocks. Test reports can update that common
scenario within either solve. They never enter calibration.

Apply the [mathematical](MathSetTruthAudit.md) and
[boundary](SecuritySetTruthAudit.md) reviews. The transfer and
[rate recovery](SetTruthRecovery.md) experiments are independent.
A transfer audit has at most 256 stage trials and 512 state updates.
Bound each calibration request and response to 16 KiB in UTF-8.
Keep fixture and repeatability checks outside the measured run.

## Frozen generator

For replicate k from 0 through 999 use separate CPython 3.13
`random.Random` streams seeded with `T3/20270111/{k}/{purpose}` for
`hyper`, `audit`, `local`, `partition`, `history` and `report`.
Generate in the order below. Use `random() < p` for Bernoulli draws
and `betavariate(a,b)` for each rate. Index entities and instruments
by (replicate, cohort, local ordinal). Audit instruments 0 and 1 operate
at ticks 0–5, test instruments 2 and 3 at ticks 10–18, remapped to
local indices 0 and 1 only inside the test projection. All audit units
are independent of the test entities conditional on the hyperstate.

1. Draw hyperstate g by `hyper.randrange(2)`. Beta shapes in stage order
   sensitivity, specificity, omission, introduction are
   `[(18,2),(19,1),(1,19),(1,19)]` under g=0 and
   `[(14,6),(15,5),(4,16),(3,17)]` under g=1 for clean instruments.
   Under either g, degraded instruments use
   `[(11,9),(12,8),(6,14),(5,15)]`.
2. In source-major then field-major order over two sources and two
   fields, draw four independent clean rates from `audit` for each
   stratum. Directly verify 16 member and 16 nonmember opportunities
   on distinct audit units in the clean regime. Draw detection then
   omission only on detection for each member. Next draw rejection
   then introduction only on rejection for each nonmember. Supply
   the six counts with epoch zero and degraded false. These four
   comparable clean strata share g. The degraded profile is external
   and receives no audit. Only direct, verified stage trials count.
3. Draw fresh local rates with `local` for the two test sources,
   both fields, then clean and degraded in that nested order. Hold
   the four rates per stratum fixed across rows. The two arms use the
   corresponding conditional Beta **means** for unknown instruments.
   This approximates the posterior predictive distribution whenever
   options or rows share rates, even for one field with two members. It omits residual within-stratum
   uncertainty even though the partition computation itself is exact.
   Neither arm receives realized rates or local audit estimates.
4. For row i from 0 to 5 draw `partition.randrange(6+i)`. Tickets below
   six start a new entity. Other tickets join row ticket−6. On each
   birth draw `history.randrange(4)` once. The four equiprobable
   histories below use two binary vocabularies, classes (0,1,0,1)
   and no extra tilt. Each cell gives the two simultaneous truth sets.

| History | From tick 10 | From tick 13 |
| --- | --- | --- |
| 0 | {0}, {0} | {0}, {0} |
| 1 | {1}, {1} | {0,1}, {1} |
| 2 | {0,1}, {1} | {1}, {0} |
| 3 | {0,1}, {0} | {0,1}, {0} |

5. Row i uses local source i modulo two, valid tick 10+i, observation
   tick 11+i, recording tick 12+i and common cut 18. Both instruments
   start at tick 10. From `report` draw context with probability 0.5,
   then one shock for the whole row with probability 0.1 for source
   zero and 0.25 for source one. In field order draw absence first.
   Field zero uses MNAR rates 0.08 and 0.22 for singleton and multiple
   truths. Field one uses MAR rates 0.05 and 0.20 for false and true
   context. Skip absent fields. For a checked field visit options 0
   and 1 in order, drawing stages as in the audit. Report a detected,
   unomitted member or a failed rejection or subsequent introduction.
   Keep the empty checked set distinct from missing.

## Measurements and vetoes

Use the empirical mean of the 15 pair losses per panel as primary unit.
There are 15,000 pair trials and 1,000 independent panel means. Form
each paired difference within panel before Student inference with
k−1 degrees of freedom on k eligible panels. Checked empty entails
certain disagreement, so a structural zero opposing tail is valid.
Also score multiplicity at row 5 field 0, change since tick 10 and
disagreement with that checked set. A missing anchor has no disagreement
event. Report its count and condition that endpoint on the same checked
panels in both arms. Never select a replacement. For each endpoint report
trial and positive counts, mean forecast, Brier and natural-log loss.
Read both tails directly. Keep any impossible realized event as an
infinite loss with a count. Never clip, smooth or drop a failing panel.
Report means and paired transfer-minus-baseline differences with
descriptive two-sided Student 95% intervals over independent panel
summaries. Withhold an interval for nonfinite losses, fewer than two
eligible panels or zero sample variance. No multiplicity adjustment,
model selection, calibration or population superiority claim.

Verify stage weights against an independent log-Beta calculation,
known no-information and invalid-count cases, disjoint cohort keys,
repeatability, label isolation and equality of paired requests except
for weights. Compare typed world masses and both pair tails with the
[T1 oracle](SetTruthMethods.md) on the first and last panels. Check
anchor events by direct integration and require absolute errors below
1e−10. Preserve missing and empty cases in tests. Final reports alone
cannot identify the four stages. Observationally equivalent histories,
unknown transportability and the conditional-mean approximation remain
limitations regardless of the paired differences.

Cap execution at 1,000 audits and 2,000 exact solves on one BuildBuddy
worker, 600 seconds, 100 billion solver units and 512 MiB reserved
payload per solve under existing wire bounds. Emit one private aggregate
JSON line below 256 KiB with `protocol=T3_transfer`, `eligible=false`,
`abstain=true` and `publication=false`. A refusal or failed invariant
blocks a complete result. No labels, stage draws, histories or individual
predictions leave the evaluator.
