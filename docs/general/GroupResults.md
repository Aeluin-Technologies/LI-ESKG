# Changing the update without changing the observation law

[Prespecified comparison](GroupProtocol.md) · [Independent mathematical review](MathGroupResults.md) · [Boundary review](SecurityGroupResults.md)

**All twelve runs withhold qualification.** G1 moves whole groups of two
through six rows when they share a field value in their current block.
This lowers the number of large disagreements in every frame. Across
451,717 queries the count falls by 85.28%, from 25,771 to 3,793.
The maximum still exceeds 0.10 in every frame. These counts weight each
query equally. Queries from one population are dependent.

GG performs two ordinary Gibbs passes. FG performs one restricted group
pass followed by the same ordinary pass. Only the second pass contributes
a saved world and endpoint estimates. Both use the normalized L1 observation
law, M-EP(1,0), the same initial partitions, four chains, 128 warmup and
256 retained iterations. The first two numeric columns count queries with
conditional interchain gap above 0.10. The next two columns are conditional
log-loss, separate from the empirical scores.

| Test frame | GG gaps | FG gaps | GG loss | FG loss | Maximum FG gap | FG mean tails below 2⁻⁵³ |
|---|---:|---:|---:|---:|---:|---:|
| [Spend](supplements/group_sn.jsonl) | 5,529 | 485 | .028707 | .027639 | .42172 | 10 |
| [Restaurant](supplements/group_restaurant.jsonl) | 197 | 14 | .004854 | .004674 | .17539 | 0 |
| [Cora](supplements/group_cora.jsonl) | 4,179 | 179 | .116228 | .052166 | .29575 | 427 |
| [Abt–Buy](supplements/group_abt_buy.jsonl) | 4,165 | 1,216 | .101880 | .098334 | .99998 | 4 |
| [Amazon–Google](supplements/group_amazon_google.jsonl) | 3,803 | 980 | .030877 | .029699 | .99892 | 0 |
| [DBLP–ACM](supplements/group_dblp_acm.jsonl) | 7,898 | 919 | .031140 | .017857 | .94450 | 7 |

On Restaurant, both conditional tails of all 32 sampled queries pass their
screen under FG. The full frame still contains 14 excessive gaps. Keeping
that check changes the interpretation of a favorable sample. Every
empirical log-loss is infinite. Its paired difference is withheld.
Conditional log-loss intervals exclude zero only for Cora and DBLP–ACM.
They resample entities while conditioning on particular fitted trajectories.
The corresponding Monte Carlo errors are unknown. Both schedules target
the same posterior, so these discrepancies measure sensitivity of finite
estimates. The sum of mean-tail warnings rises from one to 448. This
cannot count individual transitions affected by finite precision.

FG changed 210,563 of 689,743 eligible placements including warmup.
Solver and wire CPU time varies from 1.03 to 13.34 seconds for GG and
1.21 to 16.94 seconds for FG on these single runs. Work limits, sampled
queries and storage ceilings are matched. Actual workloads differ.
No schedule is promoted and no efficiency claim follows.

## Reproduction

The [initial behavior test](https://app.buildbuddy.io/invocation/9178bb75-2e3f-4785-96ad-2ca5023febd2)
failed because the old wire refused the schedule. The [first implementation](https://app.buildbuddy.io/invocation/1417a0df-5bb7-4646-a438-26eb877c1bc3)
passed native, workspace and private-wire checks. [Elementary flows](https://app.buildbuddy.io/invocation/462945fd-eb7a-4f3f-b303-0a457614a513)
were checked against independently enumerated masses on the 203 six-row
partitions before the [panel run](https://app.buildbuddy.io/invocation/8bbd3472-a69f-4b12-b855-1743a75c6b3f).
At commit `4479fbb72553fe80c0870c32607c638910b169a3` run the six
`//:group_*` targets listed in the [manifest](supplements/manifest.json)
plus `//:native` and `//:general_literal_tests` using the pinned
[BuildBuddy procedure](Implementation.md) without test-result reuse.
All 506 tracked files matched the staged tree by mode and content.
