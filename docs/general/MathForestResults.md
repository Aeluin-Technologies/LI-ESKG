# Independent mathematical review of F1

**Decision.** Accept the private finite-order diagnostic at `674d2dc5d76988ea5c1a1b3889d8e60c6dad8636`. The joint depth proxy does not demonstrate a reliable advantage over the product of its marginals. Retain all qualification vetoes and abstention.

## Implementation and evidence

I reviewed the source and matched the staged solver, evaluator, tests and runner to the Git blobs. The [oracle](https://app.buildbuddy.io/invocation/2d2ad5d2-2a62-4747-a1f2-618137484985) and [panel run](https://app.buildbuddy.io/invocation/01ca10f5-efcc-4c03-b52a-022f1359b7ae) passed their targeted checks. All six staged JSON snapshots match the corresponding panel outputs. Query and positive counts and both losses of the prevalence and Splink controls match frozen L1 exactly.

Training alone determines both urn strengths and the smoothed depth table. The other channel preserves both depth marginals and still shares a parent. Matching prefixes have identical cylinders, so using the child's cylinder on a match is valid. Strictly earlier observable counts make the posterior pointers independent conditional on order. The two recurrences include root mass only in the separation tail. Both tails return to original coordinates. Each channel normalizes its own likelihood over the same 100 order indices, retaining multiplicities. Absolute log evidence restores the common reference and uniform order prior. The implementation recomputes the reference to check invariance. The maximum observed spread was 3.64 × 10⁻¹².

The independent finite-alphabet oracle sums all pointer vectors through eight rows, checks partition masses, absolute evidence, both tails and order mixtures. Separate cases exercise masks, unseen scalars, termination, the no-copy prior and numerical refusals. Positive order weights and weighted tails are checked. For future robustness, adding the urn strength after subtracting the current presence indicator from the integer cumulative count avoids cancellation for very small strengths. I found no affected result on these frames.

## Observed scores

Columns with two entries give independent then joint. AP is average precision for the joint channel.

| Panel | Brier | Log-loss | ECE | Calibration slope | AP |
|---|---|---|---|---|---:|
| Spend | .000920 / .001049 | .003745 / .004173 | .001098 / .001431 | .7304 / .7386 | .4233 |
| Restaurant | .000146 / .000147 | .000785 / .000868 | .000515 / .000600 | .9427 / .9869 | .9300 |
| Cora | .003191 / .003158 | .011625 / .011553 | .003117 / .003062 | 1.2135 / 1.2324 | .9018 |
| Abt–Buy | .006564 / .007035 | .024648 / .026200 | .010082 / .011088 | .6494 / .6335 | .1546 |
| Amazon–Google | .002348 / .002354 | .013088 / .013086 | .002249 / .002113 | .9278 / .9270 | .2167 |
| DBLP–ACM | .000532 / .000534 | .002477 / .002479 | .000791 / .000779 | 1.1025 / 1.1127 | .9533 |

Both channels meet the ECE limit of .03 everywhere. Only Restaurant and Amazon–Google also meet the slope interval [.90, 1.10]. The independent DBLP–ACM slope exceeds the cutoff before rounding. Low pooled ECE can mask poor positive predictions. At the .90 threshold on Abt–Buy, joint pair coverage is 96.35% while 70.93% of retained positive predictions are false.

All paired differences have 2,000 valid entity resamples. Joint minus independent 95% intervals lie above zero on both losses for Spend and Abt–Buy and on log-loss for Restaurant. The remainder include zero. Amazon–Google alone improves both joint point losses over Splink. Its log-loss difference interval is [−.005478, −.002105] but its Brier interval [−.000372, .000335] includes zero. Against prevalence, the joint channel improves both point losses except on Spend and Abt–Buy.

Joint maximum conditional pair ranges span .374 to .595 across panels. On Cora one order receives .711 of posterior mass, with inverse squared-weight concentration 1.87. Exactness concerns the finite multiset only. Entity intervals condition on fitted values and these orders. The six reused frames, small complete training support on Restaurant (19 links), order sensitivity and pointwise contrasts preclude generalization, simultaneous noninferiority or deployment claims.
