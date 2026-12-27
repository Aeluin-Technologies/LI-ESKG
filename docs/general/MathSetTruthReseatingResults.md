# Independent mathematical review of T5 results

Reviewed the seven af9f8e3 aggregates (BuildBuddy 08729ced-a045-45d2-84c5-532996195a05), six archived T4 comparators and the gate at 9dacb53. No blocking numerical or denominator discrepancy found. This review used archived results and static inspection only.

For eight rows, agreement across enumeration of 4,140 partitions and 65,536 history paths per scenario, exact Rust outputs and deterministic reconstructions was within 7.82e−14. Maximum pair error against the exact target was 0.02342 from DP draws and 0.00908 conditionally. M-EP gave 0.01431 and 0.00206 respectively. These estimates share a simulation. Joint empirical total variation remained 0.2891 and 0.2795. Tail ESS was unavailable on 30 and 31 of 33 traces respectively.

| DP rows | Recall range T4 → T5 | Maximum empirical pair gap T4 → T5 | Maximum conditional gap T4 → T5 |
|---:|---:|---:|---:|
|504|0.22171 → 0.01382|0.25488 → 0.04199|0.23724 → 0.01076|
|864|0.34338 → 0.00907|0.39453 → 0.04395|0.37239 → 0.01043|
|4096|0.14712 → 0.00534|0.41699 → 0.03613|0.41441 → 0.01323|

DP agreement improved on sampled worlds as well as conditional estimates. At 4,096 rows DP recall was 0.70725 with pooled precision 0.12576 and about 1.51 million false links per draw. Empirical Binder loss improved only on the largest DP frame. M-EP recall stayed near 0.00089 there. Its conditional estimates respect the ceiling, and its empirical pair gap increased slightly at 504. Inference plus decoding was faster in all six single runs.

The gate checks archive digests, matched requests and selections, five disjoint pair strata, chain totals, conditional ceilings and refusal flags. Signed differences preserve undefined strata. The selected 16 pair traces differ in scope from the full-population overlap. Only 3–10 of 21 diagnostics were valid per scale arm. Reused populations, one seed and undefined tails preclude convergence, calibration or model-selection claims. Retain abstention throughout.
