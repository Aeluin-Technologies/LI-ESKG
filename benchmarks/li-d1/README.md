# LI finite identity qualification

**Do not enable this blocking policy or assume refresh is faster.** In the [frozen protocol](protocol.md) the real buyer gate lost 55 of 88 positives. Conditional address fusion reduced pair F1. Sparse exact components were cheaper to solve from scratch. Retain the cold path and require a new independent holdout before changing either policy.

## Evidence and scope

Reused [Spend Network / enRichMyData](https://enrichmydata.eu) data through Roberto Avogadro, [Benchmark Datasets for Entity Linking from Tabular Data, version 1](https://doi.org/10.5281/zenodo.15888942), 2025, SN subset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The changes are normalization, entity-disjoint splitting, conversion of Wikidata entity labels to duplicate judgments, aggregation and timing. Attribution does not imply endorsement. No buyer fields or entity identifiers are redistributed.

The [evaluator](evaluate.py) retains labels in its own process. The [test driver](../../crates/li-inference/tests/qualification/study.rs) receives sizes and score values on stdin. The approved local adapter has no reference-label input. This is data separation by interface, without process sandbox qualification. No production authorization or durable commit was exercised. The common eight-variable backdrop uses one fixed supported assignment among 256 dense rows. This tests old-to-new domain index shifts when prefix observations arrive. Warm measurements refresh the same predecessor for each new query. Sequential insertions, bridges, retractions, changed grants and old-only revocation have separate Rust regressions.

Five independent processes each evaluated 1,360 groups in each of two runs. Each group used 32 keyed joint draws. Cold and refreshed worlds, action labels and draws agreed exactly. Independent Python enumeration agreed on the foreground action and all pair probabilities to 1e-12. Existing regressions check exclusion, relation consistency and bijections. The finite benchmark compares replay and does not establish empirical zero error for arbitrary tensor types.

## Buyer holdout

771 of 1,000 buyers had QIDs. 229 NIL records were excluded. Development used 267 records and evaluation used 504. Name bins had 0/173, 11/81 and 13/13 positives in development. Address-aware bins had 0/169, 6/65, 0/0, 0/4, 5/16 and 13/13. Empty bins therefore got the prespecified 0.5. Sparse calibration is a material limitation.

| Feature panel | TP / FP / FN | Pair P / R / F1 | B³ F1 | Coverage | Accepted group error | Within-gate Brier / log loss |
|---|---|---|---|---|---|---|
| Name | 23 / 0 / 65 | 1.000 / .261 / .414 | .963 | 1.000 | .048 | .01975 / .08472 |
| Name and address | 19 / 0 / 69 | 1.000 / .216 / .355 | .960 | .976 | .043 | .02368 / .09590 |

The gate retained 504 of 126,756 possible pairs. Gate recall was .375. Both unconditional log losses are infinite since omitted true links receive zero probability. B³ includes many singletons. Accepted group error concerns only each local assignment. This is a duplicate study with real procurement names and addresses, without independent time or source validation, NIL resolution, named-entity accuracy or catalog-scale retrieval. Repeating the same holdout adds timing observations only.

## Correlated synthetic channels

Means over five paired seeds, 256 groups per seed, 15 feasible worlds per group. The [raw summary](run-2/summary.json) retains noise counts, B³, pair counts, coverage and approximate 95% Student intervals over the five seed estimates. These intervals are exploratory. [Reliability](run-2/reliability.csv) uses within-gate pairs, excluding blocked negatives and misses.

| Method | Pair P / R / F1 | B³ F1 | Coverage | Accepted group error | Brier | Log loss | Mean absolute error of draw estimate |
|---|---|---|---|---|---|---|---|
| Single | .801 / .581 / .672 | .948 | .760 | .332 | .0790 | .2600 | .0333 |
| Naive fusion | .738 / .699 / .717 | .949 | .871 | .354 | .0773 | .2702 | .0218 |
| Correlated | .835 / .599 / .697 | .952 | .746 | .306 | .0724 | .2414 | .0321 |
| Correlated under drift | .556 / .443 / .492 | .919 | .668 | .481 | .1412 | .4568 | .0375 |

The correlated model had lower average Brier and log loss than naive fusion, with lower recall and pair F1. Drift substantially worsened all three scores. These stylized panels use known rates. The naive panel deliberately misspecifies one joint energy to quantify a statistical failure. No repeated root is admitted as a second factor.

## Resource observations

The [initial run](run-1/summary.json) measured cold / refresh p50 of 10.83 / 17.38 µs. Its RSS field is a cumulative children high-water mark. The [repeat](run-2/summary.json) added phase clocks and per-process macOS time counters with identical quality counts, draw metrics and reliability. Raw nanoseconds are in [initial timings](run-1/times.csv) and [repeat timings](run-2/times.csv). Slow trials are retained.

| Window | Repeat p50 / p95 / p99, µs |
|---|---|
| Fixture construction and provider admission | 131.54 / 141.50 / 156.58 |
| Cold | 9.88 / 12.00 / 13.58 |
| Refresh | 15.88 / 18.92 / 21.67 |
| 32 refreshed draws | 1.50 / 1.79 / 2.08 |
| Replay, comparisons, decisions, extraction | 22.38 / 25.17 / 29.50 |

The small constrained chain has almost no supported rows. Matching full dependencies and reauthorizing both generations cost more than rescoring it. The separate dense ten-bit fixture in commit `1420500` showed the opposite result. No universal acceleration follows.

Process medians in the repeat were 7.26 ms launch (including the profiler and Rust harness), 0.172 ms predecessor setup, 0.292 ms warm-up, 269.95 ms streamed work, 278.62 ms wall and 271.18 / 4.27 ms user / system CPU. Peak RSS ranged from 8,208,384 to 8,290,304 bytes. Median finite backlog throughput was 4,881 paired groups/s including stdin, comparisons and output, excluding Python fitting and external oracle time. CPU and RSS cover both methods together. Separate allocation and steady-state RSS profiles, service queues, cancellation latencies and distributed isolation remain unmeasured. Five local processes cannot qualify production tails.

## Reproduction on macOS

Use the archive in [the frozen manifest](protocol.md), pass its path as the first argument to the evaluator and use a new output directory. The script verifies its hash. The benchmark executable from run 2 had SHA-256 `7db94e4b943f4d39707878939079574ff20012322899f8a1588a296a91d79374`. Binary hashes can depend on the build root. The release executable was produced with isolated `RUSTFLAGS='--cfg li_d1_workspace'`, debug profile symbols off and incremental compilation disabled. The reference host used uv 0.13.10 and Python 3.13.15. Run from the repository root.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 RUSTFLAGS='--cfg li_d1_workspace'
cargo test --locked --release --no-default-features -p li-inference --test finite qualification_panel
uv run --offline --no-project --python 3.13 python -B benchmarks/li-d1/evaluate.py \
  "$ARCHIVE" "$FINITE_TEST_EXECUTABLE" "$NEW_OUTPUT_DIRECTORY"
```

Set `FINITE_TEST_EXECUTABLE` to the exact binary Cargo reports for the finite integration test. The additional profiling wrapper in the second run expects Darwin `/usr/bin/time -l`. For the initial uninstrumented protocol use commit `14dc4d4`. No timing threshold was tuned after evaluation.
