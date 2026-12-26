# Joint capture evidence

The [frozen protocol](multimodal-protocol.md) at `042517e` and [provider](../../crates/li-factors/src/multimodal.rs) at `1da8e69` use a single positive eight-cell agreement law per hypothesis. Each pair carries its canonical root union once. Missing comparisons sum over compatible cells before computing a likelihood ratio. A flat luminance grid counts as missing. For the empty complete gate there are five supported worlds and one shared birth. With ratio R the duplicate probability is R/(4+R). For an incomplete gate retain Outside and defer decisions because hidden allocations have no supplied law.

| Input | Synthetic TP / FP / FN | Synthetic Brier | EPIC TP / FP / FN | EPIC Brier |
|---|---|---|---|---|
| Vision | 0 / 0 / 1000 | .10585 | 0 / 0 / 4 | .24500 |
| Caption | 0 / 0 / 1000 | .12785 | 0 / 0 / 4 | .21185 |
| UTC | 930 / 800 / 70 | .09971 | 4 / 0 / 0 | .05380 |
| Joint | 800 / 80 / 200 | .04387 | 4 / 0 / 0 | .01133 |

The synthetic population is a weighted enumeration of the stipulated law. All 64 mask and agreement patterns matched the direct oracle within 1e-12 in both orders. Joint scoring traded recall for fewer false positives compared with UTC alone. [Per-case scores](multimodal-scores.csv) and [losses and counts](multimodal-metrics.csv) retain every modality ablation. The mask adds 1 for visual evidence, 2 for caption and 4 for UTC.

**EPIC is a duplicate-acquisition smoke test.** Four overlapping acquisitions produced sixteen dependent comparisons. All captions were identical. Every visual comparison met the coarse threshold, including all mismatches. Only UTC separated the pairs. The joint scores therefore demonstrate no independent discriminative gain from the other channels on these frames. No deployment calibration, person matching, multi-camera generalization or learned representation is established. The host must authenticate model weights, feature extraction, scope and source bindings. This opt-in adapter handles a single pair. The generic solver remains available for explicitly declared larger graphs.

## Audit and reproduction

Data and captions courtesy of the [NASA EPIC team](https://epic.gsfc.nasa.gov/about/api), NOAA DSCOVR spacecraft. [NASA media guidance](https://www.nasa.gov/nasa-brand-center/images-and-media/) applies. No endorsement implied. [Fixture](../../crates/li-inference/tests/multimodal/epic.tsv) columns are rendering, acquisition ID for evaluation only, seconds from UTC midnight, caption, 64 luminances in hex and SHA-256 of the original thumbnail. Each comparison uses neutral slots and one common archive-day source. Identifiers are excluded from the provider. No images or raw JSON are checked in.

Save [natural](https://epic.gsfc.nasa.gov/api/natural/date/2015-10-31) and [enhanced](https://epic.gsfc.nasa.gov/api/enhanced/date/2015-10-31) responses as natural.json and enhanced.json in a temporary directory. Respective SHA-256 values were `87ef93f972efc7d74693ed574d091c386713342ef4506f0bfdb058de4652907f` and `533685ff9d40716c4165750a15d0a818c5eb11c210baff6ff88f0042a1d05081`. For each of the earliest four rows by date fetch the published thumbnail at `https://epic.gsfc.nasa.gov/archive/{mode}/2015/10/31/thumbs/{image}.jpg`. In the same directory use macOS `sips -z 8 8 -s format bmp "$filename" --out "$filename.bmp"` per JPEG. The [extractor](epic.py) computes grayscale as (77R + 150G + 29B + 128) div 256. The Rust test needs only the checked-in features.

```sh
uv run --offline --no-project --python 3.13 python -B benchmarks/li-d1/epic.py "$DIRECTORY" | cmp - crates/li-inference/tests/multimodal/epic.tsv
cargo test --locked -p li-inference --no-default-features --test multimodal -- --test-threads=1 --nocapture
```
