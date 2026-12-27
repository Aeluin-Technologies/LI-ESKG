# Direct candidate recall protocol, revision 2

The [frozen v1 study](retrieval-v1.jsonl) selected 56,855 of 61,075 Cora
pairs, including 55,923 pairs from the document strategy alone. The 6.91%
reduction failed the 20% gate. **The three original panels are development
regressions for this change.** Freeze this revision before observing any
of its scores. Keep the same direct recall ≥ 0.95 and pair reduction ≥ 0.20
thresholds separately on every panel, including both new holdouts. Any
duplicate or off-roster proposal is an error. Publish all failures.

## One change to selection

Use contiguous seven-code-point fragments when a strict majority of
nonempty names in this **authorized panel** have at least 32 code points.
Otherwise retain the original trigrams. Count spaces as before. Shorter
strings than the selected width emit no document tokens. This reduces
matches on incidental short fragments in long titles. The width is an
unsupervised population statistic that depends on the entire roster.
Recompute it after any change to the authorized population, including
revocations. Pin both the policy version and selected width with the whole
projection. The discontinuity at the majority boundary can change support
even for unchanged rows. This choice is an experiment on bounded panels.

Keep the five true Splink passes, two chunks per axis, illustrative scoring
parameters, context references, native collector, provenance checks, costs
and direct-pair metrics from [v1](retrieval.md). Charges include the width
selection in wall time. Neither labels nor gold ordering are available to
providers. Never use connected-component closure to count a hit. Interpret
single process timings and cumulative Linux RSS as diagnostics only.

## Populations

1. Reuse the exact v1 synthetic and [Spend Network](https://enrichmydata.eu)
   panels and v1 Cora sample. Cite Roberto Avogadro,
   [Benchmark Datasets for Entity Linking from Tabular Data, v1](https://doi.org/10.5281/zenodo.15888942),
   2025, SN under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
   Apply the same normalization, fold and Wikidata label conversion.
2. Hold out previously unseen publications in [Cora](https://github.com/cleanzr/cora/tree/70e32d5d2e947407015de334a99bfaf35138d3ed)
   by Rebecca Steorts, Andee Kaplan and Srini Sunil
   ([CC0](https://cleanzr.r-universe.dev/cora/doc/manual.html)). Reuse the
   pinned files, exact sizes, object IDs and normalized title and author
   extraction. Starting with the original 350 IDs, exclude every citation
   reachable via published positive edges in either direction. Take at most
   350 remaining citations in the same SHA-256 order. Evaluate only published
   direct positives among selected rows. Unknown or erroneous gold links
   can compromise entity disjointness. This conditions the sample on avoiding
   previously represented publications and favors smaller clusters. A
   panel with zero labeled positives cannot qualify.
3. Independently generate 180 new entities with two noisy source records
   each, seed 91237. Draw two names from a fresh 96-token vocabulary, a
   locality from 24 alternatives and postal code from 48. Randomly reverse
   token order, independently delete one character and drop a name, replace
   locality and suppress postcode with probabilities .5, .7, .05, .2 and .4
   respectively. Shuffle before assigning positions and evaluate all pairs.
   No training, threshold adjustment or retry with a different seed.

Reuse the environment and BuildBuddy input restrictions of v1. Run from
the repository root with the matching native extension installed.

```sh
PYTHONPATH=benchmarks/li-d1:providers/splink/src python -B benchmarks/identity/retrieval_v2.py
```
