# Direct candidate recall protocol, revision 1

Freeze before inspecting these retrieval results. Report each population separately.
The gate for a useful small-panel result is direct recall ≥ 0.95 and pair reduction
≥ 0.20 **on every panel**, with zero duplicate or off-roster proposals. Report
every miss and any failure of the gate. Preserve the frozen experiment if a
later protocol changes the threshold, features or selection. These gates do not
establish production suitability or independence of individual pairs.

## Inputs and provenance

* Reuse the [original protocol](../li-d1/protocol.md) and its unchanged
  [buyer loader](../li-d1/panel.py) on the [Spend Network](https://enrichmydata.eu)
  procurement table in Roberto Avogadro, *Benchmark Datasets for Entity Linking
  from Tabular Data*, [version 1](https://doi.org/10.5281/zenodo.15888942),
  2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Retain exactly the original normalized entity-disjoint evaluation fold,
  excluding NIL. Check the original 504 rows and 33 of 88 retained positives
  by consecutive sorted triples before measuring the new policies on all
  126,756 pairs. No training or tuning on these 504 rows. This previously
  examined holdout is a historical regression panel.
* Independently evaluate [Cora](https://github.com/cleanzr/cora/tree/70e32d5d2e947407015de334a99bfaf35138d3ed),
  Rebecca Steorts, Andee Kaplan and Srini Sunil, [CC0](https://cleanzr.r-universe.dev/cora/doc/manual.html).
  Use the raw tagged references and the published positive id1/id2 pairs.
  Choose the 350 smallest SHA-256 digests of the ASCII decimal citation
  IDs, independently of labels. This fits one worst-case Splink call
  (61,075 pairs). Evaluate all pairs of those 350 rows. No gold clustering,
  sequence similarity or ID adjacency enters retrieval. Results apply only
  to this deterministic sample. The parser normalizes titles and author
  strings with the original buyer transformation. A missing title stays
  missing. Year is deliberately omitted from the structured profile.
* Generate 120 synthetic entities with three observations each, seed 71017.
  Use random word sequences, shared localities and postal codes. Perturb
  names, omit postal codes and change locality on independent schedules.
  Include collisions and shuffle before assigning row positions. Entity
  labels are used only by the evaluator.

Fetch public inputs only on BuildBuddy. The loader checks the original
Zenodo SHA-256 and exact Cora blob lengths and Git object IDs at the pinned
commit. No raw fields, row identifiers, labels or pair lists are persisted
as benchmark output. No reliable temporal holdout or cross-source entity
correspondences are available here. The data sources are different domains.
No parameters are learned, pooled or transferred from the labels.

## Rules and measurements

1. Call the real Splink 5 batch adapter, with two chunks per axis, the
   provider's five passes, term frequencies and Jaro-Winkler comparisons.
   Supply name and postcode for procurement and synthetic records, title
   alone for Cora. Use fixed illustrative parameters only to run the engine.
   Keep every blocked pair regardless of score. Discard scores. Record
   first-admitting rule counts separately from strategy ablations.
2. Reuse the contiguous three-code-point name predicate from
   [the previous candidate experiment](https://github.com/Aeluin-Technologies/LI-ESKG/pull/10).
   Encode unique trigrams, including spaces, as sorted document references.
3. Link common nonempty street or locality values by separately namespaced
   context references. For Cora use shared author tokens of four or more
   characters. Keep the same eligible universe as step 1.
4. Use the same native candidate union as the LI factor layer. Charge each
   offer, retain all supporting providers and never expand connectivity into
   extra pair judgments. Empty channels are measured. Return only aggregate
   metrics. Compare each strategy and the union with the same direct positives.
   Record leave-one-out losses of candidate count and true links, recall,
   missed positives, reduction, degrees including isolates, elapsed time,
   deterministic native work and process peak RSS. The full wall timer covers
   projection, encoding, Splink, the native call and output conversion. It
   excludes download, normalization and label evaluation. Per-provider native
   times exclude upstream work. Linux peak RSS is cumulative across panels.
   A single run supplies diagnostic costs only.

The binding consumes one immutable public benchmark projection. It uses no
live grants, writes no identities and has no access to production history.
Test runs check fixture rejection, unchanged historical support and population
alignment. Execute in the locked Splink environment with the matching native
extension installed on the remote Linux worker, from repository root.

```sh
PYTHONPATH=benchmarks/li-d1:providers/splink/src python -B benchmarks/identity/retrieval.py
```
