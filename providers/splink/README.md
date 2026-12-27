# LI structured pair evidence

This optional Python adapter uses the [official MoJ Splink 5.0.0 release](https://github.com/moj-analytical-services/splink/releases/tag/v5.0.0)
(MIT, tag commit `d07960fe9a7e94f08ddb5cdb389ad210de9307ed`).
The [PyPI distribution](https://pypi.org/project/splink/5.0.0/) wheel has
SHA-256 `4b4b99a9d9d59f313a6bee766832d5632d33ff39083d153f5e9a5ab505325a1c`.
The isolated project pins DuckDB 2.0.0, PyArrow 27.0.0 and SQLGlot 30.41.0.
Use the committed uv lock. No dependency is added to the native resolver.

For the optional fuzzy, supervised and incremental profile see the
[v2 model and data contract](PROFILES.md). The following sections describe
the original exact profile. With the matching native extension, the
[private proposal bridge](../../docs/v2/Identity-Resolution.md) uses the
fuzzy profile and the complete multimodal union. Its journal, host
authorization and [test evidence](../../docs/v2/Identity-Qualification.md)
are distinct from this isolated adapter check.

## Input and authority

Run in a reusable trusted Python worker. For each request the host supplies
a single immutable projection with permission for every read, contribution
and influence, including term frequencies. Remove inaccessible records
**before** extraction, ordering and statistics. The opaque nonzero 32-byte
pin must identify the tenant, permission generation, complete input set,
normalization, model and calibration, including the provenance of any
training data. The host authenticates the binding between fields and
observations, checks supersession and excludes feedback from prior identity
decisions. Use a fresh pin when any dependency changes.

```python
from li_splink import Record, Scope, predict

scope = Scope.capture(projection_pin, provider_context)
records = tuple(
    Record(observation, normalized_name, normalized_postcode)
    for observation, normalized_name, normalized_postcode in approved_rows
)
evidence = predict(scope, records, approved_calibration, is_scope_current)
```

The [licorne type contract](../../python/licorne.pyi) supplies
`ProviderContext.host_snapshot`, `candidate_snapshot` and immutable
`Observation.id`, `source`, `content_hash` getters. Duplicate observation
IDs within one scope refuse the batch, including collisions across sources.
The adapter never opens payloads. DuckDB receives temporary integer positions
and only the two approved fields. Empty or whitespace-only fields become
SQL NULL. Other normalization belongs to the pinned extractor.

The synchronous scope callback must return exactly True before projecting
and again before return. It cannot revoke an in-flight native SQL operation.
The host owns process isolation, timeouts, audit controls and atomic
authorization at publication. Keep the whole result restricted, including
the digest, unmatched input references and counts. Never export tracebacks
with locals. Refused exceptions contain only reason codes. An empty set
of pairs is a valid result. Treat any refusal as unavailable evidence.

## Meaning and limits

The v1 profile uses native `dedupe_only`, `block_on` for name then postcode,
two `ExactMatch` comparisons and unthresholded `inference.predict()`.
Splink deduplicates overlapping rules. The recorded rule is the first
admitting rule. For emitted pairs the adapter verifies that the first
nonmissing equal field explains that rule. It also checks probability
against the returned log2 odds in the numerically stable direction, using
a relative tolerance of eight binary64 epsilons for exponentiation, addition
and division. Endpoints require identical saturation.

The adapter also rejects incomplete prediction batches. Write C(X) for
the sum of n(n−1)/2 over groups of n equal, nonmissing X values. The union
contains exactly C(name) + C(postcode) − C(name, postcode) distinct pairs.
Every decoded pair is already eligible and unique, so equality of counts
proves complete coverage of the two rules on the supplied projection.
This additional check uses linear space and expected linear time in the
number of records. It never generates a pair or estimates a probability.
The formula applies only to this exact equality profile. A new blocking
profile needs a new check.

The differential test compares marginal and cumulative counts to Splink's
`count_comparisons_from_blocking_rules` with `record_sample_proportion=1.0`
on 12, 24 and 48 records with missing values and overlapping blocks. The
official counter materializes blocked pairs and stays in the test suite.
Completeness cannot detect missing inputs, pairs outside both rules or a
misspecified model. Candidate recall still requires independent labels.

Optional native name frequency adjustment is recomputed
from the current projection only. Each call creates a fresh DuckDB
connection with external access and spill disabled, one thread and a
128 MB database memory setting. This does not bound total process memory.
The small profile rejects batches over 256 rows (32,640 potential pairs)
and fields over 512 code points. Never silently split a larger population.

Supply an externally validated prior match probability for a random
pair and conditional probabilities of agreement given a match and given a
nonmatch for each field. No fallback fitting occurs. Calibrate for the
actual population, missingness, normalization, blocking and frequency
policy. The Fellegi–Sunter conditional independence assumption can fail for
correlated fields. The returned model probability and log2 odds represent
one prediction. They are dependent quantities. Pairs can also share rows
and frequency statistics. Do not count them as independent votes or apply
the prior twice. Omitted pairs have unknown status. Transitivity and
cluster decisions require separate collective inference.

The v1 pair prediction function stops before `AnalysisProvider.generate_candidates`, which
expects **identity** references, and before factor emission, journaling or
publication. There is no automatic conversion to calibrated LI evidence.
Retain the model, scope and projection digest alongside all pair outputs.
The digest covers sorted source references and normalized fields, encoded
as one compact ASCII JSON array per row with a trailing LF.

## Lightweight verification

Run from this directory with Python 3.13, uv 0.13.10, Node and Ruff installed.

```sh
uv sync --locked
uv run --locked python -B -m unittest discover -s tests
uv run --locked pyright --project pyproject.toml --pythonpath .venv/bin/python
ruff check src tests
ruff format --check src tests
uv build --wheel --no-sources
```

The synthetic tests exercise the real engine. The compatibility check uses
the repository's native stub. Pyright can warn that the corresponding
compiled module is absent in this isolated environment. No native runtime,
live permission checks, candidate recall, calibration quality, throughput
or benchmark improvement has been qualified here.
