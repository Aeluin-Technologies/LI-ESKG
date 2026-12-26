# Structured pair evidence, profile v2

The opt-in profile uses the locked [Splink 5.0.0 distribution](https://github.com/moj-analytical-services/splink/releases/tag/v5.0.0)
and DuckDB in one request-private database. It shares the field validation,
sorted references, engine pins, database limits and diagnostic policy of
[the original profile](README.md). The host supplies already authorized,
normalized rows. It must bind the scope to the tenant, purpose, observation
set, input roles, model, population, preprocessing, training dependencies,
permitted influence, frequency policy and exact profile. A digest identifies
input content. It conveys no rights.

## Entry points

```python
from li_splink import estimate, predict_batch, predict_incremental

# A separate authorized estimation job, with a new model and calibration ID.
fit = estimate(training_scope, labelled_records, template, active)
# The host reviews and approves the fitted law, then pins it in a fresh scope.
full = predict_batch(scope, records, approved_model, active, chunks=2)
delta = predict_incremental(next_scope, records, arrivals, approved_model, active)
```

All inputs are tuples. A labelled row pairs a Record with its complete
unsigned 64-bit entity label. FuzzyCalibration extends Calibration with
an opaque population identifier, the probability masses of the near-name
level and optional Training provenance. External calibrations require their
own host approval and lineage in the scope. The original predict entry
point rejects a fuzzy model to prevent accidental loss of its parameters.

The host must authorize the underlying read, contribution and influence
**before extracting records**, including every training example and label.
The synchronous active callback checks the entire view before reading any
getters and again before returning. For an estimated model it additionally
checks the distinct training scope. The host must authenticate model bytes
against both scopes and serialize invalidation against publication. Private
references, scores, counts, model statistics and digests remain protected.
The adapter supplies no materialization authority. A callback failure,
oversize input, inconsistent output or unsupported model refuses the whole
request. The callback cannot interrupt an in-flight SQL operation.

## Candidate generation and score

Splink applies five native equality blocks, in order, over normalized
nonmissing values. The keys are name, postcode, the first four name code
points, the last four name code points and the first longest whitespace
token in the name if it has at least four code points. A shorter name
contributes its entire value to prefix and suffix. The first admitting
rule owns the edge. For each run, Splink's
[count analysis](https://github.com/moj-analytical-services/splink/blob/v5.0.0/splink/internals/blocking_analysis.py)
uses sampling proportion 1, producing exact marginal counts. Returned
pairs must be unique, in scope, eligible for the stated first rule and
complete against those counts. The counts measure additional edges in
this order. Measuring unique true links requires labels and ablations.

A full request uses [native predict chunking](https://github.com/moj-analytical-services/splink/blob/v5.0.0/splink/internals/linker_components/inference.py)
on both axes with 1 to 8 chunks per axis. The population ceiling is 2,048
observations, each field at most 512 code points, and at most 65,536
distinct candidate pairs. The count operation can itself materialize up
to 2,096,128 potential edges before the pair ceiling is checked. Keep the
external worker memory, time and concurrency bounds. The 128 MB DuckDB
setting only limits database memory. A dense view can refuse before this
ceiling. Never partition a refused population into independently scored
chunks, which could omit links and alter frequencies.

The name comparison is exact, otherwise Jaro-Winkler at least 0.88,
otherwise disagreement. Exact and near masses are mutually exclusive,
with a positive residual in both classes. Postcode uses exact agreement.
Null comparisons contribute no likelihood term. Optional Splink term
frequency adjustment applies to exact name agreement over the full
authorized projection. Prefix, suffix and token blocking are functions
of name and supply no extra comparison terms.

Each pair carries a model probability and its base-two posterior log odds.
Under the approved model, the natural log evidence increment is
`ln(2) * weight - logit(prior)`. Use the random-pair prior associated
with that model. A selected population with different ascertainment may
require recalibration. The conditional independence of name and postcode
and the treatment of missingness require validation. A shared record,
training population or TF table creates dependencies across edges. Keep
the profile, full input membership, scope and calibration with each
result. Scores do not provide independent partition factors.

## Incremental semantics

The delta uses predict_within on arrivals and predict_between on existing
records versus arrivals. The corresponding marginal counts are the sum
of a deduplication analysis on arrivals and a link-only analysis across
roles. Incoming and existing IDs must be disjoint. The result carries the
complete input set, sorted incoming IDs and a distinct profile. Its digest
binds the role split as SHA-256 of the bytes `delta-v2`, a zero byte, the
full projection digest and the sorted incoming IDs as unsigned 64-bit
big-endian words. A delta never certifies completeness for existing pairs.

For TF models compute_tf_table uses the complete current projection.
Predictions match the corresponding slice of a fresh full run. Earlier
scores using stale frequencies must be invalidated and recomputed before
reuse, even for unchanged records. Changes to model, authority, projection
or training pins likewise require revalidation. A delta does not remove
old rows or reconcile corrections on behalf of the host.

## Estimation protocol

The [native training methods](https://github.com/moj-analytical-services/splink/blob/v5.0.0/splink/internals/linker_components/training.py)
operate on 2 to 256 fully labelled, complete training observations.
Estimate prevalence using equality of ground-truth labels with recall 1,
and estimate match-level frequencies from those labels. To estimate
nonmatch frequencies without the rare-match assumption, ask the native
random-pair estimator for all N = n(n−1)/2 comparisons in one chunk.
For each comparison level with all-pair frequency q and match frequency
m, recover its nonmatch probability as (Nq − Pm)/(N − P), where P is
the gold pair count. This subtraction requires complete labels and
fields. Validate integer counts, label prevalence, full support and
normalization. A missing level or zero cell refuses fitting. There is no
fallback smoothing. Template probability values never enter estimation.

Training provenance binds the training scope, sorted observation IDs and
a SHA-256 over the training projection digest followed by each corresponding
entity label as an unsigned 64-bit big-endian word. The scorer rejects
overlapping observation IDs. The evaluator must also separate entities and,
where relevant, sources and time periods. The adapter cannot infer whether
two different observations belong to the same held-out entity. Estimation
alone gives no guarantee of calibration on a new population.

The synthetic contract tests compare a supervised fit against known counts,
check all five blocks against an independent oracle, compare both TF modes
across incremental cuts and reject incomplete or over-budget predictions.
They measure no production recall, partition quality or live host authority.

## Rescoring the multimodal union

```python
from li_splink.union import predict_union

union = predict_union(scope, records, approved_model, active, pairs)
```

The native candidate providers supply the complete deduplicated union,
including every structured edge. Supply pairs as a tuple of distinct
zero-based positions (i, j) with i < j in the roster sorted by observation
ID. At most 256 records and 32,640 edges are admitted in a single request.
The host binds the authorized roster, candidate union, individual provider
dependencies and model into the scope. The projection digest covers the
same rows as the full profile. It cannot certify the candidate set or its
origin.

The profile classifies each supplied edge by the first of the five
structured keys it satisfies. Compare the number in each class with
Splink's exact marginal count on the whole roster. Since positions are
distinct and validated, equality proves inclusion of every structured
edge. Edges outside all five blocks receive a sixth rule, supplemental.
Its count describes support from the union without attributing the edge
to any particular retrieval provider.

The adapter builds the TF table on the **whole authorized projection**
before Splink can prune unused source records. It then uses Splink's
[registered blocked pairs interface](https://github.com/moj-analytical-services/splink/blob/v5.0.0/splink/internals/linker_components/table_management.py)
and unthresholded predict with the unchanged full model. Each returned
pair must consume exactly one expected position and retain its rule.
Unexpected, omitted and duplicate predictions refuse the entire batch.
The result replaces the first structured score set. Combining both sets
would count the same evidence twice.

Supplemental edges may have a different selection mechanism and error
distribution. Validate calibration on that support before using the scores
as evidence. A row pair missing all comparisons retains the model prior,
which contributes zero after removal of prior log odds.

## Larger public studies

The separate `predict_panel` entry point is limited to 512 records and
65,536 pairs. It preserves the union checks under the distinct
`li-splink/jw88-postcode/panel/v1` identifier. Use it with the
[ordered panel experiment](../../docs/v2/Identity-Qualification.md) on
public or generated records. The private journal still requires the
256-row union profile.
||||||| 1e8d143

## Joint energy on a fixed roster

The bridge keeps `Plan.pool="pooled-llr/v1"` as the default. Its divisor is
the realized number of distinct scored pairs, floored at one. With two
distinct anchors A and B, a third observation C and a uniform block prior,
an AC likelihood ratio of four gives AC mass 2/3. Adding a neutral BC score
changes that mass to 1/2 by halving the AC log contribution.

Opting into `Plan.pool="roster-llr/v2"` requires a separately authorized
model and operation. Rust requires both `ROSTER_FACTOR` and `ROSTER_MODEL`.
For n observations the divisor is D = max(1, n(n−1)/2), including pairs
excluded by constraints. Each unique candidate contributes its prior-removed
log odds divided by D when its endpoints share a block. Total coefficient
weight is at most one. Sparse retrieval therefore gives less weight to the
scores. This composite law requires its own calibration assessment.

With fixed observations, model, frequencies, constraints and prior, adding
an exactly zero log contribution leaves every world weight and hence every
exact marginal unchanged. The journal still records the edge and selectors.
No tolerance turns a small score into zero. Extra work and numerical checks
can still cause refusal. This claim assumes successful exact inference and
does not extend to changes of roster or approximate support. Resume requires
the original plan. Existing revisions are never migrated.

## Independent publication record on resume

The trusted host must supply `Session.publication` on every resume. Use the
exact UTF-8 bytes approved during `check("publish", payload)`, before JSON
decoding or reformatting. Protect the record under the original labels and
bind it to the tenant, issuer, authorized view, operation, purpose, contract
and serialization version. Retrieve it independently of the journal under
the current lease. Never derive it from a replay request or a recovered row.
Refuse a conflicting approval. A denied publication creates no approval.

Rust commits to those bytes before opening the journal. Under history
authority it checks the requested plan, generation and model, then compares
the complete stored proposal encoded with the same bounded publisher. This
binds even the realized projection and feature digests when all partitions
coincide. A previous host without the exact approved record cannot resume.
The host can hold up to 16 MiB of approved JSON and the verifier can encode
up to another 16 MiB. No provider or feature extraction is required.

An approval may precede a failed commit. Require both the matching durable
operation and renewed authority before transfer or reconciliation. Preserve
the original approval on conflicting retries. Host responsibility includes
durable decision storage, the transaction coordinate, freshness of all
revisions contributing to a replacement, writer serialization, and an
idempotent sink. A comparison cannot establish those properties, detect a
coherent rollback of both stores or authorize a different execution. The
SpiceDB test fixture keeps decisions in private memory across SQLite reopen.
