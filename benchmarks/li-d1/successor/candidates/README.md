# Buyer candidate panels

This offline producer accepts only an authorized tuple of buyers. The evaluator owns corpus integrity, selection, normalization and all reference judgments. No archive, labels, reference maps or supervised parameters are inputs to this module. Authorization is a caller precondition. Process isolation and revocation enforcement require a separate host.

Run synthetic contract tests from the parent directory with Python 3.13 and the locked [DuckDB](https://github.com/duckdb/duckdb) 2.0.0 wheel (MIT).

```sh
uv run --project candidates --locked --no-build python -B -m unittest candidates.test_candidates
```

## Input and support

Use unique nonnegative signed 64-bit keys local to one projection. Keys determine output order only. Give all five text fields the historical Python transformation `" ".join(re.findall(r"\w+", value.casefold()))`. No transliteration or additional Unicode normalization is applied. Country is validated for schema consistency and then omitted from SQL. A shared country alone need not distinguish buyers. A difference does not establish that the buyers are distinct.

Every strategy considers unordered pairs with different keys. For exact agreements both values must be nonempty.

| Panel | Admission rules |
|---|---|
| exact | Equal name |
| multipass | Equal name, equal locality and street, equal locality and postcode, or equal postcode with a shared name token |
| text | At least one common contiguous three-code-point name substring, including spaces. Names shorter than three have no trigrams. |
| union | Any multipass or text rule |
| exhaustive | All pairs |

Here multipass means the logical union of independent rule predicates in one SQL plan. Union evaluates its predicates afresh on the same inputs. Each pair occurs once per panel in ascending key order. All admitting rule names appear in sorted order. Rule counts therefore overlap. Neither admission nor graph connectivity establishes identity. Closing a chain of proposals into an identity cluster would introduce untested links. If a separate downstream method uses connectivity, retain direct support and implied links as distinct measurements.

`compare(rows, budget, pairs)` accepts a strictly sorted subset of unique ordered endpoint pairs. An empty subset compares nothing. Omission requests all pairs. The features are DuckDB Jaro–Winkler name similarity, Jaccard similarity between sets of distinct name tokens and nonempty street, locality and postcode agreement. Both similarities are zero when either name is empty. No model, prior, threshold or calibrated probability is inferred. The same field may influence admission and comparison. Count it once under the chosen selection model.

## Cost and failure semantics

All plans share a maximum of 1,000 buyers and 512 code points per field. A budget between zero and 499,500 limits pairs per panel. Since generation includes the exhaustive control, it requires room for n(n−1)/2 before starting any panel. Selective comparison charges only the requested count. Text and token features use per-row lists and overlap predicates without joining expanded postings. At most 510 trigram positions and 256 nonempty tokens exist per name. The strategy comparisons remain quadratic in rows in the worst case. Reduction means fewer pairs emitted for downstream scoring. These plans are a controlled small-panel comparison, with no indexed retrieval scalability claim.

Each panel timer includes a new in-memory connection, parameter binding, projection, rule-specific preprocessing, joining, sorting, materializing results and closing the connection. DuckDB runs one configured execution thread per connection with a 256 MB memory limit, zero temporary spill allowance and external access disabled. These settings do not bound total process RSS. All five outputs can coexist in Python along with feature dictionaries. Record whole-process peak memory and wall time, interpreter start, common input validation, generation, selective comparison, scoring and any downstream closure separately. Order is fixed by STRATEGIES. Repeated timings can share process initialization effects and do not increase the number of independent quality observations.

Invalid fields, duplicate keys, missing endpoints, insufficient budgets, invalid comparison output or engine errors abort the call. Do not recover by silently dropping pairs or treating an incomplete run as evidence for distinct identities. Discard partial artifacts and restart from the same authorized input generation.
