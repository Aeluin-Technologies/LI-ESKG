# Supplement R1 — missing-field rescue and collection constraints

Prospective private retrieval study following the D1 and L1 designs.
All earlier retrieval results remain frozen. No score, fusion, model
selection, posterior exclusion, public benchmark tuning or new provider.
A rescue is a candidate for later assessment only. It is never a match.
Do not pass truth to the candidate constructor or release row-level outputs.

## Missing names

Preserve the indexed document and context rules (trigrams, document
frequency at most 64) and all five structured rules from population-index/v1.
When the primary name is absent, offer every edge incident to this row.
The union is symmetric. This represents a lack of negative information.
It is intentionally expensive. Use integer bit sets for the rescue, count
the union and charge the full implied number of comparisons even without
expansion. Do not send rescue edges to Splink. No score or provider has
been evaluated on these new edges. No inference speedup is implied.

First compare the original four population-index/v1 panels and verify
the base support against the existing worker. Then generate 100 new
independent triples panels with seed 20261300 + replicate and 100 pairs
panels with seed 20261400 + replicate, replicates 0–99. Use the existing
simulators unmodified. Keep the 99% real and 98% synthetic recall cutoffs
and 65% Spend and 85% Restaurant reduction gates. Disclose every failure,
provider losses, missing names and extra comparisons. Distinguish reuse
of previously seen real panels from fresh simulations.

## Three categorical fields

Run 100 new paired training and test populations for each of the 16 M1
scenarios, track panel, splits rescue_train and rescue_test. Reuse the
generator with these two new seed namespaces only. The test reference
never chooses a threshold. Report the exact observed-field union alone,
a rescue ignoring source metadata and a separate source-aware design.
Both rescues use the same calibration rule. Compute at most three exact
postings per record plus source and missing masks in bounded bit sets.
No pair table is needed. Count every implied comparison and report both
the complete and source-admissible denominators.

In the first rescue, admit pairs sharing an observed value, plus pairs
where either row lacks any field. If the training panel contains even
one true pair with no agreement and two complete reports, decline all
attribute pruning. This conservative rule deliberately uses whole-panel
training observations. It gives no finite-sample confidence guarantee.
In the source-aware variant intersect this same set with the declared
sampling design. Cases 1–13 and 16 have at most one observation per
source per entity, case 14 has one source per entity, case 15 permits
both. These are restrictions of the *simulator only*. The unrestricted
variant has no such information.

Report how often each strategy abstains from pruning, including the
number of cases retaining the entire admissible frame. Label a complete
frame as unpruned even if its recall is 100%. The 98% recall gate must
be reported separately from the ability to prune. Neither a full frame
nor filtering only structural negatives establishes useful attribute
retrieval. Compare paired outcomes across entire rosters. Report min and
mean recall, total missed links, minimum and mean reduction and failure
counts. Results have no effect on M1–M4 or deployment.

Accept the [mathematical](MathRetrieval.md) and [boundary](SecurityRetrieval.md)
conditions. Compute calibration only on whole training panels. Compare
exact support with the existing scored implementation on reused panels,
then omit downstream scoring for fresh retrieval runs. Use only a single
row of bit-set query output at a time in the categorical experiment.
