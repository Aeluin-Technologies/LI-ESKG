# LI and Galadril relationship qualification

Run `python -B qualification/spicedb/check.py` from the LI root in the
isolated BuildBuddy action with the compiled Licorne extension, locked
Splink environment, integration fixtures on `PYTHONPATH`, and the verified
SpiceDB v1.56.2 binary on `PATH`. Stage `gol-source/schema.zed` from
Galadril commit `a2be7bb046064c86040136b83f96c89c55a11af2`. The test
verifies its SHA-256 before launching the server.

The worker launches one [SpiceDB server](https://github.com/authzed/spicedb/blob/v1.56.2/pkg/cmd/serve.go)
with an in-memory datastore, random ephemeral authentication key and loopback
HTTP and gRPC listeners. Metrics, telemetry and release lookup are disabled.
Only synthetic data enters this worker. No production service is needed.

| LI operation | Additional Galadril permissions |
| --- | --- |
| Read or recover | `raw.view` on each observation and the model |
| Contribute | `gol_resource.write` on the projection |
| Influence | `gol_resource.execute` on the projection |
| Transfer | `gol_resource.transfer` on the projection |
| Replace accepted timeline | `entity_state.edit` on the destination |

These are fixture bindings to the existing schema. The three resolving rights
are checked together before extraction and publication. Transfer and
materialization require their own additional permission. The fixture
removes actual relationships immediately before the corresponding checks.
Each denial must be the expected fully consistent SpiceDB result. A transport
or process failure cannot stand in for refusal. The external effect is a
counted callback. The test reopens SQLite across transfer and delivery
failures, verifies one replacement after restored permission, and repeats
the same keys under another tenant in the same database.

This single-process worker is the sole writer to its isolated authority.
Changes are injected only at synchronous boundaries. Fully consistent reads
alone cannot serialize external permission changes with production effects.
The check does not qualify a distributed lease, deployed resources, live
customer policy, or a production ESKG sink.

## Outcome-blind exchange

The second case uses a separate synthetic tenant and two cuts of one
question at event time 10. Records 1 and 2 represent distinct anchors.
Record 3 may match either or neither. Only its name changes in the second
cut. No outcome, effect estimate, decision or accepted partition enters
the plan. The BLAKE3 pins in `anchor.py` cover the original files
`qualification/gol/contract.json` and `qualification/gol/identity.golt`.
The consumer must verify the contract and source independently.

Run `//:spicedb` with the staged schema. After each commit close and
reopen SQLite with the same in-memory policy owner. Revoke the row read,
influence and export grants separately at transfer. Restore each grant
and check exact replay, no extra extraction and zero materializations.
Only the two synthetic UTF-8 journal exports matching the independent
SHA-256 pins are written to the test outputs as `anchor-{1,2}.json`.
Never use this artifact path for customer records. A digest is neither
an access grant nor proof of authorship. Reopening SQLite tests the
journal boundary, not recovery of a lost authority process.

The selectors in each pair score require the multimodal revision
`1e8d1439d44f5cf9761755df051533c9179213fd` or its reviewed successor.
The profile string alone does not distinguish earlier layouts.
The composite energies are synthetic. Retain all three partitions in
each cut, even when the most likely one changes. Do not combine cuts.
