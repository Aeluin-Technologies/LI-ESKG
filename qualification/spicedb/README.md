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
