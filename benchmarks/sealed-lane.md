# Local sealed lane verification

At `93150a4` on top of `786c1fa`, the opt-in Rust lane and Python
single-owner adapter passed local functional checks. The host supplies
trusted, complete generation records and ordered authorization. No durable
path or externally supported LI/2 profile was enabled.

## Reproduction on Apple Silicon

Use Rust 1.99.0 and uv CPython 3.14.7. The unchanged Cargo.lock SHA-256 is
`9fc0e32f062942b29d34915e1d0f49a4c71c9efcfabac4de101f9d318ea5b252`.
Use a dedicated empty target directory. Overlapping worktrees with the
same package names must never share these test outputs.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)" CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
uv sync --directory python --frozen --no-install-project
export PYO3_PYTHON="$PWD/python/.venv/bin/python"
cargo test --locked -p li-runtime -p li-core -p licorne --no-default-features
cargo clippy --locked -p li-runtime -p li-core --no-default-features --all-targets --no-deps -- -D warnings
export RUSTFLAGS='-C link-arg=-undefined -C link-arg=dynamic_lookup'
cargo build -p licorne --locked --no-default-features --features pyo3/extension-module
export PYTHONPATH="$CARGO_TARGET_DIR/debug"
ln -s liblicorne.dylib "$PYTHONPATH/licorne.so"
uv run --directory python --no-sync pytest -q -k 'not persistent_restart and not ledger_root'
```

73 Cargo tests including documentation and 15 Python tests passed.
Two Python tests require RocksDB and were deselected for this run.
The targeted Clippy checks passed. Pyright reported no errors and four
native module source warnings.

## Witnesses and limits

The initial tests failed on absent scoped types, lane imports and the
Python class. Before the final correction a restored gate released two
marginals after an earlier denial. The regression now checks permanent
discard and slot reclamation. Seed 0x5eed covers 256 admission and
consumption choices against a four-slot model. Three manual mutants on
the pre-correction lane failed their targeted tests when relaxing the
capacity check, disabling cancellation checks or bypassing the gate.

One dedicated FIFO worker per provisioned private generation prevents a
blocked reader from occupying another lane's result slots. The tests use
trusted fixture callbacks and a local mutex fence. They establish neither
global process resource bounds nor scheduling latency, timing isolation,
provider confinement, external revocation ordering or scientific accuracy.
No speedup, formal proof, durable recovery or end-to-end integration claim
follows. Keep legacy callers on the original resolver until qualification.

## Composed local replay

The optional Rust `sealed::collective::CollectiveLane` builds on `7be09ae`.
A trusted owner binds one immutable authorized projection, provider roster
and limits to a generation. The lane borrows a private D2 LocalJournal for
its lifetime. Admission records the sealed request before D1 candidate
generation. Replay across lane restarts reauthorizes and recomputes from
the same generation and ordered evidence. The first occurrence is the
query anchor. Each answer is a probability of co-reference with that
anchor, including the anchor itself. No accepted assertion follows.

The first test build failed on the missing collective module. With the
implementation, `cargo test --locked -p li-runtime --no-default-features`
passed 30 tests including four composition cases. For the two-occurrence
fixture, the common-birth and separate-birth worlds have weights 3 and 1.
Replaying the same request produced 0.75 twice with one evidence marker.
A corrected occurrence and factor under a successor generation reversed
the weights, producing 0.25 while preserving both markers. Other tests
cover rejected order, changed generation under the same key, capacity,
cancellation during emission, revocation and narrower scope reopening.

This is a cold recomputation from host-supplied inputs. Cancellation stops
delivery and leaves accepted evidence intact. The journal stores no solver
result or cancellation decision. Process crash recovery, authenticated
durable framing, effect reconciliation and an integrated host adapter
remain outside this local profile.

## File recovery for accepted evidence

The follow-up integrates the D1 preflight at `9809327` and the D2
generation-bound journal at `4bcb24a`. The real-file tests first failed on
absent journal interfaces and bound recovery. The lineage regression
initially admitted a projection with missing innovation ownership.
The lane now verifies projection structure, roster metadata and provider
capability before accepting evidence. A valid marker still makes no claim
about provider responses, inference success or effect settlement.

The host must authorize the whole file before supplying a dedicated private
descriptor, provision an independent authenticated anchor and ensure an
exclusive writer. JournalFence orders live access with recovery and every
append or retry, including sync and anchor advancement. An observed
revocation permanently retires the operation. The host must also advance
the authorized generation on a revoke/regrant between checks. File or
anchor uncertainty during acceptance requires reconciliation. Never retry
blindly or downgrade to an unbound profile.

The cancellation fixture waits for provider emission after file sync and
anchor advancement. It cancels, drops the worker and file, rejects denied
recovery without changing the anchor and reopens twice. Both recomputations
produce identical probability bits with a single marker and unchanged file
bytes. A superseded writer cannot emit. A separate definition-bound fixture
refuses a changed deployment, an unbound open and denied recovery, then
reproduces the original probabilities under the trusted approval.

These tests use real temporary files and a separate in-memory anchor
fixture. They cover clean close and reopen in the same process. They do
not qualify power loss, a durable external authority, filesystem security,
distributed recovery, durable solver decisions or host effects. The
original resolver and Python defaults remain unchanged.
