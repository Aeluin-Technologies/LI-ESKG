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
