# Closed-generation resolution file qualification

At `691bc8fbcc27c6a3e4dd30d5712437822639719d`, the opt-in Rust
`sealed::collective::resolution::ResolutionLane` drives
[the L/2.2 store](../../docs/v2/LI-ESKG-v2-Durable-Resolution.md).
The original resolver, Python bindings and acceptance-only profiles retain
their previous behavior. No shared path, effect dispatch, Vision adapter
or migration is enabled.

## Trust and ordering

The trusted host must supply a dedicated private file, an independently
authenticated resolution anchor, an approved definition-bearing generation
and a ResolutionFence that owns the complete closed projection. It must
verify the roster, callbacks, historical obligations, negative and rejected
reads, stable caller and destinations. A changed input or approval retires
the file. The owner orders every authorization with revocation through
sync, anchor advancement or result transfer. Never reuse this profile if
the host cannot supply those guarantees.

An accepted operation may still need inference. A resolved operation
replays without provider calls. Both use the original generation, canonical
client key and exact ordered membership. Cancellation before publication
leaves accepted evidence resumable. Later cancellation suppresses unread
delivery. A superseded operation remains historically visible to a freshly
authorized owner at the earlier cut. It cannot deliver a pending answer.
An unconfirmed barrier response requires reconciliation under fresh authority.

The direct audit list records observations, aliases and targets, relations
and repeated roles, origin selectors, factor models, axes and roots, then
ordered provider suggestions. The generation pins controls and empty
dependencies. Conservative invalidation covers all cuts. Only an independent
administrative review can supersede an answer within that file, without
changing the probabilities or their direct influences.

## Checks

The initial unavailable runtime module and correction method failed their
tests. The lost-response regression initially reported a denial even to
an authorized owner. It now reports an indeterminate commit and recovers
the answer on a verified reopen. Other tests cover blocked publication,
interrupted emission, equal answers across fresh keys, revoked unread
handles, correction after settlement and denied history. The locked
no-default-feature suite for li-core, li-factors, li-inference, li-storage
and li-runtime passed 172 tests including docs. The release collective
target passed all 19 cases.

## Five process measurements

Use the same hardware, compiler and lockfile as the [pressure protocol](protocol.md).
The fixture has one scoped pair, two worlds, one reader, one worker and two
outstanding slots. Each process uses eight distinct temporary files with
independent in-memory anchor fixtures. A proposed 64 operations per file
hit Capacity during setup. The original 16-frame limit remains. Each file
accepts eight keys with two synced frames each and refuses a ninth key.
After close and reopen all eight original keys must replay using a provider
that cannot serve fresh requests. The [raw observations](sync.csv) include
each elapsed duration and process CPU and RSS repeated per row. Use each
process measurement once.

| Phase | Samples | p50 | p95 | p99 | Median open | Median stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh acceptance and resolution | 320 | 6.337 ms | 8.554 ms | 10.050 ms | 120 µs | 133 µs |
| Terminal replay | 320 | 41.7 µs | 88.1 µs | 161.4 µs | 541 µs | 91 µs |

Percentiles use pooled nearest ranks from submission through consumption.
Opening and stopping are separate. Process medians were 454 ms wall,
56.8 ms CPU and 7.89 MiB peak RSS. All 40 files retained 11,504 bytes
each and identical bytes after replay. Every ordered probability matched
bitwise. Fresh process medians ranged from 6.02 to 6.71 ms per operation.
Replay medians ranged from 34.8 to 44.4 µs. Tail samples are underpowered.
This measures real local sync and in-process reopen with a simulated
authority. No power-loss, production anchor or fleet performance claim.

```sh
cargo test --release --no-default-features --locked -p li-runtime --test collective
uv run --no-project benchmarks/li-d3/sync.py "$collective_executable" ./sync.csv
```

Set `collective_executable` to the release test binary printed by Cargo.
Measured executable SHA-256
`dbd30f68679edd3c4bc3801998d45aea1298208eef20f155bd7a38b78c97f7f9`.
