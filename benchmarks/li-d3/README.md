# Private worker queue pressure

The [protocol](protocol.md) fixes the three client schedules over the same
Rust workers. The [first run](probe.csv) and [repeat](repeat.csv) each
include 45 independent child processes, 145,920 measured operations and
155,040 acceptance markers counting warm-up. Every answer passed the
two-world analytical oracle and the per-lane bitwise replay comparison.
Every marker count matched. These are repeated ordered evidence pairs
under fresh operation keys, without an external service or disk I/O.

## Results

Each throughput entry is the median across five processes. The range is
the observed minimum and maximum in the repeat. The remaining columns
are medians of repeat process summaries. Latency includes reader delay.
CPU includes setup, warm-up, measured waves, shutdown and teardown.
Peak RSS is the child high-water mark including retained evidence.

| Lanes | Offer order | First ops/s | Repeat ops/s | Repeat range | To candidate p50 µs | End-to-end p50 / p95 / p99 µs | CPU ms | Peak MiB |
| ---: | --- | ---: | ---: | --- | ---: | --- | ---: | ---: |
| 1 | Serial | 58,133 | 48,638 | 44,124–51,197 | 7.4 | 17.4 / 30.0 / 91.0 | 15.79 | 8.00 |
| 1 | Burst | 70,403 | 65,509 | 53,804–66,663 | 55.5 | 67.6 / 107.8 / 123.7 | 15.21 | 7.98 |
| 1 | Round | 69,975 | 64,603 | 57,956–67,205 | 56.3 | 70.4 / 110.5 / 146.0 | 14.99 | 7.98 |
| 2 | Serial | 56,555 | 48,644 | 38,921–52,999 | 7.4 | 17.4 / 31.2 / 63.8 | 28.31 | 9.11 |
| 2 | Burst | 70,095 | 61,317 | 52,998–67,191 | 100.3 | 149.5 / 235.7 / 267.0 | 37.55 | 9.12 |
| 2 | Round | 70,454 | 66,129 | 45,193–102,033 | 89.9 | 131.5 / 194.7 / 221.3 | 39.27 | 9.48 |
| 16 | Serial | 57,437 | 50,655 | 40,756–53,298 | 7.4 | 17.5 / 31.5 / 68.5 | 196.81 | 21.77 |
| 16 | Burst | 189,632 | 134,137 | 124,826–153,327 | 305.5 | 701.2 / 997.4 / 1,124.6 | 238.83 | 23.36 |
| 16 | Round | 162,629 | 156,745 | 127,259–159,777 | 218.3 | 514.5 / 708.1 / 818.5 | 261.17 | 23.20 |

At 16 lanes both pipelined schedules completed more operations per
second than serial admission. Both increased end-to-end delay and CPU
cost. Burst led on the first run and round led on repeat. With one lane,
burst and round have equivalent ordering and still differ across runs.
Keep the scheduling choice explicit. The largest observed gap between
consecutive candidate starts on one lane was 2.77 ms in the repeat.
It includes time spent serving other lanes and waiting for the client.
All lanes completed 512 measured operations by construction. Equal
service counts on this finite workload cannot establish fairness under
continuous load. Tail estimates are underpowered. Process variation and
uncontrolled concurrent machine activity preclude production intervals.

## Isolation and restart controls

The [pressure tests](../../crates/li-runtime/tests/replay/pressure.rs)
fill all eight slots of an older view, block one real provider, and require
a ninth submission to fail. Fifteen other lanes, including another scope
of the same tenant, settle before and after the old view loses authority.
All old handles refuse reads. Only its running operation reached evidence
acceptance. Every other view returns identical probabilities and retains
exactly its two markers. A 256-observation sparse case preserves the
coupled pair and 254 independent Noise assignments. Five old-only
revocation positions during refresh reproduce the entire cold successor.
File sync and stop/reopen cases are recorded [separately](../sealed-lane.md).
These tests assume trusted callbacks, isolated owner state and cooperative
settlement. They provide no timing isolation or crash-durability claim.

## Reproduce

Source `1ea45edf7cb6470d22dbb0785ac90c0e05468d95`. The two runs used the
same release executable, SHA-256
`01e14f4843e8b2747abbd7c6078591e18e49287fa3a046657cd5fe63e5f3745c`.
Ruff formatting and replacing a literal split with its equivalent list
occurred between the initial driver run and the repeat. No workload,
measurement or scoring change occurred. Use the exact collective test
executable printed by Cargo as the first positional argument below.
Choose a fresh CSV path. The driver requires Darwin wait4 RSS units.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)" CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
cargo test --release --locked -p li-runtime --no-default-features
uv run --no-project benchmarks/li-d3/measure.py "$collective_executable" ./pressure.csv
```

Measured throughput is operations × 10⁹ divided by window_ns, including
the reader drain. Each operation contains two observations. drain_ns is
a subset of window_ns, zero for serial. Candidate timestamps include
queueing, live checks, evidence acceptance and setup. They cannot isolate
mutex contention or solver CPU. No allocation, steady RSS or network
measurements were collected.
