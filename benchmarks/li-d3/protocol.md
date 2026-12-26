# Private queue pressure protocol

Base `024ca296b1a8f5c285714fee66088b5aa2df19b1`. Cargo.lock SHA-256
`79d09cca61071fdf062a6a587818c6031dfb6d61657e04a3548eac3b380892d8`.
Apple M2, eight logical CPUs, 16 GiB, Darwin arm64 26.6.2. Rust 1.99.0
release, no default features. No network, distributed execution or shared
durable paths. Synthetic schedules only. Preserve every refusal. No
throughput, quality, real-time or release threshold is inferred.

Use 1, 2 and 16 distinct private tenant generations. Each provisions one
dedicated FIFO worker and eight outstanding slots. Use the same two-member
joint birth fixture and immutable ordered observations on every iteration.
Alternate the common-birth odds 3 and 1/3 across private lanes. Require both
co-reference entries to match their analytical values within 1e-12 and
repeat exactly within each lane. Require one accepted marker per unique key,
no stale release and no cross-tenant capacity or output interference.

Compare a serial requester with a requester that fills each lane in turn
and one that alternates lanes after every admission. Drain in rotating
round order. These are client scheduling policies over identical workers.
Include 4 warm-up waves followed by 64 measured waves of 8 operations per
lane in every mode. Process repetitions 1 through 5 rotate the first tenant
and the order of the configurations. Report cold setup, warm-up, measured
waves, drain and stop separately. Record process wall time, CPU and peak RSS,
queue-to-first-candidate latency including acceptance, end-to-end latency
including reader delay, throughput, maximum observed gap between candidate
starts within a lane, final marker count and worker count. Preserve raw
per-process summaries. Use nearest-rank p50/p95/p99 and min–max variation
across five runs. These are finite workloads with a single load generator
and no claim of sustained service, starvation bounds or tail significance.

Separately exercise 16 simultaneous lanes with a blocked and then revoked
old generation, another principal under the same tenant, saturated queues,
a 256-member sparse projection and old-only revocation during refresh.
The pressure measurements use private memory journals. File sync,
cancellation and replay are tested independently with real temporary files
and fixture anchors. Do not mix their timings with the memory panel.
