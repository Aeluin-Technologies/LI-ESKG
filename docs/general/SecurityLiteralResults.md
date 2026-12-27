# Independent defensive implementation review of L1

**No blocking correction for private descriptive research.** I reviewed e6b1838b56a988d2a2c1eac21c764130af10b23f through 3db7836c9e4406dfea247b34ef357c5ec5316139 against the conditions in SecurityLiteral.md. The first 92 lines of LiteralProtocol.md preserve the reviewed design. This review grants no production, convergence or publication approval.

## Isolation and inputs

The versioned general_study_v1 bridge in python/src/study.rs uses a closed, byte-limited JSON request with duplicate and depth checks. The study accepts one representation at a time, with no caller-supplied log table or trusted origin. Results carry private_study_v1 and publishable=false. The diff leaves ordinary receipts, replay, approvals, defaults and sinks unchanged. The host remains responsible for authorization, training and evaluation separation, and confidentiality of rows, prefixes, counts, memberships and traces returned through the private interface. The panel runner emits aggregates and sanitizes errors.

## Admission and monitoring

In li-inference population/general, study.rs and literal.rs restrict training to 1–4096 rows, the roster to 2–864 and exact enumeration to eight. Each literal row has two optional fields of at most three Unicode scalars each. Missing, empty, stop and observed symbols remain distinguishable. Positional and block counters are sparse and remove zero counts. Monitoring requires collapsed sampling and at most 32 sorted unique in-range indices. Guides are excluded.

The solver adds study reservations for preprocessing, counters, scans, queries, traces and encoding to ordinary solver costs before sampling. The ceilings are 512 MiB and 10^12 work units. For M monitors and S total retained sweeps across chains, M(128 S + 256) reserved bytes cover the two 64-bit trace values per monitor per sweep (at most 4 MiB raw). sampler.rs reuses destination sums for complements, averages both orientations and omits warmup. Normalization, trace length and cancellation checks guard return. These are admission estimates. Host copies, Python processing and actual process peak memory need separate supervision. I found no dedicated L1 cancellation injection test.

## Execution evidence

I read the supplied logs without running builds. Local staged tracked contents matched 467/467 files at 0f14cf2 for lit6a and 468/468 at 3db7836 for panels6a. These comparisons establish local input consistency only.

- [lit6a](https://app.buildbuddy.io/invocation/1563803a-1d61-4f63-ae19-40857f2250ad) executed and passed four targets covering native, general methods, general oracle and the initial three literal tests.
- [panels6a](https://app.buildbuddy.io/invocation/8ec3c943-10b4-4f12-889e-918cfb8455bf) executed and passed seven targets at the reviewed revision. The literal suite ran five tests including boundary and over-limit cases, insufficient reservation, monitored replay and altered trace rejection. Spend Network, Restaurant, Cora, Abt-Buy, Amazon-Google and DBLP-ACM all reported abstention and ineligibility. All 30 publication flags were false.

The conditional diagnostics cover only the selected pairs. They cannot override the original binary or structural vetoes. All six frames had been examined previously. Passing these targets supports descriptive use only.
