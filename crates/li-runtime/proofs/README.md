# Private worker decision checks

Run `crates/li-runtime/proofs/verify.sh` with the same Verus revision and
Rust toolchain as the ledger checks. The command verifies the two production
helpers and three implications, then requires postcondition failures on
three independently mutated copies.

* A new credit can fit in the configured limit, including at usize bounds.
* No observed cancellation permits delivery, even if settlement races a wait.
* An expired wait without readiness preserves the credit. After readiness,
  a cancelled item is discarded and a successful, uncancelled item may pass.

The proof assumes the lane holds its reservation lock and a live gate,
samples the correct job and reads an accurate outstanding count. It does
not verify scheduling, synchronization, worker results, storage, host grants,
Python conversion or eventual completion. The Rust sealed and collective
tests exercise those runtime transitions. Python differential tests cover
the separate private closed-world energy profile.
