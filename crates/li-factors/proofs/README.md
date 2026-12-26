# Finite factor checks

Run `crates/li-factors/proofs/verify.sh` with jq and the same pinned
Verus and Rust as the ledger harness. It verifies the whole standalone
root without cheating and requires a postcondition failure for each of
four isolated source mutations. Compiler failures are insufficient.

Cargo and Verus compile the same executable checks in `src/checks.rs`.
For a row-major prefix, one step returns the mathematical offset exactly
when the digit is in range and the result fits. A bounded prefix with a
representable extended shape yields an in-bounds offset.

For a trace of canonical source numbers and feedback flags, acceptance
extends a valid prefix using the executable guard's specification. Induction
shows every accepted item is free of feedback and each pair of distinct
positions uses distinct canonical sources. This assumes faithful source
equality, prior membership and feedback flags. The verifier does not prove
the Rust collections, graph traversal, host attestations, provider behavior,
tensor traversal or floating point inference. The flat admission path
requires the host to exclude feedback before admission.
