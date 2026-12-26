# Synthetic η = 0 producer

The [Rust example](../../crates/li-inference/examples/cut_fixture.rs) is a closed local qualification vector for the [modular cut](../../docs/v2/LI-ESKG-v2-Theory.md). It exercises scoped provider admission, exact finite support, posterior co-reference and joint sampling. There is no service integration, production capability negotiation, external authority, trust in arbitrary files or dependency on a downstream library. No data are read from stdin. Supplying any command argument fails before output. Only X enters the LI model.

## Reproduce

From the LI root use the locked workspace and the fixed example. Redirect only successful producer output into a privately staged artifact. A consumer must independently reject any incomplete, malformed or extended transcript, including failed writes.

```sh
cargo test --locked -p li-inference --no-default-features --example cut_fixture
cargo run --quiet --locked -p li-inference --no-default-features --example cut_fixture
```

At commit `14c3bd1` the generated ASCII contained 55,402 bytes, 2,055 LF-terminated lines, SHA-256 `76ce9700220dd3ab693e6f57c8ada49764a35cf49d511475176b5f5d3addd8d6`. The digest is for local replay comparison only. The output is never a release permit. Four example tests include a separate stateful integer oracle checking all 2,048 draws, both CDF boundary points and adjacent words, overlap, budget exhaustion and a simulated last-poll denial.

## Complete fixed profile

The first line is exactly `li-cut-fixture-v1 0 local-synthetic A0 A1 B0 B1 states-none splitmix64-42-cdf52-v1`. The tenant and scope key are `local-synthetic`, with issuer tuple (LI, offline, cut, v1) and immutable revision string 1 for every scoped reference. Provider, schema, version and calibration are 1. This profile fixes these pins, the two distinct generation keys, their ordered replacement, all four ordered occurrence keys, the typed structural and likelihood declarations, and one shared diagnostic tape. The local authorization callback checks only the closed two-run roster, including supersession, through computation and again before returning the buffered transcript. It models denial, without enforcing live production authorization. No hidden state is required or omitted.

Each observation uses a complete gate with no represented candidates and Birth only. In restricted-growth order the four widths are 1, 2, 3 and 4. A root-free structural factor `bijection-v1` requires two distinct blocks per list with equal block sets. This leaves 0101 and 0110, each with uniform prior weight. The link event is A0 and B0 sharing a block. One term per revision consumes its unique X root once. Integer likelihoods are relative weights, equivalently probabilities divided by a common scale of 1/4. There is no conditioning on outcomes, treatment, causal estimates or descendant features.

The run headers occur in this order.

```text
run 1 g1 none X1 match1 match-v1 3 1 finite-exhaustive 1e-12 0
run 2 g2 1 X2 match2 match-v1 1 3 finite-exhaustive 1e-12 0
```

Fields after the tag are revision number, generation key, superseded revision, root, factor, model, two relative likelihoods in lexical partition order, solver profile, absolute numerical comparison tolerance and unresolved mass. The second model replaces X1 with X2. It never multiplies their likelihoods together. Each header is immediately followed by two `support PARTITION WEIGHT` rows in lexical order and then 1,024 `draw ORDINAL PARTITION 0.0009765625` rows in ordinal order starting at zero. Each line uses one ASCII space between adjacent tokens. The final newline is mandatory.

The exact linkage indicator mean is 3/4 then 1/4, with variance 3/16 in either run. Canonical dyadic weights are emitted only after the complete computed law and pair probability match the exhaustive oracle to 1e-12. Zero residual mass is distinct from this tolerance. The cap per revision is 10 labels, 48 cells, 432 tensor bytes, 336 solve work units and 11,272 sample work units.

SplitMix64 starts at 42 for each run. For ordinal i advance i+1 times by the standard golden-ratio increment modulo 2⁶⁴ and apply the finalizer. The high 52 bits divided by 2⁵² select 0101 on [0,p) and 0110 otherwise. The observed counts were 771/1024 then 279/1024, yielding signed diagnostic errors of 3/1024 and 23/1024. Reusing the tape pairs the two estimates. Keep exactly the same tape and file under downstream outcome variation.

Use only the exact support weights for primary moments. The 1/1024 sample weights belong to a separate diagnostic approximation. Neither multiply them by the posterior again nor combine them with the exact support. Positive mass with missing conditional support must cause conflict. Downstream identification and a common estimand must be established separately.
