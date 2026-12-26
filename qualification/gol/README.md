# LI scientific read qualification

This independent test workspace runs the real GOL scientific reader and
Cedar 4.14.0 on one synthetic private view. It adds no dependency to the
resolver. Supply a clean archive of GOL commit
`e27d955f0ba812b97ff6047ca79a2f8abc5fe3ac` at `gol-source/` relative to
the LI root in the BuildBuddy action. Include at least the upstream
workspace manifest and the complete `rust/` directory. The remote action
runs the following from the LI root.

```sh
cargo test --locked --manifest-path qualification/gol/Cargo.toml
```

[contract.json](contract.json) is a ten-field
`gol.science@1.0.0.ResultContract` instance. Its sole kind is
`IdentityHypothesis`. A downstream reader cannot strengthen the kind,
including when a policy decision inside the proposal accepted a partition.
[identity.golt](identity.golt) defines the pinned question subject and
restricted, immutable `ProposalEnvelope` element. The element contains
the lower-case hexadecimal postcard encoding of the LI
`li/identity-proposal/v1` exchange and its BLAKE3 digest. The test compares
the entire original exchange against an independently provisioned cut
before trusting the envelope. Neither a hash nor a successful structural
decode establishes authority. The fixture refuses exchanges above 32,600
bytes before hex encoding to stay within the GOL 65,536-byte list budget.

[policy.cedar](policy.cedar) grants four distinct actions on one view.
The fixture binds that resource to all observations, dependencies, scores,
definition commitments and the reviewed decision before accepting requests.
It exercises explicit forbids at extraction, publication, export and host
delivery, including a different tenant and a changed calibration domain.
The scientific read rechecks the full obligation set with Cedar before
read and release, and rejects a public sink, revoked grants and epistemic
substitution. The synthetic authority serializes policy changes with each
synchronous call. The committed definition digests refer to the fixture
contract and shape bytes, not a deployed registry archive.

The test covers the actual in-memory policy evaluators and LI journal
exchange. Production session authentication, policy distribution,
multi-writer coordination, registry publication, permanent storage and
network relationship checks require separate qualification. The consumer
has no callback for adding evidence to the resolving question.
