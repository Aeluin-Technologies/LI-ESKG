# Independent defensive design review of D1

**Approved for private diagnostic development.** Reviewed DesignProtocol.md at SHA-256 `a46f357ee5e50ca779e9276134593c4226a511d75ecf9b763d94c9de8af54604` before implementation. No blocking design issue. The following conditions preserve the existing research boundary.

- Confine the bijection constraint and conditional oracle to the two stated simulator controls. Verify the source counts and complete 28-query frame. Keep truth, row identifiers, corruption flags and earlier outcomes outside inference. Record generator, new split, replicate range, seed, code and input provenance. Leave all registered models, receipts, publication paths and abstention gates unchanged.
- Enforce eight rows, exactly 24 distinct bijections and 64 latent triples. Check positive finite normalizers, normalized masses and both marginal tails against the exact reference with absolute errors strictly below 1e-10. Handle structural zeros explicitly. Fail closed on unexpected nonfinite scores, invalid denominators or incomplete runs. Never clip away a failed comparison or discard a roster.
- Bound work to 1,000 rosters per control and 2,000 paired whole-roster resamples per control. Stream exact worlds one roster or bounded batch at a time. Retain compact paired statistics for resampling. Preserve worker limits and cancellation, and emit aggregate diagnostics only.
- State the denominators for the 28-pair frame and 16 cross-source pairs separately. Keep the 10% criterion and earlier results intact. The joint oracle ceiling cannot qualify a channel. Archive the four retrieval panels separately under existing access and data controls, including failures and unchanged thresholds.

This assessment covers the design only. It establishes no execution, performance or release result.
