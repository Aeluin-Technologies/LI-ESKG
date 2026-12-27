# Independent defensive design review of R1

**Approved for private diagnostic development.** Reviewed RetrievalSupplement.md at SHA-256 `844a73331df5bcc437c04a55cf44ce55e8c6bcaac87d8b938962cf151671c5f2`. No blocking design conflict. Preserve these conditions during implementation.

- Pass only projected observations, the declared collection rule where applicable and a frozen training-derived pruning flag to candidate construction. Isolate training labels in calibration and test labels in evaluation. Keep the two new split namespaces restricted to panel simulations. Never use keys, truth sidecars or test failures to tune retrieval.
- Verify base edge support against the original worker on the four reused frames. Bound the new runs to 200 name simulations and 16 × 100 paired categorical rosters. Process one panel pair at a time. Bound bit positions to the validated roster, mask complements, exclude self-links, check symmetry and count each unique unordered comparison, including fully retained frames. Preserve worker limits and suppress row-level logs and errors.
- Check collection assumptions against simulator truth after construction. A structural exclusion of a true pair invalidates the design and must remain visible. Show the complete and admissible denominators, fallback frequency, unpruned frames, missed links and gate failures separately. A perfect recall on an unpruned admissible frame establishes no attribute pruning benefit.
- Keep extra candidates outside scoring, inference, approvals and publication. Preserve earlier failures and thresholds. Only aggregate descriptive evidence may leave the worker. Reused public panels cannot establish independent validation.

This review covers the specification only. No execution or release claim follows.
