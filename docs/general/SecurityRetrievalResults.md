# Independent defensive implementation review of R1

**Execution evidence blocked at 92e5353.** Reviewed the fixed private workers against RetrievalSupplement.md. Local staging matched all 482 tracked files at 92e53532d69b12664e42d7071ade6e203df59bb4. I inspected the supplied artifacts without launching builds.

[rescue6a](https://app.buildbuddy.io/invocation/d9fb29e9-d09e-4152-9bf9-045598c756df) executed four targets. general_oracle and population_candidates passed. Both rescue_names and rescue_fields failed the same preliminary test in benchmarks/identity/general/test_rescue.py at line 53. Five rows repeated 120 times produce 600 rows, within the accepted 2–864 interval of offers. The test incorrectly expects rejection. Check acceptance at 864 and rejection at 865 without changing the cap. The shell stops on failure, so this run supplies no R1 panel measurements.

## Static assessment

I found no other blocking issue for the fixed inputs. Training labels determine a single fallback flag in a separate panel namespace. Test truth enters evaluation only. The categorical constructor uses three field postings and bounded masks. It checks true-link containment in the simulator frame during evaluation. Both tracks count unordered links once using upper-triangle masks. Missing-name additions stay outside scoring. Original support is compared with the existing worker on reused frames. Results separate full and admissible frames and preserve abstention and publication denial.

The unscored indexed helper relies on controlled input generators. It does not duplicate every projection size check of the original worker before hashing. Reuse on arbitrary input would require upstream validation. The study cannot establish retrieval speed, inference quality or publication eligibility.

## Follow-up at a803f16

The correction explicitly accepts 864 and rejects 865 without altering the solver or index limits. It restores the original 512-row and field/context bounds before hashing in indexed and adds malformed projection cases. This resolves the input validation reservation above. All 482 tracked files in the new local staging area matched a803f1686e2f3c39d5c23bd3a9be5f9f4e3c13e5.

**No remaining blocker for the private study at a803f16.** [rescue6b](https://app.buildbuddy.io/invocation/7ef7a5a1-4195-460c-b5ec-59bcbf83c6a0) executed and passed all four targets. Both archived rescue reports matched their worker logs and recorded four successful preliminary tests, abstention, ineligibility and no publication.

- Across 200 new name rosters, the base missed the recall gate 144 times. Rescue recovered 1,607 links with 1,548,097 additional comparisons. Both previously failing synthetic frames recovered all positives. The two reused real frames had no missing names and no change.
- Across 1,600 categorical test rosters the base missed the recall gate 511 times. Both rescues passed every recall gate while still missing 130 links. Unrestricted rescue added 64,918,512 comparisons. The source-aware variant retained the entire admissible frame 446 times, including every roster in control 6. Structural exclusions alone establish no attribute pruning benefit.

These findings are limited to the declared frames. No scoring cost or posterior behavior on added edges was measured.
