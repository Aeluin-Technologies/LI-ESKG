# Independent defensive implementation review of I1

**Partial acceptance at 53c7fa3fba25127a884561bdda008d3ddd46767b.** Reviewed the diff from 374c0b8 and all six run15a aggregate outputs. The two small studies are usable as private implementation checks. The scale comparison and interruption handling require correction. No local execution of models or tests.

## Findings

1. **Scale control failed on all three fixtures.** independent_scale.py passes the shared 10¹² work ceiling to indexed_collapsed. general/large.rs requires Budget.valid(), which caps that request at 10¹¹. Each indexed arm reports solver failure and the paired differences are empty. Restore the original scale.py ceiling for that method and repeat all three comparisons. Check completion explicitly before interpreting timing.
2. **Cancellation and refusal classification.** python/src/independent.rs maps every Python Gamma failure to Numeric and consumes signal errors in the callback. independent_audit.run then recovers every ValueError, including cancellation or an invalid private envelope, as a sampler outcome. This can allow work to continue after interruption. Preserve cancellation through the adapter, abort on unexpected authority or contract errors and limit recovery to expected refusals. Verify returned charges in the consumer. Test interruption inside a batch and during solver polling. No partial Rust sample is returned.
3. **Boundary.** The closed named decoder, population pin, zero-discount restriction, scenario and trajectory bounds, positive factors, checked slack and shape validation are consistent with the prospective design. Resource formulas have bounded integer products. The largest reservations are 586,548,314,112 work units and 373,030,912 solver bytes. Batch scratch is bounded independently of attempts. Wire caps are 16 MiB in and 128 MiB out. Neither quota bounds Python copies or process RSS. Imports, permissions, RNG trust and downstream confidentiality remain host duties.

## Evidence and limits

The 14 deterministic cases cover 349,504 scenario-allocations and 10,588 partition entries with maximum error below 3.2e-14. Each prior completed 100 rosters across all six methods. The two studies retain the 27,000-check family with zero missing and zero failed tests. For 409,600 accepted draws each, DP consumed 5,003,654 proposals and M-EP consumed 966,034. All 1,200 historical diagnostic screens still report indeterminate.

The 504, 864 and 4,096 row direct results reconcile with the frozen charges and 16 monitored queries. They consumed 49,849, 49,477 and 50,925 proposals respectively. The largest fixture reports 1,082,740 KiB peak process RSS. The worker reports verified reference resources. All six records deny publication and eligibility and retain abstention. No raw draws or rows appear in the inspected aggregates. These controls do not establish calibration, production readiness or comparative speed.

## Follow-up at c2555fd8214e348a8a054b0c90d80fe0d4d0c43d

**Both source findings addressed.** The indexed request now uses 10¹¹ work units independently of the direct sampler. The consumer recomputes direct reservations and checks scenario and roster sizes. Signal polling and non-Exception interruptions in the Gamma callback map to a sanitized KeyboardInterrupt. Only the two declared direct exhaustion and numerical failures remain recoverable. Unexpected refusals and authority failures propagate. Regression tests cover the interrupted Gamma path, unrecognized errors and exact indexed configuration. Polling remains cooperative, and the trusted host still controls NumPy and supervision.

The run15b oracle record reproduces run15a exactly. Both prior studies reproduce the verification objects and all six method summaries excluding timing. All 27,000 checks were present and none failed. All original diagnostic vetoes remain. The corrected 504 and 864 comparisons now contain both estimators with exact direct and indexed reservations. Their maximum absolute conditional differences across the 16 monitored pairs were below 0.000224 and 0.000114 respectively.

The 4,096-row replay completed both methods over the full roster with 200,000 guides and 16 common monitored pairs. Both charges reconcile. Direct simulation again consumed 50,925 proposals from 50,944 generated. Maximum absolute differences were below 0.00002277 for conditional tails and 0.002198 for empirical tails. The process peak was 1,085,892 KiB. All six scale-method diagnostics remain indeterminate on verified reference workers. The single sequential comparison cannot establish general throughput or accuracy. All six aggregate records retain mandatory abstention and publication denial.

**Final disposition.** No outstanding blocker for this private experiment at c2555fd. This follow-up covers source and six aggregate records. Test-suite execution receipts are tracked by the integrator.
