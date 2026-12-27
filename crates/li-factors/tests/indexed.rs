//! Direct-support oracles and work bounds for the optional inverted index.
use li_core::scoped::{Generation, Issuer, Kind, Ref};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::AdmissionError;
use li_factors::candidates::{
    CandidateGraph, CandidateLimits, Channel, IndexedReferences, Signal,
    collect,
};

fn run(
    rows: &[Vec<u64>],
    work: usize,
) -> Result<CandidateGraph, AdmissionError> {
    let make = |kind, key: &str| {
        Ref::new("bench", Issuer::new("o", "i", "w", "c")?, kind, key, "1")
    };
    let projection = || AdmissionError::Projection;
    let generation = Generation::new(
        make(Kind::Scope, "scope").map_err(|_| projection())?,
        make(Kind::Generation, "generation").map_err(|_| projection())?,
    )
    .map_err(|_| projection())?;
    let ids = (0..rows.len())
        .map(|i| make(Kind::Observation, &i.to_string()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| projection())?;
    let provider = IndexedReferences::Document(rows);
    collect(
        &generation,
        &ids,
        &[Channel {
            generation: &generation,
            observations: &ids,
            artifact: ProviderArtifact {
                provider: ProviderId(21),
                schema: SchemaId(1),
                model_version: 2,
                calibration_id: 1,
            },
            signal: Signal::External(&provider),
        }],
        CandidateLimits {
            work,
            ..CandidateLimits::default()
        },
        || true,
    )
}

#[test]
fn shared_keys_emit_each_pair_once_including_nonadjacent_rows()
-> Result<(), AdmissionError> {
    for n in 2_u64..40 {
        let rows: Vec<Vec<u64>> = (0..n)
            .map(|i| (1..=15).filter(|k| (k * i) % 11 < 4).collect())
            .collect();
        let graph = run(&rows, 100_000)?;
        for (i, a) in rows.iter().enumerate() {
            for (j, b) in rows.iter().enumerate().take(i) {
                assert_eq!(
                    graph.pairs().contains_key(&(j, i)),
                    a.iter().any(|k| b.contains(k))
                );
            }
        }
    }
    Ok(())
}

#[test]
fn oversized_postings_are_excluded_but_rare_witnesses_survive()
-> Result<(), AdmissionError> {
    for n in [64, 65, 4096] {
        let rows: Vec<_> = (0..n)
            .map(|i| {
                if i == 0 || i == n - 1 {
                    vec![1, 2]
                } else {
                    vec![1]
                }
            })
            .collect();
        let graph = run(&rows, 50_000)?;
        assert_eq!(graph.pairs().len(), if n == 64 { 2016 } else { 1 });
        assert!(graph.pairs().contains_key(&(0, n - 1)));
    }
    Ok(())
}

#[test]
fn malformed_or_over_budget_inputs_have_no_graph() {
    for invalid in [vec![0], vec![2, 1], vec![1, 1], vec![1; 513]] {
        assert!(run(&[invalid], 10_000).is_err());
    }
    assert!(matches!(
        run(&[vec![1], vec![1]], 2),
        Err(AdmissionError::Budget)
    ));
}
