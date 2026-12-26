//! Direct support is independent of strategy order and latent truth.

use std::cell::Cell;
use std::collections::BTreeSet;

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::AdmissionError;
use li_factors::candidates::{
    CandidateGraph, CandidateLimits, CandidateProvider, Channel, Contribution,
    Modality, Profile, Proposals, Signal, collect,
};

type Test = Result<(), Box<dyn std::error::Error>>;

fn reference(tenant: &str, kind: Kind, key: &str) -> Result<Ref, ScopeError> {
    Ref::new(tenant, Issuer::new("o", "i", "w", "c")?, kind, key, "1")
}

struct Panel {
    generation: Generation,
    rows: Vec<Ref>,
}

impl Panel {
    fn new(tenant: &str, count: usize) -> Result<Self, ScopeError> {
        Ok(Self {
            generation: Generation::new(
                reference(tenant, Kind::Scope, "scope")?,
                reference(tenant, Kind::Generation, "projection")?,
            )?,
            rows: (0..count)
                .map(|i| reference(tenant, Kind::Observation, &i.to_string()))
                .collect::<Result<_, _>>()?,
        })
    }

    fn channel<'a>(&'a self, id: u64, signal: Signal<'a>) -> Channel<'a> {
        Channel {
            generation: &self.generation,
            observations: &self.rows,
            artifact: ProviderArtifact {
                provider: ProviderId(id),
                schema: SchemaId(1),
                model_version: 2,
                calibration_id: 3,
            },
            signal,
        }
    }

    fn run(
        &self,
        channels: &[Channel<'_>],
    ) -> Result<CandidateGraph, AdmissionError> {
        collect(
            &self.generation,
            &self.rows,
            channels,
            CandidateLimits::default(),
            || true,
        )
    }
}

#[test]
fn all_channels_keep_direct_support_and_costs_separate() -> Test {
    let panel = Panel::new("tenant", 4)?;
    let vectors = [
        Some(vec![0., 1.]),
        None,
        Some(vec![0., 2.]),
        Some(vec![1., 0.]),
    ];
    let documents = [vec![], vec![1], vec![2], vec![1, 3]];
    let contexts = [vec![], vec![], vec![4], vec![4]];
    let channels = [
        panel.channel(1, Signal::Structured(&[(1, 0)])),
        panel.channel(
            2,
            Signal::Spatial {
                points: &[
                    Some((0., 179.999)),
                    Some((0., -179.999)),
                    None,
                    Some((1., 0.)),
                ],
                metres: 225.,
            },
        ),
        panel.channel(
            3,
            Signal::Temporal {
                micros: &[
                    Some(i64::MIN),
                    Some(i64::MAX),
                    Some(i64::MAX - 2),
                    None,
                ],
                tolerance: 2,
            },
        ),
        panel.channel(
            4,
            Signal::Visual {
                vectors: &vectors,
                cosine: 0.9,
            },
        ),
        panel.channel(5, Signal::Document(&documents)),
        panel.channel(6, Signal::Contextual(&contexts)),
    ];
    let graph = panel.run(&channels)?;
    assert_eq!(graph.generation(), &panel.generation);
    assert_eq!(graph.observations(), panel.rows);
    assert_eq!(graph.pairs().len(), 5);
    assert_eq!(
        graph.pairs().get(&(0, 1)),
        Some(&BTreeSet::from([ProviderId(1), ProviderId(2)]))
    );
    assert!(!graph.pairs().contains_key(&(0, 3)));
    let report = graph.evaluate(&BTreeSet::from([(0, 1), (0, 3), (2, 3)]))?;
    assert_eq!(report.union.recall(), Some(2. / 3.));
    assert_eq!(report.union.false_negatives(), 1);
    assert_eq!(report.union.degree(), &[2, 3, 3, 2]);
    assert_eq!(report.union.reduction(), Some(1. / 6.));
    for (id, strategy) in &report.strategies {
        assert_eq!(strategy.support.candidates(), 1);
        assert!(strategy.cost.work > 0);
        assert_eq!(strategy.unique_positives, usize::from(id.0 == 6));
        assert_eq!(strategy.declaration.artifact.provider, *id);
        assert_eq!(
            strategy.declaration.profile.contribution,
            if id.0 == 1 {
                Contribution::ConditionalPair
            } else {
                Contribution::RetrievalOnly
            }
        );
    }
    assert_eq!(report.strategies.len(), 6);
    Ok(())
}

#[test]
fn exhaustive_three_row_union_matches_set_oracle_in_both_orders() -> Test {
    let panel = Panel::new("tenant", 3)?;
    let subsets = (0..8)
        .map(|mask| {
            [(0, 1), (0, 2), (1, 2)]
                .into_iter()
                .enumerate()
                .filter_map(|(i, pair)| (mask & (1 << i) != 0).then_some(pair))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for left in &subsets {
        for right in &subsets {
            let mut channels = [
                panel.channel(1, Signal::Structured(left)),
                panel.channel(2, Signal::Structured(right)),
            ];
            let result = panel.run(&channels)?;
            channels.reverse();
            assert_eq!(result.pairs(), panel.run(&channels)?.pairs());
            let expected: BTreeSet<_> =
                left.iter().chain(right).copied().collect();
            assert_eq!(expected, result.pairs().keys().copied().collect());
            for labels in &subsets {
                let truth = labels.iter().copied().collect();
                let report = result.evaluate(&truth)?;
                assert_eq!(
                    report.union.false_negatives(),
                    truth.difference(&expected).count()
                );
                let first = report
                    .strategies
                    .get(&ProviderId(1))
                    .ok_or("missing strategy")?;
                assert_eq!(
                    first.unique_positives,
                    labels
                        .iter()
                        .filter(|pair| left.contains(pair) &&
                            !right.contains(pair))
                        .count()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn malformed_inputs_never_yield_partial_support() -> Test {
    let panel = Panel::new("t", 2)?;
    let invalid = [
        Signal::Structured(&[(0, 1), (1, 0)]),
        Signal::Structured(&[(1, 1)]),
        Signal::Structured(&[(0, 2)]),
        Signal::Temporal {
            micros: &[None],
            tolerance: 0,
        },
        Signal::Spatial {
            points: &[Some((91., 2.)), None],
            metres: 10.,
        },
        Signal::Spatial {
            points: &[None, None],
            metres: f64::NAN,
        },
        Signal::Visual {
            vectors: &[Some(vec![0.]), None],
            cosine: 0.9,
        },
        Signal::Visual {
            vectors: &[Some(vec![f32::NAN]), None],
            cosine: 0.9,
        },
        Signal::Visual {
            vectors: &[Some(vec![1.]), Some(vec![1., 2.])],
            cosine: 0.9,
        },
        Signal::Visual {
            vectors: &[Some(vec![1.; 4097]), None],
            cosine: 0.9,
        },
        Signal::Document(&[vec![1, 1], vec![1]]),
        Signal::Contextual(&[vec![0], vec![]]),
    ];
    for signal in invalid {
        assert!(
            panel
                .run(&[
                    panel.channel(1, Signal::Structured(&[(0, 1)])),
                    panel.channel(2, signal)
                ])
                .is_err()
        );
    }
    let one = Panel::new("t", 1)?;
    let graph = one.run(&[one.channel(1, Signal::Structured(&[]))])?;
    let report = graph.evaluate(&BTreeSet::new())?;
    assert_eq!(report.union.reduction(), None);
    assert_eq!(report.union.recall(), None);
    assert!(graph.evaluate(&BTreeSet::from([(0, 1)])).is_err());
    Ok(())
}

#[test]
fn no_relabelling_foreign_projections_or_recycling_strategy_ids() -> Test {
    let panel = Panel::new("t", 2)?;
    let foreign = Panel::new("u", 2)?;
    let mut reversed = Panel::new("t", 2)?;
    reversed.rows.reverse();
    let mut mixed = Panel::new("t", 2)?;
    mixed.rows.pop();
    mixed.rows.push(reference("u", Kind::Observation, "1")?);
    let sealed = Signal::Structured(&[(0, 1)]);
    assert!(panel.run(&[foreign.channel(1, sealed)]).is_err());
    assert!(panel.run(&[reversed.channel(1, sealed)]).is_err());
    assert!(mixed.run(&[mixed.channel(1, sealed)]).is_err());
    assert!(
        panel
            .run(&[panel.channel(1, sealed), panel.channel(1, sealed)])
            .is_err()
    );
    assert!(panel.run(&[panel.channel(0, sealed)]).is_err());
    let mut duplicate = Panel::new("t", 1)?;
    duplicate.rows.push(reference("t", Kind::Observation, "0")?);
    assert!(duplicate.run(&[duplicate.channel(1, sealed)]).is_err());
    Ok(())
}

#[test]
fn raw_proposals_and_vector_work_are_bounded_and_revocable() -> Test {
    let panel = Panel::new("t", 2)?;
    let signals = [
        panel.channel(1, Signal::Structured(&[(0, 1)])),
        panel.channel(2, Signal::Structured(&[(0, 1)])),
    ];
    let limits = CandidateLimits {
        proposals: 1,
        ..CandidateLimits::default()
    };
    assert_eq!(
        collect(&panel.generation, &panel.rows, &signals, limits, || true)
            .err(),
        Some(AdmissionError::Budget)
    );
    let vectors = [Some(vec![1.; 512]), Some(vec![1.; 512])];
    let visual = [panel.channel(
        1,
        Signal::Visual {
            vectors: &vectors,
            cosine: 0.5,
        },
    )];
    let short = CandidateLimits {
        work: 1024,
        ..CandidateLimits::default()
    };
    assert_eq!(
        collect(&panel.generation, &panel.rows, &visual, short, || true).err(),
        Some(AdmissionError::Budget)
    );
    let calls = Cell::new(0);
    assert_eq!(
        collect(
            &panel.generation,
            &panel.rows,
            &signals,
            CandidateLimits::default(),
            || {
                calls.set(calls.get() + 1);
                calls.get() < 4
            }
        )
        .err(),
        Some(AdmissionError::Cancelled)
    );
    Ok(())
}

struct Broken;

impl CandidateProvider for Broken {
    fn profile(&self) -> Profile {
        Profile {
            modality: Modality::Contextual,
            version: 1,
            admission: "common role",
            contribution: Contribution::RetrievalOnly,
            limitation: "roles can be shared",
        }
    }

    fn generate(
        &self,
        sink: &mut Proposals<'_>,
    ) -> Result<(), AdmissionError> {
        sink.offer(0, 1)?;
        assert!(sink.offer(1, 0).is_err());
        Ok(())
    }
}

#[test]
fn extension_cannot_ignore_rejections() -> Test {
    let panel = Panel::new("t", 2)?;
    assert_eq!(
        panel
            .run(&[panel.channel(1, Signal::External(&Broken))])
            .err(),
        Some(AdmissionError::Provider)
    );
    Ok(())
}

#[test]
fn shared_cells_use_only_direct_intersections_and_count_zero_candidates()
-> Test {
    let panel = Panel::new("x", 4)?;
    let cells = [vec![1, 5], vec![3, 5, 6], vec![2, 6], vec![]];
    let graph =
        panel.run(&[panel.channel(1, Signal::SpatialCells(&cells))])?;
    let result = graph.evaluate(&BTreeSet::from([(0, 2)]))?;
    assert_eq!(result.union.degree(), &[1, 2, 1, 0]);
    assert_eq!(result.union.possible(), 6);
    assert_eq!(result.union.hits(), 0);
    assert_eq!(result.union.positives(), 1);
    assert_eq!(result.union.recall(), Some(0.));
    assert!(graph.evaluate(&BTreeSet::from([(1, 0)])).is_err());
    Ok(())
}

#[test]
fn no_provider_callbacks_before_all_scopes_and_artifacts_are_checked() -> Test
{
    struct Spy(Cell<bool>);
    impl CandidateProvider for Spy {
        fn profile(&self) -> Profile {
            self.0.set(true);
            Broken.profile()
        }

        fn generate(
            &self,
            _: &mut Proposals<'_>,
        ) -> Result<(), AdmissionError> {
            self.0.set(true);
            Ok(())
        }
    }

    let panel = Panel::new("t", 2)?;
    let spy = Spy(Cell::new(false));
    let mut stale = Panel::new("t", 2)?;
    stale.generation = Generation::new(
        reference("t", Kind::Scope, "older")?,
        reference("t", Kind::Generation, "projection")?,
    )?;
    let mut unpinned = panel.channel(2, Signal::Structured(&[]));
    unpinned.artifact.calibration_id = 0;
    for invalid in [unpinned, stale.channel(2, Signal::Structured(&[]))] {
        assert_eq!(
            panel
                .run(&[panel.channel(1, Signal::External(&spy)), invalid])
                .err(),
            Some(AdmissionError::Projection)
        );
        assert!(!spy.0.get());
    }
    assert_eq!(
        collect(
            &panel.generation,
            &panel.rows,
            &[panel.channel(1, Signal::External(&spy))],
            CandidateLimits::default(),
            || false
        )
        .err(),
        Some(AdmissionError::Cancelled)
    );
    assert!(!spy.0.get());
    Ok(())
}
