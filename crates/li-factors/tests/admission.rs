//! Admission must reject unsupported tensor sizes before allocation.

use li_factors::admission::{AdmissionError, Budget};

#[test]
fn rejects_oversized_tensors_before_emission() {
    let budget = Budget {
        proposals: 8,
        cells: 1_000,
        labels: 16,
        tensor_bytes: 4096,
    };
    assert_eq!(budget.check_shape(&[100; 4]), Err(AdmissionError::Budget));
    assert_eq!(
        budget.check_shape(&[u16::MAX; 8]),
        Err(AdmissionError::Budget)
    );
    assert_eq!(budget.check_shape(&[32, 16]), Err(AdmissionError::Budget));
}

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use li_core::scoped::{Generation, Issuer, Kind, Ref, ScopeError};
use li_core::{ObservationEnvelope, ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::{
    Declaration, Domain, Emission, Gate, Model, Occurrence, Plan, Projection,
    ScopedProvider, Term, admit,
};
use li_factors::{
    CandidateBuffer, FactorBuffer, FactorProvider, FactorTable,
    ProviderContext, ProviderError,
};
use smallvec::smallvec;

#[derive(Default)]
struct Fixture {
    supplied: Option<ProviderArtifact>,
    reverse: bool,
    unsupported: bool,
    calls: AtomicUsize,
    emissions: AtomicUsize,
}

const ID: ProviderId = ProviderId(1);

impl FactorProvider for Fixture {
    fn artifact(&self) -> ProviderArtifact {
        self.supplied.clone().unwrap_or(ProviderArtifact {
            provider: ID,
            schema: SchemaId(1),
            model_version: 1,
            calibration_id: 1,
        })
    }

    fn scoped(&self) -> Option<&dyn ScopedProvider> {
        (!self.unsupported).then_some(self)
    }

    fn generate_candidates(
        &self,
        _: &[ObservationEnvelope],
        _: ProviderContext,
        _: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }

    fn emit_factors(
        &self,
        _: &[ObservationEnvelope],
        _: &CandidateBuffer,
        _: ProviderContext,
        _: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }
}

impl ScopedProvider for Fixture {
    fn candidates(
        &self,
        _: &Generation,
        _: &Ref,
        _: usize,
    ) -> Result<Vec<Ref>, AdmissionError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(vec![])
    }

    fn plan(
        &self,
        generation: &Generation,
        factor: &Ref,
        domains: &[Domain],
    ) -> Result<Plan, AdmissionError> {
        Ok(Plan {
            generation: generation.clone(),
            factor: factor.clone(),
            axes: domains.to_vec(),
        })
    }

    fn emit(&self, plan: &Plan) -> Result<Emission, AdmissionError> {
        self.emissions.fetch_add(1, Ordering::Relaxed);
        let mut plan = plan.clone();
        if self.reverse {
            plan.axes.reverse();
        }
        let table = FactorTable::new(
            smallvec![0, 1],
            smallvec![2, 2],
            vec![0.0; 4],
            vec![],
        )
        .map_err(|_| AdmissionError::Table)?;
        Ok(Emission {
            plan,
            table,
            allowed: vec![true; 4],
        })
    }
}

fn pin(kind: Kind, key: &str) -> Result<Ref, ScopeError> {
    Ref::new(
        "one",
        Issuer::new("li", "local", "view", "images")?,
        kind,
        key,
        "1",
    )
}

fn batch() -> Result<Projection, ScopeError> {
    let a = pin(Kind::Observation, "a")?;
    let b = pin(Kind::Observation, "b")?;
    let contract = Declaration {
        axes: vec![a.clone(), b.clone()],
        provider: ID,
        model: pin(Kind::Model, "pair")?,
        term: Term::Likelihood,
        roots: vec![pin(Kind::Root, "photo")?],
    };
    Ok(Projection {
        generation: Generation::new(
            pin(Kind::Scope, "one")?,
            pin(Kind::Generation, "first")?,
        )?,
        observations: [b, a]
            .into_iter()
            .map(|observation| Occurrence {
                observation,
                aliases: BTreeMap::new(),
                birth: false,
                noise: true,
                gate: Gate::WithOutside,
            })
            .collect(),
        relations: vec![],
        providers: BTreeMap::from([(ID, Fixture::default().artifact())]),
        origins: BTreeMap::from([(
            pin(Kind::Root, "photo")?,
            pin(Kind::Root, "photo")?,
        )]),
        declarations: BTreeMap::from([(
            pin(Kind::Factor, "image")?,
            contract,
        )]),
    })
}

const LIMIT: Budget = Budget {
    proposals: 8,
    cells: 4,
    labels: 16,
    tensor_bytes: 36,
};

fn run(
    batch: Projection,
    provider: &Fixture,
) -> Result<Model, AdmissionError> {
    let provider: &dyn FactorProvider = provider;
    admit(batch, &BTreeMap::from([(ID, provider)]), LIMIT, || true)
}

#[test]
fn rejects_duplicate_occurrences_and_ocr_before_callbacks()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = Fixture::default();
    let mut duplicate = batch()?;
    duplicate.observations.push(
        duplicate
            .observations
            .first()
            .ok_or("missing fixture")?
            .clone(),
    );
    assert_eq!(
        run(duplicate, &provider).err(),
        Some(AdmissionError::Projection)
    );
    let mut ocr = batch()?;
    let copy = ocr
        .declarations
        .values()
        .next()
        .ok_or("missing fixture")?
        .clone();
    ocr.declarations.insert(pin(Kind::Factor, "ocr")?, copy);
    assert_eq!(run(ocr, &provider).err(), Some(AdmissionError::Lineage));
    let mut missing = batch()?;
    for declaration in missing.declarations.values_mut() {
        declaration.roots.clear();
    }
    assert_eq!(run(missing, &provider).err(), Some(AdmissionError::Lineage));
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    Ok(())
}

#[test]
fn layout_support_and_aggregate_budget_are_mandatory()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = Fixture::default();
    let mut overload = batch()?;
    let mut extra = overload
        .declarations
        .values()
        .next()
        .ok_or("missing fixture")?
        .clone();
    let independent = pin(Kind::Root, "new capture")?;
    overload
        .origins
        .insert(independent.clone(), independent.clone());
    extra.roots = vec![independent];
    overload
        .declarations
        .insert(pin(Kind::Factor, "second")?, extra);
    assert_eq!(run(overload, &provider).err(), Some(AdmissionError::Budget));
    assert_eq!(provider.emissions.load(Ordering::Relaxed), 0);
    let reversed = Fixture {
        reverse: true,
        ..Fixture::default()
    };
    assert_eq!(run(batch()?, &reversed).err(), Some(AdmissionError::Table));
    let unsupported = Fixture {
        unsupported: true,
        ..Fixture::default()
    };
    assert_eq!(
        run(batch()?, &unsupported).err(),
        Some(AdmissionError::Unsupported)
    );
    assert_eq!(run(batch()?, &provider)?.factors().len(), 1);
    Ok(())
}

#[test]
fn matching_incomplete_roster_is_refused_before_candidates()
-> Result<(), Box<dyn std::error::Error>> {
    for (provider, schema, model_version, calibration_id) in [
        (0, 0, 0, 0),
        (0, 1, 1, 1),
        (1, 0, 1, 1),
        (1, 1, 0, 1),
        (1, 1, 1, 0),
    ] {
        let id = ProviderId(provider);
        let artifact = ProviderArtifact {
            provider: id,
            schema: SchemaId(schema),
            model_version,
            calibration_id,
        };
        let fixture = Fixture {
            supplied: Some(artifact.clone()),
            ..Fixture::default()
        };
        let mut projection = batch()?;
        projection.providers = BTreeMap::from([(id, artifact)]);
        for factor in projection.declarations.values_mut() {
            factor.provider = id;
        }
        let callback: &dyn FactorProvider = &fixture;
        let result = admit(
            projection,
            &BTreeMap::from([(id, callback)]),
            LIMIT,
            || true,
        );
        assert_eq!(result.err(), Some(AdmissionError::Projection));
        assert_eq!(fixture.calls.load(Ordering::Relaxed), 0);
    }
    Ok(())
}

#[test]
fn copied_root_under_another_issuer_cannot_vote_twice()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = Fixture::default();
    let mut projection = batch()?;
    let copied = Ref::new(
        "one",
        Issuer::new("ocr", "local", "view", "text")?,
        Kind::Root,
        "copy",
        "1",
    )?;
    let mut extra = projection
        .declarations
        .values()
        .next()
        .ok_or("missing fixture")?
        .clone();
    projection
        .origins
        .insert(copied.clone(), pin(Kind::Root, "photo")?);
    extra.roots = vec![copied];
    projection
        .declarations
        .insert(pin(Kind::Factor, "ocr")?, extra);
    let callback: &dyn FactorProvider = &provider;
    let result = admit(
        projection,
        &BTreeMap::from([(ID, callback)]),
        Budget {
            cells: 8,
            tensor_bytes: 72,
            ..LIMIT
        },
        || true,
    );
    assert_eq!(result.err(), Some(AdmissionError::Lineage));
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    Ok(())
}

#[test]
fn rejects_missing_cyclic_foreign_and_mixed_revision_origins_before_callbacks()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = Fixture::default();
    let root = pin(Kind::Root, "photo")?;
    let copy = pin(Kind::Root, "copy")?;
    let newer =
        Ref::new("one", root.issuer().clone(), Kind::Root, "photo", "2")?;
    let foreign =
        Ref::new("two", root.issuer().clone(), Kind::Root, "photo", "1")?;
    for origins in [
        BTreeMap::new(),
        BTreeMap::from([(root.clone(), copy.clone())]),
        BTreeMap::from([
            (root.clone(), copy.clone()),
            (copy.clone(), root.clone()),
        ]),
        BTreeMap::from([
            (root.clone(), foreign.clone()),
            (foreign.clone(), foreign),
        ]),
        BTreeMap::from([(root.clone(), root.clone()), (newer.clone(), newer)]),
    ] {
        let mut projection = batch()?;
        projection.origins = origins;
        assert_eq!(
            run(projection, &provider).err(),
            Some(AdmissionError::Lineage)
        );
    }
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    Ok(())
}

#[test]
fn structural_validation_is_available_before_journal_acceptance()
-> Result<(), ScopeError> {
    let mut projection = batch()?;
    assert_eq!(projection.validate(), Ok(()));
    projection.origins.clear();
    assert_eq!(projection.validate(), Err(AdmissionError::Lineage));
    Ok(())
}

#[test]
fn table_offset_matches_widened_oracle_and_never_wraps() {
    use li_factors::row_step;
    for prefix in [0, 1, 2, usize::MAX / 2, usize::MAX - 1, usize::MAX] {
        for width in [0, 1, 2, 3, usize::from(u16::MAX), usize::MAX] {
            for digit in [0, 1, width.saturating_sub(1), width, usize::MAX] {
                let exact = prefix as u128 * width as u128 + digit as u128;
                let expected = if digit < width {
                    usize::try_from(exact).ok()
                } else {
                    None
                };
                assert_eq!(row_step(prefix, width, digit), expected);
            }
        }
    }
}
