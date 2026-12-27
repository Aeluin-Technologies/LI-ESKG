//! Test the actual adapter boundary, including refusal before extraction.

use std::cell::Cell;
use std::collections::BTreeMap;

use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref,
};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::{Declaration, Gate, Occurrence, Projection, Term};
use li_factors::candidates::{Channel, Signal};
use li_inference::partitions::{Problem, Search};
use li_runtime::identity::{
    Batch, Link, Policy, Question, ROSTER_FACTOR, ROSTER_MODEL, resolve,
    resolve_union,
};
use li_storage::MemoryKvBackend;
use li_storage::ledger::proposals::{
    Access, Authority, Decision, Proposal, ProposalJournal, Right, Status,
};

type Test<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn pin(kind: Kind, key: &str) -> Test<Ref> {
    Ok(Ref::new(
        "one",
        Issuer::new("owner", "host", "view", "buyers")?,
        kind,
        key,
        "r1",
    )?)
}

fn request(size: usize) -> Test<Question> {
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "commit")?,
        namespace: "private",
        ontology: "example.identity",
        version: "2.0.0",
        symbol_kind: "type",
        symbol_key: "Proposal",
        generation: "7",
        deployment: "active",
        profile: "verified",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "verification")?,
    })?;
    let generation = Generation::new(
        pin(Kind::Scope, "scope")?,
        pin(Kind::Generation, "bundle")?,
    )?
    .with_definition(definition, "verified", 1)?;
    let root = pin(Kind::Root, "measurements")?;
    let model = pin(Kind::Model, "approved")?;
    let mut parents = BTreeMap::from([
        (root.clone(), vec![]),
        (model.clone(), vec![]),
        (generation.bundle().clone(), vec![root.clone()]),
    ]);
    let mut observations = Vec::new();
    for i in 0..size {
        let observation = pin(Kind::Observation, &i.to_string())?;
        parents.insert(observation.clone(), vec![root.clone()]);
        observations.push(Occurrence {
            observation,
            aliases: BTreeMap::new(),
            gate: Gate::Complete,
            birth: true,
            noise: false,
        });
    }
    let provider = ProviderId(1);
    let factor = Declaration {
        provider,
        axes: observations.iter().map(|o| o.observation.clone()).collect(),
        term: Term::Energy,
        model,
        roots: vec![root.clone()],
    };
    let projection = Projection {
        generation,
        observations,
        relations: vec![],
        providers: BTreeMap::from([(
            provider,
            ProviderArtifact {
                provider,
                schema: SchemaId(2),
                model_version: 1,
                calibration_id: 2,
            },
        )]),
        origins: BTreeMap::from([(root.clone(), root)]),
        declarations: BTreeMap::from([(pin(Kind::Factor, "pool")?, factor)]),
    };
    Ok(Question {
        projection,
        parents,
        question: pin(Kind::Identity, "q")?,
        operation: pin(Kind::Operation, "run")?,
        previous: None,
        valid: (1, 50),
        population: "buyers".into(),
        refutation: "Verify an independent registry identifier".into(),
        constraints: Problem {
            size,
            ..Problem::default()
        },
        search: Search::Exact { work: 500_000 },
        policy: Policy::Propose,
    })
}

fn batch(prior: f64, ratio: f64) -> Batch<'static> {
    let odds = ratio * prior / (1.0 - prior);
    Batch {
        provider: ProviderId(1),
        prior,
        projection_digest: [7; 32],
        features_digest: None,
        links: vec![Link {
            left: 0,
            right: 1,
            log2_odds: odds.log2(),
            probability: odds / (1.0 + odds),
            rule: "name".into(),
        }],
        additional: vec![],
    }
}

struct Gatekeeper<'a>(&'a Cell<Option<Right>>);
impl Authority for Gatekeeper<'_> {
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        if self.0.get().is_some_and(|r| access.required().contains(&r)) {
            return None;
        }
        Some(action())
    }
}

#[test]
fn remove_the_source_prior_then_marginalize_over_joint_alternatives() -> Test {
    for prior in [0.01, 0.2, 0.5, 0.9] {
        for (size, ratio, expected) in
            [(2, 3.0, 0.75), (3, 3.0, 2.0 / 3.0), (3, 1.0, 0.4)]
        {
            let denied = Cell::new(None);
            let mut journal = ProposalJournal::open(
                MemoryKvBackend::new(),
                pin(Kind::Scope, "scope")?,
                Gatekeeper(&denied),
            )?;
            let result = resolve(
                &mut journal,
                request(size)?,
                || Ok(batch(prior, ratio)),
                || true,
            )?;
            let proposal = journal
                .as_of(&pin(Kind::Identity, "q")?, 2, result.version)?
                .ok_or("missing")?;
            assert_eq!(proposal.decision, Decision::Hypothesis);
            assert_eq!(
                proposal.partitions.len(),
                if size == 2 { 2 } else { 5 }
            );
            assert!(
                (proposal.marginals.first().ok_or("pair")?.2 - expected).abs() <
                    1e-12
            );
            assert!(
                (proposal.basis.scores.first().ok_or("score")?.log_potential -
                    ratio.ln())
                .abs() <
                    1e-12
            );
        }
    }
    Ok(())
}

#[test]
fn refuse_feedback_before_extraction_and_recheck_before_commit() -> Test {
    let denied = Cell::new(None);
    let mut journal = ProposalJournal::open(
        MemoryKvBackend::new(),
        pin(Kind::Scope, "scope")?,
        Gatekeeper(&denied),
    )?;
    let before = journal.version()?;
    let mut feedback = request(2)?;
    feedback.parents.insert(
        pin(Kind::Model, "approved")?,
        vec![pin(Kind::Identity, "feedback")?],
    );
    let called = Cell::new(false);
    let extract = || {
        called.set(true);
        Ok(batch(0.1, 10.0))
    };
    assert!(resolve(&mut journal, feedback, extract, || true).is_err());
    for right in [Right::Read, Right::Contribute, Right::Influence] {
        denied.set(Some(right));
        assert!(resolve(&mut journal, request(2)?, extract, || true).is_err());
    }
    assert!(!called.get());
    denied.set(None);
    assert!(
        resolve(
            &mut journal,
            request(2)?,
            || {
                denied.set(Some(Right::Influence));
                extract()
            },
            || true
        )
        .is_err()
    );
    assert!(called.get());
    denied.set(None);
    assert_eq!(before, journal.version()?);
    Ok(())
}

#[test]
fn validate_routing_before_opening_any_projected_record() -> Test {
    let denied = Cell::new(None);
    let mut journal = ProposalJournal::open(
        MemoryKvBackend::new(),
        pin(Kind::Scope, "scope")?,
        Gatekeeper(&denied),
    )?;
    let called = Cell::new(false);
    for kind in [Kind::Operation, Kind::Identity, Kind::Payload] {
        let mut bad = request(2)?;
        let other = Ref::new(
            "other",
            bad.operation.issuer().clone(),
            kind,
            "wrong",
            "r1",
        )?;
        match kind {
            Kind::Operation => bad.operation = other,
            Kind::Identity => bad.question = other,
            _ => bad.previous = Some(other),
        }
        assert!(
            resolve(
                &mut journal,
                bad,
                || {
                    called.set(true);
                    Ok(batch(0.5, 1.0))
                },
                || true
            )
            .is_err()
        );
    }
    assert!(!called.get());
    Ok(())
}

fn pinned_question(factor: &str, model: &str) -> Test<Question> {
    let mut q = request(3)?;
    q.constraints.cannot_link.push((0, 1));
    let (_, mut declaration) =
        q.projection.declarations.pop_first().ok_or("factor")?;
    let training = q.parents.remove(&declaration.model).ok_or("model")?;
    declaration.model = pin(Kind::Model, model)?;
    q.parents.insert(declaration.model.clone(), training);
    q.projection
        .declarations
        .insert(pin(Kind::Factor, factor)?, declaration);
    Ok(q)
}

#[test]
fn mixed_pool_pins_refuse_before_measurement() -> Test {
    let denied = Cell::new(None);
    let mut journal = ProposalJournal::open(
        MemoryKvBackend::new(),
        pin(Kind::Scope, "scope")?,
        Gatekeeper(&denied),
    )?;
    for (factor, model) in
        [(ROSTER_FACTOR, "approved"), ("pooled-llr/v1", ROSTER_MODEL)]
    {
        let called = Cell::new(false);
        let q = pinned_question(factor, model)?;
        assert!(
            resolve(
                &mut journal,
                q,
                || {
                    called.set(true);
                    Ok(batch(0.5, 1.0))
                },
                || true
            )
            .is_err()
        );
        assert!(!called.get());
    }
    Ok(())
}

fn document_union(mut q: Question, bc: Option<f64>) -> Test<Proposal> {
    let denied = Cell::new(None);
    let mut journal = ProposalJournal::open(
        MemoryKvBackend::new(),
        pin(Kind::Scope, "scope")?,
        Gatekeeper(&denied),
    )?;
    let artifact = ProviderArtifact {
        provider: ProviderId(2),
        schema: SchemaId(3),
        model_version: 1,
        calibration_id: 1,
    };
    q.projection
        .providers
        .insert(artifact.provider, artifact.clone());
    let generation = q.projection.generation.clone();
    let rows = q
        .projection
        .observations
        .iter()
        .map(|o| o.observation.clone())
        .collect::<Vec<_>>();
    let documents = [
        vec![11],
        vec![22],
        if bc.is_some() { vec![11, 22] } else { vec![11] },
    ];
    let ac = || Link {
        left: 0,
        right: 2,
        rule: "name".into(),
        probability: 0.8,
        log2_odds: 2.0,
    };
    let rescored = Cell::new(false);
    let result = resolve_union(
        &mut journal,
        q,
        || {
            Ok(Batch {
                features_digest: Some(if bc.is_some() {
                    [9; 32]
                } else {
                    [8; 32]
                }),
                additional: vec![Channel {
                    generation: &generation,
                    observations: &rows,
                    artifact,
                    signal: Signal::Document(&documents),
                }],
                links: vec![ac()],
                ..batch(0.5, 4.0)
            })
        },
        |pairs| {
            rescored.set(true);
            assert_eq!(pairs, &[(0, 2), (1, 2)]);
            let odds =
                bc.ok_or(li_factors::admission::AdmissionError::Provider)?;
            Ok(vec![
                ac(),
                Link {
                    left: 1,
                    right: 2,
                    rule: "supplemental".into(),
                    log2_odds: odds,
                    probability: 1.0 / (1.0 + (-odds).exp2()),
                },
            ])
        },
        || true,
    )?;
    assert_eq!(rescored.get(), bc.is_some());
    let proposal = journal
        .as_of(&pin(Kind::Identity, "q")?, 2, result.version)?
        .ok_or("missing")?;
    assert_eq!(proposal.status, Status::Exact);
    assert_eq!(proposal.omitted_mass_bound, 0.0);
    assert_eq!(proposal.decision, Decision::Hypothesis);
    assert_eq!(
        proposal.basis.scores.first().ok_or("AC")?.selectors,
        [ProviderId(1), ProviderId(2)]
    );
    Ok(proposal.clone())
}

fn check_law(p: &Proposal, ac: f64, bc: f64) -> Test {
    let total = ac + bc + 1.0;
    assert_eq!(p.partitions.len(), 3);
    for (labels, weight) in
        [([0, 1, 0], ac), ([0, 1, 1], bc), ([0, 1, 2], 1.0)]
    {
        let world = p
            .partitions
            .iter()
            .find(|w| w.labels == labels)
            .ok_or("world")?;
        assert!((world.probability - weight / total).abs() < 1e-12);
    }
    assert_eq!(p.marginals.len(), 3);
    for ((i, j, mass), (a, b, weight)) in
        p.marginals
            .iter()
            .zip([(0, 1, 0.0), (0, 2, ac), (1, 2, bc)])
    {
        assert_eq!((*i, *j), (a, b));
        assert!((*mass - weight / total).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn historical_pool_dilutes_ac_when_documents_add_neutral_bc() -> Test {
    let run =
        |bc| document_union(pinned_question("pooled-llr/v1", "approved")?, bc);
    check_law(&run(None)?, 4.0, 1.0)?;
    check_law(&run(Some(0.0))?, 2.0, 1.0)
}

#[test]
fn fixed_roster_preserves_law_and_records_the_new_document_edge() -> Test {
    let run =
        |bc| document_union(pinned_question(ROSTER_FACTOR, ROSTER_MODEL)?, bc);
    let before = run(None)?;
    let after = run(Some(0.0))?;
    check_law(&before, 4.0_f64.cbrt(), 1.0)?;
    assert_eq!(before.partitions, after.partitions);
    assert_eq!(before.marginals, after.marginals);
    assert_eq!(before.candidates, [(0, 2)]);
    assert_eq!(after.candidates, [(0, 2), (1, 2)]);
    assert_eq!(before.basis.scores.first(), after.basis.scores.first());
    let added = after.basis.scores.last().ok_or("BC")?;
    assert_eq!(added.selectors, [ProviderId(2)]);
    assert_eq!(added.log_potential, 0.0);
    assert!(
        after
            .basis
            .dependencies
            .contains(&pin(Kind::Factor, ROSTER_FACTOR)?)
    );
    assert!(
        after
            .basis
            .dependencies
            .contains(&pin(Kind::Model, ROSTER_MODEL)?)
    );
    check_law(&run(Some(3.0))?, 4.0_f64.cbrt(), 2.0)?;
    assert!(
        run(Some(1e-14))?
            .basis
            .scores
            .last()
            .ok_or("BC")?
            .log_potential >
            0.0
    );
    Ok(())
}

#[test]
fn full_eight_record_exchange_survives_manifest_transport() -> Test {
    use li_storage::ledger::proposals::blocks::{BLOCK_BYTES, Manifest};
    let denied = Cell::new(None);
    let mut journal = ProposalJournal::open(
        MemoryKvBackend::new(),
        pin(Kind::Scope, "scope")?,
        Gatekeeper(&denied),
    )?;
    let result =
        resolve(&mut journal, request(8)?, || Ok(batch(0.5, 3.0)), || true)?;
    journal
        .export(
            &pin(Kind::Identity, "q")?,
            2,
            result.version,
            |exchange| -> Test {
                assert_eq!(exchange.proposal.partitions.len(), 4140);
                assert_eq!(exchange.proposal.marginals.len(), 28);
                let payload =
                    li_storage::postcard_adapter::serialize(&exchange)?;
                assert!(payload.len() > 65_536);
                let manifest = Manifest::seal(&payload)?;
                let chunks: Vec<_> = payload.chunks(BLOCK_BYTES).collect();
                assert_eq!(chunks.len(), 5);
                let verified = manifest.recover(chunks.iter().copied())?;
                assert_eq!(verified, payload);
                for omitted in 0..chunks.len() {
                    let mut short = chunks.clone();
                    short.remove(omitted);
                    assert!(manifest.recover(short).is_err());
                }
                let mut duplicate = chunks.clone();
                duplicate.push(chunks.first().ok_or("missing")?);
                assert!(manifest.recover(duplicate).is_err());
                let mut reordered = chunks.clone();
                reordered.swap(0, 1);
                assert!(manifest.recover(reordered).is_err());
                let mut changed = payload;
                let byte = changed.last_mut().ok_or("empty")?;
                *byte ^= 1;
                assert!(
                    manifest.recover(changed.chunks(BLOCK_BYTES)).is_err()
                );
                Ok(())
            },
        )?
        .ok_or("missing")??;
    Ok(())
}

#[test]
fn model_changes_require_a_new_authorized_revision() -> Test {
    use li_core::partition::{Prior, Profile, Selection};
    use li_runtime::identity::resolve_profiled;
    let denied = Cell::new(None);
    let scope = pin(Kind::Scope, "scope")?;
    let mut journal = ProposalJournal::open(
        MemoryKvBackend::new(),
        scope.clone(),
        Gatekeeper(&denied),
    )?;
    let mep = Selection {
        profile: Profile::default(),
        prior: Prior::MicroEp {
            lambda_ppm: 1_000_000,
            discount_ppm: 0,
        },
    };
    let esc = Selection {
        prior: Prior::Esc {
            success_ppm: 500_000,
        },
        ..mep
    };
    let op = pin(Kind::Operation, "run")?;
    let first = resolve_profiled(
        &mut journal,
        request(2)?,
        mep,
        || Ok(batch(0.1, 1.)),
        |_| Err(li_factors::admission::AdmissionError::Unsupported),
        || true,
    )?;
    let calls = Cell::new(0);
    for changed in [
        esc,
        Selection {
            profile: Profile::LongitudinalIdentity,
            ..mep
        },
    ] {
        assert!(
            resolve_profiled(
                &mut journal,
                request(2)?,
                changed,
                || {
                    calls.set(1);
                    Ok(batch(0.1, 1.))
                },
                |_| Err(li_factors::admission::AdmissionError::Unsupported),
                || true
            )
            .is_err()
        );
    }
    assert_eq!(calls.get(), 0);
    let mut next = request(2)?;
    next.previous = Some(op.clone());
    next.operation = pin(Kind::Operation, "second")?;
    let second = resolve_profiled(
        &mut journal,
        next,
        esc,
        || Ok(batch(0.1, 1.)),
        |_| Err(li_factors::admission::AdmissionError::Unsupported),
        || true,
    )?;
    let journal = ProposalJournal::open(
        journal.into_backend(),
        scope,
        Gatekeeper(&denied),
    )?;
    for (version, model, expected) in
        [(first.version, mep, 1. / 3.), (second.version, esc, 0.5)]
    {
        let proposal = journal
            .as_of(&pin(Kind::Identity, "q")?, 2, version)?
            .ok_or("missing")?;
        assert_eq!(
            proposal.partition_model()?.ok_or("missing pin")?.selection,
            model
        );
        assert!(
            (proposal.marginals.first().ok_or("pair")?.2 - expected).abs() <
                1e-12
        );
        assert_eq!(proposal.decision, Decision::Hypothesis);
    }
    Ok(())
}
