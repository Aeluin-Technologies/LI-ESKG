//! An LI exchange is admissible only as an authenticated identity hypothesis.

mod support;

use std::cell::Cell;

use galadril_ontology::Classification;
use galadril_ontology::connection::Stage;
use galadril_ontology::knowledge::ResultKind;
use li_core::scoped::Kind;
use li_storage::MemoryKvBackend;
use li_storage::ledger::proposals::{Error, ProposalJournal, Right};
use support::{Owner, Test, consume, contract, fixture, reference};

#[test]
fn cedar_denies_each_right_before_effect_and_after_revocation() -> Test {
    let p = fixture()?;
    let owner = Owner::new(&p)?;
    let scope = p.generation.scope().clone();
    assert!(matches!(
        ProposalJournal::open(
            MemoryKvBackend::new(),
            reference("other", Kind::Scope, "view")?,
            &owner
        ),
        Err(Error::Denied)
    ));
    let mut log =
        ProposalJournal::open(MemoryKvBackend::new(), scope, &owner)?;
    let called = Cell::new(false);
    for right in [Right::Read, Right::Contribute, Right::Influence] {
        owner.revoke(Some(right))?;
        assert_eq!(
            log.with_projection(&p.generation, &p.observations, || called
                .set(true)),
            Err(Error::Denied)
        );
        assert_eq!(log.commit(p.clone()), Err(Error::Denied));
    }
    owner.revoke(Some(Right::Materialize))?;
    log.with_projection(&p.generation, &p.observations, || ())?;
    let version = log.commit(p.clone())?.version;
    for right in [
        Right::Read,
        Right::Contribute,
        Right::Influence,
        Right::Materialize,
    ] {
        owner.revoke(Some(right))?;
        assert_eq!(
            log.deliver(&p.operation, |_| {
                called.set(true);
                true
            }),
            Err(Error::Denied)
        );
    }
    owner.revoke(Some(Right::Read))?;
    assert_eq!(
        log.export(&p.question, 1, version, |_| called.set(true)),
        Err(Error::Denied)
    );
    assert!(!called.get());
    owner.revoke(None)?;
    log.deliver(&p.operation, |_| true)?;
    assert!(log.pending()?.is_empty());
    let mut wrong = p.clone();
    wrong.basis.calibration_limits = "unsupported deployment".into();
    assert_eq!(log.commit(wrong), Err(Error::Denied));
    Ok(())
}

#[test]
fn scientific_read_preserves_exchange_and_refuses_promotion_or_write_down()
-> Test {
    let p = fixture()?;
    let owner = Owner::new(&p)?;
    let mut log = ProposalJournal::open(
        MemoryKvBackend::new(),
        p.generation.scope().clone(),
        &owner,
    )?;
    let version = log.commit(p.clone())?.version;
    let producer = contract("IdentityHypothesis")?;
    assert_eq!(producer.kind(), ResultKind::IdentityHypothesis);
    log.export(&p.question, 1, version, |view| -> Test {
        let ok = consume(
            &view,
            &owner,
            &producer,
            Classification::Restricted,
            None,
        )?;
        assert_eq!(ok, li_storage::postcard_adapter::serialize(&view)?);
        for kind in [
            "Assertion",
            "Probability",
            "Decision",
            "Deduction",
            "Association",
        ] {
            assert!(
                consume(
                    &view,
                    &owner,
                    &contract(kind)?,
                    Classification::Restricted,
                    None
                )
                .is_err()
            );
        }
        assert!(
            consume(&view, &owner, &producer, Classification::Public, None)
                .is_err()
        );
        for stage in [Stage::Read, Stage::Release] {
            assert!(
                consume(
                    &view,
                    &owner,
                    &producer,
                    Classification::Restricted,
                    Some(stage)
                )
                .is_err()
            );
        }
        Ok(())
    })?
    .ok_or("missing exchange")??;
    Ok(())
}

#[test]
fn archive_read_requires_the_complete_preapproved_sequence() -> Test {
    use li_storage::ledger::proposals::blocks::{BLOCK_BYTES, Manifest};
    use support::consume_blocks;
    let owner = Owner::broad()?;
    let p = owner.proposal();
    let mut log = ProposalJournal::open(
        MemoryKvBackend::new(),
        p.generation.scope().clone(),
        &owner,
    )?;
    let version = log.commit(p.clone())?.version;
    log.export(&p.question, 1, version, |view| -> Test {
        let bytes = li_storage::postcard_adapter::serialize(&view)?;
        assert!(bytes.len() > 32_600);
        let kind = contract("IdentityHypothesis")?;
        assert!(
            consume(&view, &owner, &kind, Classification::Restricted, None)
                .is_err()
        );
        let approved = Manifest::seal(&bytes)?;
        let parts = || bytes.chunks(BLOCK_BYTES);
        assert_eq!(consume_blocks(&owner, &approved, parts(), None)?, bytes);
        let denied = Cell::new(false);
        let unread = parts().inspect(|_| denied.set(true));
        assert!(
            consume_blocks(&owner, &approved, unread, Some(Stage::Read))
                .is_err()
        );
        assert!(!denied.get());
        assert!(
            consume_blocks(&owner, &approved, parts(), Some(Stage::Release))
                .is_err()
        );
        assert!(
            consume_blocks(&owner, &approved, parts().skip(1), None).is_err()
        );
        assert!(
            consume_blocks(&owner, &approved, parts().rev(), None).is_err()
        );
        let mut substituted = p.clone();
        *substituted
            .basis
            .evidence
            .last_mut()
            .ok_or("missing root")? =
            reference("tenantA", Kind::Root, "independent-source-700")?;
        let altered = li_storage::postcard_adapter::serialize(
            &li_storage::ledger::proposals::Exchange {
                proposal: &substituted,
                ..view
            },
        )?;
        assert_eq!(altered.len(), bytes.len());
        assert!(
            consume_blocks(
                &owner,
                &Manifest::seal(&altered)?,
                altered.chunks(BLOCK_BYTES),
                None
            )
            .is_err()
        );
        Ok(())
    })?
    .ok_or("missing exchange")??;
    Ok(())
}

#[test]
fn registered_prior_is_scoped_and_transferred_with_the_seal() -> Test {
    use li_core::partition::{ModelPin, Prior, Profile, Selection};
    let mut p = fixture()?;
    let selection = Selection {
        profile: Profile::default(),
        prior: Prior::MicroEp {
            lambda_ppm: 500_000,
            discount_ppm: 0,
        },
    };
    let pin = ModelPin::new(selection, p.observations.len())?;
    p.bind_partition_model(pin)?;
    let owner = Owner::micro()?;
    let mut journal = ProposalJournal::open(
        MemoryKvBackend::new(),
        p.generation.scope().clone(),
        &owner,
    )?;
    let version = journal.commit(p.clone())?.version;
    let producer = contract("IdentityHypothesis")?;
    journal
        .export(&p.question, 1, version, |view| -> Test {
            assert_eq!(view.proposal.partition_model()?, Some(pin));
            let bytes = consume(
                &view,
                &owner,
                &producer,
                Classification::Restricted,
                None,
            )?;
            assert_eq!(bytes, li_storage::postcard_adapter::serialize(&view)?);
            Ok(())
        })?
        .ok_or("missing exchange")??;
    let old = p.basis.dependencies.pop().ok_or("model")?;
    assert!(p.partition_model().is_err());
    let forged = li_core::scoped::Ref::new(
        old.tenant(),
        old.issuer().clone(),
        Kind::Model,
        old.key(),
        &old.revision()
            .replace("non_projective_roster_update", "projective_append"),
    )?;
    p.basis.dependencies.push(forged);
    assert!(p.partition_model().is_err());
    assert_eq!(journal.commit(p), Err(Error::Denied));
    Ok(())
}

#[test]
fn population_requires_closed_authority_on_every_action() -> Test {
    use li_storage::ledger::population::Journal;
    use support::population::PopulationOwner;
    let owner = PopulationOwner::independent()?;
    let p = owner.reviewed.clone();
    let m = &p.manifest;
    let mut journal = Journal::open(
        MemoryKvBackend::new(),
        m.generation.scope().clone(),
        &owner,
    )?;
    let leaked = Cell::new(false);
    for right in [Right::Read, Right::Contribute, Right::Influence] {
        owner.gate.revoke(Some(right))?;
        assert_eq!(
            journal.with_projection(m, || leaked.set(true)),
            Err(Error::Denied)
        );
        assert_eq!(
            journal.with_evidence(m, &p.basis, || leaked.set(true)),
            Err(Error::Denied)
        );
        assert_eq!(journal.commit(p.clone()), Err(Error::Denied));
    }
    owner.gate.revoke(None)?;
    let mut edited = p.clone();
    edited.basis.providers[0].calibration_id += 1;
    assert_eq!(
        journal.with_evidence(m, &edited.basis, || leaked.set(true)),
        Err(Error::Denied)
    );
    let mut modified = m.clone();
    modified.observations[0] =
        reference("tenantA", Kind::Observation, "not-authorized")?;
    assert_eq!(
        journal.with_projection(&modified, || leaked.set(true)),
        Err(Error::Denied)
    );
    let version = journal.commit(p.clone())?.version;
    owner.gate.revoke(Some(Right::Influence))?;
    assert_eq!(
        journal.export(&m.question, 1, version, |_| leaked.set(true)),
        Err(Error::Denied)
    );
    assert!(!leaked.get());
    owner.gate.revoke(Some(Right::Read))?;
    assert!(matches!(
        Journal::open(
            journal.into_backend(),
            m.generation.scope().clone(),
            &owner
        ),
        Err(Error::Denied)
    ));
    Ok(())
}

#[test]
fn global_hypotheses_require_exact_bytes_and_live_scientific_release() -> Test
{
    use li_storage::ledger::population::Journal;
    use li_storage::ledger::population::handoff::{Archive, BLOCK_BYTES};
    use support::population::PopulationOwner;
    let owner = PopulationOwner::independent()?;
    let p = &owner.reviewed;
    let mut journal = Journal::open(
        MemoryKvBackend::new(),
        p.manifest.generation.scope().clone(),
        &owner,
    )?;
    let v = journal.commit(p.clone())?.version;
    journal
        .export(&p.manifest.question, 1, v, |view| -> Test {
            let sealed = Archive::seal(view)?;
            let bytes = li_storage::postcard_adapter::serialize(&view)?;
            assert!(bytes.len() > BLOCK_BYTES);
            let chunks = || bytes.chunks(BLOCK_BYTES);
            let r =
                support::consume_population(&owner, &sealed, chunks(), None)?;
            assert_eq!(r.proposal(), p);
            assert_eq!(r.revision(), v);
            let samples = r.draws().collect::<Vec<_>>();
            assert_eq!(samples.len(), 128);
            assert_eq!(samples.iter().map(|(_, mass)| mass).sum::<f64>(), 1.);
            assert!(samples.iter().all(|(z, _)| z.len() == 504));
            assert!(sealed.recover(chunks().skip(1)).is_err());
            assert!(sealed.recover(chunks().rev()).is_err());
            assert!(sealed.recover(chunks().chain(chunks().take(1))).is_err());
            let mut bad = bytes.clone();
            *bad.last_mut().ok_or("bytes")? ^= 1;
            assert!(
                support::consume_population(
                    &owner,
                    &sealed,
                    bad.chunks(BLOCK_BYTES),
                    None
                )
                .is_err()
            );
            for stage in [Stage::Read, Stage::Release] {
                assert!(
                    support::consume_population(
                        &owner,
                        &sealed,
                        chunks(),
                        Some(stage)
                    )
                    .is_err()
                );
            }
            let mut wrong = view;
            wrong.revision = li_core::CommitVersion::new(2);
            let other = Archive::seal(wrong)?;
            assert!(
                support::consume_population(&owner, &other, chunks(), None)
                    .is_err()
            );
            Ok(())
        })?
        .ok_or("missing transfer")??;
    Ok(())
}
