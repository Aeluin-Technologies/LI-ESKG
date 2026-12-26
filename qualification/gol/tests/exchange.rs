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
