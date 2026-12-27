//! Typed private receipts have no materialization or publication capability.
use li_core::partition::{Prior, Profile, Selection};
use li_core::population::Budget;
use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref,
};
use li_inference::population::general::truth::Anchor;
use li_inference::population::general::{Method, Run};
use li_runtime::research::{Authority, Book, Error, Input, Plan, Receipt};
use li_storage::ledger::research::{Digest, Header};

type Test<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn pin(kind: Kind, key: &str) -> Test<Ref> {
    Ok(Ref::new(
        "tenant",
        Issuer::new("owner", "install", "space", "collection")?,
        kind,
        key,
        "r1",
    )?)
}

fn plan() -> Test<Plan> {
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "commit")?,
        namespace: "private",
        ontology: "identity",
        version: "2",
        symbol_kind: "type",
        symbol_key: "Study",
        generation: "7",
        deployment: "staging",
        profile: "verified",
        archive: [1; 32],
        compiled: [2; 32],
        required: 1,
        evidence: pin(Kind::Payload, "checks")?,
    })?;
    let generation = Generation::new(
        pin(Kind::Scope, "research")?,
        pin(Kind::Generation, "g")?,
    )?
    .with_definition(definition, "verified", 1)?;
    let header = Header {
        generation,
        question: pin(Kind::Identity, "q")?,
        operation: pin(Kind::Operation, "a")?,
        previous: None,
        valid_from: 10,
        valid_until: 100,
        authority: pin(Kind::Payload, "actor-purpose-grants")?,
        training: pin(Kind::Root, "audit")?,
        design: pin(Kind::Model, "fit")?,
        observations: vec![
            pin(Kind::Observation, "r1")?,
            pin(Kind::Observation, "r2")?,
        ],
    };
    Ok(Plan {
        header,
        selection: Selection {
            profile: Profile::StandardEntityResolution,
            prior: Prior::MicroEp {
                lambda_ppm: 1_000_000,
                discount_ppm: 0,
            },
        },
        budget: Budget {
            chains: 4,
            burn: 512,
            draws: 1024,
            work: 100_000_000_000,
            bytes: 536870912,
            seed: 42,
        },
        method: Method::Exact,
        queries: vec![(0, 1)],
        guides: vec![],
    })
}

const DATA: &str = r#"{"classes":[0,1],"states":[{"versions":[{"since":0,"fields":[{"Category":0}]}]},{"versions":[{"since":0,"fields":[{"Category":1}]}]}],
"scenarios":[{"weight":1.0,"prior":[0.8,0.2],"channel_scenario":{"sources":[{"bad":0.1,"stale":0.05,"error":[0.04],"absence":[0.1]}],"documents":[0.0]}}],
"observations":{"schema":[{"kind":{"Category":{"mass":[0.8,0.2]}},"mask":{"Mcar":{"absent":0.05}}}],
"rows":[{"source":0,"document":0,"time":1,"fields":[{"Category":0}]},{"source":0,"document":0,"time":2,"fields":[{"Category":1}]}]}}"#;

#[derive(Default)]
struct Host {
    anchor: bool,
    expire_anchor: bool,
    snapshot: Option<String>,
    history: Vec<Receipt>,
    deny: bool,
    swap: bool,
    changed: bool,
    uncertain: bool,
    extracted: usize,
    raw: bool,
    unapproved: bool,
    revoke_at_commit: bool,
}
impl Authority for Host {
    fn allow(&self, _: &Header) -> bool {
        !self.deny
    }

    fn allow_anchor(&self, receipt: &Receipt, a: Anchor) -> bool {
        self.anchor &&
            receipt.known_at().is_some() &&
            (a.row, a.field, a.earlier) == (1, 0, 0)
    }

    fn current(&self, _: &Header) -> Result<Option<Digest>, Error> {
        Ok(self.history.last().map(Receipt::seal))
    }

    fn extract(&mut self, plan: &Plan) -> Result<Input, Error> {
        self.extracted += 1;
        if self.expire_anchor {
            self.anchor = false;
        }
        let mut order = plan.header.observations.clone();
        if self.swap {
            order.reverse();
        }
        let projection = if let Some(snapshot) = &self.snapshot {
            snapshot.clone()
        } else if self.raw {
            r#"{"classes":[0],"scenarios":[{"log_mass":[[0],[0]],"prior":[1],"weight":1}]}"#.into()
        } else if self.changed {
            DATA.replace("0.04", "0.05")
        } else {
            DATA.into()
        };
        Ok(Input { order, projection })
    }

    fn approved(&self, _: &Plan, _: &Digest) -> bool {
        !self.deny && !self.unapproved
    }

    fn commit(
        &mut self,
        expected: Option<Digest>,
        receipt: &Receipt,
        _: &Plan,
        _: &Input,
        _: &Run,
    ) -> Result<(), Error> {
        if self.history.last().map(Receipt::seal) != expected {
            return Err(Error::Conflict);
        }
        self.history.push(receipt.clone());
        self.deny = self.revoke_at_commit;
        if self.uncertain {
            return Err(Error::Uncertain);
        }
        Ok(())
    }
}
#[test]
fn retry_and_bitemporal_history_are_fenced() -> Test {
    let mut lease = Host::default();
    let mut book = Book::default();
    let mut p = plan()?;
    let a = book.solve(&mut lease, &p, || true)?;
    assert_eq!(a, book.solve(&mut lease, &p, || true)?);
    assert_eq!(lease.history.len(), 1);
    let first = lease.history.first().ok_or("missing")?.clone();
    lease.changed = true;
    assert!(matches!(
        book.solve(&mut lease, &p, || true),
        Err(Error::Conflict)
    ));
    p.header.previous = Some(p.header.operation.clone());
    p.header.operation = pin(Kind::Operation, "b")?;
    p.header.valid_from = 50;
    let b = book.solve(&mut lease, &p, || true)?;
    assert_ne!(a.report.probabilities, b.report.probabilities);
    let book = Book::reopen(&lease, lease.history.clone())?;
    for (t, k, v) in [
        (9, 2, None),
        (10, 2, Some(1)),
        (50, 1, Some(1)),
        (50, 2, Some(2)),
        (100, 2, None),
    ] {
        assert_eq!(book.as_of(&lease, t, k)?.map(Receipt::ordinal), v);
    }
    assert!(book.as_of(&lease, 35, 3).is_err());
    assert!(Book::reopen(&lease, vec![first]).is_err());
    let mut reverse = lease.history.clone();
    reverse.reverse();
    assert!(Book::reopen(&lease, reverse).is_err());
    lease.deny = true;
    assert!(book.as_of(&lease, 50, 2).is_err());
    assert!(Book::reopen(&lease, lease.history.clone()).is_err());
    Ok(())
}
#[test]
fn origin_cancellation_scope_and_uncertain_writes_fail_closed() -> Test {
    let mut host = Host {
        deny: true,
        ..Host::default()
    };
    let mut book = Book::default();
    let p = plan()?;
    assert!(book.solve(&mut host, &p, || true).is_err());
    host.deny = false;
    let mut wrong = p.clone();
    wrong.header.design = Ref::new(
        "foreign",
        p.header.question.issuer().clone(),
        Kind::Model,
        "fit",
        "r1",
    )?;
    assert!(book.solve(&mut host, &wrong, || true).is_err());
    assert_eq!(host.extracted, 0);
    host.swap = true;
    assert!(book.solve(&mut host, &p, || true).is_err());
    host.swap = false;
    assert!(book.solve(&mut host, &p, || false).is_err());
    assert!(host.history.is_empty());
    host.uncertain = true;
    assert!(matches!(
        book.solve(&mut host, &p, || true),
        Err(Error::Uncertain)
    ));
    host.uncertain = false;
    assert!(book.solve(&mut host, &p, || true).is_err());
    let mut recovered = Book::reopen(&host, host.history.clone())?;
    recovered.solve(&mut host, &p, || true)?;
    assert_eq!(host.history.len(), 1);
    Ok(())
}

#[test]
fn raw_projection_denied_fit_revocation_and_changed_plan_cannot_replay() -> Test
{
    let mut host = Host {
        raw: true,
        ..Host::default()
    };
    let mut book = Book::default();
    let mut p = plan()?;
    assert!(matches!(
        book.solve(&mut host, &p, || true),
        Err(Error::Invalid)
    ));
    host.raw = false;
    host.unapproved = true;
    assert!(matches!(
        book.solve(&mut host, &p, || true),
        Err(Error::Denied)
    ));
    assert!(host.history.is_empty());
    host.unapproved = false;
    host.revoke_at_commit = true;
    assert!(matches!(
        book.solve(&mut host, &p, || true),
        Err(Error::Denied)
    ));
    assert!(book.as_of(&host, 10, 1).is_err());
    assert!(Book::reopen(&host, host.history.clone()).is_err());
    host.deny = false;
    let mut recovered = Book::reopen(&host, host.history.clone())?;
    p.budget.seed += 1;
    assert!(matches!(
        recovered.solve(&mut host, &p, || true),
        Err(Error::Conflict)
    ));
    p.budget.seed -= 1;
    p.guides.push((0, 1));
    assert!(matches!(
        recovered.solve(&mut host, &p, || true),
        Err(Error::Conflict)
    ));
    assert_eq!(host.history.len(), 1);
    Ok(())
}
const SETS: &str = r#"{"version":"set_trajectory_v1","known_at":30,"domains":[2],"classes":[0,1,0],"states":[{"versions":[{"since":0,"values":[[0]]}]},{"versions":[{"since":0,"values":[[1]]}]},{"versions":[{"since":0,"values":[[0,1]]}]}],"scenarios":[{"weight":1,"prior":[0.4,0.4,0.2],"features":[],"sources":[[{"since":0,"shock":0,"clean":[{"sensitivity":0.92,"specificity":0.94,"omission":0.04,"introduction":0.02,"missing":{"kind":"mcar","rate":0.1}}],"degraded":[{"sensitivity":0.92,"specificity":0.94,"omission":0.04,"introduction":0.02,"missing":{"kind":"mcar","rate":0.1}}]}]]}],"rows":[{"source":0,"valid_at":10,"observed_at":20,"recorded_at":25,"context":false,"reports":[[0]]},{"source":0,"valid_at":11,"observed_at":21,"recorded_at":26,"context":false,"reports":[[1]]}]}"#;

#[test]
fn retrospective_corrections_keep_the_original_snapshot() -> Test {
    let mut lease = Host {
        snapshot: Some(SETS.to_owned()),
        ..Host::default()
    };
    let first = plan()?;
    let mut book = Book::default();
    let a = book.solve_sets(&mut lease, &first, || true)?;
    let anchor = Anchor {
        row: 1,
        field: 0,
        earlier: 0,
    };
    let reads = lease.extracted;
    assert!(matches!(
        book.assess_sets(&mut lease, &first, anchor, || true),
        Err(Error::Denied)
    ));
    lease.anchor = true;
    assert!(matches!(
        book.assess_sets(
            &mut lease,
            &first,
            Anchor { row: 0, ..anchor },
            || true
        ),
        Err(Error::Denied)
    ));
    assert_eq!(lease.extracted, reads);
    let initial = book.assess_sets(&mut lease, &first, anchor, || true)?;
    assert_eq!(lease.history.len(), 1);
    let mut correction = first.clone();
    correction.header.operation = pin(Kind::Operation, "fix")?;
    correction.header.previous = Some(first.header.operation.clone());
    correction.header.valid_from = 11;
    let revised = SETS;
    let payload = revised
        .replace("\"reports\":[[1]]", "\"reports\":[[0]]")
        .replace("\"recorded_at\":26", "\"recorded_at\":39")
        .replace("\"known_at\":30", "\"known_at\":40");
    lease.snapshot = Some(payload.clone());
    assert!(matches!(
        book.solve_sets(&mut lease, &correction, || true),
        Err(Error::Conflict)
    ));
    let old = pin(Kind::Observation, "r2")?;
    let changed = Ref::new(
        old.tenant(),
        old.issuer().clone(),
        Kind::Observation,
        "r2",
        "r2",
    )?;
    *correction.header.observations.last_mut().ok_or("missing")? = changed;
    for cut in [29, 30] {
        lease.snapshot = Some(
            SETS.replace("\"known_at\":30", &format!("\"known_at\":{cut}")),
        );
        assert!(book.solve_sets(&mut lease, &correction, || true).is_err());
    }
    lease.snapshot = Some(payload);
    assert!(matches!(
        book.assess_sets(&mut lease, &correction, anchor, || true),
        Err(Error::Conflict)
    ));
    let b = book.solve_sets(&mut lease, &correction, || true)?;
    let revised =
        book.assess_sets(&mut lease, &correction, anchor, || true)?;
    assert_ne!(initial.membership, revised.membership);
    assert!(matches!(
        book.assess_sets(&mut lease, &first, anchor, || true),
        Err(Error::Conflict)
    ));
    assert_ne!(a.report.probabilities, b.report.probabilities);
    let mut book = Book::reopen(&lease, lease.history.clone())?;
    for (event, cut, expected) in [
        (10, 29, None),
        (10, 40, Some(30)),
        (11, 39, Some(30)),
        (11, 40, Some(40)),
        (100, 40, None),
    ] {
        assert_eq!(
            book.snapshot_at(&lease, event, cut)?
                .and_then(Receipt::known_at),
            expected
        );
    }
    lease.snapshot = Some(SETS.into());
    assert_eq!(book.solve_sets(&mut lease, &first, || true)?, a);
    let replay = book.assess_sets(&mut lease, &first, anchor, || true)?;
    assert_eq!(replay.log_states, initial.log_states);
    let mut divergent = first.clone();
    divergent.budget.seed += 1;
    assert!(matches!(
        book.assess_sets(&mut lease, &divergent, anchor, || true),
        Err(Error::Conflict)
    ));
    lease.expire_anchor = true;
    assert!(matches!(
        book.assess_sets(&mut lease, &first, anchor, || true),
        Err(Error::Denied)
    ));
    assert!(!lease.anchor);
    assert_eq!(lease.history.len(), 2);
    let mut resurrect = first.clone();
    resurrect.header.operation = pin(Kind::Operation, "resurrect")?;
    resurrect.header.previous = Some(correction.header.operation.clone());
    lease.snapshot = Some(
        SETS.replace("\"known_at\":30", "\"known_at\":50")
            .replace("\"recorded_at\":26", "\"recorded_at\":49"),
    );
    assert!(matches!(
        book.solve_sets(&mut lease, &resurrect, || true),
        Err(Error::Conflict)
    ));
    lease.snapshot = None;
    let mut mixed = correction.clone();
    mixed.header.previous = Some(correction.header.operation.clone());
    mixed.header.operation = pin(Kind::Operation, "legacy")?;
    assert!(book.solve(&mut lease, &mixed, || true).is_err());
    lease.deny = true;
    assert!(book.snapshot_at(&lease, 11, 40).is_err());
    Ok(())
}

#[test]
fn sets_reject_unverified_custody_and_legacy_lineage() -> Test {
    let mut host = Host::default();
    let mut book = Book::default();
    let mut p = plan()?;
    book.solve(&mut host, &p, || true)?;
    p.header.previous = Some(p.header.operation.clone());
    p.header.operation = pin(Kind::Operation, "sets")?;
    host.snapshot = Some(SETS.into());
    assert!(book.solve_sets(&mut host, &p, || true).is_err());
    assert!(book.snapshot_at(&host, 10, 31).is_err());
    let mut book = Book::default();
    let mut fresh = Host {
        snapshot: Some(SETS.into()),
        unapproved: true,
        ..Host::default()
    };
    assert!(matches!(
        book.solve_sets(&mut fresh, &plan()?, || true),
        Err(Error::Denied)
    ));
    fresh.unapproved = false;
    assert!(book.solve_sets(&mut fresh, &plan()?, || false).is_err());
    fresh.snapshot =
        Some(SETS.replace("\"recorded_at\":26", "\"recorded_at\":31"));
    assert!(book.solve_sets(&mut fresh, &plan()?, || true).is_err());
    assert!(fresh.history.is_empty());
    Ok(())
}

#[test]
fn reseating_must_be_authorized_and_replayed_by_method() -> Test {
    let mut lease = Host {
        snapshot: Some(SETS.to_owned()),
        ..Host::default()
    };
    let mut first = plan()?;
    first.method = Method::TrajectoryReseat;
    let mut book = Book::default();
    let run = book.solve_sets(&mut lease, &first, || true)?;
    let anchor = Anchor {
        row: 1,
        field: 0,
        earlier: 0,
    };
    assert!(matches!(
        book.assess_sets(&mut lease, &first, anchor, || true),
        Err(Error::Denied)
    ));
    lease.anchor = true;
    let state = book.assess_sets(&mut lease, &first, anchor, || true)?;
    assert_eq!(state.log_states.len(), 3);
    let mut reopened = Book::reopen(&lease, lease.history.clone())?;
    assert_eq!(run, reopened.solve_sets(&mut lease, &first, || true)?);
    assert_eq!(
        state.log_states,
        reopened
            .assess_sets(&mut lease, &first, anchor, || true)?
            .log_states
    );
    first.method = Method::Exact;
    assert!(matches!(
        reopened.solve_sets(&mut lease, &first, || true),
        Err(Error::Conflict)
    ));
    assert_eq!(lease.history.len(), 1);
    Ok(())
}
