//! Complete view bound independently of the records submitted to LI.

use std::cell::RefCell;

use cedar_policy::{
    Authorizer, Context, Decision as CedarDecision, Entities, PolicySet,
    Request,
};
use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref,
};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_storage::ledger::proposals::{
    Access, Authority, Basis, Decision, PairScore, Partition, Proposal, Right,
    Status,
};

pub(crate) type Test<T = ()> = Result<T, Box<dyn std::error::Error>>;

pub(crate) fn reference(tenant: &str, kind: Kind, key: &str) -> Test<Ref> {
    Ok(Ref::new(
        tenant,
        Issuer::new("resolver", "node", "view", "study")?,
        kind,
        key,
        "1",
    )?)
}

pub(crate) fn fixture() -> Test<Proposal> {
    let pin = |kind, key| reference("tenantA", kind, key);
    let definition = DefinitionPin::new(DefinitionFields {
        source: pin(Kind::Definition, "identity")?,
        namespace: "li",
        ontology: "li.identity",
        version: "1.0.0",
        symbol_kind: "record",
        symbol_key: "ProposalEnvelope",
        generation: "1",
        deployment: "qualification",
        profile: "gol-scientific-read-v1",
        archive: *blake3::hash(include_bytes!("../../contract.json"))
            .as_bytes(),
        compiled: *blake3::hash(include_bytes!("../../identity.golt"))
            .as_bytes(),
        required: 1,
        evidence: pin(Kind::Payload, "shape-review")?,
    })?;
    let generation = Generation::new(
        pin(Kind::Scope, "view")?,
        pin(Kind::Generation, "snapshot")?,
    )?
    .with_definition(definition, "gol-scientific-read-v1", 1)?;
    Ok(Proposal {
        generation,
        operation: pin(Kind::Operation, "run")?,
        question: pin(Kind::Identity, "question")?,
        previous: None,
        valid_from: 0,
        valid_until: 100,
        observations: vec![
            pin(Kind::Observation, "a")?,
            pin(Kind::Observation, "b")?,
        ],
        candidates: vec![(0, 1)],
        partitions: vec![
            Partition {
                labels: vec![0, 0],
                probability: 0.75,
            },
            Partition {
                labels: vec![0, 1],
                probability: 0.25,
            },
        ],
        marginals: vec![(0, 1, 0.75)],
        omitted_mass_bound: 0.0,
        status: Status::Exact,
        decision: Decision::Accept(0),
        basis: Basis {
            assumptions: "finite exchange qualification".into(),
            population: "synthetic".into(),
            providers: vec![ProviderArtifact {
                provider: ProviderId(1),
                schema: SchemaId(1),
                model_version: 1,
                calibration_id: 1,
            }],
            scores: vec![PairScore {
                selectors: vec![ProviderId(1)],
                left: 0,
                right: 1,
                provider: ProviderId(1),
                rule: "synthetic".into(),
                prior: 0.5,
                probability: 0.75,
                log2_odds: 3.0_f64.log2(),
                log_potential: 3.0_f64.ln(),
            }],
            evidence: vec![pin(Kind::Root, "raw")?],
            dependencies: vec![pin(Kind::Model, "calibration")?],
            calibration_limits: "synthetic only".into(),
            refutation: "conflicting registration".into(),
            policy: "reviewed/v1".into(),
        },
    })
}

fn action(right: Right) -> &'static str {
    match right {
        Right::Read => r#"Action::"read""#,
        Right::Contribute => r#"Action::"contribute""#,
        Right::Influence => r#"Action::"influence""#,
        Right::Materialize => r#"Action::"materialize""#,
    }
}

fn policies(deny: Option<Right>) -> Test<PolicySet> {
    let mut text = include_str!("../../policy.cedar").to_owned();
    if let Some(right) = deny {
        text.push_str(&format!(
            "forbid(principal, action == {}, resource);",
            action(right)
        ));
    }
    Ok(text.parse()?)
}

pub(super) fn allows(set: &PolicySet, right: Right) -> Test<bool> {
    let request = Request::new(
        r#"User::"reviewer""#.parse()?,
        action(right).parse()?,
        r#"View::"tenantA-v1""#.parse()?,
        Context::empty(),
        None,
    )?;
    let result =
        Authorizer::new().is_authorized(&request, set, &Entities::empty());
    let clean = result.diagnostics().errors().next().is_none();
    Ok(clean && result.decision() == CedarDecision::Allow)
}

pub(crate) struct Owner {
    pub(super) approved: Proposal,
    pub(super) expected_roots: u32,
    pub(super) current: RefCell<PolicySet>,
}

impl Owner {
    pub(crate) fn new(approved: &Proposal) -> Test<Self> {
        if approved != &fixture()? {
            return Err("unregistered view".into());
        }
        Ok(Self {
            approved: approved.clone(),
            expected_roots: 4,
            current: RefCell::new(policies(None)?),
        })
    }

    /// Approve exactly the two-row microclustering fixture independently
    /// of the caller's proposed model and permissions.
    pub(crate) fn micro() -> Test<Self> {
        use li_core::partition::{ModelPin, Prior, Profile, Selection};
        let mut approved = fixture()?;
        let selection = Selection {
            profile: Profile::StandardEntityResolution,
            prior: Prior::MicroEp {
                lambda_ppm: 500_000,
                discount_ppm: 0,
            },
        };
        approved.bind_partition_model(ModelPin::new(selection, 2)?)?;
        Ok(Self {
            approved,
            expected_roots: 5,
            current: RefCell::new(policies(None)?),
        })
    }

    /// Independently provision the broad view, never from a presented cut.
    pub(crate) fn broad() -> Test<Self> {
        let mut approved = fixture()?;
        approved.basis.evidence = (0..700)
            .map(|i| {
                reference(
                    "tenantA",
                    Kind::Root,
                    &format!("independent-source-{i}"),
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            approved,
            expected_roots: 703,
            current: RefCell::new(policies(None)?),
        })
    }

    pub(crate) fn proposal(&self) -> Proposal {
        self.approved.clone()
    }

    pub(crate) fn revoke(&self, deny: Option<Right>) -> Test {
        *self.current.try_borrow_mut()? = policies(deny)?;
        Ok(())
    }

    pub(super) fn consumer_read(&self, denied: bool) -> Test<bool> {
        let local = self.current.try_borrow()?;
        let remote = policies(denied.then_some(Right::Read))?;
        Ok(allows(&local, Right::Read)? && allows(&remote, Right::Read)?)
    }
}

impl Authority for &Owner {
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let exact = match &access {
            Access::Recover(scope) | Access::History(scope) => {
                *scope == self.approved.generation.scope()
            },
            Access::Extract(g, rows) => {
                *g == &self.approved.generation &&
                    *rows == self.approved.observations.as_slice()
            },
            Access::Publish(p) => *p == &self.approved,
            Access::Transfer(view) => {
                view.proposal == &self.approved && view.revision.get() == 1
            },
            Access::Materialize(p, slices) => {
                *p == &self.approved &&
                    matches!(*slices,[only]
                if only.proposal==&self.approved && only.from==p.valid_from && only.until==p.valid_until)
            },
        };
        if !exact {
            return None;
        }
        let active = self.current.try_borrow().ok()?;
        for right in access.required() {
            if !allows(&active, *right).ok()? {
                return None;
            }
        }
        Some(action())
    }
}
