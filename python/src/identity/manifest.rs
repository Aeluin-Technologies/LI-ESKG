//! Strict wire admission for the single-model Splink profile.

use std::collections::BTreeMap;

use li_core::partition::Selection;
use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref, ScopeError,
};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_factors::admission::{Declaration, Gate, Occurrence, Projection, Term};
use li_inference::partitions::{Problem, Search};
use li_runtime::identity::{Policy, Question, ROSTER_FACTOR, ROSTER_MODEL};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Definition {
    source: String,
    generation: String,
    deployment: String,
    archive: String,
    compiled: String,
    verification: String,
}

#[derive(Default, Deserialize)]
enum Pool {
    #[default]
    #[serde(rename = "pooled-llr/v1")]
    Shared,
    #[serde(rename = "roster-llr/v2")]
    Roster,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    #[serde(default, deserialize_with = "selection")]
    pub partition: Option<Selection>,
    #[serde(default)]
    pool: Pool,
    pub strategies: Vec<super::signals::Strategy>,
    tenant: String,
    issuer: (String, String, String, String),
    view: String,
    epoch: String,
    scope: String,
    definition: Definition,
    operation: String,
    question: String,
    previous: Option<String>,
    valid: (i64, i64),
    roster: Vec<(u64, u64, String)>,
    provider: u64,
    model_version: u64,
    calibration_id: u64,
    model: String,
    population: String,
    training: Option<String>,
    refutation: String,
    must_link: Vec<(usize, usize)>,
    cannot_link: Vec<(usize, usize)>,
    accepted: Option<Vec<usize>>,
    contest: bool,
    beam: Option<usize>,
    block_weight: f64,
}

// Omission denotes the historical wire. Explicit null is invalid.
fn selection<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> Result<Option<Selection>, D::Error> {
    Selection::deserialize(input).map(Some)
}

fn digest(input: &str) -> Result<[u8; 32], ScopeError> {
    let value = blake3::Hash::from_hex(input).map_err(|_| ScopeError)?;
    if value.as_bytes() == &[0; 32] {
        return Err(ScopeError);
    }
    Ok(*value.as_bytes())
}

impl Manifest {
    pub(super) fn admit(
        self,
        request: &str,
        strategies: &[super::signals::Strategy],
    ) -> Result<Question, ScopeError> {
        let (owner, installation, workspace, collection) = self.issuer;
        let issuer =
            Issuer::new(&owner, &installation, &workspace, &collection)?;
        let pin = |kind, key: &str, revision: &str| {
            Ref::new(&self.tenant, issuer.clone(), kind, key, revision)
        };
        let d = self.definition;
        let definition = DefinitionPin::new(DefinitionFields {
            source: pin(Kind::Definition, "li.identity", &d.source)?,
            namespace: &owner,
            ontology: "li.identity",
            version: "1.0.0",
            symbol_kind: "record",
            symbol_key: "ProposalEnvelope",
            generation: &d.generation,
            deployment: &d.deployment,
            profile: "gol-scientific-read-v1",
            archive: digest(&d.archive)?,
            compiled: digest(&d.compiled)?,
            required: 1,
            evidence: pin(Kind::Payload, "verification", &d.verification)?,
        })?;
        digest(&self.scope)?;
        digest(&self.model)?;
        let generation = Generation::new(
            pin(Kind::Scope, &self.view, &self.epoch)?,
            pin(Kind::Generation, "splink-5/full/v2", &self.scope)?,
        )?
        .with_definition(definition, "gol-scientific-read-v1", 1)?;
        if !(1..=256).contains(&self.roster.len()) ||
            self.roster
                .windows(2)
                .any(|w| matches!(w,[a,b] if a.0>=b.0))
        {
            return Err(ScopeError);
        }
        let mut parents = BTreeMap::new();
        let mut origins = BTreeMap::new();
        let mut observations = Vec::new();
        for (id, source, revision) in self.roster {
            digest(&revision)?;
            let key = format!("{source}/{id}");
            let observation = pin(Kind::Observation, &key, &revision)?;
            let root = pin(Kind::Root, &key, &revision)?;
            parents.insert(root.clone(), vec![]);
            parents.insert(observation.clone(), vec![root.clone()]);
            origins.insert(root.clone(), root);
            observations.push(Occurrence {
                observation,
                aliases: BTreeMap::new(),
                gate: Gate::Complete,
                birth: true,
                noise: false,
            });
        }
        let (factor_key, model_key) = match self.pool {
            Pool::Shared => ("pooled-llr/v1", "splink-5/jw88-postcode"),
            Pool::Roster => (ROSTER_FACTOR, ROSTER_MODEL),
        };
        let model = pin(Kind::Model, model_key, &self.model)?;
        let mut training = Vec::new();
        if let Some(revision) = self.training {
            digest(&revision)?;
            let root = pin(Kind::Root, "training", &revision)?;
            parents.insert(root.clone(), vec![]);
            origins.insert(root.clone(), root.clone());
            training.push(root);
        }
        parents.insert(model.clone(), training);
        let roots: Vec<_> = origins.keys().cloned().collect();
        parents.insert(generation.bundle().clone(), roots.clone());
        let provider = ProviderId(self.provider);
        let artifact = ProviderArtifact {
            provider,
            schema: SchemaId(2),
            model_version: self.model_version,
            calibration_id: self.calibration_id,
        };
        let declaration = Declaration {
            provider,
            axes: observations.iter().map(|o| o.observation.clone()).collect(),
            term: Term::Energy,
            model,
            roots,
        };
        let factor = pin(Kind::Factor, factor_key, request)?;
        let constraints = Problem {
            size: observations.len(),
            must_link: self.must_link,
            cannot_link: self.cannot_link,
            log_block_weight: self.block_weight,
            ..Problem::default()
        };
        let mut providers = BTreeMap::from([(provider, artifact)]);
        for strategy in strategies {
            let item = strategy.artifact();
            if providers.insert(item.provider, item).is_some() {
                return Err(ScopeError);
            }
        }
        let projection = Projection {
            generation,
            observations,
            relations: vec![],
            providers,
            origins,
            declarations: BTreeMap::from([(factor, declaration)]),
        };
        let policy = match (self.accepted, self.contest) {
            (Some(labels), false) => Policy::Reviewed(labels),
            (None, true) => Policy::Contest,
            (None, false) => Policy::Propose,
            _ => return Err(ScopeError),
        };
        let work = 4_000_000;
        let search = match self.beam {
            None => Search::Exact { work },
            Some(width) => Search::Beam {
                work,
                width,
                tolerance: 1e-6,
            },
        };
        Ok(Question {
            projection,
            parents,
            question: pin(Kind::Identity, &self.question, "1")?,
            operation: pin(Kind::Operation, &self.operation, "1")?,
            previous: self
                .previous
                .map(|key| pin(Kind::Operation, &key, "1"))
                .transpose()?,
            valid: self.valid,
            population: self.population,
            refutation: self.refutation,
            constraints,
            search,
            policy,
        })
    }
}
