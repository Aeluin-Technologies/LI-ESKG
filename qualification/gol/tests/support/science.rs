//! Exercise the real nominal shape, flow and scientific transfer checks.

use std::collections::BTreeSet;
use std::fmt::Write;
use std::num::NonZeroU32;

use galadril_ontology::authorization::{Clearance, Computation, Flow};
use galadril_ontology::connection::{Connection, Stage};
use galadril_ontology::instance::InstanceBody;
use galadril_ontology::knowledge::{
    Dependency, Gate, Identity, ListPosition, ListView, Partition,
    ScientificContract, ScientificInput, ScientificRead, ScientificRoot,
};
use galadril_ontology::shapes::Schema;
use galadril_ontology::{
    Classification, ModuleVersion, Ontology, TypeRef, Version,
};
use li_core::CommitVersion;
use li_storage::ledger::proposals::{Exchange, PROFILE};
use li_storage::postcard_adapter::serialize;

use super::{Owner, Test};

fn producer() -> Test<ScientificContract> {
    let owner =
        ModuleVersion::new("gol.science".parse()?, Version::new(1, 0, 0));
    let body: InstanceBody =
        serde_json::from_str(include_str!("../../contract.json"))?;
    Ok(ScientificContract::decode(
        &owner.reference("ResultContract".parse()?),
        &body,
    )?)
}

pub(crate) fn contract(kind: &str) -> Test<ScientificContract> {
    let owner =
        ModuleVersion::new("gol.science".parse()?, Version::new(1, 0, 0));
    let mut body: InstanceBody =
        serde_json::from_str(include_str!("../../contract.json"))?;
    body.fields.insert("kind".into(), kind.into());
    body.fields.insert("contractName".into(), "Consumer".into());
    Ok(ScientificContract::decode(
        &owner.reference("ResultContract".parse()?),
        &body,
    )?)
}

fn envelope(exchange: &[u8]) -> Test<Vec<u8>> {
    if exchange.len() > 32_600 {
        return Err("exchange limit".into());
    }
    let mut encoded = String::new();
    for byte in exchange {
        write!(encoded, "{byte:02x}")?;
    }
    let body = serde_json::json!({"fields":{
        "digest":blake3::hash(exchange).to_hex().to_string(),
        "exchange":encoded
    },"type":"ProposalEnvelope"});
    Ok(serde_json::to_vec(&body)?)
}

pub(crate) fn consume(
    exchange: &Exchange<'_>,
    owner: &Owner,
    target: &ScientificContract,
    sink: Classification,
    denied: Option<Stage>,
) -> Test<Vec<u8>> {
    // The test owner independently pins exactly one journal cut.
    let approved = Exchange {
        profile: PROFILE,
        revision: CommitVersion::new(1),
        proposal: &owner.approved,
    };
    let expected = serialize(&approved)?;
    let candidate = serialize(exchange)?;
    if expected != candidate || !owner.consumer_read(false)? {
        return Err("unavailable".into());
    }
    let bytes = envelope(&expected)?;
    let source = producer()?;
    let schema = Schema::compile(include_str!("../../identity.golt"))?;
    let module = Ontology::new(schema.module().clone());
    let list = TypeRef::List {
        element: Box::new(TypeRef::Named(
            schema.module().reference("ProposalEnvelope".parse()?),
        )),
        max_length: NonZeroU32::MIN,
    };
    let view =
        ListView::check(&schema, &module, &list, &list, ListPosition::Read)?;
    let read = ScientificRead::check(&source, target, &view)?;
    let mut context = Computation::from_inputs(
        Clearance::new(Classification::Restricted),
        Flow::new(Classification::Public),
    )?;
    let aliases = BTreeSet::new();
    let values = [bytes.as_slice()];
    if view.requirements().obligations != ["li.read".parse()?].into() {
        return Err("unexpected obligation".into());
    }
    let payload =
        view.observe(&mut context, &aliases, view.requirements(), &values)?;
    let partition = Partition::new(
        *blake3::hash(b"tenantA").as_bytes(),
        *blake3::hash(&expected).as_bytes(),
    )?;
    let flow = Flow::new(Classification::Restricted);
    let digest = *blake3::hash(&bytes).as_bytes();
    let control = Dependency::new(partition, [1; 32], flow.clone())?;
    let seal = Dependency::new(partition, digest, flow.clone())?;
    let prior = Dependency::new(partition, [2; 32], flow)?;
    let destination = Flow::new(sink);
    let gate = Gate {
        control: &control,
        sink: &destination,
        route: &Connection {
            purpose: "audit".parse()?,
            destination: "reader".parse()?,
        },
    };
    let run = Identity::new(
        "li.port".parse()?,
        source.key().clone(),
        owner.approved.operation.key(),
    )?;
    // The single view resource conservatively bundles all source rights,
    // while each occurrence remains distinct in the authenticated roster.
    let roster = owner
        .approved
        .observations
        .iter()
        .chain(&owner.approved.basis.evidence)
        .chain(&owner.approved.basis.dependencies);
    let mut roots = Vec::new();
    for (index, _) in roster.enumerate() {
        let ordinal = u32::try_from(index)?.to_be_bytes();
        let occurrence = *blake3::Hasher::new()
            .update(&digest)
            .update(&ordinal)
            .finalize()
            .as_bytes();
        roots.push(ScientificRoot {
            occurrence,
            dependency: &prior,
        });
    }
    let input = ScientificInput {
        producer: &source,
        payload: &payload,
        run: &run,
        seal: &seal,
        expected_roots: 4,
        roots: &roots,
    };
    let submitted = ScientificInput {
        expected_roots: u32::try_from(roots.len())?,
        ..input
    };
    let required = BTreeSet::from([[1; 32], [2; 32], digest]);
    let checked = read.observe(
        &gate,
        &mut context,
        &input,
        &submitted,
        |stage, obligations| {
            if obligations != &required ||
                !owner.consumer_read(Some(stage) == denied).ok()?
            {
                return None;
            }
            Some(partition)
        },
    )?;
    if checked.value().input().payload.values() != values ||
        checked.obligations() != &required
    {
        return Err("incomplete exchange".into());
    }
    Ok(candidate)
}
