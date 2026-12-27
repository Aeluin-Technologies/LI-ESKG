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
use li_storage::ledger::proposals::blocks::Manifest;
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
    let delivery = Delivery {
        owner,
        sink,
        denied,
        bytes,
        original: &expected,
    };
    review(
        delivery,
        &source,
        target,
        schema,
        "ProposalEnvelope",
        || Ok(candidate),
    )
}

fn archive_contract(name: &str) -> Test<ScientificContract> {
    let module =
        ModuleVersion::new("gol.science".parse()?, Version::new(1, 0, 0));
    let mut body: InstanceBody =
        serde_json::from_str(include_str!("../../contract.json"))?;
    body.fields.insert("contractName".into(), name.into());
    body.fields
        .insert("payloadModule".into(), "li.archive".into());
    body.fields
        .insert("payloadName".into(), "ProposalBlocks".into());
    Ok(ScientificContract::decode(
        &module.reference("ResultContract".parse()?),
        &body,
    )?)
}

fn record(manifest: &Manifest) -> Test<Vec<u8>> {
    envelope_record(
        "li/identity-blocks/v1",
        manifest.bytes(),
        manifest.digest(),
        manifest.blocks(),
    )
}

fn envelope_record(
    profile: &str,
    length: usize,
    digest: blake3::Hash,
    blocks: &[blake3::Hash],
) -> Test<Vec<u8>> {
    let mut references = String::new();
    for digest in blocks {
        write!(references, "{}", digest.to_hex())?;
    }
    let mut body = serde_json::json!({"fields":{
        "profile":profile,
        "length":length.to_string(),
        "digest":digest.to_hex().to_string(),
        "references":references
    },"type":"ProposalBlocks"});
    // Cedar can enable serde_json's insertion-order feature transitively.
    // GOL authenticates canonical JSON independently of Cargo feature
    // unification.
    body.sort_all_objects();
    Ok(serde_json::to_vec(&body)?)
}

pub(crate) fn consume_blocks<'a>(
    owner: &Owner,
    offered: &Manifest,
    blocks: impl IntoIterator<Item = &'a [u8]>,
    denied: Option<Stage>,
) -> Test<Vec<u8>> {
    if !owner.consumer_read(false)? {
        return Err("unavailable".into());
    }
    let original = serialize(&Exchange {
        profile: PROFILE,
        revision: CommitVersion::new(1),
        proposal: &owner.approved,
    })?;
    let sealed = Manifest::seal(&original)?;
    let bytes = record(&sealed)?;
    if record(offered)? != bytes {
        return Err("unavailable".into());
    }
    let delivery = Delivery {
        owner,
        sink: Classification::Restricted,
        denied,
        bytes,
        original: &original,
    };
    review(
        delivery,
        &archive_contract("IdentityBlocks")?,
        &archive_contract("ReadIdentityBlocks")?,
        Schema::compile(include_str!("../../archive.golt"))?,
        "ProposalBlocks",
        || Ok(sealed.recover(blocks)?),
    )
}

struct Delivery<'a> {
    owner: &'a Owner,
    sink: Classification,
    denied: Option<Stage>,
    bytes: Vec<u8>,
    original: &'a [u8],
}

fn review(
    delivery: Delivery<'_>,
    source: &ScientificContract,
    target: &ScientificContract,
    schema: Schema,
    element: &str,
    recover: impl FnOnce() -> Test<Vec<u8>>,
) -> Test<Vec<u8>> {
    let Delivery {
        owner,
        sink,
        denied,
        bytes,
        original,
    } = delivery;
    let module = Ontology::new(schema.module().clone());
    let list = TypeRef::List {
        element: Box::new(TypeRef::Named(
            schema.module().reference(element.parse()?),
        )),
        max_length: NonZeroU32::MIN,
    };
    let view =
        ListView::check(&schema, &module, &list, &list, ListPosition::Read)?;
    let read = ScientificRead::check(source, target, &view)?;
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
        *blake3::hash(original).as_bytes(),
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
        producer: source,
        payload: &payload,
        run: &run,
        seal: &seal,
        expected_roots: owner.expected_roots,
        roots: &roots,
    };
    let submitted = ScientificInput {
        expected_roots: u32::try_from(roots.len())?,
        ..input
    };
    let required = BTreeSet::from([[1; 32], [2; 32], digest]);
    let mut take = Some(recover);
    let mut verified = None;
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
            if stage == Stage::Read {
                let received = take.take()?().ok()?;
                if received != original {
                    return None;
                }
                verified = Some(received);
            }
            Some(partition)
        },
    )?;
    if checked.value().input().payload.values() != values ||
        checked.obligations() != &required
    {
        return Err("incomplete exchange".into());
    }
    verified.ok_or_else(|| "incomplete exchange".into())
}

#[test]
fn largest_supported_manifest_fits_the_unchanged_nominal_budget() -> Test {
    let bytes = vec![31; (8 << 20) + 128];
    let sealed = Manifest::seal(&bytes)?;
    assert_eq!(sealed.blocks().len(), 513);
    let body = record(&sealed)?;
    let schema = Schema::compile(include_str!("../../archive.golt"))?;
    schema.validate("ProposalBlocks", &body)?;
    assert!(body.len() <= 65_536);
    Ok(())
}

/// Receiver reconstructs its approved cut separately from the offered archive.
pub(crate) fn consume_population<'a>(
    owner: &super::population::PopulationOwner,
    offered: &li_storage::ledger::population::handoff::Archive,
    blocks: impl IntoIterator<Item = &'a [u8]>,
    denied: Option<Stage>,
) -> Test<li_storage::ledger::population::handoff::Hypotheses> {
    use li_storage::ledger::population::handoff::{Archive, TRANSPORT};
    use li_storage::ledger::population::{Exchange, PROFILE};
    let expected = Exchange {
        profile: PROFILE,
        revision: CommitVersion::new(1),
        proposal: &owner.reviewed,
        digest: owner.reviewed.digest()?,
    };
    let sealed = Archive::seal(expected)?;
    if offered.descriptor() != sealed.descriptor() ||
        !owner.gate.consumer_read(false)?
    {
        return Err("unavailable".into());
    }
    let (length, digest, blocks_pin) = sealed.descriptor();
    let bytes = envelope_record(TRANSPORT, length, digest, blocks_pin)?;
    let original = serialize(&expected)?;
    let mut verified = None;
    let delivery = Delivery {
        owner: &owner.gate,
        sink: Classification::Restricted,
        denied,
        bytes,
        original: &original,
    };
    review(
        delivery,
        &archive_contract("PopulationBlocks")?,
        &archive_contract("ReadPopulationBlocks")?,
        Schema::compile(include_str!("../../archive.golt"))?,
        "ProposalBlocks",
        || {
            let value = sealed.recover(blocks)?;
            let recovered = serialize(&Exchange {
                profile: PROFILE,
                revision: value.revision(),
                proposal: value.proposal(),
                digest: value.proposal().digest()?,
            })?;
            verified = Some(value);
            Ok(recovered)
        },
    )?;
    verified.ok_or_else(|| "incomplete population".into())
}

#[test]
fn largest_population_archive_fits_unchanged_gol_shape() -> Test {
    let blocks = vec![blake3::hash(b"example"); 513];
    let bytes = envelope_record(
        li_storage::ledger::population::handoff::TRANSPORT,
        (32 << 20) + 128,
        blake3::hash(b"full"),
        &blocks,
    )?;
    Schema::compile(include_str!("../../archive.golt"))?
        .validate("ProposalBlocks", &bytes)?;
    assert!(bytes.len() <= 65_536);
    Ok(())
}
