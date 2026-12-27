//! LI proposal v1 reference codec. Reconstruct through checked scoped
//! constructors. A decoded definition never conveys live approval.

use li_core::scoped::{
    DefinitionFields, DefinitionPin, Generation, Issuer, Kind, Ref, ScopeError,
};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const KINDS: [Kind; 11] = [
    Kind::Observation,
    Kind::Payload,
    Kind::Root,
    Kind::Scope,
    Kind::Generation,
    Kind::Definition,
    Kind::Operation,
    Kind::Model,
    Kind::Factor,
    Kind::Identity,
    Kind::Relation,
];

#[derive(Serialize, Deserialize)]
struct Pin<'a> {
    tenant: &'a str,
    issuer: (&'a str, &'a str, &'a str, &'a str),
    kind: usize,
    key: &'a str,
    revision: &'a str,
}

impl<'a> TryFrom<&'a Ref> for Pin<'a> {
    type Error = ScopeError;

    fn try_from(pin: &'a Ref) -> Result<Self, ScopeError> {
        Ok(Self {
            tenant: pin.tenant(),
            issuer: pin.issuer().parts(),
            kind: KINDS
                .iter()
                .position(|k| *k == pin.kind())
                .ok_or(ScopeError)?,
            key: pin.key(),
            revision: pin.revision(),
        })
    }
}

impl TryFrom<Pin<'_>> for Ref {
    type Error = ScopeError;

    fn try_from(value: Pin<'_>) -> Result<Self, ScopeError> {
        let (owner, install, workspace, collection) = value.issuer;
        Ref::new(
            value.tenant,
            Issuer::new(owner, install, workspace, collection)?,
            *KINDS.get(value.kind).ok_or(ScopeError)?,
            value.key,
            value.revision,
        )
    }
}

pub(in crate::ledger) mod reference {
    use super::*;
    pub(crate) fn serialize<S: Serializer>(
        value: &Ref,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        Pin::try_from(value)
            .map_err(serde::ser::Error::custom)?
            .serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Ref, D::Error> {
        Pin::deserialize(d)?.try_into().map_err(D::Error::custom)
    }
}

pub(in crate::ledger) mod optional {
    use super::*;
    pub(crate) fn serialize<S: Serializer>(
        value: &Option<Ref>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        value
            .as_ref()
            .map(Pin::try_from)
            .transpose()
            .map_err(serde::ser::Error::custom)?
            .serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Ref>, D::Error> {
        Option::<Pin>::deserialize(d)?
            .map(Ref::try_from)
            .transpose()
            .map_err(D::Error::custom)
    }
}

pub(in crate::ledger) mod references {
    use super::*;
    pub(crate) fn serialize<S: Serializer>(
        values: &[Ref],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        values
            .iter()
            .map(Pin::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(serde::ser::Error::custom)?
            .serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<Ref>, D::Error> {
        Vec::<Pin>::deserialize(d)?
            .into_iter()
            .map(Ref::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(D::Error::custom)
    }
}

pub(in crate::ledger) mod generation {
    use super::*;

    #[derive(Serialize, Deserialize)]
    struct Bound<'a> {
        #[serde(borrow)]
        scope: Pin<'a>,
        bundle: Pin<'a>,
        source: Pin<'a>,
        namespace: &'a str,
        ontology: &'a str,
        version: &'a str,
        symbol_kind: &'a str,
        symbol_key: &'a str,
        generation: &'a str,
        deployment: &'a str,
        profile: &'a str,
        archive: [u8; 32],
        compiled: [u8; 32],
        required: u64,
        evidence: Pin<'a>,
    }
    impl TryFrom<Bound<'_>> for Generation {
        type Error = ScopeError;

        fn try_from(b: Bound<'_>) -> Result<Self, ScopeError> {
            let pin = DefinitionPin::new(DefinitionFields {
                source: b.source.try_into()?,
                namespace: b.namespace,
                ontology: b.ontology,
                version: b.version,
                symbol_kind: b.symbol_kind,
                symbol_key: b.symbol_key,
                generation: b.generation,
                deployment: b.deployment,
                profile: b.profile,
                archive: b.archive,
                compiled: b.compiled,
                required: b.required,
                evidence: b.evidence.try_into()?,
            })?;
            // Restore the exact historical pin. The independent authority
            // checks the deployed generation before recovery and every use.
            Generation::new(b.scope.try_into()?, b.bundle.try_into()?)?
                .with_definition(pin, b.profile, b.required)
        }
    }

    pub(crate) fn serialize<S: Serializer>(
        value: &Generation,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let source = value
            .definition()
            .ok_or_else(|| {
                <S::Error as serde::ser::Error>::custom(ScopeError)
            })?
            .fields();
        Bound {
            scope: Pin::try_from(value.scope())
                .map_err(serde::ser::Error::custom)?,
            bundle: Pin::try_from(value.bundle())
                .map_err(serde::ser::Error::custom)?,
            source: Pin::try_from(&source.source)
                .map_err(serde::ser::Error::custom)?,
            namespace: source.namespace,
            ontology: source.ontology,
            version: source.version,
            symbol_kind: source.symbol_kind,
            symbol_key: source.symbol_key,
            generation: source.generation,
            deployment: source.deployment,
            profile: source.profile,
            archive: source.archive,
            compiled: source.compiled,
            required: source.required,
            evidence: Pin::try_from(&source.evidence)
                .map_err(serde::ser::Error::custom)?,
        }
        .serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Generation, D::Error> {
        Bound::deserialize(d)?.try_into().map_err(D::Error::custom)
    }
}
