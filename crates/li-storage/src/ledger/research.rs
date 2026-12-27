//! Scientific record commitments, disjoint from the v1 publication journal.
//! Storage supplies structural checks and framing. Only the private runtime
//! can issue a receipt under a host lease.
use std::collections::BTreeSet;

use li_core::scoped::{Generation, Kind, Ref};
use serde::Serialize;

use super::proposals::codec;

/// Content pin for independent custody. A digest conveys no permission.
pub type Digest = [u8; 32];

/// Single scoped question. Every dependency must be an immutable revision.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Header {
    /// Actor scope and deployed GOL definition.
    #[serde(with = "codec::generation")]
    pub generation: Generation,
    /// Stable question, with one exclusive writer.
    #[serde(with = "codec::reference")]
    pub question: Ref,
    /// Unique retry key and its immutable revision.
    #[serde(with = "codec::reference")]
    pub operation: Ref,
    /// Predecessor of this scientific revision.
    #[serde(with = "codec::optional")]
    pub previous: Option<Ref>,
    /// Inclusive event time.
    pub valid_from: i64,
    /// Exclusive event time.
    pub valid_until: i64,
    /// Host commitment to actor, purpose, rights and all negative reads.
    #[serde(with = "codec::reference")]
    pub authority: Ref,
    /// Complete training, audit, supervision and support lineage.
    #[serde(with = "codec::reference")]
    pub training: Ref,
    /// Frozen estimator, solver revision, source epochs and observation
    /// design.
    #[serde(with = "codec::reference")]
    pub design: Ref,
    /// Exact occurrence-to-row mapping including missing measurements.
    #[serde(with = "codec::references")]
    pub observations: Vec<Ref>,
}

impl Header {
    /// Check all reference classes and scopes before any extraction.
    pub fn valid(&self) -> bool {
        let scope = self.generation.scope();
        let same = |r: &Ref, k: Kind| {
            r.kind() == k &&
                r.tenant() == scope.tenant() &&
                r.issuer() == scope.issuer()
        };
        let Some(pin) = self.generation.definition() else {
            return false;
        };
        let def = pin.fields();
        let mut keys = BTreeSet::new();
        self.valid_from < self.valid_until &&
            (2..=4096).contains(&self.observations.len()) &&
            same(&def.source, Kind::Definition) &&
            same(&def.evidence, Kind::Payload) &&
            same(&self.question, Kind::Identity) &&
            same(&self.operation, Kind::Operation) &&
            same(&self.authority, Kind::Payload) &&
            same(&self.training, Kind::Root) &&
            same(&self.design, Kind::Model) &&
            self.previous.as_ref().is_none_or(|p| {
                same(p, Kind::Operation) && p.key() != self.operation.key()
            }) &&
            self.observations
                .iter()
                .all(|r| same(r, Kind::Observation) && keys.insert(r.key()))
    }
}

/// Domain separation for non-interchangeable research commitments.
pub enum Domain {
    /// Authorized plan and exact typed projection bytes.
    Input,
    /// Joint numerical result, including auxiliary draws and work counters.
    Outcome,
    /// Prior head, transaction index, input and output pins.
    Revision,
}

/// Frame a bounded scientific value with the canonical Postcard codec.
/// Check caller-specific shape and cardinality limits before calling this.
/// The version deliberately excludes every publication or approval profile.
pub fn digest(domain: Domain, value: &impl Serialize) -> Option<Digest> {
    let mut hash = blake3::Hasher::new_derive_key(
        "LI-ESKG/private/generative-v2/postcard-v1",
    );
    hash.update(&[match domain {
        Domain::Input => 1,
        Domain::Outcome => 2,
        Domain::Revision => 3,
    }]);
    let bytes = postcard::to_stdvec(value).ok()?;
    if bytes.len() > 64 << 20 {
        return None;
    }
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(&bytes);
    Some(*hash.finalize().as_bytes())
}
