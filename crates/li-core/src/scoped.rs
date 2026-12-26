//! Draft LI/2 immutable handles. No wire codec or authority is implied.
//! The issuing host enforces payload and obligation uniqueness per revision.

/// A malformed handle or an incoherent pin.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("invalid scoped reference")]
pub struct ScopeError;

fn token(value: &str) -> Result<Box<str>, ScopeError> {
    if value.len() > 256 ||
        value.trim().is_empty() ||
        value.chars().any(char::is_control)
    {
        return Err(ScopeError);
    }
    Ok(value.into())
}

/// Structured issuer namespace. Components are opaque and never joined.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Issuer {
    owner: Box<str>,
    installation: Box<str>,
    workspace: Box<str>,
    collection: Box<str>,
}

impl Issuer {
    /// Require nonblank components without control characters, up to 256
    /// bytes.
    pub fn new(
        owner: &str,
        installation: &str,
        workspace: &str,
        collection: &str,
    ) -> Result<Self, ScopeError> {
        Ok(Self {
            owner: token(owner)?,
            installation: token(installation)?,
            workspace: token(workspace)?,
            collection: token(collection)?,
        })
    }

    /// Owner, installation, workspace and collection in that order.
    pub fn parts(&self) -> (&str, &str, &str, &str) {
        (
            &self.owner,
            &self.installation,
            &self.workspace,
            &self.collection,
        )
    }
}

/// Disjoint issuer record classes.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Kind {
    /// Recorded occurrence, including selector, time and ancestry.
    Observation,
    /// External bytes.
    Payload,
    /// Evidence origin.
    Root,
    /// Complete authority context and approved view.
    Scope,
    /// Immutable model, projection, resource and solver bundle.
    Generation,
    /// Approved symbol with deployment and verification evidence.
    Definition,
    /// Scoped client operation.
    Operation,
    /// Fitted model and training lineage.
    Model,
    /// Probabilistic contribution.
    Factor,
    /// Latent identity hypothesis.
    Identity,
    /// Hypothetical relation.
    Relation,
}

/// Full immutable reference. Ordering is structural, never temporal.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Ref {
    tenant: Box<str>,
    issuer: Issuer,
    kind: Kind,
    key: Box<str>,
    revision: Box<str>,
}

impl Ref {
    /// Reject blank, control-bearing or oversized identifiers.
    pub fn new(
        tenant: &str,
        issuer: Issuer,
        kind: Kind,
        key: &str,
        revision: &str,
    ) -> Result<Self, ScopeError> {
        Ok(Self {
            tenant: token(tenant)?,
            issuer,
            kind,
            key: token(key)?,
            revision: token(revision)?,
        })
    }

    /// Tenant namespace.
    pub fn tenant(&self) -> &str {
        &self.tenant
    }

    /// Full issuer namespace.
    pub fn issuer(&self) -> &Issuer {
        &self.issuer
    }

    /// Record class.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Stable local key.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Exact immutable revision.
    pub fn revision(&self) -> &str {
        &self.revision
    }
}

/// Generation and its full private scope. The host resolves both records
/// and checks their correspondence and live authority before use.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Generation {
    scope: Ref,
    bundle: Ref,
    definition: Option<std::sync::Arc<DefinitionPin>>,
}

impl Generation {
    /// Require the same tenant and resolver issuer for both private pins.
    pub fn new(scope: Ref, bundle: Ref) -> Result<Self, ScopeError> {
        if scope.kind != Kind::Scope ||
            bundle.kind != Kind::Generation ||
            scope.tenant != bundle.tenant ||
            scope.issuer != bundle.issuer
        {
            return Err(ScopeError);
        }
        Ok(Self {
            scope,
            bundle,
            definition: None,
        })
    }

    /// Private scope reference, never a cached permission.
    pub fn scope(&self) -> &Ref {
        &self.scope
    }

    /// Exact generation record reference.
    pub fn bundle(&self) -> &Ref {
        &self.bundle
    }
}

mod definition;
pub use definition::{DefinitionFields, DefinitionPin};
