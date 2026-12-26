//! Exact definition commitments for single-definition generations.

use super::{Generation, Kind, Ref, ScopeError, token};

/// Host-supplied definition record prior to structural validation.
pub struct DefinitionFields<'a> {
    /// Source revision under the issuing owner and installation.
    pub source: Ref,
    /// Owner namespace.
    pub namespace: &'a str,
    /// Ontology identifier.
    pub ontology: &'a str,
    /// Exact ontology version.
    pub version: &'a str,
    /// Host-verified symbol category.
    pub symbol_kind: &'a str,
    /// Stable symbol key.
    pub symbol_key: &'a str,
    /// Definition generation.
    pub generation: &'a str,
    /// Deployment approval.
    pub deployment: &'a str,
    /// Exact verification profile.
    pub profile: &'a str,
    /// Archive digest in the host's fixed scheme.
    pub archive: [u8; 32],
    /// Compiled image digest in the same scheme.
    pub compiled: [u8; 32],
    /// Mandatory feature mask.
    pub required: u64,
    /// Immutable verification evidence payload.
    pub evidence: Ref,
}

/// Structural commitment. Equality includes deployment, verification
/// evidence and both byte pins. The host verifies evidence and applicability.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DefinitionPin {
    source: Ref,
    namespace: Box<str>,
    ontology: Box<str>,
    version: Box<str>,
    symbol_kind: Box<str>,
    symbol_key: Box<str>,
    generation: Box<str>,
    deployment: Box<str>,
    profile: Box<str>,
    archive: [u8; 32],
    compiled: [u8; 32],
    required: u64,
    evidence: Ref,
}
impl DefinitionPin {
    /// Retain the complete commitment for trusted encoders. This record
    /// conveys no live approval or permission.
    pub fn fields(&self) -> DefinitionFields<'_> {
        DefinitionFields {
            source: self.source.clone(),
            namespace: &self.namespace,
            ontology: &self.ontology,
            version: &self.version,
            symbol_kind: &self.symbol_kind,
            symbol_key: &self.symbol_key,
            generation: &self.generation,
            deployment: &self.deployment,
            profile: &self.profile,
            archive: self.archive,
            compiled: self.compiled,
            required: self.required,
            evidence: self.evidence.clone(),
        }
    }

    /// Reject mismatched tenants, reference kinds and malformed tokens.
    pub fn new(fields: DefinitionFields<'_>) -> Result<Self, ScopeError> {
        if fields.source.kind() != Kind::Definition ||
            fields.evidence.kind() != Kind::Payload ||
            fields.source.tenant() != fields.evidence.tenant()
        {
            return Err(ScopeError);
        }
        Ok(Self {
            source: fields.source,
            namespace: token(fields.namespace)?,
            ontology: token(fields.ontology)?,
            version: token(fields.version)?,
            symbol_kind: token(fields.symbol_kind)?,
            symbol_key: token(fields.symbol_key)?,
            generation: token(fields.generation)?,
            deployment: token(fields.deployment)?,
            profile: token(fields.profile)?,
            archive: fields.archive,
            compiled: fields.compiled,
            required: fields.required,
            evidence: fields.evidence,
        })
    }
}
impl Generation {
    /// Bind one definition against a separately provisioned exact profile
    /// and capability mask. No implied ordering of profiles. The lane owner
    /// supplies the trusted generation independently of submitted batches.
    pub fn with_definition(
        mut self,
        pin: DefinitionPin,
        minimum: &str,
        supported: u64,
    ) -> Result<Self, ScopeError> {
        if self.definition.is_some() ||
            self.scope.tenant() != pin.source.tenant() ||
            pin.profile.as_ref() != minimum ||
            pin.required & !supported != 0
        {
            return Err(ScopeError);
        }
        self.definition = Some(std::sync::Arc::new(pin));
        Ok(self)
    }

    /// Scoped commitment for comparison against a live host approval.
    pub fn definition(&self) -> Option<&DefinitionPin> {
        self.definition.as_deref()
    }
}
