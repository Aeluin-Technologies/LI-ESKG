//! Experimental single-owner scheduling for immutable occurrence references.
//! Only ordered batches and one identity marginal per occurrence are
//! supported. No external effects, shared ledger, retries or durable recovery.

pub mod collective;
mod lane;
use std::num::NonZeroU64;

pub use lane::{Cancellation, Fence, Lane, Operation, Status};
use li_core::Probability;
use li_core::scoped::{Generation, Kind, Ref};

/// Fixed local fixture limits and semantic version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// Exact schema version.
    pub version: (u16, u16),
    /// Bit zero requires ordered sealed batches. Other bits are unsupported.
    pub required: u64,
    /// Maximum number of occurrences in one request.
    pub max_members: usize,
}

impl Capabilities {
    /// Reference-only profile. This does not advertise an external protocol.
    pub const LOCAL: Self = Self {
        version: (2, 0),
        required: 1,
        max_members: 256,
    };
}

/// Closed public error categories. Provider diagnostics stay private.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Failure {
    /// Malformed or conflicting input.
    #[error("invalid batch")]
    Invalid,
    /// Shape, feature or schema outside the local profile.
    #[error("unsupported capability")]
    Unsupported,
    /// Access refused or operation unavailable.
    #[error("unavailable")]
    Denied,
    /// No reservation available.
    #[error("capacity exhausted")]
    Capacity,
    /// Stale generation or already issued client sequence.
    #[error("stale pin")]
    Stale,
    /// Callback failed or returned an invalid reply.
    #[error("provider failed")]
    Provider,
    /// Cooperative cancellation has settled.
    #[error("cancelled")]
    Cancelled,
    /// Wait expired. The operation retains its slot.
    #[error("wait expired")]
    Timeout,
    /// A file or anchor barrier failed. Reconcile before any retry.
    #[error("unconfirmed evidence acceptance")]
    UnknownCommit,
    /// No worker available.
    #[error("closed")]
    Closed,
}

/// A joint, caller-ordered operation. The host resolves each observation
/// reference to its complete immutable record under this exact generation.
pub struct SealedBatch {
    generation: Generation,
    operation: NonZeroU64,
    members: Box<[Ref]>,
}

impl SealedBatch {
    /// Reject mismatches before any gate, retrieval or provider callback.
    /// Revisions of the same stable occurrence cannot coexist in one batch.
    pub fn seal(
        generation: Generation,
        operation: NonZeroU64,
        members: Vec<(Generation, Ref)>,
        request: Capabilities,
    ) -> Result<Self, Failure> {
        let local = Capabilities::LOCAL;
        if request.version != local.version ||
            request.required != local.required ||
            request.max_members == 0 ||
            request.max_members > local.max_members
        {
            return Err(Failure::Unsupported);
        }
        if members.is_empty() || members.len() > request.max_members {
            return Err(Failure::Invalid);
        }
        let mut keys = std::collections::BTreeSet::new();
        for (pin, r) in &members {
            if pin != &generation ||
                r.kind() != Kind::Observation ||
                r.tenant() != generation.scope().tenant() ||
                !keys.insert((r.issuer(), r.key()))
            {
                return Err(Failure::Invalid);
            }
        }
        Ok(Self {
            generation,
            operation,
            members: members.into_iter().map(|(_, r)| r).collect(),
        })
    }

    /// Bound authority and resolver pins.
    pub fn generation(&self) -> &Generation {
        &self.generation
    }

    /// Strictly increasing private client sequence within this lane.
    pub fn operation(&self) -> NonZeroU64 {
        self.operation
    }

    /// Semantic order, including issuer and revision.
    pub fn members(&self) -> &[Ref] {
        &self.members
    }
}

/// One trusted provider invocation. Its output order may differ from input.
pub struct Reply {
    /// Generation actually evaluated.
    pub generation: Generation,
    /// Client operation evaluated.
    pub operation: NonZeroU64,
    /// Identity marginal for each full occurrence reference.
    pub members: Vec<(Ref, Probability)>,
}

impl Reply {
    fn route(
        mut self,
        b: &SealedBatch,
        ordered: &mut Vec<Probability>,
    ) -> Result<(), Failure> {
        if self.generation != b.generation ||
            self.operation != b.operation ||
            self.members.len() != b.members.len()
        {
            return Err(Failure::Provider);
        }
        self.members.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for key in b.members() {
            let at = self
                .members
                .binary_search_by(|(r, _)| r.cmp(key))
                .map_err(|_| Failure::Provider)?;
            let (_, value) = self.members.get(at).ok_or(Failure::Provider)?;
            ordered.push(*value);
        }
        Ok(())
    }
}
