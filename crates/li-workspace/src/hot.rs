//! Cache-oriented V2 active workspace and reusable worker scratch storage.

use std::sync::Arc;

use arc_swap::ArcSwap;
use bytes::Bytes;
use hashbrown::HashMap;
use li_core::{
    BoundedHistory, CommitVersion, ContentHash, IdentityId, IdentityReference,
    ObservationEnvelope, ObservationId, ProviderId, SchemaId, Timestamp,
};
use li_factors::{CandidateBuffer, FactorBuffer};
use thiserror::Error;
use zeroize::Zeroize;

/// Provider-owned opaque sufficient or bounded summary handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryHandle {
    /// Provider responsible for interpreting the bytes.
    pub provider: ProviderId,
    /// Provider payload schema.
    pub schema: SchemaId,
    /// Cheaply cloned opaque key or immutable summary bytes.
    pub opaque_key: Bytes,
    /// Provider summary version.
    pub version: u64,
    /// Digest protecting the provider-owned representation.
    pub content_hash: ContentHash,
}

/// Compact active identity state; durable audit data remains in the ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct HotIdentity {
    identity: IdentityId,
    summaries: Vec<SummaryHandle>,
    history: BoundedHistory<ObservationId>,
    last_activation: Timestamp,
    applied_version: CommitVersion,
}

impl HotIdentity {
    /// Creates compact hot state with reserved provider and history bounds.
    pub fn new(
        identity: IdentityId,
        summary_capacity: usize,
        history_capacity: usize,
        last_activation: Timestamp,
        applied_version: CommitVersion,
    ) -> Self {
        Self {
            identity,
            summaries: Vec::with_capacity(summary_capacity),
            history: BoundedHistory::new(history_capacity),
            last_activation,
            applied_version,
        }
    }

    /// Returns the latent identity identifier.
    pub const fn identity(&self) -> IdentityId {
        self.identity
    }

    /// Borrows provider summaries without copying their bytes.
    pub fn summaries(&self) -> &[SummaryHandle] {
        &self.summaries
    }

    /// Borrows bounded recent observation history.
    pub const fn history(&self) -> &BoundedHistory<ObservationId> {
        &self.history
    }

    /// Returns the latest activation event time.
    pub const fn last_activation(&self) -> Timestamp {
        self.last_activation
    }

    /// Returns the ledger version applied to this cache entry.
    pub const fn applied_version(&self) -> CommitVersion {
        self.applied_version
    }

    /// Replaces or appends one provider/schema summary without a hash lookup.
    pub fn upsert_summary(&mut self, summary: SummaryHandle) {
        if let Some(existing) = self.summaries.iter_mut().find(|existing| {
            existing.provider == summary.provider &&
                existing.schema == summary.schema
        }) {
            *existing = summary;
        } else {
            self.summaries.push(summary);
        }
    }

    fn zeroize_sensitive(&mut self) {
        self.identity.0.zeroize();
        for summary in &mut self.summaries {
            summary.provider.0.zeroize();
            summary.schema.0.zeroize();
            zeroize_bytes(&mut summary.opaque_key);
            summary.version.zeroize();
            summary.content_hash.zeroize_sensitive();
        }
        self.summaries.clear();
        self.history
            .clear_with(|observation| observation.0.zeroize());
        self.last_activation = Timestamp::UNIX_EPOCH;
        self.applied_version = CommitVersion::ZERO;
    }
}

/// Proof object produced only after an association ledger commit succeeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedAssociation {
    /// Assigned observation.
    pub observation: ObservationId,
    /// Selected active identity.
    pub identity: IdentityId,
    /// Commit version that made the decision current.
    pub version: CommitVersion,
    /// Observation event time used for activation ordering.
    pub event_time: Timestamp,
}

/// Error returned when cache state would diverge from the durable ledger.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WorkspaceError {
    /// Association referenced an identity absent from the hot workspace.
    #[error("active identity {0:?} is missing from the workspace")]
    MissingIdentity(IdentityId),
    /// Cache update attempted to apply an older or duplicate commit.
    #[error("workspace commit version must advance monotonically")]
    StaleCommit,
    /// One atomic cache application mixed associations from different commits.
    #[error("a workspace association batch must use one commit version")]
    MixedCommitVersions,
}

/// Active V2 belief cache with bounded history and allocation reuse.
#[derive(Debug, Default)]
pub struct HotWorkspace {
    identities: Vec<Option<HotIdentity>>,
    identity_indexes: HashMap<IdentityId, usize>,
    free_indexes: Vec<usize>,
}

struct HotValues<'a> {
    slots: std::slice::Iter<'a, Option<HotIdentity>>,
    remaining: usize,
}

impl<'a> Iterator for HotValues<'a> {
    type Item = &'a HotIdentity;

    fn next(&mut self) -> Option<Self::Item> {
        let state = self.slots.find_map(Option::as_ref)?;
        self.remaining = self.remaining.saturating_sub(1);
        Some(state)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for HotValues<'_> {
    fn len(&self) -> usize {
        self.remaining
    }
}

impl HotWorkspace {
    /// Creates an empty workspace with capacity for the expected active set
    /// and a small insertion burst.
    pub fn with_capacity(capacity: usize) -> Self {
        // The hot set commonly receives a batch immediately after reaching
        // its nominal size. A 1/64 margin prevents a latency spike while
        // keeping predictable memory overhead below two percent.
        let burst_capacity = capacity
            .checked_div(64)
            .and_then(|margin| capacity.checked_add(margin))
            .and_then(|reserved| reserved.checked_add(16))
            .unwrap_or(capacity);
        Self {
            identities: Vec::with_capacity(burst_capacity),
            identity_indexes: HashMap::with_capacity(burst_capacity),
            free_indexes: Vec::with_capacity(capacity),
        }
    }

    /// Inserts or replaces one reconstructed active cache entry.
    pub fn insert(&mut self, identity: HotIdentity) -> Option<HotIdentity> {
        if let Some(index) =
            self.identity_indexes.get(&identity.identity).copied()
        {
            return self
                .identities
                .get_mut(index)
                .and_then(Option::as_mut)
                .map(|current| std::mem::replace(current, identity));
        }

        let identity_id = identity.identity;
        let index = self
            .free_indexes
            .pop()
            .filter(|index| {
                self.identities.get(*index).is_some_and(Option::is_none)
            })
            .unwrap_or_else(|| {
                self.identities.push(None);
                self.identities.len().saturating_sub(1)
            });
        if let Some(slot) = self.identities.get_mut(index) {
            *slot = Some(identity);
            self.identity_indexes.insert(identity_id, index);
        }
        None
    }

    /// Borrows an active cache entry.
    pub fn get(&self, identity: IdentityId) -> Option<&HotIdentity> {
        let index = *self.identity_indexes.get(&identity)?;
        self.identities.get(index)?.as_ref()
    }

    /// Iterates over active cache entries without allocating or cloning.
    pub fn values(&self) -> impl ExactSizeIterator<Item = &HotIdentity> {
        HotValues {
            slots: self.identities.iter(),
            remaining: self.identity_indexes.len(),
        }
    }

    /// Applies a committed association; proposals cannot mutate workspace
    /// state.
    ///
    /// # Errors
    ///
    /// Returns [`WorkspaceError`] if the identity is missing or the durable
    /// commit does not advance the entry version.
    pub fn apply_committed(
        &mut self,
        association: CommittedAssociation,
    ) -> Result<Option<ObservationId>, WorkspaceError> {
        let state = self
            .identity_indexes
            .get(&association.identity)
            .and_then(|index| self.identities.get_mut(*index))
            .and_then(Option::as_mut)
            .ok_or(WorkspaceError::MissingIdentity(association.identity))?;
        if association.version <= state.applied_version {
            return Err(WorkspaceError::StaleCommit);
        }
        state.applied_version = association.version;
        state.last_activation =
            state.last_activation.max(association.event_time);
        Ok(state.history.push(association.observation))
    }

    /// Applies all associations from one durable transaction atomically.
    ///
    /// Multiple observations in the same transaction may target one identity,
    /// so the commit version is validated against the pre-batch workspace
    /// state before any mutation occurs.
    ///
    /// # Errors
    ///
    /// Returns [`WorkspaceError`] when an identity is missing, versions are
    /// mixed, or the transaction does not advance every affected entry.
    pub fn apply_committed_batch(
        &mut self,
        associations: &[CommittedAssociation],
    ) -> Result<(), WorkspaceError> {
        let Some(version) = associations.first().map(|item| item.version)
        else {
            return Ok(());
        };
        for association in associations {
            if association.version != version {
                return Err(WorkspaceError::MixedCommitVersions);
            }
            let state = self.get(association.identity).ok_or(
                WorkspaceError::MissingIdentity(association.identity),
            )?;
            if association.version <= state.applied_version {
                return Err(WorkspaceError::StaleCommit);
            }
        }
        for association in associations {
            let state = self
                .identity_indexes
                .get(&association.identity)
                .and_then(|index| self.identities.get_mut(*index))
                .and_then(Option::as_mut)
                .ok_or(WorkspaceError::MissingIdentity(
                    association.identity,
                ))?;
            state.applied_version = association.version;
            state.last_activation =
                state.last_activation.max(association.event_time);
            let _ = state.history.push(association.observation);
        }
        Ok(())
    }

    /// Evicts identities whose last activation is strictly before `cutoff`.
    ///
    /// Removed entries are appended to `output`, which is cleared but retains
    /// its allocation for the next eviction pass.
    pub fn evict_before(
        &mut self,
        cutoff: Timestamp,
        output: &mut Vec<HotIdentity>,
    ) {
        output.clear();
        let active_before = self.identity_indexes.len();
        for (index, slot) in self.identities.iter_mut().enumerate() {
            if let Some(state) =
                slot.take_if(|state| state.last_activation < cutoff)
            {
                self.free_indexes.push(index);
                output.push(state);
            }
        }
        if output.len() == active_before {
            self.identity_indexes.clear();
            self.identities.clear();
            self.free_indexes.clear();
        } else if output.len() >= active_before.saturating_div(4) {
            // Rebuilding retained slots is cheaper than leaving thousands of
            // deletion tombstones after a dense eviction pass.
            self.identity_indexes.clear();
            for (index, state) in self.identities.iter().enumerate() {
                if let Some(state) = state {
                    self.identity_indexes.insert(state.identity, index);
                }
            }
        } else {
            for state in output.iter() {
                self.identity_indexes.remove(&state.identity);
            }
        }
    }

    /// Returns the number of active cache entries.
    pub fn len(&self) -> usize {
        self.identity_indexes.len()
    }

    /// Returns whether the active cache is empty.
    pub fn is_empty(&self) -> bool {
        self.identity_indexes.is_empty()
    }

    /// Scrubs tenant state while retaining top-level allocation capacity.
    pub fn zeroize_sensitive(&mut self) {
        for identity in self.identities.iter_mut().filter_map(Option::as_mut) {
            identity.zeroize_sensitive();
        }
        self.identities.clear();
        self.identity_indexes.clear();
        self.free_indexes.clear();
    }
}

fn zeroize_bytes(bytes: &mut Bytes) {
    let owned = std::mem::take(bytes);
    if let Ok(mut unique) = owned.try_into_mut() {
        unique.as_mut().zeroize();
    }
}

/// Atomically published read-mostly provider or candidate-index snapshot.
#[derive(Debug)]
pub struct PublishedSnapshot<T> {
    current: ArcSwap<T>,
}

impl<T> PublishedSnapshot<T> {
    /// Publishes an initial immutable snapshot.
    pub fn new(snapshot: T) -> Self {
        Self {
            current: ArcSwap::from_pointee(snapshot),
        }
    }

    /// Loads one coherent snapshot for a complete inference request.
    pub fn load(&self) -> Arc<T> {
        self.current.load_full()
    }

    /// Atomically replaces the snapshot for later requests.
    pub fn publish(&self, snapshot: T) {
        self.current.store(Arc::new(snapshot));
    }
}

/// Per-worker allocation pool reused across complete collective batches.
#[derive(Debug, Default)]
pub struct WorkerScratch {
    /// Loaded immutable observation envelopes.
    pub observations: Vec<ObservationEnvelope>,
    /// Flat canonical candidate ranges.
    pub candidates: CandidateBuffer,
    /// Per-provider candidate output reused before canonical aggregation.
    pub provider_candidates: CandidateBuffer,
    /// Reused aggregation groups for multiple providers.
    pub candidate_groups: Vec<Vec<IdentityReference>>,
    /// Validated dense factor tables.
    pub factors: FactorBuffer,
    /// Contiguous log-domain solver messages.
    pub messages: Vec<f64>,
    /// Batch-local factor adjacency offsets.
    pub adjacency_offsets: Vec<u32>,
    /// Reusable partial-selection indexes.
    pub selection: Vec<u32>,
}

impl WorkerScratch {
    /// Creates reusable buffers sized from measured deployment percentiles.
    pub fn with_capacity(
        batch: usize,
        candidates: usize,
        factors: usize,
        messages: usize,
    ) -> Self {
        Self {
            observations: Vec::with_capacity(batch),
            candidates: CandidateBuffer::with_capacity(batch, candidates),
            provider_candidates: CandidateBuffer::with_capacity(
                batch, candidates,
            ),
            candidate_groups: (0..batch)
                .map(|_| {
                    Vec::with_capacity(
                        candidates.checked_div(batch.max(1)).unwrap_or(0),
                    )
                })
                .collect(),
            factors: FactorBuffer::with_capacity(factors),
            messages: Vec::with_capacity(messages),
            adjacency_offsets: Vec::with_capacity(factors.saturating_add(1)),
            selection: Vec::with_capacity(candidates),
        }
    }

    /// Clears a completed batch without releasing any allocation.
    pub fn reset(&mut self, batch_len: usize) {
        self.observations.clear();
        self.candidates.reset(batch_len);
        self.provider_candidates.reset(batch_len);
        if self.candidate_groups.len() < batch_len {
            self.candidate_groups.resize_with(batch_len, Vec::new);
        }
        for group in &mut self.candidate_groups[..batch_len] {
            group.clear();
        }
        self.factors.clear();
        self.messages.clear();
        self.adjacency_offsets.clear();
        self.selection.clear();
    }

    /// Scrubs evidence-bearing buffers and retains structural allocations.
    pub fn zeroize_sensitive(&mut self) {
        for observation in &mut self.observations {
            observation.zeroize_sensitive();
        }
        self.observations.clear();
        self.candidates.zeroize_sensitive();
        self.provider_candidates.zeroize_sensitive();
        for group in &mut self.candidate_groups {
            for candidate in group.iter_mut() {
                candidate.zeroize_sensitive();
            }
            group.clear();
        }
        self.factors.zeroize_sensitive();
        self.messages.zeroize();
        self.messages.clear();
        self.adjacency_offsets.clear();
        self.selection.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hot(identity: u64, history: usize, version: u64) -> HotIdentity {
        HotIdentity::new(
            IdentityId(identity),
            2,
            history,
            Timestamp::from_micros(10),
            CommitVersion::new(version),
        )
    }

    #[test]
    fn workspace_updates_only_with_advancing_commits() {
        let mut workspace = HotWorkspace::with_capacity(1);
        workspace.insert(hot(1, 1, 1));
        let committed = CommittedAssociation {
            observation: ObservationId(2),
            identity: IdentityId(1),
            version: CommitVersion::new(2),
            event_time: Timestamp::from_micros(20),
        };
        assert_eq!(workspace.apply_committed(committed), Ok(None));
        assert_eq!(
            workspace.apply_committed(committed),
            Err(WorkspaceError::StaleCommit)
        );
        assert_eq!(
            workspace
                .get(IdentityId(1))
                .map(HotIdentity::last_activation),
            Some(Timestamp::from_micros(20))
        );
    }

    #[test]
    fn one_commit_can_link_multiple_observations_to_one_identity() {
        let mut workspace = HotWorkspace::with_capacity(1);
        workspace.insert(hot(1, 3, 1));
        let associations = [
            CommittedAssociation {
                observation: ObservationId(2),
                identity: IdentityId(1),
                version: CommitVersion::new(2),
                event_time: Timestamp::from_micros(20),
            },
            CommittedAssociation {
                observation: ObservationId(3),
                identity: IdentityId(1),
                version: CommitVersion::new(2),
                event_time: Timestamp::from_micros(30),
            },
        ];
        assert!(workspace.apply_committed_batch(&associations).is_ok());
        let retained = workspace
            .get(IdentityId(1))
            .map(|state| state.history().iter().copied().collect::<Vec<_>>());
        assert_eq!(retained, Some(vec![ObservationId(2), ObservationId(3)]));
        assert!(matches!(
            workspace.apply_committed_batch(&associations),
            Err(WorkspaceError::StaleCommit)
        ));
    }

    #[test]
    fn mixed_commit_batch_is_rejected_before_workspace_mutation() {
        let mut workspace = HotWorkspace::with_capacity(1);
        workspace.insert(hot(1, 2, 1));
        let associations = [
            CommittedAssociation {
                observation: ObservationId(2),
                identity: IdentityId(1),
                version: CommitVersion::new(2),
                event_time: Timestamp::from_micros(20),
            },
            CommittedAssociation {
                observation: ObservationId(3),
                identity: IdentityId(1),
                version: CommitVersion::new(3),
                event_time: Timestamp::from_micros(30),
            },
        ];
        assert_eq!(
            workspace.apply_committed_batch(&associations),
            Err(WorkspaceError::MixedCommitVersions)
        );
        let state = workspace.get(IdentityId(1));
        assert_eq!(
            state.map(HotIdentity::applied_version),
            Some(CommitVersion::new(1))
        );
        assert!(state.is_some_and(|state| state.history().is_empty()));
    }

    #[test]
    fn bounded_history_and_eviction_reuse_output_capacity() {
        let mut workspace = HotWorkspace::with_capacity(2);
        workspace.insert(hot(1, 1, 0));
        workspace.insert(hot(2, 1, 0));
        let mut evicted = Vec::with_capacity(2);
        let capacity = evicted.capacity();
        workspace.evict_before(Timestamp::from_micros(11), &mut evicted);
        assert_eq!(evicted.len(), 2);
        assert_eq!(evicted.capacity(), capacity);
        assert!(workspace.is_empty());
    }

    #[test]
    fn partial_eviction_reuses_slots_without_stale_index_entries() {
        let mut workspace = HotWorkspace::with_capacity(4);
        for (identity, activation) in [(1, 5), (2, 20), (3, 5), (4, 20)] {
            workspace.insert(HotIdentity::new(
                IdentityId(identity),
                0,
                1,
                Timestamp::from_micros(activation),
                CommitVersion::ZERO,
            ));
        }
        let mut evicted = Vec::with_capacity(2);
        workspace.evict_before(Timestamp::from_micros(10), &mut evicted);
        assert_eq!(workspace.len(), 2);
        assert!(workspace.get(IdentityId(1)).is_none());
        assert!(workspace.get(IdentityId(3)).is_none());

        workspace.insert(hot(5, 1, 0));
        workspace.insert(hot(6, 1, 0));
        assert_eq!(workspace.len(), 4);
        assert_eq!(workspace.values().len(), 4);
        assert!(workspace.get(IdentityId(5)).is_some());
        assert!(workspace.get(IdentityId(6)).is_some());

        let replaced = workspace.insert(hot(5, 2, 1));
        assert!(replaced.is_some());
        assert_eq!(workspace.len(), 4);
    }

    #[test]
    fn published_snapshot_is_coherent_and_replaceable() {
        let snapshot = PublishedSnapshot::new(vec![1_u8, 2]);
        let first = snapshot.load();
        snapshot.publish(vec![3]);
        assert_eq!(first.as_slice(), &[1, 2]);
        assert_eq!(snapshot.load().as_slice(), &[3]);
    }

    #[test]
    fn values_borrows_every_active_identity_without_copying() {
        let mut workspace = HotWorkspace::with_capacity(2);
        workspace.insert(hot(1, 1, 0));
        workspace.insert(hot(2, 1, 0));
        let identity_sum = workspace
            .values()
            .map(|identity| identity.identity().0)
            .sum::<u64>();
        assert_eq!(identity_sum, 3);
        assert_eq!(workspace.values().len(), 2);
    }

    #[test]
    fn worker_scratch_retains_top_level_allocations() {
        let mut scratch = WorkerScratch::with_capacity(4, 8, 3, 16);
        let capacities = (
            scratch.observations.capacity(),
            scratch.messages.capacity(),
            scratch.selection.capacity(),
        );
        scratch.reset(4);
        assert_eq!(
            capacities,
            (
                scratch.observations.capacity(),
                scratch.messages.capacity(),
                scratch.selection.capacity(),
            )
        );
    }
}
