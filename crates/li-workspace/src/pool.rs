//! Thread-safe borrowing pool for scrubbed execution workspaces.

use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use thiserror::Error;

use crate::{HotIdentity, HotWorkspace, WorkerScratch};

const MAX_WORKSPACE_BYTES: usize = 100 * 1024 * 1024;

/// Invalid workspace-pool configuration or lease state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum WorkspacePoolError {
    /// An idle bound of zero would retain no shared allocations.
    #[error("workspace pool max_idle must be positive")]
    ZeroIdleCapacity,
    /// A zero batch capacity cannot process observations.
    #[error("workspace pool batch capacity must be positive")]
    ZeroBatchCapacity,
    /// Estimated retained memory exceeds the per-workspace safety bound.
    #[error("estimated workspace size exceeds 100 MiB")]
    WorkspaceTooLarge,
    /// A lease was already returned to its pool.
    #[error("workspace lease has already been returned")]
    ReturnedLease,
}

/// Validated allocation sizes shared by every pooled workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspacePoolConfig {
    max_idle: usize,
    workspace_capacity: usize,
    batch_capacity: usize,
    candidate_capacity: usize,
    factor_capacity: usize,
    message_capacity: usize,
}

impl WorkspacePoolConfig {
    /// Creates a bounded pool configuration below the 100 MiB workspace cap.
    ///
    /// # Errors
    ///
    /// Returns [`WorkspacePoolError`] for zero retention/batch bounds or an
    /// estimated resource bundle larger than 100 MiB.
    pub fn new(
        max_idle: usize,
        workspace_capacity: usize,
        batch_capacity: usize,
        candidate_capacity: usize,
        factor_capacity: usize,
        message_capacity: usize,
    ) -> Result<Self, WorkspacePoolError> {
        if max_idle == 0 {
            return Err(WorkspacePoolError::ZeroIdleCapacity);
        }
        if batch_capacity == 0 {
            return Err(WorkspacePoolError::ZeroBatchCapacity);
        }
        let bytes = workspace_capacity
            .saturating_mul(size_of::<Option<HotIdentity>>())
            .saturating_add(
                batch_capacity
                    .saturating_mul(size_of::<li_core::ObservationEnvelope>()),
            )
            .saturating_add(
                candidate_capacity
                    .saturating_mul(size_of::<li_core::IdentityReference>())
                    .saturating_mul(2),
            )
            .saturating_add(
                factor_capacity
                    .saturating_mul(size_of::<li_factors::FactorTable>()),
            )
            .saturating_add(message_capacity.saturating_mul(size_of::<f64>()));
        if bytes > MAX_WORKSPACE_BYTES {
            return Err(WorkspacePoolError::WorkspaceTooLarge);
        }
        Ok(Self {
            max_idle,
            workspace_capacity,
            batch_capacity,
            candidate_capacity,
            factor_capacity,
            message_capacity,
        })
    }

    fn allocate(self) -> WorkspaceResources {
        WorkspaceResources {
            workspace: HotWorkspace::with_capacity(self.workspace_capacity),
            scratch: WorkerScratch::with_capacity(
                self.batch_capacity,
                self.candidate_capacity,
                self.factor_capacity,
                self.message_capacity,
            ),
        }
    }
}

/// Observable pool counters used for capacity monitoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspacePoolStats {
    /// Currently retained, scrubbed resource bundles.
    pub idle: usize,
    /// Resource bundles allocated since pool construction.
    pub created: usize,
    /// Scrubbed excess bundles dropped instead of retained.
    pub dropped: usize,
}

#[derive(Debug)]
struct WorkspaceResources {
    workspace: HotWorkspace,
    scratch: WorkerScratch,
}

impl WorkspaceResources {
    fn zeroize_sensitive(&mut self) {
        self.workspace.zeroize_sensitive();
        self.scratch.zeroize_sensitive();
    }
}

#[derive(Debug)]
struct WorkspacePoolInner {
    config: WorkspacePoolConfig,
    idle: Mutex<Vec<WorkspaceResources>>,
    created: AtomicUsize,
    dropped: AtomicUsize,
}

impl WorkspacePoolInner {
    fn lock_idle(&self) -> MutexGuard<'_, Vec<WorkspaceResources>> {
        match self.idle.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn return_resources(&self, mut resources: WorkspaceResources) {
        resources.zeroize_sensitive();
        let mut idle = self.lock_idle();
        if idle.len() < self.config.max_idle {
            idle.push(resources);
        } else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Shared, bounded pool of tenant-neutral execution allocations.
#[derive(Debug, Clone)]
pub struct WorkspacePool {
    inner: Arc<WorkspacePoolInner>,
}

impl WorkspacePool {
    /// Creates an empty pool that allocates resource bundles on demand.
    pub fn new(config: WorkspacePoolConfig) -> Self {
        Self {
            inner: Arc::new(WorkspacePoolInner {
                config,
                idle: Mutex::new(Vec::with_capacity(config.max_idle)),
                created: AtomicUsize::new(0),
                dropped: AtomicUsize::new(0),
            }),
        }
    }

    /// Borrows one exclusive resource bundle, allocating only when empty.
    pub fn borrow(&self) -> WorkspaceLease {
        let resources = self.inner.lock_idle().pop().unwrap_or_else(|| {
            self.inner.created.fetch_add(1, Ordering::Relaxed);
            self.inner.config.allocate()
        });
        WorkspaceLease {
            resources: Some(resources),
            pool: Arc::clone(&self.inner),
        }
    }

    /// Returns current allocation and retention counters.
    pub fn stats(&self) -> WorkspacePoolStats {
        WorkspacePoolStats {
            idle: self.inner.lock_idle().len(),
            created: self.inner.created.load(Ordering::Relaxed),
            dropped: self.inner.dropped.load(Ordering::Relaxed),
        }
    }
}

/// Exclusive RAII lease returned scrubbed to its originating pool.
#[derive(Debug)]
pub struct WorkspaceLease {
    resources: Option<WorkspaceResources>,
    pool: Arc<WorkspacePoolInner>,
}

impl WorkspaceLease {
    /// Borrows the workspace and scratch buffers as disjoint mutable values.
    ///
    /// # Errors
    ///
    /// Returns [`WorkspacePoolError::ReturnedLease`] after explicit release.
    pub fn resources_mut(
        &mut self,
    ) -> Result<(&mut HotWorkspace, &mut WorkerScratch), WorkspacePoolError>
    {
        let resources = self
            .resources
            .as_mut()
            .ok_or(WorkspacePoolError::ReturnedLease)?;
        Ok((&mut resources.workspace, &mut resources.scratch))
    }

    /// Scrubs and returns this lease immediately rather than at drop.
    pub fn release(mut self) {
        if let Some(resources) = self.resources.take() {
            self.pool.return_resources(resources);
        }
    }
}

impl Drop for WorkspaceLease {
    fn drop(&mut self) {
        if let Some(resources) = self.resources.take() {
            self.pool.return_resources(resources);
        }
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use li_core::{
        ContentHash, Modality, ObservationEnvelope, ObservationId, PayloadRef,
        QualityMetadata, SchemaId, SourceId, Timestamp,
    };

    use super::*;

    fn config(
        max_idle: usize,
    ) -> Result<WorkspacePoolConfig, WorkspacePoolError> {
        WorkspacePoolConfig::new(max_idle, 8, 4, 16, 4, 32)
    }

    fn observation(
        payload: Bytes,
    ) -> Result<ObservationEnvelope, li_core::EvidenceError> {
        ObservationEnvelope::new(
            ObservationId(9),
            SourceId(2),
            Modality(3),
            Timestamp::from_micros(4),
            Timestamp::from_micros(5),
            PayloadRef::Inline(payload),
            QualityMetadata::Opaque {
                schema: SchemaId(6),
                bytes: Bytes::from_static(b"secret-quality"),
            },
            ContentHash::new([7; 32]),
            None,
        )
    }

    #[test]
    fn returned_lease_is_scrubbed_and_reuses_capacity()
    -> Result<(), Box<dyn std::error::Error>> {
        let pool = WorkspacePool::new(config(1)?);
        let durable_payload = Bytes::from_static(b"tenant-secret");
        let observed_capacity;
        {
            let mut lease = pool.borrow();
            let (workspace, scratch) = lease.resources_mut()?;
            workspace.insert(HotIdentity::new(
                li_core::IdentityId(42),
                1,
                2,
                Timestamp::from_micros(8),
                li_core::CommitVersion::new(1),
            ));
            scratch
                .observations
                .push(observation(durable_payload.clone())?);
            observed_capacity = scratch.observations.capacity();
        }
        assert_eq!(durable_payload.as_ref(), b"tenant-secret");
        let mut reused = pool.borrow();
        let (workspace, scratch) = reused.resources_mut()?;
        assert!(workspace.is_empty());
        assert!(scratch.observations.is_empty());
        assert_eq!(scratch.observations.capacity(), observed_capacity);
        Ok(())
    }

    #[test]
    fn idle_bound_drops_scrubbed_peak_resources()
    -> Result<(), WorkspacePoolError> {
        let pool = WorkspacePool::new(config(2)?);
        let first = pool.borrow();
        let second = pool.borrow();
        let third = pool.borrow();
        drop(first);
        drop(second);
        drop(third);
        assert_eq!(
            pool.stats(),
            WorkspacePoolStats {
                idle: 2,
                created: 3,
                dropped: 1,
            }
        );
        Ok(())
    }

    #[test]
    fn pool_is_safe_under_concurrent_borrowing()
    -> Result<(), WorkspacePoolError> {
        let pool = WorkspacePool::new(config(2)?);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let pool = pool.clone();
                scope.spawn(move || {
                    let mut lease = pool.borrow();
                    assert!(lease.resources_mut().is_ok());
                });
            }
        });
        assert!(pool.stats().idle <= 2);
        Ok(())
    }

    #[test]
    fn configuration_rejects_unbounded_or_oversized_resources() {
        assert_eq!(
            WorkspacePoolConfig::new(0, 1, 1, 1, 1, 1),
            Err(WorkspacePoolError::ZeroIdleCapacity)
        );
        assert_eq!(
            WorkspacePoolConfig::new(1, 1, 0, 1, 1, 1),
            Err(WorkspacePoolError::ZeroBatchCapacity)
        );
        assert_eq!(
            WorkspacePoolConfig::new(1, usize::MAX, 1, 1, 1, 1),
            Err(WorkspacePoolError::WorkspaceTooLarge)
        );
    }
}
