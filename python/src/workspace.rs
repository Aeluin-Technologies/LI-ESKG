//! Direct Python access to bounded hot-workspace lifecycle operations.

use li_core::{CommitVersion, IdentityId, Timestamp};
use li_workspace::{HotIdentity, HotWorkspace};
use pyo3::prelude::*;

/// Allocation-reusing V2 active-identity workspace.
#[pyclass(name = "HotWorkspace", module = "licorne")]
pub struct PyHotWorkspace {
    inner: HotWorkspace,
    evicted: Vec<HotIdentity>,
}

#[pymethods]
impl PyHotWorkspace {
    /// Creates an empty workspace with preallocated identity capacity.
    #[new]
    #[pyo3(signature = (capacity=0))]
    fn new(capacity: usize) -> Self {
        Self {
            inner: HotWorkspace::with_capacity(capacity),
            evicted: Vec::with_capacity(capacity),
        }
    }

    /// Inserts or reconstructs one active identity.
    #[pyo3(signature = (
        identity_id,
        *,
        last_activation_micros=0,
        commit_version=0,
        summary_capacity=0,
        history_capacity=16
    ))]
    fn insert(
        &mut self,
        identity_id: u64,
        last_activation_micros: i64,
        commit_version: u64,
        summary_capacity: usize,
        history_capacity: usize,
    ) -> bool {
        self.inner
            .insert(HotIdentity::new(
                IdentityId(identity_id),
                summary_capacity,
                history_capacity,
                Timestamp::from_micros(last_activation_micros),
                CommitVersion::new(commit_version),
            ))
            .is_some()
    }

    /// Returns `(identity, activation_micros, commit_version)` when active.
    fn get(&self, identity_id: u64) -> Option<(u64, i64, u64)> {
        self.inner.get(IdentityId(identity_id)).map(|identity| {
            (
                identity.identity().0,
                identity.last_activation().as_micros(),
                identity.applied_version().get(),
            )
        })
    }

    /// Evicts identities older than the cutoff and returns their IDs.
    fn evict_before(&mut self, cutoff_micros: i64) -> Vec<u64> {
        self.inner.evict_before(
            Timestamp::from_micros(cutoff_micros),
            &mut self.evicted,
        );
        self.evicted
            .iter()
            .map(|identity| identity.identity().0)
            .collect()
    }

    /// Returns active identity IDs without cloning identity state.
    fn identities(&self) -> Vec<u64> {
        self.inner
            .values()
            .map(|identity| identity.identity().0)
            .collect()
    }

    /// Returns the number of active identities.
    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_binding_reuses_evicted_capacity() {
        let mut workspace = PyHotWorkspace::new(2);
        assert!(!workspace.insert(1, 1, 0, 0, 1));
        assert!(!workspace.insert(2, 20, 0, 0, 1));
        assert_eq!(workspace.evict_before(10), vec![1]);
        assert_eq!(workspace.identities(), vec![2]);
        assert!(!workspace.insert(3, 30, 0, 0, 1));
        assert_eq!(workspace.__len__(), 2);
    }
}
