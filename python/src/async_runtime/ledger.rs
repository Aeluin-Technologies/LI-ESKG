//! Ledger bindings and storage persistence helpers.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use li_core::{
    CommitVersion, DecisionAction, DecisionId, HostRelation, MaterializationId,
};
use li_runtime::{
    HostMaterializer, MaterializationFailure, MaterializationPlanner,
};
use li_storage::{
    CommitResult, LedgerError, LedgerHighWatermarks, MaterializationOutbox,
    MemoryLedger, ResolutionLedger,
};
#[cfg(feature = "rocksdb")]
use li_storage::{DurableLedger, RocksDbBackend};
use pyo3::prelude::*;

use super::state::TenantId;
use crate::errors::{runtime_error, value_error};

/// No-op materialization planner for standard Python async resolutions.
#[derive(Debug, Clone, Copy)]
pub(super) struct NoPlanner;

impl MaterializationPlanner for NoPlanner {
    fn plan(
        &self,
        _observation: &li_core::ObservationEnvelope,
        _decision: &DecisionAction,
    ) -> Option<HostRelation> {
        None
    }
}

/// No-op host materializer for Python async resolution pipelines.
#[derive(Debug, Clone, Copy)]
pub(super) struct NoMaterializer;

impl HostMaterializer for NoMaterializer {
    fn materialize(
        &mut self,
        _materialization: MaterializationId,
        _relation: HostRelation,
        _decision: DecisionId,
        _commit: CommitVersion,
    ) -> Result<(), MaterializationFailure> {
        Ok(())
    }
}

/// Unified resolution ledger supporting memory or durable RocksDB storage.
pub(super) enum BindingLedger {
    Memory(MemoryLedger),
    #[cfg(feature = "rocksdb")]
    Durable(DurableLedger<RocksDbBackend>),
}

impl ResolutionLedger for BindingLedger {
    fn current_version(&self) -> CommitVersion {
        match self {
            Self::Memory(ledger) => ledger.current_version(),
            #[cfg(feature = "rocksdb")]
            Self::Durable(ledger) => ledger.current_version(),
        }
    }

    fn high_watermarks(&self) -> LedgerHighWatermarks {
        match self {
            Self::Memory(ledger) => ledger.high_watermarks(),
            #[cfg(feature = "rocksdb")]
            Self::Durable(ledger) => ledger.high_watermarks(),
        }
    }

    fn commit_envelope(
        &mut self,
        envelope: li_core::CommandEnvelope,
    ) -> Result<CommitResult, LedgerError> {
        match self {
            Self::Memory(ledger) => ledger.commit_envelope(envelope),
            #[cfg(feature = "rocksdb")]
            Self::Durable(ledger) => ledger.commit_envelope(envelope),
        }
    }

    fn materialization(
        &self,
        id: MaterializationId,
    ) -> Option<&MaterializationOutbox> {
        match self {
            Self::Memory(ledger) => ledger.materialization(id),
            #[cfg(feature = "rocksdb")]
            Self::Durable(ledger) => ledger.materialization(id),
        }
    }
}

/// Acquires a read guard for registered tenant IDs, handling lock poisoning.
pub(super) fn read_tenants(
    tenants: &RwLock<HashSet<TenantId>>,
) -> RwLockReadGuard<'_, HashSet<TenantId>> {
    match tenants.read() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Acquires a write guard for registered tenant IDs, handling lock poisoning.
pub(super) fn write_tenants(
    tenants: &RwLock<HashSet<TenantId>>,
) -> RwLockWriteGuard<'_, HashSet<TenantId>> {
    match tenants.write() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Validates and prepares the root directory for durable tenant ledgers.
pub(super) fn prepare_ledger_root(path: PathBuf) -> PyResult<PathBuf> {
    #[cfg(not(feature = "rocksdb"))]
    {
        let _ = path;
        Err(value_error(
            "persistent tenant ledgers require the licorne rocksdb feature",
        ))
    }
    #[cfg(feature = "rocksdb")]
    {
        fs::create_dir_all(&path).map_err(runtime_error)?;
        let metadata = fs::symlink_metadata(&path).map_err(runtime_error)?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(value_error(
                "ledger_root must be a real directory, not a symbolic link",
            ));
        }
        path.canonicalize().map_err(runtime_error)
    }
}

/// Computes and validates the ledger directory path for a given tenant.
pub(super) fn tenant_ledger_path(
    root: &Path,
    tenant: &str,
) -> PyResult<PathBuf> {
    let path = root.join(tenant);
    if path.exists() {
        let metadata = fs::symlink_metadata(&path).map_err(runtime_error)?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(value_error(
                "tenant ledger path must be a real directory",
            ));
        }
        let canonical = path.canonicalize().map_err(runtime_error)?;
        if !canonical.starts_with(root) {
            return Err(value_error("tenant ledger escaped ledger_root"));
        }
        Ok(canonical)
    } else {
        Ok(path)
    }
}

/// Instantiates an in-memory or durable ledger backend.
pub(super) fn binding_ledger(
    path: Option<PathBuf>,
    capacity: usize,
) -> PyResult<BindingLedger> {
    match path {
        None => Ok(BindingLedger::Memory(MemoryLedger::with_capacity(
            capacity, capacity,
        ))),
        Some(path) => {
            #[cfg(feature = "rocksdb")]
            {
                let backend =
                    RocksDbBackend::open(path).map_err(runtime_error)?;
                Ok(BindingLedger::Durable(
                    DurableLedger::open(backend).map_err(runtime_error)?,
                ))
            }
            #[cfg(not(feature = "rocksdb"))]
            {
                let _ = path;
                Err(value_error(
                    "persistent ledgers require the licorne rocksdb feature",
                ))
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenant_paths_cannot_escape_the_canonical_root()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let canonical = root.path().canonicalize()?;
        let path = tenant_ledger_path(&canonical, "tenant-a")?;
        assert_eq!(path, canonical.join("tenant-a"));
        Ok(())
    }
}
