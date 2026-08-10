//! Python adapter for the agnostic atomic key-value storage contract.

use li_storage::keys::ColumnFamily;
use li_storage::traits::KvOp;
use li_storage::{KvBackend, MemoryKvBackend};
use pyo3::prelude::*;

use crate::errors::runtime_error;

/// Deterministic in-memory atomic key-value backend.
#[pyclass(name = "MemoryKvBackend", module = "licorne")]
#[derive(Debug, Default)]
pub struct PyMemoryKvBackend {
    inner: MemoryKvBackend,
}

#[pymethods]
impl PyMemoryKvBackend {
    /// Creates an empty atomic in-memory key-value backend.
    #[new]
    fn new() -> Self {
        Self {
            inner: MemoryKvBackend::new(),
        }
    }

    /// Returns the value stored under `key`, when present.
    fn get(&self, key: Vec<u8>) -> PyResult<Option<Vec<u8>>> {
        self.inner
            .get(ColumnFamily::ResolutionLedger, &key)
            .map_err(runtime_error)
    }

    /// Atomically stores `value` under `key`.
    fn put(&mut self, key: Vec<u8>, value: Vec<u8>) -> PyResult<()> {
        self.inner
            .apply_transaction(&[KvOp::Put {
                cf: ColumnFamily::ResolutionLedger,
                key,
                value,
            }])
            .map_err(runtime_error)
    }

    /// Atomically deletes `key`; missing keys are idempotent.
    fn delete(&mut self, key: Vec<u8>) -> PyResult<()> {
        self.inner
            .apply_transaction(&[KvOp::Delete {
                cf: ColumnFamily::ResolutionLedger,
                key,
            }])
            .map_err(runtime_error)
    }

    /// Returns key-value pairs whose keys start with `prefix`.
    fn prefix_scan(
        &self,
        prefix: Vec<u8>,
    ) -> PyResult<Vec<(Vec<u8>, Vec<u8>)>> {
        self.inner
            .prefix_scan(ColumnFamily::ResolutionLedger, &prefix)
            .map_err(runtime_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_backend_binding_round_trips_and_deletes() -> PyResult<()> {
        let mut backend = PyMemoryKvBackend::new();
        backend.put(b"key".to_vec(), b"value".to_vec())?;
        assert_eq!(backend.get(b"key".to_vec())?, Some(b"value".to_vec()));
        backend.delete(b"key".to_vec())?;
        assert_eq!(backend.get(b"key".to_vec())?, None);
        Ok(())
    }
}
