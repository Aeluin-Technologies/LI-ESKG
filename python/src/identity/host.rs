//! Trusted synchronous host calls within an exclusive private view.

use li_storage::keys::ColumnFamily;
use li_storage::ledger::proposals::{Access, Authority};
use li_storage::traits::{KvOp, KvRecord};
use li_storage::{KvBackend, StorageError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes};

pub(super) struct Host<'a, 'py>(pub &'a Bound<'py, PyAny>);

const MAX_JSON_BYTES: usize = 16 << 20;

impl Host<'_, '_> {
    /// Pin the independent publication record before opening the journal.
    /// A digest computed from the recovered proposal itself cannot do this.
    pub fn approved_publication(&self) -> Option<blake3::Hash> {
        let value = self.0.call_method0("approved_publication").ok()?;
        let original = value.cast_exact::<PyBytes>().ok()?.as_bytes();
        (1..=MAX_JSON_BYTES)
            .contains(&original.len())
            .then(|| blake3::hash(original))
    }

    pub fn check(&self, phase: &str, payload: &str) -> bool {
        self.0
            .call_method1("check", (phase, payload))
            .is_ok_and(|v| v.cast_exact::<PyBool>().is_ok_and(|b| b.is_true()))
    }
}

impl Authority for &Host<'_, '_> {
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let (phase, payload) = match access {
            Access::Recover(_) => ("recover", String::new()),
            Access::History(_) => ("history", String::new()),
            Access::Extract(..) => ("extract", String::new()),
            Access::Publish(p) => ("publish", encode(p)?),
            Access::Transfer(exchange) => ("transfer", encode(exchange)?),
            Access::Materialize(p, slices) => {
                ("materialize", encode(&(p, slices))?)
            },
        };
        self.check(phase, &payload).then(action)
    }
}

impl KvBackend for &Host<'_, '_> {
    fn get(
        &self,
        _: ColumnFamily,
        key: &[u8],
    ) -> Result<Option<Vec<u8>>, StorageError> {
        self.0
            .call_method1("get", (PyBytes::new(self.0.py(), key),))
            .and_then(|v| v.extract())
            .map_err(|_| StorageError::TransactionFailed)
    }

    fn has_key_in_range(
        &self,
        _: ColumnFamily,
        first: &[u8],
        end: &[u8],
    ) -> Result<bool, StorageError> {
        let py = self.0.py();
        let reply = self
            .0
            .call_method1(
                "has_key_in_range",
                (PyBytes::new(py, first), PyBytes::new(py, end)),
            )
            .map_err(|_| StorageError::TransactionFailed)?;
        reply
            .cast_exact::<PyBool>()
            .map(|value| value.is_true())
            .map_err(|_| StorageError::TransactionFailed)
    }

    fn prefix_scan(
        &self,
        _: ColumnFamily,
        _: &[u8],
    ) -> Result<Vec<KvRecord>, StorageError> {
        Err(StorageError::BackendError("unsupported scan"))
    }

    fn apply_transaction(&mut self, ops: &[KvOp]) -> Result<(), StorageError> {
        let py = self.0.py();
        let mut writes = Vec::new();
        for op in ops {
            let KvOp::Put { key, value, .. } = op else {
                return Err(StorageError::TransactionFailed);
            };
            writes.push((PyBytes::new(py, key), PyBytes::new(py, value)));
        }
        self.0
            .call_method1("write", (writes,))
            .map_err(|_| StorageError::TransactionFailed)?;
        Ok(())
    }
}

/// Stop before expanding a large fragmented history into an unbounded payload.
pub(super) fn encode<T: serde::Serialize + ?Sized>(
    value: &T,
) -> Option<String> {
    use std::io::Write;
    struct Buffer(Vec<u8>);
    impl Write for Buffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.0.len().saturating_add(bytes.len()) > MAX_JSON_BYTES {
                return Err(std::io::Error::other("transfer limit"));
            }
            self.0
                .try_reserve(bytes.len())
                .map_err(std::io::Error::other)?;
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut buffer = Buffer(Vec::new());
    serde_json::to_writer(&mut buffer, value).ok()?;
    String::from_utf8(buffer.0).ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn oversized_transfer_is_not_partially_released() {
        let fragment = "x".repeat(8192);
        assert!(super::encode(&vec![fragment.as_str(); 2048]).is_none());
    }
}
