//! Atomic key-value backend abstraction for durable  envelope storage.

use crate::errors::StorageError;
use crate::keys::ColumnFamily;

pub type KvRecord = (Vec<u8>, Vec<u8>);

/// Represents an atomic key-value operation within a storage batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvOp {
    /// Inserts or updates a key-value entry in a Column Family.
    Put {
        cf: ColumnFamily,
        key: Vec<u8>,
        value: Vec<u8>,
    },
    /// Deletes a key from a Column Family.
    Delete { cf: ColumnFamily, key: Vec<u8> },
}

/// Interface for physical key-value storage drivers.
pub trait KvBackend {
    /// Reads an entry by key from a Column Family.
    fn get(
        &self,
        cf: ColumnFamily,
        key: &[u8],
    ) -> Result<Option<Vec<u8>>, StorageError>;

    /// Probe the bytewise interval `[first, end)` without collecting values.
    /// Proposal recovery requires an indexed seek. Other users of the port
    /// need not implement this optional capability.
    ///
    /// # Errors
    /// Refuse unsupported probes or an uncertain result. Never fall back to
    /// an unbounded prefix scan.
    fn has_key_in_range(
        &self,
        _cf: ColumnFamily,
        _first: &[u8],
        _end: &[u8],
    ) -> Result<bool, StorageError> {
        Err(StorageError::BackendError("unsupported key range probe"))
    }

    /// Scans a Column Family for keys sharing a specific byte prefix.
    fn prefix_scan(
        &self,
        cf: ColumnFamily,
        prefix: &[u8],
    ) -> Result<Vec<KvRecord>, StorageError>;

    /// Executes an atomic transaction batch against the backend.
    fn apply_transaction(
        &mut self,
        batch: &[KvOp],
    ) -> Result<(), StorageError>;
}
