//! Runtime configuration and tenant validation utilities.

use std::sync::Arc;

use pyo3::prelude::*;

use super::state::TenantId;
use crate::errors::value_error;

const MAX_WORKER_THREADS: usize = 64;

/// Internal runtime configuration parameters.
#[derive(Debug, Clone)]
pub(super) struct RuntimeConfig {
    pub(super) queue_capacity: usize,
    pub(super) history_capacity: usize,
    pub(super) candidate_log_prior: f64,
    pub(super) new_log_prior: f64,
    pub(super) noise_log_prior: f64,
}

/// Validates scheduler and runtime scalar configuration without CPython.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_resolver_configuration(
    queue_capacity: usize,
    result_capacity: usize,
    max_batch_size: usize,
    max_batch_latency_ms: u64,
    provider_count: usize,
    worker_threads: usize,
    pool_max_idle: usize,
    log_priors: [f64; 3],
) -> Result<(), &'static str> {
    if queue_capacity == 0 || result_capacity == 0 || max_batch_size == 0 {
        return Err("queue, result, and batch capacities must be positive");
    }
    if max_batch_latency_ms > 60_000 {
        return Err("max_batch_latency_ms must not exceed 60 seconds");
    }
    if log_priors.iter().any(|potential| !potential.is_finite()) {
        return Err("log priors must be finite");
    }
    if provider_count == 0 {
        return Err("at least one analysis provider is required");
    }
    if worker_threads == 0 || worker_threads > MAX_WORKER_THREADS {
        return Err("worker_threads must be between 1 and 64");
    }
    if pool_max_idle == 0 {
        return Err("pool_max_idle must be positive");
    }
    Ok(())
}

/// Parses and validates a tenant ID string into a shared [`TenantId`].
pub(super) fn parse_tenant_id(value: &str) -> Result<TenantId, &'static str> {
    let valid_length = !value.is_empty() && value.len() <= 128;
    let valid_name = value != "." &&
        value != ".." &&
        value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
        });
    if !valid_length || !valid_name {
        return Err(
            "tenant_id must contain 1-128 ASCII letters, digits, '.', '-', or '_'",
        );
    }
    Ok(Arc::from(value))
}

/// Computes a BLAKE3 configuration hash over factor providers or validates an
/// explicit hash.
pub(super) fn configuration_hash(
    providers: &[Arc<dyn li_factors::FactorProvider>],
    configured: Option<Vec<u8>>,
) -> PyResult<[u8; 32]> {
    configured.map_or_else(
        || {
            let mut hasher = blake3::Hasher::new();
            for provider in providers {
                let artifact = provider.artifact();
                hasher.update(&artifact.provider.0.to_le_bytes());
                hasher.update(&artifact.schema.0.to_le_bytes());
                hasher.update(&artifact.model_version.to_le_bytes());
                hasher.update(&artifact.calibration_id.to_le_bytes());
            }
            Ok(*hasher.finalize().as_bytes())
        },
        |bytes| {
            <[u8; 32]>::try_from(bytes).map_err(|_| {
                value_error("configuration_hash must contain exactly 32 bytes")
            })
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolver_rejects_invalid_pool_and_thread_configuration() {
        assert!(
            validate_resolver_configuration(0, 1, 1, 1, 1, 1, 1, [0.0; 3],)
                .is_err()
        );
        assert!(
            validate_resolver_configuration(1, 1, 1, 1, 1, 0, 1, [0.0; 3],)
                .is_err()
        );
        assert!(
            validate_resolver_configuration(1, 1, 1, 1, 1, 1, 0, [0.0; 3],)
                .is_err()
        );
        assert!(
            validate_resolver_configuration(
                1, 1, 1, 60_001, 1, 1, 1, [0.0; 3],
            )
            .is_err()
        );
    }

    #[test]
    fn tenant_ids_reject_path_components_and_unicode() {
        for invalid in ["", ".", "..", "../escape", "a/b", "ténant"] {
            assert!(parse_tenant_id(invalid).is_err());
        }
        assert_eq!(
            parse_tenant_id("tenant-01.prod").as_deref(),
            Ok("tenant-01.prod")
        );
    }
}
