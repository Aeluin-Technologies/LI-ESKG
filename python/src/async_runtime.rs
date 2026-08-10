//! Bounded asynchronous Python-to-Rust resolution pipeline.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{
    Receiver, RecvTimeoutError, Sender, TryRecvError, TrySendError, bounded,
};
use li_core::{
    BayesRiskPolicy, BoundaryTreatment, CommitVersion, ContentHash,
    DecisionAction, DecisionId, HostRelation, LossModel, MaterializationId,
};
use li_inference::SumProductConfig;
use li_runtime::{
    HostMaterializer, MaterializationFailure, MaterializationPlanner,
    ResolutionRuntime, RuntimeSnapshot,
};
use li_storage::{
    CommitResult, LedgerError, LedgerHighWatermarks, MaterializationOutbox,
    MemoryLedger, ResolutionLedger,
};
#[cfg(feature = "rocksdb")]
use li_storage::{DurableLedger, RocksDbBackend};
use li_workspace::{HotWorkspace, WorkerScratch};
use pyo3::prelude::*;

use crate::core::{BoundObservation, PyObservation, PyResolution};
use crate::errors::{
    QueueFullError, ResolutionError, ResolverClosedError, runtime_error,
    value_error,
};
use crate::provider::{PythonFactorProvider, providers_from_python};

#[derive(Debug, Clone, Copy)]
struct NoPlanner;

impl MaterializationPlanner for NoPlanner {
    fn plan(
        &self,
        _observation: &li_core::ObservationEnvelope,
        _decision: &DecisionAction,
    ) -> Option<HostRelation> {
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct NoMaterializer;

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

enum BindingLedger {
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

type NativeRuntime =
    ResolutionRuntime<BindingLedger, NoPlanner, NoMaterializer>;

/// Validates scalar resolver configuration without initializing CPython.
fn validate_resolver_configuration(
    queue_capacity: usize,
    result_capacity: usize,
    max_batch_size: usize,
    max_batch_latency_ms: u64,
    provider_count: usize,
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
    Ok(())
}

#[derive(Debug)]
struct Submission {
    ticket: u64,
    observation: BoundObservation,
}

#[derive(Debug)]
enum WorkerCommand {
    Submit(Submission),
    Flush,
}

#[derive(Debug)]
struct NativeBatchResult {
    tickets: Vec<u64>,
    resolutions: Vec<PyResolution>,
    evidence_commit: Option<u64>,
    resolution_commit: Option<u64>,
    final_version: Option<u64>,
    error: Option<String>,
}

/// One collectively processed Rust batch.
#[pyclass(
    name = "BatchResult",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyBatchResult {
    tickets: Vec<u64>,
    resolutions: Vec<PyResolution>,
    evidence_commit: Option<u64>,
    resolution_commit: Option<u64>,
    final_version: Option<u64>,
    error: Option<String>,
}

impl From<NativeBatchResult> for PyBatchResult {
    fn from(result: NativeBatchResult) -> Self {
        Self {
            tickets: result.tickets,
            resolutions: result.resolutions,
            evidence_commit: result.evidence_commit,
            resolution_commit: result.resolution_commit,
            final_version: result.final_version,
            error: result.error,
        }
    }
}

#[pymethods]
impl PyBatchResult {
    #[getter]
    /// Returns correlation tickets in batch observation order.
    fn tickets(&self) -> Vec<u64> {
        self.tickets.clone()
    }

    #[getter]
    /// Returns one posterior resolution per accepted ticket.
    fn resolutions(&self) -> Vec<PyResolution> {
        self.resolutions.clone()
    }

    #[getter]
    /// Returns the immutable evidence commit version on success.
    fn evidence_commit(&self) -> Option<u64> {
        self.evidence_commit
    }

    #[getter]
    /// Returns the inference/decision commit version on success.
    fn resolution_commit(&self) -> Option<u64> {
        self.resolution_commit
    }

    #[getter]
    /// Returns the final ledger version after materialization.
    fn final_version(&self) -> Option<u64> {
        self.final_version
    }

    #[getter]
    /// Returns the native processing error without raising it.
    fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    #[getter]
    /// Reports whether every transaction phase completed successfully.
    fn ok(&self) -> bool {
        self.error.is_none()
    }

    /// Raises `ResolutionError` when processing the batch failed.
    fn raise_for_error(&self) -> PyResult<()> {
        if let Some(error) = &self.error {
            return Err(ResolutionError::new_err(error.clone()));
        }
        Ok(())
    }
}

/// Asynchronous, collectively batching LI-ESKG resolution session.
#[pyclass(name = "AsyncResolver", module = "licorne")]
pub struct PyAsyncResolver {
    commands: Sender<WorkerCommand>,
    results: Receiver<NativeBatchResult>,
    done: Receiver<()>,
    next_ticket: AtomicU64,
    closed: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
}

#[pymethods]
impl PyAsyncResolver {
    /// Creates a dedicated Rust worker with bounded crossbeam backpressure.
    #[new]
    #[pyo3(signature = (
        *,
        queue_capacity=1024,
        result_capacity=128,
        max_batch_size=256,
        max_batch_latency_ms=5,
        providers,
        host_snapshot=0,
        candidate_snapshot=0,
        configuration_hash=None,
        ledger_path=None,
        candidate_log_prior=0.0,
        new_log_prior=0.0,
        noise_log_prior=-4.0,
        history_capacity=16
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        queue_capacity: usize,
        result_capacity: usize,
        max_batch_size: usize,
        max_batch_latency_ms: u64,
        providers: Vec<Py<PyAny>>,
        host_snapshot: u64,
        candidate_snapshot: u64,
        configuration_hash: Option<Vec<u8>>,
        ledger_path: Option<PathBuf>,
        candidate_log_prior: f64,
        new_log_prior: f64,
        noise_log_prior: f64,
        history_capacity: usize,
    ) -> PyResult<Self> {
        validate_resolver_configuration(
            queue_capacity,
            result_capacity,
            max_batch_size,
            max_batch_latency_ms,
            providers.len(),
            [candidate_log_prior, new_log_prior, noise_log_prior],
        )
        .map_err(value_error)?;
        let (providers, python_providers) =
            providers_from_python(py, providers)?;
        let configuration_hash = configuration_hash.map_or_else(
            || {
                let mut hasher = blake3::Hasher::new();
                for provider in &providers {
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
                    value_error(
                        "configuration_hash must contain exactly 32 bytes",
                    )
                })
            },
        )?;
        let ledger = match ledger_path {
            None => BindingLedger::Memory(MemoryLedger::with_capacity(
                queue_capacity,
                queue_capacity,
            )),
            Some(path) => {
                #[cfg(feature = "rocksdb")]
                {
                    let backend =
                        RocksDbBackend::open(path).map_err(runtime_error)?;
                    BindingLedger::Durable(
                        DurableLedger::open(backend).map_err(runtime_error)?,
                    )
                }
                #[cfg(not(feature = "rocksdb"))]
                {
                    let _ = path;
                    return Err(value_error(
                        "persistent ledgers require the licorne rocksdb feature",
                    ));
                }
            },
        };
        let loss = LossModel::new(4.0, 4.0, 4.0, 10.0).map_err(value_error)?;
        let runtime = ResolutionRuntime::new(
            ledger,
            NoPlanner,
            NoMaterializer,
            providers,
            RuntimeSnapshot {
                host: CommitVersion::new(host_snapshot),
                candidates: candidate_snapshot,
                configuration_hash: ContentHash::new(configuration_hash),
            },
            SumProductConfig {
                solver_version: 1,
                max_iterations: 20,
                tolerance: 1.0e-9,
                damping: 0.0,
                candidate_log_prior,
                new_log_prior,
                noise_log_prior,
                boundary_treatment: BoundaryTreatment::Global,
            },
            BayesRiskPolicy {
                policy_version: 1,
                loss_version: 1,
                loss,
            },
            HotWorkspace::with_capacity(queue_capacity),
            WorkerScratch::with_capacity(
                max_batch_size,
                max_batch_size.saturating_mul(32),
                max_batch_size,
                max_batch_size.saturating_mul(34),
            ),
            history_capacity,
        )
        .map_err(runtime_error)?;
        let (command_tx, command_rx) = bounded(queue_capacity);
        let (result_tx, result_rx) = bounded(result_capacity);
        let (done_tx, done_rx) = bounded(1);
        let closed = Arc::new(AtomicBool::new(false));
        let worker_closed = Arc::clone(&closed);
        let worker_shutdown = Arc::clone(&closed);
        let stopped = Arc::new(AtomicBool::new(false));
        let worker_stopped = Arc::clone(&stopped);
        std::thread::Builder::new()
            .name("licorne-resolver".to_owned())
            .spawn(move || {
                run_worker(
                    runtime,
                    command_rx,
                    result_tx,
                    python_providers,
                    max_batch_size,
                    Duration::from_millis(max_batch_latency_ms),
                    worker_shutdown,
                );
                worker_closed.store(true, Ordering::Release);
                worker_stopped.store(true, Ordering::Release);
                let _ = done_tx.try_send(());
            })
            .map_err(runtime_error)?;
        Ok(Self {
            commands: command_tx,
            results: result_rx,
            done: done_rx,
            next_ticket: AtomicU64::new(1),
            closed,
            stopped,
        })
    }

    /// Enqueues one observation immediately and returns its correlation
    /// ticket.
    fn submit(&self, observation: PyRef<'_, PyObservation>) -> PyResult<u64> {
        if self.closed.load(Ordering::Acquire) {
            return Err(ResolverClosedError::new_err("resolver is closed"));
        }
        let ticket = self
            .next_ticket
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| {
                ResolverClosedError::new_err(
                    "resolver ticket sequence exhausted",
                )
            })?;
        let submission = Submission {
            ticket,
            observation: observation.inner.clone(),
        };
        match self.commands.try_send(WorkerCommand::Submit(submission)) {
            Ok(()) => Ok(ticket),
            Err(TrySendError::Full(_)) => {
                Err(QueueFullError::new_err("resolver ingress queue is full"))
            },
            Err(TrySendError::Disconnected(_)) => Err(
                ResolverClosedError::new_err("resolver worker disconnected"),
            ),
        }
    }

    /// Requests immediate processing of the currently accumulated batch.
    fn flush(&self) -> PyResult<()> {
        match self.commands.try_send(WorkerCommand::Flush) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                Err(QueueFullError::new_err("resolver ingress queue is full"))
            },
            Err(TrySendError::Disconnected(_)) => Err(
                ResolverClosedError::new_err("resolver worker disconnected"),
            ),
        }
    }

    /// Returns one completed batch without blocking, or `None`.
    fn try_result(&self) -> PyResult<Option<PyBatchResult>> {
        match self.results.try_recv() {
            Ok(result) => Ok(Some(result.into())),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(
                ResolverClosedError::new_err("resolver result queue closed"),
            ),
        }
    }

    /// Returns an awaitable for the next completed collective batch.
    #[pyo3(signature = (timeout_seconds=None))]
    fn next_result<'py>(
        &self,
        py: Python<'py>,
        timeout_seconds: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let timeout = timeout_seconds
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(value_error)?;
        let receiver = self.results.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let received = tokio::task::spawn_blocking(move || {
                if let Some(timeout) = timeout {
                    receiver
                        .recv_timeout(timeout)
                        .map_err(|error| error.to_string())
                } else {
                    receiver.recv().map_err(|error| error.to_string())
                }
            })
            .await
            .map_err(runtime_error)?
            .map_err(runtime_error)?;
            Ok(PyBatchResult::from(received))
        })
    }

    /// Signals shutdown; already submitted observations are processed first.
    fn close(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            let _ = self.commands.try_send(WorkerCommand::Flush);
        }
    }

    /// Returns an awaitable that completes after the native worker exits.
    fn wait_closed<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let receiver = self.done.clone();
        let stopped = Arc::clone(&self.stopped);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            if !stopped.load(Ordering::Acquire) {
                tokio::task::spawn_blocking(move || receiver.recv())
                    .await
                    .map_err(runtime_error)?
                    .map_err(runtime_error)?;
            }
            Ok(())
        })
    }

    #[getter]
    /// Reports whether the resolver accepts new submissions.
    fn closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    #[getter]
    /// Reports whether the dedicated native worker has fully exited.
    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    #[getter]
    /// Returns the approximate number of queued control and evidence messages.
    fn queue_depth(&self) -> usize {
        self.commands.len()
    }
}

impl Drop for PyAsyncResolver {
    fn drop(&mut self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            let _ = self.commands.try_send(WorkerCommand::Flush);
        }
    }
}

fn run_worker(
    mut runtime: NativeRuntime,
    commands: Receiver<WorkerCommand>,
    results: Sender<NativeBatchResult>,
    python_providers: Vec<Arc<PythonFactorProvider>>,
    max_batch_size: usize,
    max_latency: Duration,
    closed: Arc<AtomicBool>,
) {
    let mut pending = Vec::with_capacity(max_batch_size);
    loop {
        let command = if pending.is_empty() {
            if closed.load(Ordering::Acquire) {
                match commands.try_recv() {
                    Ok(command) => command,
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => {
                        break;
                    },
                }
            } else {
                match commands.recv() {
                    Ok(command) => command,
                    Err(_) => break,
                }
            }
        } else {
            WorkerCommand::Flush
        };
        match command {
            WorkerCommand::Submit(submission) => pending.push(submission),
            WorkerCommand::Flush => {},
        }
        let deadline = Instant::now() + max_latency;
        while pending.len() < max_batch_size {
            if closed.load(Ordering::Acquire) {
                match commands.try_recv() {
                    Ok(WorkerCommand::Submit(submission)) => {
                        pending.push(submission);
                        continue;
                    },
                    Ok(WorkerCommand::Flush) => break,
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => {
                        break;
                    },
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match commands.recv_timeout(remaining) {
                Ok(WorkerCommand::Submit(submission)) => {
                    pending.push(submission);
                },
                Ok(WorkerCommand::Flush) => break,
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        if pending.is_empty() {
            continue;
        }
        let tickets: Vec<_> = pending.iter().map(|item| item.ticket).collect();
        let observations: Vec<_> = pending
            .iter()
            .map(|item| item.observation.envelope.clone())
            .collect();
        let result = match runtime.process_batch(&observations) {
            Ok(processed) => NativeBatchResult {
                tickets,
                resolutions: processed
                    .outcomes
                    .iter()
                    .map(PyResolution::from_outcome)
                    .collect(),
                evidence_commit: Some(processed.evidence_commit.version.get()),
                resolution_commit: Some(
                    processed.resolution_commit.version.get(),
                ),
                final_version: Some(processed.final_version.get()),
                error: None,
            },
            Err(error) => {
                let details = python_providers
                    .iter()
                    .filter_map(|provider| provider.take_error())
                    .collect::<Vec<_>>();
                let diagnostic = if details.is_empty() {
                    error.to_string()
                } else {
                    format!("{error}: {}", details.join("; "))
                };
                NativeBatchResult {
                    tickets,
                    resolutions: Vec::new(),
                    evidence_commit: None,
                    resolution_commit: None,
                    final_version: None,
                    error: Some(diagnostic),
                }
            },
        };
        pending.clear();
        if results.send(result).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolver_rejects_zero_capacity_and_non_finite_potentials() {
        assert!(
            validate_resolver_configuration(0, 1, 1, 1, 1, [0.0; 3]).is_err()
        );
        assert!(
            validate_resolver_configuration(
                1,
                1,
                1,
                1,
                1,
                [f64::NAN, 0.0, -4.0],
            )
            .is_err()
        );
        assert!(
            validate_resolver_configuration(1, 1, 1, 60_001, 1, [0.0; 3])
                .is_err()
        );
        assert!(
            validate_resolver_configuration(1, 1, 1, 1, 0, [0.0; 3]).is_err()
        );
        assert!(
            validate_resolver_configuration(1, 1, 1, 1, 1, [0.0; 3]).is_ok()
        );
    }
}
