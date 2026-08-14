//! AsyncResolver Python class implementation.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use crossbeam_channel::{
    Receiver, Sender, TryRecvError, TrySendError, bounded,
};
use li_workspace::{WorkspacePool, WorkspacePoolConfig};
use pyo3::prelude::*;

use super::batch_result::{NativeBatchResult, PyBatchResult};
use super::config::{
    RuntimeConfig, parse_tenant_id, validate_resolver_configuration,
};
use super::ledger::{
    prepare_ledger_root, read_tenants, tenant_ledger_path, write_tenants,
};
use super::scheduler::{Submission, WorkerCommand, run_scheduler};
use super::state::{TenantId, build_tenant_state};
use crate::core::PyObservation;
use crate::errors::{
    QueueFullError, ResolverClosedError, runtime_error, value_error,
};

const DEFAULT_TENANT: &str = "default";

/// Fair multi-tenant resolution service backed by a fixed native worker set.
#[pyclass(name = "AsyncResolver", module = "licorne")]
pub struct PyAsyncResolver {
    commands: Sender<WorkerCommand>,
    results: Receiver<NativeBatchResult>,
    done: Receiver<()>,
    next_ticket: AtomicU64,
    default_tenant: TenantId,
    tenants: Arc<RwLock<HashSet<TenantId>>>,
    ledger_root: Option<PathBuf>,
    legacy_single_tenant: bool,
    runtime_config: RuntimeConfig,
    closed: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
}

#[pymethods]
impl PyAsyncResolver {
    /// Creates a pooled scheduler and registers its backward-compatible
    /// default tenant.
    #[new]
    #[pyo3(signature = (
        *,
        queue_capacity=1024,
        result_capacity=128,
        max_batch_size=256,
        max_batch_latency_ms=5,
        providers,
        tenant_id=DEFAULT_TENANT,
        worker_threads=2,
        pool_max_idle=4,
        host_snapshot=0,
        candidate_snapshot=0,
        configuration_hash=None,
        ledger_root=None,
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
        tenant_id: &str,
        worker_threads: usize,
        pool_max_idle: usize,
        host_snapshot: u64,
        candidate_snapshot: u64,
        configuration_hash: Option<Vec<u8>>,
        ledger_root: Option<PathBuf>,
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
            worker_threads,
            pool_max_idle,
            [candidate_log_prior, new_log_prior, noise_log_prior],
        )
        .map_err(value_error)?;
        if ledger_root.is_some() && ledger_path.is_some() {
            return Err(value_error(
                "ledger_root and legacy ledger_path are mutually exclusive",
            ));
        }
        let default_tenant =
            parse_tenant_id(tenant_id).map_err(value_error)?;
        let legacy_single_tenant = ledger_path.is_some();
        let ledger_root = ledger_root.map(prepare_ledger_root).transpose()?;
        let default_ledger = match (&ledger_root, ledger_path) {
            (Some(root), None) => {
                Some(tenant_ledger_path(root, &default_tenant)?)
            },
            (None, path) => path,
            (Some(_), Some(_)) => {
                return Err(value_error(
                    "ledger_root and legacy ledger_path are mutually exclusive",
                ));
            },
        };
        let runtime_config = RuntimeConfig {
            queue_capacity,
            history_capacity,
            candidate_log_prior,
            new_log_prior,
            noise_log_prior,
        };
        let default_state = build_tenant_state(
            py,
            providers,
            default_ledger,
            host_snapshot,
            candidate_snapshot,
            configuration_hash,
            &runtime_config,
        )?;
        let pool_config = WorkspacePoolConfig::new(
            pool_max_idle,
            queue_capacity,
            max_batch_size,
            max_batch_size.saturating_mul(32),
            max_batch_size,
            max_batch_size.saturating_mul(34),
        )
        .map_err(value_error)?;
        let pool = WorkspacePool::new(pool_config);
        let (command_tx, command_rx) = bounded(queue_capacity);
        let (result_tx, result_rx) = bounded(result_capacity);
        let (done_tx, done_rx) = bounded(1);
        let closed = Arc::new(AtomicBool::new(false));
        let worker_closed = Arc::clone(&closed);
        let stopped = Arc::new(AtomicBool::new(false));
        let worker_stopped = Arc::clone(&stopped);
        let initial_tenant = Arc::clone(&default_tenant);
        std::thread::Builder::new()
            .name("licorne-scheduler".to_owned())
            .spawn(move || {
                run_scheduler(
                    command_rx,
                    result_tx,
                    done_tx,
                    initial_tenant,
                    default_state,
                    pool,
                    worker_threads,
                    max_batch_size,
                    Duration::from_millis(max_batch_latency_ms),
                    worker_closed,
                    worker_stopped,
                );
            })
            .map_err(runtime_error)?;
        let tenants = Arc::new(RwLock::new(HashSet::from([Arc::clone(
            &default_tenant,
        )])));
        Ok(Self {
            commands: command_tx,
            results: result_rx,
            done: done_rx,
            next_ticket: AtomicU64::new(1),
            default_tenant,
            tenants,
            ledger_root,
            legacy_single_tenant,
            runtime_config,
            closed,
            stopped,
        })
    }

    /// Registers an isolated logical runtime using the shared scheduler/pool.
    #[pyo3(signature = (
        tenant_id,
        *,
        providers,
        host_snapshot=0,
        candidate_snapshot=0,
        configuration_hash=None
    ))]
    fn register_tenant(
        &self,
        py: Python<'_>,
        tenant_id: &str,
        providers: Vec<Py<PyAny>>,
        host_snapshot: u64,
        candidate_snapshot: u64,
        configuration_hash: Option<Vec<u8>>,
    ) -> PyResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(ResolverClosedError::new_err("resolver is closed"));
        }
        if self.legacy_single_tenant {
            return Err(value_error(
                "register_tenant requires ledger_root or in-memory ledgers; legacy ledger_path is single-tenant only",
            ));
        }
        let tenant = parse_tenant_id(tenant_id).map_err(value_error)?;
        if read_tenants(&self.tenants).contains(&tenant) {
            return Err(value_error("tenant_id is already registered"));
        }
        let ledger_path = self
            .ledger_root
            .as_deref()
            .map(|root| tenant_ledger_path(root, &tenant))
            .transpose()?;
        let state = build_tenant_state(
            py,
            providers,
            ledger_path,
            host_snapshot,
            candidate_snapshot,
            configuration_hash,
            &self.runtime_config,
        )?;
        let (reply_tx, reply_rx) = bounded(1);
        self.commands
            .try_send(WorkerCommand::Register {
                tenant: Arc::clone(&tenant),
                state,
                reply: reply_tx,
            })
            .map_err(|error| match error {
                TrySendError::Full(_) => {
                    QueueFullError::new_err("resolver control queue is full")
                },
                TrySendError::Disconnected(_) => ResolverClosedError::new_err(
                    "resolver scheduler disconnected",
                ),
            })?;
        let registered = py
            .detach(|| reply_rx.recv())
            .map_err(runtime_error)?
            .map_err(value_error);
        if registered.is_ok() {
            write_tenants(&self.tenants).insert(tenant);
        }
        registered
    }

    /// Enqueues one observation for an explicitly isolated tenant.
    #[pyo3(signature = (observation, *, tenant_id=None))]
    fn submit(
        &self,
        observation: PyRef<'_, PyObservation>,
        tenant_id: Option<&str>,
    ) -> PyResult<u64> {
        if self.closed.load(Ordering::Acquire) {
            return Err(ResolverClosedError::new_err("resolver is closed"));
        }
        let tenant = match tenant_id {
            Some(value) => parse_tenant_id(value).map_err(value_error)?,
            None => Arc::clone(&self.default_tenant),
        };
        if !read_tenants(&self.tenants).contains(&tenant) {
            return Err(value_error("tenant_id is not registered"));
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
        match self
            .commands
            .try_send(WorkerCommand::Submit { tenant, submission })
        {
            Ok(()) => Ok(ticket),
            Err(TrySendError::Full(_)) => {
                Err(QueueFullError::new_err("resolver ingress queue is full"))
            },
            Err(TrySendError::Disconnected(_)) => {
                Err(ResolverClosedError::new_err(
                    "resolver scheduler disconnected",
                ))
            },
        }
    }

    /// Requests immediate processing for one tenant's accumulated batch.
    #[pyo3(signature = (*, tenant_id=None))]
    fn flush(&self, tenant_id: Option<&str>) -> PyResult<()> {
        let tenant = match tenant_id {
            Some(value) => parse_tenant_id(value).map_err(value_error)?,
            None => Arc::clone(&self.default_tenant),
        };
        if !read_tenants(&self.tenants).contains(&tenant) {
            return Err(value_error("tenant_id is not registered"));
        }
        self.send_control(WorkerCommand::Flush(tenant))
    }

    /// Requests immediate processing for every registered tenant.
    fn flush_all(&self) -> PyResult<()> {
        self.send_control(WorkerCommand::FlushAll)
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

    /// Returns an awaitable for the next completed tenant batch.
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

    /// Signals fair draining and shutdown of every registered tenant.
    fn close(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            let _ = self.commands.try_send(WorkerCommand::Shutdown);
        }
    }

    /// Returns an awaitable completing after scheduler and workers exit.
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
    /// Reports whether the scheduler and fixed worker set fully exited.
    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    #[getter]
    /// Returns the approximate number of queued control/evidence messages.
    fn queue_depth(&self) -> usize {
        self.commands.len()
    }
}

impl PyAsyncResolver {
    fn send_control(&self, command: WorkerCommand) -> PyResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(ResolverClosedError::new_err("resolver is closed"));
        }
        match self.commands.try_send(command) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                Err(QueueFullError::new_err("resolver ingress queue is full"))
            },
            Err(TrySendError::Disconnected(_)) => {
                Err(ResolverClosedError::new_err(
                    "resolver scheduler disconnected",
                ))
            },
        }
    }
}

impl Drop for PyAsyncResolver {
    fn drop(&mut self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            let _ = self.commands.try_send(WorkerCommand::Shutdown);
        }
    }
}
