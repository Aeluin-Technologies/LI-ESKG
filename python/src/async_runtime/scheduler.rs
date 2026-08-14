//! Multi-tenant scheduler and work dispatch queue.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{
    Receiver, Sender, TrySendError, bounded, select, unbounded,
};
use li_workspace::WorkspacePool;

use super::batch_result::NativeBatchResult;
use super::state::{TenantId, TenantState};
use super::worker::run_execution_worker;
use crate::core::BoundObservation;

#[derive(Debug)]
pub(super) struct Submission {
    pub(super) ticket: u64,
    pub(super) observation: BoundObservation,
}

pub(super) enum WorkerCommand {
    Submit {
        tenant: TenantId,
        submission: Submission,
    },
    Flush(TenantId),
    FlushAll,
    Register {
        tenant: TenantId,
        state: Arc<TenantState>,
        reply: Sender<Result<(), String>>,
    },
    Shutdown,
}

pub(super) struct TenantQueue {
    pub(super) state: Arc<TenantState>,
    pub(super) pending: VecDeque<Submission>,
    pub(super) first_pending: Option<Instant>,
    pub(super) flush_requested: bool,
    pub(super) in_flight: bool,
    pub(super) scheduled: bool,
}

impl TenantQueue {
    pub(super) fn new(state: Arc<TenantState>, max_batch_size: usize) -> Self {
        Self {
            state,
            pending: VecDeque::with_capacity(max_batch_size),
            first_pending: None,
            flush_requested: false,
            in_flight: false,
            scheduled: false,
        }
    }
}

pub(super) struct WorkItem {
    pub(super) tenant: TenantId,
    pub(super) state: Arc<TenantState>,
    pub(super) submissions: Vec<Submission>,
}

pub(super) struct WorkCompletion {
    pub(super) tenant: TenantId,
    pub(super) result: NativeBatchResult,
}

/// Runs the multi-tenant scheduler loop managing tenant queue rotation and
/// worker pool dispatch.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_scheduler(
    commands: Receiver<WorkerCommand>,
    results: Sender<NativeBatchResult>,
    done: Sender<()>,
    initial_tenant: TenantId,
    initial_state: Arc<TenantState>,
    pool: WorkspacePool,
    worker_threads: usize,
    max_batch_size: usize,
    max_latency: Duration,
    closed: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
) {
    let job_capacity = worker_threads.saturating_mul(2).max(1);
    let (jobs_tx, jobs_rx) = bounded(job_capacity);
    let (completion_tx, completion_rx) = unbounded();
    let mut workers = Vec::with_capacity(worker_threads);
    for index in 0..worker_threads {
        let jobs = jobs_rx.clone();
        let completions = completion_tx.clone();
        let workspace_pool = pool.clone();
        let name = format!("licorne-worker-{index}");
        if let Ok(handle) =
            std::thread::Builder::new().name(name).spawn(move || {
                run_execution_worker(jobs, completions, workspace_pool)
            })
        {
            workers.push(handle);
        }
    }
    drop(completion_tx);
    let mut queues = HashMap::new();
    queues.insert(
        Arc::clone(&initial_tenant),
        TenantQueue::new(initial_state, max_batch_size),
    );
    let mut rotation = VecDeque::new();
    let mut shutting_down = workers.is_empty();

    loop {
        while let Ok(completion) = completion_rx.try_recv() {
            finish_work(completion, &mut queues, &mut rotation, &results);
        }
        if closed.load(Ordering::Acquire) {
            shutting_down = true;
            request_flush_all(&mut queues, &mut rotation);
        }
        dispatch_ready(
            &mut queues,
            &mut rotation,
            &jobs_tx,
            max_batch_size,
            max_latency,
            shutting_down,
        );
        if shutting_down &&
            queues
                .values()
                .all(|queue| queue.pending.is_empty() && !queue.in_flight)
        {
            break;
        }

        let wait = next_scheduler_wait(&queues, max_latency);
        select! {
            recv(completion_rx) -> completion => {
                if let Ok(completion) = completion {
                    finish_work(completion, &mut queues, &mut rotation, &results);
                }
            },
            recv(commands) -> command => {
                match command {
                    Ok(command) => handle_command(
                        command,
                        &mut queues,
                        &mut rotation,
                        max_batch_size,
                        &mut shutting_down,
                    ),
                    Err(_) => {
                        shutting_down = true;
                        request_flush_all(&mut queues, &mut rotation);
                    },
                }
            },
            default(wait) => {},
        }
    }

    drop(jobs_tx);
    for worker in workers {
        let _ = worker.join();
    }
    drop(rotation);
    drop(queues);
    stopped.store(true, Ordering::Release);
    closed.store(true, Ordering::Release);
    let _ = done.try_send(());
}

/// Handles an incoming worker control command inside the scheduler loop.
pub(super) fn handle_command(
    command: WorkerCommand,
    queues: &mut HashMap<TenantId, TenantQueue>,
    rotation: &mut VecDeque<TenantId>,
    max_batch_size: usize,
    shutting_down: &mut bool,
) {
    match command {
        WorkerCommand::Submit { tenant, submission } => {
            if let Some(queue) = queues.get_mut(&tenant) {
                if queue.pending.is_empty() {
                    queue.first_pending = Some(Instant::now());
                }
                queue.pending.push_back(submission);
                activate(&tenant, queue, rotation);
            }
        },
        WorkerCommand::Flush(tenant) => {
            if let Some(queue) = queues.get_mut(&tenant) {
                queue.flush_requested = true;
                activate(&tenant, queue, rotation);
            }
        },
        WorkerCommand::FlushAll => request_flush_all(queues, rotation),
        WorkerCommand::Register {
            tenant,
            state,
            reply,
        } => {
            let response = if *shutting_down {
                Err("resolver is shutting down".to_owned())
            } else {
                match queues.entry(tenant) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(TenantQueue::new(state, max_batch_size));
                        Ok(())
                    },
                    std::collections::hash_map::Entry::Occupied(_) => {
                        Err("tenant_id is already registered".to_owned())
                    },
                }
            };
            let _ = reply.try_send(response);
        },
        WorkerCommand::Shutdown => {
            *shutting_down = true;
            request_flush_all(queues, rotation);
        },
    }
}

/// Activates a tenant in the round-robin rotation queue if it has pending
/// work.
pub(super) fn activate(
    tenant: &TenantId,
    queue: &mut TenantQueue,
    rotation: &mut VecDeque<TenantId>,
) {
    if !queue.scheduled && !queue.pending.is_empty() {
        queue.scheduled = true;
        rotation.push_back(Arc::clone(tenant));
    }
}

/// Flags every registered tenant for immediate flushing.
pub(super) fn request_flush_all(
    queues: &mut HashMap<TenantId, TenantQueue>,
    rotation: &mut VecDeque<TenantId>,
) {
    for (tenant, queue) in queues {
        queue.flush_requested = true;
        activate(tenant, queue, rotation);
    }
}

/// Dispatches ready tenant work items to the worker pool.
pub(super) fn dispatch_ready(
    queues: &mut HashMap<TenantId, TenantQueue>,
    rotation: &mut VecDeque<TenantId>,
    jobs: &Sender<WorkItem>,
    max_batch_size: usize,
    max_latency: Duration,
    shutting_down: bool,
) {
    let attempts = rotation.len();
    for _ in 0..attempts {
        let Some(tenant) = rotation.pop_front() else {
            break;
        };
        let Some(queue) = queues.get_mut(&tenant) else {
            continue;
        };
        queue.scheduled = false;
        if queue.pending.is_empty() {
            queue.first_pending = None;
            queue.flush_requested = false;
            continue;
        }
        if queue.in_flight {
            activate(&tenant, queue, rotation);
            continue;
        }
        let elapsed = queue
            .first_pending
            .is_some_and(|started| started.elapsed() >= max_latency);
        let ready = shutting_down ||
            queue.flush_requested ||
            queue.pending.len() >= max_batch_size ||
            elapsed;
        if !ready {
            activate(&tenant, queue, rotation);
            continue;
        }
        let count = queue.pending.len().min(max_batch_size);
        let mut submissions = Vec::with_capacity(count);
        for _ in 0..count {
            if let Some(submission) = queue.pending.pop_front() {
                submissions.push(submission);
            }
        }
        let item = WorkItem {
            tenant: Arc::clone(&tenant),
            state: Arc::clone(&queue.state),
            submissions,
        };
        match jobs.try_send(item) {
            Ok(()) => {
                queue.in_flight = true;
                queue.first_pending =
                    queue.pending.front().map(|_| Instant::now());
                if queue.pending.is_empty() {
                    queue.flush_requested = false;
                } else {
                    activate(&tenant, queue, rotation);
                }
            },
            Err(TrySendError::Full(item)) => {
                for submission in item.submissions.into_iter().rev() {
                    queue.pending.push_front(submission);
                }
                activate(&tenant, queue, rotation);
                break;
            },
            Err(TrySendError::Disconnected(item)) => {
                for submission in item.submissions.into_iter().rev() {
                    queue.pending.push_front(submission);
                }
                activate(&tenant, queue, rotation);
                break;
            },
        }
    }
}

/// Processes work completion notification and routes results back to callers.
pub(super) fn finish_work(
    completion: WorkCompletion,
    queues: &mut HashMap<TenantId, TenantQueue>,
    rotation: &mut VecDeque<TenantId>,
    results: &Sender<NativeBatchResult>,
) {
    if let Some(queue) = queues.get_mut(&completion.tenant) {
        queue.in_flight = false;
        activate(&completion.tenant, queue, rotation);
    }
    let _ = results.send(completion.result);
}

/// Calculates the next maximum wait timeout for the scheduler loop.
pub(super) fn next_scheduler_wait(
    queues: &HashMap<TenantId, TenantQueue>,
    max_latency: Duration,
) -> Duration {
    queues
        .values()
        .filter(|queue| !queue.pending.is_empty() && !queue.flush_requested)
        .filter_map(|queue| queue.first_pending)
        .map(|started| max_latency.saturating_sub(started.elapsed()))
        .min()
        .unwrap_or(Duration::from_millis(50))
}
