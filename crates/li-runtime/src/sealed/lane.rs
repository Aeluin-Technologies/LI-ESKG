//! Dedicated FIFO worker and fixed outstanding reservations per private view.

mod checks;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use checks::Disposition;
use crossbeam_channel::{Sender, bounded};

use super::{Failure, Generation, Probability, Reply, SealedBatch};

/// Trusted host boundary. Check live access to every referenced record and
/// independently approved definition, including profile and archive pins.
/// Run the short action exactly once under a revocation fence or return None.
/// Do not reenter the lane. The callback itself runs outside this fence.
pub trait Fence: Send + Sync + 'static {
    /// Linearize the action against all relevant revocations.
    fn with_access<T>(
        &self,
        batch: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T>;

    /// Preserve a recovery-required signal only under fresh authority.
    /// No action may run on denial or an indeterminate storage head.
    fn checked_access<T>(
        &self,
        batch: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Result<T, Failure> {
        self.with_access(batch, action).ok_or(Failure::Denied)
    }
}

/// Poll between bounded units of trusted callback work.
#[derive(Default)]
pub struct Cancellation(AtomicBool);
impl Cancellation {
    /// True once cancellation has been requested.
    pub fn requested(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    fn request(&self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Observable lifecycle. Ready includes settled failures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Status {
    /// Reserved but awaiting the worker.
    Queued,
    /// Worker owns the reservation, including callback cleanup.
    Running,
    /// A result or failure awaits consumption.
    Ready,
}

struct Slot {
    status: Status,
    output: Vec<Probability>,
    outcome: Result<(), Failure>,
}

struct Job {
    batch: SealedBatch,
    cancel: Cancellation,
    ready: Condvar,
    slot: Mutex<Slot>,
}

/// Private, lane-specific handle. A dropped waiter does not cancel execution.
#[derive(Clone)]
pub struct Operation(Weak<Job>, Weak<()>);

struct Reservations {
    last: u64,
    outstanding: Vec<Arc<Job>>,
}

/// Provision one dedicated lane per authenticated generation. The host
/// bounds lane count and provider memory. At most 64 outstanding batches
/// share this lane's capacity, including running jobs and unread completions.
/// Dropping the lane cancels and joins. Providers must cooperate and must
/// never own, close or wait on their own lane.
pub struct Lane<G: Fence> {
    identity: Arc<()>,
    generation: Generation,
    limit: usize,
    gate: Arc<G>,
    jobs: Option<Sender<Arc<Job>>>,
    worker: Option<JoinHandle<()>>,
    reservations: Arc<Mutex<Reservations>>,
}

impl<G: Fence> Lane<G> {
    /// Allocate the private queue and reusable reservation table. No state
    /// crosses a generation boundary. A panicking callback retires the
    /// provider and remaining jobs settle as failures.
    pub fn start(
        generation: Generation,
        limit: usize,
        gate: G,
        mut solve: impl FnMut(
            &SealedBatch,
            &Cancellation,
        ) -> Result<Reply, Failure>
        + Send
        + 'static,
    ) -> Result<Self, Failure> {
        Self::start_internal(generation, limit, gate, move |batch, cancel| {
            solve(batch, cancel).map_err(|_| Failure::Provider)
        })
    }

    pub(super) fn start_internal(
        generation: Generation,
        limit: usize,
        gate: G,
        mut solve: impl FnMut(
            &SealedBatch,
            &Cancellation,
        ) -> Result<Reply, Failure>
        + Send
        + 'static,
    ) -> Result<Self, Failure> {
        if !(1..=64).contains(&limit) {
            return Err(Failure::Capacity);
        }
        let mut outstanding = Vec::new();
        outstanding
            .try_reserve_exact(limit)
            .map_err(|_| Failure::Capacity)?;
        let gate = Arc::new(gate);
        let auth = gate.clone();
        let (jobs, pending) = bounded::<Arc<Job>>(limit);
        let reservations = Arc::new(Mutex::new(Reservations {
            last: 0,
            outstanding,
        }));
        let active = reservations.clone();
        let worker = thread::Builder::new()
            .spawn(move || {
                let mut healthy = true;
                while let Ok(job) = pending.recv() {
                    let Ok(mut slot) = job.slot.lock() else {
                        continue;
                    };
                    slot.status = Status::Running;
                    let mut output = std::mem::take(&mut slot.output);
                    drop(slot);
                    let result = std::panic::catch_unwind(
                        std::panic::AssertUnwindSafe(|| {
                            if job.cancel.requested() {
                                return Err(Failure::Cancelled);
                            }
                            if !healthy {
                                return Err(Failure::Provider);
                            }
                            auth.checked_access(&job.batch, || ())?;
                            if job.cancel.requested() {
                                return Err(Failure::Cancelled);
                            }
                            let reply = solve(&job.batch, &job.cancel)?;
                            if job.cancel.requested() {
                                return Err(Failure::Cancelled);
                            }
                            reply.route(&job.batch, &mut output)?;
                            auth.checked_access(&job.batch, || ())
                        }),
                    )
                    .unwrap_or_else(|_| {
                        healthy = false;
                        Err(Failure::Provider)
                    });
                    if let Ok(mut state) = active.lock() &&
                        let Ok(mut slot) = job.slot.lock()
                    {
                        // A denied operation is terminal even after
                        // reauthorization. Retain its
                        // credit until the provider has settled.
                        if slot.outcome == Err(Failure::Denied) ||
                            result == Err(Failure::Denied)
                        {
                            slot.outcome = Err(Failure::Denied);
                            state
                                .outstanding
                                .retain(|other| !Arc::ptr_eq(other, &job));
                        } else {
                            slot.outcome = result;
                            slot.output = output;
                        }
                        slot.status = Status::Ready;
                        job.ready.notify_all();
                    }
                }
            })
            .map_err(|_| Failure::Closed)?;
        Ok(Self {
            identity: Arc::new(()),
            generation,
            limit,
            gate,
            jobs: Some(jobs),
            worker: Some(worker),
            reservations,
        })
    }

    /// Reserve queue and completion capacity before transferring ownership.
    pub fn submit_batch(
        &self,
        batch: SealedBatch,
    ) -> Result<Operation, Failure> {
        if batch.generation() != &self.generation {
            return Err(Failure::Stale);
        }
        let job = Arc::new(Job {
            batch,
            cancel: Cancellation::default(),
            ready: Condvar::new(),
            slot: Mutex::new(Slot {
                status: Status::Queued,
                output: Vec::new(),
                outcome: Ok(()),
            }),
        });
        let mut state =
            self.reservations.lock().map_err(|_| Failure::Closed)?;
        self.gate.checked_access(&job.batch, || {
            if job.batch.operation.get() <= state.last {
                return Err(Failure::Stale);
            }
            if !checks::available(state.outstanding.len(), self.limit) {
                return Err(Failure::Capacity);
            }
            job.slot
                .lock()
                .map_err(|_| Failure::Closed)?
                .output
                .try_reserve_exact(job.batch.members.len())
                .map_err(|_| Failure::Capacity)?;
            self.jobs
                .as_ref()
                .ok_or(Failure::Closed)?
                .try_send(job.clone())
                .map_err(|_| Failure::Closed)?;
            state.last = job.batch.operation.get();
            state.outstanding.push(job.clone());
            Ok(Operation(
                Arc::downgrade(&job),
                Arc::downgrade(&self.identity),
            ))
        })?
    }

    fn access<T>(
        &self,
        op: &Operation,
        action: impl FnOnce(&mut Reservations, usize, &Job) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        if !op.1.ptr_eq(&Arc::downgrade(&self.identity)) {
            return Err(Failure::Denied);
        }
        let job = op.0.upgrade().ok_or(Failure::Denied)?;
        if job.batch.generation() != &self.generation {
            return Err(Failure::Denied);
        }
        // Serialize fence decisions and terminal disposal. A second waiter
        // cannot win a new allow between a denial and invalidation.
        let mut state =
            self.reservations.lock().map_err(|_| Failure::Closed)?;
        let index = state
            .outstanding
            .iter()
            .position(|other| Arc::ptr_eq(other, &job))
            .ok_or(Failure::Denied)?;
        if job.slot.lock().map_err(|_| Failure::Closed)?.outcome ==
            Err(Failure::Denied)
        {
            return Err(Failure::Denied);
        }
        let failure = match self
            .gate
            .checked_access(&job.batch, || action(&mut state, index, &job))
        {
            Ok(result) => return result,
            Err(error) => error,
        };
        job.cancel.request();
        let mut slot = job.slot.lock().map_err(|_| Failure::Closed)?;
        slot.outcome = Err(Failure::Denied);
        slot.output = Vec::new();
        if slot.status == Status::Ready {
            state.outstanding.swap_remove(index);
        }
        job.ready.notify_all();
        Err(failure)
    }

    /// Inspect only an authorized, outstanding operation.
    pub fn status(&self, op: &Operation) -> Result<Status, Failure> {
        self.access(op, |_, _, job| {
            Ok(job.slot.lock().map_err(|_| Failure::Closed)?.status)
        })
    }

    /// Suppress any unread output. Retain the slot through worker settlement.
    pub fn cancel(&self, op: &Operation) -> Result<(), Failure> {
        self.access(op, |_, _, job| {
            job.cancel.request();
            Ok(())
        })
    }

    /// Consume once at a fresh fence. Timeout leaves the operation intact.
    pub fn await_result(
        &self,
        op: &Operation,
        timeout: Duration,
    ) -> Result<Vec<Probability>, Failure> {
        self.status(op)?;
        let job = op.0.upgrade().ok_or(Failure::Denied)?;
        let slot = job.slot.lock().map_err(|_| Failure::Closed)?;
        let (slot, _) = job
            .ready
            .wait_timeout_while(slot, timeout, |s| {
                s.status != Status::Ready && s.outcome != Err(Failure::Denied)
            })
            .map_err(|_| Failure::Closed)?;
        let ready = slot.status == Status::Ready;
        drop(slot);
        self.access(op, |state, index, job| {
            let decision = checks::disposition(ready, job.cancel.requested());
            if decision == Disposition::Retain {
                return Err(Failure::Timeout);
            }
            state.outstanding.swap_remove(index);
            if decision == Disposition::Discard {
                return Err(Failure::Cancelled);
            }
            let mut slot = job.slot.lock().map_err(|_| Failure::Closed)?;
            slot.outcome?;
            Ok(std::mem::take(&mut slot.output))
        })
    }
}

impl<G: Fence> Drop for Lane<G> {
    fn drop(&mut self) {
        if let Ok(state) = self.reservations.lock() {
            for job in &state.outstanding {
                job.cancel.request();
            }
        }
        self.jobs.take();
        if let Some(worker) = self.worker.take() {
            let _settled = worker.join();
        }
    }
}
