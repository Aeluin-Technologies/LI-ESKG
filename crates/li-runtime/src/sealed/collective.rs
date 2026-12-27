//! Single-owner finite inference and single-owner evidence acceptance.
//!
//! The trusted host binds the entire projection, provider artifacts, limits
//! and deterministic configuration to one immutable generation. Each ordered
//! query asks for co-reference with its first member, including that member.
//! Noise never co-refers. Outside mass cannot meet this request. No identity
//! allocation or host effects. CollectiveLane journals evidence only.
//! The separate resolution module opts in to L/2.2 terminal results.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use li_core::scoped::{Kind, Ref};
use li_core::{Probability, ProviderId};
use li_factors::FactorProvider;
use li_factors::admission::{self, AdmissionError, Budget, Projection};
use li_inference::finite::{self, SolveError};
use li_storage::ledger::acceptance::LocalJournal;

mod journal;
pub mod resolution;
pub use journal::{EvidenceJournal, JournalAccess, JournalFence};

use super::{
    Cancellation, Failure, Fence, Lane, Operation, Reply, SealedBatch, Status,
};

/// Resource policy pinned by the owner. Provider memory and execution time
/// require separate bounds.
#[derive(Clone, Copy)]
pub struct Limits {
    /// Maximum queued, running and unread operations combined.
    pub slots: usize,
    /// Candidate, label and tensor limits.
    pub admission: Budget,
    /// Finite search limit, also applied separately to output world visits.
    pub work: usize,
}

/// Authorization shared between admission, inference and consumption.
pub struct SharedGate<G>(Arc<G>);
impl<G: Fence> Fence for SharedGate<G> {
    fn with_access<T>(
        &self,
        b: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        self.0.with_access(b, action)
    }
}

/// Single-owner administrative handle. It survives failed starts and
/// implicit lane shutdown. No user read authority is implied.
pub struct PrivateJournal<J = LocalJournal>(Arc<Mutex<J>>);

impl PrivateJournal {
    /// Transfer the trusted owner's journal into a reusable worker lease.
    pub fn new(journal: LocalJournal) -> Self {
        Self(Arc::new(Mutex::new(journal)))
    }
}
impl<J> PrivateJournal<J> {
    /// Inspect evidence only while no worker owns the journal.
    pub fn inspect(&mut self) -> Result<&J, Failure> {
        Arc::get_mut(&mut self.0)
            .ok_or(Failure::Closed)?
            .get_mut()
            .map(|j| &*j)
            .map_err(|_| Failure::Closed)
    }
}

/// One private generation and one exclusive journal lease. Restart with the
/// same journal and original generation to replay an evidence marker.
/// A correction requires a new key and a new approved generation.
pub struct CollectiveLane<'owner, G: Fence, J = LocalJournal> {
    lane: Lane<SharedGate<G>>,
    journal: &'owner mut PrivateJournal<J>,
}

struct Engine<G> {
    projection: Projection,
    providers: BTreeMap<ProviderId, Box<dyn FactorProvider>>,
    limits: Limits,
    gate: Arc<G>,
}

/// Start with a fresh private memory journal, discarded on shutdown.
/// At most 1024 distinct evidence operations can be accepted in its lifetime.
/// The owner must bind all projection inputs to a single immutable generation.
pub fn in_memory<G: Fence>(
    projection: Projection,
    providers: BTreeMap<ProviderId, Box<dyn FactorProvider>>,
    limits: Limits,
    gate: G,
) -> Result<Lane<SharedGate<G>>, Failure> {
    let store = LocalJournal::new(
        projection.generation.scope().clone(),
        1024,
        super::Capabilities::LOCAL.max_members,
    )
    .map_err(|_| Failure::Invalid)?;
    spawn(
        projection,
        providers,
        Arc::new(Mutex::new(store)),
        limits,
        gate,
    )
}

fn spawn<G: Fence, J: EvidenceJournal<G>>(
    projection: Projection,
    providers: BTreeMap<ProviderId, Box<dyn FactorProvider>>,
    store: Arc<Mutex<J>>,
    limits: Limits,
    gate: G,
) -> Result<Lane<SharedGate<G>>, Failure> {
    if providers.keys().ne(projection.providers.keys()) || limits.work == 0 {
        return Err(Failure::Invalid);
    }
    projection.validate().map_err(|_| Failure::Invalid)?;
    let generation = projection.generation.clone();
    let gate = Arc::new(gate);

    let worker = Engine {
        projection,
        providers,

        limits,
        gate: gate.clone(),
    };

    Lane::start_internal(
        generation,
        limits.slots,
        SharedGate(gate),
        move |b, c| {
            let op = worker.operation(b)?;
            worker.preflight(b, c)?;
            store.lock().map_err(|_| Failure::Closed)?.record(
                worker.gate.as_ref(),
                b,
                c,
                &op,
            )?;
            worker.infer(b, c).map(|(reply, _)| reply)
        },
    )
}

impl<'owner, G: Fence, J: EvidenceJournal<G>> CollectiveLane<'owner, G, J> {
    /// Borrow the private journal exclusively and take the provider roster.
    /// No provider is invoked until a batch is submitted and authorized.
    pub fn start(
        projection: Projection,
        providers: BTreeMap<ProviderId, Box<dyn FactorProvider>>,
        journal: &'owner mut PrivateJournal<J>,
        limits: Limits,
        gate: G,
    ) -> Result<Self, Failure> {
        journal.inspect()?;
        let lane =
            spawn(projection, providers, journal.0.clone(), limits, gate)?;
        Ok(Self { lane, journal })
    }

    /// Queue the exact ordered batch. The operation token covers scheduling
    /// only. A successful dispatch does not imply evidence acceptance.
    pub fn submit_batch(
        &self,
        batch: SealedBatch,
    ) -> Result<Operation, Failure> {
        self.lane.submit_batch(batch)
    }

    /// Read lifecycle status under current authority.
    pub fn status(&self, op: &Operation) -> Result<Status, Failure> {
        self.lane.status(op)
    }

    /// Suppress unread output. Evidence already accepted remains immutable.
    pub fn cancel(&self, op: &Operation) -> Result<(), Failure> {
        self.lane.cancel(op)
    }

    /// Consume co-reference probabilities in sealed order at a fresh fence.
    pub fn await_result(
        &self,
        op: &Operation,
        timeout: Duration,
    ) -> Result<Vec<Probability>, Failure> {
        self.lane.await_result(op, timeout)
    }

    /// Cancel and join before returning journal access to the private owner.
    pub fn finish(self) -> Result<&'owner J, Failure> {
        drop(self.lane);
        self.journal.inspect()
    }
}

impl<G: Fence> Engine<G> {
    fn operation(&self, b: &SealedBatch) -> Result<Ref, Failure> {
        if self.projection.generation != *b.generation() {
            return Err(Failure::Stale);
        }
        if self
            .projection
            .observations
            .iter()
            .map(|o| &o.observation)
            .ne(b.members())
        {
            return Err(Failure::Invalid);
        }
        operation_ref(b)
    }

    fn preflight(
        &self,
        b: &SealedBatch,
        c: &Cancellation,
    ) -> Result<(), Failure> {
        // Query static provider metadata only. Candidate generation and
        // emission are permitted only after evidence acceptance.
        let authorize = || {
            if c.requested() {
                return Err(Failure::Cancelled);
            }
            self.gate.with_access(b, || ()).ok_or(Failure::Denied)
        };
        for (id, provider) in &self.providers {
            authorize()?;
            if self.projection.providers.get(id) != Some(&provider.artifact())
            {
                return Err(Failure::Stale);
            }
            authorize()?;
            provider.scoped().ok_or(Failure::Unsupported)?;
        }
        Ok(())
    }

    fn infer(
        &self,
        b: &SealedBatch,
        c: &Cancellation,
    ) -> Result<(Reply, admission::Model), Failure> {
        let check =
            || !c.requested() && self.gate.with_access(b, || ()).is_some();
        let stopped = || {
            if c.requested() {
                Failure::Cancelled
            } else {
                Failure::Denied
            }
        };
        let providers = self
            .providers
            .iter()
            .map(|(id, p)| (*id, p.as_ref()))
            .collect();
        let model = admission::admit(
            self.projection.clone(),
            &providers,
            self.limits.admission,
            check,
        )
        .map_err(|err| match err {
            AdmissionError::Budget => Failure::Capacity,
            AdmissionError::Cancelled => stopped(),
            AdmissionError::Unsupported => Failure::Unsupported,
            _ => Failure::Provider,
        })?;
        let map_error = |err| match err {
            SolveError::Budget => Failure::Capacity,
            SolveError::Cancelled => stopped(),
            SolveError::Unresolved | SolveError::MarginalOnly => {
                Failure::Unsupported
            },
            _ => Failure::Provider,
        };
        let posterior = finite::solve(&model, self.limits.work, check)
            .map_err(map_error)?;
        let components = posterior.complete().map_err(map_error)?;
        let anchor = b.members().first().ok_or(Failure::Invalid)?;
        let scans = components
            .iter()
            .try_fold(0usize, |sum, component| {
                sum.checked_add(component.worlds().len())
            })
            .and_then(|n| n.checked_mul(b.members().len()))
            .ok_or(Failure::Capacity)?;
        if scans > self.limits.work {
            return Err(Failure::Capacity);
        }
        let mut members = Vec::new();
        members
            .try_reserve_exact(b.members().len())
            .map_err(|_| Failure::Capacity)?;
        for r in b.members() {
            if !check() {
                return Err(stopped());
            }
            let value =
                posterior.co_reference(anchor, r).map_err(map_error)?;
            members.push((
                r.clone(),
                Probability::try_new(value).map_err(|_| Failure::Provider)?,
            ));
        }
        Ok((
            Reply {
                generation: b.generation().clone(),
                operation: b.operation(),
                members,
            },
            model,
        ))
    }
}

fn operation_ref(b: &SealedBatch) -> Result<Ref, Failure> {
    let scope = b.generation().scope();
    // D2 compares generation and ordered evidence in addition to the key
    // and revision. This lane fixes the query, grouping and output mode.
    let op = Ref::new(
        scope.tenant(),
        scope.issuer().clone(),
        Kind::Operation,
        &b.operation().to_string(),
        "co-reference-first-v1",
    )
    .map_err(|_| Failure::Invalid)?;
    Ok(op)
}
